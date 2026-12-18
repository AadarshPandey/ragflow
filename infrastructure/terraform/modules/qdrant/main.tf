# ==============================================================================
# Compute EC2 Module:
# Qdrant Vector DB on EC2 (Spot t3.small) + EBS + S3 snapshot cron + 3-hr auto-shutdown
# ==============================================================================

variable "name_prefix" { type = string }
variable "aws_region" { type = string }
variable "subnet_id" { type = string }
variable "qdrant_sg_id" { type = string }
variable "qdrant_instance_type" { type = string }
variable "qdrant_shutdown_minutes" { type = number }
variable "s3_bucket_name" { type = string }
variable "s3_bucket_arn" { type = string }
variable "app_secrets_arn" { type = string }

data "aws_ssm_parameter" "al2023_ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

# --- IAM Instance Profile for Qdrant (S3 snapshots + Secrets Manager + SSM) ---

resource "aws_iam_role" "qdrant" {
  name_prefix = "${var.name_prefix}-qdrant-"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "qdrant_ssm" {
  role       = aws_iam_role.qdrant.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy" "qdrant" {
  name = "qdrant-snapshots-and-secrets"
  role = aws_iam_role.qdrant.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:PutObject", "s3:GetObject", "s3:ListBucket"]
        Resource = [var.s3_bucket_arn, "${var.s3_bucket_arn}/qdrant-snapshots/*"]
      },
      {
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue"]
        Resource = [var.app_secrets_arn]
      }
    ]
  })
}

resource "aws_iam_instance_profile" "qdrant" {
  name_prefix = "${var.name_prefix}-qdrant-"
  role        = aws_iam_role.qdrant.name
}

resource "aws_instance" "qdrant" {
  ami                         = data.aws_ssm_parameter.al2023_ami.value
  instance_type               = var.qdrant_instance_type
  subnet_id                   = var.subnet_id
  vpc_security_group_ids      = [var.qdrant_sg_id]
  associate_public_ip_address = true
  iam_instance_profile        = aws_iam_instance_profile.qdrant.name

  instance_market_options {
    market_type = "spot"
    spot_options {
      spot_instance_type             = "one-time"
      instance_interruption_behavior = "terminate"
    }
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = 20
    encrypted             = true
    delete_on_termination = true
  }

  metadata_options {
    http_tokens = "required"
  }

  user_data = <<-EOF
    #!/bin/bash
    set -euo pipefail
    dnf install -y docker jq cronie
    systemctl enable --now docker crond

    SECRET_JSON=$(aws secretsmanager get-secret-value --region ${var.aws_region} --secret-id ${var.app_secrets_arn} --query SecretString --output text)
    QDRANT_API_KEY=$(echo "$SECRET_JSON" | jq -r .qdrant_api_key)

    mkdir -p /var/lib/qdrant/storage /var/lib/qdrant/snapshots
    docker run -d --name qdrant --restart always \
      -p 6333:6333 \
      -e QDRANT__SERVICE__API_KEY="$QDRANT_API_KEY" \
      -v /var/lib/qdrant/storage:/qdrant/storage \
      -v /var/lib/qdrant/snapshots:/qdrant/snapshots \
      qdrant/qdrant:v1.13.4

    # Scheduled Qdrant snapshot backup to Amazon S3 (fetches API key at runtime; no secret on disk in cron.d)
    cat <<'CRON' > /usr/local/bin/qdrant-snapshot.sh
    #!/bin/bash
    set -euo pipefail
    QDRANT_API_KEY=$(aws secretsmanager get-secret-value --region "${var.aws_region}" --secret-id "${var.app_secrets_arn}" --query SecretString --output text | jq -r .qdrant_api_key)
    SNAP=$(curl -fsS -X POST -H "api-key: $QDRANT_API_KEY" http://127.0.0.1:6333/snapshots | jq -r .result.name)
    if [ -n "$SNAP" ] && [ "$SNAP" != "null" ]; then
      aws s3 cp "/var/lib/qdrant/snapshots/$SNAP" "s3://${var.s3_bucket_name}/qdrant-snapshots/$SNAP"
    fi
    CRON
    chmod 700 /usr/local/bin/qdrant-snapshot.sh
    echo "0 3 * * * root /usr/local/bin/qdrant-snapshot.sh" > /etc/cron.d/qdrant-snapshot
    chmod 644 /etc/cron.d/qdrant-snapshot

    # Hard runtime cost guardrail (auto-shutdown after qdrant_shutdown_minutes)
    if [ "${var.qdrant_shutdown_minutes}" -gt 0 ]; then
      shutdown -h +${var.qdrant_shutdown_minutes} "RAG Platform budget auto-shutdown (${var.qdrant_shutdown_minutes}m limit)"
    fi
  EOF

  tags = { Name = "${var.name_prefix}-qdrant" }
}

output "qdrant_private_ip" { value = aws_instance.qdrant.private_ip }
output "qdrant_instance_id" { value = aws_instance.qdrant.id }
