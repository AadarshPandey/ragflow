# ==============================================================================
# Storage Module: Private S3 Documents/Eval Bucket + ECR Repositories
# ==============================================================================

variable "name_prefix" { type = string }

resource "random_id" "bucket_suffix" {
  byte_length = 4
}

resource "aws_s3_bucket" "docs" {
  bucket        = "${var.name_prefix}-docs-${random_id.bucket_suffix.hex}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "docs" {
  bucket                  = aws_s3_bucket.docs.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "docs" {
  bucket = aws_s3_bucket.docs.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "docs" {
  bucket = aws_s3_bucket.docs.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "docs" {
  bucket = aws_s3_bucket.docs.id

  rule {
    id     = "cleanup-qdrant-snapshots-and-incomplete"
    status = "Enabled"

    abort_incomplete_multipart_upload {
      days_after_initiation = 3
    }

    filter {
      prefix = "qdrant-snapshots/"
    }

    expiration {
      days = 14
    }
  }
}

# --- Amazon ECR Repositories (api, worker, frontend) ---

resource "aws_ecr_repository" "services" {
  for_each             = toset(["api", "worker", "frontend"])
  name                 = "${var.name_prefix}-${each.key}"
  image_tag_mutability = "MUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "services" {
  for_each   = aws_ecr_repository.services
  repository = each.value.name

  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Keep only the last 3 images to minimize ECR storage cost"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 3
        }
        action = { type = "expire" }
      }
    ]
  })
}

output "s3_bucket_name" { value = aws_s3_bucket.docs.bucket }
output "s3_bucket_arn" { value = aws_s3_bucket.docs.arn }
output "ecr_repository_urls" {
  value = { for k, v in aws_ecr_repository.services : k => v.repository_url }
}
