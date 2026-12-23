# ==============================================================================
# Secrets Module: AWS Secrets Manager entries (JWT, Admin, Qdrant Cloud API Key)
# Uses Terraform >= 1.11 write-only secret_string_wo + ephemeral qdrant_api_key
# so the Qdrant Cloud API key is NEVER persisted in terraform.tfstate.
# ==============================================================================

variable "name_prefix" { type = string }

variable "qdrant_api_key" {
  type      = string
  sensitive = true
  ephemeral = true
  default   = ""
}

variable "qdrant_api_key_version" {
  type    = number
  default = 1
}

resource "random_password" "jwt_secret" {
  length  = 48
  special = false
}

resource "random_password" "admin_password" {
  length  = 20
  special = false
}

resource "aws_secretsmanager_secret" "app_secrets" {
  name_prefix             = "${var.name_prefix}-app-secrets-"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret_version" "app_secrets" {
  secret_id = aws_secretsmanager_secret.app_secrets.id
  secret_string_wo = jsonencode({
    jwt_secret     = random_password.jwt_secret.result
    admin_password = random_password.admin_password.result
    qdrant_api_key = trimspace(var.qdrant_api_key)
  })
  secret_string_wo_version = var.qdrant_api_key_version

  lifecycle {
    precondition {
      condition     = trimspace(var.qdrant_api_key) != ""
      error_message = "qdrant_api_key must be non-empty (set GitHub Actions secret TF_VAR_QDRANT_API_KEY or local TF_VAR_qdrant_api_key / terraform.tfvars)."
    }
  }
}

output "app_secrets_arn" {
  value      = aws_secretsmanager_secret.app_secrets.arn
  depends_on = [aws_secretsmanager_secret_version.app_secrets]
}
