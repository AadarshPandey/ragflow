# ==============================================================================
# Secrets Module: AWS Secrets Manager entries (JWT, Admin, Qdrant)
# ==============================================================================

variable "name_prefix" { type = string }

resource "random_password" "jwt_secret" {
  length  = 48
  special = false
}

resource "random_password" "admin_password" {
  length  = 20
  special = false
}

resource "random_password" "qdrant_api_key" {
  length  = 32
  special = false
}

resource "aws_secretsmanager_secret" "app_secrets" {
  name_prefix             = "${var.name_prefix}-app-secrets-"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret_version" "app_secrets" {
  secret_id = aws_secretsmanager_secret.app_secrets.id
  secret_string = jsonencode({
    jwt_secret     = random_password.jwt_secret.result
    admin_password = random_password.admin_password.result
    qdrant_api_key = random_password.qdrant_api_key.result
  })
}

output "app_secrets_arn" { value = aws_secretsmanager_secret.app_secrets.arn }
output "qdrant_api_key" {
  value     = random_password.qdrant_api_key.result
  sensitive = true
}
