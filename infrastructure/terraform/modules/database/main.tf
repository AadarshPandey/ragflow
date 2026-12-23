# ==============================================================================
# Database Module: Private Amazon RDS for PostgreSQL 16 (db.t4g.micro)
# ==============================================================================

variable "name_prefix" { type = string }
variable "private_subnet_ids" { type = list(string) }
variable "rds_sg_id" { type = string }
variable "instance_class" { type = string }

resource "random_password" "db_password" {
  length  = 24
  special = false
}

resource "aws_db_subnet_group" "this" {
  name       = "${var.name_prefix}-db-subnets"
  subnet_ids = var.private_subnet_ids
}

resource "aws_db_instance" "postgres" {
  identifier              = "${var.name_prefix}-postgres"
  engine                  = "postgres"
  engine_version          = "16"
  instance_class          = var.instance_class
  allocated_storage       = 20
  max_allocated_storage   = 20
  storage_type            = "gp3"
  storage_encrypted       = true
  db_name                 = "rag"
  username                = "ragadmin"
  password                = random_password.db_password.result
  db_subnet_group_name    = aws_db_subnet_group.this.name
  vpc_security_group_ids  = [var.rds_sg_id]
  publicly_accessible     = false
  multi_az                = false
  backup_retention_period = 1
  skip_final_snapshot     = true
  deletion_protection     = false
  apply_immediately       = true
}

resource "aws_secretsmanager_secret" "database_url" {
  name_prefix             = "${var.name_prefix}-database-url-"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret_version" "database_url" {
  secret_id     = aws_secretsmanager_secret.database_url.id
  secret_string = "postgresql+psycopg://${aws_db_instance.postgres.username}:${random_password.db_password.result}@${aws_db_instance.postgres.endpoint}/${aws_db_instance.postgres.db_name}"
}

output "db_endpoint" { value = aws_db_instance.postgres.endpoint }
output "database_url_secret_arn" {
  value      = aws_secretsmanager_secret.database_url.arn
  depends_on = [aws_secretsmanager_secret_version.database_url]
}
