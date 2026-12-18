variable "project_name" {
  description = "Short project prefix used across AWS resource names."
  type        = string
  default     = "rag-platform"
}

variable "environment" {
  description = "Deployment environment (demo, dev, staging, prod)."
  type        = string
  default     = "demo"
}

variable "aws_region" {
  description = "AWS region (us-east-1 provides broad Amazon Bedrock model support and low Fargate Spot pricing)."
  type        = string
  default     = "us-east-1"
}

variable "budget_limit_usd" {
  description = "Monthly AWS Budgets alert cap in USD ($1.15 USD ~= INR 100)."
  type        = number
  default     = 1.15
}

variable "qdrant_shutdown_minutes" {
  description = "Auto-shutdown timer on Qdrant EC2 instance (minutes) for <= 3 hour runtime cap. Set 0 to disable."
  type        = number
  default     = 180
}

variable "alert_email" {
  description = "Email address for AWS Budgets and CloudWatch alarm notifications."
  type        = string
  default     = ""
}

variable "vpc_cidr" {
  description = "VPC CIDR block."
  type        = string
  default     = "10.20.0.0/16"
}

variable "image_tag" {
  description = "Container image tag (git SHA) deployed to ECS services."
  type        = string
  default     = "latest"
}

variable "bedrock_model_id" {
  description = "Amazon Bedrock foundation model ID invoked via the Converse API."
  type        = string
  default     = "google.gemma-3-4b-it"
}

variable "bedrock_region" {
  description = "Optional AWS region override for Amazon Bedrock runtime calls (defaults to aws_region)."
  type        = string
  default     = ""
}

variable "qdrant_instance_type" {
  description = "EC2 instance type hosting Docker Qdrant + EBS."
  type        = string
  default     = "t3.small"
}

variable "db_instance_class" {
  description = "RDS PostgreSQL instance class (db.t4g.micro is Free Tier eligible)."
  type        = string
  default     = "db.t4g.micro"
}

variable "admin_email" {
  description = "Initial platform administrator email bootstrapped on API start."
  type        = string
  default     = "admin@ragplatform.local"
}

variable "worker_max_count" {
  description = "Maximum ECS worker tasks scaled out by SQS queue depth."
  type        = number
  default     = 2
}

variable "acm_certificate_arn" {
  description = "Optional AWS ACM TLS certificate ARN for ALB HTTPS (port 443) + HTTP->HTTPS redirect."
  type        = string
  default     = ""
}
