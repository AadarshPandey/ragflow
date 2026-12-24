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
  description = "AWS region (us-west-2 provides Amazon Nova Micro, Amazon Rerank 1.0, and low Fargate Spot pricing)."
  type        = string
  default     = "us-west-2"
}

variable "budget_limit_usd" {
  description = "Monthly AWS Budgets alert cap in USD (default $1.15 for ephemeral <= 3-hour sessions)."
  type        = number
  default     = 1.15
}

variable "qdrant_url" {
  description = "Managed Qdrant Cloud HTTPS endpoint (e.g. https://<cluster-id>.us-west-2-0.aws.cloud.qdrant.io:6333)."
  type        = string
  default     = ""

  validation {
    condition     = trimspace(var.qdrant_url) == "" || can(regex("^https://.+", trimspace(var.qdrant_url)))
    error_message = "qdrant_url must start with https:// (e.g. https://<cluster-id>.us-west-2-0.aws.cloud.qdrant.io:6333)."
  }
}

variable "qdrant_api_key" {
  description = "Managed Qdrant Cloud cluster API key (ephemeral + write-only; never written to terraform.tfstate)."
  type        = string
  sensitive   = true
  ephemeral   = true
  default     = ""
}

variable "qdrant_api_key_version" {
  description = "Increment to rotate the write-only Qdrant Cloud API key stored in AWS Secrets Manager."
  type        = number
  default     = 1

  validation {
    condition     = var.qdrant_api_key_version >= 1
    error_message = "qdrant_api_key_version must be >= 1."
  }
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
  description = "Amazon Bedrock foundation model or cross-region inference profile ID invoked via the Converse API."
  type        = string
  default     = "us.amazon.nova-micro-v1:0"
}

variable "bedrock_rerank_model_id" {
  description = "Amazon Bedrock reranker foundation model ID or ARN invoked via the Bedrock Agent Runtime Rerank API."
  type        = string
  default     = "amazon.rerank-v1:0"
}

variable "bedrock_region" {
  description = "Optional AWS region override for Amazon Bedrock runtime calls (defaults to aws_region)."
  type        = string
  default     = ""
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
