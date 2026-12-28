output "app_url" {
  description = "Public URL for the Streamlit UI and FastAPI (/api/v1) via AWS ALB"
  value       = "${var.acm_certificate_arn != "" ? "https" : "http"}://${module.ecs.alb_dns_name}"
}

output "api_docs_url" {
  description = "FastAPI OpenAPI documentation URL via AWS ALB"
  value       = "${var.acm_certificate_arn != "" ? "https" : "http"}://${module.ecs.alb_dns_name}/api/v1/docs"
}

output "s3_bucket_name" {
  description = "Private S3 bucket for uploaded documents and processed Docling JSON"
  value       = module.storage.s3_bucket_name
}

output "ecr_repository_urls" {
  description = "Amazon ECR image URIs (api, worker, frontend)"
  value       = module.storage.ecr_repository_urls
}

output "sqs_queue_url" {
  description = "Primary SQS FIFO ingestion queue URL"
  value       = module.messaging.queue_url
}

output "sqs_dlq_url" {
  description = "SQS FIFO Dead-Letter Queue URL"
  value       = module.messaging.dlq_url
}

output "bedrock_llm" {
  description = "Full-serverless Amazon Bedrock configuration used by API and Worker services"
  value = {
    model_id           = var.bedrock_model_id
    helper_model_id    = var.bedrock_helper_model_id
    reasoning_effort   = var.llm_reasoning_effort
    embedding_model_id = var.bedrock_embedding_model_id
    rerank_model_id    = var.bedrock_rerank_model_id
    region             = local.bedrock_region
  }
}

output "qdrant_url" {
  description = "Managed Qdrant Cloud cluster endpoint configured for ECS API and Worker"
  value       = trimsuffix(trimspace(var.qdrant_url), "/")
}

output "ecs_cluster_name" {
  description = "Amazon ECS cluster name"
  value       = module.ecs.ecs_cluster_name
}

output "budget_guardrail" {
  description = "Configured AWS Budgets cost ceiling guardrail"
  value = {
    budget_limit_usd = var.budget_limit_usd
    budget_name      = module.observability.budget_name
  }
}
