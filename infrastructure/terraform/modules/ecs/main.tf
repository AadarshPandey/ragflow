# ==============================================================================
# ECS Fargate Module: ALB + API (1vCPU/2GB On-Demand) + Frontend (On-Demand)
# + Worker (2vCPU/8GB FARGATE_SPOT, SQS Auto-Scaled 0->N with in-flight guard)
# Cost-tuned for ephemeral <= 3-hour demo sessions under the $1.15 USD budget cap.
# ==============================================================================

variable "name_prefix" { type = string }
variable "aws_region" { type = string }
variable "vpc_id" { type = string }
variable "public_subnet_ids" { type = list(string) }
variable "alb_sg_id" { type = string }
variable "ecs_api_sg_id" { type = string }
variable "ecs_frontend_sg_id" { type = string }
variable "ecs_worker_sg_id" { type = string }
variable "ecr_repository_urls" { type = map(string) }
variable "image_tag" { type = string }
variable "s3_bucket_name" { type = string }
variable "s3_bucket_arn" { type = string }
variable "sqs_queue_url" { type = string }
variable "sqs_queue_arn" { type = string }
variable "sqs_queue_name" { type = string }
variable "sqs_dlq_url" { type = string }
variable "sqs_dlq_arn" { type = string }
variable "database_url_secret_arn" { type = string }
variable "app_secrets_arn" { type = string }
variable "qdrant_url" {
  type    = string
  default = ""
}
variable "bedrock_model_id" { type = string }
variable "bedrock_helper_model_id" { type = string }
variable "bedrock_embedding_model_id" { type = string }
variable "bedrock_rerank_model_id" { type = string }
variable "llm_reasoning_effort" { type = string }
variable "bedrock_region" { type = string }
variable "admin_email" { type = string }
variable "worker_max_count" { type = number }
variable "acm_certificate_arn" {
  type    = string
  default = ""
}

data "aws_caller_identity" "current" {}

locals {
  bedrock_is_inference_profile = can(regex("^(us|eu|apac|global)\\.", var.bedrock_model_id))
  bedrock_foundation_model_id  = replace(var.bedrock_model_id, "/^(us|eu|apac|global)\\./", "")
  bedrock_iam_resources = local.bedrock_is_inference_profile ? [
    "arn:aws:bedrock:${var.bedrock_region}:${data.aws_caller_identity.current.account_id}:inference-profile/${var.bedrock_model_id}",
    "arn:aws:bedrock:*::foundation-model/${local.bedrock_foundation_model_id}",
    ] : [
    "arn:aws:bedrock:${var.bedrock_region}::foundation-model/${var.bedrock_model_id}",
  ]

  bedrock_helper_is_inference_profile = can(regex("^(us|eu|apac|global)\\.", var.bedrock_helper_model_id))
  bedrock_helper_foundation_model_id  = replace(var.bedrock_helper_model_id, "/^(us|eu|apac|global)\\./", "")
  bedrock_helper_iam_resources = local.bedrock_helper_is_inference_profile ? [
    "arn:aws:bedrock:${var.bedrock_region}:${data.aws_caller_identity.current.account_id}:inference-profile/${var.bedrock_helper_model_id}",
    "arn:aws:bedrock:*::foundation-model/${local.bedrock_helper_foundation_model_id}",
    ] : [
    "arn:aws:bedrock:${var.bedrock_region}::foundation-model/${var.bedrock_helper_model_id}",
  ]

  bedrock_embedding_iam_resource = startswith(var.bedrock_embedding_model_id, "arn:") ? var.bedrock_embedding_model_id : "arn:aws:bedrock:${var.bedrock_region}::foundation-model/${var.bedrock_embedding_model_id}"
  bedrock_rerank_iam_resource    = startswith(var.bedrock_rerank_model_id, "arn:") ? var.bedrock_rerank_model_id : "arn:aws:bedrock:${var.bedrock_region}::foundation-model/${var.bedrock_rerank_model_id}"
  qdrant_url                     = trimsuffix(trimspace(var.qdrant_url), "/")
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/ecs/${var.name_prefix}/api"
  retention_in_days = 7
}

resource "aws_cloudwatch_log_group" "worker" {
  name              = "/ecs/${var.name_prefix}/worker"
  retention_in_days = 7
}

resource "aws_cloudwatch_log_group" "frontend" {
  name              = "/ecs/${var.name_prefix}/frontend"
  retention_in_days = 7
}

resource "aws_ecs_cluster" "this" {
  name = "${var.name_prefix}-cluster"

  setting {
    name  = "containerInsights"
    value = "disabled"
  }
}

resource "aws_ecs_cluster_capacity_providers" "this" {
  cluster_name       = aws_ecs_cluster.this.name
  capacity_providers = ["FARGATE", "FARGATE_SPOT"]

  default_capacity_provider_strategy {
    capacity_provider = "FARGATE_SPOT"
    weight            = 100
  }
}

# --- Execution Role (ECR pull + CloudWatch logs + Secrets Manager injection) ---

resource "aws_iam_role" "ecs_execution" {
  name_prefix = "${var.name_prefix}-ecs-exec-"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ecs_exec_base" {
  role       = aws_iam_role.ecs_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role_policy" "ecs_exec_secrets" {
  name = "read-task-secrets"
  role = aws_iam_role.ecs_execution.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["secretsmanager:GetSecretValue"]
      Resource = [var.database_url_secret_arn, var.app_secrets_arn]
    }]
  })
}

# --- Least-Privilege Task IAM Role: API (S3 + SQS Send/DLQ Admin + Amazon Bedrock) ---

resource "aws_iam_role" "api_task" {
  name_prefix = "${var.name_prefix}-api-task-"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "api_task" {
  name = "api-least-privilege"
  role = aws_iam_role.api_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:PutObject", "s3:GetObject", "s3:DeleteObject", "s3:ListBucket"]
        Resource = [var.s3_bucket_arn, "${var.s3_bucket_arn}/*"]
      },
      {
        Effect = "Allow"
        Action = [
          "sqs:SendMessage",
          "sqs:GetQueueAttributes",
          "sqs:ReceiveMessage",
          "sqs:DeleteMessage"
        ]
        Resource = [var.sqs_queue_arn, var.sqs_dlq_arn]
      },
      {
        Effect = "Allow"
        Action = [
          "bedrock:InvokeModel",
          "bedrock:InvokeModelWithResponseStream"
        ]
        Resource = distinct(concat(
          local.bedrock_iam_resources,
          local.bedrock_helper_iam_resources,
          [local.bedrock_embedding_iam_resource, local.bedrock_rerank_iam_resource]
        ))
      },
      {
        Effect   = "Allow"
        Action   = ["bedrock:Rerank"]
        Resource = "*"
      }
    ]
  })
}

# --- Least-Privilege Task IAM Role: Worker (S3 Get/Put + SQS Consume/DLQ + Bedrock Titan Embed) ---

resource "aws_iam_role" "worker_task" {
  name_prefix = "${var.name_prefix}-worker-task-"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "worker_task" {
  name = "worker-least-privilege"
  role = aws_iam_role.worker_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = ["${var.s3_bucket_arn}/*"]
      },
      {
        Effect = "Allow"
        Action = [
          "sqs:ReceiveMessage",
          "sqs:DeleteMessage",
          "sqs:ChangeMessageVisibility"
        ]
        Resource = [var.sqs_queue_arn]
      },
      {
        Effect   = "Allow"
        Action   = ["sqs:SendMessage"]
        Resource = [var.sqs_dlq_arn]
      },
      {
        Effect   = "Allow"
        Action   = ["bedrock:InvokeModel"]
        Resource = [local.bedrock_embedding_iam_resource]
      }
    ]
  })
}

# --- Application Load Balancer (Direct Path Routing: /api/* -> FastAPI, /* -> Streamlit) ---
# Native WebSocket support (Streamlit) + 300s idle timeout (SSE streaming) + optional ACM TLS.

resource "aws_lb" "this" {
  name                       = "${substr(var.name_prefix, 0, 24)}-alb"
  internal                   = false
  load_balancer_type         = "application"
  security_groups            = [var.alb_sg_id]
  subnets                    = var.public_subnet_ids
  idle_timeout               = 300 # Supports SSE streaming answers & WebSockets
  drop_invalid_header_fields = true
}

resource "aws_lb_target_group" "api" {
  name        = "${substr(var.name_prefix, 0, 24)}-api-tg"
  port        = 8000
  protocol    = "HTTP"
  vpc_id      = var.vpc_id
  target_type = "ip"

  health_check {
    path                = "/api/v1/health/live"
    healthy_threshold   = 2
    unhealthy_threshold = 3
    timeout             = 5
    interval            = 30
  }
}

resource "aws_lb_target_group" "frontend" {
  name        = "${substr(var.name_prefix, 0, 24)}-fe-tg"
  port        = 8501
  protocol    = "HTTP"
  vpc_id      = var.vpc_id
  target_type = "ip"

  stickiness {
    type            = "lb_cookie"
    cookie_duration = 86400
    enabled         = true
  }

  health_check {
    path                = "/_stcore/health"
    healthy_threshold   = 2
    unhealthy_threshold = 3
    timeout             = 5
    interval            = 30
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.this.arn
  port              = 80
  protocol          = "HTTP"

  dynamic "default_action" {
    for_each = var.acm_certificate_arn != "" ? [1] : []
    content {
      type = "redirect"
      redirect {
        port        = "443"
        protocol    = "HTTPS"
        status_code = "HTTP_301"
      }
    }
  }

  dynamic "default_action" {
    for_each = var.acm_certificate_arn == "" ? [1] : []
    content {
      type             = "forward"
      target_group_arn = aws_lb_target_group.frontend.arn
    }
  }
}

resource "aws_lb_listener_rule" "api_http" {
  count        = var.acm_certificate_arn == "" ? 1 : 0
  listener_arn = aws_lb_listener.http.arn
  priority     = 10

  action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api.arn
  }

  condition {
    path_pattern {
      values = ["/api/*"]
    }
  }
}

resource "aws_lb_listener" "https" {
  count             = var.acm_certificate_arn != "" ? 1 : 0
  load_balancer_arn = aws_lb.this.arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = var.acm_certificate_arn

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.frontend.arn
  }
}

resource "aws_lb_listener_rule" "api_https" {
  count        = var.acm_certificate_arn != "" ? 1 : 0
  listener_arn = aws_lb_listener.https[0].arn
  priority     = 10

  action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api.arn
  }

  condition {
    path_pattern {
      values = ["/api/*"]
    }
  }
}

# --- Task Definitions ---

resource "aws_ecs_task_definition" "api" {
  family                   = "${var.name_prefix}-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "1024"
  memory                   = "2048"
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.api_task.arn

  container_definitions = jsonencode([
    {
      name         = "api"
      image        = "${var.ecr_repository_urls["api"]}:${var.image_tag}"
      essential    = true
      portMappings = [{ containerPort = 8000, protocol = "tcp" }]
      environment = [
        { name = "RAG_ENV", value = "aws" },
        { name = "RAG_AWS_REGION", value = var.aws_region },
        { name = "RAG_S3_BUCKET", value = var.s3_bucket_name },
        { name = "RAG_SQS_QUEUE_URL", value = var.sqs_queue_url },
        { name = "RAG_SQS_DLQ_URL", value = var.sqs_dlq_url },
        { name = "RAG_QDRANT_URL", value = local.qdrant_url },
        { name = "RAG_QDRANT_COLLECTION", value = "chunks_titan_v2_512" },
        { name = "RAG_EMBEDDING_MODEL", value = var.bedrock_embedding_model_id },
        { name = "RAG_EMBEDDING_DIM", value = "512" },
        { name = "RAG_BEDROCK_EMBEDDING_REGION", value = var.bedrock_region },
        { name = "RAG_BEDROCK_MODEL_ID", value = var.bedrock_model_id },
        { name = "RAG_BEDROCK_HELPER_MODEL_ID", value = var.bedrock_helper_model_id },
        { name = "RAG_LLM_REASONING_EFFORT", value = var.llm_reasoning_effort },
        { name = "RAG_LLM_MAX_TOKENS", value = "4096" },
        { name = "RAG_BEDROCK_REGION", value = var.bedrock_region },
        { name = "RAG_RERANKER_MODEL", value = var.bedrock_rerank_model_id },
        { name = "RAG_BEDROCK_RERANK_REGION", value = var.bedrock_region },
        { name = "RAG_RETRIEVAL_CANDIDATES", value = "50" },
        { name = "RAG_RETRIEVAL_TOP_K", value = "10" },
        { name = "RAG_SCORE_THRESHOLD", value = "0.05" },
        { name = "RAG_CONTEXT_TOKEN_BUDGET", value = "6000" },
        { name = "RAG_DB_POOL_SIZE", value = "5" },
        { name = "RAG_DB_MAX_OVERFLOW", value = "5" },
        { name = "RAG_ADMIN_EMAIL", value = var.admin_email },
      ]
      secrets = [
        { name = "RAG_DATABASE_URL", valueFrom = var.database_url_secret_arn },
        { name = "RAG_JWT_SECRET", valueFrom = "${var.app_secrets_arn}:jwt_secret::" },
        { name = "RAG_ADMIN_PASSWORD", valueFrom = "${var.app_secrets_arn}:admin_password::" },
        { name = "RAG_QDRANT_API_KEY", valueFrom = "${var.app_secrets_arn}:qdrant_api_key::" },
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.api.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "api"
        }
      }
    }
  ])

  lifecycle {
    precondition {
      condition     = can(regex("^https://.+", local.qdrant_url))
      error_message = "qdrant_url must be a valid https:// Qdrant Cloud endpoint URL (set GitHub Actions variable TF_VAR_QDRANT_URL or local terraform.tfvars)."
    }
  }
}

resource "aws_ecs_task_definition" "worker" {
  family                   = "${var.name_prefix}-worker"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "2048"
  memory                   = "8192"
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.worker_task.arn

  container_definitions = jsonencode([
    {
      name      = "worker"
      image     = "${var.ecr_repository_urls["worker"]}:${var.image_tag}"
      essential = true
      environment = [
        { name = "RAG_ENV", value = "aws" },
        { name = "RAG_AWS_REGION", value = var.aws_region },
        { name = "RAG_S3_BUCKET", value = var.s3_bucket_name },
        { name = "RAG_SQS_QUEUE_URL", value = var.sqs_queue_url },
        { name = "RAG_SQS_DLQ_URL", value = var.sqs_dlq_url },
        { name = "RAG_QDRANT_URL", value = local.qdrant_url },
        { name = "RAG_QDRANT_COLLECTION", value = "chunks_titan_v2_512" },
        { name = "RAG_EMBEDDING_MODEL", value = var.bedrock_embedding_model_id },
        { name = "RAG_EMBEDDING_DIM", value = "512" },
        { name = "RAG_BEDROCK_EMBEDDING_REGION", value = var.bedrock_region },
        { name = "RAG_DB_POOL_SIZE", value = "2" },
        { name = "RAG_DB_MAX_OVERFLOW", value = "2" },
      ]
      secrets = [
        { name = "RAG_DATABASE_URL", valueFrom = var.database_url_secret_arn },
        { name = "RAG_QDRANT_API_KEY", valueFrom = "${var.app_secrets_arn}:qdrant_api_key::" },
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.worker.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "worker"
        }
      }
    }
  ])

  lifecycle {
    precondition {
      condition     = can(regex("^https://.+", local.qdrant_url))
      error_message = "qdrant_url must be a valid https:// Qdrant Cloud endpoint URL (set GitHub Actions variable TF_VAR_QDRANT_URL or local terraform.tfvars)."
    }
  }
}

resource "aws_ecs_task_definition" "frontend" {
  family                   = "${var.name_prefix}-frontend"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "512"
  memory                   = "1024"
  execution_role_arn       = aws_iam_role.ecs_execution.arn

  container_definitions = jsonencode([
    {
      name         = "frontend"
      image        = "${var.ecr_repository_urls["frontend"]}:${var.image_tag}"
      essential    = true
      portMappings = [{ containerPort = 8501, protocol = "tcp" }]
      environment = [
        {
          name  = "RAG_API_BASE_URL"
          value = "${var.acm_certificate_arn != "" ? "https" : "http"}://${aws_lb.this.dns_name}/api/v1"
        },
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.frontend.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "frontend"
        }
      }
    }
  ])
}

# --- ECS Services ---

resource "aws_ecs_service" "api" {
  name                              = "${var.name_prefix}-api"
  cluster                           = aws_ecs_cluster.this.id
  task_definition                   = aws_ecs_task_definition.api.arn
  desired_count                     = 1
  force_delete                      = true
  health_check_grace_period_seconds = 90

  capacity_provider_strategy {
    capacity_provider = "FARGATE"
    weight            = 100
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = var.public_subnet_ids
    security_groups  = [var.ecs_api_sg_id]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = "api"
    container_port   = 8000
  }

  depends_on = [aws_lb_listener.http, aws_ecs_cluster_capacity_providers.this]
}

resource "aws_ecs_service" "frontend" {
  name                              = "${var.name_prefix}-frontend"
  cluster                           = aws_ecs_cluster.this.id
  task_definition                   = aws_ecs_task_definition.frontend.arn
  desired_count                     = 1
  force_delete                      = true
  health_check_grace_period_seconds = 60

  capacity_provider_strategy {
    capacity_provider = "FARGATE"
    weight            = 100
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = var.public_subnet_ids
    security_groups  = [var.ecs_frontend_sg_id]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.frontend.arn
    container_name   = "frontend"
    container_port   = 8501
  }

  depends_on = [aws_lb_listener.http, aws_ecs_cluster_capacity_providers.this]
}

resource "aws_ecs_service" "worker" {
  name            = "${var.name_prefix}-worker"
  cluster         = aws_ecs_cluster.this.id
  task_definition = aws_ecs_task_definition.worker.arn
  desired_count   = 0
  force_delete    = true

  capacity_provider_strategy {
    capacity_provider = "FARGATE_SPOT"
    weight            = 100
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = var.public_subnet_ids
    security_groups  = [var.ecs_worker_sg_id]
    assign_public_ip = true
  }

  lifecycle {
    ignore_changes = [desired_count]
  }

  depends_on = [aws_ecs_cluster_capacity_providers.this]
}

# --- Auto-scale Ingestion Worker on SQS FIFO Queue Depth (0 -> worker_max_count) ---

resource "aws_appautoscaling_target" "worker" {
  max_capacity       = var.worker_max_count
  min_capacity       = 0
  resource_id        = "service/${aws_ecs_cluster.this.name}/${aws_ecs_service.worker.name}"
  scalable_dimension = "ecs:service:DesiredCount"
  service_namespace  = "ecs"
}

resource "aws_appautoscaling_policy" "worker_scale_out" {
  name               = "${var.name_prefix}-worker-scale-out"
  policy_type        = "StepScaling"
  resource_id        = aws_appautoscaling_target.worker.resource_id
  scalable_dimension = aws_appautoscaling_target.worker.scalable_dimension
  service_namespace  = aws_appautoscaling_target.worker.service_namespace

  step_scaling_policy_configuration {
    adjustment_type         = "ChangeInCapacity"
    cooldown                = 60
    metric_aggregation_type = "Maximum"

    step_adjustment {
      metric_interval_lower_bound = 0
      scaling_adjustment          = 1
    }
  }
}

resource "aws_appautoscaling_policy" "worker_scale_in" {
  name               = "${var.name_prefix}-worker-scale-in"
  policy_type        = "StepScaling"
  resource_id        = aws_appautoscaling_target.worker.resource_id
  scalable_dimension = aws_appautoscaling_target.worker.scalable_dimension
  service_namespace  = aws_appautoscaling_target.worker.service_namespace

  step_scaling_policy_configuration {
    adjustment_type         = "ExactCapacity"
    cooldown                = 300
    metric_aggregation_type = "Maximum"

    step_adjustment {
      metric_interval_upper_bound = 0
      scaling_adjustment          = 0
    }
  }
}

resource "aws_cloudwatch_metric_alarm" "sqs_scale_out" {
  alarm_name          = "${var.name_prefix}-sqs-depth-high"
  comparison_operator = "GreaterThanOrEqualToThreshold"
  evaluation_periods  = 1
  metric_name         = "ApproximateNumberOfMessagesVisible"
  namespace           = "AWS/SQS"
  period              = 60
  statistic           = "Maximum"
  threshold           = 1
  dimensions          = { QueueName = var.sqs_queue_name }
  alarm_actions       = [aws_appautoscaling_policy.worker_scale_out.arn]
}

resource "aws_cloudwatch_metric_alarm" "sqs_scale_in" {
  alarm_name          = "${var.name_prefix}-sqs-depth-empty"
  alarm_description   = "Scale worker to 0 only when both visible and in-flight SQS messages are 0 for 10 min"
  comparison_operator = "LessThanOrEqualToThreshold"
  evaluation_periods  = 10
  threshold           = 0
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_appautoscaling_policy.worker_scale_in.arn]

  metric_query {
    id          = "total_backlog"
    expression  = "visible + inflight"
    label       = "Total SQS Messages (Visible + In-Flight)"
    return_data = true
  }

  metric_query {
    id = "visible"
    metric {
      metric_name = "ApproximateNumberOfMessagesVisible"
      namespace   = "AWS/SQS"
      period      = 60
      stat        = "Maximum"
      dimensions  = { QueueName = var.sqs_queue_name }
    }
  }

  metric_query {
    id = "inflight"
    metric {
      metric_name = "ApproximateNumberOfMessagesNotVisible"
      namespace   = "AWS/SQS"
      period      = 60
      stat        = "Maximum"
      dimensions  = { QueueName = var.sqs_queue_name }
    }
  }
}

output "alb_dns_name" { value = aws_lb.this.dns_name }
output "alb_arn_suffix" { value = aws_lb.this.arn_suffix }
output "ecs_cluster_name" { value = aws_ecs_cluster.this.name }
