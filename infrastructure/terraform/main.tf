# ==============================================================================
# Root Terraform Composition — RAG Platform (All-in AWS + INR 100 Cap)
# ==============================================================================

locals {
  name_prefix    = "${var.project_name}-${var.environment}"
  bedrock_region = var.bedrock_region != "" ? var.bedrock_region : var.aws_region
}

module "networking" {
  source      = "./modules/networking"
  name_prefix = local.name_prefix
  vpc_cidr    = var.vpc_cidr
  aws_region  = var.aws_region
}

module "storage" {
  source      = "./modules/storage"
  name_prefix = local.name_prefix
}

module "messaging" {
  source      = "./modules/messaging"
  name_prefix = local.name_prefix
}

module "secrets" {
  source      = "./modules/secrets"
  name_prefix = local.name_prefix
}

module "database" {
  source             = "./modules/database"
  name_prefix        = local.name_prefix
  private_subnet_ids = module.networking.private_subnet_ids
  rds_sg_id          = module.networking.rds_sg_id
  instance_class     = var.db_instance_class
}

module "qdrant" {
  source                  = "./modules/qdrant"
  name_prefix             = local.name_prefix
  aws_region              = var.aws_region
  subnet_id               = module.networking.public_subnet_ids[0]
  qdrant_sg_id            = module.networking.qdrant_sg_id
  qdrant_instance_type    = var.qdrant_instance_type
  qdrant_shutdown_minutes = var.qdrant_shutdown_minutes
  s3_bucket_name          = module.storage.s3_bucket_name
  s3_bucket_arn           = module.storage.s3_bucket_arn
  app_secrets_arn         = module.secrets.app_secrets_arn
}

module "ecs" {
  source                  = "./modules/ecs"
  name_prefix             = local.name_prefix
  aws_region              = var.aws_region
  vpc_id                  = module.networking.vpc_id
  public_subnet_ids       = module.networking.public_subnet_ids
  alb_sg_id               = module.networking.alb_sg_id
  ecs_api_sg_id           = module.networking.ecs_api_sg_id
  ecs_frontend_sg_id      = module.networking.ecs_frontend_sg_id
  ecs_worker_sg_id        = module.networking.ecs_worker_sg_id
  ecr_repository_urls     = module.storage.ecr_repository_urls
  image_tag               = var.image_tag
  s3_bucket_name          = module.storage.s3_bucket_name
  s3_bucket_arn           = module.storage.s3_bucket_arn
  sqs_queue_url           = module.messaging.queue_url
  sqs_queue_arn           = module.messaging.queue_arn
  sqs_queue_name          = module.messaging.queue_name
  sqs_dlq_url             = module.messaging.dlq_url
  sqs_dlq_arn             = module.messaging.dlq_arn
  database_url_secret_arn = module.database.database_url_secret_arn
  app_secrets_arn         = module.secrets.app_secrets_arn
  qdrant_private_ip       = module.qdrant.qdrant_private_ip
  bedrock_model_id        = var.bedrock_model_id
  bedrock_region          = local.bedrock_region
  admin_email             = var.admin_email
  worker_max_count        = var.worker_max_count
  acm_certificate_arn     = var.acm_certificate_arn
}

module "observability" {
  source           = "./modules/observability"
  name_prefix      = local.name_prefix
  aws_region       = var.aws_region
  sqs_queue_name   = module.messaging.queue_name
  sqs_dlq_name     = module.messaging.dlq_name
  alb_arn_suffix   = module.ecs.alb_arn_suffix
  budget_limit_usd = var.budget_limit_usd
  alert_email      = var.alert_email
}
