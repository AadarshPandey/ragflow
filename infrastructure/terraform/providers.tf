# ==============================================================================
# Terraform Version, Providers & Remote S3 State Backend (Native S3 Lockfile)
# Bootstrap the state bucket once via: ./scripts/bootstrap_state_bucket.sh
# Kept outside Terraform state so destroy workflows never delete their own state.
# ==============================================================================

terraform {
  required_version = ">= 1.11.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.89"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  backend "s3" {
    bucket       = "rag-platform-tfstate-070008302468-us-west-2"
    key          = "rag-platform/demo/terraform.tfstate"
    region       = "us-west-2"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = var.project_name
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}
