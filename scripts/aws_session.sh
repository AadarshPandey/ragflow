#!/usr/bin/env bash
# ==============================================================================
# AWS <= 3-Hour Session Manager ($1.15 USD Budget Guardrail)
# Canonical Terraform lifecycle entrypoint:
#   ./scripts/aws_session.sh bootstrap-ecr   # Create ECR repos first & push images
#   ./scripts/aws_session.sh plan            # Preview Terraform execution plan
#   ./scripts/aws_session.sh up              # Provision full budget AWS stack
#   ./scripts/aws_session.sh down            # Destroy all AWS resources cleanly ($0 idle)
#   ./scripts/aws_session.sh status          # Print ALB URL, Bedrock model, & budget config
# ==============================================================================
set -euo pipefail

TF_DIR="infrastructure/terraform"
AWS_REGION="${RAG_AWS_REGION:-us-west-2}"
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD 2>/dev/null || echo latest)}"

cmd="${1:-help}"

case "$cmd" in
  bootstrap-ecr)
    echo "[aws-session] Provisioning ECR repositories first..."
    terraform -chdir="$TF_DIR" init -reconfigure
    terraform -chdir="$TF_DIR" apply -target=module.storage -auto-approve

    ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
    aws ecr get-login-password --region "$AWS_REGION" | \
      docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

    API_REPO=$(terraform -chdir="$TF_DIR" output -json ecr_repository_urls | jq -r .api)
    WORKER_REPO=$(terraform -chdir="$TF_DIR" output -json ecr_repository_urls | jq -r .worker)
    FRONTEND_REPO=$(terraform -chdir="$TF_DIR" output -json ecr_repository_urls | jq -r .frontend)

    echo "[aws-session] Building & pushing linux/amd64 images tagged '${IMAGE_TAG}'..."
    docker build --platform linux/amd64 --network=host -f infrastructure/Dockerfile.api -t "${API_REPO}:${IMAGE_TAG}" .
    docker build --platform linux/amd64 --network=host -f infrastructure/Dockerfile.worker -t "${WORKER_REPO}:${IMAGE_TAG}" .
    docker build --platform linux/amd64 --network=host -f infrastructure/Dockerfile.frontend -t "${FRONTEND_REPO}:${IMAGE_TAG}" .

    docker push "${API_REPO}:${IMAGE_TAG}"
    docker push "${WORKER_REPO}:${IMAGE_TAG}"
    docker push "${FRONTEND_REPO}:${IMAGE_TAG}"
    echo "[aws-session] Images pushed successfully. Run: IMAGE_TAG=${IMAGE_TAG} ./scripts/aws_session.sh up"
    ;;

  plan)
    echo "[aws-session] Previewing Terraform plan (image_tag=${IMAGE_TAG})..."
    terraform -chdir="$TF_DIR" init -reconfigure
    terraform -chdir="$TF_DIR" plan -var="image_tag=${IMAGE_TAG}"
    ;;

  up)
    echo "[aws-session] Deploying AWS RAG Platform (Amazon Bedrock + Fargate Spot + Managed Qdrant Cloud)..."
    terraform -chdir="$TF_DIR" init -reconfigure
    terraform -chdir="$TF_DIR" apply -var="image_tag=${IMAGE_TAG}"
    echo ""
    echo "==================================================================="
    echo " REMINDER: Budget cap is $1.15 USD for max 3 hours."
    echo " Run './scripts/aws_session.sh down' immediately after your demo!"
    echo "==================================================================="
    terraform -chdir="$TF_DIR" output
    ;;

  down)
    echo "[aws-session] Tearing down ALL AWS resources to guarantee $0 idle charges..."
    terraform -chdir="$TF_DIR" init -reconfigure
    terraform -chdir="$TF_DIR" destroy
    echo "[aws-session] Teardown complete. (External Qdrant Cloud Free Cluster is preserved at \$0 idle.)"
    ;;

  status)
    terraform -chdir="$TF_DIR" output
    ;;

  *)
    echo "Usage: $0 {bootstrap-ecr|plan|up|down|status}"
    exit 1
    ;;
esac
