#!/usr/bin/env bash
# ==============================================================================
# One-Time Bootstrap: Remote Terraform State S3 Bucket (Native S3 Locking)
# Creates and hardens the S3 bucket referenced by infrastructure/terraform/providers.tf.
# Safe to re-run (idempotent). Kept outside Terraform state so destroy never removes it.
# ==============================================================================
set -euo pipefail

STATE_BUCKET="${TF_STATE_BUCKET:-rag-platform-tfstate-070008302468-us-west-2}"
AWS_REGION="${RAG_AWS_REGION:-us-west-2}"

echo "[bootstrap-state] Ensuring S3 bucket '${STATE_BUCKET}' in ${AWS_REGION}..."
if aws s3api head-bucket --bucket "${STATE_BUCKET}" 2>/dev/null; then
  echo "[bootstrap-state] Bucket '${STATE_BUCKET}' already exists; enforcing security settings..."
else
  if [ "${AWS_REGION}" = "us-east-1" ]; then
    aws s3api create-bucket \
      --bucket "${STATE_BUCKET}" \
      --region "${AWS_REGION}"
  else
    aws s3api create-bucket \
      --bucket "${STATE_BUCKET}" \
      --region "${AWS_REGION}" \
      --create-bucket-configuration LocationConstraint="${AWS_REGION}"
  fi
  echo "[bootstrap-state] Created bucket '${STATE_BUCKET}'."
fi

echo "[bootstrap-state] Blocking all public access..."
aws s3api put-public-access-block \
  --bucket "${STATE_BUCKET}" \
  --public-access-block-configuration \
    "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true"

echo "[bootstrap-state] Enabling versioning..."
aws s3api put-bucket-versioning \
  --bucket "${STATE_BUCKET}" \
  --versioning-configuration Status=Enabled

echo "[bootstrap-state] Enabling default SSE-S3 (AES256) encryption..."
aws s3api put-bucket-encryption \
  --bucket "${STATE_BUCKET}" \
  --server-side-encryption-configuration '{
    "Rules": [
      {
        "ApplyServerSideEncryptionByDefault": {
          "SSEAlgorithm": "AES256"
        },
        "BucketKeyEnabled": true
      }
    ]
  }'

echo "[bootstrap-state] Enforcing TLS-only (HTTPS) bucket policy..."
aws s3api put-bucket-policy \
  --bucket "${STATE_BUCKET}" \
  --policy "{
    \"Version\": \"2012-10-17\",
    \"Statement\": [
      {
        \"Sid\": \"DenyInsecureTransport\",
        \"Effect\": \"Deny\",
        \"Principal\": \"*\",
        \"Action\": \"s3:*\",
        \"Resource\": [
          \"arn:aws:s3:::${STATE_BUCKET}\",
          \"arn:aws:s3:::${STATE_BUCKET}/*\"
        ],
        \"Condition\": {
          \"Bool\": {
            \"aws:SecureTransport\": \"false\"
          }
        }
      }
    ]
  }"

echo "[bootstrap-state] Setting lifecycle cleanup for noncurrent state versions (30d)..."
aws s3api put-bucket-lifecycle-configuration \
  --bucket "${STATE_BUCKET}" \
  --lifecycle-configuration '{
    "Rules": [
      {
        "ID": "expire-old-state-versions",
        "Status": "Enabled",
        "Filter": {},
        "NoncurrentVersionExpiration": {
          "NoncurrentDays": 30
        },
        "AbortIncompleteMultipartUpload": {
          "DaysAfterInitiation": 7
        }
      }
    ]
  }'

echo "[bootstrap-state] Done. Remote state bucket '${STATE_BUCKET}' is ready."
