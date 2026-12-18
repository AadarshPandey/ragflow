# ==============================================================================
# Messaging Module: Amazon SQS FIFO Queue + FIFO Dead-Letter Queue
# ==============================================================================

variable "name_prefix" { type = string }

resource "aws_sqs_queue" "dlq" {
  name                        = "${var.name_prefix}-ingestion-dlq.fifo"
  fifo_queue                  = true
  content_based_deduplication = false
  message_retention_seconds   = 1209600 # 14 days
  sqs_managed_sse_enabled     = true
}

resource "aws_sqs_queue" "ingestion" {
  name                        = "${var.name_prefix}-ingestion.fifo"
  fifo_queue                  = true
  content_based_deduplication = false
  visibility_timeout_seconds  = 120
  receive_wait_time_seconds   = 20
  message_retention_seconds   = 345600 # 4 days
  sqs_managed_sse_enabled     = true

  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.dlq.arn
    maxReceiveCount     = 3
  })
}

output "queue_url" { value = aws_sqs_queue.ingestion.url }
output "queue_arn" { value = aws_sqs_queue.ingestion.arn }
output "queue_name" { value = aws_sqs_queue.ingestion.name }
output "dlq_url" { value = aws_sqs_queue.dlq.url }
output "dlq_arn" { value = aws_sqs_queue.dlq.arn }
output "dlq_name" { value = aws_sqs_queue.dlq.name }
