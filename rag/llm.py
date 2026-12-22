"""LangChain AWS ChatBedrockConverse factory, usage extraction, and retry/error helpers."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError
from langchain_aws import ChatBedrockConverse
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs

from backend.config import Settings

logger = logging.getLogger(__name__)

_NON_RETRYABLE_BEDROCK_CODES = frozenset(
    {
        "AccessDeniedException",
        "ValidationException",
        "ResourceNotFoundException",
        "UnrecognizedClientException",
    }
)


class LLMUnavailableError(RuntimeError):
    """Raised when Amazon Bedrock is throttled, unreachable, misconfigured, or timing out."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class _TokenEmissionTracker(AsyncCallbackHandler):
    """Tracks whether any non-empty token was emitted so retries never duplicate streamed output."""

    def __init__(self) -> None:
        self.emitted_tokens = False

    async def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: Any = None,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        del chunk, run_id, parent_run_id, tags, kwargs
        if token:
            self.emitted_tokens = True


def extract_message_text(message: BaseMessage | AIMessageChunk) -> str:
    """Safely extract plain text from a LangChain BaseMessage or AIMessageChunk."""
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return str(content)


def extract_usage_tokens(
    message: BaseMessage | AIMessageChunk | None,
) -> tuple[int | None, int | None]:
    """Read standardized LangChain usage_metadata (input_tokens, output_tokens)."""
    if message is None:
        return None, None
    usage = getattr(message, "usage_metadata", None)
    if not isinstance(usage, dict):
        return None, None
    prompt_tokens = usage.get("input_tokens")
    completion_tokens = usage.get("output_tokens")
    return (
        int(prompt_tokens) if prompt_tokens is not None else None,
        int(completion_tokens) if completion_tokens is not None else None,
    )


def _find_client_error(exc: Exception) -> ClientError | None:
    if isinstance(exc, ClientError):
        return exc
    cause = exc.__cause__
    if isinstance(cause, ClientError):
        return cause
    return None


def bedrock_error_to_unavailable(exc: Exception, model_id: str) -> LLMUnavailableError:
    """Translate botocore / ChatBedrockConverse failures into actionable LLMUnavailableError."""
    if isinstance(exc, LLMUnavailableError):
        return exc

    client_err = _find_client_error(exc)
    if client_err is not None:
        err = client_err.response.get("Error", {})
        code = str(err.get("Code", "ClientError"))
        detail = str(err.get("Message", client_err))
        retryable = code not in _NON_RETRYABLE_BEDROCK_CODES
        hint = ""
        if code == "ValidationException" and "operation not allowed" in detail.lower():
            hint = (
                " (AWS account verification may still be pending, or model access / IAM "
                "bedrock:InvokeModel permissions are not enabled in this region.)"
            )
        return LLMUnavailableError(
            f"Amazon Bedrock ({model_id}) request failed ({code}): {detail}{hint}",
            retryable=retryable,
        )

    if isinstance(exc, BotoCoreError):
        return LLMUnavailableError(
            f"Amazon Bedrock ({model_id}) is currently unavailable: {exc}",
            retryable=True,
        )

    return LLMUnavailableError(
        "The language model (Amazon Bedrock) is currently unavailable or throttled. "
        "Please try again shortly.",
        retryable=True,
    )


def build_bedrock_llm(
    settings: Settings,
    *,
    client: Any | None = None,
) -> ChatBedrockConverse:
    """Build a LangChain ChatBedrockConverse instance configured from Settings."""
    timeout_s = float(settings.llm_timeout_s)
    kwargs: dict[str, Any] = {
        "model_id": settings.bedrock_model_id,
        "region_name": settings.effective_bedrock_region,
        "temperature": settings.llm_temperature,
        "top_p": settings.llm_top_p,
        "max_tokens": settings.llm_max_tokens,
        # us.amazon.nova-micro-v1:0 supports ConverseStream natively; keep False for overrides.
        "disable_streaming": False,
        "config": BotoConfig(
            connect_timeout=min(timeout_s, 15.0),
            read_timeout=timeout_s,
            retries={"max_attempts": 1, "mode": "standard"},
        ),
    }
    if client is not None:
        kwargs["client"] = client
    return ChatBedrockConverse(**kwargs)


def _merge_tracker_config(
    config: RunnableConfig | None,
    tracker: _TokenEmissionTracker,
) -> RunnableConfig:
    return merge_configs(config, RunnableConfig(callbacks=[tracker]))


async def invoke_chat_model_with_retry(
    llm: BaseChatModel,
    prompt_input: Any,
    *,
    max_attempts: int = 3,
    timeout_s: float = 60.0,
    config: RunnableConfig | None = None,
) -> tuple[str, int | None, int | None]:
    """Invoke a LangChain BaseChatModel with bounded exponential backoff on transient failures.

    Forwarding ``config`` lets LangGraph's ``stream_mode="messages"`` intercept streaming tokens
    natively. Retries stop immediately if any token has already been emitted to the stream.
    """
    model_id = str(getattr(llm, "model_id", None) or getattr(llm, "model", None) or "bedrock")
    last_err: LLMUnavailableError | None = None

    for attempt in range(1, max_attempts + 1):
        tracker = _TokenEmissionTracker()
        call_config = _merge_tracker_config(config, tracker)
        try:
            response = await asyncio.wait_for(
                llm.ainvoke(prompt_input, config=call_config),
                timeout=timeout_s,
            )
            text = extract_message_text(response).strip()
            prompt_tokens, completion_tokens = extract_usage_tokens(response)
            return text, prompt_tokens, completion_tokens
        except Exception as exc:
            translated = bedrock_error_to_unavailable(exc, model_id)
            last_err = translated
            if not translated.retryable or tracker.emitted_tokens:
                raise translated from exc
            if attempt < max_attempts:
                backoff = min(1.0 * (2 ** (attempt - 1)), 6.0)
                logger.warning(
                    "Amazon Bedrock call failed (attempt %d/%d): %s; retrying in %.1fs",
                    attempt,
                    max_attempts,
                    translated,
                    backoff,
                )
                await asyncio.sleep(backoff)

    assert last_err is not None
    raise last_err
