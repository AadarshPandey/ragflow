"""LangChain AWS ChatBedrockConverse factory (Nova 2 Lite + Nova Micro) and streaming helpers."""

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

_REASONING_BLOCK_TYPES = frozenset({"reasoning_content", "reasoningContent", "thinking"})


class LLMUnavailableError(RuntimeError):
    """Raised when Amazon Bedrock is throttled, unreachable, misconfigured, or timing out."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def _extract_visible_text_from_blocks(blocks: list[Any]) -> str:
    """Extract only visible text blocks, strictly filtering out reasoning/thinking blocks."""
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            block_type = block.get("type")
            if (
                block_type in _REASONING_BLOCK_TYPES
                or "reasoning_content" in block
                or "reasoningContent" in block
                or "thinking" in block
            ):
                continue
            if (block_type is None or block_type == "text") and isinstance(block.get("text"), str):
                parts.append(block["text"])
    return "".join(parts)


def _has_visible_text_token(token: str | list[str | dict[str, Any]]) -> bool:
    if isinstance(token, str):
        return bool(token)
    if isinstance(token, list):
        return bool(_extract_visible_text_from_blocks(token))
    return False


class _TokenEmissionTracker(AsyncCallbackHandler):
    """Tracks whether any visible text token was emitted so retries never duplicate output."""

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
        if _has_visible_text_token(token):
            self.emitted_tokens = True


def extract_message_text(message: BaseMessage | AIMessageChunk) -> str:
    """Extract visible plain text from a LangChain message/chunk, excluding reasoningContent."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _extract_visible_text_from_blocks(content)
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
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
    """Build primary Answer ChatBedrockConverse (Nova 2 Lite with optional extended reasoning)."""
    timeout_s = float(settings.llm_timeout_s)
    kwargs: dict[str, Any] = {
        "model_id": settings.bedrock_model_id,
        "region_name": settings.effective_bedrock_region,
        "temperature": settings.llm_temperature,
        "top_p": settings.llm_top_p,
        "max_tokens": settings.llm_max_tokens,
        "disable_streaming": False,
        "config": BotoConfig(
            connect_timeout=min(timeout_s, 15.0),
            read_timeout=timeout_s,
            retries={"max_attempts": 1, "mode": "standard"},
        ),
    }
    if settings.llm_reasoning_effort != "off" and "nova-2" in settings.bedrock_model_id.lower():
        kwargs["additional_model_request_fields"] = {
            "reasoningConfig": {
                "type": "enabled",
                "maxReasoningEffort": settings.llm_reasoning_effort,
            }
        }
    if client is not None:
        kwargs["client"] = client
    return ChatBedrockConverse(**kwargs)


def build_bedrock_helper_llm(
    settings: Settings,
    *,
    client: Any | None = None,
) -> ChatBedrockConverse:
    """Build fast deterministic Helper ChatBedrockConverse (Nova Micro) for planning & hop-check."""
    timeout_s = min(float(settings.llm_timeout_s), 25.0)
    kwargs: dict[str, Any] = {
        "model_id": settings.bedrock_helper_model_id,
        "region_name": settings.effective_bedrock_region,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": settings.helper_llm_max_tokens,
        "disable_streaming": False,
        "config": BotoConfig(
            connect_timeout=min(timeout_s, 10.0),
            read_timeout=timeout_s,
            retries={"max_attempts": 1, "mode": "standard"},
        ),
    }
    if client is not None:
        kwargs["client"] = client
    return ChatBedrockConverse(**kwargs)


def clone_llm_without_reasoning(llm: BaseChatModel) -> BaseChatModel | None:
    """Return a non-mutating copy of ChatBedrockConverse with reasoningConfig disabled.

    Used as a one-shot recovery path if extended reasoning consumes 100% of ``max_tokens``
    and leaves zero visible answer text after filtering ``reasoning_content`` blocks.
    """
    if not isinstance(llm, ChatBedrockConverse):
        return None
    extra = llm.additional_model_request_fields
    if not isinstance(extra, dict) or "reasoningConfig" not in extra:
        return None
    remaining = {k: v for k, v in extra.items() if k != "reasoningConfig"}
    return llm.model_copy(update={"additional_model_request_fields": remaining or None})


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
    natively. Retries stop immediately if any visible text token was already emitted.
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
