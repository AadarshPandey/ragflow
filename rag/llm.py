"""Amazon Bedrock Converse / ConverseStream client and retry/timeout wrappers."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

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


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized non-streaming chat completion response."""

    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMClientProtocol(Protocol):
    """Minimal async interface implemented by BedrockClient and test fakes."""

    async def acomplete(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> LLMResponse: ...

    def astream(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> AsyncIterator[str]: ...


def format_converse_messages(
    messages: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Convert OpenAI-style chat messages to Bedrock Converse system + alternating messages."""
    system_blocks: list[dict[str, str]] = []
    converse_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "").strip().lower()
        text = msg.get("content", "").strip()
        if not text:
            continue

        if role == "system":
            system_blocks.append({"text": text})
            continue

        if role not in {"user", "assistant"}:
            role = "user"

        # Bedrock Converse requires the conversation to start with a user turn.
        if not converse_messages and role == "assistant":
            continue

        if converse_messages and converse_messages[-1]["role"] == role:
            converse_messages[-1]["content"].append({"text": text})
        else:
            converse_messages.append({"role": role, "content": [{"text": text}]})

    if not converse_messages:
        raise ValueError("At least one non-empty user message is required for Bedrock Converse.")

    return system_blocks, converse_messages


def _bedrock_error_to_unavailable(exc: Exception, model_id: str) -> LLMUnavailableError:
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        code = str(err.get("Code", "ClientError"))
        detail = str(err.get("Message", exc))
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
    return LLMUnavailableError(
        f"Amazon Bedrock ({model_id}) is currently unavailable: {exc}",
        retryable=True,
    )


class BedrockClient:
    """Async wrapper over boto3 bedrock-runtime Converse and ConverseStream APIs."""

    def __init__(
        self,
        *,
        model_id: str = "google.gemma-3-4b-it",
        region_name: str = "us-east-1",
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 768,
        timeout_s: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self._model_id = model_id
        self._temperature = temperature
        self._top_p = top_p
        self._max_tokens = max_tokens

        if client is not None:
            self._client = client
        else:
            self._client = boto3.client(
                "bedrock-runtime",
                region_name=region_name,
                config=BotoConfig(
                    connect_timeout=min(timeout_s, 15.0),
                    read_timeout=timeout_s,
                    retries={"max_attempts": 1, "mode": "standard"},
                ),
            )

    def _build_request(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        system_blocks, converse_messages = format_converse_messages(messages)
        kwargs: dict[str, Any] = {
            "modelId": self._model_id,
            "messages": converse_messages,
            "inferenceConfig": {
                "maxTokens": self._max_tokens,
                "temperature": self._temperature,
                "topP": self._top_p,
            },
        }
        if system_blocks:
            kwargs["system"] = system_blocks
        return kwargs

    async def acomplete(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        """Request a single non-streaming completion from Amazon Bedrock Converse."""
        del timeout_s  # enforced by asyncio.wait_for and botocore read_timeout
        kwargs = self._build_request(messages)

        def _call() -> dict[str, Any]:
            return dict(self._client.converse(**kwargs))

        try:
            resp = await asyncio.to_thread(_call)
        except (ClientError, BotoCoreError) as exc:
            raise _bedrock_error_to_unavailable(exc, self._model_id) from exc

        output_blocks = resp.get("output", {}).get("message", {}).get("content", [])
        content = "".join(
            str(block["text"])
            for block in output_blocks
            if isinstance(block, dict) and "text" in block
        )
        usage = resp.get("usage") or {}
        prompt_tokens = usage.get("inputTokens")
        completion_tokens = usage.get("outputTokens")
        return LLMResponse(
            content=content,
            prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            completion_tokens=int(completion_tokens) if completion_tokens is not None else None,
        )

    async def astream(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> AsyncIterator[str]:
        """Stream text deltas from Bedrock ConverseStream via a worker thread and asyncio.Queue."""
        del timeout_s  # enforced by asyncio.timeout in stream_llm_tokens and botocore read_timeout
        kwargs = self._build_request(messages)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        stop_event = threading.Event()

        def _worker() -> None:
            stream_obj: Any = None
            try:
                resp = self._client.converse_stream(**kwargs)
                stream_obj = resp.get("stream")
                if stream_obj is not None:
                    for event in stream_obj:
                        if stop_event.is_set():
                            break
                        delta = event.get("contentBlockDelta", {}).get("delta", {}).get("text")
                        if isinstance(delta, str) and delta:
                            loop.call_soon_threadsafe(queue.put_nowait, ("token", delta))
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
            except (ClientError, BotoCoreError) as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    ("error", _bedrock_error_to_unavailable(exc, self._model_id)),
                )
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
            finally:
                close_fn = getattr(stream_obj, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        try:
            while True:
                kind, value = await queue.get()
                if kind == "token":
                    yield str(value)
                elif kind == "done":
                    break
                elif kind == "error":
                    raise value
        finally:
            stop_event.set()

    async def aclose(self) -> None:
        """No-op close hook for FastAPI lifespan compatibility with boto3 clients."""
        return None


def build_bedrock_client(settings: Settings) -> BedrockClient:
    """Create a BedrockClient configured from Settings."""
    return BedrockClient(
        model_id=settings.bedrock_model_id,
        region_name=settings.effective_bedrock_region,
        temperature=settings.llm_temperature,
        top_p=settings.llm_top_p,
        max_tokens=settings.llm_max_tokens,
        timeout_s=float(settings.llm_timeout_s),
    )


async def invoke_llm_with_retry(
    llm: LLMClientProtocol,
    messages: list[dict[str, str]],
    *,
    max_attempts: int = 3,
    timeout_s: float = 60.0,
) -> tuple[str, int | None, int | None]:
    """Invoke Amazon Bedrock LLM with bounded exponential backoff on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = await asyncio.wait_for(
                llm.acomplete(messages, timeout_s=timeout_s),
                timeout=timeout_s,
            )
            return response.content.strip(), response.prompt_tokens, response.completion_tokens
        except LLMUnavailableError as exc:
            last_exc = exc
            if not exc.retryable:
                raise
            if attempt < max_attempts:
                backoff = min(1.0 * (2 ** (attempt - 1)), 6.0)
                logger.warning(
                    "Amazon Bedrock call failed (attempt %d/%d): %s; retrying in %.1fs",
                    attempt,
                    max_attempts,
                    exc,
                    backoff,
                )
                await asyncio.sleep(backoff)
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                backoff = min(1.0 * (2 ** (attempt - 1)), 6.0)
                logger.warning(
                    "Amazon Bedrock call failed (attempt %d/%d): %s; retrying in %.1fs",
                    attempt,
                    max_attempts,
                    exc,
                    backoff,
                )
                await asyncio.sleep(backoff)

    if isinstance(last_exc, LLMUnavailableError):
        raise last_exc
    raise LLMUnavailableError(
        "The language model (Amazon Bedrock) is currently unavailable or throttled. "
        "Please try again shortly."
    ) from last_exc


async def stream_llm_tokens(
    llm: LLMClientProtocol,
    messages: list[dict[str, str]],
    *,
    timeout_s: float = 90.0,
) -> AsyncIterator[str]:
    """Stream text tokens from the LLM, raising LLMUnavailableError on transport failures."""
    try:
        async with asyncio.timeout(timeout_s):
            async for token in llm.astream(messages, timeout_s=timeout_s):
                if token:
                    yield token
    except LLMUnavailableError:
        raise
    except Exception as exc:
        raise LLMUnavailableError(
            "The language model (Amazon Bedrock) is currently unavailable or throttled. "
            "Please try again shortly."
        ) from exc
