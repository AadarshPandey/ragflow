"""Unit & API tests for LangChain prompts/LLM/retriever, LangGraph RAGWorkflow, and Chat SSE."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from httpx import ASGITransport, AsyncClient
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
    Callbacks,
)
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field
from qdrant_client import QdrantClient
from sqlalchemy import text

from backend.config import Settings
from backend.main import create_app
from ingestion.chunker import DocumentChunk
from ingestion.indexer import DocumentIndexer
from rag.llm import (
    LLMUnavailableError,
    build_bedrock_llm,
    invoke_chat_model_with_retry,
)
from rag.prompts import (
    QA_PROMPT,
    REWRITE_PROMPT,
    build_numbered_context,
    format_citations,
    trim_chat_history,
)
from rag.reranker import RerankerUnavailableError
from rag.retriever import HybridRerankRetriever, deduplicate_documents
from rag.vector_store import RAGVectorStore
from rag.workflows.graph import RAGWorkflow
from tests.unit.test_vector_store import build_deterministic_fake_embeddings

pytestmark = pytest.mark.filterwarnings(
    "error::langchain_core._api.deprecation.LangChainDeprecationWarning"
)


class _FakeReranker(BaseDocumentCompressor):
    """Deterministic keyword-overlap LangChain BaseDocumentCompressor for unit/graph testing."""

    force_zero: bool = False
    fail_with_unavailable: bool = False
    top_n: int = 5
    score_threshold: float = 0.05
    calls: list[str] = Field(default_factory=list)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        del callbacks
        self.calls.append(query)
        if self.fail_with_unavailable:
            raise RerankerUnavailableError(
                "Amazon Bedrock Rerank (amazon.rerank-v1:0) is temporarily unavailable.",
                retryable=True,
            )
        if self.force_zero:
            return []
        q_tokens = set(query.lower().split())
        scored: list[Document] = []
        for doc in documents:
            c_tokens = set(doc.page_content.lower().split())
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            score = round(min(0.99, 0.3 + overlap * 0.7), 4)
            if score >= self.score_threshold:
                meta = dict(doc.metadata)
                meta["rerank_score"] = score
                scored.append(Document(page_content=doc.page_content, metadata=meta))
        scored.sort(key=lambda d: float(d.metadata.get("rerank_score", 0.0)), reverse=True)
        return scored[: self.top_n]


class _FakeChatModel(BaseChatModel):
    """Deterministic LangChain BaseChatModel fake supporting both sync invoke and token stream."""

    responses: list[str]
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-rag-chat"

    def _next_text(self) -> str:
        text_out = self.responses[self.cursor % len(self.responses)]
        self.cursor += 1
        return text_out

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        msg = AIMessage(
            content=self._next_text(),
            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        del messages, stop, kwargs
        words = self._next_text().split(" ")
        for idx, word in enumerate(words):
            piece = word if idx == len(words) - 1 else word + " "
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            )
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del messages, stop, kwargs
        words = self._next_text().split(" ")
        for idx, word in enumerate(words):
            piece = word if idx == len(words) - 1 else word + " "
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                await run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            )
        )


class _FailingChatModel(BaseChatModel):
    """LangChain BaseChatModel fake simulating Bedrock endpoint outages."""

    @property
    def _llm_type(self) -> str:
        return "failing-rag-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        raise ConnectionError("Amazon Bedrock runtime endpoint unreachable")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        raise ConnectionError("Amazon Bedrock runtime endpoint unreachable")


class _FakeBedrockRuntime:
    """Mock boto3 bedrock-runtime client supporting Converse and ConverseStream."""

    def __init__(self, stream_responses: list[list[str]] | None = None) -> None:
        self.converse_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self._stream_responses = stream_responses or [["Hello ", "world [1]."]]
        self._stream_idx = 0

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.converse_calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Answer "}, {"text": "[1]."}],
                }
            },
            "usage": {"inputTokens": 42, "outputTokens": 7, "totalTokens": 49},
        }

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.stream_calls.append(kwargs)
        if self.error is not None:
            raise self.error
        tokens = self._stream_responses[self._stream_idx % len(self._stream_responses)]
        self._stream_idx += 1
        events: list[dict[str, Any]] = [{"messageStart": {"role": "assistant"}}]
        for tok in tokens:
            events.append({"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": tok}}})
        events.append({"messageStop": {"stopReason": "end_turn"}})
        events.append(
            {"metadata": {"usage": {"inputTokens": 31, "outputTokens": 9, "totalTokens": 40}}}
        )
        return {"stream": events}


def _sample_docs() -> list[Document]:
    return [
        Document(
            page_content="Employees receive 20 days of annual paid leave per year.",
            metadata={
                "chunk_id": "c1",
                "document_id": "doc-1",
                "knowledge_base_id": "kb-1",
                "document_name": "handbook.pdf",
                "chunk_index": 0,
                "page_numbers": [4],
                "headings": ["HR", "Leave Policy"],
                "rrf_rank": 1,
                "rrf_score": 0.032,
                "rerank_score": 0.92,
            },
        ),
        Document(
            page_content="Error ERR-4012 indicates an expired JWT access token.",
            metadata={
                "chunk_id": "c2",
                "document_id": "doc-2",
                "knowledge_base_id": "kb-1",
                "document_name": "security.pdf",
                "chunk_index": 1,
                "page_numbers": [9],
                "headings": ["Auth"],
                "rrf_rank": 2,
                "rrf_score": 0.025,
                "rerank_score": 0.81,
            },
        ),
    ]


def test_rag_package_bans_classic_community_and_deprecated_langgraph_apis() -> None:
    """Enforce zero langchain-classic, langchain-community, or deprecated LangGraph APIs."""
    banned_tokens = (
        "langchain_classic",
        "langchain_community",
        "langgraph.prebuilt",
        "ChatBedrock(",
        "_graph.astream_events",
    )
    rag_files = sorted(Path("rag").rglob("*.py"))
    assert len(rag_files) >= 9
    for path in rag_files:
        source = path.read_text(encoding="utf-8")
        for token in banned_tokens:
            assert token not in source, f"Forbidden legacy/deprecated token {token!r} in {path}"


def test_prompts_templates_context_budget_and_citation_validation() -> None:
    docs = _sample_docs()
    ctx, included = build_numbered_context(docs, token_budget=2700)
    assert len(included) == 2
    assert "[1] (Source: handbook.pdf, p. 4 | Section: HR > Leave Policy)" in ctx
    assert "[2] (Source: security.pdf, p. 9 | Section: Auth)" in ctx

    # Valid citation + out-of-range marker [9] stripped cleanly
    cleaned, citations = format_citations(
        "Employees get 20 paid leave days [1]. Hallucinated source [9].",
        included,
        not_found_message="Not found.",
    )
    assert "[1]" in cleaned
    assert "[9]" not in cleaned
    assert len(citations) == 1
    assert citations[0]["document_name"] == "handbook.pdf"
    assert citations[0]["pages"] == [4]
    assert citations[0]["cited"] is True

    # Uncited substantive answer attaches top-3 consulted sources (cited=False)
    _, consulted = format_citations(
        "Employees receive 20 days of leave.",
        included,
        not_found_message="Not found.",
    )
    assert len(consulted) == 2
    assert all(c["cited"] is False for c in consulted)

    # Exact not-found message emits zero citations
    _, empty_cits = format_citations("Not found.", included, not_found_message="Not found.")
    assert empty_cits == []

    # LangChain trim_messages + merge_message_runs keeps recent turns starting on HumanMessage
    hist = [
        {"role": "assistant", "content": "leading assistant dropped"},
        *[
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
            for i in range(12)
        ],
    ]
    trimmed = trim_chat_history(hist, max_turns=2, token_budget=500)
    assert len(trimmed) == 4
    assert isinstance(trimmed[0], HumanMessage)
    assert trimmed[0].text == "msg 8"

    # ChatPromptTemplate formats valid LangChain messages for QA and Query Rewrite
    qa_msgs = QA_PROMPT.format_messages(
        not_found_message="Not found.",
        history=trimmed,
        context=ctx,
        question="How many days?",
    )
    assert qa_msgs[0].type == "system"
    assert "Never append or combine this sentence" in qa_msgs[0].text
    assert qa_msgs[-1].type == "human"
    rw_msgs = REWRITE_PROMPT.format_messages(
        transcript="User: What compensation for Sept 2026?",
        question="Who was Site Manager at INC-106?",
    )
    assert len(rw_msgs) == 2
    assert "return it verbatim" in rw_msgs[0].text
    assert "without copying dates, entities, or constraints" in rw_msgs[0].text

    # build_numbered_context preserves document relevance rank while restoring chunk_index order
    scrambled = [
        Document(
            page_content="Doc A middle section (chunk 2).",
            metadata={"document_id": "doc-a", "document_name": "a.txt", "chunk_index": 2},
        ),
        Document(
            page_content="Doc B later section (chunk 5).",
            metadata={"document_id": "doc-b", "document_name": "b.txt", "chunk_index": 5},
        ),
        Document(
            page_content="Doc A opening section (chunk 0).",
            metadata={"document_id": "doc-a", "document_name": "a.txt", "chunk_index": 0},
        ),
        Document(
            page_content="Doc B earlier section (chunk 1).",
            metadata={"document_id": "doc-b", "document_name": "b.txt", "chunk_index": 1},
        ),
    ]
    ordered_ctx, ordered_docs = build_numbered_context(scrambled, token_budget=2700)
    assert [(d.metadata["document_id"], d.metadata["chunk_index"]) for d in ordered_docs] == [
        ("doc-a", 0),
        ("doc-a", 2),
        ("doc-b", 1),
        ("doc-b", 5),
    ]
    assert ordered_ctx.index("Doc A opening") < ordered_ctx.index("Doc A middle")
    assert ordered_ctx.index("Doc A middle") < ordered_ctx.index("Doc B earlier")
    assert ordered_ctx.index("Doc B earlier") < ordered_ctx.index("Doc B later")


def test_deduplicate_documents_keeps_highest_rank() -> None:
    d1 = _sample_docs()[0]
    dup = Document(
        page_content="  Employees receive 20 days of annual paid leave per year.  ",
        metadata={
            "chunk_id": "c1-dup",
            "document_id": "doc-9",
            "knowledge_base_id": "kb-1",
            "document_name": "copy.pdf",
            "chunk_index": 0,
            "page_numbers": [1],
            "headings": [],
            "rrf_rank": 5,
            "rrf_score": 0.01,
        },
    )
    unique = deduplicate_documents([d1, dup])
    assert len(unique) == 1
    assert unique[0].metadata["chunk_id"] == "c1"


@pytest.mark.asyncio
async def test_chat_bedrock_converse_usage_streaming_and_errors() -> None:
    fake_boto = _FakeBedrockRuntime()
    settings = Settings(
        env="test",
        bedrock_model_id="us.amazon.nova-micro-v1:0",
        bedrock_region="us-west-2",
        llm_temperature=0.1,
        llm_top_p=0.9,
        llm_max_tokens=512,
    )
    llm = build_bedrock_llm(settings, client=fake_boto)
    assert llm.disable_streaming is False

    chat_msgs = QA_PROMPT.format_messages(
        not_found_message="Not found.",
        history=[],
        context="[1] (Source: a.pdf, p. 1)\nHi",
        question="Hi",
    )

    text_out, p_tok, c_tok = await invoke_chat_model_with_retry(llm, chat_msgs, max_attempts=1)
    assert text_out == "Answer [1]."
    assert (p_tok, c_tok) == (42, 7)
    assert fake_boto.converse_calls[0]["modelId"] == "us.amazon.nova-micro-v1:0"
    assert fake_boto.converse_calls[0]["inferenceConfig"]["maxTokens"] == 512

    # Native LangChain streaming via ConverseStream yields text chunks + usage_metadata
    chunks: list[str] = []
    usage_seen: dict[str, Any] = {}
    async for chunk in llm.astream(chat_msgs):
        if chunk.text:
            chunks.append(chunk.text)
        if chunk.usage_metadata:
            usage_seen = dict(chunk.usage_metadata)
    assert "".join(chunks) == "Hello world [1]."
    assert usage_seen.get("input_tokens") == 31
    assert usage_seen.get("output_tokens") == 9
    assert fake_boto.stream_calls[0]["modelId"] == "us.amazon.nova-micro-v1:0"

    # Non-retryable ValidationException ('Operation not allowed') includes diagnostic hint
    fake_boto.converse_calls.clear()
    fake_boto.error = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "Operation not allowed"}},
        "Converse",
    )
    with pytest.raises(LLMUnavailableError) as val_exc:
        await invoke_chat_model_with_retry(llm, chat_msgs, max_attempts=3)
    assert "Operation not allowed" in str(val_exc.value)
    assert "account verification" in str(val_exc.value).lower()
    assert len(fake_boto.converse_calls) == 1

    # Non-retryable AccessDeniedException fails fast without retries
    fake_boto.converse_calls.clear()
    fake_boto.error = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "Model access not enabled"}},
        "Converse",
    )
    with pytest.raises(LLMUnavailableError) as denied_exc:
        await invoke_chat_model_with_retry(llm, chat_msgs, max_attempts=3)
    assert "AccessDeniedException" in str(denied_exc.value)
    assert len(fake_boto.converse_calls) == 1


@pytest.mark.asyncio
async def test_langgraph_workflow_covers_all_branches_and_sse_token_isolation() -> None:
    settings = Settings(
        env="test", embedding_dim=8, qdrant_collection="test_graph", llm_max_retries=0
    )
    emb = build_deterministic_fake_embeddings(dim=8)
    store = RAGVectorStore(settings, embeddings=emb, client=QdrantClient(":memory:"))
    await store.ensure_collection()
    indexer = DocumentIndexer(store)

    kb_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    chunks = [
        DocumentChunk(
            chunk_index=0,
            text="Error code ERR-7711 means Qdrant disk utilization exceeded eighty percent.",
            page_numbers=[7],
            headings=["Alerts"],
            token_count=11,
        )
    ]
    await indexer.index_document_chunks(
        document_id=doc_id,
        knowledge_base_id=kb_id,
        document_name="runbook.pdf",
        is_enabled=True,
        doc_metadata={},
        chunks=chunks,
    )

    retriever = HybridRerankRetriever(
        vector_store=store,
        reranker=_FakeReranker(),
        default_kb_ids=[kb_id],
    )

    # Verify BaseRetriever native Runnable ainvoke works directly
    native_docs = await retriever.ainvoke("ERR-7711")
    assert len(native_docs) == 1
    assert "ERR-7711" in native_docs[0].page_content

    # Branch 1: No history -> skips query_rewrite -> answers with valid citation
    llm_no_hist = _FakeChatModel(
        responses=["ERR-7711 indicates Qdrant disk utilization exceeded 80% [1]."]
    )
    wf1 = RAGWorkflow(settings=settings, retriever=retriever, llm=llm_no_hist)
    mermaid = wf1.graph.get_graph().draw_mermaid()
    assert "query_rewrite" in mermaid
    assert "hybrid_retrieval" in mermaid
    assert "rerank" in mermaid
    res1 = await wf1.ainvoke(
        {
            "question": "What does ERR-7711 mean?",
            "history": [],
            "knowledge_base_ids": [kb_id],
        }
    )
    assert "query_rewrite" not in res1["node_timings"]
    assert "retrieval" in res1["node_timings"]
    assert "rerank" in res1["node_timings"]
    assert "ERR-7711" in res1["answer"]
    assert len(res1["citations"]) == 1
    assert res1["citations"][0]["pages"] == [7]

    # Branch 2: With history -> executes query_rewrite -> answers with citation
    llm_with_hist = _FakeChatModel(
        responses=[
            "What does error code ERR-7711 mean in Qdrant alerts?",
            "It means Qdrant disk utilization is above 80% [1].",
        ]
    )
    wf2 = RAGWorkflow(settings=settings, retriever=retriever, llm=llm_with_hist)
    res2 = await wf2.ainvoke(
        {
            "question": "And what causes it?",
            "history": [{"role": "user", "content": "Tell me about ERR-7711"}],
            "knowledge_base_ids": [kb_id],
        }
    )
    assert "query_rewrite" in res2["node_timings"]
    assert "ERR-7711" in res2["rewritten_query"]
    assert len(res2["citations"]) == 1

    # Branch 3: Reranker drops all candidates -> routes to no_context (ZERO LLM calls!)
    empty_retriever = HybridRerankRetriever(
        vector_store=store,
        reranker=_FakeReranker(force_zero=True),
    )
    wf_empty = RAGWorkflow(
        settings=settings,
        retriever=empty_retriever,
        llm=_FailingChatModel(),
    )
    res3 = await wf_empty.ainvoke(
        {
            "question": "Unrelated question",
            "history": [],
            "knowledge_base_ids": [kb_id],
        }
    )
    assert "no_context" in res3["node_timings"]
    assert "answer_generation" not in res3["node_timings"]
    assert res3["answer"] == settings.not_found_message
    assert res3["citations"] == []

    # Branch 3b: SSE streaming no_context emits status + single token + final with ZERO LLM calls
    nc_events = [
        ev
        async for ev in wf_empty.astream_events(
            {
                "question": "Unrelated question",
                "history": [],
                "knowledge_base_ids": [kb_id],
            }
        )
    ]
    nc_tokens = [p["token"] for kind, p in nc_events if kind == "token"]
    assert nc_tokens == [settings.not_found_message]
    assert nc_events[-1][0] == "final"
    assert nc_events[-1][1]["citations"] == []

    # Branch 3c: Zero hybrid candidates from Qdrant skips Bedrock Rerank node completely ($0)!
    spy_reranker = _FakeReranker(calls=[])
    spy_retriever = HybridRerankRetriever(vector_store=store, reranker=spy_reranker)
    wf_no_candidates = RAGWorkflow(
        settings=settings,
        retriever=spy_retriever,
        llm=_FailingChatModel(),
    )
    res_zero = await wf_no_candidates.ainvoke(
        {
            "question": "Anything in empty KB?",
            "history": [],
            "knowledge_base_ids": [uuid.uuid4()],
        }
    )
    assert "retrieval" in res_zero["node_timings"]
    assert "rerank" not in res_zero["node_timings"]
    assert "no_context" in res_zero["node_timings"]
    assert spy_reranker.calls == []
    assert res_zero["answer"] == settings.not_found_message
    assert res_zero["citations"] == []

    # Branch 4: Amazon Bedrock LLM outage handled gracefully in both sync and SSE streaming
    wf_down = RAGWorkflow(
        settings=settings,
        retriever=retriever,
        llm=_FailingChatModel(),
    )
    res4 = await wf_down.ainvoke(
        {
            "question": "What does ERR-7711 mean?",
            "history": [],
            "knowledge_base_ids": [kb_id],
        }
    )
    assert "Bedrock" in res4["answer"]
    assert len(res4["errors"]) == 1

    down_events = [
        ev
        async for ev in wf_down.astream_events(
            {
                "question": "What does ERR-7711 mean?",
                "history": [],
                "knowledge_base_ids": [kb_id],
            }
        )
    ]
    assert any(kind == "error" for kind, _ in down_events)
    assert down_events[-1][0] == "final"

    # Branch 4b: Amazon Bedrock Rerank outage handled fail-closed in both sync and SSE streaming
    failing_rerank_retriever = HybridRerankRetriever(
        vector_store=store,
        reranker=_FakeReranker(fail_with_unavailable=True, calls=[]),
    )
    wf_rerank_down = RAGWorkflow(
        settings=settings,
        retriever=failing_rerank_retriever,
        llm=_FakeChatModel(responses=["Should never be called"]),
    )
    res_rr_down = await wf_rerank_down.ainvoke(
        {
            "question": "What does ERR-7711 mean?",
            "history": [],
            "knowledge_base_ids": [kb_id],
        }
    )
    assert "Rerank" in res_rr_down["answer"]
    assert len(res_rr_down["errors"]) == 1
    assert res_rr_down["citations"] == []
    assert "answer_generation" not in res_rr_down["node_timings"]

    rr_down_events = [
        ev
        async for ev in wf_rerank_down.astream_events(
            {
                "question": "What does ERR-7711 mean?",
                "history": [],
                "knowledge_base_ids": [kb_id],
            }
        )
    ]
    assert any(kind == "error" for kind, _ in rr_down_events)
    assert rr_down_events[-1][0] == "final"

    # Branch 5: Multi-turn SSE streaming via ChatBedrockConverse isolates query_rewrite tokens!
    fake_boto = _FakeBedrockRuntime(
        stream_responses=[
            ["INTERNAL_REWRITE_TOKEN ", "ERR-7711 Qdrant disk"],
            ["Disk utilization ", "exceeded 80% [1]."],
        ]
    )
    bedrock_llm = build_bedrock_llm(settings, client=fake_boto)
    wf_stream = RAGWorkflow(settings=settings, retriever=retriever, llm=bedrock_llm)
    stream_events = [
        ev
        async for ev in wf_stream.astream_events(
            {
                "question": "What causes it?",
                "history": [{"role": "user", "content": "Tell me about ERR-7711"}],
                "knowledge_base_ids": [kb_id],
            }
        )
    ]
    stages = [p["stage"] for kind, p in stream_events if kind == "status"]
    assert stages == ["query_rewrite", "retrieval", "rerank", "generation"]
    streamed_text = "".join(p["token"] for kind, p in stream_events if kind == "token")
    assert "INTERNAL_REWRITE_TOKEN" not in streamed_text
    assert streamed_text == "Disk utilization exceeded 80% [1]."
    final_kind, final_payload = stream_events[-1]
    assert final_kind == "final"
    assert final_payload["prompt_tokens"] == 31
    assert final_payload["completion_tokens"] == 9
    assert len(final_payload["citations"]) == 1
    store.close()


@pytest.mark.asyncio
async def test_chat_api_sync_sse_feedback_and_retrieval_test() -> None:
    settings = Settings(
        env="test",
        embedding_dim=8,
        qdrant_collection="test_chat_api",
        load_models_on_startup=False,
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        if not await app.state.db.check_connection():
            pytest.skip("PostgreSQL container not running")

        async with app.state.db.engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE chat_messages, chat_sessions, ingestion_job_events, "
                    "ingestion_jobs, documents, knowledge_bases, users CASCADE"
                )
            )

        emb = build_deterministic_fake_embeddings(dim=8)
        store = RAGVectorStore(settings, embeddings=emb, client=QdrantClient(":memory:"))
        await store.ensure_collection()
        reranker = _FakeReranker()
        retriever = HybridRerankRetriever(vector_store=store, reranker=reranker)
        llm = _FakeChatModel(
            responses=[
                "AWS SQS FIFO ensures ordered single-worker processing [1].",
                "SQS FIFO MessageGroupId field",
                "SQS FIFO uses MessageGroupId set to document_id [1].",
            ]
        )
        app.state.vector_store = store
        app.state.embeddings = emb
        app.state.reranker = reranker
        app.state.retriever = retriever
        app.state.rag_workflow = RAGWorkflow(settings=settings, retriever=retriever, llm=llm)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            await client.post(
                "/api/v1/auth/register",
                json={"email": "chat@test.io", "password": "Password123!"},
            )
            token = (
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "chat@test.io", "password": "Password123!"},
                )
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            kb = (
                await client.post(
                    "/api/v1/knowledge-bases",
                    headers=headers,
                    json={"name": "AWS SQS Docs"},
                )
            ).json()
            assert kb["retrieval_candidates"] == 50
            assert kb["retrieval_top_k"] == 5
            assert kb["score_threshold"] == 0.05
            kb_id = uuid.UUID(kb["id"])

            chunk = DocumentChunk(
                chunk_index=0,
                text=(
                    "AWS SQS FIFO uses MessageGroupId equal to document_id for ordered processing."
                ),
                page_numbers=[2],
                headings=["SQS Design"],
                token_count=12,
            )
            await DocumentIndexer(store).index_document_chunks(
                document_id=uuid.uuid4(),
                knowledge_base_id=kb_id,
                document_name="sqs_guide.pdf",
                is_enabled=True,
                doc_metadata={},
                chunks=[chunk],
            )

            # 1. Retrieval test endpoint
            rt = await client.post(
                f"/api/v1/knowledge-bases/{kb_id}/retrieval-test",
                headers=headers,
                json={"query": "SQS FIFO MessageGroupId", "top_k": 3},
            )
            assert rt.status_code == 200
            rt_data = rt.json()
            assert rt_data["mode"] == "hybrid_rrf_rerank"
            assert len(rt_data["chunks"]) == 1
            assert rt_data["chunks"][0]["rerank_score"] >= 0.05

            # 2. Create chat session + non-streaming turn + feedback
            sess = (
                await client.post(
                    "/api/v1/chat/sessions",
                    headers=headers,
                    json={"knowledge_base_ids": [str(kb_id)]},
                )
            ).json()
            sess_id = sess["id"]

            turn = await client.post(
                f"/api/v1/chat/sessions/{sess_id}/messages",
                headers=headers,
                json={"question": "How does SQS FIFO ensure ordering?"},
            )
            assert turn.status_code == 200
            turn_data = turn.json()
            assert "SQS FIFO" in turn_data["answer"]
            assert len(turn_data["citations"]) == 1
            msg_id = turn_data["message_id"]

            fb = await client.post(
                f"/api/v1/chat/messages/{msg_id}/feedback",
                headers=headers,
                json={"value": 1},
            )
            assert fb.status_code == 200
            assert fb.json()["feedback"] == 1

            # 3. SSE streaming endpoint
            stream_resp = await client.post(
                f"/api/v1/chat/sessions/{sess_id}/messages/stream",
                headers=headers,
                json={"question": "Which field sets the group ID?"},
            )
            assert stream_resp.status_code == 200
            assert "text/event-stream" in stream_resp.headers["content-type"]
            body = stream_resp.text
            assert "event: status" in body
            assert "event: token" in body
            assert "event: citations" in body
            assert "estimated_cost_usd" in body

            # 4. History persisted both user & assistant messages (2 turns = 4 messages)
            history = await client.get(f"/api/v1/chat/sessions/{sess_id}/messages", headers=headers)
            assert history.status_code == 200
            msgs = history.json()
            assert len(msgs) == 4
            # Bonus: streaming assistant turn now also records prompt & completion tokens!
            assert msgs[-1]["prompt_tokens"] == 20
            assert msgs[-1]["completion_tokens"] == 10

            # 5. Cross-user IDOR isolation on retrieval-test, chat sessions, messages, feedback
            await client.post(
                "/api/v1/auth/register",
                json={"email": "bob_chat@test.io", "password": "Password123!"},
            )
            token_b = (
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "bob_chat@test.io", "password": "Password123!"},
                )
            ).json()["access_token"]
            headers_b = {"Authorization": f"Bearer {token_b}"}

            assert (
                await client.post(
                    f"/api/v1/knowledge-bases/{kb_id}/retrieval-test",
                    headers=headers_b,
                    json={"query": "SQS FIFO", "top_k": 3},
                )
            ).status_code == 404
            assert (
                await client.post(
                    "/api/v1/chat/sessions",
                    headers=headers_b,
                    json={"knowledge_base_ids": [str(kb_id)]},
                )
            ).status_code == 404
            assert (
                await client.get(f"/api/v1/chat/sessions/{sess_id}/messages", headers=headers_b)
            ).status_code == 404
            assert (
                await client.post(
                    f"/api/v1/chat/sessions/{sess_id}/messages",
                    headers=headers_b,
                    json={"question": "Steal context"},
                )
            ).status_code == 404
            assert (
                await client.post(
                    f"/api/v1/chat/messages/{msg_id}/feedback",
                    headers=headers_b,
                    json={"value": -1},
                )
            ).status_code == 404
            assert (
                await client.delete(f"/api/v1/chat/sessions/{sess_id}", headers=headers_b)
            ).status_code == 404
