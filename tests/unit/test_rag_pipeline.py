"""Unit & API tests for Phases 5-6: Prompts, Reranker, HybridRetriever, RAG Pipeline, Chat SSE."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
from botocore.exceptions import ClientError
from httpx import ASGITransport, AsyncClient
from qdrant_client import QdrantClient
from sqlalchemy import text

from backend.config import Settings
from backend.main import create_app
from ingestion.chunker import DocumentChunk
from ingestion.indexer import DocumentIndexer
from rag.llm import (
    BedrockClient,
    LLMResponse,
    LLMUnavailableError,
    build_bedrock_client,
    format_converse_messages,
    invoke_llm_with_retry,
    stream_llm_tokens,
)
from rag.prompts import (
    build_numbered_context,
    format_citations,
    trim_chat_history,
)
from rag.retriever import HybridRetriever, deduplicate_candidates
from rag.vector_store import QdrantVectorStore, RetrievedChunk
from rag.workflows.graph import RAGWorkflow
from tests.unit.test_vector_store import DeterministicFakeEmbeddings


class _FakeReranker:
    """Deterministic keyword-overlap reranker for unit/graph testing."""

    def __init__(self, force_zero: bool = False) -> None:
        self._force_zero = force_zero

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]:
        if self._force_zero:
            return []
        q_tokens = set(query.lower().split())
        scored: list[RetrievedChunk] = []
        for c in candidates:
            c_tokens = set(c.content.lower().split())
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            c.rerank_score = round(min(0.99, 0.3 + overlap * 0.7), 4)
            if c.rerank_score >= score_threshold:
                scored.append(c)
        scored.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return scored[:top_k]


class _FakeLLMClient:
    """Deterministic async LLM fake supporting both non-streaming and token streaming."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._index = 0

    def _next_text(self) -> str:
        text_out = self._responses[self._index % len(self._responses)]
        self._index += 1
        return text_out

    async def acomplete(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        del messages, timeout_s
        return LLMResponse(content=self._next_text(), prompt_tokens=20, completion_tokens=10)

    async def astream(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> AsyncIterator[str]:
        del messages, timeout_s
        for token in self._next_text().split(" "):
            yield token + " "


class _FailingLLMClient:
    async def acomplete(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        del messages, timeout_s
        raise ConnectionError("Amazon Bedrock runtime endpoint unreachable")

    async def astream(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> AsyncIterator[str]:
        del messages, timeout_s
        raise ConnectionError("Amazon Bedrock runtime endpoint unreachable")
        yield ""  # pragma: no cover


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="c1",
            document_id="doc-1",
            knowledge_base_id="kb-1",
            document_name="handbook.pdf",
            chunk_index=0,
            content="Employees receive 20 days of annual paid leave per year.",
            page_numbers=[4],
            headings=["HR", "Leave Policy"],
            rrf_rank=1,
            rrf_score=0.032,
            rerank_score=0.92,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="doc-2",
            knowledge_base_id="kb-1",
            document_name="security.pdf",
            chunk_index=1,
            content="Error ERR-4012 indicates an expired JWT access token.",
            page_numbers=[9],
            headings=["Auth"],
            rrf_rank=2,
            rrf_score=0.025,
            rerank_score=0.81,
        ),
    ]


def test_prompts_context_budget_and_citation_validation() -> None:
    chunks = _sample_chunks()
    ctx, included = build_numbered_context(chunks, token_budget=2700)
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

    # History trimming respects turn count
    hist = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(12)
    ]
    trimmed = trim_chat_history(hist, max_turns=2, token_budget=500)
    assert len(trimmed) == 4
    assert trimmed[0]["content"] == "msg 8"


def test_deduplicate_candidates_keeps_highest_rank() -> None:
    c1 = _sample_chunks()[0]
    dup = RetrievedChunk(
        chunk_id="c1-dup",
        document_id="doc-9",
        knowledge_base_id="kb-1",
        document_name="copy.pdf",
        chunk_index=0,
        content="  Employees receive 20 days of annual paid leave per year.  ",
        page_numbers=[1],
        headings=[],
        rrf_rank=5,
        rrf_score=0.01,
    )
    unique = deduplicate_candidates([c1, dup])
    assert len(unique) == 1
    assert unique[0].chunk_id == "c1"


@pytest.mark.asyncio
async def test_bedrock_client_converse_streaming_usage_and_errors() -> None:
    class _FakeBedrockRuntime:
        def __init__(self) -> None:
            self.converse_calls: list[dict[str, Any]] = []
            self.stream_calls: list[dict[str, Any]] = []
            self.error: Exception | None = None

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
                "usage": {"inputTokens": 42, "outputTokens": 7},
            }

        def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
            self.stream_calls.append(kwargs)
            if self.error is not None:
                raise self.error
            return {
                "stream": [
                    {"messageStart": {"role": "assistant"}},
                    {"contentBlockDelta": {"delta": {"text": "Hello "}}},
                    {"contentBlockDelta": {"delta": {"text": "world [1]."}}},
                    {"messageStop": {"stopReason": "end_turn"}},
                ]
            }

    # Verify message formatting separates system, drops leading assistant, merges consecutive roles
    system_blocks, conv_msgs = format_converse_messages(
        [
            {"role": "system", "content": "You are grounded."},
            {"role": "assistant", "content": "Leading assistant ignored"},
            {"role": "user", "content": "Part A"},
            {"role": "user", "content": "Part B"},
            {"role": "assistant", "content": "Ack"},
            {"role": "user", "content": "Follow up"},
        ]
    )
    assert system_blocks == [{"text": "You are grounded."}]
    assert [m["role"] for m in conv_msgs] == ["user", "assistant", "user"]
    assert conv_msgs[0]["content"] == [{"text": "Part A"}, {"text": "Part B"}]

    fake_boto = _FakeBedrockRuntime()
    bedrock = BedrockClient(
        model_id="google.gemma-3-4b-it",
        region_name="us-east-1",
        temperature=0.1,
        top_p=0.9,
        max_tokens=512,
        client=fake_boto,
    )
    chat_msgs = [
        {"role": "system", "content": "Cite [n]."},
        {"role": "user", "content": "Hi"},
    ]
    text_out, p_tok, c_tok = await invoke_llm_with_retry(bedrock, chat_msgs, max_attempts=1)
    assert text_out == "Answer [1]."
    assert (p_tok, c_tok) == (42, 7)
    assert fake_boto.converse_calls[0]["modelId"] == "google.gemma-3-4b-it"
    assert fake_boto.converse_calls[0]["system"] == [{"text": "Cite [n]."}]
    assert fake_boto.converse_calls[0]["inferenceConfig"]["maxTokens"] == 512

    streamed = [tok async for tok in stream_llm_tokens(bedrock, chat_msgs)]
    assert "".join(streamed) == "Hello world [1]."
    assert fake_boto.stream_calls[0]["modelId"] == "google.gemma-3-4b-it"

    # Non-retryable ValidationException ('Operation not allowed') includes diagnostic hint
    fake_boto.converse_calls.clear()
    fake_boto.error = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "Operation not allowed"}},
        "Converse",
    )
    with pytest.raises(LLMUnavailableError) as val_exc:
        await invoke_llm_with_retry(bedrock, chat_msgs, max_attempts=3)
    assert "Operation not allowed" in str(val_exc.value)
    assert "account verification" in str(val_exc.value).lower()
    assert len(fake_boto.converse_calls) == 1

    # Non-retryable ClientError (AccessDeniedException) fails fast with LLMUnavailableError
    fake_boto.converse_calls.clear()
    fake_boto.error = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "Model access not enabled"}},
        "Converse",
    )
    with pytest.raises(LLMUnavailableError) as denied_exc:
        await invoke_llm_with_retry(bedrock, chat_msgs, max_attempts=3)
    assert "AccessDeniedException" in str(denied_exc.value)
    assert len(fake_boto.converse_calls) == 1

    # ClientError during streaming surfaces cleanly as LLMUnavailableError
    with pytest.raises(LLMUnavailableError) as stream_err:
        async for _ in stream_llm_tokens(bedrock, chat_msgs):
            pass
    assert "AccessDeniedException" in str(stream_err.value)

    # Factory creates a client from Settings and aclose() is a clean no-op
    owned = build_bedrock_client(
        Settings(env="test", bedrock_model_id="google.gemma-3-4b-it", bedrock_region="us-east-1")
    )
    await owned.aclose()

    # Generic transport errors surface as LLMUnavailableError
    with pytest.raises(LLMUnavailableError):
        async for _ in stream_llm_tokens(_FailingLLMClient(), [{"role": "user", "content": "Hi"}]):
            pass


@pytest.mark.asyncio
async def test_rag_pipeline_covers_all_branches_history_nocontext_and_llm_outage() -> None:
    settings = Settings(
        env="test", embedding_dim=8, qdrant_collection="test_graph", llm_max_retries=0
    )
    store = QdrantVectorStore(settings, client=QdrantClient(":memory:"))
    await store.ensure_collection()
    emb = DeterministicFakeEmbeddings(dim=8)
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
    d_vecs, s_vecs = emb.embed_documents([c.text for c in chunks])
    await indexer.index_document_chunks(
        document_id=doc_id,
        knowledge_base_id=kb_id,
        document_name="runbook.pdf",
        is_enabled=True,
        doc_metadata={},
        chunks=chunks,
        dense_vectors=d_vecs,
        sparse_vectors=s_vecs,
    )

    retriever = HybridRetriever(store, emb, _FakeReranker())

    # Branch 1: No history -> skips query_rewrite -> answers with valid citation
    llm_no_hist = _FakeLLMClient(
        responses=["ERR-7711 indicates Qdrant disk utilization exceeded 80% [1]."]
    )
    wf1 = RAGWorkflow(settings=settings, retriever=retriever, llm=llm_no_hist)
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
    llm_with_hist = _FakeLLMClient(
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
    failing_llm = _FailingLLMClient()
    empty_retriever = HybridRetriever(store, emb, _FakeReranker(force_zero=True))
    wf_empty = RAGWorkflow(
        settings=settings,
        retriever=empty_retriever,
        llm=failing_llm,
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

    # Branch 4: Amazon Bedrock outage handled gracefully with friendly message
    wf_down = RAGWorkflow(
        settings=settings,
        retriever=retriever,
        llm=_FailingLLMClient(),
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

        store = QdrantVectorStore(settings, client=QdrantClient(":memory:"))
        await store.ensure_collection()
        emb = DeterministicFakeEmbeddings(dim=8)
        reranker = _FakeReranker()
        retriever = HybridRetriever(store, emb, reranker)
        llm = _FakeLLMClient(
            responses=[
                "AWS SQS FIFO ensures ordered single-worker processing [1].",
                "SQS FIFO deduplication uses job_id [1].",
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
            kb_id = uuid.UUID(kb["id"])

            # Index a chunk directly into in-memory Qdrant
            chunk = DocumentChunk(
                chunk_index=0,
                text=(
                    "AWS SQS FIFO uses MessageGroupId equal to document_id for ordered processing."
                ),
                page_numbers=[2],
                headings=["SQS Design"],
                token_count=12,
            )
            d_vecs, s_vecs = emb.embed_documents([chunk.text])
            await DocumentIndexer(store).index_document_chunks(
                document_id=uuid.uuid4(),
                knowledge_base_id=kb_id,
                document_name="sqs_guide.pdf",
                is_enabled=True,
                doc_metadata={},
                chunks=[chunk],
                dense_vectors=d_vecs,
                sparse_vectors=s_vecs,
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
            assert rt_data["chunks"][0]["rerank_score"] >= 0.35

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

            # 4. History persisted both user & assistant messages (2 turns = 4 messages)
            history = await client.get(f"/api/v1/chat/sessions/{sess_id}/messages", headers=headers)
            assert history.status_code == 200
            assert len(history.json()) == 4
