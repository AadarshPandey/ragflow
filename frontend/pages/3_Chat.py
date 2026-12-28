"""Chat with Grounded Citations (SSE streaming + live progress) & Hybrid Retrieval Studio."""

from __future__ import annotations

import html
import threading
from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from frontend.api_client import APIClient, APIError
from frontend.auth import require_auth
from frontend.formatting import format_superscript_citations as _format_superscript_citations

st.set_page_config(page_title="Chat & Retrieval Test | RAG Platform", layout="wide")

_CHAT_STAGES: tuple[tuple[str, str], ...] = (
    ("query_planner", "Plan Query"),
    ("retrieval", "Hybrid Search"),
    ("evidence_check", "Check Evidence"),
    ("rerank", "Bedrock Rerank"),
    ("generation", "Generate Answer"),
)

_CHAT_PROGRESS_CSS = """
<style>
@keyframes rag-chat-spin {
  to { transform: rotate(360deg); }
}
@keyframes rag-chat-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(0.92); }
}
@keyframes rag-chat-bounce {
  0%, 80%, 100% { transform: translateY(0); opacity: 0.35; }
  40% { transform: translateY(-4px); opacity: 1; }
}
@keyframes rag-chat-shimmer {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(350%); }
}
.rag-thinking-card {
  border: 1px solid rgba(59, 130, 246, 0.35);
  background: rgba(59, 130, 246, 0.07);
  border-radius: 10px;
  padding: 12px 16px;
  margin: 4px 0 8px 0;
}
.rag-thinking-row {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 600;
  font-size: 0.92rem;
  margin-bottom: 8px;
}
.rag-chat-spinner {
  width: 15px;
  height: 15px;
  border: 2.5px solid rgba(59, 130, 246, 0.25);
  border-top-color: #3b82f6;
  border-radius: 50%;
  animation: rag-chat-spin 0.75s linear infinite;
  display: inline-block;
  flex-shrink: 0;
}
.rag-dots {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  margin-left: 2px;
}
.rag-dots span {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: #3b82f6;
  display: inline-block;
  animation: rag-chat-bounce 1.2s ease-in-out infinite;
}
.rag-dots span:nth-child(2) { animation-delay: 0.16s; }
.rag-dots span:nth-child(3) { animation-delay: 0.32s; }
.rag-shimmer-track {
  height: 5px;
  border-radius: 999px;
  background: rgba(59, 130, 246, 0.18);
  overflow: hidden;
  margin-bottom: 10px;
}
.rag-shimmer-bar {
  width: 30%;
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #2563eb, #38bdf8, #2563eb);
  animation: rag-chat-shimmer 1.4s ease-in-out infinite;
}
.rag-chat-steps {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 0.76rem;
}
.rag-chat-step {
  padding: 2px 9px;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.32);
  opacity: 0.55;
}
.rag-chat-step-done {
  border-color: rgba(34, 197, 94, 0.45);
  background: rgba(34, 197, 94, 0.12);
  color: #16a34a;
  opacity: 1;
}
.rag-chat-step-active {
  border-color: rgba(59, 130, 246, 0.55);
  background: rgba(59, 130, 246, 0.16);
  color: #3b82f6;
  font-weight: 600;
  opacity: 1;
  animation: rag-chat-pulse 1.5s ease-in-out infinite;
}
</style>
"""


def _render_thinking_html(message: str, active_stage: str = "query_planner") -> str:
    safe_msg = html.escape(message)
    stage_keys = [k for k, _ in _CHAT_STAGES]
    curr_idx = stage_keys.index(active_stage) if active_stage in stage_keys else 0
    step_chips: list[str] = []
    for idx, (_key, label) in enumerate(_CHAT_STAGES):
        if idx < curr_idx:
            step_chips.append(f'<span class="rag-chat-step rag-chat-step-done">{label}</span>')
        elif idx == curr_idx:
            step_chips.append(f'<span class="rag-chat-step rag-chat-step-active">{label}</span>')
        else:
            step_chips.append(f'<span class="rag-chat-step">{label}</span>')
    return (
        '<div class="rag-thinking-card">'
        '<div class="rag-thinking-row">'
        '<span class="rag-chat-spinner"></span>'
        f"<span>{safe_msg}</span>"
        '<span class="rag-dots"><span></span><span></span><span></span></span>'
        "</div>"
        '<div class="rag-shimmer-track"><div class="rag-shimmer-bar"></div></div>'
        f'<div class="rag-chat-steps">{"".join(step_chips)}</div>'
        "</div>"
    )


@dataclass
class _InFlightTurn:
    """Thread-safe buffer holding one chat session's active request across Streamlit reruns."""

    question: str
    use_stream: bool
    status: str = "Processing question (planning, retrieving, and reranking context)..."
    stage: str = "query_planner"
    tokens: str = ""
    error: str | None = None
    done: bool = False
    cancelled: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "question": self.question,
                "use_stream": self.use_stream,
                "status": self.status,
                "stage": self.stage,
                "tokens": self.tokens,
                "error": self.error,
                "done": self.done,
                "cancelled": self.cancelled,
            }


def _get_inflight_map() -> dict[str, _InFlightTurn]:
    if "_inflight_chats" not in st.session_state:
        st.session_state["_inflight_chats"] = {}
    inflight: dict[str, _InFlightTurn] = st.session_state["_inflight_chats"]
    return inflight


def _run_turn_worker(
    *,
    base_url: str,
    token: str | None,
    timeout: float,
    session_id: str,
    question: str,
    use_stream: bool,
    turn: _InFlightTurn,
) -> None:
    """Execute sync or SSE chat turn on a background thread so switching chats won't cancel it."""
    worker_client = APIClient(base_url=base_url, token=token, timeout=timeout)
    try:
        if use_stream:
            for ev_name, payload in worker_client.stream_chat_message(session_id, question):
                with turn.lock:
                    if turn.cancelled:
                        return
                    if ev_name == "status" and not turn.tokens:
                        turn.status = str(payload.get("message") or "Processing...")
                        turn.stage = str(payload.get("stage") or "retrieval")
                    elif ev_name == "token":
                        turn.tokens += str(payload.get("token", ""))
                    elif ev_name == "error":
                        turn.error = str(payload.get("message", "Streaming error"))
        else:
            worker_client.send_chat_message(session_id, question)
    except APIError as exc:
        with turn.lock:
            if not turn.cancelled:
                turn.error = f"{exc.code}: {exc.message}"
    except Exception as exc:  # pragma: no cover - defensive guard for background thread
        with turn.lock:
            if not turn.cancelled:
                turn.error = f"Request failed: {exc}"
    finally:
        with turn.lock:
            turn.done = True


def _render_citations(api: APIClient, citations: list[dict[str, Any]], key_prefix: str) -> None:
    if not citations:
        return
    cited_any = any(c.get("cited", True) for c in citations)
    label = "Citations" if cited_any else "Sources Consulted"
    st.caption(f"**{label}:**")
    for cit in citations:
        pages = ", ".join(str(p) for p in cit.get("pages", [])) or "1"
        if cit.get("is_neighbor"):
            title = f"[{cit['n']}] {cit['document_name']} (p. {pages}) (context neighbor)"
        else:
            title = (
                f"[{cit['n']}] {cit['document_name']} (p. {pages}) "
                f"- score: {cit.get('score', 0.0):.3f}"
            )
        with st.expander(title):
            if cit.get("headings"):
                st.caption("Section: " + " > ".join(cit["headings"]))
            st.write(cit.get("snippet", ""))
            if st.button("Get Download Link", key=f"dl_{key_prefix}_{cit['chunk_id']}_{cit['n']}"):
                try:
                    url = api.get_download_url(cit["document_id"])
                    if url:
                        st.markdown(f"[Download original document]({url})")
                except APIError as exc:
                    st.error(exc.message)


st.markdown(_CHAT_PROGRESS_CSS, unsafe_allow_html=True)
st.header("Chat & Hybrid Retrieval Studio")

client = require_auth()
kbs = client.list_kbs().get("items", [])
if not kbs:
    st.info("Create a Knowledge Base and upload documents first.")
    st.stop()

kb_by_name = {kb["name"]: kb for kb in kbs}
tab_chat, tab_retrieval = st.tabs(["Grounded RAG Chat", "Hybrid Retrieval Test"])

# ==============================================================================
# Tab 1: Grounded Multi-KB Chat with SSE Streaming
# ==============================================================================
with tab_chat:
    inflight = _get_inflight_map()
    sessions = client.list_chat_sessions().get("items", [])
    session_ids = {s["id"] for s in sessions}
    active_id = st.session_state.get("active_session_id")
    if (not active_id or active_id not in session_ids) and sessions:
        active_id = sessions[0]["id"]
        st.session_state["active_session_id"] = active_id
    elif active_id and active_id not in session_ids:
        active_id = None
        st.session_state.pop("active_session_id", None)

    # Drop completed error-free turns for background chats so indicators clear cleanly.
    for sid in list(inflight.keys()):
        if sid == active_id:
            continue
        snap = inflight[sid].snapshot()
        if snap["done"] and not snap["error"]:
            inflight.pop(sid, None)

    any_running = any(not t.snapshot()["done"] for t in inflight.values())
    col_left, col_right = st.columns([1.2, 3.2])

    with col_left:
        st.subheader("Sessions")
        with st.form("new_session_form"):
            chosen_names = st.multiselect(
                "Knowledge Bases",
                options=list(kb_by_name.keys()),
                default=[next(iter(kb_by_name.keys()))],
            )
            title = st.text_input("Session Title (optional)")
            if st.form_submit_button("New Chat Session", use_container_width=True):
                if not chosen_names:
                    st.error("Select at least one Knowledge Base.")
                else:
                    kb_ids = [kb_by_name[n]["id"] for n in chosen_names]
                    try:
                        created = client.create_chat_session(kb_ids, title or None)
                        st.session_state["active_session_id"] = created["id"]
                        st.rerun()
                    except APIError as exc:
                        st.error(exc.message)

        @st.fragment(run_every="1s" if any_running else None)
        def _render_session_list() -> None:
            for sid in list(inflight.keys()):
                if sid != active_id:
                    s_snap = inflight[sid].snapshot()
                    if s_snap["done"] and not s_snap["error"]:
                        inflight.pop(sid, None)

            for sess in sessions:
                s_cols = st.columns([4, 1])
                sess_id = sess["id"]
                is_active = active_id == sess_id
                turn_obj = inflight.get(sess_id)
                is_busy = turn_obj is not None and not turn_obj.snapshot()["done"]
                label = f"{sess['title']} ..." if is_busy else sess["title"]
                if s_cols[0].button(
                    label,
                    key=f"sel_sess_{sess_id}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["active_session_id"] = sess_id
                    st.rerun(scope="app")
                if s_cols[1].button("X", key=f"del_sess_{sess_id}"):
                    pending = inflight.pop(sess_id, None)
                    if pending is not None:
                        with pending.lock:
                            pending.cancelled = True
                    client.delete_chat_session(sess_id)
                    if is_active:
                        st.session_state.pop("active_session_id", None)
                    st.rerun(scope="app")

        _render_session_list()

    with col_right:
        if not active_id:
            st.info("Create a chat session on the left to start asking questions.")
        else:
            current_session_id: str = active_id
            use_stream = st.toggle("Stream tokens (SSE)", value=True)
            active_turn = inflight.get(current_session_id)
            active_running = active_turn is not None and not active_turn.snapshot()["done"]

            @st.fragment(run_every="0.5s" if active_running else None)
            def _render_conversation() -> None:
                cache = st.session_state.get("_chat_messages_cache")
                if (
                    active_running
                    and isinstance(cache, tuple)
                    and len(cache) == 2
                    and cache[0] == current_session_id
                ):
                    messages = cache[1]
                else:
                    messages = client.list_chat_messages(current_session_id)
                    st.session_state["_chat_messages_cache"] = (current_session_id, messages)
                for msg in messages:
                    with st.chat_message(msg["role"]):
                        if msg["role"] == "assistant":
                            st.markdown(
                                _format_superscript_citations(msg["content"]),
                                unsafe_allow_html=True,
                            )
                            if msg.get("rewritten_query"):
                                st.caption(f"Rewritten query: `{msg['rewritten_query']}`")
                            _render_citations(
                                client,
                                msg.get("citations") or [],
                                key_prefix=msg["id"],
                            )
                            fb1, fb2, fb3 = st.columns([0.6, 0.6, 4.8])
                            if fb1.button("+1", key=f"up_{msg['id']}"):
                                client.submit_feedback(msg["id"], 1)
                                st.toast("Thanks for your feedback!")
                            if fb2.button("-1", key=f"dn_{msg['id']}"):
                                client.submit_feedback(msg["id"], -1)
                                st.toast("Feedback recorded.")
                            if msg.get("latency_ms"):
                                fb3.caption(f"Latency: {msg['latency_ms']} ms")
                        else:
                            st.write(msg["content"])

                cur_turn = inflight.get(current_session_id)
                if cur_turn is None:
                    return
                snap = cur_turn.snapshot()
                if snap["done"] and not snap["error"]:
                    inflight.pop(current_session_id, None)
                    st.session_state.pop("_chat_messages_cache", None)
                    st.rerun(scope="app")
                    return

                already_saved_user = bool(
                    messages
                    and messages[-1]["role"] == "user"
                    and messages[-1]["content"] == snap["question"]
                )
                if not already_saved_user:
                    with st.chat_message("user"):
                        st.write(snap["question"])

                with st.chat_message("assistant"):
                    if snap["error"]:
                        st.error(snap["error"])
                        if st.button("Dismiss", key=f"dismiss_err_{current_session_id}"):
                            inflight.pop(current_session_id, None)
                            st.rerun(scope="app")
                    elif snap["tokens"]:
                        st.markdown(snap["tokens"] + " |")
                    else:
                        st.markdown(
                            _render_thinking_html(snap["status"], active_stage=snap["stage"]),
                            unsafe_allow_html=True,
                        )

            _render_conversation()

            question = st.chat_input(
                "Waiting for the current answer to finish..."
                if active_running
                else "Ask a question about your uploaded documents...",
                disabled=active_running,
            )
            if question and not active_running:
                turn = _InFlightTurn(question=question, use_stream=use_stream)
                inflight[current_session_id] = turn
                worker = threading.Thread(
                    target=_run_turn_worker,
                    kwargs={
                        "base_url": client.base_url,
                        "token": client.token,
                        "timeout": client.timeout,
                        "session_id": current_session_id,
                        "question": question,
                        "use_stream": use_stream,
                        "turn": turn,
                    },
                    daemon=True,
                )
                worker.start()
                st.rerun()

# ==============================================================================
# Tab 2: Hybrid Retrieval + Amazon Rerank 1.0 Testing
# ==============================================================================
with tab_retrieval:
    st.subheader("Debug Hybrid Recall (Titan Embed V2 + BM25 RRF + Amazon Rerank 1.0)")
    rt_kb_name = st.selectbox("Target Knowledge Base", list(kb_by_name.keys()), key="rt_kb")
    rt_kb = kb_by_name[rt_kb_name]

    c1, c2, c3 = st.columns(3)
    cand_k = c1.number_input(
        "RRF Candidates",
        min_value=5,
        max_value=100,
        value=min(max(int(rt_kb["retrieval_candidates"]), 5), 100),
    )
    top_k = c2.number_input(
        "Top-K After Rerank", min_value=1, max_value=30, value=rt_kb["retrieval_top_k"]
    )
    threshold = c3.slider(
        "Reranker Relevance Threshold", 0.0, 1.0, float(rt_kb["score_threshold"]), 0.01
    )

    rt_query = st.text_input(
        "Test Query", placeholder="Try exact error codes, IDs, or semantic questions"
    )
    if st.button("Run Retrieval Test", type="primary") and rt_query.strip():
        rt_status = st.empty()
        rt_status.markdown(
            _render_thinking_html(
                "Running hybrid dense + BM25 search and Amazon Rerank 1.0 scoring...",
                active_stage="rerank",
            ),
            unsafe_allow_html=True,
        )
        try:
            res = client.retrieval_test(
                rt_kb["id"],
                {
                    "query": rt_query.strip(),
                    "retrieval_candidates": int(cand_k),
                    "top_k": int(top_k),
                    "score_threshold": float(threshold),
                },
            )
            rt_status.empty()
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Mode", res["mode"])
            m2.metric("RRF Candidates", res["candidates_considered"])
            m3.metric(
                "Effective Threshold", f"{res.get('effective_score_threshold', threshold):.3f}"
            )
            m4.metric("Retrieval Latency", f"{res['retrieval_ms']} ms")
            m5.metric("Rerank Latency", f"{res['rerank_ms']} ms")

            if not res["chunks"]:
                st.warning("No chunks exceeded the reranker score threshold.")
            for idx, ch in enumerate(res["chunks"], start=1):
                with st.container(border=True):
                    st.markdown(
                        f"**#{idx} - {ch['document_name']}** (pages: `{ch['page_numbers']}`) | "
                        f"RRF Rank: `{ch.get('rrf_rank')}` | "
                        f"RRF Score: `{ch.get('rrf_score')}` | "
                        f"Rerank Score: **`{ch.get('rerank_score')}`**"
                    )
                    if ch.get("headings"):
                        st.caption(" > ".join(ch["headings"]))
                    st.write(ch["content"])
        except APIError as exc:
            rt_status.empty()
            st.error(f"{exc.code}: {exc.message}")
