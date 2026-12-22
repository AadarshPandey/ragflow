"""Chat with Grounded Citations (SSE streaming + live progress) & Hybrid Retrieval Studio."""

from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st

from frontend.api_client import APIClient, APIError
from frontend.auth import require_auth

st.set_page_config(page_title="Chat & Retrieval Test | RAG Platform", layout="wide")

_CHAT_STAGES: tuple[tuple[str, str], ...] = (
    ("query_rewrite", "Analyze Query"),
    ("retrieval", "Hybrid Search"),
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


def _render_thinking_html(message: str, active_stage: str = "query_rewrite") -> str:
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


def _format_superscript_citations(text: str) -> str:
    return re.sub(r"\[(\d+)\]", r"<sup>[\1]</sup>", text)


def _render_citations(api: APIClient, citations: list[dict[str, Any]], key_prefix: str) -> None:
    if not citations:
        return
    cited_any = any(c.get("cited", True) for c in citations)
    label = "Citations" if cited_any else "Sources Consulted"
    st.caption(f"**{label}:**")
    for cit in citations:
        pages = ", ".join(str(p) for p in cit.get("pages", [])) or "1"
        title = (
            f"[{cit['n']}] {cit['document_name']} (p. {pages}) - score: {cit.get('score', 0.0):.3f}"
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
            if st.form_submit_button("New Chat Session", type="primary", use_container_width=True):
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

        sessions = client.list_chat_sessions().get("items", [])
        for sess in sessions:
            s_cols = st.columns([4, 1])
            is_active = st.session_state.get("active_session_id") == sess["id"]
            if s_cols[0].button(
                f"{'> ' if is_active else ''}{sess['title']}",
                key=f"sel_sess_{sess['id']}",
                use_container_width=True,
            ):
                st.session_state["active_session_id"] = sess["id"]
                st.rerun()
            if s_cols[1].button("X", key=f"del_sess_{sess['id']}"):
                client.delete_chat_session(sess["id"])
                if is_active:
                    st.session_state.pop("active_session_id", None)
                st.rerun()

    with col_right:
        active_id = st.session_state.get("active_session_id")
        if not active_id and sessions:
            active_id = sessions[0]["id"]
            st.session_state["active_session_id"] = active_id

        if not active_id:
            st.info("Create a chat session on the left to start asking questions.")
        else:
            use_stream = st.toggle("Stream tokens (SSE)", value=True)
            messages = client.list_chat_messages(active_id)
            for msg in messages:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "assistant":
                        st.markdown(
                            _format_superscript_citations(msg["content"]), unsafe_allow_html=True
                        )
                        if msg.get("rewritten_query"):
                            st.caption(f"Rewritten query: `{msg['rewritten_query']}`")
                        _render_citations(client, msg.get("citations") or [], key_prefix=msg["id"])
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

            question = st.chat_input("Ask a question about your uploaded documents...")
            if question:
                with st.chat_message("user"):
                    st.write(question)
                with st.chat_message("assistant"):
                    placeholder = st.empty()
                    placeholder.markdown(
                        _render_thinking_html(
                            "Processing question (retrieving and reranking context)...",
                            active_stage="query_rewrite",
                        ),
                        unsafe_allow_html=True,
                    )
                    try:
                        if use_stream:
                            acc = ""
                            final_payload: dict[str, Any] | None = None
                            stream_error: str | None = None
                            for ev_name, payload in client.stream_chat_message(active_id, question):
                                if ev_name == "status":
                                    if not acc:
                                        placeholder.markdown(
                                            _render_thinking_html(
                                                str(payload.get("message") or "Processing..."),
                                                active_stage=str(
                                                    payload.get("stage") or "retrieval"
                                                ),
                                            ),
                                            unsafe_allow_html=True,
                                        )
                                elif ev_name == "token":
                                    acc += payload.get("token", "")
                                    placeholder.markdown(acc + " |")
                                elif ev_name == "citations":
                                    final_payload = payload
                                elif ev_name == "error":
                                    stream_error = str(payload.get("message", "Streaming error"))
                                    placeholder.empty()
                                    st.error(stream_error)
                            if final_payload and not stream_error:
                                placeholder.markdown(
                                    _format_superscript_citations(final_payload["answer"]),
                                    unsafe_allow_html=True,
                                )
                                _render_citations(
                                    client,
                                    final_payload.get("citations") or [],
                                    key_prefix=final_payload["message_id"],
                                )
                        else:
                            turn = client.send_chat_message(active_id, question)
                            placeholder.markdown(
                                _format_superscript_citations(turn["answer"]),
                                unsafe_allow_html=True,
                            )
                            _render_citations(
                                client,
                                turn.get("citations") or [],
                                key_prefix=turn["message_id"],
                            )
                        st.rerun()
                    except APIError as exc:
                        placeholder.empty()
                        st.error(f"{exc.code}: {exc.message}")

# ==============================================================================
# Tab 2: Hybrid Retrieval + Amazon Rerank 1.0 Testing
# ==============================================================================
with tab_retrieval:
    st.subheader("Debug Hybrid Recall (Dense BGE + BM25 RRF + Amazon Rerank 1.0)")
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
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mode", res["mode"])
            m2.metric("RRF Candidates", res["candidates_considered"])
            m3.metric("Retrieval Latency", f"{res['retrieval_ms']} ms")
            m4.metric("Rerank Latency", f"{res['rerank_ms']} ms")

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
