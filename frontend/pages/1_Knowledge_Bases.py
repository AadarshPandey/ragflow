"""Knowledge Bases management page."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIError
from frontend.auth import require_auth

st.set_page_config(page_title="Knowledge Bases | RAG Platform", page_icon="🗂️", layout="wide")
st.header("Knowledge Bases")

client = require_auth()

with st.expander("Create New Knowledge Base", expanded=False), st.form("create_kb_form"):
    name = st.text_input("Name", placeholder="e.g. Engineering Handbook")
    description = st.text_area("Description", placeholder="Internal docs, runbooks, and policies")
    col1, col2, col3 = st.columns(3)
    chunk_method = col1.selectbox("Chunk Method", ["general", "presentation", "table", "qa", "one"])
    chunk_max_tokens = col2.number_input(
        "Max Tokens / Chunk", min_value=64, max_value=1024, value=448
    )
    retrieval_candidates = col3.number_input("RRF Candidates", min_value=5, max_value=100, value=50)
    col4, col5 = st.columns(2)
    retrieval_top_k = col4.number_input("Final Top-K", min_value=1, max_value=30, value=10)
    score_threshold = col5.slider("Reranker Threshold", 0.0, 1.0, 0.05, 0.01)

    if st.form_submit_button("Create Knowledge Base", type="primary"):
        try:
            created = client.create_kb(
                {
                    "name": name,
                    "description": description or None,
                    "chunk_method": chunk_method,
                    "chunk_max_tokens": int(chunk_max_tokens),
                    "retrieval_candidates": int(retrieval_candidates),
                    "retrieval_top_k": int(retrieval_top_k),
                    "score_threshold": float(score_threshold),
                }
            )
            st.success(f"Created knowledge base **{created['name']}**.")
            st.rerun()
        except APIError as exc:
            st.error(exc.message)

st.divider()
data = client.list_kbs()
items = data.get("items", [])

if not items:
    st.info("No knowledge bases yet. Create one above to start uploading documents.")
else:
    for kb in items:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
            c1.markdown(f"### {kb['name']}")
            if kb.get("description"):
                c1.caption(kb["description"])
            c1.caption(
                f"Model: `{kb['embedding_model']}` | Chunking: `{kb['chunk_method']}` "
                f"({kb['chunk_max_tokens']} tok) | "
                f"Retrieval: `{kb['retrieval_candidates']}` -> Top-`{kb['retrieval_top_k']}` "
                f"(threshold >= `{kb['score_threshold']:.2f}`)"
            )
            c2.metric("Documents", kb["document_count"])
            c3.metric("Chunks", kb["chunk_count"])
            if c4.button("Delete", key=f"del_kb_{kb['id']}", type="secondary"):
                try:
                    client.delete_kb(kb["id"])
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

            with (
                st.expander("Edit Retrieval Settings", expanded=False),
                st.form(f"edit_kb_form_{kb['id']}"),
            ):
                ec1, ec2, ec3 = st.columns(3)
                edit_candidates = ec1.number_input(
                    "RRF Candidates",
                    min_value=5,
                    max_value=100,
                    value=min(max(int(kb["retrieval_candidates"]), 5), 100),
                    key=f"edit_cand_{kb['id']}",
                )
                edit_top_k = ec2.number_input(
                    "Final Top-K",
                    min_value=1,
                    max_value=30,
                    value=min(max(int(kb["retrieval_top_k"]), 1), 30),
                    key=f"edit_topk_{kb['id']}",
                )
                edit_threshold = ec3.slider(
                    "Reranker Threshold",
                    0.0,
                    1.0,
                    float(kb["score_threshold"]),
                    0.01,
                    key=f"edit_thresh_{kb['id']}",
                )
                if st.form_submit_button("Save Retrieval Settings", type="primary"):
                    try:
                        client.update_kb(
                            kb["id"],
                            {
                                "retrieval_candidates": int(edit_candidates),
                                "retrieval_top_k": int(edit_top_k),
                                "score_threshold": float(edit_threshold),
                            },
                        )
                        st.success(f"Updated retrieval settings for **{kb['name']}**.")
                        st.rerun()
                    except APIError as exc:
                        st.error(exc.message)
