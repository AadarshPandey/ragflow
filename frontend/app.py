"""Streamlit entrypoint — RAG Platform."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIClient
from frontend.auth import require_auth

st.set_page_config(
    page_title="RAG Platform",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    st.title("RAG Platform - Intelligent Document Q&A")
    st.caption(
        "Hybrid Retrieval (BGE-small + Qdrant BM25 + Amazon Rerank 1.0) · "
        "Docling · Amazon SQS FIFO · Amazon Nova Micro (Amazon Bedrock)"
    )

    with st.sidebar:
        st.subheader("System Health")
        try:
            health = APIClient().health_ready()
            status_label = health.get("status", "unknown")
            if status_label == "ready":
                st.success("Backend: ready")
            else:
                st.warning(f"Backend: {status_label}")
            for svc, detail in health.get("checks", {}).items():
                st.caption(f"- **{svc}**: `{detail.get('status', 'unknown')}`")
        except Exception as exc:
            st.error(f"Backend: unreachable ({exc})")
        st.divider()

    client = require_auth()
    kbs = client.list_kbs()
    col1, col2 = st.columns(2)
    col1.metric("Knowledge Bases", kbs.get("total", 0))
    total_docs = sum(item.get("document_count", 0) for item in kbs.get("items", []))
    col2.metric("Total Documents", total_docs)

    st.info(
        "Use the left navigation bar to manage **Knowledge Bases**, upload **Documents**, "
        "run **Chat / Retrieval Test**, or access **Admin** controls."
    )


if __name__ == "__main__":
    main()
