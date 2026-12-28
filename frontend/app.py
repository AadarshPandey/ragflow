"""Streamlit entrypoint — RAG Platform."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.api_client import APIClient
from frontend.auth import require_auth

st.set_page_config(
    page_title="RAG Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_health_ready() -> dict[str, Any]:
    """Cache backend readiness check for 30s so page reruns avoid blocking on SQS/Qdrant pings."""
    return APIClient().health_ready()


def main() -> None:
    st.title("RAG Platform - Intelligent Document Q&A")
    st.caption(
        "Hybrid Retrieval (Amazon Titan Embed V2 512d + Qdrant BM25 + Amazon Rerank 1.0) | "
        "Docling | Amazon SQS FIFO | Amazon Nova 2 Lite + Nova Micro (Amazon Bedrock)"
    )

    with st.sidebar:
        st.subheader("System Health")
        try:
            health = _fetch_health_ready()
            status_label = health.get("status", "unknown")
            if status_label == "ready":
                st.success("Backend: ready")
            else:
                st.warning(f"Backend: {status_label}")
            checks = health.get("checks", {})
            for svc, detail in checks.items():
                st.caption(f"- **{svc}**: `{detail.get('status', 'unknown')}`")
            bedrock_info = checks.get("bedrock", {})
            if bedrock_info.get("model_id"):
                st.caption(
                    f"Models: `{bedrock_info['model_id']}` / "
                    f"`{bedrock_info.get('helper_model_id', 'n/a')}` "
                    f"(`{bedrock_info.get('region', 'us-west-2')}`)"
                )
        except Exception as exc:
            st.error(f"Backend: unreachable ({exc})")
        if st.button("Refresh Health", use_container_width=True):
            _fetch_health_ready.clear()
            st.rerun()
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
