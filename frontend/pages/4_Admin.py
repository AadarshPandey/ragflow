"""Admin dashboard: system metrics, SQS/DLQ management, users, and failed jobs."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIError
from frontend.auth import require_auth

st.set_page_config(page_title="Admin | RAG Platform", page_icon="🛠️", layout="wide")
st.header("Admin Control Plane")

client = require_auth()
user = st.session_state.get("current_user", {})
if user.get("role") != "admin":
    st.error("Administrator privileges are required to view this page.")
    st.stop()

try:
    stats = client.admin_stats()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Users", stats["users_total"])
    c2.metric("Knowledge Bases", stats["knowledge_bases_total"])
    c3.metric("Indexed Chunks", stats["total_chunks"])
    c4.metric(
        "SQS Visible / In-Flight",
        f"{stats['sqs_depths']['visible']} / {stats['sqs_depths']['in_flight']}",
    )
    c5.metric("SQS DLQ Depth", stats["sqs_depths"]["dlq_visible"])

    if stats["documents_by_status"]:
        st.caption(
            "Documents by status: "
            + ", ".join(f"**{k}**: `{v}`" for k, v in stats["documents_by_status"].items())
        )
except APIError as exc:
    st.error(exc.message)

tab_docs, tab_users, tab_dlq = st.tabs(["Failed & All Documents", "Users", "SQS Dead-Letter Queue"])

with tab_docs:
    doc_status = st.selectbox(
        "Status filter",
        ["failed", "all", "queued", "parsing", "indexed", "canceled", "deleting"],
    )
    res = client.admin_documents(status=None if doc_status == "all" else doc_status)
    docs = res.get("items", [])
    if not docs:
        st.info("No documents matching this status.")
    for doc in docs:
        with st.container(border=True):
            cols = st.columns([3.5, 1.5, 2])
            cols[0].markdown(f"**{doc['filename']}** (`{doc['status']}`)")
            if doc.get("error_message"):
                cols[0].error(doc["error_message"])
            cols[1].caption(f"Doc ID: `{doc['id'][:8]}...`")
            if cols[2].button("Reparse Document", key=f"adm_rep_{doc['id']}"):
                try:
                    client.reparse_document(doc["id"])
                    st.success("Re-enqueued document to SQS FIFO.")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

with tab_users:
    users = client.admin_users().get("items", [])
    for u in users:
        with st.container(border=True):
            u1, u2, u3 = st.columns([3, 1.5, 1.5])
            u1.markdown(f"**{u['email']}** - {u.get('full_name') or 'No name'}")
            new_role = u2.selectbox(
                "Role",
                ["user", "admin"],
                index=0 if u["role"] == "user" else 1,
                key=f"role_{u['id']}",
            )
            active = u3.toggle("Active", value=bool(u["is_active"]), key=f"act_{u['id']}")
            if new_role != u["role"] or active != bool(u["is_active"]):
                try:
                    client.admin_update_user(u["id"], {"role": new_role, "is_active": active})
                    st.success(f"Updated {u['email']}.")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

with tab_dlq:
    d1, d2 = st.columns([1, 3])
    if d1.button("Inspect DLQ Messages"):
        dlq = client.admin_dlq_inspect()
        st.session_state["dlq_preview"] = dlq.get("messages", [])
    if d2.button("Redrive up to 10 Messages to Main Queue", type="primary"):
        res = client.admin_dlq_redrive(max_messages=10)
        st.success(f"Redriven {res['redriven_count']} message(s) back to SQS FIFO.")
    for msg in st.session_state.get("dlq_preview", []):
        st.json(msg)
