"""Documents upload, live animated ingestion progress, chunk preview, and job logs page."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from frontend.api_client import APIError
from frontend.auth import require_auth

st.set_page_config(page_title="Documents | RAG Platform", layout="wide")

_ACTIVE_STATUSES = frozenset({"uploaded", "queued", "parsing", "chunking", "embedding"})
_PIPELINE_STAGES: tuple[tuple[str, str], ...] = (
    ("queued", "Queued"),
    ("parsing", "Parsing"),
    ("chunking", "Chunking"),
    ("embedding", "Embedding"),
    ("indexed", "Indexed"),
)

_PROGRESS_CSS = """
<style>
@keyframes rag-spin {
  to { transform: rotate(360deg); }
}
@keyframes rag-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(0.85); }
}
@keyframes rag-stripes {
  0% { background-position: 0 0; }
  100% { background-position: 40px 0; }
}
@keyframes rag-indeterminate {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(350%); }
}
.rag-live-banner {
  border: 1px solid rgba(59, 130, 246, 0.35);
  background: rgba(59, 130, 246, 0.08);
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 14px;
}
.rag-live-header {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 600;
  font-size: 0.95rem;
  margin-bottom: 8px;
}
.rag-pulse-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #3b82f6;
  box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.25);
  animation: rag-pulse 1.4s ease-in-out infinite;
  display: inline-block;
  flex-shrink: 0;
}
.rag-indeterminate-track {
  height: 5px;
  border-radius: 999px;
  background: rgba(59, 130, 246, 0.18);
  overflow: hidden;
  position: relative;
}
.rag-indeterminate-bar {
  width: 30%;
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #2563eb, #38bdf8, #2563eb);
  animation: rag-indeterminate 1.5s ease-in-out infinite;
}
.rag-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  text-transform: uppercase;
}
.rag-badge-active {
  background: rgba(59, 130, 246, 0.14);
  color: #3b82f6;
  border: 1px solid rgba(59, 130, 246, 0.35);
}
.rag-badge-indexed {
  background: rgba(34, 197, 94, 0.14);
  color: #16a34a;
  border: 1px solid rgba(34, 197, 94, 0.35);
}
.rag-badge-failed {
  background: rgba(239, 68, 68, 0.14);
  color: #dc2626;
  border: 1px solid rgba(239, 68, 68, 0.35);
}
.rag-badge-canceled {
  background: rgba(148, 163, 184, 0.18);
  color: #64748b;
  border: 1px solid rgba(148, 163, 184, 0.35);
}
.rag-spinner {
  width: 12px;
  height: 12px;
  border: 2px solid rgba(59, 130, 246, 0.25);
  border-top-color: #3b82f6;
  border-radius: 50%;
  animation: rag-spin 0.75s linear infinite;
  display: inline-block;
  flex-shrink: 0;
}
.rag-bar-wrap {
  margin-top: 4px;
}
.rag-bar-label {
  display: flex;
  justify-content: space-between;
  font-size: 0.78rem;
  opacity: 0.85;
  margin-bottom: 4px;
}
.rag-bar-track {
  width: 100%;
  height: 9px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.22);
  overflow: hidden;
}
.rag-bar-fill-active {
  height: 100%;
  border-radius: 999px;
  background-color: #2563eb;
  background-image: linear-gradient(
    45deg,
    rgba(255, 255, 255, 0.28) 25%,
    transparent 25%,
    transparent 50%,
    rgba(255, 255, 255, 0.28) 50%,
    rgba(255, 255, 255, 0.28) 75%,
    transparent 75%,
    transparent
  );
  background-size: 40px 40px;
  animation: rag-stripes 1s linear infinite;
  transition: width 0.4s ease;
}
.rag-bar-fill-indexed {
  height: 100%;
  border-radius: 999px;
  background: #16a34a;
}
.rag-bar-fill-failed {
  height: 100%;
  border-radius: 999px;
  background: #dc2626;
}
.rag-bar-fill-canceled {
  height: 100%;
  border-radius: 999px;
  background: #94a3b8;
}
.rag-stepper {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-top: 8px;
  font-size: 0.74rem;
}
.rag-step {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 7px;
  border-radius: 6px;
  border: 1px solid rgba(148, 163, 184, 0.28);
  opacity: 0.55;
}
.rag-step-done {
  border-color: rgba(34, 197, 94, 0.45);
  background: rgba(34, 197, 94, 0.1);
  color: #16a34a;
  opacity: 1;
}
.rag-step-current {
  border-color: rgba(59, 130, 246, 0.55);
  background: rgba(59, 130, 246, 0.14);
  color: #3b82f6;
  font-weight: 600;
  opacity: 1;
  animation: rag-pulse 1.6s ease-in-out infinite;
}
</style>
"""


def _render_status_badge(status_val: str) -> str:
    safe_status = html.escape(status_val)
    if status_val in _ACTIVE_STATUSES:
        return (
            '<span class="rag-badge rag-badge-active">'
            '<span class="rag-spinner"></span>'
            f"{safe_status}</span>"
        )
    if status_val == "indexed":
        return f'<span class="rag-badge rag-badge-indexed">{safe_status}</span>'
    if status_val == "failed":
        return f'<span class="rag-badge rag-badge-failed">{safe_status}</span>'
    return f'<span class="rag-badge rag-badge-canceled">{safe_status}</span>'


def _render_progress_widget(doc: dict[str, Any]) -> str:
    status_val = str(doc.get("status", "queued"))
    raw_progress = min(max(float(doc.get("progress", 0.0)), 0.0), 1.0)
    pct = round(raw_progress * 100)
    msg = html.escape(str(doc.get("progress_message") or status_val.capitalize()))

    if status_val in _ACTIVE_STATUSES:
        # Keep a minimum animated stripe fill so queued (0%) clearly shows motion
        visual_pct = max(pct, 12)
        fill_cls = "rag-bar-fill-active"
    elif status_val == "indexed":
        visual_pct = 100
        pct = 100
        fill_cls = "rag-bar-fill-indexed"
    elif status_val == "failed":
        visual_pct = max(pct, 100)
        fill_cls = "rag-bar-fill-failed"
    else:
        visual_pct = pct
        fill_cls = "rag-bar-fill-canceled"

    stepper_html = ""
    if status_val in _ACTIVE_STATUSES:
        stage_keys = [k for k, _ in _PIPELINE_STAGES]
        normalized = "queued" if status_val == "uploaded" else status_val
        curr_idx = stage_keys.index(normalized) if normalized in stage_keys else 0
        chips: list[str] = []
        for idx, (_key, label) in enumerate(_PIPELINE_STAGES):
            if idx < curr_idx:
                chips.append(f'<span class="rag-step rag-step-done">{label}</span>')
            elif idx == curr_idx:
                chips.append(f'<span class="rag-step rag-step-current">{label}</span>')
            else:
                chips.append(f'<span class="rag-step">{label}</span>')
        stepper_html = f'<div class="rag-stepper">{"".join(chips)}</div>'

    return (
        '<div class="rag-bar-wrap">'
        f'<div class="rag-bar-label"><span>{msg}</span><span>{pct}%</span></div>'
        '<div class="rag-bar-track">'
        f'<div class="{fill_cls}" style="width: {visual_pct}%;"></div>'
        "</div>"
        f"{stepper_html}"
        "</div>"
    )


st.markdown(_PROGRESS_CSS, unsafe_allow_html=True)
st.header("Documents & Async Ingestion")

client = require_auth()
kbs = client.list_kbs().get("items", [])
if not kbs:
    st.info("Create a Knowledge Base first on the **Knowledge Bases** page.")
    st.stop()

kb_map = {f"{kb['name']} ({kb['document_count']} docs)": kb for kb in kbs}
selected_label = st.selectbox("Select Knowledge Base", list(kb_map.keys()))
kb = kb_map[selected_label]
kb_id = kb["id"]

# --- Upload section ---
uploader_key = st.session_state.setdefault("doc_uploader_key", 0)
upload_flash = st.session_state.pop("doc_upload_flash", None)
if upload_flash:
    st.success(upload_flash)

with st.container(border=True):
    st.subheader("Upload Documents")
    uploaded = st.file_uploader(
        "Supported: PDF, DOCX, PPTX, XLSX, HTML, MD, TXT, PNG, JPG (max 50 MB)",
        type=["pdf", "docx", "pptx", "xlsx", "html", "md", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"doc_uploader_{uploader_key}",
    )
    if uploaded and st.button("Upload & Enqueue to SQS", type="primary"):
        with st.status(
            f"Uploading and queuing {len(uploaded)} document(s)...", expanded=True
        ) as upload_status:
            st.write("Validating files and streaming to S3...")
            payload = [
                (f.name, f.getvalue(), f.type or "application/octet-stream") for f in uploaded
            ]
            try:
                res = client.upload_documents(kb_id, payload)
                count = len(res["documents"])
                upload_status.update(
                    label=f"Queued {count} document(s) for background ingestion.",
                    state="complete",
                    expanded=False,
                )
                st.session_state["doc_uploader_key"] = uploader_key + 1
                st.session_state["doc_upload_flash"] = (
                    f"Uploaded and queued {count} document(s). "
                    "Live ingestion progress is shown below."
                )
                st.rerun()
            except APIError as exc:
                upload_status.update(label="Upload failed", state="error", expanded=True)
                st.error(f"{exc.code}: {exc.message}")

st.divider()

# --- Status table with auto-refresh fragment (every 3 seconds) ---
fcol1, fcol2, fcol3 = st.columns([2, 2, 1])
status_filter = fcol1.selectbox(
    "Filter by Status",
    ["all", "queued", "parsing", "chunking", "embedding", "indexed", "failed", "canceled"],
)
search_q = fcol2.text_input("Search filename")
if fcol3.button("Refresh", use_container_width=True):
    st.rerun()


@st.fragment(run_every="3s")
def render_document_table() -> None:
    res = client.list_documents(
        kb_id,
        status=None if status_filter == "all" else status_filter,
        q=search_q or None,
    )
    docs = res.get("items", [])
    if not docs:
        st.info("No documents found for this filter.")
        return

    active_docs = [d for d in docs if d.get("status") in _ACTIVE_STATUSES]
    if active_docs:
        active_names = ", ".join(html.escape(str(d["filename"])) for d in active_docs[:3])
        extra = f" +{len(active_docs) - 3} more" if len(active_docs) > 3 else ""
        st.markdown(
            '<div class="rag-live-banner">'
            '<div class="rag-live-header">'
            '<span class="rag-pulse-dot"></span>'
            f"<span>Ingestion in progress: {len(active_docs)} document(s) processing "
            f"({active_names}{extra}) — auto-refreshing every 3s</span>"
            "</div>"
            '<div class="rag-indeterminate-track">'
            '<div class="rag-indeterminate-bar"></div>'
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    for doc in docs:
        with st.container(border=True):
            cols = st.columns([2.6, 2.4, 0.9, 1.0, 2.3])
            safe_name = html.escape(str(doc["filename"]))
            badge_html = _render_status_badge(str(doc["status"]))
            cols[0].markdown(
                f"**{safe_name}** &nbsp; {badge_html}",
                unsafe_allow_html=True,
            )
            cols[0].caption(
                f"Chunks: `{doc['chunk_count']}` | Pages: `{doc.get('page_count') or '-'}`"
            )
            if doc.get("error_message"):
                cols[0].error(doc["error_message"])

            cols[1].markdown(_render_progress_widget(doc), unsafe_allow_html=True)

            enabled = cols[2].toggle(
                "Enabled", value=bool(doc["is_enabled"]), key=f"en_{doc['id']}"
            )
            if enabled != bool(doc["is_enabled"]):
                try:
                    with st.spinner("Updating document..."):
                        client.update_document(doc["id"], {"is_enabled": enabled})
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

            if cols[3].button("Reparse", key=f"rep_{doc['id']}"):
                try:
                    with st.spinner(f"Queuing reparse for {doc['filename']}..."):
                        client.reparse_document(doc["id"])
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

            b1, b2, b3 = cols[4].columns(3)
            if doc["status"] in _ACTIVE_STATUSES and b1.button("Cancel", key=f"can_{doc['id']}"):
                try:
                    with st.spinner("Requesting cancellation..."):
                        client.cancel_document(doc["id"])
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)
            is_inspected = st.session_state.get("inspect_doc_id") == doc["id"]
            if b2.button(
                "Logs/Chunks",
                key=f"inspect_{doc['id']}",
                type="primary" if is_inspected else "secondary",
            ):
                st.session_state["inspect_doc_id"] = doc["id"]
                st.session_state["inspect_doc_name"] = doc["filename"]
                st.rerun(scope="app")
            if b3.button("Delete", key=f"del_{doc['id']}"):
                try:
                    with st.spinner(f"Deleting {doc['filename']}..."):
                        client.delete_document(doc["id"])
                    if st.session_state.get("inspect_doc_id") == doc["id"]:
                        st.session_state.pop("inspect_doc_id", None)
                        st.session_state.pop("inspect_doc_name", None)
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)


render_document_table()

# --- Inspector drawer (Chunk Preview & Job History) ---
inspect_id = st.session_state.get("inspect_doc_id")
if inspect_id:
    st.divider()
    hdr_col, close_col = st.columns([6, 1])
    hdr_col.subheader(f"Inspector: {st.session_state.get('inspect_doc_name', inspect_id)}")
    if close_col.button("Close", key="close_inspector", use_container_width=True):
        st.session_state.pop("inspect_doc_id", None)
        st.session_state.pop("inspect_doc_name", None)
        st.rerun()
    tab_chunks, tab_jobs = st.tabs(["Chunk Preview", "Ingestion Job Logs"])
    with tab_chunks:
        try:
            with st.spinner("Loading chunks..."):
                chunk_data = client.list_document_chunks(inspect_id, page=1, page_size=25)
            chunks = chunk_data.get("items", [])
            if not chunks:
                st.info("No indexed chunks available yet.")
            for ch in chunks:
                with st.expander(
                    f"Chunk #{ch['chunk_index']} | Pages: {ch['page_numbers']} | "
                    f"{' > '.join(ch['headings']) if ch['headings'] else 'No heading'}"
                ):
                    st.write(ch["content"])
        except APIError as exc:
            st.error(exc.message)
    with tab_jobs:
        try:
            with st.spinner("Loading ingestion job logs..."):
                jobs = client.list_document_jobs(inspect_id)
            for job in jobs:
                with st.expander(
                    f"Attempt #{job['attempt']} | Status: `{job['status']}` | "
                    f"Trigger: `{job['trigger']}` | Duration: `{job.get('duration_ms') or '-'} ms`"
                ):
                    st.json(
                        {
                            "job_id": job["id"],
                            "sqs_message_id": job["sqs_message_id"],
                            "receive_count": job["receive_count"],
                            "stage_timings": job["stage_timings"],
                            "error_type": job["error_type"],
                            "error_message": job["error_message"],
                        }
                    )
                    for ev in job.get("events", []):
                        msg = ev["message"]
                        st.caption(f"[{ev['created_at']}] **{ev['stage']}** ({ev['level']}): {msg}")
        except APIError as exc:
            st.error(exc.message)
