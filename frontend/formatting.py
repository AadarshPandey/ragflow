"""Pure text formatting helpers for the Streamlit frontend (no Streamlit runtime side effects)."""

from __future__ import annotations

import html
import re

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


def format_superscript_citations(text: str) -> str:
    """Escape raw HTML in model output before formatting inline [n] citations as superscripts."""
    escaped = html.escape(text, quote=False)
    return _CITATION_MARKER_RE.sub(r"<sup>[\1]</sup>", escaped)
