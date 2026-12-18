"""Structure-preserving, token-aware document chunking via Docling HybridChunker."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DocItemLabel, DoclingDocument

from database.models import ChunkMethod
from ingestion.exceptions import PermanentIngestionError

logger = logging.getLogger(__name__)

_QA_SPLIT_RE = re.compile(r"(?im)^(?=(?:Q:|Question\s*\d*[:.]|###\s+))")


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """Normalized chunk ready for dense+sparse embedding and Qdrant indexing."""

    chunk_index: int
    text: str
    page_numbers: list[int]
    headings: list[str]
    token_count: int


def _whitespace_token_count(text: str) -> int:
    return len(text.split())


class _FallbackWhitespaceTokenizer(BaseTokenizer):
    """Offline fallback tokenizer used only when HuggingFace model cache is unavailable in tests."""

    max_tokens: int = 448

    def count_tokens(self, text: str) -> int:
        return _whitespace_token_count(text)

    def get_max_tokens(self) -> int:
        return self.max_tokens

    def get_tokenizer(self) -> Any:
        return _whitespace_token_count


def load_chunk_tokenizer(model_name: str, max_tokens: int = 448) -> BaseTokenizer:
    """Load the BGE HuggingFace tokenizer (with graceful offline fallback for isolated tests)."""
    bounded_max = min(max_tokens, 512)
    try:
        return HuggingFaceTokenizer.from_pretrained(
            model_name=model_name,
            max_tokens=bounded_max,
        )
    except Exception as exc:
        logger.warning(
            "Falling back to whitespace tokenizer for '%s' (%s)",
            model_name,
            exc,
        )
        return _FallbackWhitespaceTokenizer(max_tokens=bounded_max)


def _extract_pages_from_chunk(chunk: Any) -> list[int]:
    pages: set[int] = set()
    meta = getattr(chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", None) or []
    for item in doc_items:
        for prov in getattr(item, "prov", None) or []:
            page_no = getattr(prov, "page_no", None)
            if isinstance(page_no, int):
                pages.add(page_no)
    return sorted(pages) if pages else [1]


def _extract_headings_from_chunk(chunk: Any) -> list[str]:
    meta = getattr(chunk, "meta", None)
    raw = getattr(meta, "headings", None) or []
    return [str(h).strip() for h in raw if str(h).strip()]


def _split_text_to_token_budget(
    text: str,
    tokenizer: BaseTokenizer,
    max_tokens: int,
) -> list[str]:
    """Guarantee no chunk exceeds max_tokens by splitting cleanly on sentences/words."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if tokenizer.count_tokens(cleaned) <= max_tokens:
        return [cleaned]

    words = cleaned.split()
    segments: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and tokenizer.count_tokens(candidate) > max_tokens:
            segments.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        segments.append(" ".join(current))
    return segments


class DocumentChunker:
    """Produces contextualized, token-bounded DocumentChunk objects for a DoclingDocument."""

    def __init__(
        self,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        max_tokens: int = 448,
        tokenizer: BaseTokenizer | None = None,
    ) -> None:
        self._max_tokens = min(max_tokens, 512)
        self._tokenizer = tokenizer or load_chunk_tokenizer(embedding_model, self._max_tokens)

    @property
    def tokenizer(self) -> BaseTokenizer:
        return self._tokenizer

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def chunk_document(
        self,
        doc: DoclingDocument,
        method: ChunkMethod | str = ChunkMethod.GENERAL,
        max_tokens: int | None = None,
    ) -> list[DocumentChunk]:
        """Chunk a DoclingDocument using the configured KB chunking template."""
        target_method = ChunkMethod(method) if isinstance(method, str) else method
        limit = min(max_tokens or self._max_tokens, 512)
        tok = self._tokenizer

        if target_method == ChunkMethod.PRESENTATION:
            raw_items = self._chunk_presentation(doc, tok, limit)
        elif target_method == ChunkMethod.TABLE:
            raw_items = self._chunk_table(doc, tok, limit)
        elif target_method == ChunkMethod.QA:
            raw_items = self._chunk_qa(doc, tok, limit)
        elif target_method == ChunkMethod.ONE:
            raw_items = self._chunk_one(doc, tok, limit)
        else:
            raw_items = self._chunk_general(doc, tok, limit)

        chunks: list[DocumentChunk] = []
        for idx, (text, pages, headings) in enumerate(raw_items):
            cleaned = text.strip()
            if not cleaned:
                continue
            token_count = tok.count_tokens(cleaned)
            chunks.append(
                DocumentChunk(
                    chunk_index=idx,
                    text=cleaned,
                    page_numbers=pages or [1],
                    headings=headings,
                    token_count=token_count,
                )
            )

        if not chunks:
            raise PermanentIngestionError(
                "EMPTY_DOCUMENT",
                "Document produced zero non-empty text chunks after parsing.",
            )
        return chunks

    def _chunk_general(
        self,
        doc: DoclingDocument,
        tokenizer: BaseTokenizer,
        limit: int,
    ) -> list[tuple[str, list[int], list[str]]]:
        chunker = HybridChunker(
            tokenizer=tokenizer,
            merge_peers=True,
            repeat_table_header=True,
        )
        results: list[tuple[str, list[int], list[str]]] = []
        for chunk in chunker.chunk(dl_doc=doc):
            contextualized = chunker.contextualize(chunk).strip()
            if not contextualized:
                continue
            pages = _extract_pages_from_chunk(chunk)
            headings = _extract_headings_from_chunk(chunk)
            for piece in _split_text_to_token_budget(contextualized, tokenizer, limit):
                results.append((piece, pages, headings))
        return results

    def _chunk_presentation(
        self,
        doc: DoclingDocument,
        tokenizer: BaseTokenizer,
        limit: int,
    ) -> list[tuple[str, list[int], list[str]]]:
        """Group document elements by slide/page so each slide forms a cohesive chunk."""
        by_page: dict[int, list[str]] = {}
        headings_by_page: dict[int, list[str]] = {}

        for item, _level in doc.iterate_items():
            text = getattr(item, "text", None)
            if not text or not str(text).strip():
                continue
            provs = getattr(item, "prov", None) or []
            page_no = provs[0].page_no if provs and hasattr(provs[0], "page_no") else 1
            by_page.setdefault(page_no, []).append(str(text).strip())
            if getattr(item, "label", None) == DocItemLabel.SECTION_HEADER:
                headings_by_page.setdefault(page_no, []).append(str(text).strip())

        if not by_page:
            return self._chunk_general(doc, tokenizer, limit)

        results: list[tuple[str, list[int], list[str]]] = []
        for page_no in sorted(by_page):
            combined = "\n".join(by_page[page_no]).strip()
            headings = headings_by_page.get(page_no, [])
            for piece in _split_text_to_token_budget(combined, tokenizer, limit):
                results.append((piece, [page_no], headings))
        return results

    def _chunk_table(
        self,
        doc: DoclingDocument,
        tokenizer: BaseTokenizer,
        limit: int,
    ) -> list[tuple[str, list[int], list[str]]]:
        """Emit row-level chunks with table headers repeated; fallback to HybridChunker."""
        results: list[tuple[str, list[int], list[str]]] = []
        tables = getattr(doc, "tables", None) or []
        for table in tables:
            provs = getattr(table, "prov", None) or []
            pages = sorted({p.page_no for p in provs if hasattr(p, "page_no")}) or [1]
            try:
                df = table.export_to_dataframe(doc=doc)
                headers = [str(col) for col in df.columns]
                for _, row in df.iterrows():
                    row_pairs = [f"{col}: {row[col]}" for col in headers]
                    row_text = " | ".join(row_pairs).strip()
                    for piece in _split_text_to_token_budget(row_text, tokenizer, limit):
                        results.append((piece, pages, ["Table"]))
            except Exception:
                md = (
                    table.export_to_markdown(doc=doc)
                    if hasattr(table, "export_to_markdown")
                    else ""
                )
                for piece in _split_text_to_token_budget(md, tokenizer, limit):
                    results.append((piece, pages, ["Table"]))

        if not results:
            return self._chunk_general(doc, tokenizer, limit)
        return results

    def _chunk_qa(
        self,
        doc: DoclingDocument,
        tokenizer: BaseTokenizer,
        limit: int,
    ) -> list[tuple[str, list[int], list[str]]]:
        """Split FAQ / Q&A documents cleanly on question markers."""
        md = doc.export_to_markdown().strip()
        blocks = [b.strip() for b in _QA_SPLIT_RE.split(md) if b.strip()]
        if len(blocks) <= 1:
            return self._chunk_general(doc, tokenizer, limit)

        results: list[tuple[str, list[int], list[str]]] = []
        for block in blocks:
            first_line = block.splitlines()[0].lstrip("# ").strip()
            for piece in _split_text_to_token_budget(block, tokenizer, limit):
                results.append((piece, [1], [first_line[:120]]))
        return results

    def _chunk_one(
        self,
        doc: DoclingDocument,
        tokenizer: BaseTokenizer,
        limit: int,
    ) -> list[tuple[str, list[int], list[str]]]:
        """Keep short documents intact as one chunk (splits only if exceeding token limit)."""
        md = doc.export_to_markdown().strip()
        pages = sorted(doc.pages.keys()) if getattr(doc, "pages", None) else [1]
        return [(piece, pages, []) for piece in _split_text_to_token_budget(md, tokenizer, limit)]
