"""Structure-preserving, token-aware document chunking via Docling HybridChunker."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.types.doc import DocItemLabel, DoclingDocument

from database.models import ChunkMethod
from ingestion.exceptions import PermanentIngestionError

logger = logging.getLogger(__name__)

MAX_CHUNK_TOKENS = 1024
DEFAULT_TIKTOKEN_ENCODING = "cl100k_base"
_MAX_SENTENCE_OVERLAP_TOKENS = 64
_MIN_TRAILING_CHUNK_TOKENS = 64
_MIN_TOKENS_FOR_OVERLAP = 60

_QA_SPLIT_RE = re.compile(r"(?im)^(?=(?:Q:|Question\s*\d*[:.]|###\s+))")
_PARAGRAPH_BREAK_RE = re.compile(r"\n{2,}")
_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?]+['\"\)\]\u201d\u2019]*)(\s+)")
_PRECEDING_WORD_RE = re.compile(r"([A-Za-z][A-Za-z.]*)$")
_LIST_NUMBER_RE = re.compile(r"(?:^|\s)\d+$")

# Common abbreviations and honorifics whose trailing period does not end a sentence.
_NON_BREAKING_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "rev",
        "hon",
        "capt",
        "cmdr",
        "lt",
        "col",
        "gen",
        "sgt",
        "cpl",
        "pvt",
        "fr",
        "gov",
        "pres",
        "sen",
        "rep",
        "vs",
        "etc",
        "no",
        "vol",
        "fig",
        "eq",
        "sec",
        "ch",
        "art",
        "dept",
        "inc",
        "ltd",
        "co",
        "corp",
        "est",
        "approx",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "p",
        "pp",
        "al",
    }
)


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
    """Offline fallback tokenizer used in isolated tests or when tiktoken cache is unavailable."""

    max_tokens: int = 448

    def count_tokens(self, text: str) -> int:
        return _whitespace_token_count(text)

    def get_max_tokens(self) -> int:
        return self.max_tokens

    def get_tokenizer(self) -> Any:
        return _whitespace_token_count


def load_chunk_tokenizer(
    encoding_name: str = DEFAULT_TIKTOKEN_ENCODING,
    max_tokens: int = 448,
) -> BaseTokenizer:
    """Load Docling's native OpenAITokenizer (tiktoken cl100k_base) with whitespace fallback."""
    bounded_max = min(max_tokens, MAX_CHUNK_TOKENS)
    try:
        import tiktoken

        encoding = tiktoken.get_encoding(encoding_name)
        return OpenAITokenizer(tokenizer=encoding, max_tokens=bounded_max)
    except Exception as exc:
        logger.warning(
            "Falling back to whitespace tokenizer for '%s' (%s)",
            encoding_name,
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


def _is_non_breaking_period(prefix: str) -> bool:
    """Return True if a trailing period belongs to an abbreviation, initial, or list number."""
    if _LIST_NUMBER_RE.search(prefix):
        return True
    match = _PRECEDING_WORD_RE.search(prefix)
    if not match:
        return False
    token = match.group(1)
    if len(token) == 1 and token.isalpha():
        return True
    if "." in token:
        return True
    return token.lower() in _NON_BREAKING_ABBREVIATIONS


def _split_into_sentences(text: str) -> list[str]:
    """Split text into complete sentences without breaking abbreviations or initials."""
    sentences: list[str] = []
    for paragraph in _PARAGRAPH_BREAK_RE.split(text.strip()):
        para = paragraph.strip()
        if not para:
            continue
        start = 0
        for match in _SENTENCE_BOUNDARY_RE.finditer(para):
            punct = match.group(1)
            if punct == "." and _is_non_breaking_period(para[: match.start()]):
                continue
            end = match.end(1)
            candidate = para[start:end].strip()
            if candidate:
                sentences.append(candidate)
            start = match.end()
        remainder = para[start:].strip()
        if remainder:
            sentences.append(remainder)
    return sentences


def _split_long_unit_by_words(
    text: str,
    tokenizer: BaseTokenizer,
    max_tokens: int,
) -> list[str]:
    """Fallback word-level split used only when a single sentence exceeds max_tokens."""
    words = text.split()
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


def _rebalance_trailing_group(
    groups: list[list[str]],
    tokenizer: BaseTokenizer,
    base_limit: int,
    min_trailing_tokens: int,
) -> None:
    """Prevent tiny trailing orphan chunks by merging or shifting complete sentences."""
    if len(groups) < 2 or min_trailing_tokens <= 0:
        return
    prev = groups[-2]
    last = groups[-1]
    last_tokens = tokenizer.count_tokens(" ".join(last))
    if last_tokens >= min_trailing_tokens:
        return

    merged = [*prev, *last]
    if tokenizer.count_tokens(" ".join(merged)) <= base_limit:
        groups[-2] = merged
        groups.pop()
        return

    prev_tokens = tokenizer.count_tokens(" ".join(prev))
    target_tail = min(base_limit // 2, max(min_trailing_tokens, (prev_tokens + last_tokens) // 2))
    while len(prev) > 1:
        moved = prev[-1]
        candidate_last = [moved, *last]
        cand_tokens = tokenizer.count_tokens(" ".join(candidate_last))
        if cand_tokens > base_limit:
            break
        prev.pop()
        last.insert(0, moved)
        if cand_tokens >= target_tail:
            break


def _split_text_to_token_budget(
    text: str,
    tokenizer: BaseTokenizer,
    max_tokens: int,
    *,
    allow_overlap: bool = True,
) -> list[str]:
    """Split text cleanly on sentence boundaries with overlap and balanced trailing chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if tokenizer.count_tokens(cleaned) <= max_tokens:
        return [cleaned]

    overlap_tokens = (
        min(_MAX_SENTENCE_OVERLAP_TOKENS, max_tokens // 6)
        if allow_overlap and max_tokens >= _MIN_TOKENS_FOR_OVERLAP
        else 0
    )
    min_trailing_tokens = (
        min(_MIN_TRAILING_CHUNK_TOKENS, max_tokens // 4)
        if max_tokens >= _MIN_TOKENS_FOR_OVERLAP
        else 0
    )
    base_limit = max(16, max_tokens - overlap_tokens)

    units: list[str] = []
    for sentence in _split_into_sentences(cleaned):
        if tokenizer.count_tokens(sentence) <= base_limit:
            units.append(sentence)
        else:
            units.extend(_split_long_unit_by_words(sentence, tokenizer, base_limit))

    if not units:
        return []

    groups: list[list[str]] = []
    current: list[str] = []
    for unit in units:
        candidate = " ".join([*current, unit])
        if current and tokenizer.count_tokens(candidate) > base_limit:
            groups.append(current)
            current = [unit]
        else:
            current.append(unit)
    if current:
        groups.append(current)

    _rebalance_trailing_group(groups, tokenizer, base_limit, min_trailing_tokens)

    if len(groups) == 1 or overlap_tokens <= 0:
        return [" ".join(group) for group in groups]

    segments: list[str] = [" ".join(groups[0])]
    for idx in range(1, len(groups)):
        prev_group = groups[idx - 1]
        cur_group = groups[idx]
        overlap_units: list[str] = []
        # Borrow up to overlap_tokens of trailing complete sentences from the previous chunk
        # without duplicating the whole previous chunk or exceeding max_tokens.
        for unit in reversed(prev_group):
            if len(overlap_units) + 1 >= len(prev_group):
                break
            trial_overlap = [unit, *overlap_units]
            if tokenizer.count_tokens(" ".join(trial_overlap)) > overlap_tokens:
                break
            if tokenizer.count_tokens(" ".join([*trial_overlap, *cur_group])) > max_tokens:
                break
            overlap_units = trial_overlap
        segments.append(" ".join([*overlap_units, *cur_group]))
    return segments


def _single_text_item_info(chunk: Any) -> tuple[str, str] | None:
    """Return (self_ref, full_text) when a HybridChunker chunk comes from one non-table TextItem."""
    meta = getattr(chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", None) or []
    if len(doc_items) != 1:
        return None
    item = doc_items[0]
    if getattr(item, "label", None) == DocItemLabel.TABLE:
        return None
    self_ref = getattr(item, "self_ref", None)
    item_text = getattr(item, "text", None)
    if isinstance(self_ref, str) and isinstance(item_text, str) and item_text.strip():
        return self_ref, item_text.strip()
    return None


def _extract_context_prefix(chunker: HybridChunker, chunk: Any) -> str:
    """Extract the exact heading/context prefix prepended by Docling HybridChunker.contextualize."""
    contextualized = chunker.contextualize(chunk)
    raw_text = str(getattr(chunk, "text", "") or "")
    if raw_text and contextualized.endswith(raw_text):
        return contextualized[: len(contextualized) - len(raw_text)]
    headings = _extract_headings_from_chunk(chunk)
    return ("\n".join(headings) + "\n") if headings else ""


def _split_prefixed_prose(
    *,
    prefix: str,
    body_text: str,
    tokenizer: BaseTokenizer,
    limit: int,
) -> list[str]:
    """Split oversized prose while preserving Docling heading prefixes and strict token bounds."""
    prefix_tokens = tokenizer.count_tokens(prefix) if prefix else 0
    if prefix_tokens >= limit - 16:
        return _split_text_to_token_budget(f"{prefix}{body_text}".strip(), tokenizer, limit)

    body_limit = limit - prefix_tokens
    pieces = _split_text_to_token_budget(body_text, tokenizer, body_limit)
    out: list[str] = []
    for piece in pieces:
        combined = f"{prefix}{piece}".strip() if prefix else piece.strip()
        if not combined:
            continue
        if tokenizer.count_tokens(combined) <= limit:
            out.append(combined)
        else:
            out.extend(_split_text_to_token_budget(combined, tokenizer, limit, allow_overlap=False))
    return out


class DocumentChunker:
    """Produces contextualized, token-bounded DocumentChunk objects for a DoclingDocument."""

    def __init__(
        self,
        embedding_model: str = "amazon.titan-embed-text-v2:0",
        max_tokens: int = 448,
        tokenizer: BaseTokenizer | None = None,
    ) -> None:
        del embedding_model
        self._max_tokens = min(max_tokens, MAX_CHUNK_TOKENS)
        self._tokenizer = tokenizer or load_chunk_tokenizer(max_tokens=self._max_tokens)

    def chunk_document(
        self,
        doc: DoclingDocument,
        method: ChunkMethod | str = ChunkMethod.GENERAL,
        max_tokens: int | None = None,
    ) -> list[DocumentChunk]:
        """Chunk a DoclingDocument using the configured KB chunking template."""
        target_method = ChunkMethod(method) if isinstance(method, str) else method
        limit = min(max_tokens or self._max_tokens, MAX_CHUNK_TOKENS)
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
        raw_chunks = list(chunker.chunk(dl_doc=doc))
        results: list[tuple[str, list[int], list[str]]] = []

        idx = 0
        total = len(raw_chunks)
        while idx < total:
            chunk = raw_chunks[idx]
            pages = _extract_pages_from_chunk(chunk)
            headings = _extract_headings_from_chunk(chunk)
            item_info = _single_text_item_info(chunk)

            # When HybridChunker splits one oversized prose TextItem across multiple chunks,
            # its internal semchunk splitter can break abbreviations (e.g. "Mr. | Balan.") and
            # leave tiny trailing orphan stubs with zero overlap. Re-split that item cleanly on
            # abbreviation-safe sentence boundaries with overlap while preserving heading context.
            if item_info is not None:
                self_ref, full_item_text = item_info
                run_end = idx + 1
                while run_end < total:
                    nxt = raw_chunks[run_end]
                    nxt_info = _single_text_item_info(nxt)
                    if (
                        nxt_info is not None
                        and nxt_info[0] == self_ref
                        and _extract_headings_from_chunk(nxt) == headings
                    ):
                        run_end += 1
                    else:
                        break

                if run_end - idx >= 2:
                    merged_pages = (
                        sorted(
                            {
                                p
                                for c in raw_chunks[idx:run_end]
                                for p in _extract_pages_from_chunk(c)
                            }
                        )
                        or pages
                    )
                    prefix = _extract_context_prefix(chunker, chunk)
                    for piece in _split_prefixed_prose(
                        prefix=prefix,
                        body_text=full_item_text,
                        tokenizer=tokenizer,
                        limit=limit,
                    ):
                        results.append((piece, merged_pages, headings))
                    idx = run_end
                    continue

            contextualized = chunker.contextualize(chunk).strip()
            if contextualized:
                for piece in _split_text_to_token_budget(contextualized, tokenizer, limit):
                    results.append((piece, pages, headings))
            idx += 1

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
