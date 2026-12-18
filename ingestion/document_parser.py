"""Docling layout-aware document parser with OCR, tables, and page furniture removal."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DocItemLabel, DoclingDocument

from ingestion.exceptions import PermanentIngestionError

logger = logging.getLogger(__name__)

_FURNITURE_LABELS = frozenset(
    {
        DocItemLabel.PAGE_HEADER,
        DocItemLabel.PAGE_FOOTER,
        DocItemLabel.DOCUMENT_INDEX,
    }
)


@dataclass(slots=True)
class ParsedDocument:
    """Output of Docling conversion after stripping page headers/footers/TOC."""

    docling_doc: DoclingDocument
    docling_json: dict[str, Any]
    page_count: int


def strip_page_furniture(doc: DoclingDocument) -> int:
    """Remove page headers, page footers, and document TOC items before chunking."""
    to_remove = [
        item
        for item, _level in doc.iterate_items()
        if getattr(item, "label", None) in _FURNITURE_LABELS
    ]
    if not to_remove:
        return 0
    doc.delete_items(node_items=to_remove)
    return len(to_remove)


class DoclingDocumentParser:
    """Wraps Docling DocumentConverter configured for PDF OCR, tables, and multi-format docs."""

    def __init__(
        self,
        *,
        enable_ocr: bool = True,
        enable_table_structure: bool = True,
        max_pages: int = 500,
    ) -> None:
        self._max_pages = max_pages
        pdf_opts = PdfPipelineOptions(
            do_ocr=enable_ocr,
            do_table_structure=enable_table_structure,
        )
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
            }
        )

    def parse_file(self, file_path: Path) -> ParsedDocument:
        """Convert a local file into a cleaned DoclingDocument + JSON export."""
        if not file_path.exists():
            raise PermanentIngestionError("FILE_NOT_FOUND", f"File not found: {file_path.name}")
        if file_path.stat().st_size == 0:
            raise PermanentIngestionError("EMPTY_FILE", f"File '{file_path.name}' is empty.")

        try:
            result = self._converter.convert(
                file_path,
                raises_on_error=True,
                max_num_pages=self._max_pages,
            )
        except PermanentIngestionError:
            raise
        except Exception as exc:
            msg = str(exc)
            lowered = msg.lower()
            if "password" in lowered or "encrypt" in lowered:
                raise PermanentIngestionError(
                    "ENCRYPTED_DOCUMENT",
                    f"Encrypted or password-protected document cannot be parsed: {msg}",
                ) from exc
            if "page" in lowered and ("limit" in lowered or "max" in lowered):
                raise PermanentIngestionError(
                    "MAX_PAGES_EXCEEDED",
                    f"Document exceeds maximum allowed page count ({self._max_pages}).",
                ) from exc
            raise PermanentIngestionError(
                "DOCLING_CONVERSION_ERROR",
                f"Failed to parse document '{file_path.name}': {msg}",
            ) from exc

        if result.status not in {ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS}:
            raise PermanentIngestionError(
                "DOCLING_CONVERSION_FAILED",
                f"Docling conversion ended with status '{result.status}'.",
            )

        doc = result.document
        page_count = len(doc.pages) if hasattr(doc, "pages") and doc.pages else 1
        if page_count > self._max_pages:
            raise PermanentIngestionError(
                "MAX_PAGES_EXCEEDED",
                f"Document has {page_count} pages, exceeding limit of {self._max_pages}.",
            )

        removed = strip_page_furniture(doc)
        docling_json: dict[str, Any] = doc.export_to_dict()

        logger.info(
            "Parsed document with Docling",
            extra={
                "file": file_path.name,
                "pages": page_count,
                "furniture_removed": removed,
            },
        )
        return ParsedDocument(
            docling_doc=doc,
            docling_json=docling_json,
            page_count=page_count,
        )
