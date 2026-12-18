"""Reproducible fixture generator for PDF, table PDF, DOCX, PPTX, Markdown, and negative cases."""

from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument
from pptx import Presentation
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_fixtures(target_dir: Path) -> dict[str, Path]:
    """Generate clean test documents in target_dir for unit and integration tests."""
    target_dir.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    created: dict[str, Path] = {}

    # 1. Text PDF
    text_pdf = target_dir / "sample_policy.pdf"
    doc = SimpleDocTemplate(str(text_pdf), pagesize=letter)
    doc.build(
        [
            Paragraph("Employee Leave Policy", styles["Heading1"]),
            Spacer(1, 12),
            Paragraph(
                "Full-time employees accrue 20 days of annual paid leave per calendar year. "
                "Up to 5 unused days carry over into the next year.",
                styles["BodyText"],
            ),
            Spacer(1, 12),
            Paragraph("Error Reference: ERR-9042", styles["Heading2"]),
            Paragraph(
                "Code ERR-9042 denotes an SQS visibility timeout expiry during long PDF parsing.",
                styles["BodyText"],
            ),
        ]
    )
    created["text_pdf"] = text_pdf

    # 2. PDF with table
    table_pdf = target_dir / "service_sizing.pdf"
    tdoc = SimpleDocTemplate(str(table_pdf), pagesize=letter)
    tbl = Table(
        [
            ["Service", "Compute", "Memory", "Notes"],
            ["FastAPI", "Fargate Spot 2 vCPU", "4 GB", "BGE + BM25 + Reranker"],
            ["Worker", "Fargate Spot 2 vCPU", "8 GB", "Docling + Auto-scale SQS"],
            ["vLLM", "EC2 Spot g4dn.xlarge", "16 GB VRAM", "Llama 3.2 3B --dtype half"],
        ]
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ]
        )
    )
    tdoc.build([Paragraph("AWS Service Sizing", styles["Heading1"]), Spacer(1, 12), tbl])
    created["table_pdf"] = table_pdf

    # 3. DOCX with headings
    docx_path = target_dir / "architecture.docx"
    d = DocxDocument()
    d.add_heading("RAG Platform Architecture", level=1)
    d.add_paragraph("Hybrid search fuses BGE-small dense vectors with Qdrant BM25 sparse vectors.")
    d.add_heading("Observability & Evaluation", level=2)
    d.add_paragraph(
        "Runtime metrics are sent to Amazon CloudWatch and retrieval eval reports are "
        "logged to docs/eval_log.md."
    )
    d.save(str(docx_path))
    created["docx"] = docx_path

    # 4. PPTX deck
    pptx_path = target_dir / "overview.pptx"
    prs = Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    if s1.shapes.title:
        s1.shapes.title.text = "RAG Platform Overview"
    s1.placeholders[1].text = "Docling parsing + SQS FIFO + Qdrant hybrid search."
    s2 = prs.slides.add_slide(prs.slide_layouts[1])
    if s2.shapes.title:
        s2.shapes.title.text = "Cost Budget"
    s2.placeholders[1].text = "Max 3 hours under INR 100 using AWS Spot compute."
    prs.save(str(pptx_path))
    created["pptx"] = pptx_path

    # 5. Markdown
    md_path = target_dir / "faq.md"
    md_path.write_text(
        "# Platform FAQ\n\n"
        "Q: Which vector database is used?\n"
        "A: Qdrant with named dense (384 cosine) and sparse (Modifier.IDF) vectors.\n\n"
        "Q: How are retrieval benchmarks tracked?\n"
        "A: Local JSON reports and docs/eval_log.md via eval/retrieval.py.\n",
        encoding="utf-8",
    )
    created["md"] = md_path

    # 6. Negative case: empty file & corrupt PDF
    empty_pdf = target_dir / "empty.pdf"
    empty_pdf.write_bytes(b"")
    created["empty_pdf"] = empty_pdf

    corrupt_pdf = target_dir / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.7\nthis is corrupted garbage %%EOF")
    created["corrupt_pdf"] = corrupt_pdf

    return created


if __name__ == "__main__":
    out = generate_fixtures(Path("tests/fixtures"))
    for k, v in out.items():
        print(f"{k}: {v}")
