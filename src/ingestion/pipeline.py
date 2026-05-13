"""End-to-end ingestion: file → ProcessedDocument + persistence."""
from __future__ import annotations

import logging
from pathlib import Path

from src.ingestion.chunker import assign_doc_id, chunk_blocks
from src.ingestion.fields import extract_fields
from src.ingestion.pdf_loader import load_any
from src.processing.schema import ProcessedDocument, SourceType
from src.storage import db

logger = logging.getLogger(__name__)


def ingest(path: str | Path, case_id: str, llm_fill_fields: bool = False
           ) -> ProcessedDocument:
    p = Path(path)
    blocks = load_any(p)
    if not blocks:
        raise ValueError(f"No content extracted from {p}")

    doc_id = assign_doc_id()
    full_text = "\n\n".join(b.text for b in blocks if b.text)
    fields = extract_fields(full_text, llm_fill=llm_fill_fields)
    chunks = chunk_blocks(doc_id, blocks)

    notes: list[str] = []
    low_conf_pages = [b.page for b in blocks
                       if b.ocr_confidence is not None and b.ocr_confidence < 0.6]
    if low_conf_pages:
        notes.append(f"Low-confidence OCR on pages: {low_conf_pages}")
    if any(b.source_type == SourceType.handwriting for b in blocks):
        hw_pages = [b.page for b in blocks
                    if b.source_type == SourceType.handwriting]
        notes.append(f"Suspected handwriting on pages: {hw_pages}")

    doc = ProcessedDocument(
        doc_id=doc_id, filename=p.name, pages=len(blocks),
        full_text=full_text, blocks=blocks, chunks=chunks,
        fields=fields, notes=notes,
    )

    db.insert_document(
        doc_id=doc.doc_id, filename=doc.filename, case_id=case_id,
        pages=doc.pages, fields=doc.fields.model_dump(),
        notes=doc.notes, full_text=doc.full_text,
    )
    db.insert_chunks([
        {
            "chunk_id": c.chunk_id, "doc_id": c.doc_id, "page": c.page,
            "text": c.text, "char_start": c.char_span[0],
            "char_end": c.char_span[1],
            "source_type": c.source_type.value,
            "ocr_confidence": c.ocr_confidence,
            "section_hint": c.section_hint,
        }
        for c in doc.chunks
    ])

    from src.retrieval.vectorstore import index_chunks  # late import; heavy
    index_chunks(doc.chunks)

    logger.info("Ingested %s: %d pages, %d chunks", p.name,
                doc.pages, len(doc.chunks))
    return doc
