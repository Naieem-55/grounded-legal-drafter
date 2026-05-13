"""GET /evidence/{chunk_id} — return raw chunk so UI can render citations."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.storage import db

router = APIRouter()


@router.get("/evidence/{chunk_id}")
def get_evidence(chunk_id: str) -> dict:
    rows = db.fetch_chunks_by_ids([chunk_id])
    if not rows:
        raise HTTPException(status_code=404, detail="chunk not found")
    r = rows[0]
    return {
        "chunk_id": r["chunk_id"],
        "doc_id": r["doc_id"],
        "page": r["page"],
        "char_span": [r["char_start"], r["char_end"]],
        "text": r["text"],
        "source_type": r["source_type"],
        "ocr_confidence": r["ocr_confidence"],
        "section_hint": r["section_hint"],
    }
