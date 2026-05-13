"""POST /ingest — upload a file, kick off ingestion synchronously."""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.ingestion.pipeline import ingest

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/ingest")
async def ingest_file(
    case_id: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
    llm_fill: Annotated[bool, Form()] = False,
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="missing filename")
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        doc = ingest(tmp_path, case_id=case_id, llm_fill_fields=llm_fill)
    except Exception as e:
        logger.exception("Ingest failed")
        raise HTTPException(status_code=500, detail=f"ingest failed: {e}")
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass
    return {
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "pages": doc.pages,
        "chunks": len(doc.chunks),
        "fields": doc.fields.model_dump(),
        "notes": doc.notes,
    }
