"""Draft endpoints: create, get, redraft, plus stats."""
from __future__ import annotations

import json
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.drafting.drafter import draft_case_summary, draft_summary_stats
from src.storage import db

logger = logging.getLogger(__name__)
router = APIRouter()


class DraftRequest(BaseModel):
    case_id: str
    use_rerank: bool = True


@router.post("/draft")
def create_draft(req: DraftRequest) -> dict:
    docs = db.fetch_documents_by_case(req.case_id)
    if not docs:
        raise HTTPException(status_code=404,
                            detail=f"no documents for case {req.case_id}")
    draft = draft_case_summary(req.case_id, use_rerank=req.use_rerank)
    return {
        "draft_id": draft.draft_id,
        "stats": draft_summary_stats(draft),
        "draft": draft.model_dump(mode="json"),
    }


@router.post("/redraft")
def redraft(req: DraftRequest) -> dict:
    """Same endpoint shape as /draft; explicit name to convey 'with learned patterns'."""
    return create_draft(req)


@router.get("/draft/{draft_id}")
def get_draft_endpoint(draft_id: str) -> dict:
    row = db.get_draft(draft_id)
    if row is None:
        raise HTTPException(status_code=404, detail="draft not found")
    body = json.loads(row["body_json"])
    return {
        "draft_id": row["draft_id"],
        "case_id": row["case_id"],
        "draft": body,
    }


@router.get("/cases")
def list_cases_endpoint() -> dict:
    return {"cases": db.list_cases()}


@router.get("/case/{case_id}/documents")
def case_documents(case_id: str) -> dict:
    rows = db.fetch_documents_by_case(case_id)
    return {
        "documents": [
            {
                "doc_id": r["doc_id"], "filename": r["filename"],
                "pages": r["pages"],
                "fields": json.loads(r["fields_json"]),
                "notes": json.loads(r["notes_json"]),
            }
            for r in rows
        ]
    }
