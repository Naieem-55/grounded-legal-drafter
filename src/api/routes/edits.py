"""Edit endpoints: submit operator edits and inspect learned patterns."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.edits.service import submit_edits
from src.storage import db

router = APIRouter()


class EditedSection(BaseModel):
    name: str
    sentences: list[dict]
    insufficient_evidence: bool = False
    notes: list[str] = []


class EditSubmitRequest(BaseModel):
    draft_id: str
    sections: list[EditedSection]


@router.post("/edits")
def post_edits(req: EditSubmitRequest) -> dict:
    try:
        return submit_edits(req.draft_id,
                            [s.model_dump() for s in req.sections])
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/patterns")
def list_patterns_endpoint(section: str | None = None,
                            min_support: int = 1) -> dict:
    rows = db.list_patterns(section=section, min_support=min_support)
    return {
        "patterns": [
            {
                "pattern_id": r["pattern_id"], "section": r["section"],
                "kind": r["kind"], "rule": r["rule"],
                "example_before": r["example_before"],
                "example_after": r["example_after"],
                "rationale": r["rationale"],
                "support_count": r["support_count"],
                "last_seen": r["last_seen"],
            } for r in rows
        ]
    }
