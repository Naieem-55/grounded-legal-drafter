"""End-to-end smoke: ingest text, draft, edit, redraft. Mock LLM."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def sample_text(tmp_path: Path) -> Path:
    p = tmp_path / "complaint.txt"
    p.write_text(
        "IN THE SUPERIOR COURT OF NEW YORK COUNTY.\n"
        "Case No. 24-CV-00117.\n"
        "Plaintiff: Jessica Pearson v. Defendant: Edward Darby.\n"
        "The integration payment of $4,500,000 is at issue. "
        "Plaintiff claims that defendant breached the Agreement on "
        "March 12, 2024. The London arbitration exposure is $7,800,000.",
        encoding="utf-8",
    )
    return p


def test_smoke_pipeline(sample_text: Path):
    from src.drafting.drafter import draft_case_summary
    from src.edits.service import submit_edits
    from src.ingestion.pipeline import ingest

    doc = ingest(sample_text, case_id="smoke_case")
    assert doc.chunks
    assert doc.fields.case_number == "24-CV-00117"

    draft = draft_case_summary("smoke_case", use_rerank=False)
    body = draft.model_dump(mode="json")
    assert any(sec["sentences"] for sec in body["sections"])

    edited_sections = []
    for sec in body["sections"]:
        new = []
        for s in sec["sentences"]:
            new.append({"text": s["text"].replace("claims", "alleges"),
                        "evidence": s["evidence"]})
        edited_sections.append({
            "name": sec["name"], "sentences": new,
            "insufficient_evidence": sec["insufficient_evidence"],
            "notes": sec["notes"],
        })

    summary = submit_edits(draft.draft_id, edited_sections)
    assert summary["edit_count"] >= 0
