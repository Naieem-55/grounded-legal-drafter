"""Public edit-loop entry point: capture → extract → store."""
from __future__ import annotations

import json
import logging

from src.edits.capture import diff_draft
from src.edits.extractor import extract_patterns
from src.edits.memory import save_patterns
from src.storage import db

logger = logging.getLogger(__name__)


def submit_edits(draft_id: str, edited_sections: list[dict]) -> dict:
    """Run the full pipeline for one operator save.

    Returns a summary the UI can show: # ops captured, # patterns learned.
    """
    row = db.get_draft(draft_id)
    if row is None:
        raise ValueError(f"Unknown draft_id {draft_id}")
    original_body = json.loads(row["body_json"])
    case_id = row["case_id"]

    rows = diff_draft(original_body.get("sections", []), edited_sections)

    for r in rows:
        db.insert_edit(
            draft_id=draft_id, case_id=case_id, section=r.section,
            op_type=r.op_type, before=r.before, after=r.after,
            context=r.context,
        )

    patterns = extract_patterns(rows)
    save_patterns(patterns)

    return {
        "edit_count": len(rows),
        "ops": [r.op_type for r in rows],
        "patterns_learned": len(patterns),
        "patterns": [p.model_dump(mode="json") for p in patterns],
    }
