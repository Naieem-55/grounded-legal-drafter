"""Turn raw edit rows into typed EditPatterns via LLM extractor."""
from __future__ import annotations

import hashlib
import logging

from src.drafting.prompts import (EXTRACT_PATTERNS_SYSTEM,
                                   build_pattern_extract_prompt)
from src.edits.capture import EditRow
from src.llm.client import LLMError, get_llm
from src.processing.schema import EditPattern, EditPatternKind

logger = logging.getLogger(__name__)


_VALID_KINDS = {k.value for k in EditPatternKind}


def _pattern_id(section: str, kind: str, rule: str) -> str:
    h = hashlib.sha1(f"{section}|{kind}|{rule}".encode("utf-8")).hexdigest()
    return h[:16]


def extract_patterns(rows: list[EditRow]) -> list[EditPattern]:
    """Run the LLM extractor over each row. Dedupe by (section, kind, rule)."""
    llm = get_llm()
    patterns: dict[str, EditPattern] = {}
    for row in rows:
        try:
            resp = llm.complete_json(
                EXTRACT_PATTERNS_SYSTEM,
                build_pattern_extract_prompt(
                    section=row.section, op_type=row.op_type,
                    before=row.before or "", after=row.after or "",
                    context=row.context,
                ),
                max_tokens=600,
            )
        except LLMError as e:
            logger.warning("Pattern extract failed: %s", e)
            continue
        for p in resp.get("patterns", []) or []:
            kind = p.get("kind", "style")
            if kind not in _VALID_KINDS:
                kind = "style"
            rule = (p.get("rule") or "").strip()
            if not rule:
                continue
            section = p.get("section") or row.section
            pid = _pattern_id(section, kind, rule)
            if pid in patterns:
                existing = patterns[pid]
                patterns[pid] = existing.model_copy(update={
                    "support_count": existing.support_count + 1,
                })
                continue
            patterns[pid] = EditPattern(
                pattern_id=pid, section=section,
                kind=EditPatternKind(kind), rule=rule,
                example_before=p.get("example_before") or row.before,
                example_after=p.get("example_after") or row.after,
                rationale=p.get("rationale"),
            )
    return list(patterns.values())
