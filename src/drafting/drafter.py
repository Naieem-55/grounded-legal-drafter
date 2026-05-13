"""Section-by-section grounded drafter."""
from __future__ import annotations

import logging
import uuid
from typing import Optional

from src.config import settings
from src.drafting.guardrails import attach_evidence, check_support
from src.drafting.prompts import (DRAFTER_SYSTEM, SECTION_DEFINITIONS,
                                   build_user_prompt)
from src.edits.apply import build_section_guidance
from src.llm.client import LLMError, get_llm
from src.processing.schema import (Draft, DraftSection, DraftedSentence,
                                    ProcessedDocument)
from src.retrieval.hybrid import retrieve
from src.storage import db

logger = logging.getLogger(__name__)


def _fields_summary(docs: list[dict]) -> str:
    cases = sorted({d.get("case_number") for d in docs if d.get("case_number")})
    plaintiffs: set[str] = set()
    defendants: set[str] = set()
    for d in docs:
        for p in d.get("plaintiffs", []) or []:
            plaintiffs.add(p)
        for x in d.get("defendants", []) or []:
            defendants.add(x)
    parts = []
    if cases:
        parts.append("case_numbers: " + ", ".join(cases))
    if plaintiffs:
        parts.append("plaintiffs: " + "; ".join(sorted(plaintiffs)))
    if defendants:
        parts.append("defendants: " + "; ".join(sorted(defendants)))
    return "\n".join(parts)


def _aggregate_case_fields(case_id: str) -> tuple[list[dict], str]:
    rows = db.fetch_documents_by_case(case_id)
    import json
    docs = []
    for r in rows:
        try:
            f = json.loads(r["fields_json"]) if r["fields_json"] else {}
        except json.JSONDecodeError:
            f = {}
        docs.append(f)
    return docs, _fields_summary(docs)


def _format_query(template: str, case_number: str, parties: str) -> str:
    return template.format(case_number=case_number or "", parties=parties or "")


def draft_case_summary(case_id: str, use_rerank: bool = True) -> Draft:
    llm = get_llm()
    docs_fields, fields_summary = _aggregate_case_fields(case_id)
    case_number = next((f.get("case_number") for f in docs_fields
                        if f.get("case_number")), "") or ""
    parties = " ".join(
        (docs_fields[0].get("plaintiffs", []) +
         docs_fields[0].get("defendants", [])) if docs_fields else []
    )

    doc_ids_rows = db.fetch_documents_by_case(case_id)
    doc_ids = [r["doc_id"] for r in doc_ids_rows]

    sections: list[DraftSection] = []
    for spec in SECTION_DEFINITIONS:
        query = _format_query(spec["query_template"], case_number, parties)
        evidence = retrieve(
            query, top_k_final=settings.top_k_final,
            doc_ids=doc_ids, use_rerank=use_rerank,
        )
        if not evidence:
            sections.append(DraftSection(
                name=spec["name"], sentences=[],
                insufficient_evidence=True,
                notes=["No relevant evidence retrieved."],
            ))
            continue

        evidence_lookup = {e["chunk_id"]: e for e in evidence}
        learned_rules, few_shots = build_section_guidance(spec["name"])

        user_prompt = build_user_prompt(
            section_name=spec["name"],
            instructions=spec["instructions"],
            evidence=evidence,
            fields_summary=fields_summary,
            learned_rules=learned_rules,
            few_shots=few_shots,
        )

        try:
            raw = llm.complete_json(DRAFTER_SYSTEM, user_prompt,
                                    max_tokens=1500)
        except LLMError as e:
            logger.warning("Drafter LLM failed for %s: %s", spec["name"], e)
            sections.append(DraftSection(
                name=spec["name"], sentences=[],
                insufficient_evidence=True,
                notes=[f"LLM error: {e}"],
            ))
            continue

        section = _materialize_section(
            spec_name=spec["name"], raw=raw,
            evidence_lookup=evidence_lookup,
        )
        sections.append(section)

    draft = Draft(
        draft_id=uuid.uuid4().hex[:16],
        case_id=case_id,
        draft_kind="case_fact_summary",
        sections=sections,
        metadata={
            "case_number": case_number,
            "fields_summary": fields_summary,
            "used_rerank": use_rerank,
            "mock_llm": llm.mock,
        },
    )
    _persist(draft)
    return draft


def _materialize_section(spec_name: str, raw: dict,
                         evidence_lookup: dict[str, dict]) -> DraftSection:
    if raw.get("insufficient_evidence") and not raw.get("sentences"):
        return DraftSection(
            name=spec_name, sentences=[],
            insufficient_evidence=True,
            notes=raw.get("notes", []) or [],
        )
    sentences: list[DraftedSentence] = []
    for sent in raw.get("sentences", []) or []:
        text = (sent.get("text") or "").strip()
        cited = sent.get("evidence_chunk_ids") or []
        if not text:
            continue
        spans, combined = attach_evidence(text, cited, evidence_lookup)
        if not spans:
            sentences.append(DraftedSentence(
                text=text, evidence=[], supported=False,
                flags=["no_citation"],
            ))
            continue
        supported, score, reason = check_support(text, combined, use_llm=True)
        flags: list[str] = []
        if not supported:
            flags.append(f"unsupported:{reason}:{score:.2f}")
        sentences.append(DraftedSentence(
            text=text, evidence=spans, supported=supported, flags=flags,
        ))
    insufficient = bool(raw.get("insufficient_evidence")) or not sentences
    return DraftSection(
        name=spec_name, sentences=sentences,
        insufficient_evidence=insufficient,
        notes=raw.get("notes", []) or [],
    )


def _persist(draft: Draft) -> None:
    db.insert_draft(
        draft_id=draft.draft_id, case_id=draft.case_id,
        draft_kind=draft.draft_kind,
        body=draft.model_dump(mode="json"),
        metadata=draft.metadata,
    )


def draft_summary_stats(draft: Draft) -> dict:
    total = sum(len(s.sentences) for s in draft.sections)
    unsupported = sum(
        1 for s in draft.sections for sn in s.sentences if not sn.supported
    )
    insufficient = sum(1 for s in draft.sections if s.insufficient_evidence)
    return {
        "total_sentences": total,
        "unsupported_sentences": unsupported,
        "insufficient_sections": insufficient,
        "supported_ratio": (
            (total - unsupported) / total if total else 0.0
        ),
    }
