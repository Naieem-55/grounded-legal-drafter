"""Structured field extraction.

Two-stage: regex first (cheap, deterministic), LLM-fill for misses.
"""
from __future__ import annotations

import logging
import re

from src.processing.schema import ExtractedFields

logger = logging.getLogger(__name__)

_CASE_NUM = re.compile(
    r"\b(?:case|docket|cause)\s+(?:no\.?|number)\s*[:#]?\s*"
    r"([A-Z0-9][A-Z0-9\-\/]{3,25})",
    re.I,
)
_COURT = re.compile(
    r"(IN THE (?:[A-Z]+\s+){1,5}COURT(?:\s+OF\s+[A-Z]+(?:\s+[A-Z]+)*)?)",
)
_NAME = r"[A-Z][A-Za-z'\-]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][A-Za-z'\-]+){0,3}"
_PLAINTIFF_INLINE = re.compile(
    rf"\bPlaintiff(?:s)?[:\s]+({_NAME})\b"
)
_PLAINTIFF_TRAILING = re.compile(
    rf"\b({_NAME}),?\s+Plaintiff(?:s)?\b"
)
_DEFENDANT_INLINE = re.compile(
    rf"\bDefendant(?:s)?[:\s]+({_NAME})\b"
)
_DEFENDANT_TRAILING = re.compile(
    rf"\b({_NAME}),?\s+Defendant(?:s)?\b"
)
_DATE = re.compile(
    r"\b(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+"
    r"\d{1,2},?\s+\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b",
)
_MONEY = re.compile(
    r"\$\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?(?:\s?(?:million|billion|thousand))?",
    re.I,
)
_ATTORNEY = re.compile(
    r"(?:attorney|counsel)\s+for\s+(?:the\s+)?(?:plaintiff|defendant|petitioner|respondent)[:\s]+"
    r"([A-Z][A-Za-z.\-\s]{3,60})",
    re.I,
)
_KIND_HINTS = [
    (re.compile(r"\bcomplaint\b", re.I), "complaint"),
    (re.compile(r"\bnotice\s+of\b", re.I), "notice"),
    (re.compile(r"\bcontract\b|\bagreement\b", re.I), "contract"),
    (re.compile(r"\baffidavit\b", re.I), "affidavit"),
    (re.compile(r"\bdeposition\b", re.I), "deposition"),
    (re.compile(r"\btitle\b.*\b(deed|insurance|report)\b", re.I), "title_document"),
    (re.compile(r"\bpolice\s+report\b|\bincident\s+report\b", re.I), "police_report"),
    (re.compile(r"\bwitness\s+statement\b", re.I), "witness_statement"),
]


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        key = it.strip().rstrip(",.;").lower()
        if key and key not in seen:
            seen.add(key)
            out.append(it.strip().rstrip(",.;"))
    return out


_NAME_STOPWORDS = {
    "plaintiff", "plaintiffs", "defendant", "defendants",
    "petitioner", "respondent", "respondents", "petitioners",
    "the", "and", "or", "of", "in", "at", "by", "court", "case",
    "complaint", "answer", "section", "schedule",
}


def _filter_names(names: list[str]) -> list[str]:
    out = []
    for n in names:
        clean = n.strip().strip(",.")
        first = clean.split()[0].lower() if clean else ""
        if first in _NAME_STOPWORDS:
            continue
        if len(clean) < 4 or len(clean.split()) > 4:
            continue
        out.append(clean)
    return out


def extract_fields_regex(text: str) -> ExtractedFields:
    case_match = _CASE_NUM.search(text)
    court_match = _COURT.search(text)
    plaintiff_hits = [m.group(1) for m in _PLAINTIFF_INLINE.finditer(text)]
    plaintiff_hits += [m.group(1) for m in _PLAINTIFF_TRAILING.finditer(text)]
    defendant_hits = [m.group(1) for m in _DEFENDANT_INLINE.finditer(text)]
    defendant_hits += [m.group(1) for m in _DEFENDANT_TRAILING.finditer(text)]
    plaintiffs = _filter_names(plaintiff_hits)
    defendants = _filter_names(defendant_hits)
    dates = [m.group(0) for m in _DATE.finditer(text)]
    money = [m.group(0) for m in _MONEY.finditer(text)]
    attorneys = [m.group(1) for m in _ATTORNEY.finditer(text)]

    kind: str | None = None
    for rx, label in _KIND_HINTS:
        if rx.search(text):
            kind = label
            break

    case_number = None
    if case_match:
        case_number = case_match.group(1).strip().rstrip(".,;:")
    return ExtractedFields(
        case_number=case_number,
        court=court_match.group(1).strip() if court_match else None,
        plaintiffs=_dedupe(plaintiffs)[:5],
        defendants=_dedupe(defendants)[:5],
        attorneys=_dedupe(attorneys)[:5],
        dates=_dedupe(dates)[:20],
        monetary_amounts=_dedupe(money)[:20],
        filing_date=_dedupe(dates)[0] if dates else None,
        document_kind=kind,
    )


def extract_fields(text: str, llm_fill: bool = False) -> ExtractedFields:
    """Regex first. Optional LLM fill on misses to keep cost low."""
    fields = extract_fields_regex(text)
    if not llm_fill:
        return fields
    missing = []
    if not fields.case_number:
        missing.append("case_number")
    if not fields.plaintiffs:
        missing.append("plaintiffs")
    if not fields.defendants:
        missing.append("defendants")
    if not missing:
        return fields
    try:
        from src.llm.client import get_llm
        llm = get_llm()
        filled = llm.fill_fields(text[:6000], missing=missing)
        for k, v in filled.items():
            if not v:
                continue
            if k == "case_number" and not fields.case_number:
                fields.case_number = str(v)
            elif k == "plaintiffs" and not fields.plaintiffs:
                fields.plaintiffs = [str(x) for x in v][:5]
            elif k == "defendants" and not fields.defendants:
                fields.defendants = [str(x) for x in v][:5]
    except Exception as e:
        logger.warning("LLM fill failed: %s", e)
    return fields
