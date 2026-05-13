"""Capture operator edits as a typed sequence of sentence-level ops.

Inputs:
- draft (the AI default) — list of sections, each with sentences
- edited_sections — same shape, the operator's saved version

Output:
- list of edit rows {section, op_type, before, after, context}
  where op_type in {insert, delete, replace, reorder, citation_change}

We use rapidfuzz for cheap sentence alignment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from rapidfuzz import fuzz


@dataclass
class EditRow:
    section: str
    op_type: str
    before: str | None
    after: str | None
    context: dict


_REORDER_FUZZ_THRESHOLD = 88
_REPLACE_FUZZ_THRESHOLD = 62


def _normalize(s: str) -> str:
    return " ".join((s or "").split()).strip().lower()


def _pair_score(a: str, b: str) -> float:
    return float(fuzz.token_sort_ratio(a, b))


def _align(originals: list[str], edits: list[str]
           ) -> list[tuple[int | None, int | None]]:
    """Greedy 1-1 alignment of originals to edits using fuzzy match.

    Returns list of (orig_idx, edit_idx) — None on either side means
    insertion/deletion.
    """
    if not originals and not edits:
        return []
    pairs: list[tuple[int | None, int | None]] = []
    used_e: set[int] = set()
    for oi, orig in enumerate(originals):
        best_ei = None
        best_score = -1.0
        for ei, e in enumerate(edits):
            if ei in used_e:
                continue
            s = _pair_score(orig, e)
            if s > best_score:
                best_score = s
                best_ei = ei
        if best_ei is not None and best_score >= _REPLACE_FUZZ_THRESHOLD:
            pairs.append((oi, best_ei))
            used_e.add(best_ei)
        else:
            pairs.append((oi, None))
    for ei in range(len(edits)):
        if ei not in used_e:
            pairs.append((None, ei))
    return pairs


def diff_section(section_name: str,
                 original_sentences: Sequence[dict],
                 edited_sentences: Sequence[dict]) -> list[EditRow]:
    """Produce ordered edit rows for one section."""
    orig_texts = [s.get("text", "") for s in original_sentences]
    edit_texts = [s.get("text", "") for s in edited_sentences]
    pairs = _align(orig_texts, edit_texts)
    rows: list[EditRow] = []

    if orig_texts and edit_texts:
        mapped = [(oi, ei) for oi, ei in pairs
                  if oi is not None and ei is not None]
        if mapped and len(mapped) >= 2:
            orig_order = [oi for oi, _ in mapped]
            edit_order = [ei for _, ei in mapped]
            if sorted(orig_order) == orig_order and edit_order != sorted(edit_order):
                rows.append(EditRow(
                    section=section_name, op_type="reorder",
                    before=str(orig_order), after=str(edit_order),
                    context={"original_count": len(orig_texts),
                             "edited_count": len(edit_texts)},
                ))

    for oi, ei in pairs:
        if oi is not None and ei is not None:
            o = orig_texts[oi]
            e = edit_texts[ei]
            if _normalize(o) == _normalize(e):
                if _citation_changed(original_sentences[oi],
                                      edited_sentences[ei]):
                    rows.append(EditRow(
                        section=section_name, op_type="citation_change",
                        before=str(_evidence_ids(original_sentences[oi])),
                        after=str(_evidence_ids(edited_sentences[ei])),
                        context={"sentence": o},
                    ))
                continue
            rows.append(EditRow(
                section=section_name, op_type="replace",
                before=o, after=e,
                context={
                    "evidence_before": _evidence_ids(original_sentences[oi]),
                    "evidence_after": _evidence_ids(edited_sentences[ei]),
                },
            ))
        elif oi is not None and ei is None:
            rows.append(EditRow(
                section=section_name, op_type="delete",
                before=orig_texts[oi], after=None,
                context={
                    "evidence_before": _evidence_ids(original_sentences[oi]),
                },
            ))
        elif oi is None and ei is not None:
            rows.append(EditRow(
                section=section_name, op_type="insert",
                before=None, after=edit_texts[ei],
                context={
                    "evidence_after": _evidence_ids(edited_sentences[ei]),
                },
            ))
    return rows


def _evidence_ids(sentence: dict) -> list[str]:
    ev = sentence.get("evidence") or []
    return [e.get("chunk_id") for e in ev if isinstance(e, dict)]


def _citation_changed(orig: dict, edit: dict) -> bool:
    return set(_evidence_ids(orig)) != set(_evidence_ids(edit))


def diff_draft(original_sections: list[dict],
               edited_sections: list[dict]) -> list[EditRow]:
    """Diff full draft. Sections matched by name."""
    out: list[EditRow] = []
    edited_by_name = {s.get("name"): s for s in edited_sections}
    original_by_name = {s.get("name"): s for s in original_sections}
    for name, orig in original_by_name.items():
        edited = edited_by_name.get(name)
        if edited is None:
            continue
        out.extend(diff_section(
            name,
            orig.get("sentences", []) or [],
            edited.get("sentences", []) or [],
        ))
    return out
