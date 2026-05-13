"""Eval primitives shared across sub-evals."""
from __future__ import annotations

import re
from collections.abc import Iterable


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def contains_any(haystack: str, needles: Iterable[str]) -> int:
    """Number of `needles` that occur (case-insensitively) in haystack."""
    h = normalize(haystack)
    return sum(1 for n in needles if normalize(n) in h)


def recall_at_k(retrieved: list[dict], expected_terms: list[str],
                k: int) -> float:
    """1.0 if any of the top-k retrieved chunks covers all expected terms."""
    if not expected_terms:
        return 1.0
    for item in retrieved[:k]:
        text = item.get("text", "")
        hits = contains_any(text, expected_terms)
        if hits == len(expected_terms):
            return 1.0
    return 0.0


def soft_recall_at_k(retrieved: list[dict], expected_terms: list[str],
                     k: int) -> float:
    """Fraction of expected terms found within top-k."""
    if not expected_terms:
        return 1.0
    combined = " ".join(item.get("text", "") for item in retrieved[:k])
    hits = contains_any(combined, expected_terms)
    return hits / len(expected_terms)


def mrr(retrieved: list[dict], expected_terms: list[str]) -> float:
    """Reciprocal rank of first chunk that contains ALL expected terms."""
    for i, item in enumerate(retrieved, start=1):
        text = item.get("text", "")
        if contains_any(text, expected_terms) == len(expected_terms):
            return 1.0 / i
    return 0.0


def char_error_rate(ref: str, hyp: str) -> float:
    """Levenshtein-based CER; uses rapidfuzz."""
    from rapidfuzz.distance import Levenshtein
    if not ref:
        return 0.0
    dist = Levenshtein.distance(ref, hyp)
    return dist / max(len(ref), 1)


def edit_distance(a: str, b: str) -> int:
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(a or "", b or "")


def section_text(section: dict) -> str:
    return " ".join(s.get("text", "") for s in section.get("sentences", []))


def draft_text(draft: dict) -> str:
    return "\n\n".join(section_text(s) for s in draft.get("sections", []))
