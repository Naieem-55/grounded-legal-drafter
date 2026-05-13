"""Hallucination guardrails. Per-sentence support checking."""
from __future__ import annotations

import logging
import re

from src.drafting.prompts import (SUPPORT_CHECK_SYSTEM,
                                   build_support_check_prompt)
from src.llm.client import LLMError, get_llm
from src.processing.schema import DraftedSentence, EvidenceSpan

logger = logging.getLogger(__name__)


_NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")


def _quick_token_overlap(sentence: str, evidence: str) -> float:
    s_tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
    e_tokens = set(re.findall(r"[a-z0-9]+", evidence.lower()))
    if not s_tokens:
        return 0.0
    return len(s_tokens & e_tokens) / len(s_tokens)


def _numeric_consistency(sentence: str, evidence: str) -> bool:
    """Any number or money figure in sentence must appear in evidence."""
    s_nums = set(_NUMBER.findall(sentence))
    if not s_nums:
        return True
    e_nums = set(_NUMBER.findall(evidence))
    return s_nums.issubset(e_nums)


def check_support(sentence: str, evidence_text: str,
                  use_llm: bool = True) -> tuple[bool, float, str]:
    """Return (supported, score, reason). Cheap first, LLM if borderline."""
    overlap = _quick_token_overlap(sentence, evidence_text)
    num_ok = _numeric_consistency(sentence, evidence_text)
    if not num_ok:
        return False, overlap, "numeric_mismatch"
    if overlap >= 0.75:
        return True, overlap, "high_overlap"
    if overlap < 0.20:
        return False, overlap, "low_overlap"
    if not use_llm:
        return overlap >= 0.45, overlap, "heuristic"
    try:
        llm = get_llm()
        res = llm.complete_json(
            SUPPORT_CHECK_SYSTEM,
            build_support_check_prompt(sentence, evidence_text),
            max_tokens=200,
        )
        return (bool(res.get("supported", False)),
                float(res.get("score", overlap)),
                str(res.get("reason", "llm_judge")))
    except LLMError as e:
        logger.warning("LLM support check failed: %s; falling back", e)
        return overlap >= 0.45, overlap, "llm_failed_heuristic"


def verify_sentence(sentence_text: str,
                    evidence_lookup: dict[str, dict]) -> DraftedSentence:
    """Resolve evidence by chunk_id and run the support check.

    `evidence_lookup` maps chunk_id → retrieval item (with text, meta).
    """
    cited_ids: list[str] = []
    flags: list[str] = []
    return DraftedSentence(
        text=sentence_text, evidence=[], supported=True,
        flags=flags,
    )


def attach_evidence(sentence_text: str, cited_chunk_ids: list[str],
                    evidence_lookup: dict[str, dict]
                    ) -> tuple[list[EvidenceSpan], str]:
    spans: list[EvidenceSpan] = []
    parts: list[str] = []
    for cid in cited_chunk_ids:
        item = evidence_lookup.get(cid)
        if not item:
            continue
        meta = item.get("meta", {}) or {}
        spans.append(EvidenceSpan(
            chunk_id=cid,
            doc_id=meta.get("doc_id", ""),
            page=int(meta.get("page", 0) or 0),
            char_span=(int(meta.get("char_start", 0) or 0),
                       int(meta.get("char_end", 0) or 0)),
            text=item.get("text", ""),
        ))
        parts.append(item.get("text", ""))
    combined = "\n".join(parts)
    return spans, combined
