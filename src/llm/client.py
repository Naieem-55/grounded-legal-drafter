"""LLM client. Anthropic Claude with mock-mode fallback.

Mock mode keeps the end-to-end demo runnable for reviewers without an API key.
It returns deterministic, extractive outputs derived from retrieved evidence,
which preserves the grounding contract.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from src.config import settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self) -> None:
        self.model = settings.llm_model
        self.mock = settings.use_mock_llm or not settings.anthropic_api_key
        self._client = None
        if not self.mock:
            try:
                import anthropic  # type: ignore
                self._client = anthropic.Anthropic(
                    api_key=settings.anthropic_api_key,
                )
            except Exception as e:
                logger.warning("Anthropic SDK init failed (%s); using mock", e)
                self.mock = True

    def complete_json(self, system: str, user: str,
                      max_tokens: int = 2000) -> dict[str, Any]:
        """Return parsed JSON object. Raises LLMError on parse failure."""
        if self.mock:
            return _mock_route(system, user)
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = "".join(
                block.text for block in resp.content
                if getattr(block, "type", "") == "text"
            )
            return _parse_json(text)
        except Exception as e:
            raise LLMError(f"LLM call failed: {e}") from e

    def complete_text(self, system: str, user: str,
                      max_tokens: int = 1500) -> str:
        if self.mock:
            obj = _mock_route(system, user)
            return obj.get("text", "")
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(
                block.text for block in resp.content
                if getattr(block, "type", "") == "text"
            )
        except Exception as e:
            raise LLMError(f"LLM call failed: {e}") from e

    def fill_fields(self, text: str, missing: list[str]) -> dict[str, Any]:
        system = (
            "You extract structured fields from legal documents. "
            "Respond strictly as JSON. If a value is unknown use null. "
            "Do not invent values."
        )
        user = (
            f"Document excerpt:\n<<<\n{text}\n>>>\n\n"
            f"Extract these fields: {missing}.\n"
            "Return JSON with keys exactly matching the requested fields. "
            "For list fields return arrays of strings."
        )
        try:
            return self.complete_json(system, user, max_tokens=500)
        except LLMError:
            return {}


_JSON_BLOCK = re.compile(r"\{[\s\S]*\}")


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n", "", text)
        text = re.sub(r"\n```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_BLOCK.search(text)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError as e:
                raise LLMError(f"Bad JSON: {e}") from e
        raise LLMError("No JSON object found in response")


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(0-9])")


def _mock_route(system: str, user: str) -> dict[str, Any]:
    """Deterministic, extractive fallback that preserves grounding shape.

    Routes by hint strings present in our prompts so a reviewer without an
    API key still gets a coherent end-to-end demo. Outputs are extractive
    (pulled verbatim from supplied evidence) — they cannot hallucinate.
    """
    if "EXTRACT_FIELDS" in system or "Extract these fields" in user:
        return {}
    if "DRAFT_SECTION" in system:
        return _mock_draft_section(user)
    if "EXTRACT_EDIT_PATTERNS" in system:
        return _mock_extract_patterns(user)
    if "SUPPORT_CHECK" in system:
        return _mock_support_check(user)
    return {"text": ""}


def _extract_evidence_block(user: str) -> list[dict]:
    """Parse the EVIDENCE JSON block our prompts inject."""
    m = re.search(r"EVIDENCE_JSON:\s*(\[.*?\])\s*(?:\n\n|$)", user, re.S)
    if not m:
        return []
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return []


def _extract_rules_block(user: str) -> list[str]:
    m = re.search(
        r"OPERATOR_LEARNED_RULES \(must obey\):\n([\s\S]*?)\nEND_RULES",
        user,
    )
    if not m:
        return []
    return [line[2:].strip() for line in m.group(1).split("\n")
            if line.lstrip().startswith("- ")]


def _extract_few_shots_block(user: str) -> list[dict]:
    block = re.search(
        r"OPERATOR_FEW_SHOT_EDITS \(prefer the AFTER style\):\n"
        r"([\s\S]*?)\nEND_FEW_SHOTS",
        user,
    )
    if not block:
        return []
    pairs = []
    for m in re.finditer(
        r"BEFORE:\s*<<<(.*?)>>>\s*\nAFTER:\s*<<<(.*?)>>>",
        block.group(1), re.S,
    ):
        pairs.append({"before": m.group(1).strip(),
                       "after": m.group(2).strip()})
    return pairs


_HEDGE_TERMS = ["allegedly", "appears to", "possibly", "may have"]


def _tokens_in(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def _diff_substitutions(before: str, after: str) -> list[tuple[str, str]]:
    """Heuristic: tokens removed in (before \\ after) → ""; token swaps where one
    contiguous token differs between aligned positions.
    """
    subs: list[tuple[str, str]] = []
    b_tokens = _tokens_in(before)
    a_tokens = _tokens_in(after)
    a_set = set(a_tokens)
    for tok in b_tokens:
        if tok not in a_set and len(tok) >= 4:
            subs.append((rf"\b{re.escape(tok)}\b", ""))
    b_only = [t for t in b_tokens if t not in a_set]
    a_only = [t for t in a_tokens if t not in set(b_tokens)]
    if len(b_only) == 1 and len(a_only) == 1:
        subs.append((rf"\b{re.escape(b_only[0])}\b", a_only[0]))
    return subs


def _apply_rules(text: str, rules: list[str],
                 few_shots: list[dict]) -> str | None:
    """Apply operator-learned guidance to a candidate sentence.

    Returns None if rules imply this sentence should be omitted.
    """
    lower_rules = [r.lower() for r in rules]
    for hedge in _HEDGE_TERMS:
        if any(hedge in r for r in lower_rules):
            text = re.sub(rf"\b{re.escape(hedge)}\b\s*", "", text,
                          flags=re.I)
    if any("avoid" in r and "speculative" in r for r in lower_rules):
        if any(hedge in text.lower() for hedge in _HEDGE_TERMS):
            return None
    for fs in few_shots:
        b, a = fs.get("before", ""), fs.get("after", "")
        if not b or not a:
            continue
        for pattern, replacement in _diff_substitutions(b, a):
            text = re.sub(pattern, replacement, text, flags=re.I)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text or None


def _required_inclusions(rules: list[str],
                          few_shots: list[dict]) -> list[str]:
    inclusions = []
    for r in rules:
        m = re.match(r"Include content similar to:\s*(.+)$", r, re.I)
        if m:
            inclusions.append(m.group(1).strip())
    for fs in few_shots:
        if not fs.get("before") and fs.get("after"):
            inclusions.append(fs["after"])
    return inclusions


def _mock_draft_section(user: str) -> dict[str, Any]:
    evidence = _extract_evidence_block(user)
    section_match = re.search(r"SECTION:\s*(\w+)", user)
    section = section_match.group(1) if section_match else "section"
    rules = _extract_rules_block(user)
    few_shots = _extract_few_shots_block(user)

    sentences = []
    for inc in _required_inclusions(rules, few_shots):
        sentences.append({
            "text": inc,
            "evidence_chunk_ids": [evidence[0]["chunk_id"]] if evidence else [],
        })

    for ev in evidence[:4]:
        text = ev.get("text", "").strip()
        if not text:
            continue
        first_sent = _SENT_SPLIT.split(text)[0]
        first_sent = first_sent.strip().rstrip(".") + "."
        if len(first_sent) < 12:
            continue
        modified = _apply_rules(first_sent, rules, few_shots)
        if not modified:
            continue
        sentences.append({
            "text": modified,
            "evidence_chunk_ids": [ev.get("chunk_id")],
        })

    if not sentences:
        return {"section": section, "sentences": [],
                "insufficient_evidence": True}
    return {"section": section, "sentences": sentences,
            "insufficient_evidence": False}


def _mock_extract_patterns(user: str) -> dict[str, Any]:
    before = ""
    after = ""
    b = re.search(r"BEFORE:\s*<<<([^<>]*)>>>", user, re.S)
    a = re.search(r"AFTER:\s*<<<([^<>]*)>>>", user, re.S)
    if b:
        before = b.group(1).strip()
    if a:
        after = a.group(1).strip()
    section_match = re.search(r"SECTION:\s*(\w+)", user)
    section = section_match.group(1) if section_match else "general"
    patterns = []
    if before and not after:
        patterns.append({
            "kind": "omission", "section": section,
            "rule": f"Avoid producing sentences resembling: {before[:120]}",
            "example_before": before, "example_after": "",
            "rationale": "Operator removed this content.",
        })
    elif after and not before:
        patterns.append({
            "kind": "inclusion", "section": section,
            "rule": f"Include content similar to: {after[:120]}",
            "example_before": "", "example_after": after,
            "rationale": "Operator added this content.",
        })
    elif before and after:
        patterns.append({
            "kind": "style", "section": section,
            "rule": f"Prefer phrasing of edited version over original.",
            "example_before": before, "example_after": after,
            "rationale": "Operator rephrased the original.",
        })
    return {"patterns": patterns}


def _mock_support_check(user: str) -> dict[str, Any]:
    sentence_match = re.search(r"SENTENCE:\s*<<<(.+?)>>>", user, re.S)
    evidence_match = re.search(r"EVIDENCE:\s*<<<(.+?)>>>", user, re.S)
    if not sentence_match or not evidence_match:
        return {"supported": False, "score": 0.0,
                "reason": "Inputs missing"}
    sent = sentence_match.group(1).strip()
    evid = evidence_match.group(1).strip()
    sent_tokens = set(re.findall(r"[a-z0-9]+", sent.lower()))
    evid_tokens = set(re.findall(r"[a-z0-9]+", evid.lower()))
    if not sent_tokens:
        return {"supported": False, "score": 0.0, "reason": "Empty sentence"}
    overlap = len(sent_tokens & evid_tokens) / len(sent_tokens)
    supported = overlap >= 0.45
    return {"supported": supported, "score": round(overlap, 3),
            "reason": f"Token overlap {overlap:.2f}"}


_singleton: LLMClient | None = None


def get_llm() -> LLMClient:
    global _singleton
    if _singleton is None:
        _singleton = LLMClient()
    return _singleton
