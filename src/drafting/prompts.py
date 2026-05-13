"""Prompt templates for the case-fact-summary drafter.

Sections are independent so per-section retrieval queries are targeted and
edit signals attach cleanly to a section.
"""
from __future__ import annotations

SECTION_DEFINITIONS: list[dict] = [
    {
        "name": "parties",
        "title": "Parties",
        "query_template": "parties plaintiffs defendants {case_number} {parties}",
        "instructions": (
            "List the parties to the action. Identify each plaintiff and each "
            "defendant, role, and any short descriptor present in the evidence."
        ),
    },
    {
        "name": "timeline",
        "title": "Timeline of Key Events",
        "query_template": "dates timeline events filed served {case_number}",
        "instructions": (
            "Produce a short chronology of events grounded in the documents. "
            "Each item should cite the specific date or sequence anchor."
        ),
    },
    {
        "name": "allegations",
        "title": "Allegations",
        "query_template": "allegations claims causes of action {case_number} {parties}",
        "instructions": (
            "Summarize the allegations the complaint or notice asserts. "
            "Use the evidence's own framing; do not characterize or evaluate."
        ),
    },
    {
        "name": "damages",
        "title": "Damages Claimed",
        "query_template": "damages relief sought monetary amount prayer {case_number}",
        "instructions": (
            "List the damages or relief sought. Quote monetary amounts as "
            "they appear in the source. Do not infer amounts."
        ),
    },
    {
        "name": "key_documents",
        "title": "Key Documents Cited",
        "query_template": "exhibit attachment contract notice witness affidavit",
        "instructions": (
            "List documents, exhibits, or instruments referenced in the source "
            "material with a one-line description grounded in the evidence."
        ),
    },
    {
        "name": "open_questions",
        "title": "Open Questions / Gaps",
        "query_template": "illegible unclear unknown missing pages handwritten",
        "instructions": (
            "Identify gaps in the source: pages flagged low-confidence, "
            "missing identifiers, unresolved references, illegible text."
        ),
    },
]


DRAFTER_SYSTEM = (
    "DRAFT_SECTION\n"
    "You are an AI legal-document drafter. You produce ONE section of a "
    "case fact summary at a time.\n\n"
    "Hard rules:\n"
    "1. Every sentence MUST be grounded in the provided evidence chunks. "
    "Cite by chunk_id.\n"
    "2. If the evidence does not support a sentence, do NOT write it. "
    "Set insufficient_evidence=true instead.\n"
    "3. Do not invent names, dates, amounts, case numbers, or facts.\n"
    "4. Prefer the document's own phrasing; do not editorialize.\n"
    "5. Respond strictly as JSON matching this schema:\n"
    "{\n"
    "  \"section\": \"<section_name>\",\n"
    "  \"sentences\": [\n"
    "    {\"text\": \"<sentence>\", "
    "\"evidence_chunk_ids\": [\"<chunk_id>\", ...]}\n"
    "  ],\n"
    "  \"insufficient_evidence\": <bool>,\n"
    "  \"notes\": [\"<optional note>\"]\n"
    "}\n"
)


def build_user_prompt(section_name: str, instructions: str,
                      evidence: list[dict], fields_summary: str,
                      learned_rules: list[str],
                      few_shots: list[dict]) -> str:
    parts: list[str] = []
    parts.append(f"SECTION: {section_name}")
    parts.append(f"TASK: {instructions}")
    if fields_summary:
        parts.append("CASE_CONTEXT:\n" + fields_summary)
    if learned_rules:
        rules_block = ["OPERATOR_LEARNED_RULES (must obey):"]
        for r in learned_rules:
            rules_block.append(f"- {r}")
        rules_block.append("END_RULES")
        parts.append("\n".join(rules_block))
    if few_shots:
        fs_block = ["OPERATOR_FEW_SHOT_EDITS (prefer the AFTER style):"]
        for fs in few_shots:
            before = fs.get("example_before", "")
            after = fs.get("example_after", "")
            fs_block.append(f"BEFORE: <<<{before}>>>\nAFTER: <<<{after}>>>")
        fs_block.append("END_FEW_SHOTS")
        parts.append("\n".join(fs_block))
    parts.append("EVIDENCE_JSON: " +
                 _json_dumps([
                     {"chunk_id": e["chunk_id"], "page": e["meta"].get("page"),
                      "text": e["text"]}
                     for e in evidence
                 ]))
    parts.append(
        "Write the section now. Output JSON only."
    )
    return "\n\n".join(parts)


def _json_dumps(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)


SUPPORT_CHECK_SYSTEM = (
    "SUPPORT_CHECK\n"
    "You are a strict grounding judge. Decide whether the SENTENCE is "
    "directly supported by the EVIDENCE. A sentence is supported only if "
    "every factual claim in it can be verified from the evidence. "
    "Respond strictly as JSON: "
    "{\"supported\": <bool>, \"score\": <0..1>, \"reason\": \"<short>\"}."
)


def build_support_check_prompt(sentence: str, evidence_text: str) -> str:
    return (
        f"SENTENCE: <<<{sentence}>>>\n\n"
        f"EVIDENCE: <<<{evidence_text}>>>\n\n"
        "Return JSON only."
    )


EXTRACT_PATTERNS_SYSTEM = (
    "EXTRACT_EDIT_PATTERNS\n"
    "You analyze a single operator edit to a draft section and extract "
    "reusable patterns that should generalize to future drafts. "
    "Patterns must be document-agnostic where possible: about style, "
    "structure, tone, what to include/omit, or evidence preference. "
    "Do NOT extract fact-specific rules tied to one case unless they "
    "describe a generalizable habit. "
    "Respond strictly as JSON: "
    "{\"patterns\": [{\"kind\": "
    "\"style|structural|omission|inclusion|evidence_pref|tone|factual\", "
    "\"section\": \"<section>\", \"rule\": \"<imperative rule>\", "
    "\"example_before\": \"<short>\", \"example_after\": \"<short>\", "
    "\"rationale\": \"<short>\"}]}"
)


def build_pattern_extract_prompt(section: str, op_type: str,
                                 before: str, after: str,
                                 context: dict) -> str:
    return (
        f"SECTION: {section}\n"
        f"OP: {op_type}\n"
        f"BEFORE: <<<{before or ''}>>>\n"
        f"AFTER: <<<{after or ''}>>>\n"
        f"CONTEXT: {_json_dumps(context)}\n\n"
        "Extract zero or more patterns. JSON only."
    )
