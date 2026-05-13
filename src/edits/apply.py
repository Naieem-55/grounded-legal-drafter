"""Turn stored patterns into in-prompt guidance for the drafter."""
from __future__ import annotations

from src.edits.memory import retrieve_patterns


def build_section_guidance(section: str, query: str | None = None,
                           max_rules: int = 6,
                           max_few_shots: int = 4
                           ) -> tuple[list[str], list[dict]]:
    """Return (rules, few_shots) to inject into the section prompt.

    Rules: imperative directives (omission/inclusion/style/tone/structural).
    Few-shots: (before, after) pairs the operator previously preferred.
    """
    items = retrieve_patterns(section=section, query=query,
                              top_k=max_rules + max_few_shots,
                              min_support=1)
    rules: list[str] = []
    few_shots: list[dict] = []
    for it in items:
        kind = it.get("kind", "style")
        if kind in {"omission", "inclusion", "structural", "tone",
                     "evidence_pref"}:
            if len(rules) < max_rules:
                rules.append(it["rule"])
        if kind in {"style", "factual", "tone"}:
            if it.get("example_before") and it.get("example_after"):
                if len(few_shots) < max_few_shots:
                    few_shots.append({
                        "example_before": it["example_before"],
                        "example_after": it["example_after"],
                    })
    return rules, few_shots
