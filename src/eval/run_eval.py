"""End-to-end eval. Produces samples/outputs/eval_results.json + report.

Pipeline:
1. (Re)ingest the synthetic samples under a fixed case_id.
2. Retrieval metrics: recall@k, soft-recall@k, MRR per labeled question.
3. Draft v1; record grounding stats (% supported sentences, etc.).
4. Simulate operator edits by applying canonical "operator preferences"
   (banned phrases, required header). Submit through real edit pipeline.
5. Draft v2 with learned patterns active.
6. Compute edit-loop improvement: edit-distance v1↔edited vs v2↔edited;
   banned-phrase recurrence rate; required-content presence.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from src.config import settings
from src.drafting.drafter import draft_case_summary, draft_summary_stats
from src.edits.service import submit_edits
from src.eval.metrics import (char_error_rate, draft_text, edit_distance,
                               mrr, recall_at_k, section_text,
                               soft_recall_at_k)
from src.ingestion.pipeline import ingest
from src.retrieval.hybrid import retrieve
from src.retrieval.vectorstore import reset_index
from src.storage import db

logger = logging.getLogger(__name__)

CASE_ID = "pearson_v_darby"


def _reset_state() -> None:
    if settings.sqlite_path.exists():
        settings.sqlite_path.unlink()
    reset_index()
    try:
        from src.edits.memory import reset_pattern_memory
        reset_pattern_memory()
    except Exception:
        pass


def _ingest_samples() -> dict:
    inputs_dir = Path(settings.samples_dir) / "inputs"
    gold = json.loads((inputs_dir / "_gold.json").read_text(encoding="utf-8"))
    results = []
    for fname in gold["documents"]:
        path = inputs_dir / fname
        if not path.exists():
            logger.warning("Sample missing: %s", path)
            continue
        try:
            doc = ingest(path, case_id=CASE_ID)
            results.append({
                "file": fname, "doc_id": doc.doc_id,
                "pages": doc.pages, "chunks": len(doc.chunks),
                "fields": doc.fields.model_dump(),
            })
        except Exception as e:
            logger.error("Ingest %s failed: %s", fname, e)
            results.append({"file": fname, "error": str(e)})
    return {"gold": gold, "ingested": results}


def _retrieval_eval(gold: dict) -> dict:
    rows = []
    for q in gold["retrieval_questions"]:
        items = retrieve(q["q"], top_k_final=10, use_rerank=False)
        terms = q["expected_terms"]
        rows.append({
            "q": q["q"],
            "recall@1": recall_at_k(items, terms, 1),
            "recall@5": recall_at_k(items, terms, 5),
            "soft_recall@5": round(soft_recall_at_k(items, terms, 5), 3),
            "mrr": round(mrr(items, terms), 3),
            "top_chunk_id": items[0]["chunk_id"] if items else None,
        })
    return {
        "per_question": rows,
        "mean_recall@1": round(sum(r["recall@1"] for r in rows)
                                / max(len(rows), 1), 3),
        "mean_recall@5": round(sum(r["recall@5"] for r in rows)
                                / max(len(rows), 1), 3),
        "mean_soft_recall@5": round(sum(r["soft_recall@5"] for r in rows)
                                     / max(len(rows), 1), 3),
        "mean_mrr": round(sum(r["mrr"] for r in rows)
                           / max(len(rows), 1), 3),
    }


_BANNED = ["allegedly", "appears to", "possibly", "may have"]
_REQUIRED_HEADER_TOKEN = "Case No. 24-CV-00117"


def _operator_edited(draft: dict) -> list[dict]:
    """Canonical operator: strip banned phrases; ensure header in 'parties'."""
    out = []
    for sec in draft["sections"]:
        new_sents = []
        if sec["name"] == "parties":
            new_sents.append({
                "text": f"This summary concerns {_REQUIRED_HEADER_TOKEN}.",
                "evidence": [],
            })
        for sent in sec.get("sentences", []):
            text = sent["text"]
            for phrase in _BANNED:
                text = re.sub(rf"\b{phrase}\b\s*", "", text, flags=re.I)
            text = re.sub(r"\s{2,}", " ", text).strip()
            if not text:
                continue
            text = re.sub(r"^claims\s+that\b",
                           "alleges that", text, flags=re.I)
            new_sents.append({"text": text, "evidence": sent["evidence"]})
        out.append({
            "name": sec["name"], "sentences": new_sents,
            "insufficient_evidence": sec.get("insufficient_evidence", False),
            "notes": sec.get("notes", []),
        })
    return out


def _banned_count(text: str) -> int:
    return sum(len(re.findall(rf"\b{p}\b", text, flags=re.I)) for p in _BANNED)


def _required_present(draft: dict) -> bool:
    for sec in draft["sections"]:
        if sec["name"] == "parties":
            for s in sec.get("sentences", []):
                if _REQUIRED_HEADER_TOKEN.lower() in s["text"].lower():
                    return True
    return False


def _draft_loop_eval() -> dict:
    v1 = draft_case_summary(CASE_ID, use_rerank=False)
    v1_body = v1.model_dump(mode="json")
    v1_stats = draft_summary_stats(v1)

    edited = _operator_edited(v1_body)
    submit_edits(v1.draft_id, edited)

    v2 = draft_case_summary(CASE_ID, use_rerank=False)
    v2_body = v2.model_dump(mode="json")
    v2_stats = draft_summary_stats(v2)

    v1_text = draft_text(v1_body)
    v2_text = draft_text(v2_body)
    edited_text = draft_text({"sections": edited})

    return {
        "v1_stats": v1_stats,
        "v2_stats": v2_stats,
        "v1_text_len": len(v1_text),
        "v2_text_len": len(v2_text),
        "edit_distance_v1_to_edited": edit_distance(v1_text, edited_text),
        "edit_distance_v2_to_edited": edit_distance(v2_text, edited_text),
        "banned_v1": _banned_count(v1_text),
        "banned_v2": _banned_count(v2_text),
        "required_header_v1": _required_present(v1_body),
        "required_header_v2": _required_present(v2_body),
        "draft_v1_id": v1.draft_id,
        "draft_v2_id": v2.draft_id,
    }


def main() -> dict:
    _reset_state()
    out_dir = Path(settings.samples_dir) / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    ing = _ingest_samples()
    retrieval = _retrieval_eval(ing["gold"])
    loop = _draft_loop_eval()

    report = {
        "ingestion": ing["ingested"],
        "retrieval": retrieval,
        "edit_loop": loop,
        "summary": {
            "edit_distance_reduction": (
                loop["edit_distance_v1_to_edited"]
                - loop["edit_distance_v2_to_edited"]
            ),
            "banned_phrase_reduction": (
                loop["banned_v1"] - loop["banned_v2"]
            ),
            "header_acquired": (
                loop["required_header_v2"] and not loop["required_header_v1"]
            ),
        },
    }
    (out_dir / "eval_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
