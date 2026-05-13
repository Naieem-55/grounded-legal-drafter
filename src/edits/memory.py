"""Pattern memory: SQLite for persistence + Chroma for semantic recall."""
from __future__ import annotations

import logging
from functools import lru_cache

from src.config import settings
from src.processing.schema import EditPattern, EditPatternKind
from src.retrieval.embedder import embed
from src.storage import db

logger = logging.getLogger(__name__)

_PATTERN_COLLECTION = "edit_patterns"


@lru_cache(maxsize=1)
def _client():
    import chromadb  # type: ignore
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


@lru_cache(maxsize=1)
def _collection():
    return _client().get_or_create_collection(
        name=_PATTERN_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def save_patterns(patterns: list[EditPattern]) -> None:
    if not patterns:
        return
    for p in patterns:
        db.upsert_pattern(
            pattern_id=p.pattern_id, section=p.section, kind=p.kind.value,
            rule=p.rule, example_before=p.example_before,
            example_after=p.example_after, rationale=p.rationale,
        )
    texts = [
        f"[{p.section}/{p.kind.value}] {p.rule} "
        f"BEFORE: {p.example_before or ''} AFTER: {p.example_after or ''}"
        for p in patterns
    ]
    embs = embed(texts).tolist()
    ids = [p.pattern_id for p in patterns]
    metas = [
        {"section": p.section, "kind": p.kind.value,
         "rule": p.rule[:200],
         "example_before": (p.example_before or "")[:300],
         "example_after": (p.example_after or "")[:300]}
        for p in patterns
    ]
    _collection().upsert(ids=ids, embeddings=embs, documents=texts,
                         metadatas=metas)


def retrieve_patterns(section: str, query: str | None = None,
                      top_k: int = 5,
                      min_support: int = 1) -> list[dict]:
    """Return patterns most relevant to a section + optional query.

    Pull SQLite rows for the section (filtered by support_count), score
    by semantic similarity to query if supplied.
    """
    rows = db.list_patterns(section=section, min_support=min_support)
    if not rows:
        return []
    items: list[dict] = []
    for r in rows:
        items.append({
            "pattern_id": r["pattern_id"], "section": r["section"],
            "kind": r["kind"], "rule": r["rule"],
            "example_before": r["example_before"],
            "example_after": r["example_after"],
            "rationale": r["rationale"],
            "support_count": r["support_count"],
        })
    if not query or len(items) <= top_k:
        return items[:top_k]
    try:
        q_emb = embed([query]).tolist()
        res = _collection().query(
            query_embeddings=q_emb, n_results=top_k,
            where={"section": section},
        )
        if res and res.get("ids"):
            ranked_ids = res["ids"][0]
            id_to_item = {it["pattern_id"]: it for it in items}
            ranked = [id_to_item[i] for i in ranked_ids if i in id_to_item]
            extras = [it for it in items if it["pattern_id"] not in ranked_ids]
            return (ranked + extras)[:top_k]
    except Exception as e:
        logger.warning("Pattern semantic recall failed: %s", e)
    return items[:top_k]


def reset_pattern_memory() -> None:
    try:
        _client().delete_collection(_PATTERN_COLLECTION)
    except Exception:
        pass
    _collection.cache_clear()
