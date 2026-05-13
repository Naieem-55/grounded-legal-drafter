"""Hybrid retrieval: RRF fusion of dense + sparse. Optional cross-encoder rerank."""
from __future__ import annotations

import logging
from functools import lru_cache

from src.config import settings
from src.retrieval.bm25 import bm25_search
from src.retrieval.vectorstore import dense_search

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _reranker():
    try:
        from sentence_transformers import CrossEncoder  # type: ignore
        logger.info("Loading reranker %s", settings.rerank_model)
        return CrossEncoder(settings.rerank_model)
    except Exception as e:
        logger.warning("Reranker unavailable (%s); skipping rerank step", e)
        return None


def _rrf(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    record: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in record:
                record[cid] = item
    fused = []
    for cid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        item = dict(record[cid])
        item["fused_score"] = score
        fused.append(item)
    return fused


def retrieve(query: str, top_k_final: int | None = None,
             doc_ids: list[str] | None = None,
             use_rerank: bool = True) -> list[dict]:
    """Run dense + BM25 → RRF → optional cross-encoder rerank."""
    final_k = top_k_final or settings.top_k_final
    dense = dense_search(query, top_k=settings.top_k_dense, doc_ids=doc_ids)
    sparse = bm25_search(query, top_k=settings.top_k_bm25, doc_ids=doc_ids)
    fused = _rrf([dense, sparse])
    if not fused:
        return []
    candidates = fused[: max(final_k * 4, 20)]
    if use_rerank:
        rr = _reranker()
        if rr is not None:
            try:
                pairs = [(query, c["text"]) for c in candidates]
                scores = rr.predict(pairs).tolist()
                for c, s in zip(candidates, scores):
                    c["rerank_score"] = float(s)
                candidates.sort(key=lambda x: x.get("rerank_score", 0.0),
                                reverse=True)
            except Exception as e:
                logger.warning("Rerank failed: %s", e)
    return candidates[:final_k]
