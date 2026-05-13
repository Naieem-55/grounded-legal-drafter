"""ChromaDB-backed vector store for chunks."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Iterable

from src.config import settings
from src.processing.schema import Chunk
from src.retrieval.embedder import embed

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "chunks"


@lru_cache(maxsize=1)
def _client():
    import chromadb  # type: ignore
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


@lru_cache(maxsize=1)
def _collection():
    return _client().get_or_create_collection(
        name=_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(chunks: Iterable[Chunk]) -> None:
    items = list(chunks)
    if not items:
        return
    texts = [c.text for c in items]
    embs = embed(texts).tolist()
    ids = [c.chunk_id for c in items]
    metas = [
        {
            "doc_id": c.doc_id, "page": c.page,
            "char_start": c.char_span[0], "char_end": c.char_span[1],
            "source_type": c.source_type.value,
            "section_hint": c.section_hint or "",
        }
        for c in items
    ]
    _collection().upsert(ids=ids, embeddings=embs, documents=texts,
                         metadatas=metas)


def dense_search(query: str, top_k: int = 30,
                 doc_ids: list[str] | None = None) -> list[dict]:
    q_emb = embed([query]).tolist()
    where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
    res = _collection().query(
        query_embeddings=q_emb, n_results=top_k, where=where,
    )
    out: list[dict] = []
    if not res or not res.get("ids"):
        return out
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0] if res.get("distances") else [None] * len(ids)
    for cid, txt, meta, dist in zip(ids, docs, metas, dists):
        score = 1.0 - float(dist) if dist is not None else 0.0
        out.append({
            "chunk_id": cid, "text": txt, "score": score, "meta": meta,
        })
    return out


def reset_index() -> None:
    try:
        _client().delete_collection(_COLLECTION_NAME)
    except Exception:
        pass
    _collection.cache_clear()
