"""Sparse retrieval over chunks in SQLite. Rebuilt per query — fine for scope."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.storage import db

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def bm25_search(query: str, top_k: int = 30,
                doc_ids: list[str] | None = None) -> list[dict]:
    """Build BM25 over current chunks. Cheap at our scale."""
    conn = db.get_conn()
    if doc_ids:
        placeholders = ",".join(["?"] * len(doc_ids))
        cur = conn.execute(
            f"SELECT * FROM chunks WHERE doc_id IN ({placeholders})", doc_ids,
        )
    else:
        cur = conn.execute("SELECT * FROM chunks")
    rows = cur.fetchall()
    if not rows:
        return []
    tokenized = [_tokenize(r["text"]) for r in rows]
    bm = BM25Okapi(tokenized)
    scores = bm.get_scores(_tokenize(query))
    ranked = sorted(zip(rows, scores), key=lambda x: x[1], reverse=True)[:top_k]
    out: list[dict] = []
    for row, score in ranked:
        out.append({
            "chunk_id": row["chunk_id"],
            "text": row["text"],
            "score": float(score),
            "meta": {
                "doc_id": row["doc_id"], "page": row["page"],
                "char_start": row["char_start"], "char_end": row["char_end"],
                "source_type": row["source_type"],
                "section_hint": row["section_hint"] or "",
            },
        })
    return out
