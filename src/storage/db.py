"""SQLite persistence. One file, one writer — fine for scope."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

from src.config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    case_id TEXT,
    pages INTEGER NOT NULL,
    fields_json TEXT NOT NULL,
    notes_json TEXT NOT NULL,
    full_text TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    source_type TEXT NOT NULL,
    ocr_confidence REAL,
    section_hint TEXT,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS drafts (
    draft_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    draft_kind TEXT NOT NULL,
    body_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_drafts_case ON drafts(case_id);

CREATE TABLE IF NOT EXISTS edits (
    edit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    draft_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    section TEXT NOT NULL,
    op_type TEXT NOT NULL,
    before_text TEXT,
    after_text TEXT,
    context_json TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (draft_id) REFERENCES drafts(draft_id)
);
CREATE INDEX IF NOT EXISTS idx_edits_case ON edits(case_id);

CREATE TABLE IF NOT EXISTS patterns (
    pattern_id TEXT PRIMARY KEY,
    section TEXT NOT NULL,
    kind TEXT NOT NULL,
    rule TEXT NOT NULL,
    example_before TEXT,
    example_after TEXT,
    rationale TEXT,
    support_count INTEGER NOT NULL DEFAULT 1,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    last_seen TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_patterns_section ON patterns(section);
"""

_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    Path(settings.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.sqlite_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


_conn: sqlite3.Connection | None = None


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = _connect()
        with _lock:
            _conn.executescript(_SCHEMA)
            _conn.commit()
    return _conn


@contextmanager
def tx():
    conn = get_conn()
    with _lock:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def insert_document(doc_id: str, filename: str, case_id: str | None, pages: int,
                    fields: dict, notes: list[str], full_text: str) -> None:
    with tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO documents (doc_id, filename, case_id, pages, "
            "fields_json, notes_json, full_text) VALUES (?,?,?,?,?,?,?)",
            (doc_id, filename, case_id, pages, json.dumps(fields),
             json.dumps(notes), full_text),
        )


def insert_chunks(rows: Iterable[dict]) -> None:
    with tx() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO chunks (chunk_id, doc_id, page, text, "
            "char_start, char_end, source_type, ocr_confidence, section_hint) "
            "VALUES (:chunk_id,:doc_id,:page,:text,:char_start,:char_end,"
            ":source_type,:ocr_confidence,:section_hint)",
            list(rows),
        )


def fetch_chunks_by_ids(chunk_ids: list[str]) -> list[sqlite3.Row]:
    if not chunk_ids:
        return []
    placeholders = ",".join(["?"] * len(chunk_ids))
    conn = get_conn()
    cur = conn.execute(
        f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    )
    return cur.fetchall()


def fetch_chunks_by_case(case_id: str) -> list[sqlite3.Row]:
    conn = get_conn()
    cur = conn.execute(
        "SELECT c.* FROM chunks c JOIN documents d ON c.doc_id = d.doc_id "
        "WHERE d.case_id = ?",
        (case_id,),
    )
    return cur.fetchall()


def fetch_documents_by_case(case_id: str) -> list[sqlite3.Row]:
    conn = get_conn()
    cur = conn.execute("SELECT * FROM documents WHERE case_id = ?", (case_id,))
    return cur.fetchall()


def list_cases() -> list[str]:
    conn = get_conn()
    cur = conn.execute(
        "SELECT DISTINCT case_id FROM documents WHERE case_id IS NOT NULL"
    )
    return [r["case_id"] for r in cur.fetchall()]


def insert_draft(draft_id: str, case_id: str, draft_kind: str,
                 body: dict, metadata: dict) -> None:
    with tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO drafts (draft_id, case_id, draft_kind, "
            "body_json, metadata_json) VALUES (?,?,?,?,?)",
            (draft_id, case_id, draft_kind, json.dumps(body), json.dumps(metadata)),
        )


def get_draft(draft_id: str) -> sqlite3.Row | None:
    conn = get_conn()
    cur = conn.execute("SELECT * FROM drafts WHERE draft_id = ?", (draft_id,))
    return cur.fetchone()


def insert_edit(draft_id: str, case_id: str, section: str, op_type: str,
                before: str | None, after: str | None, context: dict) -> int:
    with tx() as conn:
        cur = conn.execute(
            "INSERT INTO edits (draft_id, case_id, section, op_type, "
            "before_text, after_text, context_json) VALUES (?,?,?,?,?,?,?)",
            (draft_id, case_id, section, op_type, before, after,
             json.dumps(context)),
        )
        return cur.lastrowid


def fetch_edits_for_draft(draft_id: str) -> list[sqlite3.Row]:
    conn = get_conn()
    cur = conn.execute("SELECT * FROM edits WHERE draft_id = ?", (draft_id,))
    return cur.fetchall()


def fetch_all_edits() -> list[sqlite3.Row]:
    conn = get_conn()
    cur = conn.execute("SELECT * FROM edits ORDER BY edit_id ASC")
    return cur.fetchall()


def upsert_pattern(pattern_id: str, section: str, kind: str, rule: str,
                   example_before: str | None, example_after: str | None,
                   rationale: str | None) -> None:
    with tx() as conn:
        existing = conn.execute(
            "SELECT support_count FROM patterns WHERE pattern_id = ?",
            (pattern_id,),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE patterns SET support_count = support_count + 1, "
                "last_seen = CURRENT_TIMESTAMP WHERE pattern_id = ?",
                (pattern_id,),
            )
        else:
            conn.execute(
                "INSERT INTO patterns (pattern_id, section, kind, rule, "
                "example_before, example_after, rationale) VALUES "
                "(?,?,?,?,?,?,?)",
                (pattern_id, section, kind, rule, example_before,
                 example_after, rationale),
            )


def list_patterns(section: str | None = None,
                  min_support: int = 1) -> list[sqlite3.Row]:
    conn = get_conn()
    if section:
        cur = conn.execute(
            "SELECT * FROM patterns WHERE section = ? AND support_count >= ? "
            "ORDER BY support_count DESC, last_seen DESC",
            (section, min_support),
        )
    else:
        cur = conn.execute(
            "SELECT * FROM patterns WHERE support_count >= ? "
            "ORDER BY support_count DESC, last_seen DESC",
            (min_support,),
        )
    return cur.fetchall()


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {k: row[k] for k in row.keys()}
