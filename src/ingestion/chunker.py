"""Sentence-aware chunker that preserves char-span identity.

We need (doc_id, page, char_span) on every chunk so the drafter can render
inspectable citations back to the source text.
"""
from __future__ import annotations

import hashlib
import re
import uuid
from typing import Iterable

from src.processing.schema import Chunk, PageBlock, SourceType

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(0-9])")
_SECTION_HEADERS = [
    (re.compile(r"\b(complaint|allegation|cause of action)\b", re.I), "allegations"),
    (re.compile(r"\b(parties|plaintiff|defendant)\b", re.I), "parties"),
    (re.compile(r"\b(prayer for relief|damages|relief sought)\b", re.I), "damages"),
    (re.compile(r"\b(facts|background|statement of facts)\b", re.I), "facts"),
    (re.compile(r"\b(notice|notification|served)\b", re.I), "notice"),
    (re.compile(r"\b(jurisdiction|venue)\b", re.I), "jurisdiction"),
    (re.compile(r"\b(witness|testimony|deposition)\b", re.I), "witness"),
    (re.compile(r"\b(exhibit|attachment|appendix)\b", re.I), "exhibit"),
]


def _hint_for(text: str) -> str | None:
    for rx, label in _SECTION_HEADERS:
        if rx.search(text):
            return label
    return None


def _split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, sentence) tuples preserving original offsets."""
    if not text:
        return []
    out: list[tuple[int, int, str]] = []
    cursor = 0
    parts = _SENT_SPLIT.split(text)
    for part in parts:
        if not part:
            continue
        idx = text.find(part, cursor)
        if idx < 0:
            idx = cursor
        out.append((idx, idx + len(part), part))
        cursor = idx + len(part)
    return out


def _make_chunk_id(doc_id: str, page: int, start: int, end: int) -> str:
    h = hashlib.sha1(f"{doc_id}:{page}:{start}:{end}".encode()).hexdigest()[:10]
    return f"{doc_id[:8]}_p{page}_{h}"


def chunk_blocks(doc_id: str, blocks: Iterable[PageBlock],
                 target_tokens: int = 220, overlap_tokens: int = 40) -> list[Chunk]:
    """Pack sentences into ~target_tokens chunks with overlap.

    Token estimate: word count. Cheap and good enough.
    """
    chunks: list[Chunk] = []
    for block in blocks:
        sentences = _split_sentences(block.text)
        if not sentences:
            continue
        cur_text_parts: list[str] = []
        cur_starts: list[int] = []
        cur_ends: list[int] = []
        cur_tokens = 0
        prev_carry: list[tuple[int, int, str]] = []

        def flush():
            nonlocal cur_text_parts, cur_starts, cur_ends, cur_tokens
            if not cur_text_parts:
                return
            start = cur_starts[0]
            end = cur_ends[-1]
            text = block.text[start:end]
            hint = block.section_hint or _hint_for(text)
            chunks.append(Chunk(
                chunk_id=_make_chunk_id(doc_id, block.page, start, end),
                doc_id=doc_id,
                page=block.page,
                text=text,
                char_span=(start, end),
                source_type=block.source_type,
                ocr_confidence=block.ocr_confidence,
                section_hint=hint,
            ))
            cur_text_parts = []
            cur_starts = []
            cur_ends = []
            cur_tokens = 0

        for s_start, s_end, s_text in sentences:
            tokens = len(s_text.split())
            if cur_tokens + tokens > target_tokens and cur_text_parts:
                flush()
                if overlap_tokens > 0 and prev_carry:
                    carry_tokens = 0
                    carry: list[tuple[int, int, str]] = []
                    for pc in reversed(prev_carry):
                        carry.insert(0, pc)
                        carry_tokens += len(pc[2].split())
                        if carry_tokens >= overlap_tokens:
                            break
                    for cs, ce, ct in carry:
                        cur_text_parts.append(ct)
                        cur_starts.append(cs)
                        cur_ends.append(ce)
                        cur_tokens += len(ct.split())
            cur_text_parts.append(s_text)
            cur_starts.append(s_start)
            cur_ends.append(s_end)
            cur_tokens += tokens
            prev_carry = list(zip(cur_starts, cur_ends, cur_text_parts))
        flush()
    return chunks


def assign_doc_id() -> str:
    return uuid.uuid4().hex[:16]
