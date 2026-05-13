"""Pydantic models shared across pipeline stages."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    digital = "digital"
    ocr = "ocr"
    handwriting = "handwriting"


class PageBlock(BaseModel):
    """A contiguous block of text extracted from a single page."""
    page: int
    text: str
    bbox: Optional[tuple[float, float, float, float]] = None
    source_type: SourceType = SourceType.digital
    ocr_confidence: Optional[float] = None
    section_hint: Optional[str] = None


class Chunk(BaseModel):
    """Retrieval unit. Carries identity sufficient to render a citation."""
    chunk_id: str
    doc_id: str
    page: int
    text: str
    char_span: tuple[int, int]
    source_type: SourceType = SourceType.digital
    ocr_confidence: Optional[float] = None
    section_hint: Optional[str] = None


class ExtractedFields(BaseModel):
    """Up-front structured fields parsed from a document."""
    case_number: Optional[str] = None
    court: Optional[str] = None
    plaintiffs: list[str] = Field(default_factory=list)
    defendants: list[str] = Field(default_factory=list)
    attorneys: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    monetary_amounts: list[str] = Field(default_factory=list)
    filing_date: Optional[str] = None
    document_kind: Optional[str] = None


class ProcessedDocument(BaseModel):
    """Final ingestion output. Ready for retrieval + drafting."""
    doc_id: str
    filename: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    pages: int
    full_text: str
    blocks: list[PageBlock]
    chunks: list[Chunk]
    fields: ExtractedFields
    notes: list[str] = Field(default_factory=list)


class EvidenceSpan(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    char_span: tuple[int, int]
    text: str


class DraftedSentence(BaseModel):
    text: str
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    supported: bool = True
    flags: list[str] = Field(default_factory=list)


class DraftSection(BaseModel):
    name: str
    sentences: list[DraftedSentence] = Field(default_factory=list)
    insufficient_evidence: bool = False
    notes: list[str] = Field(default_factory=list)


class Draft(BaseModel):
    draft_id: str
    case_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    draft_kind: str = "case_fact_summary"
    sections: list[DraftSection]
    metadata: dict = Field(default_factory=dict)


class EditPatternKind(str, Enum):
    style = "style"
    structural = "structural"
    omission = "omission"
    inclusion = "inclusion"
    evidence_pref = "evidence_pref"
    tone = "tone"
    factual = "factual"


class EditPattern(BaseModel):
    pattern_id: str
    section: str
    kind: EditPatternKind
    rule: str
    example_before: Optional[str] = None
    example_after: Optional[str] = None
    rationale: Optional[str] = None
    support_count: int = 1
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_seen: datetime = Field(default_factory=datetime.utcnow)
