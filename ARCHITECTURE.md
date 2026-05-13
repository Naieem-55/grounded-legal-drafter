# Architecture

A short tour of how the system is wired and why.

## High-level flow

```
   ┌──────────┐     ┌─────────────┐     ┌──────────┐     ┌──────────┐
   │ Ingestion├────►│ Retrieval   ├────►│ Drafting ├────►│ Edits +  │
   │ (OCR +   │     │ (Hybrid     │     │ (Per-    │     │ Pattern  │
   │  fields) │     │  RRF +      │     │  section │     │ Memory)  │
   └──────────┘     │  rerank)    │     │  + cite) │     └────┬─────┘
                    └─────────────┘     └────┬─────┘          │
                                             │                │ injected at
                                             ▼                │ next draft
                                       ┌────────────┐         │
                                       │ Grounded   │◄────────┘
                                       │ Draft      │
                                       └────────────┘
```

Persisted state lives in SQLite (`documents`, `chunks`, `drafts`, `edits`,
`patterns`) and ChromaDB (two collections: `chunks` and `edit_patterns`).

---

## 1. Ingestion

- **PDF first.** `pdfplumber` extracts the text layer if present. If a
  page has fewer than ~40 characters or is image-only, we rasterize that
  page via `pdf2image` and OCR it.
- **OCR.** Tesseract through `pytesseract`. We capture per-word confidence
  and compute a page-level mean. Confidence below ~0.55 flags the page as
  *suspected handwriting* and is surfaced to the operator in
  `ProcessedDocument.notes`.
- **Preprocessing.** Greyscale → denoise → Otsu threshold → deskew via
  minAreaRect. Skipped silently if anything errors — we do not want OCR
  blocked by a bad preprocessing step.
- **Images / scans.** Single-image inputs are handled as one-page OCR.
- **Chunking.** Sentence-aware splitter with ~220-token chunks and
  ~40-token overlap. Every chunk records `(doc_id, page, char_span,
  source_type, ocr_confidence, section_hint)`. The char-span is what
  makes citations *inspectable*: the UI can highlight the exact region
  the model relied on.
- **Structured fields.** Regex first for `case_number`, `court`,
  `plaintiffs`, `defendants`, `dates`, `monetary_amounts`, `attorneys`,
  `document_kind`. Optional LLM fill for misses (`/ingest?llm_fill=true`).

Output: a `ProcessedDocument` with chunks + fields persisted to SQLite,
plus chunk embeddings upserted into ChromaDB.

---

## 2. Retrieval

- **Dense.** `sentence-transformers/bge-small-en-v1.5` — strong small
  model, runs on CPU.
- **Sparse.** `rank_bm25` rebuilt per query over the case's chunks. At our
  scale (< ~10k chunks) this is fast and avoids index drift.
- **Fusion.** Reciprocal Rank Fusion with `k=60`. We surface top
  `max(top_k_final * 4, 20)` candidates.
- **Rerank.** Optional `cross-encoder/ms-marco-MiniLM-L-6-v2`. Disabled by
  flag — eval and tests run without it for determinism.
- **Per-section queries.** The drafter sends a section-specific query
  (templated with case number and parties) so that, e.g., the *Damages*
  section retrieves chunks about monetary amounts and prayer-for-relief.

---

## 3. Drafting

- **Section-by-section.** Each section in `SECTION_DEFINITIONS` has its
  own retrieval query template and instructions. Independence makes the
  edit-learning signal clean: edits in *Allegations* don't leak into
  *Parties*.
- **JSON-only output.** The drafter system prompt enforces a JSON schema
  with `sentences[].evidence_chunk_ids`. We resolve those IDs back to the
  retrieval items returned in the same call, attaching
  `EvidenceSpan(chunk_id, doc_id, page, char_span, text)` per sentence.
- **Guardrails.**
  1. **Numeric consistency.** Any `$N` or numeric token in the sentence
     must appear verbatim in the cited evidence.
  2. **Token overlap.** Quick sanity check; `≥0.75` auto-pass, `<0.20`
     auto-fail.
  3. **LLM judge.** Borderline sentences hit `SUPPORT_CHECK_SYSTEM` for
     a strict yes/no with a reason.
- **Insufficient evidence.** If retrieval returns nothing or the LLM emits
  zero sentences, the section is flagged `insufficient_evidence=True`
  instead of being filled with vague text.

---

## 4. Edit-learning loop

This is the differentiator. It is **not** a side-by-side diff.

### Capture

`src/edits/capture.py` aligns original and edited sentences within each
section using `rapidfuzz` token-set ratio, then emits typed ops:

- `insert` — operator added a new sentence
- `delete` — operator removed an existing sentence
- `replace` — operator rewrote a sentence (paired)
- `citation_change` — sentence text unchanged but cited chunks changed
- `reorder` — preserved sentences re-sequenced

### Pattern extraction

Each captured op is sent to the LLM with `EXTRACT_PATTERNS_SYSTEM`. The
LLM is instructed to produce **document-agnostic** patterns where
possible, classified into one of seven `EditPatternKind`s:

| kind | example |
|------|---------|
| `style` | "claims" → "alleges" |
| `structural` | reorder Timeline before Parties |
| `omission` | drop hedges like "appears to", "possibly" |
| `inclusion` | always include `Case No. ...` in Parties header |
| `evidence_pref` | prefer Schedule 2 chunks over recital chunks for Damages |
| `tone` | shorter sentences, fewer adjectives |
| `factual` | corrected fact that should persist for this case |

In the mock-LLM path, patterns are derived deterministically from the
op shape (delete → omission, insert → inclusion, replace → style). This
keeps the loop testable end-to-end without an API key.

### Pattern memory

Patterns are persisted in SQLite (`patterns` table — `support_count` is
incremented when the same `(section, kind, rule)` recurs) and embedded
into the `edit_patterns` Chroma collection so we can do semantic recall
later, not just exact-match.

### Injection at draft time

In `src/edits/apply.py`, before each section is drafted:

1. Pull patterns for that section from SQLite, filtered by support.
2. Optionally rerank by semantic similarity to the section query.
3. Split into:
   - **rules** (`omission`, `inclusion`, `structural`, `tone`,
     `evidence_pref`) → injected as imperative bullet points the LLM
     must obey.
   - **few-shots** (`style`, `factual`, `tone` with before/after pairs)
     → injected as exemplars.

The drafter prompt has explicit `OPERATOR_LEARNED_RULES` and
`OPERATOR_FEW_SHOT_EDITS` sections, so the LLM treats them as
first-class constraints rather than noise in the context.

### Measured improvement

The eval harness in `src/eval/run_eval.py` simulates a canonical
operator (strip banned hedges, add a required header sentence, swap
"claims" for "alleges"). It then:

1. Drafts v1.
2. Submits simulated edits.
3. Drafts v2.
4. Reports:
   - Edit distance from v1 → operator-edited (high) vs v2 →
     operator-edited (lower if learning worked).
   - Banned-phrase count in v1 vs v2.
   - Whether the required header is now present in v2 without operator
     intervention.

See `EVALUATION.md` for the actual numbers.

---

## 5. API

FastAPI service. Routes:

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/ingest` | Upload a file under a `case_id` |
| GET  | `/cases` | List known cases |
| GET  | `/case/{case_id}/documents` | List ingested docs for a case |
| POST | `/draft` | Generate a draft for a case |
| POST | `/redraft` | Same as `/draft`, name conveys intent |
| GET  | `/draft/{draft_id}` | Fetch a stored draft |
| GET  | `/evidence/{chunk_id}` | Inspect raw evidence text + metadata |
| POST | `/edits` | Submit operator edits, run capture + learning |
| GET  | `/patterns` | List learned patterns (optionally filtered) |

---

## 6. UI

Streamlit, four tabs: **Ingest**, **Cases**, **Draft**, **Edit**,
**Patterns**. Citations are inline expanders so reviewers can audit
grounding without leaving the page.

---

## Design choices

- **SQLite + ChromaDB** beat Postgres + a managed vector DB for a
  take-home: zero setup, file-portable, version-controllable.
- **Mock LLM** is treated as a first-class mode so the reviewer
  experience doesn't depend on a working API key.
- **Sentence-level citations** are the unit of grounding because they
  align cleanly with the unit of edit, which keeps the learning loop
  coherent.
- **Per-section retrieval queries** mean each section has independent
  evidence, simpler prompts, and tractable per-section eval.
- **Insufficient-evidence flagging** is the cheapest hallucination
  control and the most visible one for a reviewer.
