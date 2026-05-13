# Plan — Pearson Specter Litt: Document → Grounded Draft → Edit-Learning Loop

**Deadline:** 2026-05-15 (Fri) EOD. Today 2026-05-13 (Wed). ~2 working days.
**Goal:** Ship a tight, well-grounded vertical slice that scores high on the rubric — *not* a sprawling demo.

---

## 1. Requirements distilled from the PDF

### Functional pillars (must-haves)
| # | Pillar | What it must do |
|---|--------|-----------------|
| 1 | **Document Processing** | Accept messy legal-style docs (scanned PDFs, low-res, handwritten, mixed formats). Output extracted text + structured fields ready for retrieval/drafting with no further cleanup. |
| 2 | **Grounded Retrieval** | Index processed docs. Surface relevant passages per drafting task. Feed evidence into generator. Evidence must be **inspectable** (which span supported which output sentence). |
| 3 | **Draft Generation** | Produce one chosen draft type (we pick **Case Fact Summary**). Relevant, grounded, well-structured first pass. Refuse / mark "insufficient evidence" rather than hallucinate. |
| 4 | **Improvement from Edits** | Capture operator edits. Extract reusable signal (preferences, phrasing, structure, omissions). Use that signal to make **future** drafts better. Not a diff viewer. |

### Submission deliverables
- Source code (GitHub repo)
- README — setup + run
- Architecture overview
- Assumptions + tradeoffs writeup
- Sample inputs + outputs
- Evaluation approach + results
- Optional but high-leverage: simple API, simple UI, tests, Docker

### Rubric weighting → engineering priority
| Area | Pts | Priority |
|------|-----|----------|
| Doc processing | 25 | High |
| Retrieval + grounding | 25 | High |
| **Edit-learning loop** | 25 | **Highest (differentiator)** |
| Draft quality | 10 | Medium |
| Code/system design | 10 | Medium |
| Docs/clarity | 5 | Always |

Reviewer focus quote: *"how operator edits improve future results"* — biggest single signal that separates strong submissions from average ones. **Invest most novel design effort here.**

### Submission logistics
- Push to GitHub.
- Invite `tsensei` + `abubakarsiddik31` as collaborators.
- Email `talha@ideabuilders.studio` with repo link + short intro.

---

## 2. Scope decisions (what we ship, what we cut)

### Chosen draft type: **Case Fact Summary**
Why: clean section structure (Parties, Timeline, Allegations, Damages Claimed, Key Documents Cited, Open Questions). Each section maps cleanly to evidence spans → grounding is demonstrable. Edits per section give clean per-section learning signal.

### In scope
- PDF + image ingestion (digital-PDF text layer when present; OCR fallback for scans).
- Lightweight handwriting handling (best-effort OCR, low-confidence flagging — not solving handwriting recognition perfectly).
- Hybrid retrieval: BM25 + dense embeddings, re-rank.
- Per-sentence citation back to (doc_id, page, chunk_id, char_span).
- "Insufficient evidence" guardrail — section reports `null` + flagged gap rather than fabricating.
- Edit capture API + a real learning mechanism (see §5).
- FastAPI backend + minimal Streamlit UI for ingest → review → edit → re-draft.
- 5–10 synthetic sample docs (one clean digital PDF, one noisy scan, one handwritten note, one mixed multi-page).
- Eval harness: grounding precision (span citation correctness), retrieval recall@k on labeled questions, edit-loop A/B (draft N+1 vs N on same case after k edits).
- Dockerfile + docker-compose.

### Out of scope (called out in README)
- Full fine-tuning of a base model (use few-shot + retrieval-of-edits instead — explained below).
- Legal correctness review.
- Multi-tenant auth, RBAC, audit logs.
- Production-grade queue/worker (use FastAPI background tasks).

---

## 3. Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          Streamlit UI                               │
│  Upload → Process → View Draft + Citations → Edit → Save → Re-draft │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │ HTTP
┌──────────────────────────────────▼──────────────────────────────────┐
│                          FastAPI service                            │
│                                                                     │
│  /ingest    /documents   /draft   /edits   /redraft   /evidence     │
└──┬────────────┬───────────┬──────────┬─────────────┬────────────────┘
   │            │           │          │             │
   ▼            ▼           ▼          ▼             ▼
┌──────┐  ┌──────────┐  ┌────────┐ ┌──────────┐ ┌────────────────┐
│ OCR  │  │ Chunker  │  │ Vector │ │ LLM      │ │ Edit Learning  │
│Layer │  │+Metadata │  │ Store  │ │ Drafter  │ │ Store          │
│      │  │ Extractor│  │ +BM25  │ │+Citations│ │ (preferences)  │
└──┬───┘  └────┬─────┘  └───┬────┘ └────┬─────┘ └───────┬────────┘
   │           │            │           │               │
   ▼           ▼            ▼           ▼               ▼
        ┌────────────────────────────────────────────┐
        │   SQLite: docs, chunks, drafts, edits,     │
        │   preferences, evaluations                 │
        │   + ChromaDB (vector) + Whoosh/BM25 index  │
        └────────────────────────────────────────────┘
```

### Module layout
```
src/
  ingestion/
    pdf_loader.py        # pdfplumber for digital, pdf2image+tesseract for scans
    ocr.py               # tesseract wrapper, per-page confidence
    handwriting.py       # flag low-conf regions; optional TrOCR
    layout.py            # rough block segmentation (paragraphs, headers)
  processing/
    chunker.py           # sentence + page-aware chunks w/ char-span tracking
    fields.py            # regex+LLM hybrid for parties, dates, case#, $amounts
    schema.py            # pydantic models for ExtractedDoc / Chunk / Field
  retrieval/
    embedder.py          # sentence-transformers all-MiniLM-L6-v2 (or bge-small)
    vectorstore.py       # ChromaDB wrapper
    bm25.py              # rank_bm25 or whoosh
    hybrid.py            # RRF fusion + cross-encoder re-rank (top-50→top-8)
  drafting/
    prompts.py           # versioned section prompts
    drafter.py           # per-section generation, citation enforcement
    citations.py         # span attribution + verification (sentence→evidence map)
    guardrails.py        # NLI-style support check; mark unsupported sentences
  edits/
    capture.py           # diff before/after; per-section, per-sentence ops
    extractor.py         # turn raw edits into typed patterns (see §5)
    memory.py            # ChromaDB collection of edit-patterns; retrieve at draft time
    apply.py             # inject retrieved patterns into prompt as few-shots/rules
  api/
    main.py              # FastAPI app
    routes/              # ingest, draft, edits, evidence
  eval/
    datasets/            # synthetic docs + gold spans + gold questions
    grounding.py         # % of draft sentences with valid evidence span
    retrieval.py         # recall@k, MRR on labeled qs
    improvement.py       # measure draft quality delta after edit feedback
ui/
  app.py                 # Streamlit
samples/
  inputs/                # 5-10 mock docs
  outputs/               # generated drafts + evidence maps
tests/
docker/
README.md
ARCHITECTURE.md
ASSUMPTIONS.md
EVALUATION.md
```

---

## 4. Document Processing (Pillar 1) — design notes

- **Digital PDF first:** `pdfplumber` extracts text + per-char bboxes when available.
- **Scan fallback:** if extracted text < threshold or page rasterized → `pdf2image` → `tesseract` (PSM 6 / 4 fallback). Capture per-word confidence.
- **Handwriting:** detect by low tesseract confidence + image stats; mark region `{type: handwriting, ocr_text: ..., confidence: low}`. Optionally call TrOCR if available, else flag for human.
- **Preprocessing:** deskew, denoise, binarize (OpenCV) before OCR.
- **Output schema** (every chunk carries identity for citation):
  ```json
  {
    "doc_id": "...", "page": 3, "chunk_id": "doc_p3_c2",
    "text": "...", "char_span": [123, 456],
    "ocr_confidence": 0.91, "source_type": "digital|ocr|handwriting",
    "section_hint": "Allegations"
  }
  ```
- **Structured fields** extracted up front: case_number, parties (plaintiff/defendant), dates, monetary amounts, court, attorneys. Regex first, LLM-fill for misses.

---

## 5. Improvement from Edits (Pillar 4) — the differentiator

> The rubric explicitly says *"not a side-by-side version diff."* We design a real learning loop.

### Edit capture
On save, compute a **structured diff** at three granularities:
1. **Sentence-level ops:** insert / delete / replace / reorder (with original + edited text + section).
2. **Span-level ops within a sentence:** word-level changes.
3. **Citation ops:** added evidence, removed evidence, swapped evidence (which chunk was preferred).

Each edit row: `{draft_id, section, op_type, before, after, surrounding_context, retrieved_chunks_at_draft_time}`.

### Pattern extraction (turning raw edits into reusable signal)
Run an LLM extractor over each edit to classify into typed **EditPattern**:

| Pattern kind | Example | What we store |
|--------------|---------|----------------|
| Style / phrasing | "claims" → "alleges" | rewrite rule + when-applies |
| Structural | operator always reorders Timeline before Parties | section ordering preference |
| Omission | operator removes speculative qualifiers ("possibly", "appears to") | banned-phrase list |
| Inclusion | operator always adds case_number to header | required-field rule |
| Evidence preference | operator swaps in chunk_X over chunk_Y for given section | (section, query) → preferred chunk type |
| Tone | operator shortens, removes adjectives | style directive |

Each pattern is embedded and stored in a **Pattern Memory** vector collection with metadata `{section, pattern_kind, support_count, last_seen}`.

### Using patterns at draft time (closed loop)
At each draft request, for each section:
1. Build the section query (e.g., "Allegations for case 24-CV-117").
2. Retrieve top evidence chunks (existing pipeline).
3. **Also retrieve top-K relevant edit patterns** for that section, filtered by `support_count ≥ 2` or recency.
4. Inject patterns into the prompt as:
   - System rules (banned phrases, required fields, ordering).
   - Few-shot examples (before-edit / after-edit pairs of similar prior sentences).
5. Generate. Verify against banned-phrase rules post-hoc; regenerate if violated.

### Why this is a real loop (not a diff)
- Edits are decomposed into **typed, retrievable, generalizable** signals.
- Future drafts on **different** docs use those signals — patterns are document-agnostic when phrased about style/structure, document-keyed when phrased about facts.
- We measure improvement: same case, draft v1 → simulated edits → re-draft v2 → human/LLM-judge scoring of how much v2 already reflects v1's edits. Reported in EVALUATION.md.

### Stretch (only if time): per-section template auto-update
Track per-section sentence-level edit rate. When a section's edit rate exceeds a threshold over N drafts, the prompt template for that section is auto-updated by an LLM that consumes the dominant patterns. Versioned in `prompts/` directory.

---

## 6. Retrieval + Grounding (Pillar 2)

- **Chunking:** ~250-token chunks, sentence-aware, 50-token overlap. Carry `(doc_id, page, char_span, section_hint)`.
- **Indexing:** dense (sentence-transformers `bge-small-en-v1.5`) + sparse (BM25 via rank_bm25). Persist to ChromaDB + pickle.
- **Query construction per section:** templated queries per draft section (Allegations, Timeline, etc.) plus extracted entities (parties, case number) to bias retrieval.
- **Hybrid fusion:** Reciprocal Rank Fusion (k=60). Top-50 → cross-encoder re-rank (`ms-marco-MiniLM-L-6-v2`) → top-8.
- **Citation enforcement:** generator must emit JSON: `{section: [{sentence, evidence: [chunk_id, char_span]}]}`. Post-process to highlight spans in source PDF view.
- **Hallucination control:**
  - Prompt forbids unsupported claims.
  - Post-gen NLI check (small NLI model or LLM-judge) per sentence vs cited evidence.
  - Sentences failing support check → either removed or flagged `[unsupported]` in output; section marked incomplete if too many removed.

---

## 7. Tech choices + tradeoffs

| Concern | Pick | Why | Tradeoff |
|---------|------|-----|----------|
| Language | Python 3.11 | ecosystem | — |
| API | FastAPI | async, pydantic, easy | — |
| UI | Streamlit | fastest path to demoable review/edit screen | not production-grade |
| OCR | Tesseract + pdfplumber | free, offline | accuracy vs paid Azure/Textract — call out in ASSUMPTIONS |
| Embeddings | bge-small-en-v1.5 | strong small model, runs CPU | quality < bge-large; acceptable for scope |
| Vector DB | ChromaDB (file persistent) | zero ops | not horizontally scalable; fine for demo |
| LLM | Anthropic Claude (Haiku/Sonnet) via API; pluggable | strong instruction following, JSON mode | requires API key — provide mock-mode fallback for reviewer w/o key |
| DB | SQLite | zero setup | single-writer — fine here |
| Tests | pytest | — | — |
| Container | Dockerfile + compose | one-command reviewer experience | — |

---

## 8. Evaluation plan

### Datasets (synthetic, shipped)
- 5–10 mock legal docs we generate: complaint, notice, contract, scanned police report, handwritten witness note, mixed multi-page case file.
- For each: hand-labeled gold spans for ~30 questions and a gold case fact summary.

### Metrics
1. **OCR / extraction quality** — character error rate vs ground truth on the scan + handwriting sample.
2. **Retrieval recall@5, MRR@10** on labeled question→span pairs.
3. **Grounding precision** — % of generated sentences whose cited spans actually entail the sentence (LLM-judge + sample human check).
4. **Unsupported-rate** — % of sentences flagged unsupported or removed.
5. **Edit-loop improvement** — for each case, simulate operator edits on v1 → re-draft v2 → measure (a) edit-distance v1→edited vs v2→edited (lower for v2 = improvement), (b) per-section edit rate drop, (c) banned-phrase recurrence rate. Report deltas.

All results written to `EVALUATION.md` as a table with commentary.

---

## 9. Execution timeline (2 days)

### Day 1 (Wed 2026-05-13)
- [ ] Repo scaffold, deps, Docker skeleton.
- [ ] Synthetic sample docs generation (mix clean/scanned/handwritten/multi-page).
- [ ] Ingestion: pdfplumber + OCR fallback + handwriting flagging + chunker + structured field extraction.
- [ ] Embedding + ChromaDB + BM25 hybrid retrieval w/ RRF + cross-encoder.
- [ ] Case-Fact-Summary drafter v1 with per-sentence citations + NLI support check.
- [ ] FastAPI endpoints: `/ingest`, `/draft`, `/evidence`.
- [ ] Streamlit page 1: upload + view draft + inspect evidence.

### Day 2 (Thu 2026-05-14)
- [ ] Edit capture endpoint + DB schema.
- [ ] Pattern extractor (LLM classifies edits into typed patterns).
- [ ] Pattern memory (Chroma collection) + retrieval-at-draft-time injection.
- [ ] Re-draft endpoint that uses patterns.
- [ ] Streamlit page 2: edit UI + save + re-draft button + before/after view.
- [ ] Eval harness: run all metrics, write EVALUATION.md.
- [ ] README, ARCHITECTURE.md, ASSUMPTIONS.md.
- [ ] Docker compose verify clean machine spin-up.
- [ ] Tests for: chunker, citation map integrity, edit-pattern extraction, end-to-end draft→edit→redraft.

### Day 3 morning (Fri 2026-05-15) — buffer
- [ ] Bug bash.
- [ ] Polish samples/outputs.
- [ ] Push, invite collaborators, send email.

---

## 10. Risks + mitigations

| Risk | Mitigation |
|------|------------|
| Tesseract handwriting accuracy very low | Flag as low-confidence + call out in ASSUMPTIONS; do not fake competence. |
| LLM API key unavailable for reviewer | Ship mock-LLM mode w/ canned outputs so app still runs end-to-end + UI demoable. |
| Cross-encoder slow on CPU | Limit to top-50 from fusion; cache per (doc_id, section_query). |
| Edit-loop appearing too cute / not real | Eval section explicitly shows v2 reduces edit distance; ship before/after comparison view in UI. |
| Scope creep | Strict cut-list above. Streamlit not React. SQLite not Postgres. No auth. |

---

## 11. Done definition

- One-command spin-up (`docker compose up`).
- Upload a mixed sample doc → see grounded draft with clickable citations.
- Edit a section → save → re-draft → observe edits reflected without re-editing.
- All docs in repo, eval results checked in, samples committed.
- Repo pushed, collaborators invited, email sent before EOD Fri 2026-05-15.
