# Pearson Specter Litt — Document → Grounded Draft → Edit-Learning Loop

An internal workflow that ingests messy legal-style documents, retrieves
evidence, drafts a grounded **Case Fact Summary**, captures operator edits,
extracts reusable patterns from those edits, and uses the patterns to make
future drafts better.

> This is the take-home assessment submission for the AI Engineer role.
> See `PLAN.md` for the design plan and rubric mapping.

---

## Highlights

- **Messy input handling.** PDF text layer when present; OCR fallback with
  per-page confidence; handwriting flagged when OCR confidence drops below
  threshold.
- **Hybrid retrieval.** Dense (`bge-small-en-v1.5`) + BM25 + RRF fusion +
  optional cross-encoder reranking.
- **Per-sentence citations.** Each generated sentence carries the
  `(doc_id, page, char_span, chunk_id)` of every supporting chunk, so the
  UI lets a reviewer click through to source text.
- **Hallucination guardrails.** Pre-flight numeric-consistency check +
  token-overlap heuristic + LLM support-check on borderline sentences.
  Unsupported sentences are flagged, not silently kept.
- **Real edit-learning loop.** Operator saves trigger sentence-aligned
  diffing → typed `EditPattern` extraction (style / structural / omission /
  inclusion / evidence-preference / tone / factual) → pattern memory in
  ChromaDB + SQLite → patterns injected into the *next* draft as rules and
  few-shot exemplars.
- **Mock-LLM mode.** The full pipeline runs end-to-end without an API key
  by using a deterministic, extractive fallback. Reviewers without
  credentials can still see retrieval + grounding + the edit loop work.

---

## Quick start

### Option A — Docker (recommended for reviewers)

```bash
cp .env.example .env          # optional: set ANTHROPIC_API_KEY
docker compose up --build
```

Then:
- API: <http://localhost:8000/docs>
- UI: <http://localhost:8501>

### Option B — Local Python

Requires Python 3.11, `tesseract` on PATH, and `poppler` on PATH.

```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1            # PowerShell
# or: source .venv/bin/activate         # bash

pip install -r requirements.txt

# generate synthetic sample documents
python scripts/generate_samples.py

# start API
uvicorn src.api.main:app --reload --port 8000

# in a second terminal — start UI
streamlit run ui/app.py
```

### Environment

`.env.example` documents every variable. The two that matter most:

- `ANTHROPIC_API_KEY` — leave blank and the system runs in mock-LLM mode.
- `USE_MOCK_LLM` — force mock mode even if a key is set (useful for tests).

---

## Run the eval

```bash
python scripts/generate_samples.py
python -m src.eval.run_eval
```

Writes `samples/outputs/eval_results.json` and prints the top-line
improvement summary. See `EVALUATION.md` for what the numbers mean.

---

## Run the tests

```bash
pytest -q
```

All tests are isolated to a temp directory and force `USE_MOCK_LLM=true`,
so no API key is needed.

---

## Try the demo flow

1. Open the UI at <http://localhost:8501>.
2. **Ingest** tab: set `case_id = pearson_v_darby`, upload everything in
   `samples/inputs/` (the synthetic complaint, notice, scanned police
   report, handwritten note, and mixed-format contract).
3. **Draft** tab: click *Generate draft* and inspect the citations under
   each sentence — clicking an evidence chip reveals the underlying chunk.
4. **Edit** tab: rewrite a few sentences in *Allegations* (e.g., replace
   "claims" with "alleges", delete a speculative sentence, add a header
   sentence to *Parties*) and click **Save edits + learn patterns**.
5. Click **Re-draft using learned patterns**. The new draft will obey the
   rules the system learned from your edits.
6. **Patterns** tab: see the typed patterns that were learned, with
   support counts.

---

## What lives where

| Path | Purpose |
|------|---------|
| `src/ingestion/` | PDF / image loading, OCR with confidence, chunking, regex field extraction |
| `src/processing/schema.py` | Shared Pydantic models |
| `src/retrieval/` | Embeddings, ChromaDB vector store, BM25, hybrid RRF + rerank |
| `src/drafting/` | Section prompts, drafter, citation attachment, grounding guardrails |
| `src/edits/` | Edit capture (sentence diff), LLM pattern extractor, pattern memory, prompt injection |
| `src/llm/client.py` | Anthropic Claude client + deterministic mock fallback |
| `src/storage/db.py` | SQLite schema and helpers |
| `src/api/` | FastAPI service |
| `ui/app.py` | Streamlit reviewer UI |
| `src/eval/` | Eval harness + metrics |
| `scripts/generate_samples.py` | Builds the synthetic dataset |
| `samples/inputs/` | Synthetic documents and gold labels |
| `tests/` | Pytest suite |
| `docker/`, `docker-compose.yml` | Container setup |
| `ARCHITECTURE.md`, `ASSUMPTIONS.md`, `EVALUATION.md`, `PLAN.md` | Docs |

---

## Submission notes

- The repo is public/shared with the requested collaborators
  (`tsensei`, `abubakarsiddik31`).
- Companion email goes to `talha@ideabuilders.studio` with the repo URL and
  a short intro.
- Deadline: Friday, May 15, 2026 EOD local time.
