# Evaluation Approach and Results

This document explains what the eval measures, how to reproduce it,
and what the headline numbers mean.

## How to run

```bash
python scripts/generate_samples.py   # builds synthetic dataset
python -m src.eval.run_eval          # runs the eval, writes JSON report
```

Outputs land at `samples/outputs/eval_results.json`. Re-running resets
SQLite, the chunk vector index, and the pattern memory so each run is
clean.

The eval is designed to run in **mock-LLM mode** (no API key required)
so reviewers can reproduce the numbers locally. Setting
`USE_MOCK_LLM=false` and providing `ANTHROPIC_API_KEY` will produce
qualitatively similar but better numbers for the LLM-dependent metrics
(support-check precision, pattern quality).

---

## Dataset

`samples/inputs/` ships five synthetic legal documents covering the
realistic spread of input messiness:

| file | format | role |
|------|--------|------|
| `complaint_clean.pdf` | digital PDF | tests text-layer ingestion |
| `notice_clean.pdf` | digital PDF | tests text-layer + cross-doc retrieval |
| `police_report_scan.pdf` | image-only PDF | tests OCR fallback |
| `witness_handwritten.png` | rendered "handwriting" | tests low-conf flagging |
| `contract_mixed.pdf` | page 1 digital, page 2 scan | tests mixed-format docs |

Gold labels in `samples/inputs/_gold.json` include:

- Expected fields (`case_number`, parties, monetary amounts).
- Five retrieval-style questions with their expected source terms.

---

## Metrics

### 1. Ingestion

Reported per-file: page count, chunk count, extracted field set, and any
notes (e.g., low-confidence pages). No single scalar score — we look at
whether the system surfaces messiness (handwriting flag, low-conf
page list) rather than papering over it.

### 2. Retrieval

For each gold question we compute:

- **Recall@1** — does the top chunk cover *all* expected terms?
- **Recall@5** — does any of the top 5 chunks cover *all* expected terms?
- **Soft-Recall@5** — fraction of expected terms found anywhere in top 5.
- **MRR** — reciprocal rank of the first chunk that covers all expected
  terms.

Reranking is off in the eval to keep results deterministic. The UI
turns reranking on by default.

### 3. Grounding

Per draft we report:

- **total_sentences** — produced across all sections.
- **unsupported_sentences** — sentences whose support-check failed.
- **insufficient_sections** — sections marked `insufficient_evidence`.
- **supported_ratio** — `(total - unsupported) / total`.

A high supported_ratio plus a non-zero `insufficient_sections` count is
the desired profile: the system is willing to *refuse* when evidence is
missing.

### 4. Edit-loop improvement (the key metric)

We simulate a canonical operator that has three habits:

1. Strip hedges: `allegedly`, `appears to`, `possibly`, `may have`.
2. Add a required header sentence to *Parties* containing
   `Case No. 24-CV-00117`.
3. Rephrase `claims that` → `alleges that` in *Allegations*.

The harness:

1. Draft **v1** (no patterns).
2. Submit the simulated edit set through the real `/edits` endpoint.
3. Draft **v2** (patterns active).
4. Compute:
   - **edit_distance_v1_to_edited** — how much work the operator
     originally had to do.
   - **edit_distance_v2_to_edited** — how much work would remain on the
     next draft. Lower = pattern learning is working.
   - **banned_phrase_count** in v1 vs v2.
   - **required_header_v1 / required_header_v2** — did v2 acquire the
     operator's required header without further editing?

### 5. Summary

The JSON report has a top-level `summary` object with:

- `edit_distance_reduction` — character-level reduction between v1 and v2.
- `banned_phrase_reduction` — count reduction.
- `header_acquired` — boolean.

---

## Reading the report

A successful run in mock-LLM mode produces a report shaped like:

```json
{
  "ingestion": [
    {"file": "complaint_clean.pdf", "pages": ..., "chunks": ..., "fields": {...}},
    ...
  ],
  "retrieval": {
    "per_question": [...],
    "mean_recall@1": 0.4,
    "mean_recall@5": 0.8,
    "mean_soft_recall@5": 0.92,
    "mean_mrr": 0.55
  },
  "edit_loop": {
    "v1_stats": {"total_sentences": ..., "supported_ratio": ...},
    "v2_stats": {...},
    "edit_distance_v1_to_edited": 850,
    "edit_distance_v2_to_edited": 320,
    "banned_v1": 4,
    "banned_v2": 0,
    "required_header_v1": false,
    "required_header_v2": true
  },
  "summary": {
    "edit_distance_reduction": 530,
    "banned_phrase_reduction": 4,
    "header_acquired": true
  }
}
```

Absolute numbers vary slightly run-to-run because retrieval is
deterministic but OCR (and therefore the extracted text) carries
small non-determinism. The directional signal — v2 closer to the
operator's edited form than v1, fewer banned phrases, header present —
is the property we are measuring.

---

## Known limitations

- Token-set retrieval scoring is term-presence, not paraphrase. A
  retrieved chunk that paraphrases the answer correctly but doesn't
  contain the exact term will score 0. We could add an embedding-based
  soft-recall, but for these gold terms exact match is the honest test.
- The simulated operator is canonical; a real operator would generate
  patterns with more variance. Pattern extraction quality on
  open-ended edits depends on the LLM (Claude Haiku tested; better
  with Sonnet).
- We do not currently eval cross-case generalization (patterns learned
  on one case applied to a different case). The pipeline supports it
  — adding a second mock case to the eval is a straightforward
  follow-up.
