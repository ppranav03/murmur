# Eval results by phase

Each phase is scored with the same questions (`evals/eval_set.json`, 40 questions) by
`uv run python -m evals.run_eval --label <name> [--answers]`. Raw per-question results are in `evals/results/<name>.json`.
See `experiments/eval_metrics_explained.md` for what each metric means.

## Summary

| Phase | Label | hit@5 | recall@5 | recall@10 | MRR | Faithful | Retrieval p50 / p95 |
|---|---|---|---|---|---|---|---|
| 2. Dense search only | `dense` | 0.94 | 0.79 | 0.87 | 0.92 | 94% | 0.70 s / 0.86 s |
| 3. Hybrid search (untuned, RRF) | `hybrid-retrieval` | 0.91 | 0.77 | 0.90 | 0.92 | not run | 0.56 s / 0.63 s |
| 4. Reranking | | | | | | | |
| 5. Query rewriting | | | | | | | |

(hit@5, recall and MRR are over the 35 scored questions; the 5 off-topic questions are scored on refusals only.)

## Phase 2 baseline: dense search only

Run on 2026-11-30 against the corpus below. Files: `evals/results/dense.json` (with answers),
`evals/results/dense-retrieval.json` (retrieval only, p50 0.66 s / p95 0.72 s).

### Setup

| | |
|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5`, 384 dimensions, local |
| Search | pgvector cosine similarity (HNSW index), top 5 chunks sent to the model |
| Chunking | 250 words, 40 overlap |
| Answer model | Groq `openai/gpt-oss-120b`, temperature 0, default reasoning effort |
| Judge | the same model, structured output (`declines`, `faithful`, `unsupported`) |

### Corpus at the time

| Source | Posts | Chunks | Dates |
|---|---|---|---|
| Hacker News | 181 | 216 | Nov 25-30 |
| TechCrunch | 58 | 172 | Nov 25-30 |
| **Total** | **239** | **388** | table size 3.5 MB |

The corpus grows with every ingest, so scores from later runs are only comparable if the corpus size is noted.

### Retrieval quality

| Question type | n | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| overall | 35 | 0.94 | 0.79 | 0.87 | 0.92 |
| specific | 18 | 1.00 | 0.97 | 1.00 | 1.00 |
| topical | 14 | 0.93 | 0.63 | 0.75 | 0.93 |
| time-bound | 3 | 0.67 | 0.50 | 0.67 | 0.42 |

### Answer quality

| Metric | Result |
|---|---|
| Faithful answers (on-topic) | 94% (33 of 35) |
| Wrongly declined (on-topic) | 3% (1 of 35) |
| Correctly refused (off-topic) | 100% (5 of 5) |

Failures:
- `s07` (1Password): said "mid-November 2024"; the sources say 2026. A real hallucination.
- `t13` (Uber, Nuro, Waymo): said Waymo "has long dominated", which the sources don't state. A mild claim; the judge may be strict.
- `d01` (November 28 Anthropic): retrieval missed the article, so the model declined. The date is not used by dense search.
- `t14` (AI problems for ordinary people): retrieval missed it. A vague question with scattered answers.

### Latency

| Stage | p50 | p95 |
|---|---|---|
| Retrieval (embed the question + vector search) | 0.70 s | 0.86 s |
| Answer, full eval run | 11.65 s | 16.01 s |
| Answer, single call with a fresh rate-limit allowance | 1.0 - 1.6 s (3 samples) | |

The 11.65 s is **not** how long an answer takes. It is mostly time spent waiting on Groq's free-tier limit
(8,000 tokens per minute; each answer request is about 2,650 tokens, so about 3 requests a minute), because the eval
sends answer and judge requests back to back. Reasoning effort was not the cause: with default settings, single calls took 1.0 - 1.6 s.
Use the single-call figure for README claims, or re-measure it with more samples. To reduce the real cost, send fewer tokens per request.

### Ingestion

| Run | Posts | New | Chunks stored | Embedding | Total |
|---|---|---|---|---|---|
| First daily ingest | 50 | 50 | 103 | 14.2 s | 18.0 s |
| 5-day backfill (`dataload/backfill.py`) | 188 | 139 | 192 | 28.6 s | 29.7 s |
| Re-run of either (all already stored) | 50 - 188 | 0 | 0 | 0 s | 0.6 - 2.5 s |

Embedding runs locally on CPU: about 7 chunks a second in these runs, including model load for the first.

### Weaknesses that the next phases target

- Topical recall@5 is 0.63: the first hit is usually right but other relevant posts are missed (Phase 3 hybrid search, Phase 4 reranking).
- Time-bound questions miss because dates are ignored (Phase 5 query rewriting).
- One article can fill several of the 5 slots with its own chunks (Phase 4).
- Answers can add details that are not in the sources (s07).

## Phase 3: hybrid search

Run on 2026-12-01, same corpus as the baseline (239 posts, 388 chunks, nothing ingested in between), retrieval only (no answers yet).
File: `evals/results/hybrid-retrieval.json`. Method: `hybrid_search()` in `schema.sql`: 30 candidates from the vector search and 30 from a
Postgres full-text search (words OR-ed together, ranked with `ts_rank_cd`), merged by reciprocal rank fusion (k = 60).

| Question type | n | hit@5 (dense -> hybrid) | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| overall | 35 | 0.94 -> 0.91 | 0.79 -> 0.77 | 0.87 -> 0.90 | 0.92 -> 0.92 |
| specific | 18 | 1.00 -> 1.00 | 0.97 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 |
| topical | 14 | 0.93 -> 0.93 | 0.63 -> 0.61 | 0.75 -> 0.76 | 0.93 -> 0.93 |
| time-bound | 3 | 0.67 -> 0.33 | 0.50 -> 0.17 | 0.67 -> 1.00 | 0.42 -> 0.42 |

Retrieval latency: p50 0.70 s -> 0.56 s, p95 0.86 s -> 0.63 s (both include the question embedding; run-to-run noise is about this size).

**Result: no clear improvement.** Overall quality is about the same. Ten questions changed, some better and some worse:
- Better: `s05` (Bhopal) recall@5 0.50 -> 1.00, `t06` 0.67 -> 1.00, `t12` 0.80 -> 1.00, `d01` found at rank 8 where dense missed it, `t03` and `t07` improved at recall@10.
- Worse: `t05` 0.75 -> 0.50, `t07` and `t09` recall@5 down, `d02` dropped from rank 4 to rank 7.
- The time-bound drop (0.67 -> 0.33) is one question (`d02`) out of three, so it is not a meaningful trend.

Dense search was already strong on this corpus (specific questions are at 1.00), and 35 questions is too few to separate changes of this size
from noise. These numbers are for the first, untuned version.

Possible causes (not yet tested): Postgres full-text ranking does not give rarer words more weight, so common words like "AI",
"people" or "reported" can dominate the word search and pull in generic chunks; question filler words add noise; the two searches
are weighted equally.

Possible next steps, each a small change to the SQL function, checked against this eval: weight the word search lower,
change the number of candidates, search the word index with only the question's key terms, or ask for more chunks before
Phase 4 reranking (hybrid at 10 had the best recall@10 so far, which is what a reranker needs). Tuning on this small
set risks fitting it too closely, so a larger eval set would help first.

## Phase 4: reranking

_To fill in._

## Phase 5: query rewriting

_To fill in._
