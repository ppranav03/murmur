# Eval results by phase

Each phase is scored with the same questions (`evals/eval_set.json`, 40 questions) by
`uv run python -m evals.run_eval --label <name> [--answers]`. Raw per-question results are in `evals/results/<name>.json`.
See `personal-notes/eval_metrics_explained.md` for what each metric means.

## Summary

| Phase | Label | hit@5 | recall@5 | recall@10 | MRR | Faithful | Retrieval p50 / p95 |
|---|---|---|---|---|---|---|---|
| 2. Dense search only | `dense` | 0.94 | 0.79 | 0.87 | 0.92 | 94% | 0.70 s / 0.86 s |
| 3. Hybrid search (untuned, RRF) | `hybrid-retrieval` | 0.91 | 0.77 | 0.90 | 0.92 | not run | 0.56 s / 0.63 s |
| 4. Reranking, `bge-reranker-base` on 30 hybrid candidates | `p4-hybrid-rerank` | 0.86 | 0.74 | 0.84 | 0.82 | not run | 13.01 s / 14.42 s |
| 5. Query rewriting | | | | | | | |

(hit@5, recall and MRR are over the 35 scored questions; the 5 off-topic questions are scored on refusals only.)

The corpus grew between phases (Phases 2 and 3: 239 posts / 388 chunks; Phase 4: 289 posts / 489 chunks), so rows from different corpora
are not directly comparable. Each phase's section has a like-for-like table for its own corpus.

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

Run on 2026-12-01 against a larger corpus than Phases 2 and 3: **289 posts, 489 chunks** (Hacker News 211 / 254, TechCrunch 78 / 235; Nov 25 - Dec 1).
Because the corpus changed, dense and hybrid were re-run on it so all four rows below are like for like. Retrieval only (no answers).
Files: `evals/results/p4-*.json`. Method: fetch 30 candidates (dense, or hybrid), score each chunk together with the question using the
`BAAI/bge-reranker-base` cross-encoder (title + chunk text, CPU), keep the top 10 for scoring (top 5 for answers).

| Variant | hit@5 | recall@5 | recall@10 | MRR | Retrieval p50 | p95 |
|---|---|---|---|---|---|---|
| dense (`p4-dense`) | 0.91 | 0.76 | 0.84 | 0.92 | 0.55 s | 0.59 s |
| hybrid (`p4-hybrid`) | 0.91 | 0.76 | 0.87 | 0.91 | 0.57 s | 0.62 s |
| dense + rerank (`p4-dense-rerank`) | 0.86 | 0.75 | 0.83 | 0.82 | 11.30 s | 12.90 s |
| hybrid + rerank (`p4-hybrid-rerank`) | 0.86 | 0.74 | 0.84 | 0.82 | 13.01 s | 14.42 s |

By question type (hit@5 / recall@5 / MRR):

| Variant | specific (18) | topical (14) | time-bound (3) |
|---|---|---|---|
| dense | 1.00 / 0.97 / 1.00 | 0.93 / 0.61 / 0.93 | 0.33 / 0.17 / 0.37 |
| hybrid | 1.00 / 1.00 / 1.00 | 0.93 / 0.58 / 0.89 | 0.33 / 0.17 / 0.41 |
| dense + rerank | 1.00 / 0.97 / 0.97 | 0.86 / 0.63 / 0.80 | 0.00 / 0.00 / 0.06 |
| hybrid + rerank | 1.00 / 0.97 / 0.97 | 0.86 / 0.59 / 0.79 | 0.00 / 0.00 / 0.09 |

**Result: reranking did not help on this eval, and it made retrieval about 20 times slower.**
- Quality: hit@5 fell from 0.91 to 0.86 and MRR from 0.92 to 0.82, so the first correct chunk now sits lower. Recall barely moved.
- Latency: retrieval went from about 0.55 s to 11 - 13 s per question, because the cross-encoder scores 30 chunk pairs on CPU.
- Mixed per question (hybrid + rerank vs dense): better on `s05` (recall@5 0.50 -> 1.00), `t03` (0.20 -> 0.60) and `t06` (0.67 -> 1.00);
  worse on `s09` (1.00 -> 0.50), `t02` (0.67 -> 0.33), `t04` (0.50 -> 0.00, first hit at rank 6), `t12` and `d03`.
- Time-bound questions drop to 0.00 hit@5, but there are only 3 of them (and the reranker does not see dates).

Caveats:
- The expected posts were chosen from titles. A reranker may be surfacing chunks that really answer a question but are not on its list
  (for example `t03` improved), which would make it look worse than it is. A larger, better-labelled eval set would settle this.
- 35 questions cannot separate small differences; the 0.05 drop in hit@5 is about two questions.
- Reranking was not tuned: one model, 30 candidates, chunk text cut only by the model's own limit.

Untried options (each a small change): a smaller, faster reranker (for example a MiniLM cross-encoder, about 10x fewer parameters),
fewer candidates (15), shorter input per chunk (cap the token length), and removing duplicate chunks from the same article before reranking.
For the current corpus size and these questions, dense or hybrid search alone is the better trade-off.

## Eval set v2 (95 questions)

All results above (Phases 2 - 4) used **eval set v1**: 40 questions, kept as `evals/eval_set_v1.json`. On 2026-12-01 the set was expanded to
**95 questions** (`evals/eval_set.json`), because 35 scored questions were too few to tell dense, hybrid and reranking apart.
v1 and v2 results are not comparable; use v2 for anything from here on.

| Type | Count | What it tests |
|---|---|---|
| specific | 34 | one fact from one article |
| topical | 27 | a subject spread over several posts (expected lists of 2 - 8 posts, completed by full-text search of the corpus) |
| keyword | 8 | an exact name or number ("What is Ergo?"), where word search should help |
| paraphrase | 8 | different wording from the source ("Which scooter company withdrew from many cities?"), where meaning search should help |
| time | 10 | the question names a date |
| off-topic | 8 | not in the data; scored on refusing |

Changes from v1: the original 40 questions are kept, with fuller expected lists where newer posts also answer them (`t03`, `t04`, `t07`, `t09`);
`run_eval.py` now checks that every expected URL fragment matches a stored post and warns if not (none did).

### Baseline on v2 (retrieval only, corpus 289 posts / 489 chunks)

Files: `evals/results/v2-dense.json`, `evals/results/v2-hybrid.json`. 87 scored questions.

| Type | n | dense hit@5 / recall@5 / MRR | hybrid hit@5 / recall@5 / MRR |
|---|---|---|---|
| overall | 87 | 0.93 / 0.80 / 0.90 | 0.94 / 0.81 / 0.91 |
| specific | 34 | 1.00 / 0.99 / 1.00 | 1.00 / 1.00 / 1.00 |
| topical | 27 | 0.96 / 0.59 / 0.93 | 0.96 / 0.58 / 0.92 |
| keyword | 8 | 0.88 / 0.84 / 0.88 | 0.88 / 0.84 / 0.88 |
| paraphrase | 8 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| time | 10 | 0.60 / 0.50 / 0.41 | 0.70 / 0.57 / 0.52 |

Retrieval latency: dense p50 0.55 s / p95 0.59 s, hybrid p50 0.56 s / p95 0.59 s. Recall@10 overall: dense 0.86, hybrid 0.87.
Reranking has not been re-run on v2 (about 12 s per question, so roughly 17 minutes per variant).

What the larger set shows:
- **Dense and hybrid are still tied overall**, now on 87 questions instead of 35. Hybrid is slightly ahead on time-bound questions (hit@5 0.70 vs 0.60), which is
  3 more questions' worth of luck at most.
- **Specific and paraphrase questions are essentially solved by plain dense search** (1.00). There is little headroom there.
- **Topical recall is the weak spot** (0.57), and the **time-bound questions** (0.60) because dates are not used (Phase 5).
- **Keyword questions did not favour hybrid**, against expectation. The one miss, `k04` ("What is Mythos used for?"), is missed by both. Diagnosis:
  the question's stemmed word "use" matches 218 of the 489 chunks while "mythos" matches only 2. Postgres's ranking does not weigh rare words more
  than common ones, so chunks full of "use" outrank the one chunk about Mythos in the word search (it came 17th), and reciprocal rank fusion then
  buries it at rank 32. This supports the earlier guess that common words dominate the word search.
- **Metric fix:** many topical questions list 5 - 8 expected posts, but recall@5 only sees 5 chunks, so recall is now divided by min(expected, k) instead
  of the number expected. The effect was small (topical recall@5 0.57 -> 0.59 dense, 0.57 -> 0.58 hybrid; recall@10 unchanged), so topical recall is low
  mostly because relevant posts are not retrieved, not because of the cap. The tables in this section use the new definition; the old-definition
  files are kept as `v2-dense-oldrecall.json` and `v2-hybrid-oldrecall.json`.

### Word-search fix: ignore very common words (`max_df`)

Following the `k04` diagnosis, `hybrid_search()` now drops any question word found in more than `max_df` of all chunks before the word search
(falling back to all words if none are rare enough). `max_df = 1.0` is the original behaviour. Retrieval only, 87 questions, same corpus
(289 posts / 489 chunks). Files: `evals/results/v2-hybrid-df<value>.json`.

| max_df | hit@5 | recall@5 | recall@10 | MRR | keyword hit@5 | paraphrase hit@5 | topical recall@5 |
|---|---|---|---|---|---|---|---|
| dense only (reference) | 0.93 | 0.80 | 0.86 | 0.90 | 0.88 | 1.00 | 0.59 |
| 1.0 (original hybrid; matches the earlier run exactly) | 0.94 | 0.81 | 0.87 | 0.91 | 0.88 | 1.00 | 0.58 |
| 0.05 | 0.93 | 0.81 | 0.85 | 0.87 | 1.00 | 0.88 | 0.62 |
| 0.1 | 0.94 | 0.83 | 0.88 | 0.90 | 1.00 | 0.88 | 0.63 |
| **0.2 (chosen)** | **0.95** | **0.83** | **0.89** | **0.92** | 1.00 | 1.00 | 0.62 |

Retrieval latency is unchanged at about 0.57 s p50 / 0.63 s p95.

**Result: a small but consistent improvement at `max_df = 0.2`.** Against the original hybrid (1.0), recall@5 is better on 6 questions and worse on none:
- `k04` ("What is Mythos used for?"), the question that motivated the change: missed -> found at rank 2 (recall@5 0.00 -> 1.00).
- Five topical questions improve: `t05` 0.50 -> 0.75, `t09` 0.20 -> 0.40, `t16` 0.25 -> 0.50, `t25` 0.20 -> 0.40, `t27` 0.20 -> 0.40.
- Hybrid is now clearly ahead of dense on keyword questions (hit@5 1.00 vs 0.88) and slightly ahead overall (0.95 / 0.83 / 0.89 / 0.92 vs 0.93 / 0.80 / 0.86 / 0.90).

Why 0.2 and not tighter: at 0.1 and 0.05 the filter also drops useful words that are merely fairly common (for example "agent" at 10.4% of chunks and
"code" at 10.6%), leaving too little to search on. Paraphrase questions fall to 0.88 and, at 0.05, time-bound and MRR also fall.

Caveats: the gain is about 2 points on recall, and 6 of 87 questions changed, so it is real but modest. `k04` is the question the change was designed for, but the five
topical gains are independent of it. Four threshold values were tried and the best was kept, so some optimism is possible; there were no regressions
at the chosen value. Still missed at 0.2: `t14` (a vague question), and three time-bound questions (`d01`, `d02`, `d09`), which need date handling (Phase 5).

## Summary on eval set v2 (87 scored questions, corpus 289 posts / 489 chunks)

| Method | hit@5 | recall@5 | recall@10 | MRR | Retrieval p50 / p95 |
|---|---|---|---|---|---|
| Dense | 0.93 | 0.80 | 0.86 | 0.90 | 0.55 s / 0.59 s |
| Hybrid, all words (original) | 0.94 | 0.81 | 0.87 | 0.91 | 0.56 s / 0.70 s |
| **Hybrid, common words ignored (`max_df` 0.2)** | **0.95** | **0.83** | **0.89** | **0.92** | 0.58 s / 0.63 s |
| _Change, original hybrid -> `max_df` 0.2_ | _+1.2%_ | _+3.0%_ | _+2.4%_ | _+1.3%_ | _+3.8% / -10.6% (noise)_ |
| Dense + rerank (v1 set only; not yet run on v2) | | | | | about 11 s |

**`max_df` 0.2 is the current default** (`retrieve()` and the app use hybrid search with it). Percent changes are computed from the unrounded scores in
`v2-hybrid-df1.0.json` and `v2-hybrid-df0.2.json`, so they can differ slightly from the rounded table values. The latency change is noise, not an effect:
two runs of the identical original hybrid search (`v2-hybrid` and `v2-hybrid-df1.0`) measured p50 0.58 s vs 0.56 s and p95 0.76 s vs 0.70 s.

## Phase 7: more sources (corpus v3)

On 2026-12-05 three sources were added (Bluesky on 2026-12-03, The Verge and Lobsters on 2026-12-05), and a 5-day backfill was run.
Same eval set (v2, 87 scored questions), same method (hybrid, `max_df` 0.2), retrieval only. File: `evals/results/v3-corpus-hybrid.json`.

| Source | Posts | Chunks | Share of chunks |
|---|---|---|---|
| Bluesky | 561 | 561 | 32% |
| TechCrunch | 177 | 518 | 30% |
| Hacker News | 399 | 485 | 28% |
| The Verge | 10 | 96 | 6% |
| Lobsters | 72 | 87 | 5% |
| **Total** | **1,219** | **1,747** | table size 12 MB |

| Corpus | hit@5 | recall@5 | recall@10 | MRR | topical recall@5 | Retrieval p50 / p95 |
|---|---|---|---|---|---|---|
| v2: 289 posts, TechCrunch + HN | 0.95 | 0.83 | 0.89 | 0.92 | 0.62 | 0.58 s / 0.63 s |
| v3: 1,219 posts, 5 sources | 0.93 | 0.76 | 0.81 | 0.82 | 0.49 | 0.86 s / 0.96 s |

Recall@5 fell on 16 questions and rose on none. Looking at what took the top 5 slots on those 16 questions (80 slots: 30 expected posts,
17 Bluesky, 22 TechCrunch, 8 HN, 2 Lobsters, 1 Verge), most of the drop is not worse search:
- **Relevant but unlabelled posts.** The expected lists were written for the old corpus, so new posts on the same story count as misses:
  WIRED and Nathan Lambert on Ergo (`k02`), The Verge on Allstate (`p02`), Lobsters on Lean (`t12`), 404 Media on ICE (`t11`), and new funding
  rounds such as Baseten and Cognition (`t24`).
- **The same article fills several slots.** `k02`, `p02` and `t25` each return three chunks of one TechCrunch article, which leaves fewer slots for other posts.
- **Real misses:** `s05` ("Who was found dead in Bhopal?") lost a slot to short Bluesky posts containing "found"; `d08` (a date question) needs Phase 5 date handling.
- **Latency rose** from 0.58 s to 0.86 s p50, as the word-search step counts how many chunks contain each question word, which grows with the table.

So these numbers understate quality on the new corpus. To measure it properly: return at most one chunk per post, then refresh the
expected lists for the larger corpus.

## Phase 5: query rewriting and date filters

Run on 2026-12-07. Retrieval only, hybrid with `max_df` 0.2, 87 scored questions. `query.py` asks the model (Groq `gpt-oss-120b`) for a short
keyword search and a date range; `hybrid_search()` and the dense query now take an optional `since` / `until`. Retrieval latency includes the
model call.

**First try: rewrite every question** (`p5-baseline.json` vs `p5-rewrite.json`, run back to back, 1,219+ posts):

| | hit@5 | recall@5 | recall@10 | MRR | time hit@5 / MRR | topical hit@5 / MRR | Retrieval p50 / p95 |
|---|---|---|---|---|---|---|---|
| No rewrite | 0.93 | 0.76 | 0.81 | 0.81 | 0.60 / 0.37 | 0.93 / 0.75 | 0.83 s / 0.97 s |
| Rewrite search text + date range | 0.95 | 0.81 | 0.85 | 0.86 | 1.00 / 0.90 | 0.85 / 0.69 | 3.28 s / 4.05 s |

The gain came from the date range: every time question got the right day (`"November 28"` -> 2026-11-28). The rewritten search text hurt
topical questions by dropping words they needed (`t09` and `t26` lost their hit; "What is going on with Nvidia's CEO?" became "Nvidia CEO"),
and the model call added about 2.4 s to every question.

**Final: dates only, and only when the question mentions a time** (`p5-baseline-2.json` vs `p5-dates.json`, run back to back, corpus
1,395 posts / 1,989 chunks). A regex (`mentions_time`: month and weekday names, "yesterday", "last week", "3 days ago", 11/28) decides
whether to call the model at all. It matched the 10 time questions and one off-topic question ("this year"), and nothing else. The question is
always searched as typed; the model's date range only limits which posts are searched.

| | hit@5 | recall@5 | recall@10 | MRR | Retrieval p50 / p95 |
|---|---|---|---|---|---|
| No date planning | 0.93 | 0.75 | 0.80 | 0.79 | 0.87 s / 1.06 s |
| **Date planning (current default)** | **0.98** | **0.80** | **0.85** | **0.86** | 0.85 s / 1.61 s |
| _Change_ | _+4.9%_ | _+5.8%_ | _+5.7%_ | _+8.5%_ | _p50 noise; p95 +0.55 s (the model call on time questions)_ |

| Type (n) | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| time (10), before -> after | 0.60 -> 1.00 | 0.47 -> 0.85 | 0.57 -> 0.97 | 0.37 -> 0.95 |
| specific, topical, keyword, paraphrase (77) | unchanged | unchanged | unchanged | unchanged |

Percent changes are computed from the unrounded scores in the two files. Other types are identical because they never reach the model.

**Caching (app only).** `streamlit_app.py` caches the date plan and the search results with Streamlit's `st.cache_data` (in memory, shared by all
visitors, 24 h expiry). The key includes the newest `ingested_at`, so the cache resets after each daily ingest, and today's date, so
"last week" is recomputed daily. Measured with AppTest: a repeated question's search took 2.03 s -> 0.05 s, and a repeated date question
1.63 s -> 0.05 s (the plan call is skipped too). The answer itself is not cached. The eval does not use the cache.

## Phase 8: briefing agent

"Brief me on X" runs a LangGraph agent (`briefing.py`): a **planner** (1 model call) splits the topic into 3-4 sub-questions,
one **researcher** per sub-question searches in parallel (hybrid search, 20 chunks deduped to the top 5 posts, no model call), and a
**writer** (1 model call) turns up to 12 numbered sources into a sectioned, cited Markdown briefing. Eval: `evals/run_briefing_eval.py`
on the 10 topics in `evals/briefing_topics.json`, judged by the same faithfulness judge as the answer eval.

**v1** (`p8-briefing.json`, 10 topics): all 10 finished, 9.1 sources per briefing (people share 0.18), 72% of sources cited, 94% of
sections cited, 0 bad citations, 2.1 model calls per briefing. Faithful only **0.50**, with 1.1 unsupported claims per briefing. Every
flagged claim was speculation ("could face penalties", "likely to keep services offline") coming from a "what comes next" sub-question.
Latency p50 26.7 s was inflated by Groq's tokens-per-minute throttling: the writer took 2.3 s on the first topic and about 25 s after
that, because the writer and the judge each send the long context.

**Fix:** the planner now asks what has been *announced or planned*, and the writer may not predict; anything uncertain goes under
Open questions, written as a question. The eval pause went from 10 s to 45 s so timings reflect a single user.

**v2** (`p8-briefing-v2.json`) hit Groq's free-tier **daily** token limit (200k tokens per day) after 5 topics, so b06-b10 failed with
429 errors. The table compares the same 5 topics (b01-b05) in both runs:

| b01-b05 | faithful | unsupported per briefing | total p50 | writer p50 |
|---|---|---|---|---|
| v1 | 3/5 | 1.0 | 29.9 s | 28.0 s |
| **v2 (stricter prompt)** | **3/5** | **0.4** | **7.4 s** | **3.0 s** |
| _Change_ | _same_ | _-60%_ | _-75%_ | _-89%_ |

The two remaining flags are milder than v1's: "aims to deliver petascale AI compute" and "plans to expand the suite", which overstate a
source rather than predict. The latency drop is from the longer pause, not the prompt. Research takes about 1.0 s and planning about
1.0 s; with no throttling a briefing takes 5-7 s. Topics b06-b10 still need a rerun once the daily quota resets.

Cost note: one briefing is about 6k tokens for the writer plus the same again for the judge, so the free tier allows roughly 15 judged
briefings a day, or about 30 unjudged ones in the app.

## Trends web

A "Trends web" view in the app draws recent posts as a spider web (`trends.py`, `streamlit_app.py`). Each post is a dot sized by
points or likes. A line joins two posts when their embeddings have cosine similarity of at least `MIN_SIM`, and clusters of joined posts
are labelled with their most-engaged title. No model call is made, so it costs no Groq tokens.

**Choosing the line threshold.** Compared on the real corpus (120 posts from the last 72 hours):

| MIN_SIM | lines | clusters with 3+ posts | reading |
|---|---|---|---|
| 0.65 | 247 | 9 | many weak links, clusters merge |
| **0.70** | **165** | **8** | **clusters read as real stories (chosen)** |
| 0.75 | 65 | 9 | tight, some clusters split |
| 0.80 | 29 | 6 | mostly single pairs |

**Window.** The last 24 hours had only 18 posts on the first run, too few for a useful web, so the 24-hour window falls back to 72 hours
below 30 posts. The window selector offers 24 h, 3 days and 7 days (capped at 120 dots, most-engaged first).

**Speed.** `uv run python trends.py` on the 72-hour window: loading the posts took about 0.9 s and building the web about 0.03 s (120 posts,
165 lines). In AppTest the Trends view took 1.2 s on the first run and 0.06 s from `st.cache_data` (cached per window and ingest time).
Clicking a dot (point selection) is not covered by AppTest and was not checked in a browser at the time of writing.

**Showing every source.** The first version kept the 120 most-engaged posts overall. Only Hacker News and Bluesky have a points or likes
number, so the cap dropped all the news posts: the web showed two sources. It now keeps the top 30 posts of each source, and Lobsters
(points) is read too. Measured on the same corpus:

| Window | Before: sources shown | After: sources shown (dots) | Clusters (3+ posts) with 2+ sources |
|---|---|---|---|
| 24 h | Bluesky 66, Hacker News 54 (2) | all five: Bluesky 30, Hacker News 30, Lobsters 12, The Verge 10, TechCrunch 23 (105) | 5 of 8 -> 9 of 10 |
| 72 h | same as 24 h | same as 24 h | 5 of 8 -> 9 of 10 |
| 7 days | Bluesky 31, Hacker News 89 (120) | all five, capped at 30 each (140) | not measured |

Build time after the change: 0.03-0.05 s. Loading the posts: about 1.1 s (was 0.9 s).
