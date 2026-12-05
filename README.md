# Murmur

Murmur collects what tech news sites and social platforms are saying, analyzes it with an LLM, and is being turned into a RAG app: store the posts in a vector database, then ask questions and get cited answers.

## Where it is now

Today Murmur takes one topic, asks each source what it is saying about it, and prints a structured analysis per source (sentiment, themes, notable posts).

- **Sources.** `sources/` holds one module per source with the same interface (`fetch_recent()`, `fetch_range()`, `run(topic)`), none needing a key:
  - News: TechCrunch and The Verge (RSS plus full-article extraction with trafilatura, shared in `sources/rss.py`)
  - Community: Hacker News (Algolia search plus top comments) and Lobsters (public JSON plus top comments)
  - Social: Bluesky (posts from a hand-picked list of tech accounts with at least 20 likes)
  - Reddit is planned but needs a registered Reddit API app, since it blocks logged-out access.
- **Analysis.** Each source sends its posts to Groq (`openai/gpt-oss-120b` through LangChain) and gets back a small structured result.
- **Orchestration.** `script.py` fans out all sources in parallel with LangGraph.
- **Reliability.** Fetches and model calls retry with backoff. A failing source returns `status: failed` instead of stopping the run.
- **Tracing.** OpenTelemetry spans for each run, source, collect and analyze step, with latency, written to `langgraph-logs/`.

Earlier results (TechCrunch only, 5 articles): local Ollama `llama3.1` took 4 min 32 s, Groq took 9.5 s. The tag `v2-digest` marks the code before the RAG pivot.

## Roadmap: RAG

Done:
1. Ingest posts into Supabase (pgvector), chunked and embedded locally with `bge-small`
2. Dense retrieval and cited answers, with an eval set (recall@k, MRR, faithfulness)
3. Hybrid search: Postgres full-text plus vectors, merged with reciprocal rank fusion
4. Reranking with a cross-encoder (built, off by default: no quality gain and about 20x slower)
6. Streamlit UI (`app.py`)

Next, in this order:
7. Daily ingestion with GitHub Actions, and more sources (Reddit, Bluesky, YouTube comments)
5. Query rewriting, including date filters from questions like "this week"
8. Multi-agent actions on answers (drafts, briefings, comparisons)
9. Metrics and results for every phase

Results for each phase are in [evals/RESULTS.md](evals/RESULTS.md).

## Parked

The earlier multi-user digest idea (signup, email, static site) and the Telegram sender (`telegram_sender.py`) and Kokoro audio (`audio_generator.py`) are not part of the current work.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your-groq-key
```

Get a key from the [Groq console](https://console.groq.com/keys).

## Usage

Ask questions in the web app (needs `DATABASE_URL` and `GROQ_API_KEY` in `.env`):

```bash
uv run streamlit run app.py
```

Other entry points:

```bash
uv run python ingest.py                          # fetch and store today's posts
uv run python -m dataload.backfill --days 5      # load recent history
uv run python answer.py "your question"          # answer from the command line
uv run python -m evals.run_eval --label test --mode hybrid   # score retrieval on the eval set
```

The old topic-digest report:

```bash
./run.sh
```

or directly:

```bash
uv run python script.py
```

Change the topic with `TOPIC` at the top of [script.py](script.py).

## Project layout

- [script.py](script.py): runs all sources for a topic and prints the report
- [sources/](sources): one module per source, plus shared retry, tracing and result handling in `base.py`
- [llm.py](llm.py): Groq model setup and `analyze_posts()`
- [tracing.py](tracing.py): OpenTelemetry setup and the shared `tracer`
- [run.sh](run.sh): runs the pipeline with `uv run`

Dependencies are managed by uv (`pyproject.toml`, `uv.lock`).
