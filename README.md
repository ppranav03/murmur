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
6. Streamlit UI (`streamlit_app.py`)
7. Daily ingestion with GitHub Actions, and more sources (Bluesky, The Verge, Lobsters; Reddit deferred)
5. Date-range search for questions that mention a time ("last week", "Dec 1"), and caching of searches in the app
8. Briefing agent: "Brief me on X" (see below)
10. Trends web: recent posts drawn as a spider web of clusters (`trends.py`, its own page in the app)

Next:
- A grader loop in the briefing agent (re-search sub-questions with weak sources), which would make it agentic RAG
- 9. Metrics and results for every phase

## Briefing agent

"Brief me on X", typed in the app or clicked under an answer, produces a sectioned briefing with numbered citations.
It is a multi-step RAG agent built with LangGraph in [briefing.py](briefing.py):

```
planner -> researcher x 3-4 (in parallel) -> writer
```

1. **Planner** (1 model call): splits the topic into 3-4 sub-questions and picks a date range if the topic mentions a time.
2. **Researchers** (no model call): one per sub-question, run in parallel with hybrid search, each keeping the top 5 distinct posts.
3. **Writer** (1 model call, streamed): merges up to 12 sources and writes a title, summary, one section per sub-question,
   "Press vs people" and "Open questions", citing [n] after every claim.

The graph's steps are fixed. The model plans the searches, but it doesn't judge the results or decide to search again.
So this is a plan-and-execute (orchestrator-workers) workflow rather than fully agentic RAG.
On 5 eval topics, a briefing takes 5-7 s without throttling, makes 2 model calls, and has no citations to missing sources.
A stricter no-speculation prompt cut unsupported claims per briefing from 1.0 to 0.4. Details are in [evals/RESULTS.md](evals/RESULTS.md).

Results for each phase are in [evals/RESULTS.md](evals/RESULTS.md).

## Parked

The earlier multi-user digest idea (signup, email, static site) and the Telegram sender (`deprecated/telegram_sender.py`) and Kokoro audio (`deprecated/audio_generator.py`) are not part of the current work and live in `deprecated/`.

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
uv run streamlit run streamlit_app.py
```

Other entry points:

```bash
uv run python ingest.py                          # fetch and store today's posts
uv run python -m dataload.backfill --days 5      # load recent history
uv run python answer.py "your question"          # answer from the command line
uv run python briefing.py "Nvidia's CEO"         # make a briefing from the command line
uv run python -m evals.run_eval --label test --mode hybrid   # score retrieval on the eval set
uv run python -m evals.run_briefing_eval --pause 45          # score briefings (uses about 12k Groq tokens per topic)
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

- [streamlit_app.py](streamlit_app.py): the Streamlit entry point; sets up the top navigation (Chat, Trends web)
- [chat.py](chat.py): the chat page (answers, briefings, trending, caching)
- [trends_page.py](trends_page.py): the Trends web page (wide, zoomable chart of recent posts)
- [retrieve.py](retrieve.py), [query.py](query.py), [answer.py](answer.py): search, date-range planning, cited answers
- [briefing.py](briefing.py): the LangGraph briefing agent
- [trends.py](trends.py): the trends web (posts as dots, links between related posts, clusters named by their top post)
- [evals/](evals): eval sets, eval scripts and [RESULTS.md](evals/RESULTS.md)
- [script.py](script.py): runs all sources for a topic and prints the report
- [sources/](sources): one module per source, plus shared retry, tracing and result handling in `base.py`
- [llm.py](llm.py): Groq model setup and `analyze_posts()`
- [tracing.py](tracing.py): OpenTelemetry setup and the shared `tracer`
- [run.sh](run.sh): runs the pipeline with `uv run`

Dependencies are managed by uv (`pyproject.toml`, `uv.lock`).
