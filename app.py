import os
import re
import time
from datetime import datetime, timezone

import pandas as pd
import psycopg
import streamlit as st

# On Streamlit Community Cloud, keys come from the app's secrets, not a .env file. Copy them into
# the environment before importing the modules that read it. Locally there are no secrets; .env is used.
try:
    for key in ("DATABASE_URL", "GROQ_API_KEY"):
        if key in st.secrets:
            os.environ.setdefault(key, st.secrets[key])
except Exception:
    pass

from answer import answer_stream, voice  # noqa: E402  (must come after the environment is set)

st.set_page_config(page_title="Murmur", page_icon=":material/graphic_eq:", layout="centered")

SOURCE_LABELS = {"techcrunch": "TechCrunch", "theverge": "The Verge", "hackernews": "Hacker News",
                 "lobsters": "Lobsters", "bluesky": "Bluesky"}
EXAMPLES = [  # shown only if there is nothing trending to show
    "What are people saying about AI coding agents?",
    "What happened with Character.AI?",
    "Which open-weight AI models were released recently?",
]


# --- data ----------------------------------------------------------------------------------
@st.cache_data(ttl=600)
def corpus_stats():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        return conn.execute(
            "select count(distinct url), count(*), min(published_at)::date, max(published_at)::date from documents"
        ).fetchone()


@st.cache_data(ttl=600)
def freshness():
    # When the newest post was stored, and how many posts arrived in the last 24 hours
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        return conn.execute(
            "select max(ingested_at), count(distinct url) filter (where ingested_at > now() - interval '24 hours')"
            " from documents"
        ).fetchone()


@st.cache_data(ttl=600)
def trending(per_source=3):
    # The most-engaged recent posts: top Hacker News stories by points and top Bluesky posts by likes.
    # Engagement is stored in the text ("142 points, ..." / "641 likes, ..."), so it is read back from there.
    # Looks back 24 hours, or 3 days if the daily job has missed a run.
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        for hours in (24, 72):
            rows = conn.execute(
                "select source, url, title, content from documents where chunk_index = 0"
                " and source in ('hackernews', 'bluesky') and published_at > now() - make_interval(hours => %s)",
                (hours,),
            ).fetchall()
            if len(rows) >= 4:
                break
    items = []
    for source, url, title, content in rows:
        pattern = r"^(\d+) points" if source == "hackernews" else r"(\d+) likes, \d+ reposts"
        match = re.search(pattern, content)
        if not match:
            continue
        label = title
        if source == "bluesky":
            # Only Bluesky posts that share an article: the article's title makes a clear card, while a
            # bare post ("Best part of the hearing") makes no sense out of context
            link = re.search(r"Link: (.+?)\. ", content)
            if not link:
                continue
            label = link.group(1)
        items.append({"source": source, "url": url, "label": label, "engagement": int(match.group(1))})
    top = []
    for source in ("hackernews", "bluesky"):
        ranked = sorted((i for i in items if i["source"] == source), key=lambda i: -i["engagement"])
        top += ranked[:per_source]
    return top


# --- helpers -------------------------------------------------------------------------------
def ask(question):
    # Buttons call this; the question is answered on the rerun that follows the click
    st.session_state.pending = question


def short(text, n=90):
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def freshness_badge():
    try:
        last, new_posts = freshness()
    except Exception:
        return ":gray-badge[Could not check when the data was last updated]"
    hours = (datetime.now(timezone.utc) - last).total_seconds() / 3600
    ago = "less than an hour ago" if hours < 1 else f"{hours:.0f} h ago" if hours < 48 else f"{hours / 24:.0f} days ago"
    color = "green" if hours < 30 else "orange"  # orange: the daily job probably missed a run
    return f":{color}-badge[:material/update: Updated {ago}] :gray-badge[{new_posts} new posts in the last 24 h]"


def source_badges(source, voice_name):
    voice_color = "blue" if voice_name == "press" else "orange"
    return f":violet-badge[{SOURCE_LABELS.get(source, source)}] :{voice_color}-badge[{voice_name}]"


def render_trending():
    try:
        items = trending()
    except Exception:
        items = []
    if not items:
        st.markdown("##### Try a question")
        for i, example in enumerate(EXAMPLES):
            st.button(example, key=f"example-{i}", on_click=ask, args=(example,))
        return
    st.markdown("##### Trending today")
    st.caption("The most-discussed posts from the last day. Click one to ask about it.")
    cols = st.columns(2)
    for i, item in enumerate(items):
        unit = "points" if item["source"] == "hackernews" else "likes"
        with cols[i % 2].container(border=True):
            st.markdown(f":violet-badge[{SOURCE_LABELS[item['source']]}] :gray[{item['engagement']:,} {unit}]")
            st.markdown(f"**{short(item['label'])}**")
            st.button("Ask about this", key=f"trend-{i}", icon=":material/arrow_forward:", type="tertiary",
                      on_click=ask, args=(f'What is the story behind "{item["label"]}"?',))


def render_sources(hits, msg_index, show_pipeline, timings=None):
    with st.expander(f"Sources ({len(hits)})", icon=":material/library_books:"):
        for i, h in enumerate(hits, start=1):
            with st.container(border=True):
                date = h["published_at"].strftime("%b %d") if h["published_at"] else ""
                st.markdown(f"**[{i}] [{h['title']}]({h['url']})**")
                st.markdown(f"{source_badges(h['source'], voice(h))} :gray[{date}]")
                st.caption(short(h["content"], 240))
                st.button("Dig deeper", key=f"dig-{msg_index}-{i}", icon=":material/search:", type="tertiary",
                          on_click=ask, args=(f'What else is known about "{short(h["title"], 120)}"?',))
    if show_pipeline:
        with st.expander("Pipeline details", icon=":material/tune:"):
            if timings:
                st.write(f"Search {timings['search']:.2f} s, answer {timings['answer']:.1f} s")
            # score is cosine similarity in dense mode and a rank-fusion score in hybrid mode.
            # dense_rank / lexical_rank show which search found the chunk (blank = not found by it).
            st.dataframe(pd.DataFrame([{
                "#": i, "source": h["source"], "title": h["title"][:60], "score": round(h["score"], 4),
                "dense_rank": h.get("dense_rank"), "lexical_rank": h.get("lexical_rank"),
            } for i, h in enumerate(hits, start=1)]), hide_index=True)


# --- sidebar -------------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Search", ["hybrid", "dense"], help="Hybrid combines meaning search with word search.")
    k = st.slider("Sources per answer", 3, 8, 5)
    split = st.toggle("Press vs people", value=True,
                      help="Answer in two parts: what news outlets report, then how the community reacts.")
    show_pipeline = st.toggle("Show pipeline details")
    if st.session_state.get("history"):
        st.button("New conversation", icon=":material/refresh:", on_click=st.session_state.history.clear)
    st.divider()
    st.subheader("Library")
    try:
        posts, chunks, first, last = corpus_stats()
        left, right = st.columns(2)
        left.metric("Posts", f"{posts:,}")
        right.metric("Chunks", f"{chunks:,}")
        st.caption(f"{', '.join(SOURCE_LABELS.values())}, {first:%b %d} to {last:%b %d}.")
    except Exception:
        st.caption("Could not read corpus stats.")

# --- main ----------------------------------------------------------------------------------
st.title("Murmur")
st.markdown("What the tech world is saying, with sources.")
st.markdown(freshness_badge())

if "history" not in st.session_state:
    st.session_state.history = []

for index, message in enumerate(st.session_state.history):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("hits"):
            render_sources(message["hits"], index, show_pipeline, message.get("timings"))

question = st.chat_input("Ask about recent tech news") or st.session_state.pop("pending", None)
if not st.session_state.history and not question:
    render_trending()

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            t = time.perf_counter()
            with st.spinner("Searching..."):
                hits, pieces = answer_stream(question, k=k, mode=mode, split=split)
            search_s = time.perf_counter() - t
            t = time.perf_counter()
            text = st.write_stream(pieces)
            timings = {"search": search_s, "answer": time.perf_counter() - t}
            render_sources(hits, len(st.session_state.history), show_pipeline, timings)
            st.session_state.history.append(
                {"role": "assistant", "content": text, "hits": hits, "timings": timings})
        except Exception as e:
            # Groq's free tier allows only a few requests a minute (HTTP 429)
            if "429" in str(e) or "rate limit" in str(e).lower():
                st.error("The model is rate limited right now (free tier). Wait a minute and ask again.")
            else:
                st.error(f"Something went wrong: {type(e).__name__}")
