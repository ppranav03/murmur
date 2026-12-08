import os
import re
import time
from datetime import date, datetime, timezone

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
from query import SearchPlan, search_plan  # noqa: E402
from retrieve import retrieve  # noqa: E402

st.set_page_config(page_title="Murmur", page_icon=":material/graphic_eq:", layout="centered")

SOURCE_LABELS = {"techcrunch": "TechCrunch", "theverge": "The Verge", "hackernews": "Hacker News",
                 "lobsters": "Lobsters", "bluesky": "Bluesky"}
# Material icons (built into Streamlit) for each source, each voice and each chat role
SOURCE_ICONS = {"techcrunch": ":material/newspaper:", "theverge": ":material/article:",
                "hackernews": ":material/forum:", "lobsters": ":material/hub:", "bluesky": ":material/cloud:"}
VOICE_ICONS = {"press": ":material/campaign:", "people": ":material/groups:"}
AVATARS = {"user": ":material/person:", "assistant": ":material/graphic_eq:"}
# One-click starting points: (button label, icon, question)
TOPICS = [
    ("AI", ":material/smart_toy:", "What are the biggest AI stories right now?"),
    ("Security", ":material/shield_lock:", "What security breaches or vulnerabilities were reported recently?"),
    ("Startups", ":material/rocket_launch:", "Which startups raised money recently?"),
    ("Gadgets", ":material/devices:", "What new gadgets or devices were announced recently?"),
]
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
def posts_per_source():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        return dict(conn.execute("select source, count(distinct url) from documents group by source").fetchall())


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


# --- search cache ----------------------------------------------------------------------------
# Streamlit keeps these results in memory, keyed by the function's arguments, and shares them with
# every visitor. Topic buttons, trending cards and "Dig deeper" send the same question text again and
# again, so repeats skip the model's date planning (~2.4 s) and the search (~0.8 s).
@st.cache_data(ttl=86400, max_entries=500, show_spinner=False)
def cached_plan(question, today):
    # today is part of the key, so "last week" is worked out again each day
    return search_plan(question)


@st.cache_data(ttl=86400, max_entries=500, show_spinner=False)
def cached_hits(question, k, mode, start, end, data_version):
    # data_version (when the newest post was stored) is part of the key, so after each daily ingest
    # the cache misses and the new posts are searched. This body only runs on a miss.
    st.session_state.search_ran = True
    plan = SearchPlan(search=question, start=start, end=end) if start else None
    return retrieve(question, k, mode, plan=plan)


def data_version():
    try:
        return freshness()[0]
    except Exception:
        return None


# --- helpers -------------------------------------------------------------------------------
def ask(question):
    # Buttons call this; the question is answered on the rerun that follows the click
    st.session_state.pending = question


def short(text, n=90):
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def greeting():
    hour = datetime.now().hour
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"


def freshness_badge():
    try:
        last, new_posts = freshness()
    except Exception:
        return ":gray-badge[Could not check when the data was last updated]"
    hours = (datetime.now(timezone.utc) - last).total_seconds() / 3600
    ago = "less than an hour ago" if hours < 1 else f"{hours:.0f} h ago" if hours < 48 else f"{hours / 24:.0f} days ago"
    color = "green" if hours < 30 else "orange"  # orange: the daily job probably missed a run
    return f":{color}-badge[:material/update: Updated {ago}] :gray-badge[{new_posts} new posts in the last 24 h]"


def source_badge(source):
    return f":violet-badge[{SOURCE_ICONS.get(source, ':material/link:')} {SOURCE_LABELS.get(source, source)}]"


def source_badges(source, voice_name):
    voice_color = "blue" if voice_name == "press" else "orange"
    return f"{source_badge(source)} :{voice_color}-badge[{VOICE_ICONS[voice_name]} {voice_name}]"


def render_welcome():
    st.markdown(f"#### {greeting()}! What would you like to know?")
    st.caption(":material/travel_explore: Searches recent posts from five sources  ·  "
               ":material/format_quote: Answers with numbered citations  ·  "
               ":material/balance: Shows what the press reports and how people react")
    cols = st.columns(len(TOPICS))
    for col, (label, icon, question) in zip(cols, TOPICS):
        col.button(label, icon=icon, key=f"topic-{label}", on_click=ask, args=(question,), width="stretch")
    render_trending()


def render_trending():
    try:
        items = trending()
    except Exception:
        items = []
    if not items:
        st.markdown("##### :material/lightbulb: Try a question")
        for i, example in enumerate(EXAMPLES):
            st.button(example, key=f"example-{i}", icon=":material/chat_bubble:", on_click=ask, args=(example,))
        return
    st.markdown("##### :material/local_fire_department: Trending today")
    st.caption("The most-discussed posts from the last day. Click one to ask about it.")
    cols = st.columns(2)
    for i, item in enumerate(items):
        unit = ":material/arrow_upward: {:,} points" if item["source"] == "hackernews" else ":material/favorite: {:,} likes"
        with cols[i % 2].container(border=True):
            st.markdown(f"{source_badge(item['source'])} :gray[{unit.format(item['engagement'])}]")
            st.markdown(f"**{short(item['label'])}**")
            st.button("Ask about this", key=f"trend-{i}", icon=":material/arrow_forward:", type="tertiary",
                      on_click=ask, args=(f'What is the story behind "{item["label"]}"?',))


def render_sources(hits, msg_index, show_pipeline, timings=None):
    with st.expander(f"Sources ({len(hits)})", icon=":material/library_books:"):
        for i, h in enumerate(hits, start=1):
            with st.container(border=True):
                date = h["published_at"].strftime("%b %d") if h["published_at"] else ""
                st.markdown(f"**[{i}] [{h['title']}]({h['url']})**")
                st.markdown(f"{source_badges(h['source'], voice(h))} :gray[:material/calendar_today: {date}]")
                st.caption(short(h["content"], 240))
                st.button("Dig deeper", key=f"dig-{msg_index}-{i}", icon=":material/search:", type="tertiary",
                          on_click=ask, args=(f'What else is known about "{short(h["title"], 120)}"?',))
    if show_pipeline:
        with st.expander("Pipeline details", icon=":material/tune:"):
            if timings:
                cached = " (cached)" if timings.get("cached") else ""
                st.write(f":material/timer: Search {timings['search']:.2f} s{cached}, answer {timings['answer']:.1f} s")
                start, end = timings.get("dates", (None, None))
                if start:
                    st.write(f":material/date_range: Searched posts from {start:%b %d} to {(end or date.today()):%b %d}")
            # score is cosine similarity in dense mode and a rank-fusion score in hybrid mode.
            # dense_rank / lexical_rank show which search found the chunk (blank = not found by it).
            st.dataframe(pd.DataFrame([{
                "#": i, "source": h["source"], "title": h["title"][:60], "score": round(h["score"], 4),
                "dense_rank": h.get("dense_rank"), "lexical_rank": h.get("lexical_rank"),
            } for i, h in enumerate(hits, start=1)]), hide_index=True)


# --- sidebar -------------------------------------------------------------------------------
with st.sidebar:
    st.header(":material/tune: Settings")
    mode = st.radio("Search", ["hybrid", "dense"], help="Hybrid combines meaning search with word search.",
                    format_func={"hybrid": "Hybrid: meaning + words", "dense": "Meaning only"}.get)
    k = st.slider("Sources per answer", 3, 8, 5)
    split = st.toggle("Press vs people", value=True,
                      help="Answer in two parts: what news outlets report, then how the community reacts.")
    smart = st.toggle("Smart search", value=True,
                      help="If you mention a time, like 'last week' or 'November 28', only posts from then are searched.")
    show_pipeline = st.toggle("Show pipeline details")
    if st.session_state.get("history"):
        st.button("New conversation", icon=":material/refresh:", on_click=st.session_state.history.clear)
    st.divider()
    st.subheader(":material/local_library: Library")
    try:
        posts, chunks, first, last = corpus_stats()
        left, right = st.columns(2)
        left.metric("Posts", f"{posts:,}")
        right.metric("Chunks", f"{chunks:,}")
        counts = posts_per_source()
        st.markdown("  \n".join(f"{SOURCE_ICONS[s]} {SOURCE_LABELS[s]} :gray[{counts[s]:,}]"
                                 for s in SOURCE_LABELS if s in counts))
        st.caption(f":material/date_range: {first:%b %d} to {last:%b %d}")
    except Exception:
        st.caption("Could not read corpus stats.")

# --- main ----------------------------------------------------------------------------------
st.title(":material/graphic_eq: Murmur")
st.markdown("Your friendly guide to what the tech world is saying, with sources for every claim.")
st.markdown(freshness_badge())

if "history" not in st.session_state:
    st.session_state.history = []

for index, message in enumerate(st.session_state.history):
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])
        if message.get("hits"):
            render_sources(message["hits"], index, show_pipeline, message.get("timings"))

question = st.chat_input("Ask me anything about this week in tech...") or st.session_state.pop("pending", None)
if not st.session_state.history and not question:
    render_welcome()

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            t = time.perf_counter()
            # A small step-by-step status instead of a bare spinner
            with st.status("Reading through recent posts...", expanded=False) as status:
                plan = cached_plan(question, date.today()) if smart else None
                start, end = (plan.start, plan.end) if plan else (None, None)
                st.session_state.search_ran = False  # cached_hits sets it to True if it really searched
                hits = cached_hits(question, k, mode, start, end, data_version())
                hits, pieces = answer_stream(question, k=k, mode=mode, split=split, hits=hits)
                found = sorted({SOURCE_LABELS.get(h["source"], h["source"]) for h in hits})
                status.update(label=f"Found {len(hits)} sources from {', '.join(found)}", state="complete")
            search_s = time.perf_counter() - t
            t = time.perf_counter()
            text = st.write_stream(pieces)
            timings = {"search": search_s, "answer": time.perf_counter() - t,
                       "cached": not st.session_state.search_ran, "dates": (start, end)}
            render_sources(hits, len(st.session_state.history), show_pipeline, timings)
            st.session_state.history.append(
                {"role": "assistant", "content": text, "hits": hits, "timings": timings})
        except Exception as e:
            # Groq's free tier allows only a few requests a minute (HTTP 429)
            if "429" in str(e) or "rate limit" in str(e).lower():
                st.warning("I'm getting a lot of questions right now (free-tier limit). "
                           "Give me a minute and ask again.", icon=":material/hourglass_top:")
            else:
                st.error(f"Sorry, something went wrong ({type(e).__name__}). Please try again.",
                         icon=":material/error:")
