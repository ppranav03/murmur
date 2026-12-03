import os
import time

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

from answer import answer_stream  # noqa: E402  (must come after the environment is set)

st.set_page_config(page_title="Murmur", layout="centered")

EXAMPLES = [
    "What are people saying about AI coding agents?",
    "What happened with Character.AI?",
    "Which open-weight AI models were released recently?",
]


@st.cache_data(ttl=600)
def corpus_stats():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        return conn.execute(
            "select count(distinct url), count(*), min(published_at)::date, max(published_at)::date from documents"
        ).fetchone()


def render_sources(hits, show_pipeline, timings=None):
    with st.expander(f"Sources ({len(hits)})"):
        for i, h in enumerate(hits, start=1):
            date = h["published_at"].strftime("%b %d") if h["published_at"] else ""
            st.markdown(f"**[{i}]** [{h['title']}]({h['url']})  \n:gray[{h['source']} · {date}]")
            st.caption(h["content"][:240] + ("..." if len(h["content"]) > 240 else ""))
    if show_pipeline:
        with st.expander("Pipeline details"):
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
    show_pipeline = st.checkbox("Show pipeline details")
    try:
        posts, chunks, first, last = corpus_stats()
        st.caption(f"{posts} posts ({chunks} chunks) from TechCrunch, Hacker News and Bluesky, {first:%b %d} to {last:%b %d}.")
    except Exception:
        st.caption("Could not read corpus stats.")

# --- chat ----------------------------------------------------------------------------------
st.title("Murmur")
st.caption("Ask about recent tech news. Answers use only the sources shown. Each question is answered on its own.")

if "history" not in st.session_state:
    st.session_state.history = []

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("hits"):
            render_sources(message["hits"], show_pipeline, message.get("timings"))

question = st.chat_input("Ask a question")
if not st.session_state.history and not question:
    st.write("Try one:")
    for example in EXAMPLES:
        if st.button(example):
            question = example

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            t = time.perf_counter()
            with st.spinner("Searching..."):
                hits, pieces = answer_stream(question, k=k, mode=mode)
            search_s = time.perf_counter() - t
            t = time.perf_counter()
            text = st.write_stream(pieces)
            timings = {"search": search_s, "answer": time.perf_counter() - t}
            render_sources(hits, show_pipeline, timings)
            st.session_state.history.append(
                {"role": "assistant", "content": text, "hits": hits, "timings": timings})
        except Exception as e:
            # Groq's free tier allows only a few requests a minute (HTTP 429)
            if "429" in str(e) or "rate limit" in str(e).lower():
                st.error("The model is rate limited right now (free tier). Wait a minute and ask again.")
            else:
                st.error(f"Something went wrong: {type(e).__name__}")
