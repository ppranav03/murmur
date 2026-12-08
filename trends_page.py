import os

import altair as alt
import pandas as pd
import psycopg
import streamlit as st

from trends import build_web, load_posts
from chat import source_badge

st.set_page_config(page_title="Murmur", page_icon=":material/graphic_eq:", layout="wide")

SOURCE_LABELS = {"techcrunch": "TechCrunch", "theverge": "The Verge", "hackernews": "Hacker News",
                 "lobsters": "Lobsters", "bluesky": "Bluesky"}
# Material icons (built into Streamlit) for each source, each voice and each chat role
SOURCE_ICONS = {"techcrunch": ":material/newspaper:", "theverge": ":material/article:",
                "hackernews": ":material/forum:", "lobsters": ":material/hub:", "bluesky": ":material/cloud:"}

@st.cache_data(ttl=600)
def latest_ingest():
    # The newest ingest time; the web is rebuilt when it changes (same idea as data_version() in chat.py)
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        return conn.execute("select max(ingested_at) from documents").fetchone()[0]


# --- trends web ------------------------------------------------------------------------------
# Colour for each source's dots (the same five sources as SOURCE_LABELS)
SOURCE_COLORS = {"TechCrunch": "#4F46E5", "The Verge": "#F97316", "Hacker News": "#EA580C",
                 "Lobsters": "#16A34A", "Bluesky": "#0EA5E9"}
WINDOWS = {24: "Last 24 h", 72: "3 days", 168: "7 days"}


@st.cache_data(ttl=600, show_spinner="Drawing the web...")
def trends_web(hours, version):
    # version (the newest ingest time) is part of the key, so the web is rebuilt after each daily ingest
    return build_web(load_posts(hours))


def web_chart(nodes, edges):
    # Three layers: lines between related posts, one dot per post, and a label on each trend.
    # The dot layer carries a point selection named "pick", so a click reports the post's id.
    pick = alt.selection_point(name="pick", fields=["id"])
    lines = alt.Chart(edges).mark_rule(color="#9CA3AF", opacity=0.45).encode(
        x=alt.X("x1:Q", axis=None, scale=alt.Scale(zero=False)),
        y=alt.Y("y1:Q", axis=None, scale=alt.Scale(zero=False)),
        x2="x2:Q", y2="y2:Q",
    )
    # News posts have no points or likes. They get the median size of the posts that do, so they are
    # not tiny, and the tooltip says "n/a" for them.
    has_score = nodes["engagement"] > 0
    typical = nodes.loc[has_score, "engagement"].median() if has_score.any() else 1
    nodes = nodes.assign(
        name=nodes["source"].map(SOURCE_LABELS).fillna(nodes["source"]),
        published=pd.to_datetime(nodes["published"]).dt.strftime("%b %d, %H:%M"),
        size_value=nodes["engagement"].where(has_score, typical),
        score_text=nodes["engagement"].map(lambda n: f"{n:,}" if n > 0 else "n/a"),
    )
    dots = alt.Chart(nodes).mark_circle(stroke="white", strokeWidth=0.6).encode(
        x=alt.X("x:Q", axis=None, scale=alt.Scale(zero=False)),
        y=alt.Y("y:Q", axis=None, scale=alt.Scale(zero=False)),
        # square-root scale: a few very popular posts don't shrink all the others
        size=alt.Size("size_value:Q", scale=alt.Scale(type="sqrt", range=[40, 600]), legend=None),
        color=alt.Color("name:N", scale=alt.Scale(domain=list(SOURCE_COLORS), range=list(SOURCE_COLORS.values())),
                        legend=alt.Legend(title="Source")),
        opacity=alt.condition(pick, alt.value(1), alt.value(0.6)),
        tooltip=[alt.Tooltip("title:N", title="Title"), alt.Tooltip("name:N", title="Source"),
                 alt.Tooltip("score_text:N", title="Points or likes"), alt.Tooltip("published:N", title="Published")],
    ).add_params(pick)
    # One label per trend: the title of its most-engaged post, shortened
    leaders = nodes[nodes["label"] != ""].sort_values("engagement", ascending=False).drop_duplicates("cluster")
    leaders = leaders.assign(short=leaders["label"].str.slice(0, 60))
    labels = alt.Chart(leaders).mark_text(align="left", dx=12, dy=-12, fontSize=12, fontWeight=600).encode(
        x=alt.X("x:Q", axis=None, scale=alt.Scale(zero=False)),
        y=alt.Y("y:Q", axis=None, scale=alt.Scale(zero=False)),
        text="short:N",
    )
    return (lines + dots + labels).properties(height=700).interactive()


def open_in_chat(text, kind):
    # Hands the question or topic to the Chat page, which answers it on its first run
    st.session_state.pending = text
    st.session_state.pending_kind = kind
    st.switch_page("chat.py")


def render_trends_web():
    st.markdown("#### :material/hub: Trends web")
    st.caption("Each dot is a recent post, sized by points or likes. Lines join posts about the same thing, "
               "and each cluster is named after its most-discussed post. Scroll to zoom, drag to pan, click a dot to read it.")
    hours = st.segmented_control("Window", list(WINDOWS), default=24, format_func=WINDOWS.get,
                                 key="web_window", label_visibility="collapsed") or 24
    try:
        nodes, edges = trends_web(hours, latest_ingest())
    except Exception as e:
        st.error(f"Could not build the web ({type(e).__name__}).", icon=":material/error:")
        return
    if nodes.empty:
        st.info("No posts in this window yet.")
        return
    event = st.altair_chart(web_chart(nodes, edges), on_select="rerun", selection_mode="pick",
                            key="web_chart", width="stretch")
    picks = (event.selection or {}).get("pick", []) if event else []
    ids = [p["id"] for p in picks if isinstance(p, dict) and "id" in p]
    if not ids:
        st.caption(f"{len(nodes)} posts, {len(edges)} links between them.")
        return
    post = nodes[nodes["id"] == ids[0]].iloc[0]
    with st.container(border=True):
        st.markdown(f"{source_badge(post['source'])} :gray[{post['published']}]")
        st.markdown(f"**[{post['title']}]({post['url']})**")
        if post["engagement"]:
            st.caption(f"{post['engagement']:,} points or likes")
        left, right = st.columns(2)
        if left.button("Ask about this", key="web-ask", icon=":material/arrow_forward:", type="tertiary"):
            open_in_chat(f'What is the story behind "{post["title"]}"?', "ask")
        if right.button("Brief me on this", key="web-brief", icon=":material/summarize:", type="tertiary"):
            open_in_chat(post["title"], "brief")


render_trends_web()
