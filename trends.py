"""The trends web: recent posts drawn as a spider web.

Each post is a dot. Two posts are joined by a line when their meaning is close, so the
clumps of lines are the day's trends. Plain functions only (no Streamlit), so this file
can be run and tested on its own: uv run python trends.py
"""

import os
import re
import time

import networkx as nx
import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

PER_SOURCE = 30          # the most dots drawn per source; each source keeps its most-engaged posts
NEIGHBOURS = 3           # each post is joined to at most this many closest posts
MIN_SIM = 0.70           # lines only join posts this similar (cosine); chosen by comparing 0.65-0.80 on real posts
MIN_POSTS = 30           # below this many posts in 24 h, look back 72 h instead
MIN_CLUSTER = 3          # clusters smaller than this get no label

# Engagement is stored in the first chunk's text: "142 points, ..." (Hacker News) or "641 likes, ..." (Bluesky).
# News articles have no engagement number, so they return None.
ENGAGEMENT_PATTERNS = {
    "hackernews": r"^(\d+) points",
    "bluesky": r"(\d+) likes, \d+ reposts",
    "lobsters": r"^(\d+) points",
}

LOAD_SQL = """
    select source, url, title, content, published_at, embedding
    from documents
    where chunk_index = 0 and published_at > now() - make_interval(hours => %(hours)s)
"""


def engagement(source, content):
    # The number of points or likes for a post, or None if the post has no such number
    pattern = ENGAGEMENT_PATTERNS.get(source)
    match = re.search(pattern, content) if pattern else None
    return int(match.group(1)) if match else None


def load_posts(hours=24):
    # One row per post (its first chunk), with the post's embedding. Looks back `hours`,
    # and falls back to 72 hours when there are too few posts (24 h had 18 posts on the first run).
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        for window in ((24, 72) if hours == 24 else (hours,)):
            rows = conn.execute(LOAD_SQL, {"hours": window}).fetchall()
            if len(rows) >= MIN_POSTS:
                break
    posts = []
    for source, url, title, content, published, embedding in rows:
        posts.append({
            "source": source,
            "url": url,
            "title": title,
            "engagement": engagement(source, content),
            "published": published,
            "embedding": embedding.to_numpy().astype(np.float32),
        })
    # Most-engaged first, then newest; news (no engagement number) comes after, newest first
    posts.sort(key=lambda p: (p["engagement"] or -1, p["published"]), reverse=True)
    # Keep the top PER_SOURCE posts of each source, so every source appears on the web
    kept = []
    for source in dict.fromkeys(p["source"] for p in posts):
        kept += [p for p in posts if p["source"] == source][:PER_SOURCE]
    return kept


def similarity_matrix(posts):
    # Cosine similarity between every pair of posts. Self-matches are set to -1 so they never win.
    vectors = np.stack([p["embedding"] for p in posts])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    sims = vectors @ vectors.T
    np.fill_diagonal(sims, -1.0)
    return sims


def build_web(posts, neighbours=NEIGHBOURS, min_sim=MIN_SIM):
    # Returns (nodes, edges) as pandas tables, ready to draw.
    sims = similarity_matrix(posts)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(posts)))
    for i in range(len(posts)):
        # the indices of the closest posts to post i, best first
        closest = np.argsort(-sims[i])[:neighbours]
        for j in closest:
            if sims[i, j] >= min_sim:
                graph.add_edge(i, int(j), sim=float(sims[i, j]))

    # Clusters: groups of posts that link to each other more than to the rest
    cluster_of = {}
    labels = {}
    for number, group in enumerate(nx.community.greedy_modularity_communities(graph)):
        members = sorted(group, key=lambda i: (posts[i]["engagement"] or -1), reverse=True)
        for i in members:
            cluster_of[i] = number
        if len(members) >= MIN_CLUSTER:
            labels[number] = posts[members[0]]["title"]  # the most-engaged post names the trend

    # Same layout on every refresh, so the picture does not jump around
    layout = nx.spring_layout(graph, seed=42)

    nodes = pd.DataFrame([
        {
            "id": i,
            "x": float(layout[i][0]),
            "y": float(layout[i][1]),
            "title": p["title"],
            "source": p["source"],
            "url": p["url"],
            "engagement": p["engagement"] or 0,
            "published": p["published"],
            "cluster": cluster_of[i],
        }
        for i, p in enumerate(posts)
    ])
    nodes["label"] = nodes["cluster"].map(labels).fillna("")

    edges = pd.DataFrame([
        {
            "x1": float(layout[a][0]), "y1": float(layout[a][1]),
            "x2": float(layout[b][0]), "y2": float(layout[b][1]),
            "sim": data["sim"],
        }
        for a, b, data in graph.edges(data=True)
    ], columns=["x1", "y1", "x2", "y2", "sim"])
    return nodes, edges


if __name__ == "__main__":
    # Prints the similarity spread (to pick MIN_SIM) and the clusters the web finds today.
    started = time.perf_counter()
    posts = load_posts(24)
    loaded = time.perf_counter() - started
    print(f"{len(posts)} posts loaded in {loaded:.2f} s")

    sims = similarity_matrix(posts)
    best = np.sort(sims, axis=1)[:, -NEIGHBOURS:]
    for p in (50, 75, 90, 95):
        print(f"closest-{NEIGHBOURS} similarity, {p}th percentile: {np.percentile(best, p):.3f}")

    started = time.perf_counter()
    nodes, edges = build_web(posts)
    print(f"web built in {time.perf_counter() - started:.3f} s: {len(nodes)} posts, {len(edges)} lines")
    for number, group in nodes.groupby("cluster"):
        if len(group) >= MIN_CLUSTER:
            print(f"- {len(group)} posts: {group.iloc[0]['label']}")
