# Lobsters (lobste.rs): a tech link-sharing site like Hacker News, with public JSON (no login, no key).
# Each story becomes one post: its stats, its description, and its top comments, like the HN source.
import asyncio
from datetime import datetime, timedelta, timezone

import requests

from .base import run_source, with_retries

NAME = "lobsters"
NEWEST_URL = "https://lobste.rs/newest/page/{page}.json"  # newest first, 25 stories per page
STORY_URL = "https://lobste.rs/s/{id}.json"                # one story with its comments
HEADERS = {"User-Agent": "murmur-rag/0.1 (personal project)"}
MIN_SCORE = 10        # skips low-signal stories
MAX_PAGES = 20        # safety stop: 20 pages is roughly two weeks of stories
MAX_COMMENTS = 5
MAX_COMMENT_CHARS = 500
MAX_POSTS = 5         # for the old topic report (get_posts)


def _get_json(url):
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()


def _top_comments(short_id):
    # Top-level comments only (depth 0), highest score first, cut to a readable length
    comments = _get_json(STORY_URL.format(id=short_id)).get("comments", [])
    top = sorted((c for c in comments if c.get("depth") == 0 and not c.get("is_deleted")),
                 key=lambda c: c.get("score", 0), reverse=True)
    return [" ".join(c["comment_plain"].split())[:MAX_COMMENT_CHARS] for c in top[:MAX_COMMENTS] if c.get("comment_plain")]


def _stories_between(start, end):
    # Walk the "newest" pages until a page reaches back past `start`, keeping stories in the
    # time window that have at least MIN_SCORE points
    stories = []
    for page in range(1, MAX_PAGES + 1):
        batch = _get_json(NEWEST_URL.format(page=page))
        if not batch:
            break
        for story in batch:
            created = datetime.fromisoformat(story["created_at"])
            if start <= created < end and story.get("score", 0) >= MIN_SCORE:
                stories.append(story)
        if datetime.fromisoformat(batch[-1]["created_at"]) < start:
            break
    return stories


async def fetch_range(start, end):
    stories = await with_retries(asyncio.to_thread, _stories_between, start, end)
    # The story list has no comments, so each story needs its own request; they all run at once.
    # A failed comment request keeps the story, just without comments.
    comment_lists = await asyncio.gather(
        *(with_retries(asyncio.to_thread, _top_comments, s["short_id"]) for s in stories),
        return_exceptions=True,
    )
    posts = []
    for story, comments in zip(stories, comment_lists):
        if isinstance(comments, Exception):
            comments = []
        lines = [f"{story.get('score', 0)} points, {story.get('comment_count', 0)} comments, "
                 f"tags: {', '.join(story.get('tags', []))}"]
        if story.get("description_plain"):
            lines.append(" ".join(story["description_plain"].split()))
        lines += [f"- {c}" for c in comments]
        posts.append({
            "title": story["title"],
            "url": story["comments_url"],  # the Lobsters discussion page, like the HN source
            "text": "\n".join(lines),
            "published_at": datetime.fromisoformat(story["created_at"]),
        })
    return posts


async def fetch_recent():
    # The last 24 hours, like the other sources
    now = datetime.now(timezone.utc)
    return await fetch_range(now - timedelta(days=1), now)


async def get_posts(topic):
    # For the old topic report: the last day's stories that mention the topic
    posts = await fetch_recent()
    return [p for p in posts if topic.lower() in (p["title"] + p["text"]).lower()][:MAX_POSTS]


async def run(topic):
    return await run_source(NAME, topic, get_posts)
