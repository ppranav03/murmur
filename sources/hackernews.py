import asyncio
import html
import re
import time
from datetime import datetime, timezone

import requests

from .base import run_source, with_retries

NAME = "hackernews"
SEARCH_URL = "https://hn.algolia.com/api/v1/search"
ITEM_URL = "https://hn.algolia.com/api/v1/items/{id}"
MAX_POSTS = 5
MAX_POSTS_RECENT = 30
MIN_POINTS_RECENT = 20
MAX_COMMENTS = 5
MAX_COMMENT_CHARS = 500


def _get_json(url, params=None):
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def _strip_html(text):
    # HN comments come as HTML
    return html.unescape(re.sub(r"<[^>]+>", " ", text or "")).strip()


def _top_comments(story_id):
    item = _get_json(ITEM_URL.format(id=story_id))
    comments = [_strip_html(c["text"]) for c in item.get("children", []) if c.get("text")]
    return [c[:MAX_COMMENT_CHARS] for c in comments[:MAX_COMMENTS]]


async def _posts_from(query, min_points, limit, since=None, until=None):
    # Stories between two unix times (default: the last 24 hours), most upvoted first
    until = until or int(time.time())
    since = since or until - 24 * 60 * 60
    params = {
        "query": query,
        "tags": "story",
        "numericFilters": f"created_at_i>{since},created_at_i<={until},points>={min_points}",
        "hitsPerPage": 30,
    }
    data = await with_retries(asyncio.to_thread, _get_json, SEARCH_URL, params)
    stories = sorted(data["hits"], key=lambda s: s.get("points") or 0, reverse=True)[:limit]

    # Comments carry the sentiment, so fetch them for every story at once
    comment_lists = await asyncio.gather(
        *(with_retries(asyncio.to_thread, _top_comments, s["objectID"]) for s in stories),
        return_exceptions=True,
    )

    posts = []
    for story, comments in zip(stories, comment_lists):
        if isinstance(comments, Exception):
            comments = []
        lines = [f"{story.get('points') or 0} points, {story.get('num_comments') or 0} comments"]
        lines += [f"- {c}" for c in comments]
        posts.append({
            "title": story["title"],
            "url": f"https://news.ycombinator.com/item?id={story['objectID']}",
            "text": "\n".join(lines),
            "published_at": datetime.fromtimestamp(story["created_at_i"], tz=timezone.utc),
        })
    return posts


async def get_posts(topic):
    return await _posts_from(topic, 0, MAX_POSTS)


async def fetch_range(start, end):
    # One 24-hour window at a time, each keeping its top stories, so a 5-day backfill
    # collects what five daily runs would have. Windows run one after another to go easy on the API.
    posts = []
    window_end = int(end.timestamp())
    while window_end > start.timestamp():
        window_start = max(window_end - 24 * 60 * 60, int(start.timestamp()))
        posts += await _posts_from("", MIN_POINTS_RECENT, MAX_POSTS_RECENT, window_start, window_end)
        window_end = window_start
    return posts


async def fetch_recent():
    # Today's popular stories, whatever the topic. The points floor skips low-signal posts.
    return await _posts_from("", MIN_POINTS_RECENT, MAX_POSTS_RECENT)


async def run(topic):
    return await run_source(NAME, topic, get_posts)
