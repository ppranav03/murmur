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
    # In plain terms: ask Hacker News's search service (Algolia, a free web service) for the
    # best stories in a time window, grab a few top comments for each, and return them as
    # simple {title, url, text, published_at} dictionaries.

    # Step 1: pick the time window. HN stores times as "seconds since 1970" (unix time).
    # `until` is the end of the window (default: now); `since` is the start (default: 24h earlier).
    until = until or int(time.time())
    since = since or until - 24 * 60 * 60

    # Step 2: the search request, written as a set of filters.
    params = {
        "query": query,                  # words to search for; "" means everything
        "tags": "story",                 # stories only, not comments or job ads
        # created after `since`, created at or before `until`, and at least `min_points` upvotes
        "numericFilters": f"created_at_i>{since},created_at_i<={until},points>={min_points}",
        "hitsPerPage": 30,               # return at most 30 results
    }

    # Step 3: send the request. to_thread runs the web call in the background so the program
    # isn't frozen while waiting; with_retries tries again if the call fails.
    data = await with_retries(asyncio.to_thread, _get_json, SEARCH_URL, params)

    # Step 4: sort by points, highest first (a missing points value counts as 0),
    # and keep only the top `limit` stories.
    stories = sorted(data["hits"], key=lambda s: s.get("points") or 0, reverse=True)[:limit]

    # Comments carry the sentiment, so fetch them for every story at once
    # Step 5: the story list has no comments, so each story needs its own second web call
    # (_top_comments). They all run at the same time. If one fails, the error is kept in the
    # results instead of crashing the others.
    comment_lists = await asyncio.gather(
        *(with_retries(asyncio.to_thread, _top_comments, s["objectID"]) for s in stories),
        return_exceptions=True,
    )

    # Step 6: build one post per story. comment_lists lines up with stories, so zip pairs them.
    posts = []
    for story, comments in zip(stories, comment_lists):
        if isinstance(comments, Exception):
            comments = []  # the comment fetch failed: keep the story, just without comments
        # `text` is one block: a stats line like "142 points, 87 comments", then one
        # "- comment" line per comment.
        lines = [f"{story.get('points') or 0} points, {story.get('num_comments') or 0} comments"]
        lines += [f"- {c}" for c in comments]
        posts.append({
            "title": story["title"],
            # the Hacker News discussion page (not the article the story links to)
            "url": f"https://news.ycombinator.com/item?id={story['objectID']}",
            "text": "\n".join(lines),
            # turn the "seconds since 1970" number into a real date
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
