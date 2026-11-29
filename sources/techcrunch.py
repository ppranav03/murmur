import asyncio
import re
from datetime import datetime, timezone

import feedparser
from trafilatura import extract, fetch_url

from .base import run_source, with_retries

NAME = "techcrunch"
FEED_URL = "https://techcrunch.com/feed/"
MAX_POSTS = 5
MAX_PAGES = 20  # safety stop for fetch_range
MAX_CHARS = 3000  # per article; several articles share one analysis prompt


def _mentions(topic, text):
    # Whole-word match, so "AI" doesn't match "said"
    return re.search(rf"\b{re.escape(topic)}\b", text, re.IGNORECASE)


def _fetch_text(link):
    downloaded = fetch_url(link)
    return extract(downloaded) if downloaded else None


def _published(entry):
    parsed = entry.get("published_parsed")
    return datetime(*parsed[:6], tzinfo=timezone.utc) if parsed else None


async def _read_feed(url=FEED_URL):
    feed = await asyncio.to_thread(feedparser.parse, url)
    return feed.entries


async def _posts_from(entries, max_chars):
    # Fetch all articles at once; one failed fetch doesn't stop the others
    texts = await asyncio.gather(
        *(with_retries(asyncio.to_thread, _fetch_text, e.link) for e in entries),
        return_exceptions=True,
    )
    return [
        {"title": e.title, "url": e.link, "text": t[:max_chars], "published_at": _published(e)}
        for e, t in zip(entries, texts)
        if isinstance(t, str) and t
    ]


async def get_posts(topic):
    entries = [e for e in await _read_feed() if _mentions(topic, e.title + " " + e.get("summary", ""))]
    return await _posts_from(entries[:MAX_POSTS], MAX_CHARS)


async def fetch_range(start, end):
    # Articles published between two datetimes. The feed is newest first and paged
    # (?paged=N, 20 per page), so keep paging until a page reaches back past `start`.
    entries = []
    for page in range(1, MAX_PAGES + 1):
        page_entries = await _read_feed(f"{FEED_URL}?paged={page}")
        if not page_entries:
            break
        entries += [e for e in page_entries if _published(e) and start <= _published(e) <= end]
        oldest = _published(page_entries[-1])
        if oldest and oldest < start:
            break
    return await _posts_from(entries, None)


async def fetch_recent():
    # Everything in the feed, whatever the topic, with the full article text for storage
    return await _posts_from(await _read_feed(), None)


async def run(topic):
    return await run_source(NAME, topic, get_posts)
