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

    # RSS feedparser finds all entries within the url we use.
    feed = await asyncio.to_thread(feedparser.parse, url)
    return feed.entries


async def _posts_from(entries, max_chars):
    # Fetch all articles at once; one failed fetch doesn't stop the others
    # In plain terms: download the article page for every feed entry at the same time,
    # instead of waiting for one to finish before starting the next.
    texts = await asyncio.gather(
        # One job per article. _fetch_text downloads a page and blocks while it waits, so
        # to_thread runs it in a background thread, which lets the other downloads proceed.
        # with_retries tries again (up to 3 times) if a download fails.
        *(with_retries(asyncio.to_thread, _fetch_text, e.link) for e in entries),
        # If a job still fails after its retries, put the error in the results list
        # instead of crashing, so the other articles aren't lost.
        return_exceptions=True,
    )
    # texts lines up with entries: texts[0] belongs to entries[0], and so on. Each item is
    # either the article text, None (page had no readable text), or an error.
    # Keep an article only if its text is a non-empty string, and turn it into a post.
    # t[:max_chars] cuts long text to max_chars characters (None means keep it all).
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
