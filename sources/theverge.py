# The Verge: articles from its RSS feed, with the full text downloaded from each article page.
# Works like TechCrunch (see rss.py), except the feed cannot be paged back: it only lists
# about the last day of articles (~10), so a backfill can't reach further than that.
from .base import run_source
from .rss import mentions, posts_from, published, read_feed

NAME = "theverge"
FEED_URL = "https://www.theverge.com/rss/index.xml"
MAX_POSTS = 5
MAX_CHARS = 3000  # per article, for the old topic report only


async def get_posts(topic):
    entries = [e for e in await read_feed(FEED_URL) if mentions(topic, e.title + " " + e.get("summary", ""))]
    return await posts_from(entries[:MAX_POSTS], MAX_CHARS)


async def fetch_range(start, end):
    # Only what the feed currently lists, filtered to the date range
    entries = [e for e in await read_feed(FEED_URL) if published(e) and start <= published(e) <= end]
    return await posts_from(entries, None)


async def fetch_recent():
    # Everything in the feed, with the full article text for storage
    return await posts_from(await read_feed(FEED_URL), None)


async def run(topic):
    return await run_source(NAME, topic, get_posts)
