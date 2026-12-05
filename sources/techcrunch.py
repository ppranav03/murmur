from .base import run_source
from .rss import mentions, posts_from, published, read_feed

NAME = "techcrunch"
FEED_URL = "https://techcrunch.com/feed/"
MAX_POSTS = 5
MAX_PAGES = 20  # safety stop for fetch_range
MAX_CHARS = 3000  # per article; several articles share one analysis prompt


async def get_posts(topic):
    entries = [e for e in await read_feed(FEED_URL) if mentions(topic, e.title + " " + e.get("summary", ""))]
    return await posts_from(entries[:MAX_POSTS], MAX_CHARS)


async def fetch_range(start, end):
    # Articles published between two datetimes. The feed is newest first and paged
    # (?paged=N, 20 per page), so keep paging until a page reaches back past `start`.
    entries = []
    for page in range(1, MAX_PAGES + 1):
        page_entries = await read_feed(f"{FEED_URL}?paged={page}")
        if not page_entries:
            break
        entries += [e for e in page_entries if published(e) and start <= published(e) <= end]
        oldest = published(page_entries[-1])
        if oldest and oldest < start:
            break
    return await posts_from(entries, None)


async def fetch_recent():
    # Everything in the feed, whatever the topic, with the full article text for storage
    return await posts_from(await read_feed(FEED_URL), None)


async def run(topic):
    return await run_source(NAME, topic, get_posts)
