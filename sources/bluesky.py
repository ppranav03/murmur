# Bluesky: recent posts from a hand-picked list of tech accounts.
# Uses Bluesky's public web API (no login, no key). Each post becomes one small document.
import asyncio
from datetime import datetime, timedelta, timezone

import requests

from .base import run_source, with_retries

NAME = "bluesky"
FEED_URL = "https://api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed"

# Tech publications and people who post often and get real engagement (checked Dec 2026).
# TechCrunch is left out because it is already its own source. Edit this list freely.
ACCOUNTS = [
    "arstechnica.com",
    "wired.com",
    "theverge.com",
    "404media.co",
    "edzitron.com",
    "swiftonsecurity.com",
    "simonwillison.net",
    "emollick.bsky.social",
    "natolambert.bsky.social",
    "caseynewton.bsky.social",
    "github.com",
]
# Accounts that speak for a publication or company. Everyone else counts as "people" in the app's
# press-vs-people answers.
PRESS_ACCOUNTS = {"arstechnica.com", "wired.com", "theverge.com", "404media.co", "github.com"}
MIN_LIKES = 20     # skips low-signal posts
MAX_PAGES = 10      # safety stop: at most 10 x 100 posts per account in one fetch
MAX_POSTS = 5       # for the old topic report (get_posts)


def _get_json(url, params):
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def _fix_text(text):
    # Some sites send link titles double-encoded, so "’" shows up as "â€™". Undo that when it happens.
    if "â" in text or "Ã" in text:
        try:
            return text.encode("cp1252").decode("utf-8")
        except UnicodeError:
            pass
    return text


def _to_post(post):
    # Turn one Bluesky post into our {title, url, text, published_at} shape, or None if it has no text.
    author = post["author"]
    text = post["record"].get("text", "").replace("﻿", "").strip()  # drop an invisible marker some apps add
    # A shared link shows as a card with the article's title and summary; keep it, it is often the news.
    card = (post.get("embed") or {}).get("external")
    if not text and not card:
        return None  # image- or video-only post: nothing to search

    lines = [text] if text else []
    if card:
        title = _fix_text(card.get("title", "")).rstrip(".")
        lines.append(f"Link: {title}. {_fix_text(card.get('description', ''))}".strip())
    lines.append(f"{post.get('likeCount', 0)} likes, {post.get('repostCount', 0)} reposts, "
                 f"{post.get('replyCount', 0)} replies")

    # The title is the author plus the start of the post, so word search and embeddings see both
    first_line = (text or _fix_text(card.get("title", ""))).splitlines()[0]
    post_id = post["uri"].rsplit("/", 1)[-1]  # the last part of "at://did:.../app.bsky.feed.post/<id>"
    return {
        "title": f"{author.get('displayName') or author['handle']}: {first_line[:120]}",
        "url": f"https://bsky.app/profile/{author['handle']}/post/{post_id}",
        "text": "\n".join(lines),
        "published_at": datetime.fromisoformat(post["indexedAt"]),
    }


def _account_posts(handle, start, end):
    # One account's own posts (no replies, no reposts) between start and end, newest first.
    # The feed comes 100 posts at a time; `cursor` asks for the next, older, page.
    posts, cursor = [], None
    for _ in range(MAX_PAGES):
        params = {"actor": handle, "filter": "posts_no_replies", "limit": 100}
        if cursor:
            params["cursor"] = cursor
        data = _get_json(FEED_URL, params)
        for item in data["feed"]:
            if "reason" in item:
                continue  # a repost of someone else's post
            post = item["post"]
            when = datetime.fromisoformat(post["indexedAt"])
            if start <= when < end and post.get("likeCount", 0) >= MIN_LIKES:
                posts.append(post)
        cursor = data.get("cursor")
        # Stop when there are no more pages, or this page already reached back past `start`
        if not cursor or not data["feed"] or datetime.fromisoformat(data["feed"][-1]["post"]["indexedAt"]) < start:
            break
    return posts


async def fetch_range(start, end):
    # Every account at once. An account that fails is skipped; only if all fail does the source fail.
    results = await asyncio.gather(
        *(with_retries(asyncio.to_thread, _account_posts, h, start, end) for h in ACCOUNTS),
        return_exceptions=True,
    )
    errors = [r for r in results if isinstance(r, Exception)]
    if len(errors) == len(results):
        raise errors[0]
    raw = [p for r in results if not isinstance(r, Exception) for p in r]
    return [post for post in map(_to_post, raw) if post]


async def fetch_recent():
    # The last 24 hours, like the other sources
    now = datetime.now(timezone.utc)
    return await fetch_range(now - timedelta(days=1), now)


async def get_posts(topic):
    # For the old topic report: the last day's posts that mention the topic
    posts = await fetch_recent()
    matching = [p for p in posts if topic.lower() in (p["title"] + p["text"]).lower()]
    return matching[:MAX_POSTS]


async def run(topic):
    return await run_source(NAME, topic, get_posts)
