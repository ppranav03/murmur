"""One-off backfill: load the last N days of posts into the database.

Run from the project root:  uv run python -m dataload.backfill --days 5
Safe to re-run: posts already stored are skipped.
"""
import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone

from ingest import ingest
from sources import SOURCES


async def main(days):
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    print(f"Backfilling {days} days: {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC")

    results = await asyncio.gather(*(s.fetch_range(start, end) for s in SOURCES), return_exceptions=True)
    posts, failed = [], []
    for source, result in zip(SOURCES, results):
        if isinstance(result, Exception):
            failed.append(f"{source.NAME}: {type(result).__name__}: {result}")
        else:
            print(f"{source.NAME}: {len(result)} posts")
            posts += [{**p, "source": source.NAME} for p in result]

    await ingest(posts, failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=5)
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main(parser.parse_args().days))
