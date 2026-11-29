import asyncio
import os
import sys
import time

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from chunking import chunk_text
from embedding import embed_documents
from sources import SOURCES
from tracing import tracer

load_dotenv()

INSERT_SQL = """
    insert into documents (source, url, title, published_at, chunk_index, content, embedding)
    values (%s, %s, %s, %s, %s, %s, %s)
    on conflict (url, chunk_index) do nothing
"""


async def fetch_all():
    # Every source at once; a source that fails is reported and skipped
    with tracer.start_as_current_span("fetch"):
        results = await asyncio.gather(*(s.fetch_recent() for s in SOURCES), return_exceptions=True)
    posts, failed = [], []
    for source, result in zip(SOURCES, results):
        if isinstance(result, Exception):
            failed.append(f"{source.NAME}: {type(result).__name__}: {result}")
        else:
            posts += [{**p, "source": source.NAME} for p in result]
    return posts, failed


def drop_known(conn, posts):
    # Posts already stored are skipped, so a re-run costs no embedding time
    urls = list({p["url"] for p in posts})
    known = {row[0] for row in conn.execute("select distinct url from documents where url = any(%s)", (urls,))}
    return [p for p in posts if p["url"] not in known]


def to_chunks(posts):
    return [
        {**p, "chunk_index": i, "content": chunk}
        for p in posts
        for i, chunk in enumerate(chunk_text(p["text"]))
    ]


async def ingest(posts, failed):
    # Everything after fetching: dedupe, chunk, embed, store. Shared with dataload/backfill.py.
    start = time.perf_counter()
    with tracer.start_as_current_span("ingest") as span:
        posts = list({p["url"]: p for p in posts}.values())  # the same article can arrive twice in one batch

        with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
            register_vector(conn)
            new_posts = drop_known(conn, posts)
            chunks = to_chunks(new_posts)

            embed_s = 0.0
            if chunks:
                with tracer.start_as_current_span("embed") as embed_span:
                    t = time.perf_counter()
                    # Title goes in front so a chunk that never names its subject still carries it
                    vectors = await asyncio.to_thread(
                        embed_documents, [f"{c['title']}\n{c['content']}" for c in chunks]
                    )
                    embed_s = time.perf_counter() - t
                    embed_span.set_attribute("chunk_count", len(chunks))

                with tracer.start_as_current_span("store"):
                    rows = [
                        (c["source"], c["url"], c["title"], c["published_at"],
                         c["chunk_index"], c["content"], np.array(v))
                        for c, v in zip(chunks, vectors)
                    ]
                    with conn.cursor() as cur:
                        cur.executemany(INSERT_SQL, rows)

        total_s = time.perf_counter() - start
        span.set_attribute("posts_fetched", len(posts))
        span.set_attribute("posts_new", len(new_posts))
        span.set_attribute("chunks_stored", len(chunks))

    print(f"Fetched {len(posts)} posts, {len(posts) - len(new_posts)} already stored, {len(new_posts)} new")
    print(f"Stored {len(chunks)} chunks (embedding {embed_s:.1f} s, total {total_s:.1f} s)")
    for line in failed:
        print(f"Source failed: {line}")


async def main():
    posts, failed = await fetch_all()
    await ingest(posts, failed)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
