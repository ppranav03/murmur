# Ingestion pipeline: fetch posts from every source, then split them into chunks,
# turn each chunk into numbers (an embedding) and save them in the database.
#   fetch -> remove duplicates -> chunk -> embed -> store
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

# Reads the .env file so DATABASE_URL (the database address and password) is available
load_dotenv()

# The command that saves one chunk. Each %s is filled in later with a real value, which is
# safer than pasting values into the text. "on conflict ... do nothing" means: if a row with
# the same url and chunk_index already exists, skip it instead of failing or adding a copy.
INSERT_SQL = """
    insert into documents (source, url, title, published_at, chunk_index, content, embedding)
    values (%s, %s, %s, %s, %s, %s, %s)
    on conflict (url, chunk_index) do nothing
"""


async def fetch_all():
    # Every source at once; a source that fails is reported and skipped
    # In plain terms: ask TechCrunch and Hacker News for their recent posts at the same time.
    # return_exceptions=True means one source breaking doesn't lose the other's results.
    with tracer.start_as_current_span("fetch"):
        results = await asyncio.gather(*(s.fetch_recent() for s in SOURCES), return_exceptions=True)
    posts, failed = [], []
    # results lines up with SOURCES, so zip pairs each source with what it returned
    for source, result in zip(SOURCES, results):
        if isinstance(result, Exception):
            # keep a short message for the final report
            failed.append(f"{source.NAME}: {type(result).__name__}: {result}")
        else:
            # tag each post with the name of its source, e.g. "hackernews"
            posts += [{**p, "source": source.NAME} for p in result]
    return posts, failed


def drop_known(conn, posts):
    # Posts already stored are skipped, so a re-run costs no embedding time
    # In plain terms: ask the database which of these URLs it already has, and leave those out.
    urls = list({p["url"] for p in posts})
    # "url = any(%s)" asks for rows whose url is in our list; we only need the url column
    known = {row[0] for row in conn.execute("select distinct url from documents where url = any(%s)", (urls,))}
    return [p for p in posts if p["url"] not in known]


def to_chunks(posts):
    # Split every post's text into chunks (see chunking.py). Each chunk is a copy of its post's
    # info (title, url, source, date) plus its own chunk number and text.
    # The result is one flat list, with one item per chunk.
    return [
        {**p, "chunk_index": i, "content": chunk}
        for p in posts
        for i, chunk in enumerate(chunk_text(p["text"]))
    ]


async def ingest(posts, failed):
    # Everything after fetching: dedupe, chunk, embed, store. Shared with dataload/backfill.py.
    start = time.perf_counter()  # start a stopwatch for the total time
    with tracer.start_as_current_span("ingest") as span:
        # Keep one post per URL. Building a dictionary keyed by url drops repeats.
        posts = list({p["url"]: p for p in posts}.values())  # the same article can arrive twice in one batch

        # Open a database connection. Leaving the "with" block saves (commits) our changes
        # and closes the connection.
        with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
            # Teach the connection how to send our embeddings to the database's vector column
            register_vector(conn)
            new_posts = drop_known(conn, posts)  # only posts the database doesn't have yet
            chunks = to_chunks(new_posts)

            embed_s = 0.0
            if chunks:  # nothing new means nothing to embed or store
                with tracer.start_as_current_span("embed") as embed_span:
                    t = time.perf_counter()
                    # Title goes in front so a chunk that never names its subject still carries it
                    # Embedding is slow, heavy computing, so it runs in a background thread via
                    # to_thread. All chunks go in one call, which is faster than one at a time.
                    # vectors comes back in the same order as chunks.
                    vectors = await asyncio.to_thread(
                        embed_documents, [f"{c['title']}\n{c['content']}" for c in chunks]
                    )
                    embed_s = time.perf_counter() - t
                    embed_span.set_attribute("chunk_count", len(chunks))

                with tracer.start_as_current_span("store"):
                    # One tuple per chunk, in the same order as the %s slots in INSERT_SQL.
                    # np.array turns the list of numbers into the type the vector column expects.
                    rows = [
                        (c["source"], c["url"], c["title"], c["published_at"],
                         c["chunk_index"], c["content"], np.array(v))
                        for c, v in zip(chunks, vectors)
                    ]
                    # executemany runs the insert command once for every row
                    with conn.cursor() as cur:
                        cur.executemany(INSERT_SQL, rows)

        total_s = time.perf_counter() - start
        # Attach the counts to the trace, so each run's numbers appear in the logs
        span.set_attribute("posts_fetched", len(posts))
        span.set_attribute("posts_new", len(new_posts))
        span.set_attribute("chunks_stored", len(chunks))

    # The summary printed at the end of each run
    print(f"Fetched {len(posts)} posts, {len(posts) - len(new_posts)} already stored, {len(new_posts)} new")
    print(f"Stored {len(chunks)} chunks (embedding {embed_s:.1f} s, total {total_s:.1f} s)")
    for line in failed:
        print(f"Source failed: {line}")


async def main():
    # The daily job: fetch the latest posts, then run them through the pipeline
    posts, failed = await fetch_all()
    await ingest(posts, failed)


if __name__ == "__main__":
    # Posts can contain characters a Windows console can't print, so switch the output to UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
