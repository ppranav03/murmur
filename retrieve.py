import os
import sys

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from embedding import embed_query
from tracing import tracer

load_dotenv()

# <=> is pgvector's cosine distance (0 = same direction), so 1 - distance is the similarity
DENSE_SQL = """
    select id, source, url, title, published_at, chunk_index, content,
           1 - (embedding <=> %(q)s) as score
    from documents
    order by embedding <=> %(q)s
    limit %(k)s
"""


def retrieve(question, k=5):
    # Dense search: the chunks whose meaning is closest to the question
    with tracer.start_as_current_span("retrieve") as span:
        span.set_attribute("k", k)
        with tracer.start_as_current_span("embed_query"):
            q = np.array(embed_query(question))
        with tracer.start_as_current_span("search"):
            with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
                register_vector(conn)
                cur = conn.cursor(row_factory=psycopg.rows.dict_row)
                return cur.execute(DENSE_SQL, {"q": q, "k": k}).fetchall()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for hit in retrieve(" ".join(sys.argv[1:]) or input("Question: ")):
        print(f"{hit['score']:.3f} [{hit['source']}] {hit['title']}")
