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


# hybrid_search is a function stored in the database (see schema.sql). It runs the meaning
# search and the word search and merges them with reciprocal rank fusion.
HYBRID_SQL = "select * from hybrid_search(%(text)s, %(q)s, %(k)s)"


def retrieve(question, k=5, mode="dense"):
    # mode "dense":  the chunks whose meaning is closest to the question
    # mode "hybrid": dense plus a word search, merged (better when exact terms matter)
    with tracer.start_as_current_span("retrieve") as span:
        span.set_attribute("k", k)
        span.set_attribute("mode", mode)
        with tracer.start_as_current_span("embed_query"):
            q = np.array(embed_query(question))
        with tracer.start_as_current_span("search"):
            with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
                register_vector(conn)
                cur = conn.cursor(row_factory=psycopg.rows.dict_row)
                if mode == "hybrid":
                    return cur.execute(HYBRID_SQL, {"text": question, "q": q, "k": k}).fetchall()
                return cur.execute(DENSE_SQL, {"q": q, "k": k}).fetchall()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    mode = "hybrid" if "--hybrid" in sys.argv else "dense"
    question = " ".join(a for a in sys.argv[1:] if a != "--hybrid") or input("Question: ")
    for hit in retrieve(question, mode=mode):
        print(f"{hit['score']:.3f} [{hit['source']}] {hit['title']}")
