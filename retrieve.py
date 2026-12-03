import os
import sys

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from embedding import embed_query
from rerank import rerank as reranker  # the retrieve() argument is also called rerank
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
# The 30 and 60 are the function's own defaults for candidates per search and the RRF constant.
# max_df is the share of chunks above which a word is ignored by the word search (1.0 = keep all).
HYBRID_SQL = "select * from hybrid_search(%(text)s, %(q)s, %(k)s, 30, 60, %(max_df)s)"


def retrieve(question, k=5, mode="dense", rerank=False, candidates=30, max_df=0.2):
    # mode "dense":  the chunks whose meaning is closest to the question
    # mode "hybrid": dense plus a word search, merged (better when exact terms matter)
    # rerank=True:   fetch `candidates` chunks, let a cross-encoder reorder them, keep the best k
    with tracer.start_as_current_span("retrieve") as span:
        span.set_attribute("k", k)
        span.set_attribute("mode", mode)
        span.set_attribute("rerank", rerank)
        fetch = max(candidates, k) if rerank else k
        with tracer.start_as_current_span("embed_query"):
            q = np.array(embed_query(question))
        with tracer.start_as_current_span("search"):
            with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
                register_vector(conn)
                cur = conn.cursor(row_factory=psycopg.rows.dict_row)
                if mode == "hybrid":
                    hits = cur.execute(
                        HYBRID_SQL, {"text": question, "q": q, "k": fetch, "max_df": max_df}
                    ).fetchall()
                else:
                    hits = cur.execute(DENSE_SQL, {"q": q, "k": fetch}).fetchall()
        return reranker(question, hits, top_n=k) if rerank else hits


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    flags = {"--hybrid", "--rerank"}
    mode = "hybrid" if "--hybrid" in sys.argv else "dense"
    question = " ".join(a for a in sys.argv[1:] if a not in flags) or input("Question: ")
    for hit in retrieve(question, mode=mode, rerank="--rerank" in sys.argv):
        print(f"{hit['score']:.3f} [{hit['source']}] {hit['title']}")
