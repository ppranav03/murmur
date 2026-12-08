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

# <=> is pgvector's cosine distance (0 = same direction), so 1 - distance is the similarity.
# The date filter is skipped when since/until are null (no date range in the question).
DENSE_SQL = """
    select id, source, url, title, published_at, chunk_index, content,
           1 - (embedding <=> %(q)s) as score
    from documents
    where (%(since)s::timestamptz is null or published_at >= %(since)s::timestamptz)
      and (%(until)s::timestamptz is null or published_at < %(until)s::timestamptz)
    order by embedding <=> %(q)s
    limit %(k)s
"""


# hybrid_search is a function stored in the database (see schema.sql). It runs the meaning
# search and the word search and merges them with reciprocal rank fusion.
# The 30 and 60 are the function's own defaults for candidates per search and the RRF constant.
# max_df is the share of chunks above which a word is ignored by the word search (1.0 = keep all).
# since and until are the optional date range (null = no limit).
HYBRID_SQL = "select * from hybrid_search(%(text)s, %(q)s, %(k)s, 30, 60, %(max_df)s, %(since)s, %(until)s)"


def retrieve(question, k=5, mode="dense", rerank=False, candidates=30, max_df=0.2, plan=None):
    # mode "dense":  the chunks whose meaning is closest to the question
    # mode "hybrid": dense plus a word search, merged (better when exact terms matter)
    # rerank=True:   fetch `candidates` chunks, let a cross-encoder reorder them, keep the best k
    # plan:          optional SearchPlan from query.py. Only its date range is used: it limits which
    #                posts are searched. The question itself is searched as typed, because the
    #                model's shortened search text lost words that topical questions need (Phase 5 eval).
    with tracer.start_as_current_span("retrieve") as span:
        span.set_attribute("k", k)
        span.set_attribute("mode", mode)
        span.set_attribute("rerank", rerank)
        fetch = max(candidates, k) if rerank else k
        since, until = plan.bounds() if plan else (None, None)
        with tracer.start_as_current_span("embed_query"):
            q = np.array(embed_query(question))
        with tracer.start_as_current_span("search"):
            with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
                register_vector(conn)
                cur = conn.cursor(row_factory=psycopg.rows.dict_row)
                params = {"text": question, "q": q, "k": fetch, "max_df": max_df,
                          "since": since, "until": until}
                if mode == "hybrid":
                    hits = cur.execute(HYBRID_SQL, params).fetchall()
                else:
                    hits = cur.execute(DENSE_SQL, params).fetchall()
        return reranker(question, hits, top_n=k) if rerank else hits


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    flags = {"--hybrid", "--rerank"}
    mode = "hybrid" if "--hybrid" in sys.argv else "dense"
    question = " ".join(a for a in sys.argv[1:] if a not in flags) or input("Question: ")
    for hit in retrieve(question, mode=mode, rerank="--rerank" in sys.argv):
        print(f"{hit['score']:.3f} [{hit['source']}] {hit['title']}")
