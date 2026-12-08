import threading

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 384 dimensions, matches schema.sql
# bge models are trained to see this prefix on questions (not on stored passages)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None
_lock = threading.Lock()  # the briefing agent searches from several threads at once


def _get_model():
    # Loaded on first use: it takes a few seconds and scripts that don't embed shouldn't pay for it.
    # The lock makes sure two threads arriving together load it only once.
    global _model
    with _lock:
        if _model is None:
            _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_documents(texts):
    # Blocking and CPU-heavy: call through asyncio.to_thread from async code.
    # Normalized vectors make cosine similarity the same as a dot product.
    vectors = _get_model().encode(texts, normalize_embeddings=True, batch_size=32)
    return vectors.tolist()


def embed_query(question):
    return embed_documents([QUERY_PREFIX + question])[0]


if __name__ == "__main__":
    import time

    start = time.perf_counter()
    docs = embed_documents(["Meta released a new open model.", "Bananas are rich in potassium."])
    print(f"{len(docs)} vectors of {len(docs[0])} dims in {time.perf_counter() - start:.1f} s (includes model load)")
    q = embed_query("What did Meta release?")
    for text, d in zip(["Meta", "Bananas"], docs):
        print(text, round(sum(a * b for a, b in zip(q, d)), 3))
