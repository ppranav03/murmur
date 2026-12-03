from sentence_transformers import CrossEncoder

from tracing import tracer

MODEL_NAME = "BAAI/bge-reranker-base"

_model = None


def _get_model():
    # Loaded on first use, like the embedder
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(question, hits, top_n=5):
    # Search compares the question and each chunk separately (as two lists of numbers).
    # A cross-encoder reads the question and one chunk TOGETHER and scores how well the chunk
    # answers it. That is more accurate but slower, so it only runs on the few dozen candidates
    # search already found, never on the whole database.
    with tracer.start_as_current_span("rerank") as span:
        span.set_attribute("candidates", len(hits))
        if not hits:
            return []
        pairs = [(question, f"{h['title']}\n{h['content']}") for h in hits]
        scores = _get_model().predict(pairs)
        ranked = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)
        # Keep the earlier search score under its own name so both can be compared
        return [{**h, "search_score": h["score"], "score": float(s)} for h, s in ranked[:top_n]]
