import sys

from langchain_core.prompts import ChatPromptTemplate

from llm import llm
from retrieve import retrieve
from tracing import tracer

ANSWER_PROMPT = """You answer questions about recent tech news and social media posts.
Use only the numbered sources below. Cite the sources you use as [1], [2] right after the claim.
If the sources do not contain the answer, say so plainly instead of guessing.
Keep the answer short and direct. Write plain text, no headings."""

template = ChatPromptTemplate([
    ("system", ANSWER_PROMPT),
    ("user", "Sources:\n\n{context}\n\nQuestion: {question}"),
])


def format_context(hits):
    return "\n\n".join(
        f"[{i}] {h['source']} | {h['title']} | {h['published_at']:%Y-%m-%d} | {h['url']}\n{h['content']}"
        for i, h in enumerate(hits, start=1)
    )


def answer(question, k=5, mode="dense", rerank=False):
    with tracer.start_as_current_span("answer"):
        hits = retrieve(question, k, mode, rerank)
        with tracer.start_as_current_span("generate"):
            response = (template | llm).invoke({"context": format_context(hits), "question": question})
        return {"answer": response.content.strip(), "sources": hits}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    result = answer(" ".join(sys.argv[1:]) or input("Question: "))
    print(result["answer"], "\n")
    for i, h in enumerate(result["sources"], start=1):
        print(f"[{i}] {h['score']:.3f} {h['source']}: {h['title']} ({h['url']})")
