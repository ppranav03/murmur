import sys

from langchain_core.prompts import ChatPromptTemplate

from llm import llm
from query import search_plan
from retrieve import retrieve
from sources.bluesky import PRESS_ACCOUNTS
from tracing import tracer

ANSWER_PROMPT = """You answer questions about recent tech news and social media posts.
Use only the numbered sources below. Cite the sources you use as [1], [2], etc. right after the claim.
If the sources do not contain the answer, say so plainly instead of guessing.
Write plain text, no headings."""

template = ChatPromptTemplate([
    ("system", ANSWER_PROMPT),
    ("user", "Sources:\n\n{context}\n\nQuestion: {question}"),
])


# Answer style for the app: what news outlets report, then how the community reacts.
SPLIT_PROMPT = """You answer questions about recent tech news and social media posts.
Use only the numbered sources below. Each source is marked press (news outlets) or people
(community posts and comments). Cite the sources you use as [1], [2] right after the claim.
Answer in two short parts:
**Press:** what news outlets report, citing only press sources.
**People:** how the community is reacting, citing only people sources.
If one part has no relevant sources, say so in one sentence for that part.
If the sources do not answer the question at all, say so plainly instead of writing the two parts.
Write plain text apart from those two bold labels, no headings."""

split_template = ChatPromptTemplate([
    ("system", SPLIT_PROMPT),
    ("user", "Sources:\n\n{context}\n\nQuestion: {question}"),
])


PRESS_SOURCES = {"techcrunch", "theverge"}  # news sites; Hacker News and Lobsters are community discussion


def voice(hit):
    # "press" for news outlets, "people" for community posts and comments
    if hit["source"] in PRESS_SOURCES:
        return "press"
    if hit["source"] == "bluesky":
        handle = hit["url"].split("/")[4]  # https://bsky.app/profile/<handle>/post/<id>
        return "press" if handle in PRESS_ACCOUNTS else "people"
    return "people"  # Hacker News and Lobsters: the text is the discussion's top comments


def format_context(hits, with_voice=False):
    return "\n\n".join(
        f"[{i}] {h['source']}{' (' + voice(h) + ')' if with_voice else ''} | {h['title']} | "
        f"{h['published_at']:%Y-%m-%d} | {h['url']}\n{h['content']}"
        for i, h in enumerate(hits, start=1)
    )


def answer(question, k=5, mode="dense", rerank=False, plan=None):
    with tracer.start_as_current_span("answer"):
        hits = retrieve(question, k, mode, rerank, plan=plan)
        with tracer.start_as_current_span("generate"):
            response = (template | llm).invoke({"context": format_context(hits), "question": question})
        return {"answer": response.content.strip(), "sources": hits}


def answer_stream(question, k=5, mode="dense", split=False, rewrite=False, hits=None):
    # Same as answer(), but the text arrives piece by piece so a UI can show it as it is written.
    # Retrieval finishes first; returns the retrieved chunks and a generator of answer text.
    # split=True answers in two parts, press then people (see SPLIT_PROMPT).
    # rewrite=True limits the search to any date range the question names (see query.py).
    # hits: chunks already retrieved by the caller (the app passes cached ones); None = retrieve here.
    if hits is None:
        plan = search_plan(question) if rewrite else None
        hits = retrieve(question, k, mode, plan=plan)
    chain = (split_template if split else template) | llm
    context = format_context(hits, with_voice=split)

    def pieces():
        for chunk in chain.stream({"context": context, "question": question}):
            if chunk.content:
                yield chunk.content

    return hits, pieces()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    result = answer(" ".join(sys.argv[1:]) or input("Question: "))
    print(result["answer"], "\n")
    for i, h in enumerate(result["sources"], start=1):
        print(f"[{i}] {h['score']:.3f} {h['source']}: {h['title']} ({h['url']})")
