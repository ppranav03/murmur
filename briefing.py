"""Briefing agent: "Brief me on X" -> a short, sectioned briefing with numbered citations.

A LangGraph graph with three kinds of agents and one bookkeeping step:

    START -> planner -> researcher x N (in parallel) -> collect -> writer -> END

planner     (1 model call)  splits the topic into 3 or 4 sub-questions, and finds any date range the topic names
researcher  (no model call) one per sub-question, all at once: searches the posts for that sub-question
collect     (no model call) merges what the researchers found, one entry per post, numbered once for the whole briefing
writer      (1 model call)  writes the briefing from those numbered sources

Run from the project root:  uv run python briefing.py "Nvidia's CEO"
"""
import operator
import re
import sys
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from answer import format_context
from llm import llm
from query import search_plan
from retrieve import retrieve
from tracing import tracer

MAX_SUB_QUESTIONS = 4
POSTS_PER_QUESTION = 5
# A long article is stored as several chunks, and they often fill most of the top results. So each researcher
# fetches extra chunks and keeps only the best chunk of each post (measured on "Nvidia's CEO": 8 chunks per
# sub-question gave 6 different posts in total, 25 gave 16).
CHUNKS_PER_QUESTION = 20
MAX_SOURCES = 12  # the writer's prompt stays small enough for the free tier, and citations stay readable


# --- the planner ---------------------------------------------------------------------------
class BriefPlan(BaseModel):
    sub_questions: list[str] = Field(description="3 or 4 short search questions that together cover the topic")


PLANNER_PROMPT = """You plan a briefing on a tech topic. It will be researched in a database of recent tech news and social posts.
Write 3 or 4 short search questions that together cover the topic, for example: what happened, who is involved,
how people reacted, and what has been announced or planned next. Each question must make sense on its own, so repeat
the names in each one."""

planner_model = llm.with_structured_output(BriefPlan)


# --- the writer ----------------------------------------------------------------------------
WRITER_PROMPT = """You write a short briefing on a tech topic from recent news and social media posts.
Use only the numbered sources. Each source is marked press (news outlets) or people (community posts and comments).
Cite the sources you use as [1], [2] right after each claim. Write citations exactly like [3]: plain square brackets
around the source number, with no line numbers or other symbols.

Format it in Markdown exactly like this:
### <a short title>
<a two-sentence summary>
Then one section per sub-question, headed #### <the sub-question, shortened to a few words>, with 2 to 4 sentences.
#### Press vs people
How news outlets' coverage differs from the community's reaction.
#### Open questions
2 or 3 bullet points on what is still unclear.

If the sources say nothing about a sub-question, say so in one sentence for that section. Do not guess.
Do not predict or speculate (no "could", "likely" or "is expected to" unless a source says it). Report plans only if a
source states them. Anything uncertain belongs in Open questions, written as a question."""


# --- the graph's shared state ----------------------------------------------------------------
def merge(a, b):
    return {**a, **b}


class BriefState(TypedDict):
    topic: str
    date_plan: object                 # a query.SearchPlan, or None when the topic names no time
    sub_questions: list[str]
    # Researchers run in parallel and each adds its hits; operator.add joins the lists (as in script.py)
    hits: Annotated[list[dict], operator.add]
    sources: list[dict]               # the merged, numbered sources the writer cites
    briefing: str
    timings: Annotated[dict, merge]   # seconds per step; each step adds its own entry


def clean_citations(text):
    # The model sometimes cites in its own style, like 【3†L1-L9】 or 【3】. Turn those into [3].
    return re.sub(r"【\D*(\d+)[^】]*】", r"[\1]", text)


def with_retries(fn, attempts=3, delay=5):
    # Free-tier rate limits show up as errors; wait and try again
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(delay * attempt)


# --- the steps -------------------------------------------------------------------------------
def planner(state):
    with tracer.start_as_current_span("planner"):
        t = time.perf_counter()
        plan = with_retries(lambda: planner_model.invoke([("system", PLANNER_PROMPT), ("user", state["topic"])]))
        questions = [q.strip() for q in plan.sub_questions if q.strip()][:MAX_SUB_QUESTIONS] or [state["topic"]]
        return {"sub_questions": questions, "date_plan": search_plan(state["topic"]),
                "timings": {"planner": time.perf_counter() - t}}


def send_researchers(state):
    # One researcher per sub-question. Send starts them all in the same step, so they run at the same time.
    return [Send("researcher", {"index": i, "question": q, "date_plan": state["date_plan"]})
            for i, q in enumerate(state["sub_questions"])]


def researcher(task):
    # task is what send_researchers passed in, not the whole state
    with tracer.start_as_current_span("researcher"):
        t = time.perf_counter()
        chunks = retrieve(task["question"], k=CHUNKS_PER_QUESTION, mode="hybrid", plan=task["date_plan"])
        hits, seen = [], set()
        for h in chunks:  # best first, so the first chunk seen of each post is its best one
            if h["url"] not in seen and len(hits) < POSTS_PER_QUESTION:
                seen.add(h["url"])
                hits.append(h)
        for rank, h in enumerate(hits):
            h["sub_question"], h["rank"] = task["index"], rank  # so collect can order them the same way every time
        return {"hits": hits, "timings": {f"researcher {task['index'] + 1}": time.perf_counter() - t}}


def collect(state):
    # Researchers finish in any order, and several may find the same post. Take each sub-question's best hit,
    # then each one's second best, and so on, so every sub-question is represented; keep one entry per post.
    ordered = sorted(state["hits"], key=lambda h: (h["rank"], h["sub_question"]))
    sources, seen = [], set()
    for h in ordered:
        if h["url"] not in seen:
            seen.add(h["url"])
            sources.append(h)
        if len(sources) == MAX_SOURCES:
            break
    return {"sources": sources}


def writer(state):
    with tracer.start_as_current_span("writer"):
        t = time.perf_counter()
        questions = "\n".join(f"- {q}" for q in state["sub_questions"])
        context = format_context(state["sources"], with_voice=True)
        response = with_retries(lambda: llm.invoke([
            ("system", WRITER_PROMPT),
            ("user", f"Topic: {state['topic']}\n\nSub-questions:\n{questions}\n\nSources:\n\n{context}"),
        ]))
        return {"briefing": clean_citations(response.content.strip()), "timings": {"writer": time.perf_counter() - t}}


def build_graph():
    graph = StateGraph(BriefState)
    graph.add_node("planner", planner)
    graph.add_node("researcher", researcher)
    graph.add_node("collect", collect)
    graph.add_node("writer", writer)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", send_researchers, ["researcher"])
    graph.add_edge("researcher", "collect")  # collect waits until every researcher has finished
    graph.add_edge("collect", "writer")
    graph.add_edge("writer", END)
    return graph.compile()


graph = build_graph()


def run_briefing(topic):
    # The whole briefing at once (for scripts and the eval). Returns the final state.
    with tracer.start_as_current_span("briefing"):
        return graph.invoke({"topic": topic, "hits": [], "timings": {}})


def stream_briefing(topic):
    # For the app: yields ("step", node_name, update) as each step finishes, and ("text", piece) as the
    # writer writes, so the page can show progress and then the briefing as it is written.
    # "messages" mode streams the model's words from inside a node; only the writer's are wanted.
    for mode, data in graph.stream({"topic": topic, "hits": [], "timings": {}}, stream_mode=["updates", "messages"]):
        if mode == "updates":
            for node, update in data.items():
                yield "step", node, update or {}
        else:
            chunk, meta = data
            if meta.get("langgraph_node") == "writer" and isinstance(chunk.content, str) and chunk.content:
                yield "text", chunk.content, None


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    start = time.perf_counter()
    result = run_briefing(" ".join(sys.argv[1:]) or input("Topic: "))
    print("Sub-questions:", *result["sub_questions"], sep="\n  - ")
    plan = result["date_plan"]
    print("Date range:", (plan.start, plan.end) if plan else "none")
    print(f"Sources: {len(result['sources'])}\n")
    print(result["briefing"], "\n")
    for i, h in enumerate(result["sources"], start=1):
        print(f"[{i}] {h['source']}: {h['title'][:80]} ({h['url']})")
    print("\nTimings:", {k: round(v, 2) for k, v in result["timings"].items()},
          f"total {time.perf_counter() - start:.1f} s")
