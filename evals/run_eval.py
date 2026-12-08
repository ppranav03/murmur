"""Score the RAG pipeline on evals/eval_set.json.

Run from the project root:
    uv run python -m evals.run_eval --label dense              # retrieval metrics only (no model calls)
    uv run python -m evals.run_eval --label dense --answers    # also generate answers and judge them (uses Groq)

Results are saved to evals/results/<label>.json so each phase can be compared with the last.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import os

import psycopg
from pydantic import BaseModel, Field

from answer import answer, format_context
from llm import llm
from query import search_plan
from retrieve import retrieve

HERE = Path(__file__).parent
K = 5  # the number of chunks the answer step sees
# specific: one fact. topical: a subject spread over many posts. keyword: an exact name or number
# (word search should help). paraphrase: different wording from the source (meaning search should help).
# time: the question names a date. offtopic: not in the data, scored on refusing.
TYPES = ("specific", "topical", "keyword", "paraphrase", "time")

JUDGE_PROMPT = """You check an answer against the sources it was written from.
declines: true if the answer says the sources do not contain the information.
faithful: true if every factual claim in the answer is supported by the sources. An answer that declines is faithful.
unsupported: list any claims the sources do not support (empty if none)."""


class Judgement(BaseModel):
    declines: bool
    faithful: bool
    unsupported: list[str] = Field(default_factory=list)


judge = llm.with_structured_output(Judgement)


def with_retries(fn, attempts=3, delay=5):
    # Free-tier rate limits show up as errors; wait and try again
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(delay * attempt)


def matches(url, expected):
    return [e for e in expected if e in url]


def retrieval_scores(hits, expected):
    # hits are chunks, so one article can fill several slots
    first = next((i for i, h in enumerate(hits, start=1) if matches(h["url"], expected)), None)
    def recall(k):
        # Divide by min(expected, k): k chunks can show at most k posts, so a question with 8
        # expected posts is not marked down for a top 5 that physically cannot hold them all.
        found = {e for h in hits[:k] for e in matches(h["url"], expected)}
        return len(found) / min(len(expected), k)
    return {
        "hit@5": first is not None and first <= 5,
        "recall@5": recall(5),
        "recall@10": recall(10),
        "mrr": 1 / first if first else 0.0,
        "first_rank": first,
    }


def judge_answer(question, result):
    return with_retries(lambda: judge.invoke([
        ("system", JUDGE_PROMPT),
        ("user", f"Sources:\n\n{format_context(result['sources'])}\n\nQuestion: {question}\n\nAnswer: {result['answer']}"),
    ])).model_dump()


def percentile(values, p):
    values = sorted(values)
    return values[int(p * (len(values) - 1))]


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def run_question(item, with_answers, mode, rerank, max_df, rewrite):
    row = {"id": item["id"], "type": item["type"], "question": item["question"]}
    t = time.perf_counter()
    # rewrite: the planner's Groq call is timed as part of retrieval, so the latency comparison is fair
    plan = search_plan(item["question"]) if rewrite else None
    hits = retrieve(item["question"], k=10, mode=mode, rerank=rerank, max_df=max_df, plan=plan)
    row["retrieve_s"] = time.perf_counter() - t
    row["plan"] = plan.model_dump(mode="json") if plan else None
    if item["expected"]:
        row.update(retrieval_scores(hits, item["expected"]))
    if with_answers:
        t = time.perf_counter()
        result = with_retries(lambda: answer(item["question"], k=K, mode=mode, rerank=rerank, plan=plan))  # uses the default max_df
        row["answer_s"] = time.perf_counter() - t
        row["answer"] = result["answer"]
        row.update({f"judge_{k}": v for k, v in judge_answer(item["question"], result).items()})
        time.sleep(1)  # stay under the free-tier request rate
    return row


def summarize(rows, with_answers):
    summary = {"questions": len(rows)}
    scored = [r for r in rows if r["type"] != "offtopic"]
    for name, group in [("overall", scored)] + [(t, [r for r in scored if r["type"] == t]) for t in TYPES]:
        summary[name] = {
            "n": len(group),
            "hit@5": mean(r["hit@5"] for r in group),
            "recall@5": mean(r["recall@5"] for r in group),
            "recall@10": mean(r["recall@10"] for r in group),
            "mrr": mean(r["mrr"] for r in group),
        }
    times = [r["retrieve_s"] for r in rows]
    summary["retrieve_s"] = {"p50": percentile(times, 0.5), "p95": percentile(times, 0.95)}
    if with_answers:
        off = [r for r in rows if r["type"] == "offtopic"]
        times = [r["answer_s"] for r in rows]
        summary["answers"] = {
            "faithful": mean(r["judge_faithful"] for r in scored),
            "false_decline": mean(r["judge_declines"] for r in scored),
            "correct_refusal": mean(r["judge_declines"] for r in off),
            "answer_s_p50": percentile(times, 0.5),
            "answer_s_p95": percentile(times, 0.95),
        }
    return summary


def print_summary(summary):
    print(f"\n{'':10} {'n':>3} {'hit@5':>7} {'recall@5':>9} {'recall@10':>10} {'MRR':>6}")
    for name in ("overall",) + TYPES:
        s = summary[name]
        print(f"{name:10} {s['n']:>3} {s['hit@5']:>7.2f} {s['recall@5']:>9.2f} {s['recall@10']:>10.2f} {s['mrr']:>6.2f}")
    r = summary["retrieve_s"]
    print(f"\nRetrieval latency: p50 {r['p50']:.2f} s, p95 {r['p95']:.2f} s")
    if "answers" in summary:
        a = summary["answers"]
        print(f"Faithful answers: {a['faithful']:.0%}")
        print(f"Wrongly declined (on-topic): {a['false_decline']:.0%}")
        print(f"Correctly refused (off-topic): {a['correct_refusal']:.0%}")
        print(f"Answer latency: p50 {a['answer_s_p50']:.2f} s, p95 {a['answer_s_p95']:.2f} s")


def check_labels(items):
    # An expected fragment that matches no stored URL can never be found, so it would
    # silently count as a miss. Report those before scoring.
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        urls = [row[0] for row in conn.execute("select distinct url from documents")]
    bad = [(i["id"], e) for i in items for e in i["expected"] if not any(e in u for u in urls)]
    for qid, fragment in bad:
        print(f"WARNING: {qid} expects '{fragment}', which matches no stored post")
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="run", help="name for the results file")
    parser.add_argument("--answers", action="store_true", help="also generate and judge answers (uses Groq)")
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="dense", help="retrieval method to score")
    parser.add_argument("--rerank", action="store_true", help="rerank 30 candidates with a cross-encoder")
    parser.add_argument("--max-df", type=float, default=0.2,
                        help="hybrid only: ignore words found in more than this share of chunks (1.0 = keep all)")
    parser.add_argument("--rewrite", action="store_true",
                        help="rewrite each question into a search and date range first (uses Groq, one call per question)")
    args = parser.parse_args()

    items = json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))
    check_labels(items)
    rows = []
    for item in items:
        rows.append(run_question(item, args.answers, args.mode, args.rerank, args.max_df, args.rewrite))
        print(f"{item['id']} done", end="\r", flush=True)

    summary = summarize(rows, args.answers)
    print_summary(summary)

    out = HERE / "results" / f"{args.label}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(
        {"label": args.label, "mode": args.mode, "rerank": args.rerank, "max_df": args.max_df, "rewrite": args.rewrite,
         "date": datetime.now().isoformat(timespec="seconds"),
         "summary": summary, "rows": rows},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
