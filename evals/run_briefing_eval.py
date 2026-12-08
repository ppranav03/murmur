"""Score the briefing agent (briefing.py) on evals/briefing_topics.json.

Run from the project root:
    uv run python -m evals.run_briefing_eval

For each topic it makes a briefing, then the same judge as the answer eval checks every claim against the
briefing's sources. Results are saved to evals/results/<label>.json.
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from answer import voice
from briefing import run_briefing
from evals.run_eval import judge_answer, mean, percentile
from query import mentions_time

HERE = Path(__file__).parent


def citation_numbers(text):
    return [int(n) for n in re.findall(r"\[(\d+)\]", text)]


def score_briefing(item, result, seconds):
    text, sources = result["briefing"], result["sources"]
    cited = set(citation_numbers(text))
    # Sections are the "#### ..." parts. "Open questions" lists unknowns, so it isn't expected to cite.
    sections = [s for s in re.split(r"\n#{4}\s+", text)[1:] if not s.lower().startswith("open questions")]
    voices = [voice(h) for h in sources]
    timings = result["timings"]
    research = [v for k, v in timings.items() if k.startswith("researcher")]
    row = {
        "id": item["id"], "topic": item["topic"], "status": "ok", "seconds": seconds,
        "planner_s": timings.get("planner"), "research_s": max(research) if research else None,
        "writer_s": timings.get("writer"),
        "model_calls": 2 + mentions_time(item["topic"]),  # planner + writer, plus the date planner if needed
        "sub_questions": result["sub_questions"],
        "dates": [str(d) for d in (result["date_plan"].start, result["date_plan"].end)] if result["date_plan"] else None,
        "sources": len(sources), "press": voices.count("press"), "people": voices.count("people"),
        "sources_cited": len(cited & set(range(1, len(sources) + 1))) / len(sources) if sources else 0.0,
        "bad_citations": len([n for n in cited if not 1 <= n <= len(sources)]),  # numbers with no such source
        "sections": len(sections),
        "sections_cited": mean(bool(citation_numbers(s)) for s in sections),
        "briefing": text,
    }
    judgement = judge_answer(item["topic"], {"sources": sources, "answer": text})
    row.update({f"judge_{k}": v for k, v in judgement.items()})
    return row


def summarize(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    times = [r["seconds"] for r in ok]
    return {
        "topics": len(rows),
        "failures": len(rows) - len(ok),
        "faithful": mean(r["judge_faithful"] for r in ok),
        "unsupported_per_briefing": mean(len(r["judge_unsupported"]) for r in ok),
        "sources": mean(r["sources"] for r in ok),
        "people_share": mean(r["people"] / r["sources"] for r in ok if r["sources"]),
        "sources_cited": mean(r["sources_cited"] for r in ok),
        "sections_cited": mean(r["sections_cited"] for r in ok),
        "bad_citations": sum(r["bad_citations"] for r in ok),
        "model_calls": mean(r["model_calls"] for r in ok),
        "seconds_p50": percentile(times, 0.5) if times else None,
        "seconds_p95": percentile(times, 0.95) if times else None,
        "planner_s_p50": percentile([r["planner_s"] for r in ok], 0.5) if ok else None,
        "research_s_p50": percentile([r["research_s"] for r in ok], 0.5) if ok else None,
        "writer_s_p50": percentile([r["writer_s"] for r in ok], 0.5) if ok else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="p8-briefing", help="name for the results file")
    parser.add_argument("--pause", type=float, default=10, help="seconds between topics, to stay under Groq's free-tier limits")
    args = parser.parse_args()

    items = json.loads((HERE / "briefing_topics.json").read_text(encoding="utf-8"))
    rows = []
    for item in items:
        start = time.perf_counter()
        try:
            result = run_briefing(item["topic"])
            rows.append(score_briefing(item, result, time.perf_counter() - start))
        except Exception as e:
            rows.append({"id": item["id"], "topic": item["topic"], "status": "failed", "error": f"{type(e).__name__}: {e}"})
        r = rows[-1]
        print(f"{item['id']} {r['status']}: " + (
            f"{r['seconds']:.1f} s, {r['sources']} sources ({r['people']} people), faithful={r['judge_faithful']}, "
            f"unsupported={len(r['judge_unsupported'])}" if r["status"] == "ok" else r["error"]), flush=True)
        time.sleep(args.pause)

    summary = summarize(rows)
    print("\n" + "\n".join(f"{k:>26}: {round(v, 3) if isinstance(v, float) else v}" for k, v in summary.items()))
    out = HERE / "results" / f"{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "date": datetime.now().isoformat(timespec="seconds"),
                               "summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
