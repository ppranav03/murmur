"""Find the date range a question asks about, so the search can be limited to it.

Example: "What happened with OpenAI last week?" is searched as typed, but only over the last 7 days.
Only questions that mention a time call the model; the rest are searched with no date range.
"""
import re
import sys
import time
from datetime import date, datetime, time as clock_time, timedelta, timezone

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from llm import llm


class SearchPlan(BaseModel):
    search: str = Field(description="The question as a short keyword search: names and key terms, no filler words")
    start: date | None = Field(default=None, description="First day to search, only if the question names a time")
    end: date | None = Field(default=None, description="Last day to search (inclusive), only if the question names a time")

    def bounds(self):
        # The date range as UTC datetimes: (since, until). until is exclusive, so adding one day
        # makes the last day count in full. Returns (None, None) when the question names no dates.
        if self.start is None:
            return None, None
        since = datetime.combine(self.start, clock_time.min, tzinfo=timezone.utc)
        until = None
        if self.end is not None:
            until = datetime.combine(self.end, clock_time.min, tzinfo=timezone.utc) + timedelta(days=1)
        return since, until


planner = llm.with_structured_output(SearchPlan)

PLAN_PROMPT = """You prepare a search over recent tech news and social posts. Today is {today}.
1. search: rewrite the question as a short keyword search. Keep names, products and key terms.
   Drop filler words such as "what", "happened" or "tell me".
2. start and end: only if the question names a time ("last week", "on November 28", "this month"),
   give the first and last day it covers, as YYYY-MM-DD. Use today's date to work out the year.
   If the question names no time, leave both null."""


# Words that suggest the question is about a particular time. A cheap check, so most questions skip
# the model call. A miss just means no date filter (the old behaviour); a false alarm (like "may" used
# as a verb) only costs one model call, which then returns no dates.
MONTHS = ("january|february|march|april|may|june|july|august|september|october|november|december"
          "|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
TIME_PATTERN = re.compile(
    rf"\b(?:{MONTHS}|{WEEKDAYS}|today|tonight|yesterday|weekend"
    r"|(?:this|last|past|previous)\s+(?:week|month|year|few\s+days|\d+\s+days)"
    r"|\d+\s+(?:days?|weeks?|months?)\s+ago"
    r"|\d{1,2}/\d{1,2}|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def mentions_time(question):
    return bool(TIME_PATTERN.search(question))


def search_plan(question, attempts=3, delay=5):
    # Returns None when the question mentions no time (no model call, no date filter).
    # Free-tier rate limits show up as errors; wait and try again. If it still fails, search the
    # question exactly as typed with no date range, so the answer step can still run.
    if not mentions_time(question):
        return None
    for attempt in range(1, attempts + 1):
        try:
            plan = planner.invoke([
                ("system", PLAN_PROMPT.format(today=date.today().isoformat())),
                ("user", question),
            ])
            break
        except Exception as e:
            if attempt == attempts:
                print(f"Could not plan the search, using the question as typed: {e}", file=sys.stderr)
                return SearchPlan(search=question)
            time.sleep(delay * attempt)
    if not plan.search.strip():
        plan.search = question
    if plan.start and plan.end and plan.end < plan.start:
        plan.start = plan.end = None  # a backwards range would match nothing, so ignore the dates
    return plan
