"""Router agent: does this topic need web research, and how recent?"""
from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from blogforge.llm import invoke_structured
from blogforge.schemas import RouterDecision, State

logger = logging.getLogger("blogforge")


ROUTER_SYSTEM = """You are the router of a technical blog pipeline. Decide how much real-time web research is needed before writing.

MODES:
- closed_book (needs_research=false): timeless concepts — algorithms, language features, design patterns, math, foundational CS, well-established frameworks. Hasn't changed in 12+ months. e.g. "explain async/await", "how a B-tree works".
- hybrid (needs_research=true): evergreen core but evolving examples/benchmarks/tooling. e.g. "best vector databases 2024", "Rust vs Go today".
- open_book (needs_research=true): explicitly time-bound — "latest", "this week", recent funding/launch/policy, breaking changes. Would be stale without today's data. e.g. "AI news this week".

SIGNAL WORDS pushing to open_book: latest, this week, today, recent, new, just released, breaking, roundup, recap, news, a specific year, just announced.

QUERIES (if needs_research=true): 4–8 queries, each a distinct sub-angle, specific, max 8 words. open_book: ≥3 queries include the as-of year or "this week". hybrid: 2 foundational + 3–4 current-state.
"""


def router_node(state: State) -> dict:
    decision = invoke_structured(
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
        ],
        nudge="Your previous output was rejected by schema validation. "
              "Return a valid RouterDecision: mode must be exactly one of "
              "'closed_book', 'hybrid', or 'open_book'.",
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
        "max_results_per_query": max(3, min(int(decision.max_results_per_query or 5), 6)),
    }


def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"
