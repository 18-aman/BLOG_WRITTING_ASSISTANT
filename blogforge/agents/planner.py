"""Planner agent (outline + evidence per section) and the fan-out to writers."""
from __future__ import annotations

from langgraph.types import Send

import logging
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage

from blogforge.llm import invoke_structured, smart_llm
from blogforge.schemas import EvidenceItem, Plan, State

logger = logging.getLogger("blogforge")


ORCH_SYSTEM = """You are the editorial director of a technical blog pipeline. Produce the master outline (6–8 tasks) that parallel writers will write. Each writer only sees its own task plus this outline, so make each task self-contained and non-overlapping.

STRUCTURE:
1. Opening (150–200w): hook with a problem/stat/question; state what the reader gains; create tension, don't summarize.
2–6. Body (200–450w each): one focused idea per section; escalate foundational → advanced; no two sections cover the same point.
Optional N-1. Practical/code (250–400w): a runnable example or step-by-step.
N. Closing (150–200w): synthesize; end with a call to action or open question.

SECTION TITLES (HARD RULE): titles are the final, reader-facing headings that will appear in the published post. Specific and descriptive, 3–9 words. NEVER include structural labels or instructions: no "Intro", "Introduction –", "Body", "Section 2", "Conclusion –", "Hook the reader". Good: "Why Full Table Scans Stop Scaling". Bad: "Intro – Hook the reader with the indexing problem".

BULLET COUNT (HARD RULE): every task MUST have 3–6 bullets, never fewer than 3.
BULLET QUALITY: bullets are writing cues (mini-instructions), not headings. Good: "Explain why naive concatenation in a loop is O(n²) and show the fix." Bad: "Performance."

EVIDENCE: evidence items are numbered [1], [2], ... For every section that states facts, news, numbers or benchmarks, set evidence_ids to the numbers it should use and set requires_citations=true. Spread the evidence so each relevant item is used by at least one section. Never plan a claim that no evidence supports in open_book/hybrid mode.

TITLE/SEO: blog_title specific and benefit-driven, 50–70 chars, no clickbait. meta_description 140–155 chars with the primary keyword. seo_keywords: 6–10 head + long-tail terms.

MODES:
- closed_book: first-principles bullets, no evidence, evidence_ids empty.
- hybrid: mark tool/model/benchmark sections requires_research=True, requires_citations=True, with evidence_ids.
- open_book: blog_kind MUST be "news_roundup"; each body section = one news item backed by its evidence_ids (summarize → significance → open questions); no how-to sections. If evidence is thin, plan fewer sections rather than inventing items.
"""


def _format_evidence_for_planner(evidence: List[EvidenceItem]) -> str:
    return "\n".join(
        f"  [{e.id}] {e.title} | {e.published_at or 'date unknown'} | {e.source or ''}\n"
        f"       {e.snippet or '(no summary)'}"
        for e in evidence
    ) or "  (none)"


def orchestrator_node(state: State) -> dict:
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])

    forced_kind = "news_roundup" if mode == "open_book" else None

    plan = invoke_structured(
        Plan,
        llm=smart_llm,
        messages=[
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"<request>\n"
                    f"  <topic>{state['topic']}</topic>\n"
                    f"  <mode>{mode}</mode>\n"
                    f"  <as_of>{state['as_of']}</as_of>\n"
                    f"  <recency_days>{state['recency_days']}</recency_days>\n"
                    f"  {'<force_kind>news_roundup</force_kind>' if forced_kind else ''}\n"
                    f"</request>\n\n"
                    f"<evidence>\n{_format_evidence_for_planner(evidence)}\n</evidence>"
                )
            ),
        ],
        nudge="Your previous output was rejected by schema validation. Regenerate the "
              "FULL Plan and make sure EVERY task has between 3 and 6 bullets (never "
              "fewer than 3), and that blog_kind is one of: explainer, tutorial, "
              "news_roundup, comparison, system_design.",
    )
    if forced_kind:
        plan.blog_kind = "news_roundup"

    # Keep only evidence ids that exist.
    valid_ids = {e.id for e in evidence}
    for t in plan.tasks:
        t.evidence_ids = [i for i in t.evidence_ids if i in valid_ids]

    return {"plan": plan}


def fanout(state: State):
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]
