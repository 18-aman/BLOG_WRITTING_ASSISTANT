"""Critic loop (LLM-as-judge): score every section, rewrite the weak ones.

    critique -> (any section < threshold and rounds left?) -> revise_sections -> critique
             -> otherwise merge_content

Rewritten sections go into state["revised"] (task id -> markdown) rather than
"sections", whose reducer appends: that would duplicate them.
"""
from __future__ import annotations

import logging
from typing import Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from blogforge import config
from blogforge.agents.writer import regenerate_section
from blogforge.llm import invoke_structured, smart_llm
from blogforge.schemas import State

logger = logging.getLogger("blogforge")


class SectionReview(BaseModel):
    task_id: int
    score: int = Field(..., description="1-10 overall quality.")
    issues: List[str] = Field(
        default_factory=list,
        description="Specific, fixable problems. Quote the problem phrase. Empty if none.",
    )


class Review(BaseModel):
    reviews: List[SectionReview] = Field(default_factory=list)


CRITIC_SYSTEM = """You are a demanding technical editor reviewing a draft blog post section by section. Each section was written separately from the outline.

Score each section 1-10 with this rubric:
- Accuracy (most important): every specific claim — names, products, hardware, versions, numbers, events — must be supported by the <sources> when sources are given. A claim the sources don't support is a serious issue: quote it.
- Goal: does it deliver its section goal from the outline?
- Repetition: does it repeat an explanation, definition or example from another section?
- Clarity: concrete, specific, readable; no filler or chatbot phrasing; code (if any) correct.

Scores: 9-10 publishable as is; 7-8 minor issues; 5-6 real problems; 1-4 wrong or unusable.
Issues must be specific and fixable, e.g. "Claims it runs on a Jetson Orin; no source mentions this — remove." Never vague ("could be better").
Return exactly one review for EVERY <section> in the draft, with task_id copied from the section's task_id attribute.
"""


def current_sections(state: State) -> Dict[int, str]:
    """Writer output with any critic rewrites applied, keyed by task id."""
    secs = {tid: md for tid, md in state.get("sections") or []}
    secs.update({int(k): v for k, v in (state.get("revised") or {}).items()})
    return dict(sorted(secs.items()))


def _sources_text(state: State) -> str:
    ev = state.get("evidence") or []
    if state.get("mode") == "closed_book" or not ev:
        return "(none: closed-book post; judge accuracy against well-established technical knowledge)"
    return "\n\n".join(f"[{e.id}] {e.title}\n{(e.content or e.snippet or '')[:1200]}" for e in ev)


def critique(state: State) -> dict:
    plan = state["plan"]
    secs = current_sections(state)
    outline = "\n".join(f"  task_id={t.id}: {t.title} — {t.goal}" for t in plan.tasks)
    body = "\n\n".join(f'<section task_id="{tid}">\n{md}\n</section>' for tid, md in secs.items())
    rnd = int(state.get("critic_round") or 0)
    messages = [
        SystemMessage(content=CRITIC_SYSTEM),
        HumanMessage(
            content=f"<outline>\n{outline}\n</outline>\n\n<sources>\n{_sources_text(state)}\n</sources>\n\n"
                    f"<draft>\n{body}\n</draft>"
        ),
    ]
    review = None
    for attempt in range(2):
        try:
            review = invoke_structured(
                Review,
                llm=smart_llm,
                messages=messages,
                nudge="Return valid Review JSON: a list 'reviews' of {task_id, score, issues}.",
            )
        except Exception:
            # The critic is a quality pass: a failure must not lose the post.
            logger.exception("Critic failed; continuing without review.")
            return {"reviews": {}, "critic_history": (state.get("critic_history") or [])}
        if len({r.task_id for r in review.reviews} & set(secs)) >= max(1, len(secs) // 2):
            break
        # valid JSON but (nearly) empty: ask once more, explicitly
        messages = messages + [HumanMessage(
            content=f"You returned reviews for {len(review.reviews)} of {len(secs)} sections. Return one review "
                    f"for EVERY section, task_ids {list(secs)}."
        )]

    reviews = {r.task_id: {"score": max(1, min(10, r.score)), "issues": r.issues}
               for r in review.reviews if r.task_id in secs}
    if len(reviews) < len(secs):
        logger.warning("Critic reviewed %d of %d sections (returned ids %s, expected %s).",
                       len(reviews), len(secs), [r.task_id for r in review.reviews], list(secs))
    scores = [r["score"] for r in reviews.values()]
    weak = sorted(t for t, r in reviews.items() if r["score"] < config.CRITIC_THRESHOLD)
    # None, not 0, when nothing was scored: a missing review is not a bad score
    entry = {"round": rnd, "avg": round(sum(scores) / len(scores), 2) if scores else None,
             "reviewed": len(reviews), "weak": weak}
    logger.info("Critic round %d: avg %s over %d sections, weak sections %s", rnd, entry["avg"], len(reviews), weak)
    return {"reviews": reviews, "critic_history": (state.get("critic_history") or []) + [entry]}


def route_after_critique(state: State) -> str:
    history = state.get("critic_history") or []
    weak = history[-1]["weak"] if history else []
    if weak and int(state.get("critic_round") or 0) < config.CRITIC_MAX_ROUNDS:
        return "revise_sections"
    return "merge_content"


def route_start(state: State) -> str:
    return "critique" if config.CRITIC_MAX_ROUNDS > 0 else "merge_content"


def revise_sections(state: State) -> dict:
    plan = state["plan"]
    secs = current_sections(state)
    reviews = state.get("reviews") or {}
    tasks = {t.id: t for t in plan.tasks}
    evidence = [e.model_dump() for e in state.get("evidence") or []]
    revised = dict(state.get("revised") or {})

    for tid in (state.get("critic_history") or [{}])[-1].get("weak", []):
        if tid not in tasks or tid not in secs:
            continue
        issues = reviews.get(tid, {}).get("issues") or ["Improve accuracy, specificity and clarity."]
        instructions = (
            "A reviewer found these problems. Fix every one of them, keep everything that is "
            "correct, and keep the section's citations:\n- " + "\n- ".join(issues)
        )
        try:
            revised[tid] = regenerate_section(
                task=tasks[tid].model_dump(),
                plan=plan.model_dump(),
                evidence=evidence,
                original_section_md=secs[tid],
                extra_instructions=instructions,
                topic=state["topic"],
                mode=state.get("mode", "closed_book"),
                as_of=state.get("as_of", ""),
                style=state.get("preferences"),
                validate=False,  # citations are validated once, after the editor
            )
        except Exception:
            logger.exception("Rewrite of section %s failed; keeping the original.", tid)

    return {"revised": revised, "critic_round": int(state.get("critic_round") or 0) + 1}


def critic_stats(state: State) -> dict:
    scored = [h["avg"] for h in state.get("critic_history") or [] if h.get("avg") is not None]
    return {
        "critic_score_first": scored[0] if scored else 0.0,
        "critic_score_final": scored[-1] if scored else 0.0,
        "sections_revised": len(state.get("revised") or {}),
    }
