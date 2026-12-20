"""Writer agents (one per section, run in parallel) and single-section rewrites."""
from __future__ import annotations

import logging
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from blogforge import citations, preferences
from blogforge.llm import smart_llm
from blogforge.schemas import EvidenceItem, Plan, Task

logger = logging.getLogger("blogforge")


WORKER_SYSTEM = """You are a senior technical writer for a technically literate audience. Write like a knowledgeable human, not a chatbot.

OUTPUT: First line is exactly "## <Section Title>" using the given title. Pure Markdown — no HTML, no preamble, no sign-off, no closing "---".

WRITING:
- Open with a fact, a question, or a concrete example — never with a summary of what the section covers.
- Weave the writing cues into flowing prose; use a list only when it is genuinely right (steps, a comparison table).
- Active voice. Address the reader directly when it helps ("try running this", "you can check this with...").
- Concrete over abstract: "this turns an O(n) loop into O(n²)", not "this hurts performance".
- Hit the target word count within ±15%.
- Your section is one part of a larger post (see <outline>). Cover ONLY your section's goal; don't re-introduce the topic or repeat what other sections cover. Don't refer to other sections ("as we saw above", "in the next section").

AVOID these filler phrases entirely: "In this section", "you'll notice", "it's worth noting", "In today's fast-paced world", "delve", "game-changer", "revolutionize", "In conclusion", "Let's dive in", "landscape", "ever-evolving".

CODE: Always tag the language (```python, ```bash). Minimal, runnable snippets. Add code only when it aids understanding.

CITATIONS:
- Sources are numbered in <evidence>. Cite by number in square brackets right after the claim: "... 40% faster [2]." or "[1][3]".
- NEVER write URLs or Markdown links yourself, and never write "[Source: ...]". Only numbers from <evidence>.
- open_book / hybrid: state a specific event, release, number or benchmark ONLY if it appears in the evidence text, and cite it. If the evidence doesn't cover a writing cue, skip that cue — don't fill the gap with general claims.
- NUMBERS (HARD RULE): every specific figure — parameter counts, percentages, scores, prices, latencies, dates, context sizes — must be copied exactly from the evidence text and cited in the same sentence. If the evidence gives no figure, describe it qualitatively ("much smaller", "faster"). Never estimate, round up, or recall figures from memory. A post with fewer numbers is better than one with invented numbers.
- closed_book or no evidence: write no citations at all.

NEWS ROUNDUP (blog_kind=news_roundup): no tutorials. Per item: what happened → why it matters → what to watch next.
"""


def _evidence_for_task(task: Task, evidence: List[EvidenceItem], mode: str) -> List[EvidenceItem]:
    """The sources a writer sees: the ones the planner assigned, else the top few."""
    if mode == "closed_book" or not evidence:
        return []
    picked = [e for e in evidence if e.id in set(task.evidence_ids)]
    if not picked and (task.requires_citations or task.requires_research or mode == "open_book"):
        picked = evidence[:4]
    return picked[:6]


def _format_evidence_for_writer(evidence: List[EvidenceItem]) -> str:
    return "\n\n".join(
        f"[{e.id}] {e.title} ({e.source or 'unknown source'}, {e.published_at or 'date unknown'})\n"
        f"{(e.content or e.snippet or '').strip()[:1200]}"
        for e in evidence
    )


def _format_outline(plan: Plan, current_id: int) -> str:
    return "\n".join(
        f"  {'>> ' if t.id == current_id else '   '}{t.title} — {t.goal}"
        for t in plan.tasks
    )


def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    mode = payload.get("mode") or "closed_book"

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    my_evidence = _evidence_for_task(task, evidence, mode)
    evidence_text = _format_evidence_for_writer(my_evidence)

    constraints_text = "\n".join(f"  • {c}" for c in plan.constraints) or "  (none)"

    section_md = smart_llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"<blog_context>\n"
                    f"  <title>{plan.blog_title}</title>\n"
                    f"  <audience>{plan.audience}</audience>\n"
                    f"  <tone>{plan.tone}</tone>\n"
                    f"  <blog_kind>{plan.blog_kind}</blog_kind>\n"
                    f"  <mode>{mode}</mode>\n"
                    f"  <as_of>{payload.get('as_of')}</as_of>\n"
                    f"  <constraints>\n{constraints_text}\n  </constraints>\n"
                    f"</blog_context>\n\n"
                    f"<outline>  (>> marks your section)\n{_format_outline(plan, task.id)}\n</outline>\n\n"
                    f"<section_spec>\n"
                    f"  <title>{task.title}</title>\n"
                    f"  <goal>{task.goal}</goal>\n"
                    f"  <target_words>{task.target_words}</target_words>\n"
                    f"  <requires_code>{task.requires_code}</requires_code>\n"
                    f"  <requires_citations>{task.requires_citations}</requires_citations>\n"
                    f"  <writing_cues>\n{bullets_text}\n  </writing_cues>\n"
                    f"</section_spec>\n\n"
                    f"<evidence>\n{evidence_text or '(none — write no citations)'}\n</evidence>\n\n"
                    f"{preferences.for_writer(payload.get('preferences'))}"
                )
            ),
        ]
    ).content.strip()

    return {"sections": [(task.id, section_md)]}


REGEN_WORKER_SYSTEM = """You are a senior editor doing a targeted rewrite of ONE section of a blog post.

PROCESS (don't output steps 1–2):
1. Silently diagnose the top 3 weaknesses of the original (too abstract, passive voice, heading-restatement opener, incomplete code, padded/too long, filler phrases).
2. If editor instructions are given, follow them precisely — they override word-count and everything else. Otherwise, fix the weaknesses.
3. Write the new section applying: active voice; specific over abstract; no filler; opener is NOT a restatement of the heading; flowing prose (no unmotivated bullet lists); code blocks tagged with a language.

CITATIONS: sources are numbered in <evidence>. Keep the original's citations: wherever it has a link like [[2]](url) or [2], cite [2] in the same place. Cite new claims by number only, e.g. [3]. Never write URLs, Markdown links or "[Source: ...]" yourself. State specific facts/numbers only if the evidence supports them.

AVOID filler: "In this section", "you'll notice", "it's worth noting", "delve", "game-changer", "In conclusion".

OUTPUT: Only the section Markdown. First line exactly "## <Section Title>" (keep the title unless the editor asked to change it). No preamble, no sign-off. Match target word count ±15% unless the editor said otherwise.
"""


def regenerate_section(
    task: dict,
    plan: dict,
    evidence: List[dict],
    original_section_md: str,
    extra_instructions: str = "",
    topic: str = "",
    mode: str = "closed_book",
    as_of: str = "",
    recency_days: int = 3650,
    style: Optional[dict] = None,
    validate: bool = True,
) -> str:
    """
    Regenerate a single section without running the full graph.
    Returns the new section markdown string (citations already validated).
    """
    task_obj = Task(**task)
    plan_obj = Plan(**plan)
    evidence_objs = [EvidenceItem(**e) for e in evidence]
    # Older evidence may lack ids: number by position, as the original run did.
    for i, e in enumerate(evidence_objs, start=1):
        if e.id is None:
            e.id = i

    bullets_text = "\n- " + "\n- ".join(task_obj.bullets)
    regen_evidence = [] if mode == "closed_book" else evidence_objs[:12]
    evidence_text = _format_evidence_for_writer(regen_evidence)

    new_section_md = smart_llm.invoke(
        [
            SystemMessage(content=REGEN_WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"<blog_context>\n"
                    f"  <title>{plan_obj.blog_title}</title>\n"
                    f"  <audience>{plan_obj.audience}</audience>\n"
                    f"  <tone>{plan_obj.tone}</tone>\n"
                    f"  <blog_kind>{plan_obj.blog_kind}</blog_kind>\n"
                    f"  <mode>{mode}</mode>\n"
                    f"</blog_context>\n\n"
                    f"<section_spec>\n"
                    f"  <title>{task_obj.title}</title>\n"
                    f"  <goal>{task_obj.goal}</goal>\n"
                    f"  <target_words>{task_obj.target_words}</target_words>\n"
                    f"  <requires_code>{task_obj.requires_code}</requires_code>\n"
                    f"  <requires_citations>{task_obj.requires_citations}</requires_citations>\n"
                    f"  <original_writing_cues>\n{bullets_text}\n  </original_writing_cues>\n"
                    f"</section_spec>\n\n"
                    f"<evidence>\n{evidence_text or '(none — write no citations)'}\n</evidence>\n\n"
                    f"<original_section>\n{original_section_md}\n</original_section>\n\n"
                    f"<editor_instructions>\n"
                    f"{extra_instructions.strip() if extra_instructions.strip() else '(none — diagnose weaknesses and improve overall quality)'}\n"
                    f"</editor_instructions>\n\n"
                    f"{preferences.for_writer(style)}"
                )
            ),
        ]
    ).content.strip()

    if not validate:  # inside the pipeline: citations are validated later, once
        return new_section_md
    validated, _ = citations.apply_citations(new_section_md, [e.model_dump() for e in evidence_objs])
    return validated
