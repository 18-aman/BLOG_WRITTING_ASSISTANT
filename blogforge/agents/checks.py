"""Grounding checks: fix numbers no source supports, validate citations."""
from __future__ import annotations

import logging
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from blogforge import citations, grounding
from blogforge.llm import invoke_structured, smart_llm
from blogforge.schemas import State
from blogforge.textutil import tidy

logger = logging.getLogger("blogforge")


# ---- Fact check: numbers the sources don't support ----
class FactFix(BaseModel):
    id: int = Field(..., description="The id of the flagged sentence.")
    replacement: str = Field(..., description="Corrected sentence, or empty string to delete it.")


class FactFixPlan(BaseModel):
    fixes: List[FactFix] = Field(default_factory=list)


FACT_FIX_SYSTEM = """You are a fact checker. Each flagged sentence below contains numbers that appear in NONE of the sources, so they are probably made up.

For every flagged sentence return a fix, in this order of preference:
1. If the sources contain the correct figure, rewrite the sentence with the figure from the sources, and keep or add its citation marker like [2].
2. Otherwise REWRITE it without the unsupported specifics, keeping its point in qualitative terms ("much smaller", "well under a second", "several"), never inventing new numbers. This is the usual case: keep the sentence's meaning and the flow of the paragraph.
3. Only if the sentence's whole point is the unsupported number, return an empty replacement to delete it.
- Exception: if the number is standard technical knowledge, not a claim about the news, products, prices or benchmarks (e.g. "HTTP 404", "O(n²)", "64-bit", "768-dimensional BERT embeddings", "port 443"), return the sentence unchanged.
Keep the writing style. Use only the sources. Citation markers are numbers in square brackets like [2]; never write URLs.
"""

def verify_facts(state: State) -> dict:
    mode = state.get("mode", "closed_book")
    sources = [e.model_dump() for e in state.get("evidence", []) or []]
    md = state["merged_md"]
    if mode == "closed_book" or not sources:
        return {"fact_stats": {"flagged": 0, "fixed": 0, "removed": 0, "remaining": 0}}

    claims = grounding.find_unsupported(md, sources)
    if not claims:
        return {"fact_stats": {"flagged": 0, "fixed": 0, "removed": 0, "remaining": 0}}

    # the same sentence can appear in several sections: treat it as one claim
    unique = {}
    for c in claims:
        unique.setdefault(c.sentence, c)
    claims = list(unique.values())[:30]
    flagged = "\n".join(
        f"<sentence id=\"{i}\" unsupported=\"{', '.join(c.numbers)}\">{c.sentence}</sentence>"
        for i, c in enumerate(claims)
    )
    source_text = "\n\n".join(
        f"[{s['id']}] {s['title']}\n{(s.get('content') or s.get('snippet') or '')[:1200]}" for s in sources
    )
    try:
        plan = invoke_structured(
            FactFixPlan,
            llm=smart_llm,
            messages=[
                SystemMessage(content=FACT_FIX_SYSTEM),
                HumanMessage(content=f"<sources>\n{source_text}\n</sources>\n\n<flagged>\n{flagged}\n</flagged>"),
            ],
            nudge="Return valid FactFixPlan JSON: a list 'fixes' of {id, replacement}.",
        )
        fixes = {f.id: f.replacement.strip() for f in plan.fixes}
    except Exception:
        logger.exception("Fact-fix pass failed; removing flagged sentences instead.")
        fixes = {}

    fixed = removed = kept = 0
    for i, c in enumerate(claims):
        if c.sentence not in md:
            continue
        new = fixes.get(i)
        if new is not None and new == c.sentence:
            kept += 1  # judged standard technical knowledge (counted, visible in stats)
            continue
        # Accept a rewrite only if it is itself supported; otherwise delete.
        still_bad = grounding.find_unsupported(new, sources) if new else []
        if new and not still_bad:
            md = md.replace(c.sentence, new)  # every copy
            fixed += 1
        else:
            reason = ("no fix returned" if new is None else "fixer deleted it" if not new
                      else f"rewrite still unsupported {still_bad[0].numbers}")
            logger.info("Fact check removed sentence (%s): %s", reason, c.sentence[:120])
            md = md.replace(c.sentence, "")
            removed += 1

    md = tidy(md)
    remaining = len(grounding.find_unsupported(md, sources))
    stats = {"flagged": len(claims), "fixed": fixed, "removed": removed,
             "kept_as_general_knowledge": kept, "remaining": remaining}
    logger.info("Fact check: %s", stats)
    return {"merged_md": md, "fact_stats": stats}


def validate_citations(state: State) -> dict:
    """Turn [n] into real links and delete links to non-sources. The References
    section is built here but appended last (after images are placed)."""
    sources = [e.model_dump() for e in state.get("evidence", []) or []]
    md, report = citations.apply_citations(state["merged_md"], sources)
    refs = citations.references_section(sources, report.cited_ids)
    if report.links_removed or report.invalid_ids or report.fake_markers_removed:
        logger.info("Citations cleaned: %s", report.as_dict())
    return {"merged_md": md, "citation_stats": report.as_dict(), "references_md": refs}
