"""Merge the sections, then a copy-edit pass of safe, targeted edits."""
from __future__ import annotations

import logging
import re
from typing import List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from blogforge.agents.critic import current_sections
from blogforge.llm import invoke_structured, smart_llm
from blogforge.schemas import State
from blogforge.textutil import tidy

logger = logging.getLogger("blogforge")


def merge_content(state: State) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("merge_content called without plan.")
    # writer output with critic rewrites applied, in outline order
    body = "\n\n".join(current_sections(state).values()).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}


# ---- Editor pass ----
class Edit(BaseModel):
    find: str = Field(..., description="Exact text copied verbatim from the post (one sentence or phrase).")
    replace: str = Field(..., description="The improved text.")
    reason: str = Field("", description="Very short reason.")


class EditPlan(BaseModel):
    edits: List[Edit] = Field(default_factory=list)


EDITOR_SYSTEM = """You are the final copy editor of a blog post whose sections were written separately by different writers. Make it read as ONE coherent piece.

Find and fix, in priority order:
1. Repetition across sections: the same definition, explanation, example or opener phrasing appearing more than once. Rewrite or cut the later occurrence.
2. Filler and chatbot phrasing: "you'll notice", "it's worth noting", "In today's...", "delve", "game-changer", "In conclusion", "Let's dive in".
3. Abrupt jumps: where a section starts with no link to the previous one, rewrite its first sentence to connect them.
4. Inconsistent terms (e.g. "B-tree" vs "Btree") — pick one.

Return a list of targeted edits (at most 15). Each edit:
- find: text copied EXACTLY, character for character, from the post. Keep it short (one sentence or less) and make sure it appears only once.
- replace: the improved text. To delete, return an empty string.
RULES: never edit headings (lines starting with #), code blocks, or image lines. Keep every citation marker like [2] exactly as is — if find contains [2], replace must contain [2] too. Don't change facts or numbers. If the post is already clean, return an empty list.
"""

_MARKER_RE = re.compile(r"\[\d{1,3}\]")


def _apply_edits(md: str, edits: List[Edit]) -> Tuple[str, int]:
    """Apply only edits that are safe: exact single match, not in code or headings,
    and no citation markers lost."""
    applied = 0
    for ed in edits:
        find = ed.find
        if not find or not find.strip() or "```" in find or md.count(find) != 1:
            continue
        line_start = md.rfind("\n", 0, md.find(find)) + 1
        if md[line_start:].lstrip().startswith(("#", "![")):
            continue
        if sorted(_MARKER_RE.findall(find)) != sorted(_MARKER_RE.findall(ed.replace)):
            continue  # would drop or invent citations
        code_spans = [(m.start(), m.end()) for m in re.finditer(r"```.*?```", md, re.DOTALL)]
        pos = md.find(find)
        if any(a <= pos < b for a, b in code_spans):
            continue
        md = md.replace(find, ed.replace, 1)
        applied += 1
    return tidy(md), applied


def edit_post(state: State) -> dict:
    md = state["merged_md"]
    try:
        plan = invoke_structured(
            EditPlan,
            llm=smart_llm,
            messages=[
                SystemMessage(content=EDITOR_SYSTEM),
                HumanMessage(content=f"<post>\n{md}\n</post>"),
            ],
            nudge="Return valid EditPlan JSON: a list 'edits' of {find, replace, reason}.",
        )
    except Exception:
        # The editor is a polish step: never lose a finished blog because of it.
        logger.exception("Editor pass failed; keeping the unedited post.")
        return {"editor_edits": 0}
    edited, applied = _apply_edits(md, plan.edits[:15])
    logger.info("Editor: %d of %d proposed edits applied.", applied, len(plan.edits))
    return {"merged_md": edited, "editor_edits": applied}
