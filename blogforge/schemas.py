"""Pydantic models passed between agents, and the LangGraph State."""
from __future__ import annotations

import operator
from typing import Annotated, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator


class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    # NOTE: no min_length/max_length here. Those become minItems/maxItems in the
    # JSON schema handed to Groq, and small models violate them constantly,
    # producing hard 400s. We normalize after the fact in the validator below.
    bullets: List[str] = Field(
        default_factory=list,
        description="Between 3 and 6 writing-cue bullets. Always provide at least 3.",
    )
    target_words: int = Field(..., description="Target words (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False
    evidence_ids: List[int] = Field(
        default_factory=list,
        description="Numbers of the evidence items this section should draw on. Empty if none.",
    )

    @field_validator("bullets")
    @classmethod
    def _normalize_bullets(cls, v: List[str]) -> List[str]:
        # Drop empties, guarantee at least 3, cap at 6.
        cleaned = [b.strip() for b in (v or []) if b and b.strip()]
        while len(cleaned) < 3:
            cleaned.append("Expand on the section's core idea with a concrete, specific example.")
        return cleaned[:6]


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    # SEO & meta
    meta_description: Optional[str] = Field(None, description="1-2 sentence SEO description.")
    seo_keywords: List[str] = Field(default_factory=list, description="5–10 target keywords.")
    tasks: List[Task]


class EvidenceItem(BaseModel):
    id: Optional[int] = None          # citation number, assigned in Python: [1], [2], ...
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None     # one key sentence (shown in the UI)
    content: Optional[str] = None     # longer page extract (given to the writers)
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


# The research filter may only KEEP or DROP results Tavily actually returned:
# it picks by number and never writes URLs, so it cannot invent a source.
class KeptSource(BaseModel):
    n: int = Field(..., description="The [n] number of a raw result to keep.")
    published_at: Optional[str] = Field(None, description="ISO YYYY-MM-DD if reliably known, else null.")
    key_point: str = Field("", description="The single most informative sentence, max 140 chars.")


class SourceSelection(BaseModel):
    keep: List[KeptSource] = Field(default_factory=list)


class BlogMetadata(BaseModel):
    word_count: int = 0
    reading_time_minutes: int = 0
    section_count: int = 0
    has_code: bool = False
    has_images: bool = False
    generated_at: str = ""
    sources_cited: int = 0
    links_removed: int = 0      # links the writers made up that were not in the sources
    editor_edits: int = 0
    critic_score_first: float = 0.0      # average section score before rewrites (1-10)
    critic_score_final: float = 0.0      # after rewrites
    sections_revised: int = 0
    facts_flagged: int = 0               # sentences with numbers no source contains
    facts_fixed: int = 0
    facts_removed: int = 0
    facts_unsupported_remaining: int = 0


# ---- Visual planning schemas ----
class VisualSpec(BaseModel):
    kind: Literal["diagram", "chart"]
    title: str = Field(..., description="Short title of the visual.")
    description: str = Field(
        ...,
        description="Diagram: every node and connection to draw. Chart: the metric, the items "
        "compared, and which evidence numbers to use.",
    )
    anchor: str = Field(
        "",
        description="A short verbatim phrase (5–12 words) copied EXACTLY from a body paragraph; "
        "the visual goes after that paragraph.",
    )
    alt: str = Field("", description="Alt text describing what the visual shows.")
    caption: str = Field("", description="One-sentence caption.")
    evidence_ids: List[int] = Field(default_factory=list, description="Charts: evidence items holding the numbers.")


class VisualPlan(BaseModel):
    visuals: List[VisualSpec] = Field(default_factory=list)


class ChartSeries(BaseModel):
    name: str
    values: List[float]


class ChartData(BaseModel):
    chart_type: Literal["bar", "barh", "line"] = "bar"
    title: str
    x_label: str = ""
    y_label: str = ""
    labels: List[str]
    series: List[ChartSeries]


class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int
    max_results_per_query: int

    # user choices: tone, audience, length, style_sample (all optional)
    preferences: dict
    review_outline: bool  # pause for human approval of the outline

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]

    # critic loop: rewritten sections replace the originals by task id
    revised: Dict[int, str]
    reviews: Dict[int, dict]     # task_id -> {"score": int, "issues": [...]}
    critic_round: int
    critic_history: List[dict]   # one entry per critique round: {"round", "avg", "weak"}

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str

    # quality passes
    editor_edits: int
    citation_stats: dict  # {"cited": [...ids], "links_removed": n, "invalid_ids": n}
    fact_stats: dict      # {"flagged", "fixed", "removed", "remaining"}
    references_md: str

    metadata: Optional[dict]  # BlogMetadata dict

    # where the blog was saved, e.g. outputs/how_btrees_work-20261220-153000
    output_dir: str
