from __future__ import annotations

import hashlib
import json
import logging
import operator
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated, Tuple

from pydantic import BaseModel, Field, field_validator

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

import urllib.parse
import urllib.request

import config  # loads .env

# Groq raises BadRequestError (HTTP 400) when a structured-output tool call
# fails its server-side JSON-schema validation. Import it so we can retry.
try:
    from groq import BadRequestError as GroqBadRequestError  # type: ignore
except Exception:  # pragma: no cover - fallback if SDK layout changes
    GroqBadRequestError = Exception  # type: ignore

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

import citations
import grounding
import visuals

# Errors that mean "the model's structured output was malformed": worth a retry.
_RETRYABLE_STRUCTURED_ERRORS = (GroqBadRequestError, OutputParserException, ValidationError, ValueError)

logger = logging.getLogger("blogforge")

# ============================================================
# Blog Writer (Router → (Research?) → Orchestrator → Workers → ReducerWithImages)
#
#   - Two model tiers (config.FAST_MODEL / config.SMART_MODEL): cheap fast model
#     for routing/filtering/image planning, stronger model for planning/writing.
#   - Task.bullets carries no min/max in the JSON schema (small models violate
#     them and cause 400s); a Pydantic validator normalizes to 3–6 client-side.
#   - All structured-output calls go through _invoke_structured(), which retries
#     with a corrective nudge on a schema-validation failure.
#   - max_retries backs off and retries 429 rate-limit errors.
#   - Visuals: diagrams are Mermaid code (syntax errors fed back to the model),
#     charts are drawn from source numbers only; anchors placed in Python.
#   - Each blog is saved in its own folder: outputs/<slug>-<timestamp>/.
#   - DEV_CACHE=1 answers repeated LLM and Tavily calls from a local cache.
# ============================================================


# -----------------------------
# 1) Schemas
# -----------------------------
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

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]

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


# -----------------------------
# 2) LLM
# -----------------------------
def _make_llm(model: str):
    kwargs: dict = {"max_retries": config.LLM_MAX_RETRIES}
    if config.REASONING_EFFORT:
        kwargs["reasoning_effort"] = config.REASONING_EFFORT
    return init_chat_model(model, model_provider=config.LLM_PROVIDER, **kwargs)


# max_retries: on a 429 (tokens-per-minute limit) the SDK waits out the
# Retry-After and retries instead of crashing the run.
fast_llm = _make_llm(config.FAST_MODEL)    # router, research filter, image planning
smart_llm = _make_llm(config.SMART_MODEL)  # planner, section writers, rewrites

if config.DEV_CACHE:
    from langchain_core.globals import set_llm_cache
    from langchain_community.cache import SQLiteCache

    config.CACHE_DIR.mkdir(exist_ok=True)
    set_llm_cache(SQLiteCache(database_path=str(config.CACHE_DIR / "llm_cache.db")))
    logger.info("DEV_CACHE on: LLM responses are cached in %s", config.CACHE_DIR)


def _invoke_structured(
    schema,
    messages,
    *,
    llm=None,
    nudge: Optional[str] = None,
    retries: int = 3,
):
    """
    Call llm.with_structured_output(schema), retrying when the output fails
    schema validation (Groq's server-side 400, or client-side parsing). On retry
    we append a corrective message that includes the actual error, so the model
    can fix the specific problem. (429 rate-limit retries are handled lower down
    by the SDK via max_retries.) Defaults to the fast model.
    """
    runner = (llm or fast_llm).with_structured_output(schema, method=config.STRUCTURED_METHOD)
    base_messages = list(messages)
    last_err: Optional[Exception] = None

    for attempt in range(retries):
        msgs = base_messages
        if attempt > 0:
            fix = nudge or f"Your previous output was rejected. Return valid {schema.__name__} JSON."
            msgs = base_messages + [HumanMessage(content=f"{fix}\nError was: {str(last_err)[:400]}")]
        try:
            result = runner.invoke(msgs)
            if result is None:  # some providers return None when parsing fails
                raise ValueError("model returned no structured output")
            return result
        except _RETRYABLE_STRUCTURED_ERRORS as e:  # type: ignore
            last_err = e
            logger.warning("%s attempt %d failed: %s", schema.__name__, attempt + 1, str(e)[:200])
            time.sleep(0.5 * (attempt + 1))

    raise last_err if last_err else RuntimeError("structured call failed")


# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """You are the router of a technical blog pipeline. Decide how much real-time web research is needed before writing.

MODES:
- closed_book (needs_research=false): timeless concepts — algorithms, language features, design patterns, math, foundational CS, well-established frameworks. Hasn't changed in 12+ months. e.g. "explain async/await", "how a B-tree works".
- hybrid (needs_research=true): evergreen core but evolving examples/benchmarks/tooling. e.g. "best vector databases 2024", "Rust vs Go today".
- open_book (needs_research=true): explicitly time-bound — "latest", "this week", recent funding/launch/policy, breaking changes. Would be stale without today's data. e.g. "AI news this week".

SIGNAL WORDS pushing to open_book: latest, this week, today, recent, new, just released, breaking, roundup, recap, news, a specific year, just announced.

QUERIES (if needs_research=true): 4–8 queries, each a distinct sub-angle, specific, max 8 words. open_book: ≥3 queries include the as-of year or "this week". hybrid: 2 foundational + 3–4 current-state.
"""


def router_node(state: State) -> dict:
    decision = _invoke_structured(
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


# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _tavily_cache_path(query: str, max_results: int, topic: str, time_range: Optional[str]) -> Path:
    key = hashlib.sha256(f"{query}|{max_results}|{topic}|{time_range}".encode("utf-8")).hexdigest()[:24]
    return config.CACHE_DIR / "tavily" / f"{key}.json"


def _tavily_search(
    query: str,
    max_results: int = 5,
    *,
    topic: str = "general",
    time_range: Optional[str] = None,
) -> List[dict]:
    """
    topic="news" makes Tavily return publish dates and recent articles;
    time_range ("day" | "week" | "month" | "year") filters on Tavily's side.
    search_depth="advanced" returns the most relevant chunks of each page.
    """
    if not os.getenv("TAVILY_API_KEY"):
        logger.warning("TAVILY_API_KEY is not set; skipping web research.")
        return []

    cache_path = _tavily_cache_path(query, max_results, topic, time_range)
    if config.DEV_CACHE and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    try:
        from langchain_tavily import TavilySearch  # type: ignore

        kwargs: dict = {"max_results": max_results, "topic": topic, "search_depth": "advanced"}
        if time_range:
            kwargs["time_range"] = time_range
        results = TavilySearch(**kwargs).invoke({"query": query})
        if isinstance(results, dict):
            results = results.get("results", [])

        out: List[dict] = []
        for r in results or []:
            content = (r.get("content") or r.get("snippet") or "").strip()
            url = r.get("url") or ""
            out.append(
                {
                    "title": (r.get("title") or "")[:160],
                    "url": url,
                    "content": content[:1200],
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source") or urllib.parse.urlparse(url).netloc.removeprefix("www."),
                }
            )
        if config.DEV_CACHE:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(out), encoding="utf-8")
        return out
    except Exception:
        # Don't fail the whole blog on one bad query, but make it visible.
        logger.exception("Tavily search failed for query %r", query)
        return []


def _iso_to_date(s: Optional[str]) -> Optional[date]:
    """Accepts ISO dates and Tavily's RFC-2822 style ('Mon, 14 Dec 2026 10:00:00 GMT')."""
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        pass
    try:
        from email.utils import parsedate_to_datetime

        return parsedate_to_datetime(s).date()
    except Exception:
        return None


RESEARCH_SYSTEM = """You are a research quality filter for a technical blog pipeline. You get numbered web results. Choose the ones worth citing.

KEEP (in this priority): official docs/changelogs/release notes; papers/preprints; primary announcements (company engineering blogs, official press); reputable tech publications; pages whose text is specific and on-topic.

DROP: SEO-farm/thin content; off-topic results; near-duplicates of a better result; pages whose text has no concrete facts.

For each result you keep return:
- n: its number exactly as given (you can only choose from the list; never invent sources)
- published_at: ISO YYYY-MM-DD only if the date is given or clearly stated in the text, else null. Never guess.
- key_point: the single most informative sentence from its text (max 140 chars), no marketing language.

Keep at most 12. Order them best first.
"""


def research_node(state: State) -> dict:
    mode = state.get("mode", "hybrid")
    queries = (state.get("queries") or [])[:8]  # cap queries
    per_query = int(state.get("max_results_per_query") or 4)

    if mode == "open_book":
        # news search returns publish dates; "week"/"month" filters at the source
        topic, time_range = "news", ("week" if int(state.get("recency_days", 7)) <= 7 else "month")
    else:
        topic, time_range = "general", None

    raw: List[dict] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=per_query, topic=topic, time_range=time_range))

    # Deduplicate by URL before sending to the LLM
    seen_urls: set = set()
    candidates: List[dict] = []
    for r in raw:
        key = citations.normalize_url(r.get("url", ""))
        if key and key not in seen_urls and r.get("content"):
            seen_urls.add(key)
            candidates.append(r)
    candidates = candidates[:20]

    if not candidates:
        logger.warning("Research found no usable results for %d queries.", len(queries))
        return {"evidence": []}

    listing = "\n\n".join(
        f"[{i}] {r['title']}\n    url: {r['url']}\n    date: {r.get('published_at') or 'unknown'}\n"
        f"    text: {r['content'][:400]}"
        for i, r in enumerate(candidates, start=1)
    )

    selection = _invoke_structured(
        SourceSelection,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"<topic>{state['topic']}</topic>\n<as_of>{state['as_of']}</as_of>\n\n"
                    f"<results>\n{listing}\n</results>"
                )
            ),
        ],
        nudge="Return valid SourceSelection JSON: a list 'keep' of objects with n (a result "
              "number from the list), published_at (YYYY-MM-DD or null) and key_point.",
    )

    cutoff = None
    if mode == "open_book":
        cutoff = date.fromisoformat(state["as_of"]) - timedelta(days=int(state["recency_days"]))

    evidence: List[EvidenceItem] = []
    used: set = set()
    for k in selection.keep:
        if not (1 <= k.n <= len(candidates)) or k.n in used:
            continue  # the model can only pick real results
        used.add(k.n)
        r = candidates[k.n - 1]
        pub = _iso_to_date(r.get("published_at")) or _iso_to_date(k.published_at)
        # Drop items that are dated and too old. Undated items are kept and
        # shown as "date unknown": dropping them emptied whole news blogs.
        if cutoff and pub and pub < cutoff:
            continue
        evidence.append(
            EvidenceItem(
                title=r["title"],
                url=r["url"],
                published_at=pub.isoformat() if pub else None,
                snippet=(k.key_point or r["content"][:200]).strip(),
                content=r["content"],
                source=r.get("source"),
            )
        )
        if len(evidence) >= 12:
            break

    # Fallback: if the filter kept nothing, use the top raw results rather
    # than letting the writers work with no sources at all.
    if not evidence:
        logger.warning("Research filter kept no sources; falling back to top raw results.")
        for r in candidates[:6]:
            pub = _iso_to_date(r.get("published_at"))
            if cutoff and pub and pub < cutoff:
                continue
            evidence.append(
                EvidenceItem(
                    title=r["title"], url=r["url"], published_at=pub.isoformat() if pub else None,
                    snippet=r["content"][:200], content=r["content"], source=r.get("source"),
                )
            )

    for i, e in enumerate(evidence, start=1):
        e.id = i  # the citation numbers writers will use

    return {"evidence": evidence}


# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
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

    plan = _invoke_structured(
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


# -----------------------------
# 6) Fanout
# -----------------------------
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


# -----------------------------
# 7) Worker
# -----------------------------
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
                    f"<evidence>\n{evidence_text or '(none — write no citations)'}\n</evidence>"
                )
            ),
        ]
    ).content.strip()

    return {"sections": [(task.id, section_md)]}


# -----------------------------
# 7b) Standalone Section Regeneration
# Called directly from UI — bypasses the full graph.
# -----------------------------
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
                    f"</editor_instructions>"
                )
            ),
        ]
    ).content.strip()

    validated, _ = citations.apply_citations(new_section_md, [e.model_dump() for e in evidence_objs])
    return validated


# ============================================================
# 8) Reducer (subgraph)
#    merge_content -> edit_post -> validate_citations
#    -> plan_visuals -> build_and_place_visuals
# ============================================================
def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def merge_content(state: State) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("merge_content called without plan.")
    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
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


def _tidy(md: str) -> str:
    """Clean up after deletions: double spaces inside prose lines and extra blank
    lines. Code blocks are left exactly as they are (indentation matters)."""
    out = []
    for is_code, chunk in citations._split_code(md):
        if not is_code:
            chunk = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", chunk)
            chunk = re.sub(r"[ \t]+([.,;:!?])(?=\s|$)", r"\1", chunk)
            chunk = re.sub(r"\n{3,}", "\n\n", chunk)
        out.append(chunk)
    return "".join(out)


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
    return _tidy(md), applied


def edit_post(state: State) -> dict:
    md = state["merged_md"]
    try:
        plan = _invoke_structured(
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

    claims = claims[:30]
    flagged = "\n".join(
        f"<sentence id=\"{i}\" unsupported=\"{', '.join(c.numbers)}\">{c.sentence}</sentence>"
        for i, c in enumerate(claims)
    )
    source_text = "\n\n".join(
        f"[{s['id']}] {s['title']}\n{(s.get('content') or s.get('snippet') or '')[:1200]}" for s in sources
    )
    try:
        plan = _invoke_structured(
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
        if md.count(c.sentence) != 1:
            continue
        new = fixes.get(i)
        if new is not None and new == c.sentence:
            kept += 1  # judged standard technical knowledge (counted, visible in stats)
            continue
        # Accept a rewrite only if it is itself supported; otherwise delete.
        still_bad = grounding.find_unsupported(new, sources) if new else []
        if new and not still_bad:
            md = md.replace(c.sentence, new, 1)
            fixed += 1
        else:
            reason = ("no fix returned" if new is None else "fixer deleted it" if not new
                      else f"rewrite still unsupported {still_bad[0].numbers}")
            logger.info("Fact check removed sentence (%s): %s", reason, c.sentence[:120])
            md = md.replace(c.sentence, "", 1)
            removed += 1

    md = _tidy(md)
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


# ---- Visuals: plan -> build (Mermaid diagrams, data charts, optional cover) ----
PLAN_VISUALS_SYSTEM = """You are a technical art director. Decide which visuals (0–{max_visuals}) would materially help readers understand this blog post.

KINDS:
- diagram: architecture or data flow with 3+ components, a multi-step process, a decision tree, a state machine, or a request/response sequence between components.
- chart: ONLY when the evidence list contains 3+ comparable numbers for the same metric (benchmarks, prices, scores, sizes). At most 1 chart. Put the evidence numbers holding the data in evidence_ids. {chart_rule}

RULES:
- Never decorative. Zero visuals is a fine answer. Each visual in a different section.
- anchor: a short phrase (5–12 words) copied EXACTLY, character for character, from a body paragraph — not a heading, not the first paragraph. The visual goes after that paragraph.
- description: be precise. Diagram: list every node and every connection (with direction) to draw, using only things the post describes. Chart: the metric, the items, and the numbers from the evidence.
- news_roundup posts: usually 0, unless a post explains an architecture.
"""

DIAGRAM_SYSTEM = """You write Mermaid diagrams for technical blog posts. Output ONLY one ```mermaid code block, nothing else.

Pick the best type: flowchart LR (data flow, architecture), flowchart TD (hierarchies, decision trees with {"..."} diamonds), sequenceDiagram (messages between components), stateDiagram-v2 (states and transitions).

SYNTAX RULES (the renderer rejects anything else):
- At most 14 nodes. Short labels, at most 6 words.
- Node ids are simple words without spaces (A, client, db1). ALWAYS put labels in double quotes: A["Label (with parens)"]  B{"Is it cached?"}
- Edge labels: A -->|"label"| B
- No HTML, no Markdown, no styling, no classDef, no colors, no comments, no init directives.
- Show only components and steps the section text actually describes.
- Keep the layout compact and readable: never a single chain of more than 5 nodes in one direction. Use flowchart TD for long sequences, branch where the process branches, or group related nodes with subgraph.
"""

CHART_SYSTEM = """You extract chart data from sources. Use ONLY numbers that appear in the source texts, copied exactly (no rounding, no estimates, no unit conversion). Each series needs one value per label. 2–10 labels. If the sources don't hold enough comparable numbers, return an empty labels list."""


def _norm_for_search(s: str) -> str:
    # same-length mapping, so indexes in the normalized text match the original
    table = str.maketrans({"\u2011": "-", "\u2010": "-", "\u2013": "-", "\u2014": "-",
                           "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "})
    return s.translate(table)


def _place_placeholders(md: str, specs: List[dict]) -> str:
    """
    Insert each spec's placeholder after the paragraph containing its anchor
    phrase (dash/quote differences ignored). If the anchor can't be found, the
    visual goes at the end of the post. Done in Python so the LLM never has to
    echo the post back.
    """
    out = md
    for spec in specs:
        placeholder = spec.get("placeholder") or ""
        if not placeholder or placeholder in out:
            continue
        anchor = _norm_for_search((spec.get("anchor") or "").strip())
        norm = _norm_for_search(out)
        pos = norm.find(anchor) if anchor else -1
        if pos != -1:
            line_start = norm.rfind("\n", 0, pos) + 1
            if norm[line_start:].startswith("#"):
                pos = -1  # anchored on a heading: treat as not found
        if pos != -1:
            para_end = out.find("\n\n", pos + len(anchor))
            if para_end == -1:
                para_end = len(out)
            out = out[:para_end] + f"\n\n{placeholder}\n" + out[para_end:]
        else:
            logger.info("Anchor not found for %s; placing it at the end.", placeholder)
            out = out.rstrip() + f"\n\n{placeholder}\n"
    return out


def plan_visuals(state: State) -> dict:
    merged_md = state["merged_md"]
    plan = state["plan"]
    assert plan is not None
    evidence = state.get("evidence", []) or []
    charts_allowed = state.get("mode") != "closed_book" and bool(evidence)

    evidence_list = "\n".join(f"  [{e.id}] {e.title}: {e.snippet or ''}" for e in evidence) or "  (none)"
    try:
        vplan = _invoke_structured(
            VisualPlan,
            [
                SystemMessage(content=PLAN_VISUALS_SYSTEM.format(
                    max_visuals=config.MAX_VISUALS,
                    chart_rule="" if charts_allowed else "Charts are NOT allowed for this post (no sources).",
                )),
                HumanMessage(
                    content=(
                        f"<blog_kind>{plan.blog_kind}</blog_kind>\n<audience>{plan.audience}</audience>\n\n"
                        f"<evidence>\n{evidence_list}\n</evidence>\n\n<post>\n{merged_md}\n</post>"
                    )
                ),
            ],
            nudge="Return valid VisualPlan JSON: a list 'visuals' of {kind, title, description, "
                  "anchor, alt, caption, evidence_ids}. kind is 'diagram' or 'chart'.",
        )
        chosen = vplan.visuals
    except Exception:
        # Visuals are optional: never lose a finished blog because of them.
        logger.exception("Visual planning failed; publishing without visuals.")
        chosen = []

    specs: List[dict] = []
    charts = 0
    for v in chosen:
        if len(specs) >= config.MAX_VISUALS:
            break
        if v.kind == "chart":
            if not charts_allowed or charts >= 1:
                continue
            charts += 1
        n = len(specs) + 1
        spec = v.model_dump()
        spec.update(
            placeholder=f"[[VISUAL_{n}]]",
            filename=f"{v.kind}_{n}_{_safe_slug(v.title)[:40]}.png",
            status="planned",
        )
        specs.append(spec)

    return {"md_with_placeholders": _place_placeholders(merged_md, specs), "image_specs": specs}


def _section_containing(md: str, anchor: str) -> str:
    """The ## section the anchor is in (context for the diagram writer)."""
    norm, a = _norm_for_search(md), _norm_for_search(anchor or "")
    pos = norm.find(a) if a else -1
    if pos == -1:
        return ""
    start = md.rfind("\n## ", 0, pos)
    end = md.find("\n## ", pos)
    return md[start + 1 if start != -1 else 0 : end if end != -1 else len(md)][:6000]


def build_diagram(spec: dict, context: str, max_attempts: int = 3) -> Tuple[str, bytes]:
    """LLM writes Mermaid; syntax errors are fed back for a fix. Returns (code, png)."""
    messages = [
        SystemMessage(content=DIAGRAM_SYSTEM),
        HumanMessage(
            content=(
                f"<diagram>\n  <title>{spec['title']}</title>\n  <what_to_draw>{spec['description']}</what_to_draw>\n</diagram>\n\n"
                f"<section_text>\n{context or '(not available)'}\n</section_text>"
            )
        ),
    ]
    last_err: Optional[Exception] = None
    for attempt in range(max_attempts):
        reply = smart_llm.invoke(messages).content
        code = visuals.extract_mermaid(reply)
        try:
            svg = visuals.check_mermaid(code)
            ratio = visuals.aspect_ratio(svg)
            if (ratio > 5 or ratio < 0.3) and attempt < max_attempts - 1:
                # renders as a thin strip: ask for a more compact layout
                shape = "very wide and flat" if ratio > 5 else "very tall and narrow"
                logger.info("Mermaid attempt %d layout is %s (%.1f); asking for a re-layout.", attempt + 1, shape, ratio)
                messages += [
                    AIMessage(content=reply),
                    HumanMessage(content=f"That diagram renders {shape} (width/height = {ratio:.1f}) and is hard to read. "
                                         "Rearrange it into a compact layout (switch direction, branch, or use subgraphs). "
                                         "Return the ```mermaid block only."),
                ]
                continue
            return code, visuals.render_mermaid_png(code, width=visuals.png_width_for(svg))
        except visuals.DiagramError as e:
            last_err = e
            logger.info("Mermaid attempt %d rejected: %s", attempt + 1, str(e)[:160])
            messages += [
                AIMessage(content=reply),
                HumanMessage(content=f"The renderer rejected that diagram with this error:\n{e}\n"
                                     f"Fix it and return the corrected ```mermaid block only."),
            ]
    raise RuntimeError(f"Mermaid still invalid after {max_attempts} attempts: {last_err}")


def build_chart(spec: dict, evidence: List[EvidenceItem], path: Path) -> dict:
    """LLM extracts numbers from sources; every value must be in a source."""
    picked = [e for e in evidence if e.id in set(spec.get("evidence_ids") or [])] or evidence[:6]
    sources = [e.model_dump() for e in picked]
    source_text = "\n\n".join(f"[{e.id}] {e.title}\n{(e.content or e.snippet or '')[:1200]}" for e in picked)
    data = _invoke_structured(
        ChartData,
        llm=smart_llm,
        messages=[
            SystemMessage(content=CHART_SYSTEM),
            HumanMessage(content=f"<chart>{spec['title']}: {spec['description']}</chart>\n\n<sources>\n{source_text}\n</sources>"),
        ],
        nudge="Return valid ChartData JSON with labels and series (name, values).",
    )
    if len(data.labels) < 2 or not data.series:
        raise ValueError("not enough data in the sources for a chart")
    for s in data.series:
        if len(s.values) != len(data.labels):
            raise ValueError(f"series {s.name!r} has {len(s.values)} values for {len(data.labels)} labels")
        for v in s.values:
            if not grounding.number_in_sources(v, sources):
                raise ValueError(f"value {v:g} is not in the sources")
    visuals.render_chart_png(
        path,
        chart_type=data.chart_type,
        title=data.title,
        labels=data.labels,
        series=[s.model_dump() for s in data.series],
        x_label=data.x_label,
        y_label=data.y_label,
    )
    return data.model_dump()


def _safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def new_output_dir(title: str) -> Path:
    """A fresh folder per blog, so two blogs never share (or overwrite) images."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = config.OUTPUT_DIR / f"{_safe_slug(title)[:60]}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _quality_stats(state: State) -> dict:
    cs = state.get("citation_stats") or {}
    fs = state.get("fact_stats") or {}
    return {
        "sources_cited": len(cs.get("cited") or []),
        "links_removed": int(cs.get("links_removed") or 0) + int(cs.get("fake_markers_removed") or 0),
        "editor_edits": int(state.get("editor_edits") or 0),
        "facts_flagged": int(fs.get("flagged") or 0),
        "facts_fixed": int(fs.get("fixed") or 0),
        "facts_removed": int(fs.get("removed") or 0),
        "facts_unsupported_remaining": int(fs.get("remaining") or 0),
    }


def build_and_place_visuals(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_placeholders") or state["merged_md"]
    specs = [dict(s) for s in (state.get("image_specs") or [])]
    evidence = state.get("evidence", []) or []
    references = (state.get("references_md") or "").strip()

    out_dir = new_output_dir(plan.blog_title)
    # Markdown links stay relative (images/x.png), so the folder is portable.
    images_dir = out_dir / "images"

    placed = 0
    for spec in specs:
        path = images_dir / spec["filename"]
        try:
            images_dir.mkdir(exist_ok=True)
            if spec["kind"] == "diagram":
                code, png = build_diagram(spec, _section_containing(md, spec.get("anchor", "")))
                path.write_bytes(png)
                path.with_suffix(".mmd").write_text(code, encoding="utf-8")  # editable source
                spec["code"] = code
            else:
                spec["data"] = build_chart(spec, evidence, path)
            img_md = f"![{spec.get('alt') or spec['title']}](images/{spec['filename']})"
            if spec.get("caption"):
                img_md += f"\n*{spec['caption']}*"
            md = md.replace(spec["placeholder"], img_md)
            spec["status"] = "ok"
            placed += 1
        except Exception as e:
            # Leave a failed visual out of the post; the reason shows in the UI.
            logger.warning("Visual %s (%s) skipped: %s", spec["placeholder"], spec["kind"], e)
            md = md.replace(f"\n\n{spec['placeholder']}\n", "\n").replace(spec["placeholder"], "")
            spec["status"] = f"skipped: {str(e)[:200]}"

    if config.COVER_IMAGE == "pollinations":
        try:
            images_dir.mkdir(exist_ok=True)
            prompt = (
                f"Editorial cover illustration for a technology blog post titled '{plan.blog_title}'. "
                "Abstract, minimal, flat vector style, soft colors. No text, no letters, no logos."
            )
            (images_dir / "cover.png").write_bytes(visuals.pollinations_image(prompt))
            title_end = md.find("\n", md.find("# ")) + 1
            md = md[:title_end] + f"\n![Cover image](images/cover.png)\n" + md[title_end:]
            specs.insert(0, {"kind": "cover", "title": "Cover", "filename": "cover.png", "status": "ok",
                             "caption": "Decorative cover", "description": prompt})
            placed += 1
        except Exception as e:
            logger.warning("Cover image skipped: %s", e)

    md = _tidy(md).rstrip() + ("\n\n" + references + "\n" if references else "\n")
    (out_dir / config.BLOG_FILENAME).write_text(md, encoding="utf-8")

    word_count = _count_words(md)
    metadata = BlogMetadata(
        word_count=word_count,
        reading_time_minutes=max(1, round(word_count / 200)),
        section_count=len([line for line in md.splitlines() if line.startswith("## ")]),
        has_code="```" in md,
        has_images=placed > 0,
        generated_at=date.today().isoformat(),
        **_quality_stats(state),
    )
    return {"final": md, "metadata": metadata.model_dump(), "output_dir": str(out_dir), "image_specs": specs}


# build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("edit_post", edit_post)
reducer_graph.add_node("verify_facts", verify_facts)
reducer_graph.add_node("validate_citations", validate_citations)
reducer_graph.add_node("plan_visuals", plan_visuals)
reducer_graph.add_node("build_and_place_visuals", build_and_place_visuals)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "edit_post")
reducer_graph.add_edge("edit_post", "verify_facts")
reducer_graph.add_edge("verify_facts", "validate_citations")
reducer_graph.add_edge("validate_citations", "plan_visuals")
reducer_graph.add_edge("plan_visuals", "build_and_place_visuals")
reducer_graph.add_edge("build_and_place_visuals", END)
reducer_subgraph = reducer_graph.compile()

# -----------------------------
# 9) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()