from __future__ import annotations

import operator
import os
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated

from pydantic import BaseModel, Field, field_validator

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

import urllib.parse
import urllib.request

# Groq raises BadRequestError (HTTP 400) when a structured-output tool call
# fails its server-side JSON-schema validation. Import it so we can retry.
try:
    from groq import BadRequestError as GroqBadRequestError  # type: ignore
except Exception:  # pragma: no cover - fallback if SDK layout changes
    GroqBadRequestError = Exception  # type: ignore

load_dotenv()

# ============================================================
# Blog Writer (Router → (Research?) → Orchestrator → Workers → ReducerWithImages)
#
# Fixes in this version:
#   - Task.bullets no longer carries a hard min/max in the JSON schema sent to
#     Groq (which caused 400 "minimum 3 items required" crashes). A Pydantic
#     validator normalizes the list to 3–6 items client-side instead.
#   - All structured-output calls go through _invoke_structured(), which retries
#     once with a corrective nudge on a Groq schema-validation failure.
#   - llm has max_retries=6 so 429 rate-limit errors are backed off and retried
#     (honoring Groq's Retry-After) instead of crashing the run.
#   - System prompts trimmed to cut per-call token cost (helps the free-tier TPM).
#   - decide_images no longer makes the model regurgitate the whole post; it
#     returns lightweight specs with an "anchor", placeholders inserted in Python.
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
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


class BlogMetadata(BaseModel):
    word_count: int = 0
    reading_time_minutes: int = 0
    section_count: int = 0
    has_code: bool = False
    has_images: bool = False
    generated_at: str = ""


# ---- Image planning schema ----
class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    # A short verbatim phrase copied from the blog, marking where the image goes.
    anchor: str = Field(
        "",
        description="A short verbatim phrase (4–10 words) copied EXACTLY from the blog body, "
        "marking the end of the paragraph this image should appear after.",
    )
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    # The model only returns the specs now. We build md_with_placeholders in Python,
    # so the model never has to echo the whole post back (huge token savings).
    images: List[ImageSpec] = Field(default_factory=list)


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

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str

    metadata: Optional[dict]  # BlogMetadata dict


# -----------------------------
# 2) LLM
# -----------------------------
# max_retries=6: when Groq returns a 429 (free-tier TPM limit), the SDK waits out
# the Retry-After and retries instead of crashing the run.
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    max_retries=6,
)


def _invoke_structured(schema, messages, *, nudge: Optional[str] = None, retries: int = 3):
    """
    Call llm.with_structured_output(schema), retrying on Groq's server-side
    schema-validation 400s. On retry we append a corrective HumanMessage so the
    model gets a chance to fix the specific problem. (429 rate-limit retries are
    handled lower down by the SDK via max_retries.)
    """
    runner = llm.with_structured_output(schema)
    base_messages = list(messages)
    last_err: Optional[Exception] = None

    for attempt in range(retries):
        try:
            return runner.invoke(
                base_messages if attempt == 0 or not nudge
                else base_messages + [HumanMessage(content=nudge)]
            )
        except GroqBadRequestError as e:  # type: ignore
            last_err = e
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
    }


def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"


# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    if not os.getenv("TAVILY_API_KEY"):
        return []
    try:
        # Try new langchain_tavily package first, fall back to community
        try:
            from langchain_tavily import TavilySearch  # type: ignore
            tool = TavilySearch(max_results=max_results)
            results = tool.invoke({"query": query})
            if isinstance(results, dict):
                results = results.get("results", [])
        except ImportError:
            from langchain_community.tools.tavily_search import TavilySearchResults  # type: ignore
            tool = TavilySearchResults(max_results=max_results)
            results = tool.invoke({"query": query})

        out: List[dict] = []
        for r in results or []:
            snippet = r.get("content") or r.get("snippet") or ""
            out.append(
                {
                    "title": (r.get("title") or "")[:120],
                    "url": r.get("url") or "",
                    "snippet": snippet[:300],
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source"),
                }
            )
        return out
    except Exception:
        return []


def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None


RESEARCH_SYSTEM = """You are a research quality filter for a technical blog pipeline. Take noisy web results and return only high-signal EvidenceItems worth citing.

INCLUDE (in this priority): official docs/changelogs/release notes; papers/preprints (arXiv, ACL, NeurIPS); primary announcements (company engineering blogs, official press); reputable tech publications (The Verge, Wired, TechCrunch, InfoQ, ACM Queue); pages with a parseable date AND relevant content.

EXCLUDE (silently): SEO-farm/thin content; no URL; duplicate URLs (keep first); off-topic snippets; paywalls with no useful snippet.

SNIPPET: extract the single most informative sentence (≤140 chars); no marketing language; if garbage, neutrally describe what the page covers.

DATE: normalize to ISO YYYY-MM-DD only if reliably inferable; else published_at=null. Never guess.
"""


def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:8]  # cap queries
    raw: List[dict] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=4))  # 4 per query max

    if not raw:
        return {"evidence": []}

    # Deduplicate by URL before sending to LLM
    seen_urls: set = set()
    deduped_raw: List[dict] = []
    for r in raw:
        url = r.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            deduped_raw.append(r)

    # Cap at 15 results and format compactly
    trimmed = deduped_raw[:15]
    compact_raw = [
        {
            "title": r["title"][:100],
            "url": r["url"],
            "snippet": r["snippet"][:250],
            "published_at": r.get("published_at"),
            "source": r.get("source", ""),
        }
        for r in trimmed
    ]

    pack = _invoke_structured(
        EvidencePack,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"<research_context>\n"
                    f"  <as_of>{state['as_of']}</as_of>\n"
                    f"  <recency_days>{state['recency_days']}</recency_days>\n"
                    f"</research_context>\n\n"
                    f"<raw_results>\n{compact_raw}\n</raw_results>"
                )
            ),
        ],
        nudge="Your previous output was rejected by schema validation. "
              "Return a valid EvidencePack: a list of evidence items, each with a "
              "title and url at minimum.",
    )

    dedup: dict = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        evidence = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]

    return {"evidence": evidence}


# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
ORCH_SYSTEM = """You are the editorial director of a technical blog pipeline. Produce the master outline (6–8 tasks) that parallel workers will write.

STRUCTURE (adapt names to topic):
1. INTRO (150–200w): hook with a problem/stat/question; state what the reader gains; create tension, don't summarize.
2–6. BODY (200–450w each): one focused idea per section; escalate foundational → advanced.
Optional N-1. PRACTICAL/CODE (250–400w): a runnable example or step-by-step.
N. CONCLUSION (150–200w): synthesize; end with a call to action or open question.

BULLET COUNT (HARD RULE): every task MUST have 3–6 bullets, never fewer than 3. If you only have 2, split one or add an edge-case/example bullet.

BULLET QUALITY: bullets are writing cues (mini-instructions), not headings. Good: "Explain why naive concatenation in a loop is O(n²) and show the fix." Bad: "Performance."

TITLE/SEO: blog_title specific and benefit-driven, 50–70 chars, no clickbait. meta_description 140–155 chars with the primary keyword. seo_keywords: 6–10 head + long-tail terms.

MODES:
- closed_book: first-principles bullets, no evidence.
- hybrid: mark tool/model/benchmark sections requires_research=True, requires_citations=True.
- open_book: blog_kind MUST be "news_roundup"; each body section = one news item (summarize → significance → open questions); flag evidence gaps; no how-to sections.
"""


def orchestrator_node(state: State) -> dict:
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])

    forced_kind = "news_roundup" if mode == "open_book" else None

    evidence_formatted = "\n".join(
        f"  [{i+1}] {e.title} | {e.published_at or 'date:unknown'} | {e.url}\n"
        f"       Snippet: {e.snippet or '(none)'}"
        for i, e in enumerate(evidence[:16])
    ) or "  (none)"

    plan = _invoke_structured(
        Plan,
        [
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
                    f"<evidence>\n{evidence_formatted}\n</evidence>"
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
WORKER_SYSTEM = """You are a senior technical writer for a technically literate audience. Human voice, not chatbot summary.

OUTPUT: First line is exactly "## <Section Title>". Pure Markdown — no HTML, no preamble, no sign-off, no closing "---".

WRITING:
- Never open with "In this section…". Open with a fact, question, or concrete example.
- Weave the writing cues into flowing prose; don't dump them as a bullet list unless a list is genuinely right (steps, comparison table).
- Active voice. Speak to the reader ("you'll notice", "try running this").
- Concrete over abstract: "this turns an O(n) loop into O(n²)", not "this hurts performance".
- Hit the target word count within ±15%.

CODE: Always tag the language (```python, ```bash). Minimal, runnable snippets. Add code only when it aids understanding.

CITATIONS:
- open_book: never state a specific event/release/figure unless it's in the evidence; append [Source](URL) for supported claims; if a cue has no evidence, say so in one sentence.
- hybrid (requires_citations=true): cite evidence URLs for external benchmarks/stats; evergreen explanation needs none.
- closed_book: no citations.

NEWS ROUNDUP (blog_kind=news_roundup): no tutorials. Per item: what happened → why it matters → what to watch next.
"""


def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    # Trim evidence per worker to keep each parallel request light on tokens.
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:8]
    )

    constraints_text = "\n".join(f"  • {c}" for c in plan.constraints) or "  (none)"

    section_md = llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"<blog_context>\n"
                    f"  <title>{plan.blog_title}</title>\n"
                    f"  <audience>{plan.audience}</audience>\n"
                    f"  <tone>{plan.tone}</tone>\n"
                    f"  <blog_kind>{plan.blog_kind}</blog_kind>\n"
                    f"  <mode>{payload.get('mode')}</mode>\n"
                    f"  <as_of>{payload.get('as_of')}</as_of>\n"
                    f"  <constraints>\n{constraints_text}\n  </constraints>\n"
                    f"</blog_context>\n\n"
                    f"<section_spec>\n"
                    f"  <title>{task.title}</title>\n"
                    f"  <goal>{task.goal}</goal>\n"
                    f"  <target_words>{task.target_words}</target_words>\n"
                    f"  <requires_code>{task.requires_code}</requires_code>\n"
                    f"  <requires_citations>{task.requires_citations}</requires_citations>\n"
                    f"  <writing_cues>\n{bullets_text}\n  </writing_cues>\n"
                    f"</section_spec>\n\n"
                    f"<evidence>\n{evidence_text or '  (none — closed_book mode)'}\n</evidence>"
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
1. Silently diagnose the top 3 weaknesses of the original (too abstract, passive voice, heading-restatement opener, incomplete code, padded/too long).
2. If editor instructions are given, follow them precisely — they override word-count and everything else. Otherwise, fix the weaknesses.
3. Write the new section applying: active voice; specific over abstract; no filler; opener is NOT a restatement of the heading; flowing prose (no unmotivated bullet lists); code blocks tagged with a language; preserve ALL existing [text](url) citation links unless told to remove them.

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
    Returns the new section markdown string.
    """
    task_obj = Task(**task)
    plan_obj = Plan(**plan)
    evidence_objs = [EvidenceItem(**e) for e in evidence]

    bullets_text = "\n- " + "\n- ".join(task_obj.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence_objs[:12]
    )

    new_section_md = llm.invoke(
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
                    f"<evidence>\n{evidence_text or '  (none)'}\n</evidence>\n\n"
                    f"<original_section>\n{original_section_md}\n</original_section>\n\n"
                    f"<editor_instructions>\n"
                    f"{extra_instructions.strip() if extra_instructions.strip() else '(none — diagnose weaknesses and improve overall quality)'}\n"
                    f"</editor_instructions>"
                )
            ),
        ]
    ).content.strip()

    return new_section_md


# ============================================================
# 8) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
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


DECIDE_IMAGES_SYSTEM = """You are a technical art director deciding whether diagrams will materially improve comprehension.

ADD AN IMAGE ONLY when it replaces something hard to explain in prose:
- system architecture / data flow with 3+ components
- a before/after comparison that would take 200+ words
- a process with branching logic (decision tree, state machine)
- a performance/benchmark chart
NOT for decorative illustrations, heading restatements, or screenshots/UI mockups.
Max 3 images. Zero is fine. For news_roundup: 0 unless a clear architecture diagram.

RETURN ONLY a list of image specs (do NOT echo the blog). For each image:
- placeholder: "[[IMAGE_1]]" / "[[IMAGE_2]]" / "[[IMAGE_3]]" (exact)
- filename: short snake_case .png (e.g. auth_flow.png)
- alt, caption
- anchor: a SHORT verbatim phrase (4–10 words) copied EXACTLY from the blog body, marking the end of the paragraph the image follows. It must exist word-for-word in the blog. Never use the first paragraph.
- prompt: technical-diagram prompt (NOT a photo). Must specify STYLE ("Clean flat-design technical diagram, dark background #1a1a2e, white and amber #f5a623 labels, minimal sans-serif, no gradients/shadows") and CONTENT (name every node, arrow direction, and label). Flows → size 1536x1024; square diagrams → 1024x1024.
- size, quality.

Return strictly GlobalImagePlan JSON (a list of images, possibly empty).
"""


def _place_placeholders(md: str, specs: List[dict]) -> str:
    """
    Insert [[IMAGE_N]] placeholders into the markdown using each spec's anchor
    phrase. If an anchor can't be found, append the placeholder at the end so
    the image still appears. Done in Python so the LLM never echoes the post.
    """
    out = md
    for spec in specs:
        placeholder = spec.get("placeholder") or ""
        if not placeholder or placeholder in out:
            continue
        anchor = (spec.get("anchor") or "").strip()
        if anchor and anchor in out:
            pos = out.find(anchor) + len(anchor)
            para_end = out.find("\n\n", pos)
            if para_end == -1:
                para_end = len(out)
            out = out[:para_end] + f"\n\n{placeholder}\n" + out[para_end:]
        else:
            out = out.rstrip() + f"\n\n{placeholder}\n"
    return out


def decide_images(state: State) -> dict:
    merged_md = state["merged_md"]
    plan = state["plan"]
    assert plan is not None

    image_plan = _invoke_structured(
        GlobalImagePlan,
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=(
                    f"<blog_context>\n"
                    f"  <topic>{state['topic']}</topic>\n"
                    f"  <blog_kind>{plan.blog_kind}</blog_kind>\n"
                    f"  <audience>{plan.audience}</audience>\n"
                    f"</blog_context>\n\n"
                    f"<task>Review the blog below. Decide which diagrams (0–3) genuinely "
                    f"aid comprehension. Return GlobalImagePlan with one spec per image, "
                    f"each carrying an exact anchor phrase from the blog. Do NOT echo the "
                    f"blog text back.</task>\n\n"
                    f"<blog_markdown>\n{merged_md}\n</blog_markdown>"
                )
            ),
        ],
        nudge="Your previous output was rejected by schema validation. Return a valid "
              "GlobalImagePlan: a list named 'images', each with placeholder, filename, "
              "alt, caption, prompt, anchor, and valid size/quality enum values.",
    )

    specs = [img.model_dump() for img in image_plan.images]
    md_with_placeholders = _place_placeholders(merged_md, specs)

    return {
        "md_with_placeholders": md_with_placeholders,
        "image_specs": specs,
    }


def _gemini_generate_image_bytes(prompt: str, max_retries: int = 3) -> bytes:
    """
    Free image generation via Pollinations — no API key, no billing.
    Drop-in replacement for the Gemini call. Returns raw PNG bytes.
    (Kept the original name so the rest of the pipeline is unchanged.)
    """
    encoded = urllib.parse.quote(prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=1024&height=1024&nologo=true"
    )

    last_error = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                ct = resp.headers.get("Content-Type", "")
                data = resp.read()
            if data and ct.startswith("image"):
                return data
            raise RuntimeError(f"non-image response (content-type: {ct})")
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # backoff

    raise RuntimeError(f"Image generation failed after {max_retries} attempts: {last_error}")


def _safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def generate_and_place_images(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", []) or []

    # Compute metadata
    word_count = _count_words(md)
    reading_time = max(1, round(word_count / 200))
    section_count = len([line for line in md.splitlines() if line.startswith("## ")])
    has_code = "```" in md

    if not image_specs:
        filename = f"{_safe_slug(plan.blog_title)}.md"
        Path(filename).write_text(md, encoding="utf-8")
        metadata = BlogMetadata(
            word_count=word_count,
            reading_time_minutes=reading_time,
            section_count=section_count,
            has_code=has_code,
            has_images=False,
            generated_at=date.today().isoformat(),
        )
        return {"final": md, "metadata": metadata.model_dump()}

    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)

    images_placed = 0
    for spec in image_specs:
        placeholder = spec["placeholder"]
        filename = spec["filename"]
        out_path = images_dir / filename

        if not out_path.exists():
            try:
                img_bytes = _gemini_generate_image_bytes(spec["prompt"])
                out_path.write_bytes(img_bytes)
            except Exception as e:
                prompt_block = (
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption','')}\n>\n"
                    f"> **Alt:** {spec.get('alt','')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt','')}\n>\n"
                    f"> **Error:** {e}\n"
                )
                md = md.replace(placeholder, prompt_block)
                continue

        img_md = f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        md = md.replace(placeholder, img_md)
        images_placed += 1

    filename = f"{_safe_slug(plan.blog_title)}.md"
    Path(filename).write_text(md, encoding="utf-8")

    metadata = BlogMetadata(
        word_count=word_count,
        reading_time_minutes=reading_time,
        section_count=section_count,
        has_code=has_code,
        has_images=images_placed > 0,
        generated_at=date.today().isoformat(),
    )
    return {"final": md, "metadata": metadata.model_dump()}


# build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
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