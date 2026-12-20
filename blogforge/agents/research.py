"""Research agent: Tavily search + an LLM filter that can only keep real results."""
from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
from datetime import date, timedelta
from pathlib import Path

import logging
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from blogforge import citations, config
from blogforge.llm import invoke_structured
from blogforge.schemas import EvidenceItem, SourceSelection, State

logger = logging.getLogger("blogforge")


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


class NoSourcesError(RuntimeError):
    """A news post was requested but web research returned nothing to cite."""


NO_SOURCES_MSG = (
    "Web research returned no usable sources, so BlogForge stopped instead of writing "
    "news from memory. Check that TAVILY_API_KEY is set and valid (and has quota left), "
    "or try a broader topic or a longer recency window."
)


def research_node(state: State) -> dict:
    """Research, then refuse to let a news post be written without sources.

    open_book with no evidence stops the run; hybrid falls back to closed_book so
    the writers explain concepts and make no claims they cannot cite."""
    out = _research(state)
    if out.get("evidence"):
        return out
    mode = state.get("mode", "hybrid")
    if mode == "open_book":
        raise NoSourcesError(NO_SOURCES_MSG)
    if mode == "hybrid":
        logger.warning("No sources found; writing this post as closed_book.")
        return {"evidence": [], "mode": "closed_book"}
    return out


def _research(state: State) -> dict:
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

    selection = invoke_structured(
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
