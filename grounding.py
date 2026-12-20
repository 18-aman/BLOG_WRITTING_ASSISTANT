"""
Fact grounding: find numeric claims the sources don't support.

Writers sometimes invent specifics ("2.7B parameters", "30–45% faster"). Any
number in the prose that appears in none of the source texts is a red flag.
Detection is deterministic (no LLM): we extract numbers from each sentence and
look for them in the gathered sources. The flagged sentences are then sent to
an LLM to be corrected against the sources or removed (see backend.verify_facts).

Ignored: code blocks, inline code, headings, image lines, citation markers
[2] / [[2]](url), URLs, and single-digit integers (too common to be a signal,
e.g. "Mistral 5", "3 steps").
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

_CODE_RE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
_LINK_URL_RE = re.compile(r"\]\([^)]*\)")
_CITE_RE = re.compile(r"\[\[?\d{1,3}\]\]?")
_URL_RE = re.compile(r"https?://\S+")
# a whole number like 6.9 / 1,200 / 2026, also when a unit follows (6.9B, 32k, 40%)
_NUM_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?![.,]?\d)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'“(\[])")


@dataclass
class UnsupportedClaim:
    sentence: str
    numbers: List[str]


def _norm_text(s: str) -> str:
    # unify the dashes/spaces models like to use (‑ – — and thin spaces)
    s = s.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("\u202f", " ").replace("\u00a0", " ")
    return s


def _numbers_in(text: str) -> List[str]:
    nums = []
    for m in _NUM_RE.finditer(text):
        n = m.group(0).replace(",", "")
        if n.isdigit() and len(n) == 1:
            continue
        nums.append(n)
    return nums


def _source_numbers(sources: Iterable[dict]) -> set:
    found = set()
    for s in sources:
        blob = _norm_text(" ".join(str(s.get(k) or "") for k in ("title", "content", "snippet", "published_at")))
        found.update(_numbers_in(blob))
        # also accept a number written without trailing zeros / with them (2.50 vs 2.5)
        for n in list(found):
            if "." in n:
                found.add(n.rstrip("0").rstrip("."))
    return found


def find_unsupported(md: str, sources: Iterable[dict]) -> List[UnsupportedClaim]:
    sources = list(sources)
    if not sources:
        return []
    supported = _source_numbers(sources)

    claims: List[UnsupportedClaim] = []
    prose = _CODE_RE.sub(" ", md)
    for line in prose.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "![", "|", "- **[")):
            continue  # headings, images, tables, reference list
        for sent in _SENT_SPLIT_RE.split(stripped):
            clean = _norm_text(sent)
            clean = _LINK_URL_RE.sub("]", clean)
            clean = _CITE_RE.sub(" ", clean)
            clean = _URL_RE.sub(" ", clean)
            bad = [n for n in _numbers_in(clean) if n not in supported and n.rstrip("0").rstrip(".") not in supported]
            if bad:
                claims.append(UnsupportedClaim(sentence=sent.strip(), numbers=bad))
    return claims


def number_in_sources(value: float, sources: Iterable[dict]) -> bool:
    """True if this number is written in one of the sources (e.g. chart values).
    422.0 matches "422", 40.4 matches "40.4", 1200 matches "1,200"."""
    text = _norm_text(" ".join(str(s.get(k) or "") for s in sources for k in ("title", "content", "snippet")))
    as_str = f"{value:g}" if abs(value) < 1e15 else str(value)
    if "e" in as_str:  # very large/small numbers: plain digits
        as_str = f"{value:f}".rstrip("0").rstrip(".")
    candidates = {as_str}
    if as_str.isdigit() and len(as_str) > 3:
        candidates.add(f"{int(as_str):,}")
    return any(re.search(rf"(?<![\d.,]){re.escape(c)}(?![\d]|[.,]\d)", text) for c in candidates)
