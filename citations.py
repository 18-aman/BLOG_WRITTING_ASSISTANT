"""
Citation validation: the main defence against made-up sources.

Writers cite sources by number only: "... 40% faster [2]." This module:
  1. turns valid numbers into real links:   [2]  ->  [[2]](https://real-url)
  2. drops numbers that match no source:    [9]  ->  (removed)
  3. removes any link whose URL is not one of the gathered sources
     (keeps the link text), plus fake markers like "[Source: no evidence]"
  4. builds a References section from the sources actually cited.

Code blocks and inline code are never touched, so `arr[1]` stays as it is.
Images (![alt](path)) are kept.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

# fenced ``` blocks and `inline code`, captured so we can skip them
_CODE_RE = re.compile(r"(```.*?```|`[^`\n]+`)", re.DOTALL)
# [text](url) but not images ![alt](src)
# text may hold one level of brackets, so [[2]](url) is matched as a link
_LINK_RE = re.compile(r"(?<!!)\[(?P<text>(?:[^\[\]\n]|\[[^\[\]\n]*\])*)\]\((?P<url>[^)\s]+)\)")
# bare citations: [1] / [1, 3] / [1][2]. Not after a word char ([] indexing),
# not after "[" (already-linked [[1]](url)), not followed by "(" (a link).
_CITE_RE = re.compile(r"(?<![\w\[!])\[(?P<ids>\d{1,3}(?:\s*,\s*\d{1,3})*)\](?!\()")
# fake markers the models like to write when they have nothing to cite
_FAKE_MARKER_RE = re.compile(r"\s*\[(?:Source|Sources|Citation)s?:[^\]\n]*\]", re.IGNORECASE)
# only before punctuation that ends a clause, so " ![img](..)" keeps its space
_SPACES_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])(?=\s|$)")
_DOUBLE_SPACE_RE = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")


def normalize_url(url: str) -> str:
    """Key for comparing URLs: no scheme, no www., no #fragment, no trailing slash."""
    u = url.strip().split("#", 1)[0].rstrip("/")
    u = re.sub(r"^https?://(www\.)?", "", u, flags=re.IGNORECASE)
    return u.lower()


@dataclass
class CitationReport:
    cited_ids: List[int] = field(default_factory=list)  # in order of first use
    links_removed: int = 0       # links to URLs that are not gathered sources
    invalid_ids: int = 0         # [n] with no matching source
    fake_markers_removed: int = 0

    def as_dict(self) -> dict:
        return {
            "cited": self.cited_ids,
            "links_removed": self.links_removed,
            "invalid_ids": self.invalid_ids,
            "fake_markers_removed": self.fake_markers_removed,
        }


def _split_code(md: str) -> List[Tuple[bool, str]]:
    """Split into (is_code, text) chunks."""
    out: List[Tuple[bool, str]] = []
    last = 0
    for m in _CODE_RE.finditer(md):
        if m.start() > last:
            out.append((False, md[last : m.start()]))
        out.append((True, m.group(0)))
        last = m.end()
    if last < len(md):
        out.append((False, md[last:]))
    return out


def apply_citations(md: str, sources: Iterable[dict]) -> Tuple[str, CitationReport]:
    """
    sources: dicts with at least "id" and "url" (EvidenceItem.model_dump()).
    Returns the cleaned markdown and a report.
    """
    by_id: Dict[int, str] = {}
    allowed_urls = set()
    for s in sources:
        url = (s.get("url") or "").strip()
        if not url:
            continue
        allowed_urls.add(normalize_url(url))
        if s.get("id") is not None:
            by_id[int(s["id"])] = url

    report = CitationReport()

    def _fix_link(m: re.Match) -> str:
        text, url = m.group("text"), m.group("url")
        if not url.lower().startswith(("http://", "https://")):
            return m.group(0)  # relative/local link: not a citation
        if normalize_url(url) in allowed_urls:
            # an already-linked citation [[2]](url) counts as a use of source 2
            num = re.fullmatch(r"\[(\d+)\]", text)
            if num and int(num.group(1)) in by_id and int(num.group(1)) not in report.cited_ids:
                report.cited_ids.append(int(num.group(1)))
            return m.group(0)
        report.links_removed += 1
        # "[Source](fake-url)" carries no information: drop it entirely
        return "" if text.strip().lower() in {"source", "sources", "link", "here"} else text

    def _fix_cite(m: re.Match) -> str:
        out = []
        for raw in re.split(r"\s*,\s*", m.group("ids")):
            n = int(raw)
            if n in by_id:
                if n not in report.cited_ids:
                    report.cited_ids.append(n)
                out.append(f"[[{n}]]({by_id[n]})")
            else:
                report.invalid_ids += 1
        return "".join(out)

    chunks = []
    for is_code, text in _split_code(md):
        if is_code:
            chunks.append(text)
            continue
        text, n_fake = _FAKE_MARKER_RE.subn("", text)
        report.fake_markers_removed += n_fake
        text = _LINK_RE.sub(_fix_link, text)
        text = _CITE_RE.sub(_fix_cite, text)
        text = _SPACES_BEFORE_PUNCT_RE.sub(r"\1", text)
        text = _DOUBLE_SPACE_RE.sub(" ", text)
        chunks.append(text)

    return "".join(chunks), report


def references_section(sources: Iterable[dict], cited_ids: List[int]) -> str:
    """Markdown '## References' listing cited sources under their own numbers."""
    by_id = {int(s["id"]): s for s in sources if s.get("id") is not None}
    lines = []
    for n in sorted(set(cited_ids)):
        s = by_id.get(n)
        if not s:
            continue
        meta = " · ".join(x for x in [s.get("source") or "", s.get("published_at") or ""] if x)
        # a bullet list, not "2." — Markdown renumbers ordered lists from 1
        lines.append(f"- **[{n}]** [{s.get('title') or s['url']}]({s['url']})" + (f" — {meta}" if meta else ""))
    if not lines:
        return ""
    return "## References\n\n" + "\n".join(lines) + "\n"


def strip_references(md: str) -> str:
    """Remove an existing trailing '## References' section (before rebuilding it)."""
    return re.split(r"\n## References\s*\n", md, maxsplit=1)[0].rstrip() + "\n"
