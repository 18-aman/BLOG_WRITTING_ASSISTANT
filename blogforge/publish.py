"""Send a finished blog to Dev.to or Hashnode, as a draft by default.

Dev.to:   POST {DEVTO_API_URL}/articles, header "api-key", body {"article": {...}}.
Hashnode: GraphQL at {HASHNODE_API_URL}, header "Authorization: <token>",
          createDraft (default) or publishPost.

Both sites need absolute image URLs. Diagrams are re-linked to mermaid.ink
(rendered from the saved .mmd source); charts need PUBLIC_IMAGE_BASE_URL or
they are left out, and the caller is told which.
"""
from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from blogforge import config
from blogforge.export import strip_title, summary_of, title_of
from blogforge.render import mermaid_ink_url

log = logging.getLogger(__name__)

_IMG_LINE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


class PublishError(RuntimeError):
    pass


@dataclass
class WebReady:
    markdown: str
    relinked: List[str] = field(default_factory=list)   # diagrams moved to mermaid.ink / base URL
    dropped: List[str] = field(default_factory=list)    # local images with no public URL


def prepare_for_web(md: str, base_dir: Optional[Path], public_base_url: str = "") -> WebReady:
    """Rewrite relative image links so they work on another site."""
    result = WebReady(markdown=md)
    public_base_url = (public_base_url or config.PUBLIC_IMAGE_BASE_URL).rstrip("/")

    def _swap(m: re.Match) -> str:
        alt, src = m.group(1), m.group(2)
        if re.match(r"^https?://", src, re.I):
            return m.group(0)
        name = Path(src).name
        mmd = (base_dir / src).with_suffix(".mmd") if base_dir else None
        if mmd is not None and mmd.is_file():
            result.relinked.append(name)
            return f"![{alt}]({mermaid_ink_url(mmd.read_text(encoding='utf-8'))})"
        if public_base_url:
            result.relinked.append(name)
            return f"![{alt}]({public_base_url}/{src.lstrip('./')})"
        result.dropped.append(name)
        return ""

    out = _IMG_LINE_RE.sub(_swap, md)
    result.markdown = re.sub(r"\n{3,}", "\n\n", out)
    return result


# ── HTTP ───────────────────────────────────────────────────────────────────

def _post_json(url: str, payload: dict, headers: Dict[str, str], timeout: int = 60) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json",
                 "User-Agent": "blogforge", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise PublishError(f"HTTP {e.code} from {url}: {detail}") from e
    except urllib.error.URLError as e:
        raise PublishError(f"Could not reach {url}: {e.reason}") from e
    try:
        return json.loads(body) if body else {}
    except json.JSONDecodeError as e:
        raise PublishError(f"Unexpected non-JSON reply from {url}: {body[:200]}") from e


# ── Dev.to ─────────────────────────────────────────────────────────────────

def devto_tags(tags: Sequence[str]) -> List[str]:
    """Dev.to allows up to 4 tags, lowercase letters and digits only."""
    seen: List[str] = []
    for t in tags:
        clean = re.sub(r"[^a-z0-9]", "", t.lower())
        if clean and clean not in seen:
            seen.append(clean)
    return seen[:4]


def devto_payload(
    md: str,
    *,
    tags: Sequence[str] = (),
    published: bool = False,
    canonical_url: str = "",
    main_image: str = "",
) -> dict:
    article = {
        "title": title_of(md),
        "body_markdown": strip_title(md).lstrip(),
        "published": bool(published),
        "description": summary_of(md),
        "tags": ",".join(devto_tags(tags)),
    }
    if canonical_url:
        article["canonical_url"] = canonical_url
    if main_image:
        article["main_image"] = main_image
    return {"article": article}


def publish_devto(api_key: str, payload: dict) -> dict:
    if not api_key:
        raise PublishError("No Dev.to API key. Create one at dev.to/settings/extensions.")
    data = _post_json(f"{config.DEVTO_API_URL}/articles", payload, {"api-key": api_key})
    url = data.get("url") or (f"https://dev.to{data['path']}" if data.get("path") else "")
    log.info("Dev.to article created id=%s published=%s", data.get("id"), data.get("published"))
    return {"id": data.get("id"), "url": url, "published": data.get("published", payload["article"]["published"])}


# ── Hashnode ───────────────────────────────────────────────────────────────

HASHNODE_CREATE_DRAFT = """
mutation CreateDraft($input: CreateDraftInput!) {
  createDraft(input: $input) { draft { id slug title } }
}
"""

HASHNODE_PUBLISH_POST = """
mutation PublishPost($input: PublishPostInput!) {
  publishPost(input: $input) { post { id slug url } }
}
"""


def hashnode_tags(tags: Sequence[str]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for t in tags:
        name = t.strip()
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        if slug and slug not in {x["slug"] for x in out}:
            out.append({"slug": slug, "name": name})
    return out[:5]


def hashnode_input(md: str, publication_id: str, *, tags: Sequence[str] = ()) -> dict:
    data = {
        "title": title_of(md),
        "contentMarkdown": strip_title(md).lstrip(),
        "publicationId": publication_id,
        "tags": hashnode_tags(tags),
    }
    subtitle = summary_of(md, max_chars=150)
    if subtitle:
        data["subtitle"] = subtitle
    return data


def publish_hashnode(token: str, publication_id: str, md: str, *,
                     tags: Sequence[str] = (), draft: bool = True) -> dict:
    if not token:
        raise PublishError("No Hashnode token. Create one at hashnode.com/settings/developer.")
    if not publication_id:
        raise PublishError("No Hashnode publication id (Dashboard → your blog → the id in the URL).")
    query = HASHNODE_CREATE_DRAFT if draft else HASHNODE_PUBLISH_POST
    payload = {"query": query, "variables": {"input": hashnode_input(md, publication_id, tags=tags)}}
    data = _post_json(config.HASHNODE_API_URL, payload, {"Authorization": token}, timeout=300)
    if data.get("errors"):
        msgs = "; ".join(e.get("message", "?") for e in data["errors"])
        raise PublishError(f"Hashnode rejected the request: {msgs}")
    body = (data.get("data") or {})
    if draft:
        d = (body.get("createDraft") or {}).get("draft") or {}
        log.info("Hashnode draft created id=%s", d.get("id"))
        return {"id": d.get("id"), "url": "", "published": False}
    p = (body.get("publishPost") or {}).get("post") or {}
    log.info("Hashnode post published id=%s", p.get("id"))
    return {"id": p.get("id"), "url": p.get("url", ""), "published": True}


def suggested_tags(plan: Optional[dict], md: str) -> List[str]:
    """A starting tag list: blog kind plus frequent capitalised terms in headings."""
    tags: List[str] = []
    kind = (plan or {}).get("blog_kind", "")
    if kind:
        tags.append(kind.replace("_", ""))
    words: Dict[str, int] = {}
    for h in re.findall(r"^##+\s+(.+)$", md, re.M):
        for w in re.findall(r"\b[A-Za-z][A-Za-z0-9]{2,}\b", h):
            if w[0].isupper() and w.lower() not in {"the", "and", "for", "with", "how", "why", "what",
                                                     "references", "conclusion", "introduction"}:
                words[w.lower()] = words.get(w.lower(), 0) + 1
    tags += [w for w, _ in sorted(words.items(), key=lambda kv: -kv[1])]
    return list(dict.fromkeys(tags))[:4]


def split_tags(text: str) -> List[str]:
    return [t.strip() for t in re.split(r"[,\n]", text or "") if t.strip()]

