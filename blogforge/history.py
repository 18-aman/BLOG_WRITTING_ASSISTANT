"""Saved blogs and every version of their text, in one SQLite file.

blogs     one row per generated blog (its folder, topic, plan, sources, stats)
versions  the full Markdown after each change: generated, rewrite, restore,
          imported. A rewrite also stores the section text it replaced, so
          per-section "restore" survives restarts.

The Markdown files in outputs/ stay the source of truth for the current
text; this database is the index and the undo history.
"""
from __future__ import annotations

import difflib
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from blogforge import config
from blogforge.textutil import count_words

SCHEMA = """
CREATE TABLE IF NOT EXISTS blogs (
    id            INTEGER PRIMARY KEY,
    output_dir    TEXT UNIQUE NOT NULL,
    topic         TEXT,
    title         TEXT,
    mode          TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    word_count    INTEGER,
    sources_cited INTEGER,
    critic_score  REAL,
    plan_json     TEXT,
    evidence_json TEXT,
    metadata_json TEXT
);
CREATE TABLE IF NOT EXISTS versions (
    id           INTEGER PRIMARY KEY,
    blog_id      INTEGER NOT NULL REFERENCES blogs(id) ON DELETE CASCADE,
    created_at   TEXT NOT NULL,
    kind         TEXT NOT NULL,
    section_key  TEXT,
    section      TEXT,
    instructions TEXT,
    before       TEXT,
    content      TEXT NOT NULL,
    word_count   INTEGER
);
CREATE INDEX IF NOT EXISTS versions_by_blog ON versions(blog_id, id);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _connect(db: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db or config.HISTORY_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def _dump(obj: Any) -> str:
    def default(o):
        if hasattr(o, "model_dump"):
            return o.model_dump()
        return str(o)
    return json.dumps(obj, default=default, ensure_ascii=False)


def _title(md: str, fallback: str = "") -> str:
    for line in md.splitlines():
        if line.startswith("# "):
            return line[2:].strip() or fallback
    return fallback


def _key(output_dir: str | Path) -> str:
    return str(Path(output_dir).resolve())


# ── writing ───────────────────────────────────────────────────────────────

def record_blog(out: Dict[str, Any], *, db: Optional[Path] = None, kind: str = "generated") -> Optional[int]:
    """Store a finished run (the graph's final state). Returns the blog id.

    Re-recording the same folder updates the row and adds a version only if
    the text changed."""
    md = out.get("final") or ""
    if not md or not out.get("output_dir"):
        return None
    meta = dict(out.get("metadata") or {})
    plan = out.get("plan")
    if hasattr(plan, "model_dump"):
        plan = plan.model_dump()
    now = _now()
    row = {
        "output_dir": _key(out["output_dir"]),
        "topic": out.get("topic", ""),
        "title": _title(md, (plan or {}).get("blog_title", "") if isinstance(plan, dict) else ""),
        "mode": out.get("mode", ""),
        "word_count": meta.get("word_count") or count_words(md),
        "sources_cited": meta.get("sources_cited"),
        "critic_score": meta.get("critic_score_final") or None,
        "plan_json": _dump(plan) if plan else None,
        "evidence_json": _dump(out.get("evidence") or []),
        "metadata_json": _dump(meta),
    }
    with closing(_connect(db)) as conn, conn:
        existing = conn.execute("SELECT id FROM blogs WHERE output_dir = ?", (row["output_dir"],)).fetchone()
        if existing:
            blog_id = existing["id"]
            sets = ", ".join(f"{k} = :{k}" for k in row if k != "output_dir")
            conn.execute(f"UPDATE blogs SET {sets}, updated_at = :now WHERE id = :id",
                         {**row, "now": now, "id": blog_id})
        else:
            cols = ", ".join(row) + ", created_at, updated_at"
            vals = ", ".join(f":{k}" for k in row) + ", :now, :now"
            blog_id = conn.execute(f"INSERT INTO blogs ({cols}) VALUES ({vals})", {**row, "now": now}).lastrowid
        last = conn.execute("SELECT content FROM versions WHERE blog_id = ? ORDER BY id DESC LIMIT 1",
                            (blog_id,)).fetchone()
        if last is None or last["content"] != md:
            _insert_version(conn, blog_id, md, kind)
    return blog_id


def _insert_version(conn, blog_id: int, md: str, kind: str, **extra) -> int:
    vid = conn.execute(
        "INSERT INTO versions (blog_id, created_at, kind, section_key, section, instructions, before, content, word_count)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (blog_id, _now(), kind, extra.get("section_key"), extra.get("section"),
         extra.get("instructions"), extra.get("before"), md, count_words(md)),
    ).lastrowid
    conn.execute("UPDATE blogs SET updated_at = ?, word_count = ?, title = COALESCE(?, title) WHERE id = ?",
                 (_now(), count_words(md), _title(md) or None, blog_id))
    return vid


def add_version(
    blog_id: int,
    md: str,
    kind: str,
    *,
    section_key: Optional[str] = None,
    section: Optional[str] = None,
    instructions: Optional[str] = None,
    before: Optional[str] = None,
    db: Optional[Path] = None,
) -> int:
    """Record a change: kind is "rewrite", "restore" or "edit"."""
    with closing(_connect(db)) as conn, conn:
        return _insert_version(conn, blog_id, md, kind, section_key=section_key, section=section,
                               instructions=instructions, before=before)


def sync_outputs(output_dir: Optional[Path] = None, *, db: Optional[Path] = None) -> int:
    """Add blogs that exist on disk but not in the database (older runs).
    Returns how many were imported."""
    root = Path(output_dir or config.OUTPUT_DIR)
    if not root.is_dir():
        return 0
    with closing(_connect(db)) as conn:
        known = {r["output_dir"] for r in conn.execute("SELECT output_dir FROM blogs")}
    added = 0
    for md_path in sorted(root.glob(f"*/{config.BLOG_FILENAME}"), key=lambda p: p.stat().st_mtime):
        if _key(md_path.parent) in known:
            continue
        md = md_path.read_text(encoding="utf-8", errors="replace")
        if record_blog({"final": md, "output_dir": str(md_path.parent)}, db=db, kind="imported"):
            added += 1
    return added


def forget_blog(blog_id: int, *, db: Optional[Path] = None) -> None:
    """Remove a blog and its versions from the history (files on disk are kept)."""
    with closing(_connect(db)) as conn, conn:
        conn.execute("DELETE FROM blogs WHERE id = ?", (blog_id,))


# ── reading ───────────────────────────────────────────────────────────────

def list_blogs(query: str = "", limit: int = 50, *, db: Optional[Path] = None) -> List[Dict[str, Any]]:
    sql = ("SELECT b.id, b.output_dir, b.topic, b.title, b.mode, b.created_at, b.updated_at, b.word_count,"
           " b.sources_cited, b.critic_score, (SELECT COUNT(*) FROM versions v WHERE v.blog_id = b.id) AS versions"
           " FROM blogs b")
    args: list = []
    if query.strip():
        sql += " WHERE b.title LIKE ? OR b.topic LIKE ?"
        args += [f"%{query.strip()}%"] * 2
    sql += " ORDER BY b.updated_at DESC, b.id DESC LIMIT ?"
    args.append(limit)
    with closing(_connect(db)) as conn:
        return [dict(r) for r in conn.execute(sql, args)]


def get_blog(blog_id: int, *, db: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The blog row with plan/evidence/metadata decoded and its current text.
    The text comes from blog.md if it still exists, else the latest version."""
    with closing(_connect(db)) as conn:
        r = conn.execute("SELECT * FROM blogs WHERE id = ?", (blog_id,)).fetchone()
        if r is None:
            return None
        last = conn.execute("SELECT content FROM versions WHERE blog_id = ? ORDER BY id DESC LIMIT 1",
                            (blog_id,)).fetchone()
    blog = dict(r)
    for col in ("plan_json", "evidence_json", "metadata_json"):
        raw = blog.pop(col)
        blog[col[:-5]] = json.loads(raw) if raw else None
    md_path = Path(blog["output_dir"]) / config.BLOG_FILENAME
    if md_path.is_file():
        blog["final"] = md_path.read_text(encoding="utf-8", errors="replace")
    else:
        blog["final"] = last["content"] if last else ""
    return blog


def versions(blog_id: int, *, db: Optional[Path] = None) -> List[Dict[str, Any]]:
    """All versions, oldest first, without the full text."""
    with closing(_connect(db)) as conn:
        rows = conn.execute(
            "SELECT id, created_at, kind, section_key, section, instructions, word_count"
            " FROM versions WHERE blog_id = ? ORDER BY id", (blog_id,)).fetchall()
    return [dict(r) for r in rows]


def version_text(version_id: int, *, db: Optional[Path] = None) -> str:
    with closing(_connect(db)) as conn:
        r = conn.execute("SELECT content FROM versions WHERE id = ?", (version_id,)).fetchone()
    return r["content"] if r else ""


def section_history(blog_id: int, section_key: str, *, db: Optional[Path] = None) -> List[Dict[str, str]]:
    """Earlier texts of one section, oldest first: [{"label", "md"}]."""
    with closing(_connect(db)) as conn:
        rows = conn.execute(
            "SELECT before, created_at FROM versions WHERE blog_id = ? AND section_key = ?"
            " AND kind = 'rewrite' AND before IS NOT NULL ORDER BY id", (blog_id, str(section_key))).fetchall()
    out = []
    for i, r in enumerate(rows, start=1):
        label = f"v{i} · original" if i == 1 else f"v{i} · {r['created_at'][11:16]}"
        out.append({"label": label, "md": r["before"]})
    return out


def diff(old: str, new: str, *, context: int = 2) -> str:
    """Unified diff between two versions of a blog (line based)."""
    return "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile="selected version", tofile="current", n=context,
    ))
