from __future__ import annotations

import json
import os
import re
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, List, Iterator, Tuple

import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────
# Import your compiled LangGraph app
# ─────────────────────────────────────────────
from backend import app, regenerate_section
import config

# How many writer workers may run in parallel (MAX_CONCURRENCY in .env).
# Free tiers have tight tokens-per-minute limits: keep 1 there.
MAX_CONCURRENCY = config.MAX_CONCURRENCY

# ─────────────────────────────────────────────
# Page config — must be first Streamlit call
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="BlogForge · AI Blog Writer",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — editorial dark theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0f0f11;
    --surface:   #17171a;
    --surface2:  #1e1e23;
    --border:    #2a2a32;
    --border2:   #363640;
    --amber:     #f5a623;
    --amber-dim: #b87816;
    --amber-glow:#f5a62322;
    --text:      #e8e8ee;
    --muted:     #888894;
    --green:     #3ecf8e;
    --red:       #f66;
    --blue:      #60a5fa;
    --purple:    #a78bfa;
}

/* ── Global ── */
html, body, .stApp {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

/* ── Header / title ── */
.brand-header {
    display: flex;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 4px;
}
.brand-title {
    font-family: 'Instrument Serif', serif;
    font-size: 2.4rem;
    color: var(--text);
    letter-spacing: -0.02em;
    margin: 0;
}
.brand-dot {
    color: var(--amber);
}
.brand-sub {
    font-size: 0.78rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 500;
}

/* ── Stat cards ── */
.stat-row {
    display: flex;
    gap: 12px;
    margin: 16px 0 24px;
    flex-wrap: wrap;
}
.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 20px;
    flex: 1;
    min-width: 110px;
    transition: border-color 0.2s;
}
.stat-card:hover { border-color: var(--border2); }
.stat-val {
    font-family: 'Instrument Serif', serif;
    font-size: 1.9rem;
    color: var(--amber);
    line-height: 1;
    margin-bottom: 4px;
}
.stat-lbl {
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

/* ── Pipeline progress ── */
.pipeline {
    display: flex;
    align-items: center;
    gap: 6px;
    margin: 20px 0;
    flex-wrap: wrap;
}
.pipe-step {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--muted);
    transition: all 0.3s;
}
.pipe-step.active {
    border-color: var(--amber);
    background: var(--amber-glow);
    color: var(--amber);
}
.pipe-step.done {
    border-color: var(--green);
    background: #3ecf8e15;
    color: var(--green);
}
.pipe-arrow { color: var(--border2); font-size: 0.9rem; }

/* ── Evidence cards ── */
.evidence-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 10px;
    transition: border-color 0.2s;
}
.evidence-card:hover { border-color: var(--border2); }
.ev-title {
    font-weight: 500;
    font-size: 0.9rem;
    color: var(--text);
    margin-bottom: 6px;
}
.ev-url {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--blue);
    word-break: break-all;
    margin-bottom: 6px;
}
.ev-meta {
    font-size: 0.72rem;
    color: var(--muted);
}
.ev-snippet {
    font-size: 0.82rem;
    color: var(--muted);
    margin-top: 6px;
    font-style: italic;
    border-left: 2px solid var(--border2);
    padding-left: 10px;
}
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.badge-green  { background:#3ecf8e22; color: var(--green); border:1px solid #3ecf8e44; }
.badge-amber  { background:#f5a62322; color: var(--amber); border:1px solid #f5a62344; }
.badge-purple { background:#a78bfa22; color: var(--purple); border:1px solid #a78bfa44; }
.badge-blue   { background:#60a5fa22; color: var(--blue);   border:1px solid #60a5fa44; }
.badge-muted  { background:#88889422; color: var(--muted);  border:1px solid #88889444; }

/* ── Task cards ── */
.task-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--amber);
    border-radius: 0 8px 8px 0;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.task-id {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--amber);
    font-weight: 600;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.task-title {
    font-weight: 600;
    font-size: 0.92rem;
    color: var(--text);
    margin-bottom: 6px;
}
.task-goal {
    font-size: 0.8rem;
    color: var(--muted);
    margin-bottom: 8px;
    font-style: italic;
}
.task-meta {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    align-items: center;
}

/* ── Mode badge in sidebar ── */
.mode-indicator {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 10px 14px;
    border-radius: 8px;
    margin-top: 8px;
    font-size: 0.82rem;
    font-weight: 500;
}
.mode-closed { background:#3ecf8e15; color: var(--green);  border:1px solid #3ecf8e30; }
.mode-hybrid { background:#f5a62315; color: var(--amber);  border:1px solid #f5a62330; }
.mode-open   { background:#60a5fa15; color: var(--blue);   border:1px solid #60a5fa30; }

/* ── Markdown preview ── */
.preview-wrap {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 36px 48px;
    max-width: 820px;
}
.preview-wrap h1 {
    font-family: 'Instrument Serif', serif !important;
    font-size: 2.2rem !important;
    color: var(--text) !important;
    border-bottom: 1px solid var(--border) !important;
    padding-bottom: 16px !important;
    margin-bottom: 28px !important;
}
.preview-wrap h2 {
    font-family: 'Instrument Serif', serif !important;
    font-size: 1.45rem !important;
    color: var(--text) !important;
    margin-top: 36px !important;
}
.preview-wrap h3 {
    font-size: 1.05rem !important;
    color: var(--amber) !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
    font-size: 0.82rem !important;
    margin-top: 24px !important;
}
.preview-wrap p { line-height: 1.75; color: #d0d0da; }
.preview-wrap code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84em;
    background: var(--surface2);
    padding: 2px 6px;
    border-radius: 4px;
    color: var(--amber);
}
.preview-wrap pre {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
    overflow-x: auto;
}
.preview-wrap pre code {
    background: none;
    padding: 0;
    color: #c0c0cc;
}
.preview-wrap blockquote {
    border-left: 3px solid var(--amber);
    padding-left: 16px;
    color: var(--muted);
    font-style: italic;
}
.preview-wrap a { color: var(--blue); }

/* ── SEO panel ── */
.seo-panel {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
    margin-top: 16px;
}
.seo-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: 8px;
}
.keyword-chip {
    display: inline-block;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 3px 10px;
    font-size: 0.78rem;
    color: var(--text);
    margin: 3px 3px 3px 0;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Log area ── */
.log-entry {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--muted);
    padding: 4px 0;
    border-bottom: 1px solid var(--border);
}

/* ── Buttons ── */
.stButton > button {
    background: var(--amber) !important;
    color: #0f0f11 !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    font-size: 0.9rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }
.stButton > button[kind="secondary"] {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}
.stDownloadButton > button {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
}
.stDownloadButton > button:hover {
    border-color: var(--amber) !important;
    color: var(--amber) !important;
}

/* ── Text inputs ── */
.stTextArea textarea, .stTextInput input {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--amber) !important;
    box-shadow: 0 0 0 2px var(--amber-glow) !important;
}

/* ── Date input ── */
.stDateInput input {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border: none !important;
    padding: 10px 20px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    border-bottom: 2px solid transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--amber) !important;
    border-bottom-color: var(--amber) !important;
}

/* ── Dividers ── */
hr { border-color: var(--border) !important; }

/* ── Selectbox ── */
.stSelectbox div[data-baseweb="select"] > div {
    background: var(--surface2) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--surface) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}

/* ── Info / warning ── */
.stAlert {
    background: var(--surface2) !important;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
}

/* ── Section rewrite panel ── */
.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin: 24px 0 6px;
}
.section-title-label {
    font-family: 'Instrument Serif', serif;
    font-size: 1.1rem;
    color: var(--text);
}
.regen-panel {
    background: var(--surface2);
    border: 1px solid var(--amber);
    border-radius: 8px;
    padding: 16px 20px;
    margin: 0 0 20px;
    animation: fadeIn 0.2s ease;
}
.regen-label {
    font-size: 0.75rem;
    color: var(--amber);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
    margin-bottom: 10px;
}
@keyframes fadeIn { from { opacity:0; transform:translateY(-6px); } to { opacity:1; transform:none; } }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def blog_base_dir(out: Optional[Dict[str, Any]]) -> Path:
    """Folder the current blog lives in; its images are in <folder>/images."""
    if out and out.get("output_dir"):
        return Path(out["output_dir"])
    return Path(".")


def save_blog(out: Dict[str, Any]) -> None:
    """Write the current blog text back to its blog.md, so rewrites survive a restart.
    Only for blogs in the outputs/ layout (never overwrite other .md files)."""
    target = blog_base_dir(out) / config.BLOG_FILENAME
    if out.get("final") and target.exists():
        target.write_text(out["final"], encoding="utf-8")


def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(md_filename, md_text.encode("utf-8"))
        if images_dir.exists() and images_dir.is_dir():
            for p in images_dir.rglob("*"):
                if p.is_file():
                    # keep the images/ prefix so the .md's relative links work
                    z.write(p, arcname=str(Path("images") / p.relative_to(images_dir)))
    return buf.getvalue()


def images_zip(images_dir: Path) -> Optional[bytes]:
    if not images_dir.exists() or not images_dir.is_dir():
        return None
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in images_dir.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p.relative_to(images_dir)))
    return buf.getvalue()


def try_stream(
    graph_app,
    inputs: Dict[str, Any],
    run_config: Optional[Dict[str, Any]] = None,
) -> Iterator[Tuple[str, Any]]:
    """
    Stream the graph ONCE in 'updates' mode, accumulating each node's output
    into a running state dict. Yields ('updates', step) for live UI, then
    ('final', accumulated_state). Errors (rate limit, schema error, ...) are
    raised once; the graph is never re-run.
    """
    current: Dict[str, Any] = dict(inputs)
    for step in graph_app.stream(inputs, stream_mode="updates", config=run_config):
        yield ("updates", step)
        if isinstance(step, dict):
            for node_out in step.values():
                if isinstance(node_out, dict):
                    _merge_update(current, node_out)

    # Never re-run the graph here: a second run would double token usage and
    # re-hit the rate limit. If there's no final output, say so.
    if not current.get("final"):
        raise RuntimeError("The pipeline finished without producing a blog.")
    yield ("final", current)


def _merge_update(state: Dict[str, Any], update: Dict[str, Any]) -> None:
    """Apply one node's update. 'sections' is appended (each worker sends one
    section), mirroring the operator.add reducer in the backend State."""
    for k, v in update.items():
        if k == "sections" and isinstance(v, list):
            existing = {tid for tid, _ in state.get("sections") or []}
            state["sections"] = list(state.get("sections") or []) + [
                s for s in v if s[0] not in existing
            ]
        else:
            state[k] = v


def extract_latest_state(current_state: Dict[str, Any], step_payload: Any) -> Dict[str, Any]:
    if isinstance(step_payload, dict):
        if len(step_payload) == 1 and isinstance(next(iter(step_payload.values())), dict):
            _merge_update(current_state, next(iter(step_payload.values())))
        else:
            _merge_update(current_state, step_payload)
    return current_state


# ─────────────────────────────────────────────
# Markdown renderer (supports local images)
# ─────────────────────────────────────────────
_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")


def _resolve_image_path(src: str, base_dir: Path) -> Path:
    src = src.strip()
    if src.startswith("./"):
        src = src[2:]
    return (base_dir / src).resolve()


def render_markdown_with_local_images(md: str, base_dir: Path = Path(".")):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md, unsafe_allow_html=False)
        return

    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        before = md[last : m.start()]
        if before:
            parts.append(("md", before))
        alt = (m.group("alt") or "").strip()
        src = (m.group("src") or "").strip()
        parts.append(("img", f"{alt}|||{src}"))
        last = m.end()

    tail = md[last:]
    if tail:
        parts.append(("md", tail))

    i = 0
    while i < len(parts):
        kind, payload = parts[i]
        if kind == "md":
            st.markdown(payload, unsafe_allow_html=False)
            i += 1
            continue

        alt, src = payload.split("|||", 1)
        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            if nxt.strip():
                first_line = nxt.splitlines()[0].strip()
                mcap = _CAPTION_LINE_RE.match(first_line)
                if mcap:
                    caption = mcap.group("cap").strip()
                    rest = "\n".join(nxt.splitlines()[1:])
                    parts[i + 1] = ("md", rest)

        if src.startswith("http://") or src.startswith("https://"):
            st.image(src, caption=caption or (alt or None), width="stretch")
        else:
            img_path = _resolve_image_path(src, base_dir)
            if img_path.exists():
                st.image(str(img_path), caption=caption or (alt or None), width="stretch")
            else:
                st.warning(f"Image not found: `{src}`")
        i += 1


# ─────────────────────────────────────────────
# Past blogs helpers
# ─────────────────────────────────────────────
def list_past_blogs() -> List[Path]:
    # New layout: outputs/<slug>-<timestamp>/blog.md
    files = [p for p in config.OUTPUT_DIR.glob(f"*/{config.BLOG_FILENAME}") if p.is_file()]
    # Older blogs were saved as <slug>.md in the project root.
    files += [
        p for p in config.PROJECT_ROOT.glob("*.md")
        if p.is_file() and p.name.lower() not in {"readme.md", "claude.md"}
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def read_md_file(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def extract_title_from_md(md: str, fallback: str) -> str:
    for line in md.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            return t or fallback
    return fallback


def _count_words_approx(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _reading_time(text: str) -> int:
    return max(1, round(_count_words_approx(text) / 200))


# ─────────────────────────────────────────────
# Pipeline node labels
# ─────────────────────────────────────────────
PIPELINE_STEPS = ["router", "research", "orchestrator", "worker", "reducer"]
STEP_LABELS = {
    "router":       "🔀 Router",
    "research":     "🔎 Research",
    "orchestrator": "🧩 Plan",
    "worker":       "✍️ Write",
    "reducer":      "🖼️ Assemble",
}

def render_pipeline(active_node: Optional[str], done_nodes: set):
    steps_html = ""
    for i, step in enumerate(PIPELINE_STEPS):
        if step in done_nodes:
            cls = "done"
        elif step == active_node:
            cls = "active"
        else:
            cls = ""
        label = STEP_LABELS.get(step, step)
        steps_html += f'<div class="pipe-step {cls}">{label}</div>'
        if i < len(PIPELINE_STEPS) - 1:
            steps_html += '<span class="pipe-arrow">›</span>'
    st.markdown(f'<div class="pipeline">{steps_html}</div>', unsafe_allow_html=True)


def mode_html(mode: str) -> str:
    if mode == "closed_book":
        return '<div class="mode-indicator mode-closed">📚 Closed book — no web research needed</div>'
    elif mode == "hybrid":
        return '<div class="mode-indicator mode-hybrid">🔀 Hybrid — evergreen + current examples</div>'
    elif mode == "open_book":
        return '<div class="mode-indicator mode-open">🌐 Open book — live web research</div>'
    return ""


def kind_badge(kind: str) -> str:
    colors = {
        "explainer": "badge-blue",
        "tutorial": "badge-green",
        "news_roundup": "badge-amber",
        "comparison": "badge-purple",
        "system_design": "badge-muted",
    }
    return f'<span class="badge {colors.get(kind, "badge-muted")}">{kind.replace("_"," ")}</span>'


# ─────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────
if "last_out" not in st.session_state:
    st.session_state["last_out"] = None
if "logs" not in st.session_state:
    st.session_state["logs"] = []
if "done_nodes" not in st.session_state:
    st.session_state["done_nodes"] = set()
if "active_node" not in st.session_state:
    st.session_state["active_node"] = None
# Section rewrite state
if "regen_open" not in st.session_state:
    st.session_state["regen_open"] = None   # task_id of the open rewrite panel
if "regen_history" not in st.session_state:
    st.session_state["regen_history"] = {}  # task_id → list of (label, md) versions


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 8px 0 20px;">
        <div class="brand-title">Blog<span class="brand-dot">Forge</span></div>
        <div class="brand-sub">AI-powered blog writer</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**✍️ New Blog**")
    topic = st.text_area(
        "Topic",
        placeholder="e.g. How Rust's borrow checker prevents data races\nor: Latest developments in multimodal LLMs this week",
        height=110,
        label_visibility="collapsed",
    )
    as_of = st.date_input("As-of date", value=date.today(), help="Research will be anchored to this date.")

    run_btn = st.button("🚀 Generate Blog", type="primary", width="stretch")

    # ── Past blogs ──
    st.divider()
    st.markdown("**📂 Past Blogs**")

    past_files = list_past_blogs()
    if not past_files:
        st.caption("No saved blogs yet. Generated blogs are saved as .md files in the working directory.")
        selected_md_file = None
    else:
        options: List[str] = []
        file_by_label: Dict[str, Path] = {}
        for p in past_files[:40]:
            try:
                md_text = read_md_file(p)
                title = extract_title_from_md(md_text, p.stem)
                wc = _count_words_approx(md_text)
                rt = _reading_time(md_text)
                label = f"{title[:42]}{'…' if len(title) > 42 else ''}"
            except Exception:
                label = p.stem
            if label in file_by_label:  # same title twice: add the date to tell them apart
                label = f"{label} · {p.parent.name[-15:]}"
            options.append(label)
            file_by_label[label] = p

        selected_label = st.radio(
            "Select blog",
            options=options,
            index=0,
            label_visibility="collapsed",
        )
        selected_md_file = file_by_label.get(selected_label)

        col_load, col_del = st.columns([2, 1])
        with col_load:
            if st.button("📂 Load", width="stretch"):
                if selected_md_file:
                    md_text = read_md_file(selected_md_file)
                    st.session_state["last_out"] = {
                        "plan": None,
                        "evidence": [],
                        "image_specs": [],
                        "final": md_text,
                        "output_dir": str(selected_md_file.parent),
                        "metadata": {
                            "word_count": _count_words_approx(md_text),
                            "reading_time_minutes": _reading_time(md_text),
                            "section_count": len([l for l in md_text.splitlines() if l.startswith("## ")]),
                            "has_code": "```" in md_text,
                            "has_images": "![" in md_text,
                            "generated_at": selected_md_file.stat().st_mtime,
                        },
                    }
                    st.rerun()


# ─────────────────────────────────────────────
# Main area header
# ─────────────────────────────────────────────
st.markdown("""
<div class="brand-header">
    <div class="brand-title">Blog<span class="brand-dot">Forge</span></div>
    <div class="brand-sub">Powered by LangGraph</div>
</div>
<hr style="margin:8px 0 20px;">
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Run graph
# ─────────────────────────────────────────────
logs: List[str] = []

def log(msg: str):
    logs.append(msg)

if run_btn:
    if not topic.strip():
        st.warning("⚠️ Please enter a topic first.")
        st.stop()

    # Reset state for new run
    st.session_state["logs"] = []
    st.session_state["done_nodes"] = set()
    st.session_state["active_node"] = None

    inputs: Dict[str, Any] = {
        "topic": topic.strip(),
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of.isoformat(),
        "recency_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
        "metadata": None,
        "output_dir": "",
    }

    # Throttle parallel workers so Groq's TPM limit isn't blown by the fanout.
    run_config: Dict[str, Any] = {"max_concurrency": MAX_CONCURRENCY}

    # ── Live progress area ──
    progress_container = st.container()
    with progress_container:
        pipeline_placeholder = st.empty()
        status_placeholder = st.empty()
        detail_placeholder = st.empty()

    current_state: Dict[str, Any] = {}
    last_node = None
    done_nodes: set = set()

    def _render_live(active: str, done: set, state: dict):
        with pipeline_placeholder.container():
            render_pipeline(active, done)
        with detail_placeholder.container():
            cols = st.columns(4)
            cols[0].metric("Mode", state.get("mode") or "—")
            cols[1].metric("Queries", len(state.get("queries") or []))
            cols[2].metric("Evidence", len(state.get("evidence") or []))
            sections_done = len(state.get("sections") or [])
            plan_val = state.get("plan")
            if hasattr(plan_val, "tasks"):
                total_tasks = len(plan_val.tasks)
            elif isinstance(plan_val, dict):
                total_tasks = len(plan_val.get("tasks", []))
            else:
                total_tasks = 0
            cols[3].metric("Sections", f"{sections_done}/{total_tasks}" if total_tasks else sections_done)

    _render_live(None, done_nodes, current_state)

    try:
        for kind, payload in try_stream(app, inputs, run_config=run_config):
            if kind in ("updates", "values"):
                node_name = None
                if isinstance(payload, dict) and len(payload) == 1 and isinstance(next(iter(payload.values())), dict):
                    node_name = next(iter(payload.keys()))

                if node_name and node_name != last_node:
                    if last_node and last_node in PIPELINE_STEPS:
                        done_nodes.add(last_node)
                    last_node = node_name
                    step_label = STEP_LABELS.get(node_name, node_name)
                    status_placeholder.info(f"Running **{step_label}**…")

                current_state = extract_latest_state(current_state, payload)
                _render_live(node_name, done_nodes, current_state)
                log(f"[{kind}:{node_name}] {json.dumps(payload, default=str)[:800]}")

            elif kind == "final":
                out = payload
                st.session_state["last_out"] = out
                st.session_state["logs"].extend(logs)
                for s in PIPELINE_STEPS:
                    done_nodes.add(s)
                _render_live(None, done_nodes, current_state)
                status_placeholder.success("✅ Blog generated successfully!")
                detail_placeholder.empty()
                log("[final] Done")
    except Exception as e:
        st.session_state["logs"].extend(logs)
        status_placeholder.error(f"Generation failed: {e}")
        st.exception(e)
        st.stop()

    st.session_state["logs"].extend(logs)
    st.rerun()


# ─────────────────────────────────────────────
# Render result
# ─────────────────────────────────────────────
out = st.session_state.get("last_out")

if not out:
    # Empty state — show a prompt
    st.markdown("""
    <div style="text-align:center; padding: 80px 20px; color: #888894;">
        <div style="font-family:'Instrument Serif',serif; font-size:3rem; margin-bottom:12px; color:#2a2a32;">✍️</div>
        <div style="font-size:1.1rem; color:#e8e8ee; margin-bottom:8px;">Enter a topic and click <b>Generate Blog</b></div>
        <div style="font-size:0.85rem;">BlogForge will research, plan, write, and illustrate a complete post for you.</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Stats bar ──
final_md = out.get("final") or ""
metadata = out.get("metadata") or {}
plan_obj = out.get("plan")

if isinstance(plan_obj, dict):
    plan_dict = plan_obj
elif hasattr(plan_obj, "model_dump"):
    plan_dict = plan_obj.model_dump()
else:
    plan_dict = {}

word_count    = metadata.get("word_count") or _count_words_approx(final_md)
reading_time  = metadata.get("reading_time_minutes") or _reading_time(final_md)
section_count = metadata.get("section_count") or len([l for l in final_md.splitlines() if l.startswith("## ")])
evidence_count = len(out.get("evidence") or [])
sources_cited = metadata.get("sources_cited")
facts_fixed = (metadata.get("facts_fixed") or 0) + (metadata.get("facts_removed") or 0)
sources_label = f"{sources_cited}/{evidence_count}" if sources_cited is not None and evidence_count else str(evidence_count)
has_code = metadata.get("has_code", "```" in final_md)
has_images = metadata.get("has_images", "![" in final_md)

blog_kind = plan_dict.get("blog_kind", "")

st.markdown(f"""
<div class="stat-row">
  <div class="stat-card"><div class="stat-val">{word_count:,}</div><div class="stat-lbl">Words</div></div>
  <div class="stat-card"><div class="stat-val">{reading_time}</div><div class="stat-lbl">Min read</div></div>
  <div class="stat-card"><div class="stat-val">{section_count}</div><div class="stat-lbl">Sections</div></div>
  <div class="stat-card"><div class="stat-val">{sources_label}</div><div class="stat-lbl">Sources cited</div></div>
  <div class="stat-card"><div class="stat-val">{facts_fixed}</div><div class="stat-lbl">Facts fixed</div></div>
  <div class="stat-card"><div class="stat-val">{"✓" if has_code else "—"}</div><div class="stat-lbl">Code</div></div>
  <div class="stat-card"><div class="stat-val">{"✓" if has_images else "—"}</div><div class="stat-lbl">Images</div></div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab_preview, tab_plan, tab_evidence, tab_images, tab_export, tab_logs = st.tabs([
    "📝 Preview",
    "🧩 Plan",
    "🔎 Evidence",
    "🖼️ Visuals",
    "📦 Export",
    "🧾 Logs",
])

# ────────── PREVIEW ──────────
with tab_preview:
    if not final_md:
        st.warning("No content generated yet.")
    else:
        # ── helpers for splitting markdown into sections ──
        def split_into_sections(md: str) -> List[Dict]:
            """
            Split markdown into a list of dicts:
              { "is_intro": bool, "heading": str, "body": str, "full": str }
            The intro is everything before the first ## heading.
            """
            parts = []
            lines = md.splitlines(keepends=True)
            current_heading = None
            current_lines: List[str] = []
            is_intro = True

            for line in lines:
                if re.match(r'^## [^#]', line):
                    block = "".join(current_lines)
                    parts.append({
                        "is_intro": is_intro,
                        "heading": current_heading or "",
                        "body": block,
                        "full": (current_heading + "\n" if current_heading else "") + block,
                    })
                    current_heading = line.rstrip()
                    current_lines = []
                    is_intro = False
                else:
                    current_lines.append(line)

            block = "".join(current_lines)
            parts.append({
                "is_intro": is_intro,
                "heading": current_heading or "",
                "body": block,
                "full": (current_heading + "\n" if current_heading else "") + block,
            })
            return [p for p in parts if p["full"].strip()]

        def reassemble_sections(sections: List[Dict]) -> str:
            return "\n\n".join(s["full"].strip() for s in sections)

        def find_task_for_heading(heading: str, tasks: List[dict]) -> Optional[dict]:
            """Best-effort match a ## heading to a task by title similarity."""
            h = heading.lstrip("#").strip().lower()
            for t in tasks:
                if t.get("title", "").lower() in h or h in t.get("title", "").lower():
                    return t
            return None

        sections = split_into_sections(final_md)
        tasks = plan_dict.get("tasks", []) if plan_dict else []
        evidence_raw = out.get("evidence") or []

        # ── section-level rewrite controls ──
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;">'
            '<span style="font-size:0.82rem;color:var(--muted);">Click <b style=\'color:var(--amber)\'>♻️ Rewrite</b> on any section to regenerate it with custom instructions.</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        updated_sections = list(sections)

        for idx, sec in enumerate(sections):
            heading = sec["heading"]
            is_intro = sec["is_intro"]

            if is_intro:
                st.markdown('<div class="preview-wrap">', unsafe_allow_html=True)
                render_markdown_with_local_images(sec["full"], blog_base_dir(out))
                st.markdown('</div>', unsafe_allow_html=True)
                continue

            heading_text = heading.lstrip("#").strip()
            if heading_text.lower() == "references":
                st.markdown('<div class="preview-wrap">', unsafe_allow_html=True)
                render_markdown_with_local_images(sec["full"], blog_base_dir(out))
                st.markdown('</div>', unsafe_allow_html=True)
                continue
            task_match = find_task_for_heading(heading_text, tasks)
            task_id = task_match["id"] if task_match else f"sec_{idx}"

            col_title, col_btn = st.columns([6, 1])
            with col_title:
                st.markdown(
                    f'<div style="font-family:\'Instrument Serif\',serif;font-size:1.05rem;'
                    f'color:var(--muted);padding:8px 0 2px;border-top:1px solid var(--border);">'
                    f'§ {heading_text}</div>',
                    unsafe_allow_html=True,
                )
            with col_btn:
                btn_key = f"regen_btn_{idx}_{task_id}"
                if st.button("♻️ Rewrite", key=btn_key, help="Regenerate this section with custom instructions"):
                    if st.session_state["regen_open"] == task_id:
                        st.session_state["regen_open"] = None
                    else:
                        st.session_state["regen_open"] = task_id

            if st.session_state["regen_open"] == task_id:
                st.markdown('<div class="regen-panel">', unsafe_allow_html=True)
                st.markdown(f'<div class="regen-label">♻️ Rewriting: {heading_text}</div>', unsafe_allow_html=True)

                instructions = st.text_area(
                    "Editor instructions",
                    placeholder='e.g. "Add a code example in Python"\n"Make it more beginner-friendly"\n"Cut by half and focus on practical tips"',
                    height=90,
                    key=f"instr_{idx}_{task_id}",
                    label_visibility="collapsed",
                )

                col_run, col_cancel, col_hist = st.columns([2, 1, 2])
                with col_run:
                    run_regen = st.button(
                        "🔁 Regenerate Section",
                        key=f"run_regen_{idx}_{task_id}",
                        type="primary",
                        width="stretch",
                    )
                with col_cancel:
                    if st.button("✕ Cancel", key=f"cancel_{idx}_{task_id}", width="stretch"):
                        st.session_state["regen_open"] = None
                        st.rerun()

                history = st.session_state["regen_history"].get(str(task_id), [])
                with col_hist:
                    if history:
                        hist_labels = [h["label"] for h in history]
                        selected_version = st.selectbox(
                            "Restore version",
                            options=["— current —"] + hist_labels,
                            key=f"hist_sel_{idx}_{task_id}",
                            label_visibility="collapsed",
                        )
                        if selected_version != "— current —" and st.button(
                            "⏪ Restore", key=f"restore_{idx}_{task_id}", width="stretch"
                        ):
                            restore_md = next(
                                (h["md"] for h in history if h["label"] == selected_version), None
                            )
                            if restore_md:
                                updated_sections[idx] = {
                                    **sec,
                                    "heading": heading,
                                    "body": restore_md,
                                    "full": heading + "\n" + restore_md,
                                }
                                new_final = reassemble_sections(updated_sections)
                                out_copy = dict(st.session_state["last_out"])
                                out_copy["final"] = new_final
                                save_blog(out_copy)
                                st.session_state["last_out"] = out_copy
                                st.session_state["regen_open"] = None
                                st.rerun()

                st.markdown('</div>', unsafe_allow_html=True)

                if run_regen:
                    with st.spinner(f"Rewriting *{heading_text}*…"):
                        try:
                            old_label = f"v{len(history) + 1} · original" if not history else f"v{len(history) + 1}"
                            hist_entry = {"label": old_label, "md": sec["body"]}
                            history_updated = history + [hist_entry]
                            st.session_state["regen_history"][str(task_id)] = history_updated

                            ev_list = []
                            for e in evidence_raw:
                                if hasattr(e, "model_dump"):
                                    ev_list.append(e.model_dump())
                                elif isinstance(e, dict):
                                    ev_list.append(e)

                            task_spec = task_match if task_match else {
                                "id": idx,
                                "title": heading_text,
                                "goal": f"Cover the topic: {heading_text}",
                                "bullets": ["Cover the main points of this section"],
                                "target_words": len(sec["body"].split()),
                                "tags": [],
                                "requires_research": False,
                                "requires_citations": False,
                                "requires_code": False,
                            }

                            plan_spec = plan_dict if plan_dict else {
                                "blog_title": extract_title_from_md(final_md, "Blog"),
                                "audience": "general",
                                "tone": "informative",
                                "blog_kind": "explainer",
                                "constraints": [],
                                "meta_description": None,
                                "seo_keywords": [],
                                "tasks": [],
                            }

                            new_section_md = regenerate_section(
                                task=task_spec,
                                plan=plan_spec,
                                evidence=ev_list,
                                original_section_md=sec["full"],
                                extra_instructions=instructions,
                                topic=out.get("topic", ""),
                                mode=out.get("mode", "closed_book"),
                                as_of=out.get("as_of", date.today().isoformat()),
                                recency_days=out.get("recency_days", 3650),
                            )

                            first_line = new_section_md.splitlines()[0] if new_section_md else heading
                            rest_body = "\n".join(new_section_md.splitlines()[1:]) if "\n" in new_section_md else ""

                            updated_sections[idx] = {
                                **sec,
                                "heading": first_line,
                                "body": rest_body,
                                "full": new_section_md,
                            }

                            new_final = reassemble_sections(updated_sections)

                            out_copy = dict(st.session_state["last_out"])
                            out_copy["final"] = new_final
                            import re as _re
                            wc = len(_re.findall(r"\b\w+\b", new_final))
                            if out_copy.get("metadata"):
                                out_copy["metadata"] = dict(out_copy["metadata"])
                                out_copy["metadata"]["word_count"] = wc
                                out_copy["metadata"]["reading_time_minutes"] = max(1, round(wc / 200))
                            out_copy["sections_rewritten"] = out_copy.get("sections_rewritten", 0) + 1
                            save_blog(out_copy)
                            st.session_state["last_out"] = out_copy
                            st.session_state["regen_open"] = None
                            st.rerun()

                        except Exception as e:
                            st.error(f"Regeneration failed: {e}")

            st.markdown('<div class="preview-wrap" style="border-top:none;border-radius:0 0 10px 10px;padding-top:12px;">', unsafe_allow_html=True)
            render_markdown_with_local_images(sec["full"], blog_base_dir(out))
            st.markdown('</div>', unsafe_allow_html=True)

        total_rewrites = sum(len(v) for v in st.session_state["regen_history"].values())
        if total_rewrites:
            st.markdown(
                f'<div style="margin-top:20px;padding:10px 16px;background:var(--surface);'
                f'border:1px solid var(--border);border-radius:8px;font-size:0.8rem;color:var(--muted);">'
                f'✍️ <b style="color:var(--amber)">{total_rewrites}</b> section rewrite(s) saved · '
                f'Use the <b>♻️ Rewrite</b> dropdowns above to restore any previous version.'
                f'</div>',
                unsafe_allow_html=True,
            )

# ────────── PLAN ──────────
with tab_plan:
    if not plan_dict:
        st.info("No plan found. The blog may have been loaded from a saved file.")
    else:
        blog_title = plan_dict.get("blog_title", "")
        audience   = plan_dict.get("audience", "")
        tone       = plan_dict.get("tone", "")
        kind       = plan_dict.get("blog_kind", "")
        meta_desc  = plan_dict.get("meta_description", "")
        seo_kw     = plan_dict.get("seo_keywords", [])
        mode_val   = out.get("mode", "")

        st.markdown(f"### {blog_title}")
        st.markdown(
            f'{kind_badge(kind)} '
            f'<span class="badge badge-muted">👥 {audience}</span> '
            f'<span class="badge badge-muted">🎨 {tone}</span>',
            unsafe_allow_html=True,
        )
        if mode_val:
            st.markdown(mode_html(mode_val), unsafe_allow_html=True)

        if meta_desc or seo_kw:
            kw_chips = "".join(f'<span class="keyword-chip">{k}</span>' for k in seo_kw)
            st.markdown(f"""
            <div class="seo-panel">
                <div class="seo-label">SEO</div>
                {f'<p style="font-size:0.85rem;color:#b0b0ba;margin:0 0 12px;">{meta_desc}</p>' if meta_desc else ""}
                <div class="seo-label" style="margin-top:8px;">Keywords</div>
                <div>{kw_chips}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        tasks = plan_dict.get("tasks", [])
        if tasks:
            st.markdown(f"**{len(tasks)} sections planned**")
            for t in sorted(tasks, key=lambda x: x.get("id", 0)):
                flags = []
                if t.get("requires_research"):  flags.append('<span class="badge badge-blue">research</span>')
                if t.get("requires_citations"): flags.append('<span class="badge badge-purple">citations</span>')
                if t.get("requires_code"):      flags.append('<span class="badge badge-green">code</span>')
                tags = "".join(f'<span class="badge badge-muted">{tg}</span>' for tg in (t.get("tags") or []))
                bullets_html = "".join(f"<li style='color:#b0b0ba;font-size:0.82rem;'>{b}</li>" for b in (t.get("bullets") or []))
                st.markdown(f"""
                <div class="task-card">
                    <div class="task-id">Section {t.get('id','')} · {t.get('target_words','')} words</div>
                    <div class="task-title">{t.get('title','')}</div>
                    <div class="task-goal">{t.get('goal','')}</div>
                    <div class="task-meta">{" ".join(flags)} {tags}</div>
                    <ul style="margin:10px 0 0 4px;padding-left:16px;">{bullets_html}</ul>
                </div>
                """, unsafe_allow_html=True)

# ────────── EVIDENCE ──────────
with tab_evidence:
    evidence = out.get("evidence") or []
    if not evidence:
        st.info("No evidence used — blog was generated in closed-book mode, or Tavily API key is not set.")
    else:
        st.markdown(f"**{len(evidence)} sources used**")
        for e in evidence:
            if hasattr(e, "model_dump"):
                e = e.model_dump()
            title    = e.get("title") or "Untitled"
            if e.get("id") is not None:
                title = f"[{e['id']}] {title}"
            url      = e.get("url") or ""
            pub      = e.get("published_at") or ""
            source   = e.get("source") or ""
            snippet  = e.get("snippet") or ""

            pub_badge = f'<span class="badge badge-green">{pub}</span>' if pub else ""
            src_badge = f'<span class="badge badge-muted">{source}</span>' if source else ""
            snippet_html = f'<div class="ev-snippet">{snippet[:180]}{"…" if len(snippet) > 180 else ""}</div>' if snippet else ""

            st.markdown(f"""
            <div class="evidence-card">
                <div class="ev-title">{title}</div>
                <div class="ev-url">{url}</div>
                <div class="ev-meta">{pub_badge} {src_badge}</div>
                {snippet_html}
            </div>
            """, unsafe_allow_html=True)

# ────────── VISUALS ──────────
with tab_images:
    specs = out.get("image_specs") or []
    images_dir = blog_base_dir(out) / "images"
    image_files = sorted(p for p in images_dir.glob("*.png")) if images_dir.exists() else []

    if not specs and not image_files:
        st.info("No visuals for this blog. Diagrams are added only where they help explain something.")
    elif specs:
        ok = sum(1 for s in specs if s.get("status") == "ok")
        st.markdown(f"**{ok} of {len(specs)} planned visual(s) added**")
        kind_label = {"diagram": "🧭 Diagram (Mermaid)", "chart": "📊 Chart (from source data)", "cover": "🎨 Cover"}
        for spec in specs:
            status = spec.get("status", "")
            badge = '<span class="badge badge-green">added</span>' if status == "ok" else \
                f'<span class="badge badge-muted">{status or "planned"}</span>'
            st.markdown(f"""
            <div class="evidence-card">
                <div class="ev-title">{kind_label.get(spec.get('kind'), spec.get('kind', ''))} · {spec.get('title', '')}</div>
                <div class="ev-meta">{badge}</div>
                <div class="ev-snippet">{spec.get('caption') or spec.get('description', '')}</div>
            </div>
            """, unsafe_allow_html=True)
            png = images_dir / spec.get("filename", "")
            if status == "ok" and spec.get("filename") and png.exists():
                st.image(str(png), width="stretch")
            if spec.get("code"):
                with st.expander("Mermaid source (edit it at mermaid.live)"):
                    st.code(spec["code"], language="text")
            if spec.get("data"):
                with st.expander("Chart data"):
                    st.json(spec["data"])
    else:
        # a blog loaded from disk: no specs, just show the files
        cols = st.columns(min(len(image_files), 3))
        for i, p in enumerate(image_files):
            with cols[i % 3]:
                st.image(str(p), caption=p.name, width="stretch")
            src = p.with_suffix(".mmd")
            if src.exists():
                with cols[i % 3].expander("Mermaid source"):
                    st.code(src.read_text(encoding="utf-8"), language="text")

    z = images_zip(images_dir) if image_files else None
    if z:
        st.download_button(
            "⬇️ Download visuals (.zip)",
            data=z,
            file_name="visuals.zip",
            mime="application/zip",
        )

# ────────── EXPORT ──────────
with tab_export:
    if not final_md:
        st.info("Generate a blog first to export.")
    else:
        blog_title = plan_dict.get("blog_title", "") if plan_dict else ""
        if not blog_title:
            blog_title = extract_title_from_md(final_md, "blog")
        md_filename = f"{safe_slug(blog_title)}.md"

        st.markdown("### Download Options")

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "⬇️ Markdown (.md)",
                data=final_md.encode("utf-8"),
                file_name=md_filename,
                mime="text/markdown",
                width="stretch",
            )
        with col2:
            bundle = bundle_zip(final_md, md_filename, blog_base_dir(out) / "images")
            st.download_button(
                "📦 Full Bundle (.zip)",
                data=bundle,
                file_name=f"{safe_slug(blog_title)}_bundle.zip",
                mime="application/zip",
                width="stretch",
            )

        st.markdown("### Copy Raw Markdown")
        st.code(final_md, language="markdown")

        st.markdown("---")
        st.markdown("### Blog Summary")
        generated_at = metadata.get("generated_at", "")
        constraints  = plan_dict.get("constraints", []) if plan_dict else []

        summary_rows = {
            "Title":         blog_title,
            "Kind":          kind_badge(plan_dict.get("blog_kind","")) if plan_dict else "—",
            "Audience":      plan_dict.get("audience","—") if plan_dict else "—",
            "Tone":          plan_dict.get("tone","—") if plan_dict else "—",
            "Word count":    f"{word_count:,}",
            "Reading time":  f"{reading_time} min",
            "Sections":      str(section_count),
            "Sources":       str(evidence_count),
            "Has code":      "Yes" if has_code else "No",
            "Has images":    "Yes" if has_images else "No",
            "Generated":     str(generated_at) if generated_at else "—",
        }
        for k, v in summary_rows.items():
            c1, c2 = st.columns([1, 3])
            c1.markdown(f"<span style='color:var(--muted);font-size:0.82rem;'>{k}</span>", unsafe_allow_html=True)
            c2.markdown(v, unsafe_allow_html=True)

        if constraints:
            st.markdown("**Constraints applied:**")
            for c in constraints:
                st.markdown(f"- {c}")

# ────────── LOGS ──────────
with tab_logs:
    all_logs = st.session_state.get("logs", [])
    if not all_logs:
        st.info("Logs will appear here after the next run.")
    else:
        st.markdown(f"**{len(all_logs)} log entries**")
        log_text = "\n\n".join(all_logs[-100:])
        st.text_area("Event log", value=log_text, height=540, label_visibility="collapsed")
        if st.button("🗑️ Clear logs"):
            st.session_state["logs"] = []
            st.rerun()