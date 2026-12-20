from __future__ import annotations

import hmac
import json
import uuid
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
from langgraph.types import Command

from blogforge import config, export, history, preferences, publish
from blogforge.agents.writer import regenerate_section
from blogforge.graph import app
from blogforge.logging_setup import setup_logging

setup_logging()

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
_CSS = (Path(__file__).parent / "ui" / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)

# Optional password gate for shared deployments (APP_PASSWORD in .env / secrets).
if config.APP_PASSWORD and not st.session_state.get("authed"):
    st.markdown("### 🔒 BlogForge")
    pw = st.text_input("Password", type="password")
    if pw and hmac.compare_digest(pw.encode(), config.APP_PASSWORD.encode()):
        st.session_state["authed"] = True
        st.rerun()
    elif pw:
        st.error("Wrong password.")
    st.stop()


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


@st.cache_data(show_spinner=False, max_entries=8)
def export_file(kind: str, md_text: str, base_dir: str) -> bytes:
    """HTML/DOCX/PDF bytes, cached per blog text so reruns don't rebuild them."""
    base = Path(base_dir)
    if kind == "html":
        return export.to_html(md_text, base).encode("utf-8")
    if kind == "docx":
        return export.to_docx(md_text, base)
    if kind == "pdf":
        return export.to_pdf(md_text, base)
    raise ValueError(kind)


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
    stream_input: Any,
    run_config: Optional[Dict[str, Any]] = None,
    start_state: Optional[Dict[str, Any]] = None,
) -> Iterator[Tuple[str, Any]]:
    """
    Stream the graph ONCE in 'updates' mode, accumulating each node's output
    into a running state dict. Yields ('updates', step) for live UI, then
    ('final', accumulated_state) — or ('interrupt', value) when the run pauses
    for outline review. stream_input is the initial state or a resume Command.
    Errors (rate limit, schema error, ...) are raised once; never re-run.
    """
    current: Dict[str, Any] = dict(start_state or (stream_input if isinstance(stream_input, dict) else {}))
    for step in graph_app.stream(stream_input, stream_mode="updates", config=run_config):
        if isinstance(step, dict) and "__interrupt__" in step:
            yield ("interrupt", step["__interrupt__"][0].value)
            return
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


def basic_metadata(md_text: str) -> Dict[str, Any]:
    return {
        "word_count": _count_words_approx(md_text),
        "reading_time_minutes": _reading_time(md_text),
        "section_count": len([l for l in md_text.splitlines() if l.startswith("## ")]),
        "has_code": "```" in md_text,
        "has_images": "![" in md_text,
    }


def out_from_history(blog: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild the page state of a saved blog, including its plan and sources."""
    md_text = blog["final"]
    metadata = {**(blog.get("metadata") or {}), **basic_metadata(md_text)}
    metadata.setdefault("generated_at", blog["created_at"][:10])
    return {
        "plan": blog.get("plan"),
        "evidence": blog.get("evidence") or [],
        "image_specs": [],
        "final": md_text,
        "output_dir": blog["output_dir"],
        "topic": blog.get("topic") or "",
        "mode": blog.get("mode") or "",
        "metadata": metadata,
        "history_id": blog["id"],
    }


def record_change(out: Dict[str, Any], kind: str, **info: Any) -> None:
    """Save a rewrite/restore as a new version (if the blog is tracked)."""
    if out.get("history_id"):
        try:
            history.add_version(out["history_id"], out["final"], kind, **info)
        except Exception as e:
            st.warning(f"Could not save this version to history: {e}")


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
PIPELINE_STEPS = ["router", "research", "orchestrator", "review_plan", "worker", "reducer"]
STEP_LABELS = {
    "router":       "🔀 Router",
    "research":     "🔎 Research",
    "orchestrator": "🧩 Plan",
    "review_plan":  "✋ Review",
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
if "pending" not in st.session_state:
    st.session_state["pending"] = None      # a run paused for outline review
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

    with st.expander("⚙️ Style & length"):
        tone = st.selectbox("Tone", preferences.TONES)
        audience = st.text_input("Audience", placeholder="e.g. backend engineers new to databases")
        length = st.radio("Length", list(preferences.LENGTHS), index=1, horizontal=True)
        style_sample = st.text_area(
            "Match my writing style (optional)",
            placeholder="Paste a few paragraphs you wrote. The writers copy the voice, not the content.",
            height=100,
        )
    review_outline = st.checkbox("Review the outline before writing", value=True,
                                 help="Pause after planning so you can edit, add or remove sections.")

    run_btn = st.button("🚀 Generate Blog", type="primary", width="stretch")
    _missing = config.missing_keys()
    if _missing:
        st.warning(f"Missing API key(s): {', '.join(_missing)}. Add them to .env "
                   "(or the host's secrets) before generating.")

    # ── Past blogs ──
    st.divider()
    st.markdown("**📂 Past Blogs**")

    hist_query = st.text_input("Search past blogs", key="hist_q", placeholder="🔎 Search titles and topics",
                               label_visibility="collapsed")
    try:
        history.sync_outputs()  # picks up blogs generated before history existed
        past_rows = history.list_blogs(hist_query, limit=40)
    except Exception as e:  # a broken history DB must not break the app
        past_rows = []
        st.caption(f"History unavailable: {e}")
    # Older single-file blogs (<slug>.md in the project root) are not tracked.
    legacy_files = [p for p in list_past_blogs() if p.parent == config.PROJECT_ROOT]
    if hist_query.strip():
        legacy_files = [p for p in legacy_files if hist_query.strip().lower() in p.stem.lower()]

    options: List[str] = []
    pick: Dict[str, Tuple[str, Any]] = {}
    for r in past_rows:
        title = r["title"] or Path(r["output_dir"]).name
        label = f"{title[:38]}{'…' if len(title) > 38 else ''} · {r['updated_at'][5:10]}"
        if label in pick:
            label = f"{label} #{r['id']}"
        options.append(label)
        pick[label] = ("db", r)
    for p in legacy_files[:20]:
        label = f"{p.stem[:38]} · file"
        options.append(label)
        pick[label] = ("file", p)

    if not options:
        st.caption("No saved blogs yet. Each generated blog is saved in outputs/ and listed here.")
    else:
        selected_label = st.radio("Select blog", options=options, index=0, label_visibility="collapsed")
        source, item = pick[selected_label]
        if source == "db":
            st.caption(
                f"{item['word_count'] or 0:,} words · {item['versions']} version(s)"
                + (f" · {item['mode'].replace('_', ' ')}" if item.get("mode") else "")
            )
        if st.button("📂 Load", width="stretch"):
            if source == "db":
                st.session_state["last_out"] = out_from_history(history.get_blog(item["id"]))
            else:
                md_text = read_md_file(item)
                st.session_state["last_out"] = {
                    "plan": None, "evidence": [], "image_specs": [], "final": md_text,
                    "output_dir": str(item.parent), "metadata": basic_metadata(md_text),
                }
            st.session_state["regen_open"] = None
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
# Run graph (new run, or resume after outline review)
# ─────────────────────────────────────────────
logs: List[str] = []

def log(msg: str):
    logs.append(msg)


def run_graph(stream_input: Any, run_config: Dict[str, Any], start_state: Dict[str, Any]) -> None:
    """Stream one leg of the pipeline with live progress. Ends with st.rerun():
    either the finished blog, or a pause for outline review."""
    progress_container = st.container()
    with progress_container:
        pipeline_placeholder = st.empty()
        status_placeholder = st.empty()
        detail_placeholder = st.empty()

    current_state: Dict[str, Any] = dict(start_state)
    last_node = None
    done_nodes: set = set(st.session_state.get("done_nodes") or set())

    def _render_live(active: Optional[str], done: set, state: dict):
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
        for kind, payload in try_stream(app, stream_input, run_config=run_config, start_state=current_state):
            if kind == "updates":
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

            elif kind == "interrupt":
                # paused for outline review: keep what we have and show the editor
                done_nodes.add("orchestrator")
                st.session_state["done_nodes"] = done_nodes
                st.session_state["pending"] = {
                    "run_config": run_config,
                    "state": current_state,
                    "plan": payload["plan"],
                }
                log("[interrupt] waiting for outline approval")

            elif kind == "final":
                try:
                    payload["history_id"] = history.record_blog(payload)
                except Exception as e:
                    log(f"[history] could not save: {e}")
                st.session_state["last_out"] = payload
                st.session_state["pending"] = None
                st.session_state["done_nodes"] = set()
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


resume_payload = st.session_state.pop("resume_payload", None)

if run_btn:
    if not topic.strip():
        st.warning("⚠️ Please enter a topic first.")
        st.stop()

    # Reset state for new run
    st.session_state["logs"] = []
    st.session_state["done_nodes"] = set()
    st.session_state["active_node"] = None
    st.session_state["pending"] = None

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
        "preferences": {"tone": tone, "audience": audience, "length": length, "style_sample": style_sample},
        "review_outline": review_outline,
    }

    run_config: Dict[str, Any] = {
        # Throttle parallel workers so the provider's TPM limit isn't blown by the fanout.
        "max_concurrency": MAX_CONCURRENCY,
        # the checkpoint id of this run (needed to resume after outline review)
        "configurable": {"thread_id": f"ui-{uuid.uuid4()}"},
        # shown in LangSmith when tracing is enabled (LANGSMITH_TRACING=true)
        "run_name": "blogforge",
        "tags": ["blogforge", "ui"],
        "metadata": {"topic": topic.strip()[:200], "as_of": as_of.isoformat()},
    }
    run_graph(inputs, run_config, inputs)

elif resume_payload is not None and st.session_state.get("pending"):
    pending = st.session_state["pending"]
    run_graph(Command(resume=resume_payload), pending["run_config"], pending["state"])


# ─────────────────────────────────────────────
# Outline review (human-in-the-loop)
# ─────────────────────────────────────────────
pending = st.session_state.get("pending")
if pending:
    plan_p = pending["plan"]
    tasks_p = plan_p.get("tasks", [])
    n_ev = len(pending["state"].get("evidence") or [])
    st.markdown("### 🧩 Review the outline")
    st.caption(
        f"The run is paused before writing. Edit titles, goals and lengths; delete a row to drop a section; "
        f"add a row for a new one. {n_ev} source(s) were found."
    )
    render_pipeline("review_plan", st.session_state.get("done_nodes") or set())

    new_title = st.text_input("Blog title", value=plan_p.get("blog_title", ""))
    by_id = {t["id"]: t for t in tasks_p}
    table = pd.DataFrame(
        [{"id": t["id"], "title": t["title"], "goal": t["goal"], "target_words": t["target_words"]} for t in tasks_p]
    )
    edited = st.data_editor(
        table,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_config={
            "id": st.column_config.NumberColumn("#", disabled=True, width="small"),
            "title": st.column_config.TextColumn("Section title", width="medium", required=True),
            "goal": st.column_config.TextColumn("What it should cover", width="large"),
            "target_words": st.column_config.NumberColumn("Words", min_value=80, max_value=900, step=10, width="small"),
        },
        key=f"outline_{pending['run_config']['configurable']['thread_id']}",
    )

    c1, c2, _ = st.columns([1.2, 1, 3])
    if c1.button("✅ Approve & write", type="primary", width="stretch"):
        rows = edited.to_dict("records")
        new_tasks = []
        for r in rows:
            orig = by_id.get(int(r["id"])) if pd.notna(r.get("id")) else None
            new_tasks.append({
                **(orig or {}),
                "title": str(r.get("title") or "").strip(),
                "goal": str(r.get("goal") or "").strip() if pd.notna(r.get("goal")) else "",
                "target_words": int(r["target_words"]) if pd.notna(r.get("target_words")) else 300,
            })
        st.session_state["resume_payload"] = {"plan": {**plan_p, "blog_title": new_title, "tasks": new_tasks}}
        st.rerun()
    if c2.button("✕ Discard", width="stretch"):
        st.session_state["pending"] = None
        st.rerun()
    st.stop()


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
q1, q2 = metadata.get("critic_score_first") or 0, metadata.get("critic_score_final") or 0
quality_label = (f"{q1:g}→{q2:g}" if q2 != q1 else f"{q2:g}") if q2 else "—"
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
  <div class="stat-card"><div class="stat-val">{quality_label}</div><div class="stat-lbl">Quality (critic)</div></div>
  <div class="stat-card"><div class="stat-val">{"✓" if has_code else "—"}</div><div class="stat-lbl">Code</div></div>
  <div class="stat-card"><div class="stat-val">{"✓" if has_images else "—"}</div><div class="stat-lbl">Images</div></div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab_preview, tab_plan, tab_evidence, tab_images, tab_export, tab_history, tab_logs = st.tabs([
    "📝 Preview",
    "🧩 Plan",
    "🔎 Evidence",
    "🖼️ Visuals",
    "📦 Export",
    "🕘 History",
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

                hid = out.get("history_id")
                if hid:
                    history_list = history.section_history(hid, str(task_id))
                else:
                    history_list = st.session_state["regen_history"].get(str(task_id), [])
                with col_hist:
                    if history_list:
                        hist_labels = [h["label"] for h in history_list]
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
                                (h["md"] for h in history_list if h["label"] == selected_version), None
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
                                record_change(out_copy, "restore", section_key=str(task_id),
                                              section=f"{heading_text} ({selected_version})")
                                st.session_state["last_out"] = out_copy
                                st.session_state["regen_open"] = None
                                st.rerun()

                st.markdown('</div>', unsafe_allow_html=True)

                if run_regen:
                    with st.spinner(f"Rewriting *{heading_text}*…"):
                        try:
                            if not hid:  # untracked blog: keep versions for this session only
                                old_label = f"v{len(history_list) + 1} · original" if not history_list else f"v{len(history_list) + 1}"
                                st.session_state["regen_history"][str(task_id)] = history_list + [
                                    {"label": old_label, "md": sec["body"]}
                                ]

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
                            record_change(out_copy, "rewrite", section_key=str(task_id), section=heading_text,
                                          instructions=instructions or None, before=sec["body"])
                            st.session_state["last_out"] = out_copy
                            st.session_state["regen_open"] = None
                            st.rerun()

                        except Exception as e:
                            st.error(f"Regeneration failed: {e}")

            st.markdown('<div class="preview-wrap" style="border-top:none;border-radius:0 0 10px 10px;padding-top:12px;">', unsafe_allow_html=True)
            render_markdown_with_local_images(sec["full"], blog_base_dir(out))
            st.markdown('</div>', unsafe_allow_html=True)

        if out.get("history_id"):
            total_rewrites = sum(1 for v in history.versions(out["history_id"]) if v["kind"] == "rewrite")
        else:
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
        slug = safe_slug(blog_title)
        base_dir = str(blog_base_dir(out).resolve())

        col1, col2, col3 = st.columns(3)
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
                file_name=f"{slug}_bundle.zip",
                mime="application/zip",
                width="stretch",
            )
        with col3:
            st.download_button(
                "🌐 Web page (.html)",
                data=export_file("html", final_md, base_dir),
                file_name=f"{slug}.html",
                mime="text/html",
                width="stretch",
                help="One self-contained file: images are embedded.",
            )

        col4, col5, col6 = st.columns(3)
        with col4:
            try:
                docx_bytes = export_file("docx", final_md, base_dir)
                st.download_button(
                    "📝 Word (.docx)",
                    data=docx_bytes,
                    file_name=f"{slug}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    width="stretch",
                )
            except Exception as e:
                st.warning(f"Word export failed: {e}")
        with col5:
            try:
                pdf_bytes = export_file("pdf", final_md, base_dir)
                st.download_button(
                    "📄 PDF (.pdf)",
                    data=pdf_bytes,
                    file_name=f"{slug}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
            except Exception as e:
                st.warning(f"PDF export failed: {e}")
        with col6:
            flavor = st.selectbox(
                "Static site", ["Hugo", "Jekyll"], key="fm_flavor", label_visibility="collapsed"
            )
            fm_md = export.front_matter(
                final_md, flavor=flavor.lower(),
                tags=publish.suggested_tags(plan_dict, final_md),
            )
            st.download_button(
                f"🧾 {flavor} post (.md)",
                data=fm_md.encode("utf-8"),
                file_name=(f"{date.today().isoformat()}-{slug}.md" if flavor == "Jekyll" else f"{slug}.md"),
                mime="text/markdown",
                width="stretch",
                help="Markdown with YAML front matter (title, date, description, tags, draft).",
            )

        # ── Publish ──
        st.markdown("### Publish")
        with st.expander("🚀 Send to Dev.to or Hashnode", expanded=False):
            platform = st.radio("Platform", ["Dev.to", "Hashnode"], horizontal=True, key="pub_platform")
            default_tags = ", ".join(publish.suggested_tags(plan_dict, final_md))
            tags_text = st.text_input(
                "Tags (comma separated)", value=default_tags, key="pub_tags",
                help="Dev.to keeps the first 4, letters and digits only.",
            )
            if platform == "Dev.to":
                key = st.text_input(
                    "Dev.to API key", type="password", key="pub_devto_key",
                    placeholder="Using DEVTO_API_KEY from .env" if config.DEVTO_API_KEY else "dev.to → Settings → Extensions",
                ) or config.DEVTO_API_KEY
            else:
                key = st.text_input(
                    "Hashnode token", type="password", key="pub_hn_key",
                    placeholder="Using HASHNODE_TOKEN from .env" if config.HASHNODE_TOKEN else "hashnode.com → Settings → Developer",
                ) or config.HASHNODE_TOKEN
                pub_id = st.text_input(
                    "Publication id", value=config.HASHNODE_PUBLICATION_ID, key="pub_hn_pub",
                )
            go_live = st.checkbox(
                "Publish publicly now (otherwise a private draft)", value=False, key="pub_live",
            )

            web = publish.prepare_for_web(final_md, blog_base_dir(out))
            if web.relinked:
                st.caption(f"Images re-linked to public URLs: {', '.join(web.relinked)}")
            if web.dropped:
                st.warning(
                    "These local images have no public URL and will be left out: "
                    f"{', '.join(web.dropped)}. Set PUBLIC_IMAGE_BASE_URL in .env to keep them."
                )

            label = ("🚀 Publish now" if go_live else "💾 Create draft") + f" on {platform}"
            if st.button(label, type="primary", key="pub_go", disabled=not key):
                try:
                    with st.spinner(f"Sending to {platform}…"):
                        tags = publish.split_tags(tags_text)
                        if platform == "Dev.to":
                            res = publish.publish_devto(
                                key, publish.devto_payload(web.markdown, tags=tags, published=go_live)
                            )
                        else:
                            res = publish.publish_hashnode(
                                key, pub_id, web.markdown, tags=tags, draft=not go_live
                            )
                    where = res.get("url") or f"your {platform} dashboard (id {res.get('id')})"
                    state_word = "Published" if res.get("published") else "Draft saved"
                    st.success(f"{state_word}: {where}")
                    log(f"📤 {state_word} on {platform}: {where}")
                except publish.PublishError as e:
                    st.error(str(e))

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

# ────────── HISTORY ──────────
with tab_history:
    hid = out.get("history_id")
    if not hid:
        st.info("This blog is not tracked in the history database (older single-file blogs are not).")
    else:
        vers = history.versions(hid)
        st.markdown(f"**{len(vers)} saved version(s)** · stored in `{config.HISTORY_DB.name}`")
        st.dataframe(
            pd.DataFrame([
                {
                    "#": i + 1,
                    "When": v["created_at"].replace("T", " "),
                    "Change": v["kind"],
                    "Section": v["section"] or "—",
                    "Instructions": v["instructions"] or "",
                    "Words": v["word_count"],
                }
                for i, v in enumerate(vers)
            ]),
            hide_index=True,
            width="stretch",
        )
        if vers:
            labels = {
                v["id"]: f"#{i + 1} · {v['kind']} · {v['created_at'].replace('T', ' ')}"
                + (f" · {v['section']}" if v["section"] else "")
                for i, v in enumerate(vers)
            }
            choice = st.selectbox(
                "Compare a version with the current text",
                options=[v["id"] for v in reversed(vers)],
                format_func=labels.get,
                key="hist_version",
            )
            old_text = history.version_text(choice)
            changes = history.diff(old_text, final_md)
            if not changes:
                st.success("This version is identical to the current text.")
            else:
                added = sum(1 for l in changes.splitlines() if l.startswith("+") and not l.startswith("+++"))
                removed = sum(1 for l in changes.splitlines() if l.startswith("-") and not l.startswith("---"))
                st.caption(f"Current text vs this version: +{added} / −{removed} lines")
                st.code(changes, language="diff")
                if st.button("⏪ Restore this whole version", key="hist_restore"):
                    out_copy = dict(out)
                    out_copy["final"] = old_text
                    out_copy["metadata"] = {**(out.get("metadata") or {}), **basic_metadata(old_text)}
                    save_blog(out_copy)
                    record_change(out_copy, "restore", section=labels[choice])
                    st.session_state["last_out"] = out_copy
                    st.rerun()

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