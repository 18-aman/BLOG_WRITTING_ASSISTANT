"""Visuals agent: plan diagrams/charts, write Mermaid, extract chart data, place them."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from blogforge import render
from blogforge.agents.critic import critic_stats
from blogforge.storage import new_output_dir

import logging
from typing import List, Optional, Tuple

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from blogforge import config, grounding
from blogforge.llm import invoke_structured, smart_llm
from blogforge.schemas import BlogMetadata, ChartData, EvidenceItem, State, VisualPlan
from blogforge.textutil import count_words, norm_for_search, safe_slug, tidy

logger = logging.getLogger("blogforge")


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
        anchor = norm_for_search((spec.get("anchor") or "").strip())
        norm = norm_for_search(out)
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
        vplan = invoke_structured(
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
            filename=f"{v.kind}_{n}_{safe_slug(v.title)[:40]}.png",
            status="planned",
        )
        specs.append(spec)

    return {"md_with_placeholders": _place_placeholders(merged_md, specs), "image_specs": specs}


def _section_containing(md: str, anchor: str) -> str:
    """The ## section the anchor is in (context for the diagram writer)."""
    norm, a = norm_for_search(md), norm_for_search(anchor or "")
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
        code = render.extract_mermaid(reply)
        try:
            svg = render.check_mermaid(code)
            ratio = render.aspect_ratio(svg)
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
            return code, render.render_mermaid_png(code, width=render.png_width_for(svg))
        except render.DiagramError as e:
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
    data = invoke_structured(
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
    render.render_chart_png(
        path,
        chart_type=data.chart_type,
        title=data.title,
        labels=data.labels,
        series=[s.model_dump() for s in data.series],
        x_label=data.x_label,
        y_label=data.y_label,
    )
    return data.model_dump()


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
        **critic_stats(state),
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
            (images_dir / "cover.png").write_bytes(render.pollinations_image(prompt))
            title_end = md.find("\n", md.find("# ")) + 1
            md = md[:title_end] + "\n![Cover image](images/cover.png)\n" + md[title_end:]
            specs.insert(0, {"kind": "cover", "title": "Cover", "filename": "cover.png", "status": "ok",
                             "caption": "Decorative cover", "description": prompt})
            placed += 1
        except Exception as e:
            logger.warning("Cover image skipped: %s", e)

    md = tidy(md).rstrip() + ("\n\n" + references + "\n" if references else "\n")
    (out_dir / config.BLOG_FILENAME).write_text(md, encoding="utf-8")

    word_count = count_words(md)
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
