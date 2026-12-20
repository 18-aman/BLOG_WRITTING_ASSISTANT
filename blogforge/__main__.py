"""Command line: generate one blog without the UI.

    python -m blogforge "How B-tree indexes work"
    python -m blogforge "Latest open-weight LLMs" --as-of 2026-12-20 --json
    python -m blogforge "Rust ownership" --export html,docx,pdf,hugo
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import date
from pathlib import Path

from blogforge.logging_setup import setup_logging


def initial_state(topic: str, as_of: str, preferences: dict | None = None) -> dict:
    return {
        "preferences": preferences or {},
        "topic": topic, "mode": "", "needs_research": False, "queries": [], "evidence": [],
        "plan": None, "as_of": as_of, "recency_days": 7, "sections": [], "merged_md": "",
        "md_with_placeholders": "", "image_specs": [], "final": "", "metadata": None, "output_dir": "",
    }


def run(topic: str, as_of: str | None = None, preferences: dict | None = None) -> dict:
    """Run the full pipeline once and return the final state."""
    from blogforge import config
    from blogforge.graph import app

    state = initial_state(topic, as_of or date.today().isoformat(), preferences)
    return app.invoke(
        state,
        config={
            "max_concurrency": config.MAX_CONCURRENCY,
            "configurable": {"thread_id": f"cli-{uuid.uuid4()}"},
            "run_name": "blogforge",
            "tags": ["blogforge", "cli"],
            "metadata": {"topic": topic[:200]},
        },
    )


EXPORTS = ("html", "docx", "pdf", "hugo", "jekyll")


def write_exports(md: str, folder: Path, formats: list[str]) -> list[str]:
    """Write the requested export files into the blog's folder; return their paths."""
    from blogforge import export

    written = []
    for fmt in formats:
        if fmt == "html":
            path, data = folder / "blog.html", export.to_html(md, folder).encode("utf-8")
        elif fmt == "docx":
            path, data = folder / "blog.docx", export.to_docx(md, folder)
        elif fmt == "pdf":
            path, data = folder / "blog.pdf", export.to_pdf(md, folder)
        else:
            path, data = folder / f"blog.{fmt}.md", export.front_matter(md, flavor=fmt).encode("utf-8")
        path.write_bytes(data)
        written.append(str(path))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blogforge", description="Generate a researched, fact-checked blog post.")
    parser.add_argument("topic")
    parser.add_argument("--as-of", help="Anchor research to this date (YYYY-MM-DD). Default: today.")
    parser.add_argument("--json", action="store_true", help="Print metadata as JSON instead of a summary.")
    parser.add_argument("--tone", help='e.g. "Conversational", "Technical deep-dive"')
    parser.add_argument("--audience", help='e.g. "backend engineers new to databases"')
    parser.add_argument("--length", choices=["short", "medium", "long"])
    parser.add_argument("--style-file", help="A text file with a sample of your writing to match.")
    parser.add_argument("--export", default="",
                        help="Extra files to write next to blog.md: any of html,docx,pdf,hugo,jekyll")
    args = parser.parse_args(argv)
    formats = [f.strip().lower() for f in args.export.split(",") if f.strip()]
    unknown = set(formats) - set(EXPORTS)
    if unknown:
        parser.error(f"unknown export format(s): {', '.join(sorted(unknown))}")
    prefs = {"tone": args.tone, "audience": args.audience, "length": args.length}
    if args.style_file:
        with open(args.style_file, encoding="utf-8") as fh:
            prefs["style_sample"] = fh.read()

    setup_logging()
    t = time.time()
    out = run(args.topic, args.as_of, prefs)
    meta = dict(out.get("metadata") or {})
    meta.update(mode=out.get("mode"), output_dir=out.get("output_dir"), seconds=round(time.time() - t, 1))
    try:
        from blogforge import history

        meta["history_id"] = history.record_blog(out)
    except Exception as e:  # history is a convenience; never fail the run for it
        print(f"(could not save to history: {e})", file=sys.stderr)
    if formats and out.get("final") and out.get("output_dir"):
        meta["exports"] = write_exports(out["final"], Path(out["output_dir"]), formats)
    if args.json:
        print(json.dumps(meta, indent=2))
    else:
        print(f"\nSaved to {meta['output_dir']}")
        print(f"{meta.get('word_count')} words, {meta.get('section_count')} sections, mode {meta['mode']}, "
              f"{meta.get('sources_cited')} sources cited, {meta['seconds']}s")
        for p in meta.get("exports", []):
            print(f"  + {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
