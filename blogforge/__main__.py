"""Command line: generate one blog without the UI.

    python -m blogforge "How B-tree indexes work"
    python -m blogforge "Latest open-weight LLMs" --as-of 2026-12-20 --json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date

from blogforge.logging_setup import setup_logging


def initial_state(topic: str, as_of: str) -> dict:
    return {
        "topic": topic, "mode": "", "needs_research": False, "queries": [], "evidence": [],
        "plan": None, "as_of": as_of, "recency_days": 7, "sections": [], "merged_md": "",
        "md_with_placeholders": "", "image_specs": [], "final": "", "metadata": None, "output_dir": "",
    }


def run(topic: str, as_of: str | None = None) -> dict:
    """Run the full pipeline once and return the final state."""
    from blogforge import config
    from blogforge.graph import app

    state = initial_state(topic, as_of or date.today().isoformat())
    return app.invoke(
        state,
        config={
            "max_concurrency": config.MAX_CONCURRENCY,
            "run_name": "blogforge",
            "tags": ["blogforge", "cli"],
            "metadata": {"topic": topic[:200]},
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blogforge", description="Generate a researched, fact-checked blog post.")
    parser.add_argument("topic")
    parser.add_argument("--as-of", help="Anchor research to this date (YYYY-MM-DD). Default: today.")
    parser.add_argument("--json", action="store_true", help="Print metadata as JSON instead of a summary.")
    args = parser.parse_args(argv)

    setup_logging()
    t = time.time()
    out = run(args.topic, args.as_of)
    meta = dict(out.get("metadata") or {})
    meta.update(mode=out.get("mode"), output_dir=out.get("output_dir"), seconds=round(time.time() - t, 1))
    if args.json:
        print(json.dumps(meta, indent=2))
    else:
        print(f"\nSaved to {meta['output_dir']}")
        print(f"{meta.get('word_count')} words, {meta.get('section_count')} sections, mode {meta['mode']}, "
              f"{meta.get('sources_cited')} sources cited, {meta['seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
