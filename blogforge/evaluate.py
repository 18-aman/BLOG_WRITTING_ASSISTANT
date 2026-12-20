"""Evaluate the pipeline over a list of topics.

    python -m blogforge.evaluate                      # eval/topics.txt
    python -m blogforge.evaluate --limit 3 --as-of 2026-12-20
    python -m blogforge.evaluate --price openai/gpt-oss-120b=0.15,0.60

For every blog it measures, independently of the pipeline's own counters:
  citation accuracy      share of [n] citation links that point at source n
  links not in sources   any non-image link whose URL is not a gathered source
  unsupported numbers    sentences with numbers found in no source (research modes)
plus time, words, sections, visuals, critic scores, and tokens and estimated
cost per model. Results go to eval/results/<timestamp>.json and .md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from blogforge import config
from blogforge.citations import _LINK_RE, normalize_url, split_code
from blogforge.grounding import find_unsupported

# USD per 1M tokens (input, output). Groq has changed these more than once;
# check https://groq.com/pricing and override with --price MODEL=IN,OUT.
DEFAULT_PRICES: Dict[str, Tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}

DEFAULT_TOPICS = config.PROJECT_ROOT / "eval" / "topics.txt"
RESULTS_DIR = config.PROJECT_ROOT / "eval" / "results"


# ── metrics on one finished blog ──────────────────────────────────────────

def _as_dict(e) -> dict:
    return e.model_dump() if hasattr(e, "model_dump") else dict(e)


def score_blog(md: str, evidence: Iterable) -> dict:
    sources = [_as_dict(e) for e in evidence or []]
    by_id = {int(s["id"]): normalize_url(s.get("url", "")) for s in sources if s.get("id") is not None}
    known = set(by_id.values())

    citations = correct = foreign = 0
    for is_code, chunk in split_code(md):
        if is_code:
            continue
        for m in _LINK_RE.finditer(chunk):
            url = normalize_url(m.group("url"))
            cite = re.fullmatch(r"\[(\d{1,3})\]", m.group("text").strip())
            if cite:
                citations += 1
                correct += by_id.get(int(cite.group(1))) == url
            if url not in known:
                foreign += 1

    unsupported = len(find_unsupported(md, sources)) if sources else None
    return {
        "words": len(re.findall(r"\b\w+\b", md)),
        "sections": len(re.findall(r"^## ", md, re.M)),
        "visuals": len(re.findall(r"!\[[^\]]*\]\(", md)),
        "citations": citations,
        "citation_accuracy": round(correct / citations, 3) if citations else None,
        "links_not_in_sources": foreign,
        "unsupported_numbers": unsupported,
    }


def cost_usd(usage: Dict[str, dict], prices: Dict[str, Tuple[float, float]]) -> Optional[float]:
    total = 0.0
    for model, u in usage.items():
        key = next((k for k in prices if model == k or model.endswith(k) or k.endswith(model)), None)
        if key is None:
            return None  # unknown model: don't guess
        pin, pout = prices[key]
        total += u.get("input_tokens", 0) / 1e6 * pin + u.get("output_tokens", 0) / 1e6 * pout
    return round(total, 5)


# ── running ───────────────────────────────────────────────────────────────

def evaluate_topic(topic: str, as_of: str, prices: Dict[str, Tuple[float, float]]) -> dict:
    from langchain_core.callbacks import get_usage_metadata_callback

    from blogforge.__main__ import run

    row: dict = {"topic": topic}
    t0 = time.time()
    try:
        with get_usage_metadata_callback() as cb:
            out = run(topic, as_of)
        usage = {m: dict(u) for m, u in (cb.usage_metadata or {}).items()}
    except Exception as e:  # rate limits etc.: record and move on
        row.update(error=f"{type(e).__name__}: {str(e)[:300]}", seconds=round(time.time() - t0, 1))
        return row

    meta = out.get("metadata") or {}
    row.update(
        mode=out.get("mode"),
        seconds=round(time.time() - t0, 1),
        sources=len(out.get("evidence") or []),
        sources_cited=meta.get("sources_cited"),
        fabricated_links_caught=meta.get("links_removed"),
        facts_flagged=meta.get("facts_flagged"),
        facts_fixed=(meta.get("facts_fixed") or 0) + (meta.get("facts_removed") or 0),
        critic_first=meta.get("critic_score_first"),
        critic_final=meta.get("critic_score_final"),
        # folder name only: reports may be shared, the full local path is private
        output_dir=Path(out["output_dir"]).name if out.get("output_dir") else None,
        **score_blog(out.get("final") or "", out.get("evidence") or []),
        tokens={m: {"in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0)} for m, u in usage.items()},
        cost_usd=cost_usd(usage, prices),
    )
    return row


def _mean(values: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 3) if vals else None


def summarize(rows: List[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    researched = [r for r in ok if r.get("sources")]
    return {
        "topics": len(rows),
        "succeeded": len(ok),
        "failed": len(rows) - len(ok),
        "avg_seconds": _mean([r["seconds"] for r in ok]),
        "avg_words": _mean([r["words"] for r in ok]),
        "avg_cost_usd": _mean([r.get("cost_usd") for r in ok]),
        "citation_accuracy": _mean([r["citation_accuracy"] for r in researched]),
        "links_not_in_sources_total": sum(r["links_not_in_sources"] for r in ok),
        "fabricated_links_caught_total": sum(r.get("fabricated_links_caught") or 0 for r in ok),
        "unsupported_numbers_total": sum(r["unsupported_numbers"] or 0 for r in researched),
        "facts_fixed_total": sum(r.get("facts_fixed") or 0 for r in ok),
        "avg_critic_first": _mean([r.get("critic_first") or None for r in ok]),
        "avg_critic_final": _mean([r.get("critic_final") or None for r in ok]),
    }


def to_markdown(rows: List[dict], summary: dict, prices: Dict[str, Tuple[float, float]]) -> str:
    def fmt(v, pct=False):
        if v is None:
            return "–"
        if pct:
            return f"{v * 100:.0f}%"
        return f"{v:g}" if isinstance(v, float) else str(v)

    lines = [f"# BlogForge evaluation · {datetime.now():%Y-%m-%d %H:%M}", "",
             "| Topic | Mode | Time (s) | Words | Sources cited | Citation accuracy | Links not in sources "
             "| Fabricated links caught | Unsupported numbers | Critic | Cost ($) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['topic']} | **failed** | {fmt(r.get('seconds'))} | {r['error'][:80]} |"
                         " | | | | | | |")
            continue
        g = r.get
        critic = f"{fmt(g('critic_first'))}→{fmt(g('critic_final'))}" if g("critic_final") else "–"
        lines.append(
            f"| {r['topic']} | {fmt(g('mode'))} | {fmt(g('seconds'))} | {fmt(g('words'))} | "
            f"{fmt(g('sources_cited'))}/{fmt(g('sources'))} | {fmt(g('citation_accuracy'), pct=True)} | "
            f"{fmt(g('links_not_in_sources'))} | {fmt(g('fabricated_links_caught'))} | "
            f"{fmt(g('unsupported_numbers'))} | {critic} | {fmt(g('cost_usd'))} |")
    lines += ["", "## Summary", ""]
    lines += [f"- **{k.replace('_', ' ')}**: {fmt(v, pct=(k == 'citation_accuracy'))}" for k, v in summary.items()]
    lines += ["", "Prices used (USD per 1M tokens in/out): "
              + ", ".join(f"{m} {p[0]}/{p[1]}" for m, p in prices.items())]
    return "\n".join(lines) + "\n"


def read_topics(path: Path) -> List[str]:
    return [t.strip() for t in path.read_text(encoding="utf-8").splitlines()
            if t.strip() and not t.lstrip().startswith("#")]


def parse_price(spec: str) -> Tuple[str, Tuple[float, float]]:
    model, _, nums = spec.partition("=")
    pin, pout = (float(x) for x in nums.split(","))
    return model.strip(), (pin, pout)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="blogforge.evaluate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--topics", type=Path, default=DEFAULT_TOPICS, help="One topic per line (# comments ok).")
    ap.add_argument("--limit", type=int, default=0, help="Only the first N topics.")
    ap.add_argument("--as-of", default=date.today().isoformat())
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--price", action="append", default=[], metavar="MODEL=IN,OUT",
                    help="USD per 1M tokens, e.g. openai/gpt-oss-120b=0.15,0.60")
    ap.add_argument("--pause", type=float, default=0.0, help="Seconds to wait between topics (rate limits).")
    args = ap.parse_args(argv)

    from blogforge.logging_setup import setup_logging

    setup_logging()
    prices = dict(DEFAULT_PRICES)
    prices.update(parse_price(p) for p in args.price)
    topics = read_topics(args.topics)
    if args.limit:
        topics = topics[: args.limit]

    rows = []
    for i, topic in enumerate(topics, 1):
        print(f"[{i}/{len(topics)}] {topic}", flush=True)
        rows.append(evaluate_topic(topic, args.as_of, prices))
        r = rows[-1]
        print("   " + (f"FAILED: {r['error']}" if "error" in r else
                       f"{r['seconds']}s, {r['words']} words, citation accuracy {r['citation_accuracy']}, "
                       f"links not in sources {r['links_not_in_sources']}, cost {r['cost_usd']}"), flush=True)
        if args.pause and i < len(topics):
            time.sleep(args.pause)

    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (args.out / f"{stamp}.json").write_text(
        json.dumps({"as_of": args.as_of, "prices": prices, "summary": summary, "rows": rows}, indent=2),
        encoding="utf-8")
    report = to_markdown(rows, summary, prices)
    (args.out / f"{stamp}.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved eval/results/{stamp}.json and .md")
    return 0 if summary["succeeded"] else 1


if __name__ == "__main__":
    sys.exit(main())
