"""User choices that shape a post: tone, audience, length and a style sample."""
from __future__ import annotations

from typing import Optional

TONES = ["Auto", "Conversational", "Professional", "Technical deep-dive", "Beginner-friendly", "Opinionated"]
LENGTHS = {
    # name: (sections, approximate total words)
    "short": ("4-5", 1000),
    "medium": ("6-7", 1800),
    "long": ("7-8", 3000),
}


def clean(prefs: Optional[dict]) -> dict:
    prefs = dict(prefs or {})
    if prefs.get("tone") in (None, "", "Auto"):
        prefs.pop("tone", None)
    if prefs.get("length") not in LENGTHS:
        prefs.pop("length", None)
    for k in ("audience", "style_sample"):
        if not (prefs.get(k) or "").strip():
            prefs.pop(k, None)
    if "style_sample" in prefs:
        prefs["style_sample"] = prefs["style_sample"].strip()[:2000]
    return prefs


def for_planner(prefs: Optional[dict]) -> str:
    p = clean(prefs)
    lines = []
    if "tone" in p:
        lines.append(f"  <tone>{p['tone']}</tone>  (set plan.tone to this)")
    if "audience" in p:
        lines.append(f"  <audience>{p['audience']}</audience>  (set plan.audience to this)")
    if "length" in p:
        sections, words = LENGTHS[p["length"]]
        lines.append(f"  <length>{sections} sections, about {words} words in total; split target_words accordingly</length>")
    return "<preferences>\n" + "\n".join(lines) + "\n</preferences>" if lines else ""


def for_writer(prefs: Optional[dict]) -> str:
    p = clean(prefs)
    if "style_sample" not in p:
        return ""
    return (
        "<style_sample>\nMatch the voice of this sample written by the author: its sentence length, "
        "formality, humour and use of 'I'/'you'. Do NOT copy its content or topic.\n---\n"
        f"{p['style_sample']}\n</style_sample>"
    )
