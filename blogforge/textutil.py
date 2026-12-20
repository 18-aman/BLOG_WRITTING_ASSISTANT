"""Small text helpers shared by the agents."""
from __future__ import annotations

import re

from blogforge import citations


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def tidy(md: str) -> str:
    """Clean up after deletions: double spaces inside prose lines and extra blank
    lines. Code blocks are left exactly as they are (indentation matters)."""
    out = []
    for is_code, chunk in citations.split_code(md):
        if not is_code:
            chunk = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", chunk)
            chunk = re.sub(r"[ \t]+([.,;:!?])(?=\s|$)", r"\1", chunk)
            chunk = re.sub(r"\n{3,}", "\n\n", chunk)
        out.append(chunk)
    return "".join(out)


def norm_for_search(s: str) -> str:
    # same-length mapping, so indexes in the normalized text match the original
    table = str.maketrans({"\u2011": "-", "\u2010": "-", "\u2013": "-", "\u2014": "-",
                           "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "})
    return s.translate(table)
