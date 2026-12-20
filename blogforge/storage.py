"""Where blogs are saved: outputs/<slug>-<timestamp>/blog.md + images/."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from blogforge import config
from blogforge.textutil import safe_slug


def new_output_dir(title: str) -> Path:
    """A fresh folder per blog, so two blogs never share (or overwrite) images."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = config.OUTPUT_DIR / f"{safe_slug(title)[:60]}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out
