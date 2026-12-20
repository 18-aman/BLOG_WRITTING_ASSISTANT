"""
Rendering for the blog's visuals. No LLM calls here; backend.py decides what to
draw and writes the code/data, this module turns it into image files.

  diagrams -> Mermaid code, rendered to PNG (exact labels and arrows)
  charts   -> structured data, drawn with Matplotlib (exact numbers)
  cover    -> optional decorative image from an image model (Pollinations)

Why not an image model for diagrams? Diffusion models misspell labels and
invent arrows; code-based diagrams are always correct and can be edited.
"""
from __future__ import annotations

import base64
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Optional

from blogforge import config

_UA = {"User-Agent": "BlogForge/2.0"}

# Plain SVG text instead of HTML labels renders the same everywhere.
_MERMAID_INIT = '%%{init: {"theme": "neutral", "flowchart": {"htmlLabels": false}}}%%\n'

_FENCE_RE = re.compile(r"```(?:mermaid)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class DiagramError(Exception):
    """Mermaid code that does not parse. The message is the renderer's error."""


def extract_mermaid(text: str) -> str:
    """Pull Mermaid code out of an LLM reply (fenced or bare)."""
    m = _FENCE_RE.search(text)
    code = (m.group(1) if m else text).strip()
    # drop any init directive the model wrote; we add our own
    code = re.sub(r"^%%\{.*?\}%%\s*", "", code, flags=re.DOTALL)
    return code.strip()


def _http(url: str, data: Optional[bytes] = None, headers: Optional[dict] = None, timeout: int = 60):
    req = urllib.request.Request(url, data=data, headers={**_UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.headers.get("Content-Type", ""), resp.read()


def check_mermaid(code: str) -> str:
    """Return the rendered SVG, or raise DiagramError with the parser's message
    if the code is invalid. Network problems are not syntax errors: raised as-is."""
    try:
        _ct, svg = _http(
            f"{config.KROKI_URL}/mermaid/svg",
            data=(_MERMAID_INIT + code).encode("utf-8"),
            headers={"Content-Type": "text/plain"},
        )
        return svg.decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code == 400:
            body = e.read().decode("utf-8", "replace")
            raise DiagramError(body[:600]) from None
        raise


def png_width_for(svg: str, lo: int = 500, hi: int = 1400) -> int:
    """2x the diagram's natural width, within [lo, hi]: crisp but not huge.
    (A fixed width blows narrow top-down diagrams up to enormous heights.)"""
    m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg) or re.search(r"max-width:\s*([\d.]+)px", svg)
    natural = float(m.group(1)) if m else 600.0
    return int(max(lo, min(hi, natural * 2)))


def mermaid_ink_url(code: str, width: int = 1200) -> str:
    """Public PNG URL for a diagram (used when publishing to other sites)."""
    encoded = base64.urlsafe_b64encode((_MERMAID_INIT + code).encode("utf-8")).decode("ascii")
    return f"{config.MERMAID_INK_URL}/img/{encoded}?type=png&width={width}&bgColor=FFFFFF"


def render_mermaid_png(code: str, width: int = 1200) -> bytes:
    """Crisp PNG: mermaid.ink at the given width, Kroki as a fallback."""
    full = _MERMAID_INIT + code
    errors: List[str] = []

    try:
        ct, data = _http(mermaid_ink_url(code, width))
        if ct.startswith("image") and data:
            return data
        errors.append(f"mermaid.ink returned {ct}")
    except urllib.error.HTTPError as e:
        if e.code == 400:
            raise DiagramError(e.read().decode("utf-8", "replace")[:600]) from None
        errors.append(f"mermaid.ink HTTP {e.code}")
    except Exception as e:  # network
        errors.append(f"mermaid.ink {type(e).__name__}: {e}")

    try:
        ct, data = _http(
            f"{config.KROKI_URL}/mermaid/png",
            data=full.encode("utf-8"),
            headers={"Content-Type": "text/plain"},
        )
        if ct.startswith("image") and data:
            return data
        errors.append(f"kroki returned {ct}")
    except urllib.error.HTTPError as e:
        if e.code == 400:
            raise DiagramError(e.read().decode("utf-8", "replace")[:600]) from None
        errors.append(f"kroki HTTP {e.code}")
    except Exception as e:
        errors.append(f"kroki {type(e).__name__}: {e}")

    raise RuntimeError("Diagram rendering failed: " + "; ".join(errors))


# ---- charts ---------------------------------------------------------------
def render_chart_png(
    path: Path,
    *,
    chart_type: str,
    title: str,
    labels: List[str],
    series: List[dict],
    x_label: str = "",
    y_label: str = "",
) -> None:
    """series: [{"name": str, "values": [float, ...]}], one value per label."""
    import matplotlib

    matplotlib.use("Agg")  # no GUI
    import matplotlib.pyplot as plt

    palette = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6"]
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    n = max(1, len(series))

    if chart_type == "line":
        for i, s in enumerate(series):
            ax.plot(labels, s["values"], marker="o", linewidth=2.2, color=palette[i % 5], label=s["name"])
    elif chart_type == "barh":
        h = 0.8 / n
        ys = range(len(labels))
        for i, s in enumerate(series):
            ax.barh([y + i * h for y in ys], s["values"], height=h, color=palette[i % 5], label=s["name"])
        ax.set_yticks([y + h * (n - 1) / 2 for y in ys], labels)
        ax.invert_yaxis()
    else:  # bar
        w = 0.8 / n
        xs = range(len(labels))
        for i, s in enumerate(series):
            bars = ax.bar([x + i * w for x in xs], s["values"], width=w, color=palette[i % 5], label=s["name"])
            ax.bar_label(bars, fmt="%g", padding=3, fontsize=9)
        ax.set_xticks([x + w * (n - 1) / 2 for x in xs], labels, rotation=20 if len(labels) > 5 else 0)

    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", pad=12)
    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x" if chart_type == "barh" else "y", alpha=0.25)
    if len(series) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ---- cover image (optional, decorative) -----------------------------------
def pollinations_image(prompt: str, width: int = 1536, height: int = 864, retries: int = 3) -> bytes:
    """Free text-to-image, no key. Only for decorative covers, never diagrams."""
    url = (
        f"https://image.pollinations.ai/prompt/{urllib.parse.quote(prompt, safe='')}"
        f"?width={width}&height={height}&nologo=true"
    )
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            ct, data = _http(url, timeout=120)
            if data and ct.startswith("image"):
                return data
            raise RuntimeError(f"non-image response ({ct})")
        except Exception as e:
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Cover image failed after {retries} attempts: {last}")


def aspect_ratio(svg: str) -> float:
    """width / height of the rendered diagram (1.0 if unknown)."""
    m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg)
    if not m or float(m.group(2)) == 0:
        return 1.0
    return float(m.group(1)) / float(m.group(2))
