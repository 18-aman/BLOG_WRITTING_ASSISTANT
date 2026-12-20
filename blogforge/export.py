"""Export a finished blog to HTML, DOCX and PDF, and add static-site front matter.

Everything here is offline and deterministic: it only reads the blog's Markdown
and the images saved next to it.
"""
from __future__ import annotations

import base64
import html
import logging
import mimetypes
import re
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml
from markdown_it import MarkdownIt

# fontTools warns about every font table it can't subset (harmless).
logging.getLogger("fontTools.subset").setLevel(logging.ERROR)

_MD = MarkdownIt("commonmark", {"linkify": False}).enable("table").enable("strikethrough")

_IMG_SRC_RE = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]+)(")', re.I)

HTML_CSS = """
body{font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;max-width:760px;
margin:40px auto;padding:0 20px;line-height:1.65;color:#1f2328;}
h1,h2,h3{line-height:1.25;margin-top:1.6em;} h1{font-size:2rem;}
img{max-width:100%;height:auto;display:block;margin:1.2em auto;}
pre{background:#f6f8fa;padding:12px 14px;border-radius:6px;overflow-x:auto;}
code{font-family:ui-monospace,Consolas,monospace;font-size:.92em;}
table{border-collapse:collapse;width:100%;margin:1em 0;} th,td{border:1px solid #d0d7de;padding:6px 10px;}
th{background:#f6f8fa;} blockquote{border-left:4px solid #d0d7de;margin:0;padding:0 1em;color:#57606a;}
a{color:#0969da;}
"""


# ── shared helpers ─────────────────────────────────────────────────────────

def _local_image(src: str, base_dir: Optional[Path]) -> Optional[Path]:
    """Resolve a relative image link (images/x.png) to a file that exists."""
    if base_dir is None or re.match(r"^(https?:|data:)", src, re.I):
        return None
    p = (base_dir / src).resolve()
    return p if p.is_file() else None


def title_of(md: str, fallback: str = "Blog") -> str:
    m = re.search(r"^#\s+(.+)$", md, re.M)
    return m.group(1).strip() if m else fallback


def strip_title(md: str) -> str:
    """Drop the leading H1 (platforms such as Dev.to render the title themselves)."""
    return re.sub(r"\A\s*#\s+.+\n+", "", md, count=1)


def summary_of(md: str, max_chars: int = 160) -> str:
    """First real paragraph of prose, for descriptions and front matter."""
    in_code = False
    for block in re.split(r"\n\s*\n", md):
        b = block.strip()
        if b.startswith("```"):
            in_code = not in_code if b.count("```") == 1 else in_code
            continue
        if in_code or not b or b[0] in "#!|>-*" or b[0].isdigit():
            continue
        text = re.sub(r"\[\[(\d+)\]\]\([^)]*\)", "", b)          # citation links
        text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)   # other links
        text = re.sub(r"[*_`]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 40:
            continue
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars].rsplit(" ", 1)[0]
        return cut.rstrip(",;:") + "…"
    return ""


# ── front matter ───────────────────────────────────────────────────────────

def front_matter(
    md: str,
    *,
    flavor: str = "hugo",
    tags: Sequence[str] = (),
    when: Optional[date] = None,
    draft: bool = True,
) -> str:
    """Return the Markdown with YAML front matter for Hugo or Jekyll prepended."""
    title = title_of(md)
    meta: Dict[str, object] = {
        "title": title,
        "date": (when or date.today()).isoformat(),
        "description": summary_of(md),
        "tags": [t for t in tags if t],
    }
    if flavor == "jekyll":
        meta["layout"] = "post"
        meta["published"] = not draft
    else:
        meta["draft"] = draft
    head = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    # The title lives in front matter; most themes print it, so drop the H1.
    return f"---\n{head}\n---\n\n{strip_title(md).lstrip()}"


# ── HTML ───────────────────────────────────────────────────────────────────

def markdown_to_html_fragment(md: str) -> str:
    return _MD.render(md)


def to_html(md: str, base_dir: Optional[Path] = None, *, embed_images: bool = True) -> str:
    """A standalone HTML page. Local images are inlined as data URIs so the
    single file can be emailed or opened anywhere."""
    body = markdown_to_html_fragment(md)

    if embed_images:
        def _inline(m: re.Match) -> str:
            path = _local_image(html.unescape(m.group(2)), base_dir)
            if path is None:
                return m.group(0)
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            return f"{m.group(1)}data:{mime};base64,{data}{m.group(3)}"

        body = _IMG_SRC_RE.sub(_inline, body)

    title = html.escape(title_of(md))
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{title}</title>\n<style>{HTML_CSS}</style>\n</head>\n<body>\n"
        f"<article>\n{body}</article>\n</body>\n</html>\n"
    )


# ── DOCX ───────────────────────────────────────────────────────────────────

def _docx_inline(paragraph, inline_token, base_dir: Optional[Path], doc) -> None:
    """Write one inline token stream (bold/italic/code/links/images) into a paragraph."""
    from docx.shared import Inches, Pt, RGBColor

    bold = italic = strike = False
    link_href: Optional[str] = None
    for child in inline_token.children or []:
        t = child.type
        if t == "strong_open":
            bold = True
        elif t == "strong_close":
            bold = False
        elif t == "em_open":
            italic = True
        elif t == "em_close":
            italic = False
        elif t == "s_open":
            strike = True
        elif t == "s_close":
            strike = False
        elif t == "link_open":
            link_href = child.attrs.get("href")
        elif t == "link_close":
            link_href = None
        elif t in ("softbreak", "hardbreak"):
            paragraph.add_run().add_break() if t == "hardbreak" else paragraph.add_run(" ")
        elif t == "image":
            path = _local_image(child.attrs.get("src", ""), base_dir)
            if path is not None:
                try:
                    paragraph.add_run().add_picture(str(path), width=Inches(6.0))
                    continue
                except Exception:
                    pass
            paragraph.add_run(f"[Image: {child.content}]").italic = True
        elif t in ("text", "code_inline", "html_inline"):
            run = paragraph.add_run(child.content)
            run.bold, run.italic = bold or None, italic or None
            if strike:
                run.font.strike = True
            if t == "code_inline":
                run.font.name = "Consolas"
                run.font.size = Pt(9.5)
            if link_href:
                run.font.color.rgb = RGBColor(0x09, 0x69, 0xDA)
                run.underline = True


def to_docx(md: str, base_dir: Optional[Path] = None) -> bytes:
    """Word document with real headings, lists, tables, code blocks and images."""
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    tokens = _MD.parse(md)
    list_stack: List[str] = []
    quote_depth = 0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        t = tok.type

        if t == "heading_open":
            level = min(int(tok.tag[1]), 4)
            p = doc.add_heading(level=0 if level == 1 else level - 1)
            _docx_inline(p, tokens[i + 1], base_dir, doc)
            i += 3
            continue

        if t in ("bullet_list_open", "ordered_list_open"):
            list_stack.append("List Bullet" if t == "bullet_list_open" else "List Number")
        elif t in ("bullet_list_close", "ordered_list_close"):
            list_stack.pop()
        elif t == "blockquote_open":
            quote_depth += 1
        elif t == "blockquote_close":
            quote_depth -= 1

        elif t == "paragraph_open":
            inline = tokens[i + 1]
            if list_stack:
                depth = len(list_stack)
                style = list_stack[-1] + ("" if depth == 1 else f" {min(depth, 3)}")
                try:
                    p = doc.add_paragraph(style=style)
                except KeyError:
                    p = doc.add_paragraph(style=list_stack[-1])
            elif quote_depth:
                p = doc.add_paragraph(style="Intense Quote")
            else:
                p = doc.add_paragraph()
            _docx_inline(p, inline, base_dir, doc)
            i += 3
            continue

        elif t in ("fence", "code_block"):
            p = doc.add_paragraph()
            run = p.add_run(tok.content.rstrip("\n"))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            p.paragraph_format.left_indent = Pt(12)

        elif t == "table_open":
            rows: List[List] = []
            j = i + 1
            while tokens[j].type != "table_close":
                if tokens[j].type == "tr_open":
                    rows.append([])
                elif tokens[j].type == "inline":
                    rows[-1].append(tokens[j])
                j += 1
            if rows:
                cols = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=cols)
                table.style = "Table Grid"
                for r, row in enumerate(rows):
                    for c, cell_inline in enumerate(row):
                        para = table.cell(r, c).paragraphs[0]
                        _docx_inline(para, cell_inline, base_dir, doc)
                        if r == 0:
                            for run in para.runs:
                                run.bold = True
            i = j + 1
            continue

        elif t == "hr":
            doc.add_paragraph("―" * 20)

        i += 1

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ── PDF ────────────────────────────────────────────────────────────────────

# A Unicode TTF is needed for curly quotes, dashes, arrows, etc. The core PDF
# fonts are Latin-1 only, so we look for a system font first.
_FONT_CANDIDATES = [
    ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf",
     "C:/Windows/Fonts/segoeuii.ttf", "C:/Windows/Fonts/segoeuiz.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf",
     "C:/Windows/Fonts/ariali.ttf", "C:/Windows/Fonts/arialbi.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
    ("/Library/Fonts/Arial Unicode.ttf",) * 4,
]
_SYMBOL_FALLBACKS = ["C:/Windows/Fonts/seguisym.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
_PDF_IMG_WIDTH = 480  # px in fpdf2's HTML units; fits A4 with 18 mm margins
_MONO_CANDIDATES = ["C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]

_LATIN1_FALLBACK = {"\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"',
                    "\u201d": '"', "\u2026": "...", "\u2192": "->", "\u2022": "*", "\u00a0": " "}


def _pick_fonts():
    body = next((c for c in _FONT_CANDIDATES if all(Path(p).is_file() for p in c)), None)
    mono = next((p for p in _MONO_CANDIDATES if Path(p).is_file()), None)
    return body, mono


def to_pdf(md: str, base_dir: Optional[Path] = None) -> bytes:
    """PDF rendered from the same HTML as the HTML export (pure Python, fpdf2)."""
    from fpdf import FPDF

    body_html = markdown_to_html_fragment(md)

    # fpdf2 needs local file paths and a width that fits the page; remote or
    # missing images are dropped rather than fetched.
    def _img(m: re.Match) -> str:
        src = _IMG_SRC_RE.search(m.group(0))
        path = _local_image(html.unescape(src.group(2)), base_dir) if src else None
        return f'<img src="{path.as_posix()}" width="{_PDF_IMG_WIDTH}">' if path else ""

    body_html = re.sub(r"<img\b[^>]*>", _img, body_html)
    body_html = re.sub(r"<p>\s*</p>", "", body_html)
    # fpdf2 tables accept plain text only: flatten links/bold/code in cells.
    body_html = re.sub(
        r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)",
        lambda m: m.group(1) + re.sub(r"<[^>]+>", "", m.group(2)) + m.group(3),
        body_html,
        flags=re.S,
    )

    pdf = FPDF(format="A4")
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(True, margin=18)

    body, mono = _pick_fonts()
    family, mono_family = "helvetica", "courier"
    if body:
        for style, path in zip(("", "B", "I", "BI"), body):
            pdf.add_font("Body", style, path)
        family = "Body"
    else:
        for k, v in _LATIN1_FALLBACK.items():
            body_html = body_html.replace(k, v)
        body_html = body_html.encode("latin-1", "replace").decode("latin-1")
    if mono:
        pdf.add_font("Mono", "", mono)
        mono_family = "Mono"
    if body:
        fallbacks = []
        for i, path in enumerate(p for p in _SYMBOL_FALLBACKS if Path(p).is_file()):
            pdf.add_font(f"Sym{i}", "", path)
            fallbacks.append(f"Sym{i}")
        if fallbacks:
            pdf.set_fallback_fonts(fallbacks)

    from fpdf.fonts import TextStyle

    ink = "#1f2328"
    heading_styles = {
        "h1": TextStyle(color=ink, font_size_pt=22, t_margin=4, b_margin=4),
        "h2": TextStyle(color=ink, font_size_pt=16, t_margin=6, b_margin=2),
        "h3": TextStyle(color=ink, font_size_pt=13, t_margin=5, b_margin=2),
        "h4": TextStyle(color=ink, font_size_pt=11.5, t_margin=4, b_margin=1),
    }

    pdf.add_page()
    pdf.set_font(family, size=11)
    pdf.set_title(title_of(md))
    pdf.write_html(body_html, font_family=family, pre_code_font=mono_family,
                   tag_styles=heading_styles)
    return bytes(pdf.output())
