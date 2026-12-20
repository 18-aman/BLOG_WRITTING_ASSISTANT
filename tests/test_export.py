import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO

import pytest
import yaml

from blogforge import config, export, publish
from tests.conftest import _tiny_png

BLOG = """# Open “Weights” — December Update

Mistral released two open-weight models this week, and both run on a single GPU node [[1]](https://mistral.ai/news).

## Benchmarks

| Model | Score |
|---|---:|
| **Flash** | 40.4 |
| [Nano](https://x.y) | 31 |

![Release flow](images/diagram_1.png)

![Token share](images/chart_1.png)

```python
print("→ hello")
```

- one
  - nested

> quoted

## References

- **[1]** [Mistral news](https://mistral.ai/news) — mistral.ai · 2026-12-17
"""


@pytest.fixture
def blog_dir(tmp_path):
    img = tmp_path / "images"
    img.mkdir()
    (img / "diagram_1.png").write_bytes(_tiny_png())
    (img / "diagram_1.mmd").write_text("flowchart LR\n  A --> B", encoding="utf-8")
    (img / "chart_1.png").write_bytes(_tiny_png())
    (tmp_path / "blog.md").write_text(BLOG, encoding="utf-8")
    return tmp_path


# ── export ────────────────────────────────────────────────────────────────

def test_html_is_standalone(blog_dir):
    page = export.to_html(BLOG, blog_dir)
    assert page.startswith("<!DOCTYPE html>")
    assert "<title>Open “Weights” — December Update</title>" in page
    assert page.count("data:image/png;base64,") == 2
    assert 'src="images/' not in page
    assert "<table>" in page and 'href="https://mistral.ai/news"' in page


def test_docx_structure(blog_dir):
    from docx import Document

    doc = Document(BytesIO(export.to_docx(BLOG, blog_dir)))
    styles = [(p.style.name, p.text) for p in doc.paragraphs if p.text.strip()]
    assert styles[0] == ("Title", "Open “Weights” — December Update")
    assert ("Heading 1", "Benchmarks") in styles
    assert ("List Bullet 2", "nested") in styles
    assert ("Intense Quote", "quoted") in styles
    assert len(doc.tables) == 1 and doc.tables[0].cell(2, 0).text == "Nano"
    assert len(doc.inline_shapes) == 2


def test_pdf_renders(blog_dir):
    data = export.to_pdf(BLOG, blog_dir)
    assert data[:5] == b"%PDF-" and len(data) > 2000


def test_pdf_survives_missing_image(tmp_path):
    md = "# T\n\nSome text here.\n\n![gone](images/missing.png)\n"
    assert export.to_pdf(md, tmp_path)[:5] == b"%PDF-"


def test_front_matter_hugo_and_jekyll():
    hugo = export.front_matter(BLOG, tags=["ai", "llm"])
    head = yaml.safe_load(hugo.split("---")[1])
    assert head["title"] == "Open “Weights” — December Update"
    assert head["draft"] is True and head["tags"] == ["ai", "llm"]
    assert head["description"].startswith("Mistral released two open-weight models")
    assert "[[1]]" not in head["description"]
    assert "\n# Open" not in hugo  # H1 moved into front matter

    jek = yaml.safe_load(export.front_matter(BLOG, flavor="jekyll", draft=False).split("---")[1])
    assert jek["layout"] == "post" and jek["published"] is True


# ── publishing payloads ───────────────────────────────────────────────────

def test_prepare_for_web_relinks_diagrams_and_drops_charts(blog_dir):
    ready = publish.prepare_for_web(BLOG, blog_dir, public_base_url="")
    assert ready.relinked == ["diagram_1.png"] and ready.dropped == ["chart_1.png"]
    assert "https://mermaid.ink/img/" in ready.markdown
    assert "images/chart_1.png" not in ready.markdown

    hosted = publish.prepare_for_web(BLOG, blog_dir, public_base_url="https://cdn.example/b/")
    assert "![Token share](https://cdn.example/b/images/chart_1.png)" in hosted.markdown
    assert hosted.dropped == []


def test_devto_payload():
    p = publish.devto_payload(BLOG, tags=["AI", "open-source", "LLM", "ai", "Python", "extra"])
    a = p["article"]
    assert a["title"] == "Open “Weights” — December Update"
    assert not a["body_markdown"].startswith("# ")
    assert a["published"] is False
    assert a["tags"] == "ai,opensource,llm,python"


def test_hashnode_input():
    data = publish.hashnode_input(BLOG, "pub123", tags=["Open Source", "AI"])
    assert data["publicationId"] == "pub123"
    assert data["tags"] == [{"slug": "open-source", "name": "Open Source"}, {"slug": "ai", "name": "AI"}]
    assert data["contentMarkdown"].startswith("Mistral released")


# ── publishing over HTTP (local stub server) ──────────────────────────────

class _Stub(BaseHTTPRequestHandler):
    calls: list = []
    reply: dict = {}
    status: int = 201

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.calls.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        out = json.dumps(_Stub.reply).encode()
        self.send_response(_Stub.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def stub(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(config, "DEVTO_API_URL", base + "/api")
    monkeypatch.setattr(config, "HASHNODE_API_URL", base + "/graphql")
    _Stub.calls, _Stub.status = [], 201
    yield _Stub
    server.shutdown()


def test_publish_devto_sends_key_and_draft(stub):
    stub.reply = {"id": 7, "url": "https://dev.to/me/open-weights-1", "published": False}
    res = publish.publish_devto("k-123", publish.devto_payload(BLOG, tags=["ai"]))
    call = stub.calls[0]
    assert call["path"] == "/api/articles"
    assert call["headers"]["api-key"] == "k-123"
    assert call["body"]["article"]["published"] is False
    assert res == {"id": 7, "url": "https://dev.to/me/open-weights-1", "published": False}


def test_publish_devto_error_is_readable(stub):
    stub.status, stub.reply = 422, {"error": "Tag is invalid"}
    with pytest.raises(publish.PublishError, match="HTTP 422.*Tag is invalid"):
        publish.publish_devto("k", publish.devto_payload(BLOG))


def test_publish_hashnode_draft_and_post(stub):
    stub.status, stub.reply = 200, {"data": {"createDraft": {"draft": {"id": "d1", "slug": "s", "title": "t"}}}}
    res = publish.publish_hashnode("tok", "pub1", BLOG, tags=["AI"])
    call = stub.calls[-1]
    assert call["headers"]["authorization"] == "tok"
    assert "createDraft" in call["body"]["query"]
    assert call["body"]["variables"]["input"]["publicationId"] == "pub1"
    assert res == {"id": "d1", "url": "", "published": False}

    stub.reply = {"data": {"publishPost": {"post": {"id": "p1", "slug": "s", "url": "https://me.hashnode.dev/s"}}}}
    res = publish.publish_hashnode("tok", "pub1", BLOG, draft=False)
    assert "publishPost" in stub.calls[-1]["body"]["query"]
    assert res["url"] == "https://me.hashnode.dev/s" and res["published"] is True


def test_publish_hashnode_graphql_error(stub):
    stub.status, stub.reply = 200, {"errors": [{"message": "Publication not found"}]}
    with pytest.raises(publish.PublishError, match="Publication not found"):
        publish.publish_hashnode("tok", "bad", BLOG)


def test_missing_credentials():
    with pytest.raises(publish.PublishError, match="API key"):
        publish.publish_devto("", {"article": {"published": False}})
    with pytest.raises(publish.PublishError, match="publication id"):
        publish.publish_hashnode("tok", "", BLOG)


def test_cli_write_exports(blog_dir):
    from blogforge.__main__ import write_exports

    paths = write_exports(BLOG, blog_dir, ["html", "docx", "pdf", "hugo"])
    names = sorted(p.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for p in paths)
    assert names == ["blog.docx", "blog.html", "blog.hugo.md", "blog.pdf"]
    assert (blog_dir / "blog.hugo.md").read_text(encoding="utf-8").startswith("---\ntitle:")
