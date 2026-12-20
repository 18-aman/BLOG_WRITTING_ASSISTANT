"""The real Streamlit page, driven headlessly with the fakes from conftest.py:
generate -> outline review pause -> edit -> approve -> finished blog."""
from streamlit.testing.v1 import AppTest


def _button(at, text):
    return next(b for b in list(at.button) + list(at.sidebar.button) if text in b.label)


def test_generate_with_outline_review(fake):
    at = AppTest.from_file("frontend.py", default_timeout=120).run()
    assert not at.exception

    at.sidebar.text_area[0].input("How B-trees work").run()
    assert at.sidebar.checkbox[0].value is True  # review the outline (default on)
    _button(at, "Generate").click().run()

    # paused before writing: the outline editor is shown, nothing written yet
    assert not at.exception, at.exception
    assert any("Review the outline" in m.value for m in at.markdown)
    assert not fake.llm.calls
    at.text_input[0].input("My Edited Title").run()

    _button(at, "Approve").click().run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "My Edited Title" in html
    assert "Quality (critic)" in html and "Facts fixed" in html
    assert fake.reviews["n"] == 2  # critic ran, rewrote, re-scored


def test_generate_without_review(fake):
    at = AppTest.from_file("frontend.py", default_timeout=120).run()
    at.sidebar.text_area[0].input("How B-trees work").run()
    at.sidebar.checkbox[0].uncheck().run()
    _button(at, "Generate").click().run()
    assert not at.exception, at.exception
    assert not any("Review the outline" in m.value for m in at.markdown)
    assert any("Test Post" in m.value for m in at.markdown)


def test_export_tab_and_publish_draft(fake, monkeypatch):
    from blogforge import publish

    sent = {}

    def fake_devto(key, payload):
        sent["key"], sent["payload"] = key, payload
        return {"id": 1, "url": "https://dev.to/me/test-post", "published": False}

    monkeypatch.setattr(publish, "publish_devto", fake_devto)

    at = AppTest.from_file("frontend.py", default_timeout=120).run()
    at.sidebar.text_area[0].input("How B-trees work").run()
    at.sidebar.checkbox[0].uncheck().run()
    _button(at, "Generate").click().run()
    assert not at.exception, at.exception

    labels = [d.proto.label for d in at.get("download_button")]
    for want in ("Markdown", "Bundle", "html", "docx", "pdf", "Hugo post"):
        assert any(want in lbl for lbl in labels), (want, labels)
    assert not any("export failed" in w.value for w in at.warning)

    at.text_input(key="pub_devto_key").input("secret-key").run()
    _button(at, "Create draft on Dev.to").click().run()
    assert not at.exception, at.exception
    assert sent["key"] == "secret-key"
    assert sent["payload"]["article"]["published"] is False
    assert any("Draft saved: https://dev.to/me/test-post" in s.value for s in at.success)
