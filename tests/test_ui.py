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


def test_history_survives_restart_and_restores(fake):
    from blogforge import history

    at = AppTest.from_file("frontend.py", default_timeout=120).run()
    at.sidebar.text_area[0].input("How B-trees work").run()
    at.sidebar.checkbox[0].uncheck().run()
    _button(at, "Generate").click().run()
    assert not at.exception, at.exception
    blog_id = at.session_state["last_out"]["history_id"]
    assert [v["kind"] for v in history.versions(blog_id)] == ["generated"]

    # rewrite the first section
    next(b for b in at.button if "Rewrite" in b.label).click().run()
    _button(at, "Regenerate Section").click().run()
    assert not at.exception, at.exception
    vers = history.versions(blog_id)
    assert [v["kind"] for v in vers] == ["generated", "rewrite"]
    assert vers[1]["section"]

    # "restart": a fresh session finds the blog in the sidebar and loads it
    at2 = AppTest.from_file("frontend.py", default_timeout=120).run()
    assert not at2.exception, at2.exception
    blog_list = next(r for r in at2.sidebar.radio if r.label == "Select blog")
    assert "Test Post" in blog_list.options[0]
    _button(at2, "Load").click().run()
    out = at2.session_state["last_out"]
    assert out["history_id"] == blog_id and out["plan"]["tasks"]
    assert len(out["evidence"]) == len(at.session_state["last_out"].get("evidence") or [])

    # the section rewrite history is still there after the restart
    next(b for b in at2.button if "Rewrite" in b.label).click().run()
    assert any("v1 · original" in o for s in at2.selectbox for o in s.options)

    # restore the original generated text from the History tab
    at2.selectbox(key="hist_version").select(vers[0]["id"]).run()
    assert any("diff" in str(c.language) for c in at2.code)
    _button(at2, "Restore this whole version").click().run()
    assert not at2.exception, at2.exception
    assert [v["kind"] for v in history.versions(blog_id)] == ["generated", "rewrite", "restore"]
    assert at2.session_state["last_out"]["final"] == history.version_text(vers[0]["id"])


def test_password_gate(monkeypatch):
    from blogforge import config

    monkeypatch.setattr(config, "APP_PASSWORD", "s3cret")
    at = AppTest.from_file("frontend.py", default_timeout=60).run()
    assert not at.exception
    assert len(at.sidebar.button) == 0  # nothing but the password box
    at.text_input[0].input("wrong").run()
    assert any("Wrong password" in e.value for e in at.error)
    at.text_input[0].input("s3cret").run()
    assert not at.exception
    assert any("Generate" in b.label for b in at.sidebar.button)
