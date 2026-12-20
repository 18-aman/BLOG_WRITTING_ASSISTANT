from blogforge import render as visuals


def test_extract_mermaid_from_fenced_reply():
    reply = "Here you go:\n```mermaid\nflowchart LR\n  A[\"x\"] --> B[\"y\"]\n```\nThanks"
    assert visuals.extract_mermaid(reply) == 'flowchart LR\n  A["x"] --> B["y"]'


def test_extract_mermaid_strips_model_init_directive():
    reply = '```mermaid\n%%{init: {"theme": "dark"}}%%\nflowchart TD\n  A --> B\n```'
    assert visuals.extract_mermaid(reply) == "flowchart TD\n  A --> B"


def test_png_width_from_svg():
    assert visuals.png_width_for('<svg viewBox="0 0 300 900">') == 600
    assert visuals.png_width_for('<svg viewBox="0 0 2000 100">') == 1400   # capped
    assert visuals.png_width_for('<svg viewBox="0 0 100 100">') == 500     # floor


def test_aspect_ratio():
    assert visuals.aspect_ratio('<svg viewBox="0 0 1000 100">') == 10
    assert visuals.aspect_ratio("<svg>") == 1.0


def test_chart_renders_png(tmp_path):
    out = tmp_path / "c.png"
    visuals.render_chart_png(
        out, chart_type="bar", title="Model size", labels=["Flash", "Nano"],
        series=[{"name": "Params (B)", "values": [422, 24]}], y_label="B",
    )
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
