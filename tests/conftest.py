"""Shared test fakes: a fake LLM, fake search and fake renderer, so the real
pipeline (and the Streamlit page) can run offline and for free."""
import io
import threading
from types import SimpleNamespace

import pytest

from blogforge import config, render
from blogforge.agents import checks, critic, editor, planner, research, router, visuals, writer
from blogforge.agents.checks import FactFixPlan
from blogforge.agents.critic import Review, SectionReview
from blogforge.agents.editor import Edit, EditPlan
from blogforge.schemas import KeptSource, Plan, RouterDecision, SourceSelection, Task, VisualPlan, VisualSpec


@pytest.fixture(autouse=True)
def _isolated_history(tmp_path, monkeypatch):
    """Never let a test read or write the real outputs/history.sqlite."""
    monkeypatch.setattr(config, "HISTORY_DB", tmp_path / "history.sqlite")


def _tiny_png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buf, format="PNG")
    return buf.getvalue()


SOURCES = [
    {"title": "Mistral 5 Nano and Flash", "url": "https://mistral.ai/news/mistral-5",
     "content": "Mistral 5 Flash is 422B (24B active) and scores 40.4.", "published_at": "2026-12-17", "source": "mistral.ai"},
    {"title": "Muse Glimmer 1.5", "url": "https://research.meta.ai/blog/muse",
     "content": "Glimmer 1.5 runs locally for agentic tasks.", "published_at": "2026-12-18", "source": "meta.ai"},
]


class FakeLLM:
    """Stands in for smart_llm.invoke: writers, rewrites and Mermaid."""

    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def invoke(self, messages):
        system = messages[0].content
        human = messages[1].content if len(messages) > 1 else ""
        with self.lock:
            self.calls.append(system[:40])
        if "Mermaid" in system:
            return SimpleNamespace(content='```mermaid\nflowchart LR\n  A["Writer"] --> B["Editor"]\n```')
        title = human.split("<title>")[2].split("</title>")[0] if human.count("<title>") > 1 else "Section"
        if "targeted rewrite" in system:
            return SimpleNamespace(content=f"## {title}\n\nA sharper rewrite that stays with the sources [1].")
        filler = " You'll notice it is fast." if title == "Part 1" else ""  # editor fixes single matches only
        return SimpleNamespace(
            content=f"## {title}\n\nMistral 5 Flash is 422B with 24B active [1]. It also has 6.9B tiny mode [1].{filler}"
                    f"\n\nGlimmer runs locally for agents [2]."
        )


@pytest.fixture
def fake(monkeypatch, tmp_path):
    llm = FakeLLM()
    reviews = {"n": 0}
    lock = threading.Lock()

    def fake_structured(schema, messages, *, llm=None, nudge=None, retries=3):
        name = schema.__name__
        if name == "RouterDecision":
            topic = messages[1].content
            news = "latest" in topic.lower()
            return RouterDecision(needs_research=news, mode="open_book" if news else "closed_book",
                                  reason="test", queries=["q1"] if news else [])
        if name == "SourceSelection":
            return SourceSelection(keep=[KeptSource(n=1, key_point="Flash is 422B."), KeptSource(n=2)])
        if name == "Plan":
            tasks = [Task(id=i, title=f"Part {i}", goal=f"Goal {i}", bullets=["a", "b", "c"],
                          target_words=200, evidence_ids=[1, 2]) for i in (1, 2, 3)]
            return Plan(blog_title="Test Post", audience="devs", tone="clear", tasks=tasks)
        if name == "Review":
            with lock:
                reviews["n"] += 1
                first = reviews["n"] == 1
            # first round: section 2 is weak; after the rewrite everything passes
            return Review(reviews=[SectionReview(task_id=i, score=5 if (first and i == 2) else 9,
                                                 issues=["Vague claim"] if (first and i == 2) else [])
                                   for i in (1, 2, 3)])
        if name == "EditPlan":
            return EditPlan(edits=[Edit(find="You'll notice it is fast.", replace="It is fast.")])
        if name == "FactFixPlan":
            # rewrite every flagged sentence without the made-up number
            return FactFixPlan(fixes=[{"id": i, "replacement": "It also has a small mode [1]."} for i in range(30)])
        if name == "VisualPlan":
            return VisualPlan(visuals=[VisualSpec(kind="diagram", title="Flow", description="Writer to editor",
                                                  anchor="Glimmer runs locally for agents", alt="flow", caption="Flow")])
        raise AssertionError(f"unexpected schema {name}")

    for mod in (router, research, planner, critic, editor, checks, visuals):
        monkeypatch.setattr(mod, "invoke_structured", fake_structured, raising=False)
    monkeypatch.setattr(writer, "smart_llm", llm)
    monkeypatch.setattr(visuals, "smart_llm", llm)
    monkeypatch.setattr(research, "_tavily_search", lambda *a, **k: [dict(s) for s in SOURCES])
    monkeypatch.setattr(render, "check_mermaid", lambda code: '<svg viewBox="0 0 400 200">')
    monkeypatch.setattr(render, "render_mermaid_png", lambda code, width=1200: _tiny_png())
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "HISTORY_DB", tmp_path / "outputs" / "history.sqlite")
    monkeypatch.setattr(config, "CRITIC_MAX_ROUNDS", 1)
    monkeypatch.setattr(config, "COVER_IMAGE", "none")
    return SimpleNamespace(llm=llm, reviews=reviews)
