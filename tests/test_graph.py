"""End-to-end graph tests with a fake LLM, fake search and fake renderer
(see conftest.py). They run the real LangGraph pipeline (routing, fan-out,
critic loop, outline review interrupt, citation and fact checks, visuals,
saving) without any API calls, so they are fast and free.
"""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from blogforge.__main__ import initial_state
from blogforge.agents import planner
from blogforge.graph import build_graph
from blogforge.schemas import Plan, Task


def _run(app, state, thread="t1"):
    return app.invoke(state, config={"configurable": {"thread_id": thread}, "max_concurrency": 2})


def test_news_run_end_to_end(fake):
    app = build_graph(InMemorySaver())
    out = _run(app, initial_state("Latest open-weight LLMs", "2026-12-20"))
    md, meta = out["final"], out["metadata"]

    assert md.startswith("# Test Post")
    assert md.count("## Part") == 3
    # citations became real links and a References section was added
    assert "[[1]](https://mistral.ai/news/mistral-5)" in md
    assert "## References" in md and "**[2]** [Muse Glimmer 1.5]" in md
    # the made-up "6.9B" was fixed by the fact checker; filler removed by the editor
    assert "6.9" not in md
    assert "You'll notice" not in md
    # critic: section 2 scored 5, was rewritten once, then everything scored 9
    assert meta["sections_revised"] == 1
    assert meta["critic_score_first"] < meta["critic_score_final"] == 9
    assert fake.reviews["n"] == 2
    # the diagram was placed after its anchor paragraph and saved
    assert "![flow](images/diagram_1_flow.png)" in md
    from pathlib import Path
    saved = Path(out["output_dir"])
    assert (saved / "blog.md").read_text(encoding="utf-8") == md
    assert (saved / "images" / "diagram_1_flow.png").exists()
    assert (saved / "images" / "diagram_1_flow.mmd").exists()


def test_closed_book_skips_research(fake):
    app = build_graph(InMemorySaver())
    out = _run(app, initial_state("How B-trees work", "2026-12-20"))
    assert out["mode"] == "closed_book"
    assert out["evidence"] == []
    assert "## References" not in out["final"]


def test_outline_review_pauses_and_resumes_with_edits(fake):
    app = build_graph(InMemorySaver())
    state = initial_state("How B-trees work", "2026-12-20")
    state["review_outline"] = True
    cfg = {"configurable": {"thread_id": "review-1"}}

    first = app.invoke(state, config=cfg)
    assert "__interrupt__" in first, "run should pause for outline review"
    proposed = first["__interrupt__"][0].value["plan"]
    assert len(proposed["tasks"]) == 3
    assert not fake.llm.calls, "no section is written before approval"

    # user deletes section 2, renames section 3, and adds a new one
    edited = dict(proposed)
    edited["tasks"] = [proposed["tasks"][0],
                       {**proposed["tasks"][2], "title": "Renamed Part"},
                       {"title": "Brand New Part", "goal": ""}]
    out = app.invoke(Command(resume={"plan": edited}), config=cfg)

    titles = [t.title for t in out["plan"].tasks]
    assert titles == ["Part 1", "Renamed Part", "Brand New Part"]
    assert [t.id for t in out["plan"].tasks] == [1, 2, 3]
    assert "## Renamed Part" in out["final"] and "## Part 2" not in out["final"]


def test_outline_edits_validation():
    plan = Plan(blog_title="T", audience="a", tone="t",
                tasks=[Task(id=1, title="A", goal="g", bullets=["x", "y", "z"], target_words=100)])
    with pytest.raises(ValueError):
        planner.apply_outline_edits(plan, {"tasks": [{"title": "  "}]}, [])


def test_news_run_without_sources_stops(fake, monkeypatch):
    """A news post with no search results must fail loudly, not be written from memory."""
    from blogforge.agents import research

    monkeypatch.setattr(research, "_tavily_search", lambda *a, **k: [])
    state = {"topic": "AI news this week", "mode": "open_book", "queries": ["ai news"],
             "as_of": "2026-12-20", "recency_days": 7}
    with pytest.raises(research.NoSourcesError, match="TAVILY_API_KEY"):
        research.research_node(state)


def test_hybrid_run_without_sources_falls_back_to_closed_book(fake, monkeypatch):
    from blogforge.agents import research

    monkeypatch.setattr(research, "_tavily_search", lambda *a, **k: [])
    state = {"topic": "Vector databases", "mode": "hybrid", "queries": ["vector db"],
             "as_of": "2026-12-20", "recency_days": 30}
    assert research.research_node(state) == {"evidence": [], "mode": "closed_book"}
