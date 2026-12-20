import json

from blogforge import evaluate

SOURCES = [
    {"id": 1, "title": "A", "url": "https://a.example/post", "content": "Throughput rose to 422 requests."},
    {"id": 2, "title": "B", "url": "https://b.example/x", "content": "Nothing numeric."},
]


def test_score_blog_counts_correct_and_wrong_citations():
    md = (
        "# T\n\n## One\n\nThroughput rose to 422 requests [[1]](https://a.example/post/).\n\n"
        "Wrong id here [[2]](https://a.example/post).\n\n"
        "A made-up link [docs](https://invented.example) and 9,999 users.\n\n"
        "```\nnot a [link](https://ignored.example)\n```\n\n![img](images/c.png)\n"
    )
    s = evaluate.score_blog(md, SOURCES)
    assert s["citations"] == 2 and s["citation_accuracy"] == 0.5
    assert s["links_not_in_sources"] == 1          # the invented link only; code is skipped
    assert s["unsupported_numbers"] == 1           # 9,999 is in no source; 422 is
    assert s["sections"] == 1 and s["visuals"] == 1


def test_score_blog_closed_book_has_no_grounding_metric():
    s = evaluate.score_blog("# T\n\nPlain text with 1,234 things.\n", [])
    assert s["unsupported_numbers"] is None and s["citation_accuracy"] is None


def test_cost_and_price_parsing():
    prices = dict([evaluate.parse_price("openai/gpt-oss-120b=0.15,0.60")])
    usage = {"openai/gpt-oss-120b": {"input_tokens": 2_000_000, "output_tokens": 1_000_000}}
    assert evaluate.cost_usd(usage, prices) == 0.9
    assert evaluate.cost_usd({"mystery-model": {"input_tokens": 1}}, prices) is None


def test_summary_ignores_failures():
    rows = [
        {"topic": "a", "seconds": 10, "words": 100, "citation_accuracy": 1.0, "sources": 3,
         "links_not_in_sources": 0, "unsupported_numbers": 0, "cost_usd": 0.01},
        {"topic": "b", "error": "RateLimitError: 429", "seconds": 1},
    ]
    s = evaluate.summarize(rows)
    assert s["succeeded"] == 1 and s["failed"] == 1 and s["avg_seconds"] == 10
    md = evaluate.to_markdown(rows, s, evaluate.DEFAULT_PRICES)
    assert "**failed**" in md and "| a |" in md


def test_main_end_to_end_with_fakes(fake, tmp_path):
    topics = tmp_path / "topics.txt"
    topics.write_text("# comment\nLatest open-weight LLM releases this month\n", encoding="utf-8")
    out = tmp_path / "results"
    assert evaluate.main(["--topics", str(topics), "--out", str(out), "--as-of", "2026-12-20"]) == 0

    data = json.loads(next(out.glob("*.json")).read_text(encoding="utf-8"))
    row = data["rows"][0]
    assert "error" not in row, row
    assert row["links_not_in_sources"] == 0
    assert row["words"] > 0 and row["seconds"] >= 0
    assert data["summary"]["succeeded"] == 1
    assert next(out.glob("*.md")).read_text(encoding="utf-8").startswith("# BlogForge evaluation")
