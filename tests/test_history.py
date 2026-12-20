from blogforge import config, history

MD1 = "# B-Trees Explained\n\nIntro text.\n\n## Nodes\n\nOld nodes text.\n"
MD2 = "# B-Trees Explained\n\nIntro text.\n\n## Nodes\n\nNew nodes text, rewritten.\n"


def _out(tmp_path, md=MD1, **extra):
    folder = tmp_path / "outputs" / "b-trees-1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / config.BLOG_FILENAME).write_text(md, encoding="utf-8")
    return {
        "final": md, "output_dir": str(folder), "topic": "How B-trees work", "mode": "closed_book",
        "plan": {"blog_title": "B-Trees Explained", "tasks": [{"id": 1, "title": "Nodes"}]},
        "evidence": [{"id": 1, "title": "Src", "url": "https://x.y"}],
        "metadata": {"word_count": 7, "sources_cited": 1, "critic_score_final": 8.5},
        **extra,
    }


def test_record_and_load_round_trip(tmp_path):
    out = _out(tmp_path)
    bid = history.record_blog(out)
    blog = history.get_blog(bid)
    assert blog["title"] == "B-Trees Explained" and blog["topic"] == "How B-trees work"
    assert blog["plan"]["tasks"][0]["title"] == "Nodes"
    assert blog["evidence"][0]["url"] == "https://x.y"
    assert blog["critic_score"] == 8.5 and blog["final"] == MD1
    assert [v["kind"] for v in history.versions(bid)] == ["generated"]


def test_record_is_idempotent(tmp_path):
    out = _out(tmp_path)
    assert history.record_blog(out) == history.record_blog(out)
    assert len(history.list_blogs()) == 1
    assert len(history.versions(1)) == 1  # same text: no duplicate version


def test_rewrite_versions_and_section_history(tmp_path):
    bid = history.record_blog(_out(tmp_path))
    history.add_version(bid, MD2, "rewrite", section_key="1", section="Nodes",
                        instructions="make it shorter", before="\nOld nodes text.\n")
    history.add_version(bid, MD1, "restore", section_key="1", section="Nodes (v1 · original)")

    kinds = [v["kind"] for v in history.versions(bid)]
    assert kinds == ["generated", "rewrite", "restore"]
    sec = history.section_history(bid, "1")
    assert len(sec) == 1 and sec[0]["label"] == "v1 · original" and "Old nodes" in sec[0]["md"]
    assert history.section_history(bid, "2") == []

    rewrite_id = history.versions(bid)[1]["id"]
    assert history.version_text(rewrite_id) == MD2
    d = history.diff(MD1, MD2)
    assert "-Old nodes text." in d and "+New nodes text, rewritten." in d
    assert history.diff(MD1, MD1) == ""


def test_text_falls_back_to_latest_version_when_file_is_gone(tmp_path):
    out = _out(tmp_path)
    bid = history.record_blog(out)
    history.add_version(bid, MD2, "rewrite")
    (tmp_path / "outputs" / "b-trees-1" / config.BLOG_FILENAME).unlink()
    assert history.get_blog(bid)["final"] == MD2


def test_sync_imports_existing_folders_once(tmp_path):
    root = tmp_path / "outputs"
    for name in ("a-1", "b-2"):
        (root / name).mkdir(parents=True)
        (root / name / config.BLOG_FILENAME).write_text(f"# Post {name}\n\ntext", encoding="utf-8")
    assert history.sync_outputs(root) == 2
    assert history.sync_outputs(root) == 0
    rows = history.list_blogs()
    assert {r["title"] for r in rows} == {"Post a-1", "Post b-2"}
    assert history.versions(rows[0]["id"])[0]["kind"] == "imported"


def test_search_and_forget(tmp_path):
    bid = history.record_blog(_out(tmp_path))
    assert history.list_blogs("b-tree")[0]["id"] == bid
    assert history.list_blogs("kubernetes") == []
    history.forget_blog(bid)
    assert history.list_blogs() == [] and history.versions(bid) == []
