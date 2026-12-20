from blogforge.citations import apply_citations, normalize_url, references_section, strip_references

SOURCES = [
    {"id": 1, "url": "https://a.com/x", "title": "A", "source": "a.com", "published_at": "2026-12-01"},
    {"id": 2, "url": "https://b.org/y/", "title": "B"},
]


def test_numbers_become_links():
    md, r = apply_citations("Model X is 40% faster [1].", SOURCES)
    assert md == "Model X is 40% faster [[1]](https://a.com/x)."
    assert r.cited_ids == [1]


def test_grouped_and_adjacent_citations():
    md, r = apply_citations("Both [1, 2] and [2][1].", SOURCES)
    assert "[[1]](https://a.com/x)[[2]](https://b.org/y/)" in md
    assert r.cited_ids == [1, 2]


def test_unknown_number_is_dropped():
    md, r = apply_citations("Claim [9].", SOURCES)
    assert md == "Claim."
    assert r.invalid_ids == 1


def test_made_up_links_are_removed_but_text_kept():
    md, r = apply_citations("See [the docs](https://fake.io/page) and [Source](https://example.com).", SOURCES)
    assert md == "See the docs and."
    assert r.links_removed == 2


def test_fake_source_markers_removed():
    md, r = apply_citations("Big news [Source: no available evidence].", SOURCES)
    assert md == "Big news."
    assert r.fake_markers_removed == 1


def test_real_links_kept_even_with_www_or_slash_differences():
    md, r = apply_citations("[B page](https://www.b.org/y) and [[1]](https://a.com/x/)", SOURCES)
    assert "[B page](https://www.b.org/y)" in md
    assert r.links_removed == 0
    assert r.cited_ids == [1]


def test_code_is_never_touched():
    md_in = "Use `arr[1]` here.\n```python\nx = arr[1] + [2]\nlink = '[a](https://fake.io)'\n```\n"
    md, r = apply_citations(md_in, SOURCES)
    assert md == md_in
    assert r.cited_ids == [] and r.links_removed == 0


def test_images_and_local_links_kept():
    md_in = "Diagram ![d](images/x.png) and [next](./other.md)."
    md, _ = apply_citations(md_in, SOURCES)
    assert md == md_in


def test_normalize_url_ignores_fragment_scheme_www_slash():
    assert normalize_url("https://www.A.com/p/#:~:text=x") == normalize_url("http://a.com/p")


def test_references_keep_original_numbers():
    refs = references_section(SOURCES, [2])
    assert "**[2]** [B](https://b.org/y/)" in refs
    assert "[1]" not in refs


def test_strip_references():
    md = "# T\n\nBody.\n\n## References\n\n- **[1]** [A](https://a.com/x)\n"
    assert strip_references(md) == "# T\n\nBody.\n"
