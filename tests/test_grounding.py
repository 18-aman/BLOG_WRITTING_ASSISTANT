from blogforge.grounding import find_unsupported

SOURCES = [
    {
        "id": 1,
        "title": "Mistral 5 Nano and Flash",
        "content": "Mistral 5 Flash matches DeepSeek at 422B (24B active). It scores 40.4 on the index.",
        "published_at": "2026-12-17",
    }
]


def test_supported_numbers_pass():
    md = "Flash has 422B parameters with 24B active [1]. It scores 40.4 on the index [1]."
    assert find_unsupported(md, SOURCES) == []


def test_made_up_numbers_are_flagged():
    md = "Flash has 6.9B parameters and a 32k context window [1]."
    claims = find_unsupported(md, SOURCES)
    assert len(claims) == 1
    assert set(claims[0].numbers) == {"6.9", "32"}


def test_single_digits_citations_urls_and_code_ignored():
    md = (
        "Mistral 5 ships in 2 sizes [[1]](https://mistral.ai/news/mistral-5).\n"
        "```python\nbatch = 4096\n```\n"
        "Use `port 8080` locally."
    )
    assert find_unsupported(md, SOURCES) == []


def test_headings_and_reference_list_ignored():
    md = "## Top 10 Models of 2031\n\n- **[1]** [Mistral](https://mistral.ai) — 2026-12-17\n"
    assert find_unsupported(md, SOURCES) == []


def test_unicode_dashes_normalized():
    # models often write non-breaking hyphens; the source date still matches
    md = "Released on 2026\u201112\u201117 [1]."
    assert find_unsupported(md, SOURCES) == []


def test_no_sources_means_nothing_to_check():
    assert find_unsupported("It is 99% faster.", []) == []


def test_chart_values_must_be_in_sources():
    from blogforge.grounding import number_in_sources

    assert number_in_sources(422.0, SOURCES)
    assert number_in_sources(40.4, SOURCES)
    assert number_in_sources(24, SOURCES)
    assert not number_in_sources(6.9, SOURCES)
    assert not number_in_sources(42, SOURCES)  # "422" must not match 42
    assert number_in_sources(1200, [{"content": "costs $1,200 per month"}])
