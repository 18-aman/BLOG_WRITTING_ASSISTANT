from blogforge.agents import editor as backend
from blogforge.agents.editor import Edit
from blogforge.textutil import tidy

POST = (
    "# Title\n\n## Section\n\nYou'll notice B-trees are fast [1]. B-trees are fast.\n\n"
    "```python\ndef f():\n    return 1\n```\n"
)


def test_exact_single_match_is_applied():
    md, n = backend._apply_edits(POST, [Edit(find="You'll notice B-trees", replace="B-trees")])
    assert n == 1 and "You'll notice" not in md


def test_edit_that_drops_a_citation_is_rejected():
    md, n = backend._apply_edits(POST, [Edit(find="B-trees are fast [1].", replace="They are fast.")])
    assert n == 0 and md == tidy(POST)


def test_ambiguous_or_missing_find_is_rejected():
    edits = [Edit(find="are fast", replace="x"), Edit(find="not in post", replace="y")]
    md, n = backend._apply_edits(POST, edits)
    assert n == 0


def test_headings_and_code_are_protected():
    edits = [Edit(find="## Section", replace="## Other"), Edit(find="    return 1", replace="    return 2")]
    md, n = backend._apply_edits(POST, edits)
    assert n == 0


def test_tidy_keeps_code_indentation():
    md = "Text  with   spaces .\n\n\n\n```python\nif x:\n    y  =  1\n```\n"
    out = tidy(md)
    assert "Text with spaces." in out
    assert "    y  =  1" in out
    assert "\n\n\n" not in out
