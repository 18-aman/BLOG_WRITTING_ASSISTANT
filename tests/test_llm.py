import json
from types import SimpleNamespace

import pytest
from langchain_core.exceptions import OutputParserException

from blogforge import llm
from blogforge.agents.critic import Review


class _StubModel:
    """Mimics with_structured_output(..., include_raw=True) over canned replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def with_structured_output(self, schema, method=None, include_raw=False):
        assert include_raw
        stub = self

        class _Runner:
            def invoke(self, messages):
                stub.calls += 1
                content = stub.replies.pop(0)
                try:
                    parsed, err = schema.model_validate(json.loads(content)), None
                except Exception as e:
                    parsed, err = None, OutputParserException(str(e))
                return {"raw": SimpleNamespace(content=content), "parsed": parsed, "parsing_error": err}

        return _Runner()


REVIEWS = {"reviews": [{"task_id": 1, "score": 8, "issues": []}, {"task_id": 2, "score": 5, "issues": ["x"]}]}


def test_schema_shaped_reply_is_unwrapped():
    # what gpt-oss actually returned for the critic on a real 8-section post
    wrapped = json.dumps({"description": "", "properties": REVIEWS})
    model = _StubModel([wrapped])
    review = llm.invoke_structured(Review, [], llm=model)
    assert [r.task_id for r in review.reviews] == [1, 2]
    assert model.calls == 1


def test_normal_reply_untouched():
    review = llm.invoke_structured(Review, [], llm=_StubModel([json.dumps(REVIEWS)]))
    assert len(review.reviews) == 2


def test_unparseable_reply_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    model = _StubModel(["not json", json.dumps(REVIEWS)])
    assert len(llm.invoke_structured(Review, [], llm=model).reviews) == 2
    assert model.calls == 2


def test_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(OutputParserException):
        llm.invoke_structured(Review, [], llm=_StubModel(["nope"] * 3), retries=3)


def test_wrapper_with_invalid_inside_is_ignored():
    raw = SimpleNamespace(content=json.dumps({"properties": {"reviews": "not a list"}}))
    assert llm.unwrap_schema_echo(Review, raw) is None
