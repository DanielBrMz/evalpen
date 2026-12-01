import json

import pytest

from evalpen.faithfulness import check_faithfulness
from evalpen.llm import LLMError, extract_json, get_llm


class FakeLLM:
    """Returns scripted replies in order and records the prompts it got."""

    name = "fake:judge"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt, system=None):
        self.prompts.append(prompt)
        return self.replies.pop(0)


SOURCE = "The Eiffel Tower is 330 metres tall. It was completed in 1889."
ANSWER = "The Eiffel Tower, finished in 1889, is 330 m tall and was designed by Gustave Eiffel alone."

CLAIMS = [
    "The Eiffel Tower was finished in 1889.",
    "The Eiffel Tower is 330 m tall.",
    "The Eiffel Tower was designed by Gustave Eiffel alone.",
]


def test_report_counts_and_score():
    verdicts = [
        {"claim": 1, "verdict": "supported", "source": 1, "evidence": "completed in 1889"},
        {"claim": 2, "verdict": "supported", "source": 1, "evidence": "330 metres tall"},
        {"claim": 3, "verdict": "unverifiable", "source": None, "reason": "Sources do not name the designer."},
    ]
    judge = FakeLLM(json.dumps(CLAIMS), json.dumps(verdicts))
    report = check_faithfulness(ANSWER, SOURCE, judge)

    assert len(report.claims) == 3
    assert report.count("supported") == 2
    assert report.count("unverifiable") == 1
    assert report.score == pytest.approx(2 / 3)
    md = report.to_markdown()
    assert "67%" in md
    assert "designed by Gustave Eiffel alone" in md
    assert "fake:judge" in md
    # the sources are numbered and sent to the judge
    assert "[1]" in judge.prompts[1] and "330 metres" in judge.prompts[1]


def test_fenced_json_and_bad_verdicts_are_not_counted_as_supported():
    verdicts = [
        {"claim": 1, "verdict": "SUPPORTED", "source": 1},
        {"claim": 2, "verdict": "probably true", "source": 7},  # junk verdict, bad source
        # claim 3 missing entirely
    ]
    judge = FakeLLM(
        "Here you go:\n```json\n" + json.dumps(CLAIMS) + "\n```",
        "Sure. " + json.dumps(verdicts),
    )
    report = check_faithfulness(ANSWER, [SOURCE], judge)
    assert [c.verdict for c in report.claims] == ["supported", "unverifiable", "unverifiable"]
    assert report.claims[1].source is None


def test_contradiction_is_reported():
    verdicts = [{"claim": 1, "verdict": "contradicted", "source": 1, "evidence": "completed in 1889"}]
    judge = FakeLLM(json.dumps(["The tower was completed in 1899."]), json.dumps(verdicts))
    report = check_faithfulness("It was completed in 1899.", SOURCE, judge)
    assert report.score == 0
    assert "Contradicted by the sources" in report.to_markdown()


def test_no_claims():
    judge = FakeLLM("[]")
    report = check_faithfulness("Hello! Happy to help.", SOURCE, judge)
    assert report.score == 1.0
    assert "No factual claims" in report.to_markdown()


def test_empty_inputs():
    with pytest.raises(ValueError):
        check_faithfulness("", SOURCE, FakeLLM())
    with pytest.raises(ValueError):
        check_faithfulness(ANSWER, ["  "], FakeLLM())


def test_extract_json_variants():
    assert extract_json('[1, 2]') == [1, 2]
    assert extract_json('Result: {"a": 1} done') == {"a": 1}
    assert extract_json("```\n[\"x\"]\n```") == ["x"]
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_get_llm_errors(monkeypatch):
    monkeypatch.delenv("EVALPEN_JUDGE", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="no judge"):
        get_llm(None)
    with pytest.raises(LLMError, match="provider:model"):
        get_llm("just-a-model")
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        get_llm("anthropic:some-model")
    with pytest.raises(LLMError, match="unknown provider"):
        get_llm("mistery:model")
    llm = get_llm("ollama:llama3")
    assert llm.name == "ollama:llama3" and llm.api_key is None
