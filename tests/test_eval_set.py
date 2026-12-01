import json

import pytest

from evalpen.eval_set import EvalSetSummary, from_description, from_logs, sample_diverse


def test_logs_dedupe_and_diversity():
    logs = (
        [{"input": "How do I reset my password?"}] * 30
        + [{"input": "how do i reset my PASSWORD"}] * 5
        + [{"input": "My invoice shows the wrong amount"},
           {"input": "Can I cancel my subscription today?"},
           {"input": "The app crashes when I upload a photo"},
           {"input": "Do you ship to Canada?", "context": "shipping policy"}]
    )
    cases = from_logs(logs, n=5)
    inputs = [c["input"] for c in cases]
    assert len(inputs) == 5
    assert sum("password" in t.lower() for t in inputs) == 1  # duplicates collapsed
    assert any(c.get("context") == "shipping policy" for c in cases)
    assert [c["id"] for c in cases] == ["log_001", "log_002", "log_003", "log_004", "log_005"]
    assert from_logs(logs, n=5) == cases  # deterministic


def test_logs_fewer_than_n():
    cases = from_logs([{"input": "a b"}, {"input": "c d"}], n=10)
    assert len(cases) == 2


def test_logs_missing_field():
    with pytest.raises(ValueError, match="question"):
        from_logs([{"input": "x"}], n=1, field_name="question")


def test_sample_diverse_prefers_far_texts():
    texts = ["reset password", "reset password now", "reset my password", "ship to canada"]
    picks = sample_diverse(texts, 2)
    assert 3 in picks


class Designer:
    name = "fake:designer"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, system=None):
        self.calls += 1
        if "SCENARIOS" in prompt:
            return json.dumps([{"scenario": "refund request", "why": "core flow"},
                               {"scenario": "off-topic", "why": "should redirect"},
                               {"scenario": "broken", "why": "bad json next"}])
        if "broken" in prompt:
            return "not json at all"
        scen = "refund" if "refund request" in prompt else "weather"
        return json.dumps([{"input": f"{scen} question {i}", "expected_behavior": "be helpful"} for i in range(5)]
                          + [{"input": f"{scen} question 0"}])  # a duplicate


def test_from_description_spreads_dedupes_and_survives_bad_batch():
    cases = from_description("A support bot for a shop", n=9, model=Designer(), n_scenarios=3)
    assert len(cases) == 6  # 3 + 3; the broken scenario is skipped, duplicates dropped
    assert {c["scenario"] for c in cases} == {"refund request", "off-topic"}
    assert all(c["synthetic"] and c["expected_behavior"] for c in cases)
    md = EvalSetSummary(cases).to_markdown()
    assert "refund request: 3" in md and "synthetic" in md
