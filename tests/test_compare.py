import json

import pytest

from evalpen.compare import CompareReport, PairResult, compare_prompts, render, sign_test_p


class Generator:
    """Fake model: a prompt that asks for detail gives a detailed answer."""

    name = "fake:gen"

    def complete(self, prompt, system=None):
        text = (system or "") + prompt
        return "detailed answer with steps" if "detail" in text else "short answer"


class PrefersDetail:
    """Fake judge that prefers the detailed answer, whatever the order."""

    name = "fake:judge"

    def complete(self, prompt, system=None):
        r1 = prompt.split("RESPONSE 1:")[1].split("RESPONSE 2:")[0]
        r2 = prompt.split("RESPONSE 2:")[1]
        if ("detailed" in r1) == ("detailed" in r2):
            return '{"winner": "tie", "reason": "same"}'
        return json.dumps({"winner": "1" if "detailed" in r1 else "2", "reason": "more complete"})


class AlwaysFirst:
    """Fake judge with a pure position bias."""

    name = "fake:biased"

    def complete(self, prompt, system=None):
        return '{"winner": "1", "reason": "first looked fine"}'


CASES = [{"id": f"c{i}", "input": f"How do I reset device {i}?"} for i in range(20)]


def test_b_better_with_significance():
    report = compare_prompts(CASES, PrefersDetail(), prompt_a="Answer briefly.",
                             prompt_b="Answer in detail.", model=Generator())
    assert report.wins_b == 20 and report.wins_a == 0
    assert report.verdict == "B"
    assert report.p_value < 0.001
    assert "**B is better**" in report.to_markdown()


def test_position_bias_becomes_ties():
    report = compare_prompts(CASES, AlwaysFirst(), prompt_a="Answer briefly.",
                             prompt_b="Answer in detail.", model=Generator())
    assert report.ties == 20 and report.inconsistent == 20
    assert report.verdict == "none"
    md = report.to_markdown()
    assert "No decisive comparison" in md and "depend on the order" in md


def test_pregenerated_outputs_and_regressions():
    cases = [
        {"id": "x1", "input": "q", "output_a": "detailed old", "output_b": "short new"},
        {"id": "x2", "input": "q", "output_a": "short old", "output_b": "detailed new"},
    ]
    report = compare_prompts(cases, PrefersDetail(), label_a="prod", label_b="candidate")
    assert [p.winner for p in report.pairs] == ["A", "B"]
    assert [p.id for p in report.regressions] == ["x1"]
    md = report.to_markdown()
    assert "Cases where prod beats candidate" in md and "x1" in md
    assert report.verdict == "none"  # 1 vs 1 proves nothing


def test_identical_setup_is_refused():
    with pytest.raises(ValueError, match="identical"):
        compare_prompts(CASES, PrefersDetail(), prompt_a="p", prompt_b="p", model=Generator())


def test_render_template_and_system():
    user, system = render("Q: {input}\nC: {context}", {"input": "hi", "context": "doc"})
    assert user == "Q: hi\nC: doc" and system is None
    user, system = render("You are terse.", {"input": "hi", "context": "doc"})
    assert system == "You are terse." and "doc" in user and "hi" in user


def test_sign_test():
    assert sign_test_p(10, 0) == pytest.approx(2 / 1024)
    assert sign_test_p(5, 5) == 1.0
    assert sign_test_p(0, 0) == 1.0


def test_regression_verdict():
    pairs = [PairResult(f"r{i}", "A", True) for i in range(15)] + [PairResult("w", "B", True)]
    report = CompareReport(pairs)
    assert report.verdict == "A"
    assert "regression" in report.to_markdown()
