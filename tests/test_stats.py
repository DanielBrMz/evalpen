import pytest

from evalpen.calibrate import calibrate_judge
from evalpen.stats import cohen_kappa, raw_agreement, wilson_interval


def test_perfect_agreement():
    a = ["pass", "fail", "pass", "fail"]
    assert raw_agreement(a, a) == 1.0
    assert cohen_kappa(a, a) == 1.0


def test_kappa_known_value():
    # 2x2 example worked by hand: kappa = (0.65 - 0.5) / (1 - 0.5) = 0.30
    human = ["y"] * 25 + ["y"] * 25 + ["n"] * 10 + ["n"] * 40
    judge = ["y"] * 25 + ["n"] * 25 + ["y"] * 10 + ["n"] * 40
    # p_o = (25 + 40) / 100 = 0.65
    # p_e = (50*35 + 50*65) / 100^2 = 0.5
    assert raw_agreement(human, judge) == pytest.approx(0.65)
    assert cohen_kappa(human, judge) == pytest.approx(0.30)


def test_kappa_single_label_everywhere():
    a = ["pass"] * 5
    assert cohen_kappa(a, a) == 1.0


def test_length_mismatch():
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(34, 50)
    assert 0.53 < lo < 0.56
    assert 0.79 < hi < 0.82
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0


def test_calibrate_report():
    rows = [
        {"id": "a", "human": "pass", "judge": "pass"},
        {"id": "b", "human": "fail", "judge": "fail"},
        {"id": "c", "human": "pass", "judge": "fail"},
        {"id": "d", "human": "fail", "judge": "fail"},
    ]
    report = calibrate_judge(rows)
    assert report.n == 4
    assert report.agreement == 0.75
    assert [r["id"] for r in report.disagreements] == ["c"]
    assert "Cohen's kappa" in report.to_markdown()
