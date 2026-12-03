"""The skill ships its own copy of the stats; it must agree with the library."""

import importlib.util
from pathlib import Path

import pytest

from evalpen.compare import sign_test_p
from evalpen.stats import cohen_kappa, wilson_interval

SCRIPT = Path(__file__).parents[1] / "skills" / "evalpen" / "scripts" / "evalpen_stats.py"


@pytest.fixture(scope="module")
def skill():
    spec = importlib.util.spec_from_file_location("evalpen_stats", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("human,judge", [
    (["p", "p", "f", "f", "p", "f"], ["p", "f", "f", "f", "p", "f"]),
    (["a", "b", "c", "a"], ["a", "b", "b", "c"]),
    (["x"] * 5, ["x"] * 5),
])
def test_kappa_matches(skill, human, judge):
    assert skill.kappa(human, judge)[1] == pytest.approx(cohen_kappa(human, judge))


@pytest.mark.parametrize("k,n", [(0, 10), (34, 50), (31, 44), (10, 10)])
def test_wilson_matches(skill, k, n):
    assert skill.wilson(k, n) == pytest.approx(wilson_interval(k, n))


@pytest.mark.parametrize("w,l", [(31, 13), (5, 5), (10, 0), (0, 0)])
def test_sign_test_matches(skill, w, l):
    assert skill.sign_test(w, l) == pytest.approx(sign_test_p(w, l))


def test_kappa_interval_matches(skill):
    from evalpen.stats import kappa_interval

    human = ["pass"] * 18 + ["fail"] * 6
    judge = ["pass"] * 16 + ["fail"] * 2 + ["fail"] * 4 + ["pass"] * 2
    assert skill.kappa_ci(human, judge) == pytest.approx(kappa_interval(human, judge))
