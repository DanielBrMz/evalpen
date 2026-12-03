"""v0.2: how far can the numbers be trusted? Kappa intervals, the human ceiling,
judge self-consistency, rechecks on fresh labels, and model version tracking."""

import json
import threading

import pytest

from evalpen.align import align_judge
from evalpen.calibrate import calibrate_judge
from evalpen.cli import main
from evalpen.consistency import check_consistency, drop_unstable
from evalpen.judge import Judge
from evalpen.llm import HTTPLLM, without_cache
from evalpen.recheck import recheck_judge
from evalpen.stats import cohen_kappa, kappa_interval, paired_win_rate

HUMAN = ["pass"] * 90 + ["fail"] * 10
REAL = ["pass"] * 83 + ["fail"] * 7 + ["fail"] * 8 + ["pass"] * 2  # catches 8 of 10 failures
LAZY = ["pass"] * 100  # says pass to everything


# --- statistics ---------------------------------------------------------------

def test_kappa_interval_contains_kappa_and_is_deterministic():
    k = cohen_kappa(HUMAN, REAL)
    lo, hi = kappa_interval(HUMAN, REAL)
    assert lo < k < hi
    assert (lo, hi) == kappa_interval(HUMAN, REAL)
    assert hi - lo > 0.3  # 100 imbalanced labels: still wide


def test_kappa_interval_narrows_with_more_labels():
    small = kappa_interval(HUMAN[::5], REAL[::5])
    large = kappa_interval(HUMAN * 4, REAL * 4)
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_paired_win_rate():
    assert paired_win_rate(HUMAN, LAZY, REAL) > 0.95  # a real judge beats a lazy one
    assert paired_win_rate(HUMAN, REAL, LAZY) < 0.05
    assert paired_win_rate(HUMAN, REAL, REAL) == pytest.approx(0.5)  # identical: no evidence


# --- calibrate -------------------------------------------------------------------

def rows_from(human, judge, human2=None):
    rows = []
    for i, (h, j) in enumerate(zip(human, judge)):
        row = {"id": f"c{i}", "human": h, "judge": j}
        if human2 is not None:
            row["human2"] = human2[i]
        rows.append(row)
    return rows


def test_lazy_judge_is_caught():
    report = calibrate_judge(rows_from(HUMAN, LAZY))
    assert report.agreement == pytest.approx(0.9)
    assert report.kappa == pytest.approx(0.0)
    assert not report.reliable


def test_reliable_but_not_proven_on_few_labels():
    human = ["pass", "fail"] * 6
    judge = list(human)
    judge[0] = "fail"
    report = calibrate_judge(rows_from(human, judge))
    assert report.reliable and not report.proven
    assert "not proven yet" in report.to_markdown()


def test_proven_with_many_clear_labels():
    human = ["pass", "fail"] * 100
    report = calibrate_judge(rows_from(human, human))
    assert report.proven
    assert "**reliable**" in report.to_markdown()


def test_human_ceiling():
    human2 = list(HUMAN)
    for i in (0, 1, 2, 95):
        human2[i] = "fail" if human2[i] == "pass" else "pass"
    report = calibrate_judge(rows_from(HUMAN, REAL, human2))
    assert report.ceiling is not None and report.ceiling.n == 100
    assert report.ceiling.kappa == pytest.approx(cohen_kappa(HUMAN, human2))
    assert "Human vs human" in report.to_markdown()


def test_calibrate_cli_fields_and_proof(tmp_path, capsys):
    path = tmp_path / "labels.jsonl"
    human = ["pass", "fail"] * 6
    judge = list(human)
    judge[0] = "fail"
    rows = rows_from(human, judge, human2=human)
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert main(["calibrate", str(path), "--fail-if-unreliable"]) == 0
    assert main(["calibrate", str(path), "--fail-if-unreliable", "--require-proof"]) == 1
    assert main(["calibrate", str(path), "--fields", "human,human2"]) == 0
    assert "Agreement human vs human2" in capsys.readouterr().out


# --- self-consistency ---------------------------------------------------------------

class FlakyJudge:
    """Fake model: items whose output contains 'borderline' flip label on every call."""

    name = "fake:flaky"

    def __init__(self):
        self.calls = {}
        self.lock = threading.Lock()

    def complete(self, prompt, system=None):
        output = prompt.split("Output to evaluate:")[1]
        with self.lock:
            n = self.calls.get(output, 0)
            self.calls[output] = n + 1
        if "borderline" in output:
            label = "pass" if n % 2 == 0 else "fail"
        else:
            label = "fail" if "wrong" in output else "pass"
        return json.dumps({"label": label, "reason": "fake"})


ITEMS = [
    {"id": "a", "output": "right answer"},
    {"id": "b", "output": "wrong answer"},
    {"id": "c", "output": "borderline answer"},
    {"id": "d", "output": "another right answer"},
]


def test_consistency_finds_the_flaky_item():
    report = check_consistency(Judge("r", ["pass", "fail"], FlakyJudge()), ITEMS, runs=3)
    assert [it.id for it in report.unstable] == ["c"]
    assert report.stability == pytest.approx(0.75)
    assert report.self_kappa < 1.0
    assert [r["id"] for r in drop_unstable(ITEMS, report)] == ["a", "b", "d"]
    assert "c: pass / fail / pass" in report.to_markdown()


def test_consistency_needs_two_runs():
    with pytest.raises(ValueError):
        check_consistency(Judge("r", ["pass", "fail"], FlakyJudge()), ITEMS, runs=1)


def test_consistency_turns_the_cache_off():
    llm = HTTPLLM("openai", "m", None, "http://x", use_cache=True)
    fresh = without_cache(llm)
    assert llm.use_cache and not fresh.use_cache
    assert fresh.name == llm.name


def test_consistency_cli(tmp_path, capsys):
    items = tmp_path / "items.jsonl"
    items.write_text("\n".join(json.dumps(r) for r in ITEMS))
    judge_file = tmp_path / "judge.json"
    Judge("r", ["pass", "fail"], FlakyJudge()).save(judge_file)
    out = tmp_path / "stable.jsonl"
    from evalpen import cli
    flaky = FlakyJudge()
    original = cli.Judge.load
    cli.Judge.load = classmethod(lambda cls, path, llm=None: original.__func__(cls, path, llm=flaky))
    try:
        code = main(["consistency", str(items), "--judge-file", str(judge_file),
                     "--out", str(out), "--fail-below", "0.9"])
    finally:
        cli.Judge.load = original
    assert code == 1  # 75% stable < 90%
    assert len(out.read_text().strip().splitlines()) == 3


def _output(prompt):
    return prompt.split("Output to evaluate:")[1].split("Reply with JSON")[0].strip()


# --- recheck --------------------------------------------------------------------------

class ListJudge:
    """Fake model that answers from a fixed mapping output -> label."""

    name = "fake:list"

    def __init__(self, answers, version=None):
        self.answers = answers
        self.resolved_model = version

    def complete(self, prompt, system=None):
        output = _output(prompt)
        return json.dumps({"label": self.answers[output], "reason": "fake"})


def labeled(human, judge):
    examples, answers = [], {}
    for i, (h, j) in enumerate(zip(human, judge)):
        out = f"answer {i}"
        examples.append({"id": f"n{i}", "output": out, "human": h})
        answers[out] = j
    return examples, answers


def test_recheck_still_calibrated():
    human = ["pass", "fail"] * 30
    examples, answers = labeled(human, human)
    judge = Judge("r", ["pass", "fail"], ListJudge(answers), meta={"calibration": {"holdout_kappa": 0.9}})
    report = recheck_judge(judge, examples)
    assert report.ok and not report.dropped
    assert "still calibrated" in report.to_markdown()


def test_recheck_flags_a_real_drop():
    human = ["pass", "fail"] * 30
    judge_labels = ["pass"] * 60  # the judge stopped catching failures
    examples, answers = labeled(human, judge_labels)
    judge = Judge("r", ["pass", "fail"], ListJudge(answers), meta={"calibration": {"holdout_kappa": 0.9}})
    report = recheck_judge(judge, examples)
    assert report.dropped and not report.ok
    assert "NEEDS ATTENTION" in report.to_markdown()


def test_recheck_flags_a_model_change():
    human = ["pass", "fail"] * 30
    examples, answers = labeled(human, human)
    judge = Judge("r", ["pass", "fail"], ListJudge(answers, version="model-2026-12"),
                  meta={"calibration": {"holdout_kappa": 0.9}, "model_version": "model-2026-06"})
    report = recheck_judge(judge, examples)
    assert report.model_changed and not report.ok
    assert "model changed" in report.to_markdown()


# --- align: a lucky gain on a small holdout is not kept ---------------------------------

class OneCaseJudge:
    """Fails exactly the outputs listed in the rubric (after 'FAIL:'), passes the rest."""

    name = "fake:onecase"

    def complete(self, prompt, system=None):
        rubric = prompt.split("<<<")[1].split(">>>")[0]
        output = _output(prompt)
        fails = rubric.split("FAIL:")[1].split(";") if "FAIL:" in rubric else []
        label = "fail" if output in [f.strip() for f in fails] else "pass"
        return json.dumps({"label": label, "reason": "fake"})


class Optimizer:
    name = "fake:opt"

    def __init__(self, rubric):
        self.rubric = rubric

    def complete(self, prompt, system=None):
        return json.dumps({"rubric": self.rubric, "changes": "fixed one case"})


def test_align_rejects_a_noisy_gain():
    # 30 examples, 10 should fail; the holdout holds 9 of them. The rewrite fixes one
    # holdout case but breaks another: holdout kappa goes up a little (0.40 -> 0.50),
    # yet it only wins on ~60% of resamples. Not kept.
    rows = [{"id": f"e{i:02d}", "output": f"out{i}", "human": "fail" if i < 10 else "pass"} for i in range(30)]
    start = "FAIL: " + "; ".join(f"out{i}" for i in range(5))
    candidate = start + "; out7; out13"
    result = align_judge(rows, start, ["pass", "fail"], OneCaseJudge(), Optimizer(candidate), max_rounds=1)
    r0, r1 = result.rounds
    assert r1.holdout_kappa > r0.holdout_kappa
    assert r1.win_rate < 0.7 and not r1.accepted
    assert result.best_rubric == start
    assert "Wins" in result.to_markdown()
    assert result.holdout_report.kappa_ci is not None


def test_align_keeps_a_clear_gain():
    rows = [{"id": f"e{i:02d}", "output": f"out{i}", "human": "fail" if i < 10 else "pass"} for i in range(30)]
    start = "FAIL: " + "; ".join(f"out{i}" for i in range(5))
    candidate = start + "; out7; out8"
    result = align_judge(rows, start, ["pass", "fail"], OneCaseJudge(), Optimizer(candidate), max_rounds=1)
    assert result.rounds[1].accepted and result.rounds[1].win_rate > 0.9
    assert result.calibration_summary()["holdout_kappa_ci"] is not None


# --- traceability -----------------------------------------------------------------------

def test_http_llm_records_the_model_version(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALPEN_CACHE_DIR", str(tmp_path))
    llm = HTTPLLM("openai", "my-alias", "k", "http://x")
    reply = {"model": "my-model-2026-11-01", "choices": [{"message": {"content": "hi"}}]}
    monkeypatch.setattr(HTTPLLM, "_post", lambda self, url, headers, body: reply)
    assert llm.complete("q") == "hi"
    assert llm.resolved_model == "my-model-2026-11-01"
    # a fresh client served from the cache still knows the version
    again = HTTPLLM("openai", "my-alias", "k", "http://x")
    monkeypatch.setattr(HTTPLLM, "_post", lambda self, url, headers, body: pytest.fail("cache miss"))
    assert again.complete("q") == "hi"
    assert again.resolved_model == "my-model-2026-11-01"


def test_judge_file_records_version_and_temperature(tmp_path):
    from evalpen import __version__

    path = tmp_path / "judge.json"
    Judge("r", ["pass", "fail"], ListJudge({}, version="m-2026")).save(path)
    data = json.loads(path.read_text())
    assert data["model_version"] == "m-2026"
    assert data["temperature"] == 0
    assert data["evalpen_version"] == __version__


def test_recheck_sees_a_model_upgrade_behind_the_cache(tmp_path, monkeypatch):
    """Rechecking cases the judge already graded must not be answered from the cache:
    the cached replies carry the old model version and the old labels, so a silent
    upgrade of the alias would look like "same model, still calibrated"."""
    monkeypatch.setenv("EVALPEN_CACHE_DIR", str(tmp_path))
    human = ["pass", "fail"] * 30
    examples, answers = labeled(human, human)

    def api(version):
        def post(self, url, headers, body):
            label = answers[_output(body["messages"][-1]["content"])]
            content = json.dumps({"label": label, "reason": "r"})
            return {"model": version, "choices": [{"message": {"content": content}}]}
        return post

    # grading with the old snapshot fills the cache
    monkeypatch.setattr(HTTPLLM, "_post", api("judge-2026-06-01"))
    old = Judge("r", ["pass", "fail"], HTTPLLM("openai", "judge-latest", "k", "http://x"))
    old.judge_all(examples)

    # the alias now points to a new snapshot
    monkeypatch.setattr(HTTPLLM, "_post", api("judge-2026-12-01"))
    judge = Judge("r", ["pass", "fail"], HTTPLLM("openai", "judge-latest", "k", "http://x"),
                  meta={"calibration": {"holdout_kappa": 0.9}, "model_version": "judge-2026-06-01"})
    report = recheck_judge(judge, examples)
    assert report.model_version == "judge-2026-12-01"
    assert report.model_changed
