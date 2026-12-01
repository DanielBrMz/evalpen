import json
import threading

import pytest

from evalpen.align import align_judge, split, validate_examples
from evalpen.judge import INVALID, Judge


class RuleJudge:
    """Fake judge model. Labels 'fail' an output containing 'maybe' only if the
    rubric contains the word STRICT; otherwise everything 'pass'."""

    name = "fake:judge"

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def complete(self, prompt, system=None):
        with self.lock:
            self.calls += 1
        rubric = prompt.split("RUBRIC:")[1].split("ITEM:")[0]
        output = prompt.split("Output to evaluate:")[1]
        label = "fail" if ("STRICT" in rubric and "maybe" in output) else "pass"
        return json.dumps({"label": label, "reason": "rule"})


class ScriptedOptimizer:
    name = "fake:optimizer"

    def __init__(self, *rubrics):
        self.rubrics = list(rubrics)
        self.prompts = []

    def complete(self, prompt, system=None):
        self.prompts.append(prompt)
        return json.dumps({"rubric": self.rubrics.pop(0), "changes": "tightened the rules"})


def make_examples(n=30):
    rows = []
    for i in range(n):
        hedged = i % 3 == 0
        rows.append({
            "id": f"ex_{i:02d}",
            "input": "Can I get a refund?",
            "output": "maybe, I'm not sure" if hedged else "Yes, within 30 days.",
            "human": "fail" if hedged else "pass",
        })
    return rows


def test_alignment_improves_and_stops_at_target():
    judge_llm = RuleJudge()
    optimizer = ScriptedOptimizer("Be STRICT: hedged answers fail.")
    result = align_judge(make_examples(), "Pass if the answer is helpful.", ["pass", "fail"],
                         judge_llm, optimizer, target_kappa=0.8, max_rounds=3)

    assert result.rounds[0].holdout_kappa == pytest.approx(0.0)
    assert result.best_round.holdout_kappa == pytest.approx(1.0)
    assert "STRICT" in result.best_rubric
    assert result.reached_target
    assert len(result.rounds) == 2  # stopped as soon as the target was reached
    # the optimizer only saw TRAIN examples, never the holdout
    holdout_ids = {r["id"] for r in split(validate_examples(make_examples()))[1]}
    assert not any(hid in optimizer.prompts[0] for hid in holdout_ids)
    md = result.to_markdown()
    assert "0.00 -> **1.00**" in md and "STRICT" in md


def test_worse_rubric_is_rejected():
    optimizer = ScriptedOptimizer("Everything passes, be generous.", "Still generous.")
    result = align_judge(make_examples(), "Pass if helpful.", ["pass", "fail"],
                         RuleJudge(), optimizer, max_rounds=2)
    assert [r.accepted for r in result.rounds] == [True, False, False]
    assert result.best_rubric == "Pass if helpful."
    assert not result.reached_target


def test_split_is_deterministic_and_stratified():
    rows = validate_examples(make_examples(30))
    train1, hold1 = split(rows, 0.3, seed=0)
    train2, hold2 = split(rows, 0.3, seed=0)
    assert [r["id"] for r in hold1] == [r["id"] for r in hold2]
    assert len(train1) + len(hold1) == 30
    assert {r["human"] for r in hold1} == {"pass", "fail"}
    assert not {r["id"] for r in train1} & {r["id"] for r in hold1}


def test_small_set_warns():
    result = align_judge(make_examples(8), "Be STRICT.", ["pass", "fail"], RuleJudge(),
                         ScriptedOptimizer(), max_rounds=1)
    assert "optimistic" in result.warning
    assert result.n_train == result.n_holdout == 8


def test_unknown_human_label():
    rows = make_examples(6)
    rows[0]["human"] = "meh"
    with pytest.raises(ValueError, match="meh"):
        align_judge(rows, "x", ["pass", "fail"], RuleJudge())


def test_invalid_judge_label():
    class Bad:
        name = "fake:bad"

        def complete(self, prompt, system=None):
            return '{"label": "excellent", "reason": "?"}'

    v = Judge("rubric", ["pass", "fail"], Bad()).judge({"output": "hi"})
    assert v.label == INVALID


def test_judge_save_load(tmp_path):
    j = Judge("Be STRICT.", ["pass", "fail"], RuleJudge())
    path = tmp_path / "judge.json"
    j.save(path, calibration={"holdout_kappa": 0.9})
    loaded = Judge.load(path, llm=RuleJudge())
    assert loaded.rubric == "Be STRICT." and loaded.labels == ["pass", "fail"]
    assert loaded.meta["calibration"]["holdout_kappa"] == 0.9
    assert loaded.judge({"output": "maybe"}).label == "fail"
