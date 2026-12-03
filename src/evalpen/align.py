"""align_judge: make an LLM judge agree with your human labels.

The loop:
  1. Split the human-labeled examples into a TRAIN part and a HOLDOUT part.
  2. Run the judge on all of them and measure agreement (Cohen's kappa).
  3. Show the optimizer the TRAIN disagreements and ask for a better rubric.
  4. Keep the new rubric only if kappa on the HOLDOUT goes up, and goes up on most
     bootstrap resamples of the holdout (a paired test), not just on one lucky draw.
  5. Stop when the holdout kappa reaches the target, or after max_rounds.

The holdout is what keeps this honest: the optimizer never sees those
examples, so a rubric that merely memorizes the training cases is rejected.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from evalpen.calibrate import CalibrationReport, calibrate_judge
from evalpen.judge import INVALID, Judge, Verdict
from evalpen.llm import LLM, LLMError, extract_json
from evalpen.stats import paired_win_rate

DEFAULT_TARGET_KAPPA = 0.7
DEFAULT_MIN_WIN_RATE = 0.7
MIN_HOLDOUT = 6
MAX_DISAGREEMENTS_SHOWN = 15
MAX_AGREEMENTS_SHOWN = 5
SNIPPET_CHARS = 1200

OPTIMIZE_SYSTEM = (
    "You improve evaluation rubrics for LLM judges. You write general, clear rules "
    "and never copy or name specific examples. Reply with JSON only."
)

OPTIMIZE_PROMPT = """An LLM judge applies the RUBRIC below and picks one label from: {labels}.
On some examples it disagreed with a human expert. Rewrite the rubric so the
judge would agree with the human, without breaking the cases it already gets right.

Rules for the new rubric:
- Find the PATTERN behind the disagreements: missing criteria, unclear thresholds,
  edge cases, a label used too often or too rarely.
- Write general rules. Never mention or quote the specific examples below.
- Keep what already works and keep exactly the same labels.
- Stay under 350 words, in the language of the current rubric.

CURRENT RUBRIC:
<<<
{rubric}
>>>

DISAGREEMENTS (judge vs. human):
{disagreements}

SOME EXAMPLES IT ALREADY GETS RIGHT:
{agreements}

Reply with JSON only:
{{"rubric": "<the full new rubric>", "changes": "<1 to 3 sentences: what changed and why>"}}"""


@dataclass
class Round:
    number: int
    rubric: str
    train_kappa: float
    holdout_kappa: float
    accepted: bool
    changes: str = ""
    win_rate: float | None = None  # share of holdout resamples where this rubric beat the previous best


@dataclass
class AlignResult:
    best_rubric: str
    labels: list[str]
    judge_name: str
    target_kappa: float
    rounds: list[Round] = field(default_factory=list)
    holdout_report: CalibrationReport | None = None
    n_train: int = 0
    n_holdout: int = 0
    warning: str = ""
    min_win_rate: float = DEFAULT_MIN_WIN_RATE

    @property
    def best_round(self) -> Round:
        return max((r for r in self.rounds if r.accepted), key=lambda r: r.number)

    @property
    def reached_target(self) -> bool:
        return self.best_round.holdout_kappa >= self.target_kappa

    def calibration_summary(self) -> dict:
        report = self.holdout_report
        ci = report.kappa_ci if report else None
        return {
            "holdout_kappa": round(self.best_round.holdout_kappa, 4),
            "holdout_kappa_ci": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
            "holdout_agreement": round(report.agreement, 4) if report else None,
            "n_train": self.n_train,
            "n_holdout": self.n_holdout,
            "target_kappa": self.target_kappa,
            "reached_target": self.reached_target,
        }

    def to_markdown(self, show_rubric: bool = True) -> str:
        best = self.best_round
        start = self.rounds[0]
        verdict = "reached" if self.reached_target else "NOT reached"
        lines = [
            f"Judge alignment: holdout kappa {start.holdout_kappa:.2f} -> **{best.holdout_kappa:.2f}** "
            f"(target {self.target_kappa:.2f} {verdict}) (judge: {self.judge_name})",
            f"Examples: {self.n_train} to improve the rubric, {self.n_holdout} held out to check it",
        ]
        if self.holdout_report and self.holdout_report.kappa_ci:
            lo, hi = self.holdout_report.kappa_ci
            lines.append(f"Final holdout kappa 95% CI: {lo:.2f} to {hi:.2f}")
        if self.warning:
            lines.append(f"Warning: {self.warning}")
        rule = (f"A rewrite is kept only if it beats the previous best on at least {self.min_win_rate:.0%} "
                "of holdout resamples (the \"Wins\" column).")
        lines += [
            "", rule, "",
            "| Round | Train kappa | Holdout kappa | Wins | Kept | What changed |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.rounds:
            kept = "yes" if r.accepted else "no"
            wins = f"{r.win_rate:.0%}" if r.win_rate is not None else "-"
            changes = r.changes.replace("|", "/").replace("\n", " ") or ("starting rubric" if r.number == 0 else "")
            lines.append(f"| {r.number} | {r.train_kappa:.2f} | {r.holdout_kappa:.2f} | {wins} | {kept} | {changes} |")
        if self.holdout_report and self.holdout_report.disagreements:
            lines += ["", "Remaining disagreements on the holdout (review these by hand):"]
            for row in self.holdout_report.disagreements[:10]:
                lines.append(f"- {row['id']}: human={row['human']!r}, judge={row['judge']!r}")
        if show_rubric:
            lines += ["", "Best rubric:", "", "```", best.rubric.strip(), "```"]
        return "\n".join(lines)


# --- data ---------------------------------------------------------------------

def load_examples(path: str | Path) -> list[dict]:
    """JSONL, one example per line: {"id", "input"?, "context"?, "output", "human"}."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return validate_examples(rows)


def validate_examples(rows: list[dict]) -> list[dict]:
    clean = []
    for i, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"example {i} is not an object")
        if "output" not in row or "human" not in row:
            raise ValueError(f"example {i} needs at least 'output' and 'human' fields")
        clean.append({**row, "id": str(row.get("id", f"ex_{i}")), "human": str(row["human"]).strip()})
    if len(clean) < 4:
        raise ValueError("need at least 4 labeled examples (20 to 50 is a good start)")
    return clean


def split(rows: list[dict], holdout_frac: float = 0.3, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Deterministic split that keeps the label mix similar in both parts."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["human"]].append(row)
    rng = random.Random(seed)
    train, holdout = [], []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda r: r["id"])
        rng.shuffle(group)
        k = round(len(group) * holdout_frac)
        if len(group) >= 2:
            k = min(max(k, 1), len(group) - 1)
        holdout += group[:k]
        train += group[k:]
    return train, holdout


# --- the loop -------------------------------------------------------------------

def _score(rows: list[dict], verdicts: list[Verdict], with_ci: bool = False) -> CalibrationReport:
    labeled = [{"id": r["id"], "human": r["human"], "judge": v.label} for r, v in zip(rows, verdicts)]
    return calibrate_judge(labeled, with_ci=with_ci)


def _snippet(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + " [...]"


def _describe(row: dict, verdict: Verdict | None = None) -> str:
    parts = [f"- id {row['id']}"]
    for key in ("input", "context", "output"):
        if row.get(key) not in (None, ""):
            parts.append(f"  {key}: {_snippet(row[key])}")
    parts.append(f"  human label: {row['human']}")
    if verdict is not None:
        judge_label = "an invalid label" if verdict.label == INVALID else verdict.label
        parts.append(f"  judge label: {judge_label}")
        if verdict.reason:
            parts.append(f"  judge reason: {_snippet(verdict.reason)}")
    return "\n".join(parts)


def propose_rubric(
    rubric: str, labels: list[str], rows: list[dict], verdicts: list[Verdict], optimizer: LLM
) -> tuple[str, str]:
    wrong = [(r, v) for r, v in zip(rows, verdicts) if v.label != r["human"]]
    right = [(r, v) for r, v in zip(rows, verdicts) if v.label == r["human"]]
    prompt = OPTIMIZE_PROMPT.format(
        labels=", ".join(labels),
        rubric=rubric.strip(),
        disagreements="\n".join(_describe(r, v) for r, v in wrong[:MAX_DISAGREEMENTS_SHOWN]),
        agreements="\n".join(_describe(r) for r, _ in right[:MAX_AGREEMENTS_SHOWN]) or "(none yet)",
    )
    data = extract_json(optimizer.complete(prompt, system=OPTIMIZE_SYSTEM))
    if not isinstance(data, dict) or not str(data.get("rubric", "")).strip():
        raise LLMError("the optimizer did not return a rubric")
    return str(data["rubric"]).strip(), str(data.get("changes") or "").strip()


def align_judge(
    examples: list[dict],
    rubric: str,
    labels: list[str],
    judge_llm: LLM,
    optimizer_llm: LLM | None = None,
    target_kappa: float = DEFAULT_TARGET_KAPPA,
    max_rounds: int = 3,
    holdout_frac: float = 0.3,
    seed: int = 0,
    min_win_rate: float = DEFAULT_MIN_WIN_RATE,
) -> AlignResult:
    rows = validate_examples(examples)
    unknown = sorted({r["human"] for r in rows} - set(labels))
    if unknown:
        raise ValueError(f"human labels {unknown} are not in the allowed labels {labels}")
    optimizer = optimizer_llm or judge_llm

    warning = ""
    train, holdout = split(rows, holdout_frac, seed)
    if len(holdout) < MIN_HOLDOUT:
        # Too few examples for a real holdout: check on everything, and say so.
        train, holdout = rows, rows
        warning = (
            f"only {len(rows)} examples, so the same examples are used to improve and to check the "
            "rubric. The score may be optimistic: label 20 or more examples for a reliable result."
        )

    result = AlignResult(
        best_rubric=rubric, labels=list(labels), judge_name=judge_llm.name,
        target_kappa=target_kappa, n_train=len(train), n_holdout=len(holdout), warning=warning,
        min_win_rate=min_win_rate,
    )
    truth = [r["human"] for r in holdout]

    def evaluate(current: str):
        judge = Judge(current, labels, judge_llm)
        train_v = judge.judge_all(train)
        hold_v = train_v if holdout is train else judge.judge_all(holdout)
        return train_v, _score(train, train_v), _score(holdout, hold_v), [v.label for v in hold_v]

    train_v, train_rep, hold_rep, hold_labels = evaluate(rubric)
    result.rounds.append(Round(0, rubric, train_rep.kappa, hold_rep.kappa, accepted=True))
    best = (rubric, train_v, train_rep, hold_rep, hold_labels)

    for number in range(1, max_rounds + 1):
        if best[3].kappa >= target_kappa or not best[2].disagreements:
            break
        try:
            candidate, changes = propose_rubric(best[0], labels, train, best[1], optimizer)
        except LLMError as err:
            result.warning = (result.warning + " " if result.warning else "") + f"optimizer failed: {err}"
            break
        c_train_v, c_train_rep, c_hold_rep, c_hold_labels = evaluate(candidate)
        win_rate = paired_win_rate(truth, best[4], c_hold_labels, seed=seed + number)
        if c_hold_rep.kappa > best[3].kappa:
            # Higher on the holdout: keep it only if that holds on most resamples,
            # so a small holdout cannot crown a rubric that just got lucky.
            better = win_rate >= min_win_rate
        else:
            # Same holdout score: a better train score breaks the tie (nothing to be lucky about).
            better = c_hold_rep.kappa == best[3].kappa and c_train_rep.kappa > best[2].kappa
        result.rounds.append(Round(
            number, candidate, c_train_rep.kappa, c_hold_rep.kappa,
            accepted=better, changes=changes, win_rate=win_rate,
        ))
        if better:
            best = (candidate, c_train_v, c_train_rep, c_hold_rep, c_hold_labels)

    result.best_rubric = best[0]
    labeled = [{"id": r["id"], "human": r["human"], "judge": lab} for r, lab in zip(holdout, best[4])]
    result.holdout_report = calibrate_judge(labeled)
    return result
