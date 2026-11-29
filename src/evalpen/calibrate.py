"""calibrate_judge: how much can you trust your LLM judge?

Compares the judge's labels with human labels on the same examples.
Input is a JSONL file, one example per line, with at least:

    {"id": "case_1", "human": "pass", "judge": "pass"}

Labels can be any strings or numbers (pass/fail, A/B, 1-5...).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from evalpen.stats import cohen_kappa, interpret_kappa, raw_agreement, wilson_interval

RELIABLE_KAPPA = 0.6


@dataclass
class CalibrationReport:
    n: int
    agreement: float
    agreement_ci: tuple[float, float]
    kappa: float
    kappa_label: str
    disagreements: list[dict] = field(default_factory=list)

    @property
    def reliable(self) -> bool:
        return self.kappa >= RELIABLE_KAPPA

    def to_markdown(self, max_examples: int = 10) -> str:
        verdict = "reliable" if self.reliable else "NOT reliable yet"
        lo, hi = self.agreement_ci
        lines = [
            f"Judge calibration on {self.n} examples: **{verdict}**",
            "",
            f"- Raw agreement: {self.agreement:.0%} (95% CI {lo:.0%}–{hi:.0%})",
            f"- Cohen's kappa: {self.kappa:.2f} ({self.kappa_label})",
            f"- Threshold used: kappa >= {RELIABLE_KAPPA}",
        ]
        if self.disagreements:
            lines += ["", f"Disagreements ({len(self.disagreements)}):"]
            for row in self.disagreements[:max_examples]:
                lines.append(f"- {row['id']}: human={row['human']!r}, judge={row['judge']!r}")
            if len(self.disagreements) > max_examples:
                lines.append(f"- ... and {len(self.disagreements) - max_examples} more")
        return "\n".join(lines)


def load_labels(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = {"human", "judge"} - row.keys()
            if missing:
                raise ValueError(f"line {i}: missing field(s) {sorted(missing)}")
            row.setdefault("id", f"line_{i}")
            rows.append(row)
    if not rows:
        raise ValueError(f"no examples found in {path}")
    return rows


def calibrate_judge(rows: list[dict]) -> CalibrationReport:
    human = [r["human"] for r in rows]
    judge = [r["judge"] for r in rows]
    n = len(rows)
    agree = raw_agreement(human, judge)
    kappa = cohen_kappa(human, judge)
    return CalibrationReport(
        n=n,
        agreement=agree,
        agreement_ci=wilson_interval(round(agree * n), n),
        kappa=kappa,
        kappa_label=interpret_kappa(kappa),
        disagreements=[r for r in rows if r["human"] != r["judge"]],
    )


def calibrate_judge_file(path: str | Path) -> CalibrationReport:
    return calibrate_judge(load_labels(path))
