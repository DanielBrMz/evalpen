"""calibrate_judge: how much can you trust your LLM judge?

Compares the judge's labels with human labels on the same examples.
Input is a JSONL file, one example per line, with at least:

    {"id": "case_1", "human": "pass", "judge": "pass"}

Labels can be any strings or numbers (pass/fail, A/B, 1-5...).

Two optional extras:
- a second human label per line ("human2") gives the human-vs-human kappa,
  the ceiling a judge can be expected to reach;
- any two columns can be compared with `fields=("human", "human2")`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from evalpen.stats import (
    cohen_kappa,
    interpret_kappa,
    kappa_interval,
    raw_agreement,
    wilson_interval,
)

RELIABLE_KAPPA = 0.6
SECOND_HUMAN = "human2"


@dataclass
class Ceiling:
    """Agreement between two humans on the same items: what a judge can hope for."""

    n: int
    kappa: float


@dataclass
class CalibrationReport:
    n: int
    agreement: float
    agreement_ci: tuple[float, float]
    kappa: float
    kappa_label: str
    disagreements: list[dict] = field(default_factory=list)
    kappa_ci: tuple[float, float] | None = None
    ceiling: Ceiling | None = None
    names: tuple[str, str] = ("human", "judge")

    @property
    def reliable(self) -> bool:
        return self.kappa >= RELIABLE_KAPPA

    @property
    def proven(self) -> bool:
        """Reliable even at the low end of the kappa interval, not just on average."""
        low = self.kappa_ci[0] if self.kappa_ci else self.kappa
        return low >= RELIABLE_KAPPA

    def to_markdown(self, max_examples: int = 10) -> str:
        if self.proven:
            verdict = "reliable"
        elif self.reliable:
            verdict = "reliable on average, not proven yet"
        else:
            verdict = "NOT reliable yet"
        a, b = self.names
        title = "Judge calibration" if self.names == ("human", "judge") else f"Agreement {a} vs {b}"
        lo, hi = self.agreement_ci
        kappa_line = f"- Cohen's kappa: {self.kappa:.2f} ({self.kappa_label})"
        if self.kappa_ci:
            kappa_line += f", 95% CI {self.kappa_ci[0]:.2f} to {self.kappa_ci[1]:.2f}"
        lines = [
            f"{title} on {self.n} examples: **{verdict}**",
            "",
            f"- Raw agreement: {self.agreement:.0%} (95% CI {lo:.0%}–{hi:.0%})",
            kappa_line,
            f"- Threshold used: kappa >= {RELIABLE_KAPPA}",
        ]
        if self.reliable and not self.proven:
            lines.append(
                f"- The interval goes below {RELIABLE_KAPPA}: label more examples before trusting "
                "this judge (the more one label dominates, the more you need)."
            )
        if self.ceiling:
            c = self.ceiling
            lines.append(
                f"- Human vs human on {c.n} examples: kappa {c.kappa:.2f}. "
                "A judge cannot be expected to agree with a human more than two humans agree."
            )
            if self.kappa >= c.kappa - 0.05:
                lines.append("- The judge already agrees with the human about as well as two humans do.")
        if self.disagreements:
            lines += ["", f"Disagreements ({len(self.disagreements)}):"]
            for row in self.disagreements[:max_examples]:
                lines.append(f"- {row['id']}: {a}={row[a]!r}, {b}={row[b]!r}")
            if len(self.disagreements) > max_examples:
                lines.append(f"- ... and {len(self.disagreements) - max_examples} more")
        return "\n".join(lines)


def load_labels(path: str | Path, fields: tuple[str, str] = ("human", "judge")) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = set(fields) - row.keys()
            if missing:
                raise ValueError(f"line {i}: missing field(s) {sorted(missing)}")
            row.setdefault("id", f"line_{i}")
            rows.append(row)
    if not rows:
        raise ValueError(f"no examples found in {path}")
    return rows


def calibrate_judge(
    rows: list[dict], fields: tuple[str, str] = ("human", "judge"), with_ci: bool = True
) -> CalibrationReport:
    """Agreement between two columns, "human" and "judge" by default."""
    a_name, b_name = fields
    a = [r[a_name] for r in rows]
    b = [r[b_name] for r in rows]
    n = len(rows)
    agree = raw_agreement(a, b)
    kappa = cohen_kappa(a, b)
    ceiling = None
    if fields == ("human", "judge"):
        pairs = [(r["human"], r[SECOND_HUMAN]) for r in rows if r.get(SECOND_HUMAN) not in (None, "")]
        if len(pairs) >= 2:
            ceiling = Ceiling(len(pairs), cohen_kappa([p[0] for p in pairs], [p[1] for p in pairs]))
    return CalibrationReport(
        n=n,
        agreement=agree,
        agreement_ci=wilson_interval(round(agree * n), n),
        kappa=kappa,
        kappa_label=interpret_kappa(kappa),
        disagreements=[r for r in rows if r[a_name] != r[b_name]],
        kappa_ci=kappa_interval(a, b) if with_ci else None,
        ceiling=ceiling,
        names=(a_name, b_name),
    )


def calibrate_judge_file(path: str | Path, fields: tuple[str, str] = ("human", "judge")) -> CalibrationReport:
    return calibrate_judge(load_labels(path, fields), fields)
