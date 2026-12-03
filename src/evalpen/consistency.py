"""check_consistency: does the judge agree with itself?

Before comparing a judge with a human, run it several times on the same items.
If it gives "pass" one time and "fail" the next on a case, part of any
judge-vs-human kappa is measuring that noise, and a rubric rewrite can end up
fitting it.

The disk cache is turned off for these runs: a cached judge returns the same
reply every time and would always look perfectly consistent. Temperature is 0,
but most APIs are still not fully deterministic, which is what this measures.

Cost: runs x items calls to the judge model.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

from evalpen.judge import Judge
from evalpen.llm import without_cache
from evalpen.stats import cohen_kappa

DEFAULT_RUNS = 3


@dataclass
class ItemRuns:
    id: str
    labels: list[str]

    @property
    def stable(self) -> bool:
        return len(set(self.labels)) == 1

    @property
    def majority(self) -> str:
        return Counter(self.labels).most_common(1)[0][0]


@dataclass
class ConsistencyReport:
    runs: int
    items: list[ItemRuns] = field(default_factory=list)
    judge: str = ""

    @property
    def unstable(self) -> list[ItemRuns]:
        return [it for it in self.items if not it.stable]

    @property
    def stability(self) -> float:
        """Share of items that got the same label on every run."""
        return 1.0 - len(self.unstable) / len(self.items) if self.items else 1.0

    @property
    def self_kappa(self) -> float:
        """Mean Cohen's kappa between every pair of runs (1.0 = identical runs)."""
        columns = [[it.labels[r] for it in self.items] for r in range(self.runs)]
        pairs = list(combinations(columns, 2))
        if not pairs:
            return 1.0
        return sum(cohen_kappa(a, b) for a, b in pairs) / len(pairs)

    def unstable_ids(self) -> set[str]:
        return {it.id for it in self.unstable}

    def to_markdown(self, max_examples: int = 10) -> str:
        n = len(self.items)
        lines = [
            f"Judge self-consistency over {self.runs} runs on {n} items (judge: {self.judge}, no cache)",
            "",
            f"- Same label on every run: {n - len(self.unstable)} of {n} ({self.stability:.0%})",
            f"- Kappa between runs: {self.self_kappa:.2f}",
        ]
        if not self.unstable:
            lines.append("- The judge did not change its mind on any item. Its disagreements with a "
                         "human come from the rubric, not from noise.")
            return "\n".join(lines)
        lines.append(
            "- Unstable items are borderline for this rubric. Review them, then make the rubric "
            "decide them clearly, or leave them out before aligning the judge."
        )
        lines += ["", f"Unstable items ({len(self.unstable)}):"]
        for it in self.unstable[:max_examples]:
            lines.append(f"- {it.id}: {' / '.join(it.labels)}")
        if len(self.unstable) > max_examples:
            lines.append(f"- ... and {len(self.unstable) - max_examples} more")
        return "\n".join(lines)


def check_consistency(judge: Judge, rows: list[dict], runs: int = DEFAULT_RUNS) -> ConsistencyReport:
    """Judge every row `runs` times with the cache off and report how often the label changes."""
    if runs < 2:
        raise ValueError("need at least 2 runs to measure consistency")
    if not rows:
        raise ValueError("no items to judge")
    fresh = Judge(judge.rubric, judge.labels, without_cache(judge.llm))
    per_run = [[v.label for v in fresh.judge_all(rows)] for _ in range(runs)]
    items = [
        ItemRuns(str(row.get("id", f"item_{i}")), [per_run[r][i - 1] for r in range(runs)])
        for i, row in enumerate(rows, start=1)
    ]
    return ConsistencyReport(runs=runs, items=items, judge=judge.llm.name)


def drop_unstable(rows: list[dict], report: ConsistencyReport) -> list[dict]:
    """The rows whose label never changed across runs, to align the judge on clear cases."""
    bad = report.unstable_ids()
    return [r for i, r in enumerate(rows, start=1) if str(r.get("id", f"item_{i}")) not in bad]
