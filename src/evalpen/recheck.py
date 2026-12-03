"""recheck_judge: is a calibrated judge still calibrated?

A judge aligned on last month's examples stays trustworthy only while new inputs
look like those examples, and while the model behind it does not change. Label a
fresh batch of real cases by hand, then recheck: the saved judge grades them and
its agreement is compared with the agreement it had when it was saved.

The judge is flagged when
- its kappa on the new batch is below the reliability threshold, or
- the whole 95% interval of the new kappa sits below the saved kappa (a real drop,
  not just a small sample being noisy), or
- the API now reports a different model version than when the judge was saved.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from evalpen.align import validate_examples
from evalpen.calibrate import CalibrationReport, calibrate_judge
from evalpen.judge import Judge
from evalpen.llm import without_cache


@dataclass
class RecheckReport:
    current: CalibrationReport
    judge: str
    saved_kappa: float | None = None
    saved_on: str | None = None
    saved_model_version: str | None = None
    model_version: str | None = None

    @property
    def dropped(self) -> bool:
        if self.saved_kappa is None or not self.current.kappa_ci:
            return False
        return self.current.kappa_ci[1] < self.saved_kappa

    @property
    def model_changed(self) -> bool:
        return bool(self.saved_model_version and self.model_version
                    and self.saved_model_version != self.model_version)

    @property
    def ok(self) -> bool:
        return self.current.reliable and not self.dropped and not self.model_changed

    def to_markdown(self) -> str:
        c = self.current
        lo, hi = c.kappa_ci or (c.kappa, c.kappa)
        verdict = "still calibrated" if self.ok else "NEEDS ATTENTION"
        lines = [f"Judge recheck on {c.n} new examples: **{verdict}** (judge: {self.judge})", ""]
        if self.saved_kappa is not None:
            when = f" on {self.saved_on}" if self.saved_on else ""
            lines.append(f"- Kappa when saved{when}: {self.saved_kappa:.2f}")
        lines.append(f"- Kappa now: {c.kappa:.2f} (95% CI {lo:.2f} to {hi:.2f})")
        if self.dropped:
            lines.append("- Agreement dropped for real: the whole interval is below the saved kappa. "
                         "Inputs have probably drifted. Re-align the judge on recent examples.")
        elif self.saved_kappa is not None and c.kappa < self.saved_kappa:
            lines.append("- Lower than when saved, but within the noise of this sample.")
        if not c.reliable:
            lines.append(f"- Below the reliability threshold ({c.kappa:.2f} < 0.6).")
        if self.model_changed:
            lines.append(f"- The model changed: saved with {self.saved_model_version}, "
                         f"now {self.model_version}. Re-align before trusting old scores.")
        if c.disagreements:
            lines += ["", f"Disagreements to review ({len(c.disagreements)}):"]
            for row in c.disagreements[:10]:
                lines.append(f"- {row['id']}: human={row['human']!r}, judge={row['judge']!r}")
        return "\n".join(lines)


def recheck_judge(judge: Judge, examples: list[dict]) -> RecheckReport:
    """Grade freshly labeled examples with a saved judge and compare with its saved calibration."""
    rows = validate_examples(examples)
    # Cache off: these cases may already be cached from earlier runs, and a cached reply
    # carries the old label and the old model version, which would hide a silent upgrade.
    fresh = replace(judge, llm=without_cache(judge.llm))
    verdicts = fresh.judge_all(rows)
    labeled = [{**r, "judge": v.label} for r, v in zip(rows, verdicts)]
    current = calibrate_judge(labeled)
    saved = judge.meta.get("calibration") or {}
    saved_kappa = saved.get("holdout_kappa", saved.get("kappa"))
    return RecheckReport(
        current=current,
        judge=judge.llm.name,
        saved_kappa=float(saved_kappa) if saved_kappa is not None else None,
        saved_on=judge.meta.get("saved"),
        saved_model_version=judge.meta.get("model_version"),
        model_version=getattr(fresh.llm, "resolved_model", None),
    )
