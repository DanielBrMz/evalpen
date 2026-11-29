"""EvalPen: LLM evaluation you can trust."""

from evalpen.calibrate import CalibrationReport, calibrate_judge
from evalpen.stats import cohen_kappa, raw_agreement, wilson_interval

__version__ = "0.0.1"

__all__ = [
    "__version__",
    "CalibrationReport",
    "calibrate_judge",
    "cohen_kappa",
    "raw_agreement",
    "wilson_interval",
]
