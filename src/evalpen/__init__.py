"""EvalPen: LLM evaluation you can trust."""

from evalpen.align import AlignResult, align_judge
from evalpen.calibrate import CalibrationReport, calibrate_judge
from evalpen.faithfulness import FaithfulnessReport, check_faithfulness
from evalpen.judge import Judge
from evalpen.llm import get_llm
from evalpen.stats import cohen_kappa, raw_agreement, wilson_interval

__version__ = "0.0.4"

__all__ = [
    "__version__",
    "AlignResult",
    "CalibrationReport",
    "FaithfulnessReport",
    "Judge",
    "align_judge",
    "calibrate_judge",
    "check_faithfulness",
    "cohen_kappa",
    "get_llm",
    "raw_agreement",
    "wilson_interval",
]
