"""EvalPen: LLM evaluation you can trust."""

from evalpen.align import AlignResult, align_judge
from evalpen.calibrate import CalibrationReport, calibrate_judge
from evalpen.compare import CompareReport, compare_prompts
from evalpen.faithfulness import FaithfulnessReport, check_faithfulness
from evalpen.judge import Judge
from evalpen.llm import get_llm
from evalpen.stats import cohen_kappa, raw_agreement, wilson_interval

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AlignResult",
    "CalibrationReport",
    "CompareReport",
    "FaithfulnessReport",
    "Judge",
    "align_judge",
    "calibrate_judge",
    "compare_prompts",
    "check_faithfulness",
    "cohen_kappa",
    "get_llm",
    "raw_agreement",
    "wilson_interval",
]
