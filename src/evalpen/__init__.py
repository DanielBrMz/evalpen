"""EvalPen: LLM evaluation you can trust."""

from evalpen._version import __version__
from evalpen.align import AlignResult, align_judge
from evalpen.calibrate import CalibrationReport, calibrate_judge
from evalpen.compare import CompareReport, compare_prompts
from evalpen.consistency import ConsistencyReport, check_consistency
from evalpen.faithfulness import FaithfulnessReport, check_faithfulness
from evalpen.judge import Judge
from evalpen.llm import get_llm
from evalpen.recheck import RecheckReport, recheck_judge
from evalpen.stats import cohen_kappa, kappa_interval, raw_agreement, wilson_interval


__all__ = [
    "__version__",
    "AlignResult",
    "CalibrationReport",
    "CompareReport",
    "ConsistencyReport",
    "FaithfulnessReport",
    "RecheckReport",
    "Judge",
    "align_judge",
    "calibrate_judge",
    "compare_prompts",
    "check_consistency",
    "check_faithfulness",
    "cohen_kappa",
    "get_llm",
    "kappa_interval",
    "raw_agreement",
    "recheck_judge",
    "wilson_interval",
]
