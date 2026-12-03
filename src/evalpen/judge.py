"""A rubric-based LLM judge: a written rubric + a fixed set of labels + a model.

The rubric is plain text that a human can read and edit. align.py improves it
automatically against human labels; save() keeps the calibrated version so the
same judge can be reused later (evalpen grade, CI, other tools).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from evalpen._version import __version__
from evalpen.llm import LLM, TEMPERATURE, LLMError, extract_json, get_llm

INVALID = "<invalid>"  # the judge replied with something that is not an allowed label
MAX_FIELD_CHARS = 6000

JUDGE_SYSTEM = (
    "You are a careful evaluator. You apply the rubric exactly as written and "
    "reply with JSON only."
)

JUDGE_PROMPT = """Apply the RUBRIC to the ITEM and choose exactly one label from: {labels}.

RUBRIC:
<<<
{rubric}
>>>

ITEM:
{item}

Reply with JSON only:
{{"label": "<one of: {labels}>", "reason": "<one short sentence>"}}"""


def format_item(row: dict) -> str:
    parts = []
    for key, title in (("input", "Input"), ("context", "Context"), ("output", "Output to evaluate")):
        value = row.get(key)
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False)
        if len(value) > MAX_FIELD_CHARS:
            value = value[:MAX_FIELD_CHARS] + " [...]"
        parts.append(f"{title}:\n{value}")
    return "\n\n".join(parts)


@dataclass
class Verdict:
    label: str
    reason: str = ""


@dataclass
class Judge:
    rubric: str
    labels: list[str]
    llm: LLM
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.labels = [str(label).strip() for label in self.labels if str(label).strip()]
        if len(self.labels) < 2:
            raise ValueError("a judge needs at least two labels, e.g. pass,fail")

    def judge(self, row: dict) -> Verdict:
        prompt = JUDGE_PROMPT.format(
            labels=", ".join(self.labels), rubric=self.rubric.strip(), item=format_item(row)
        )
        try:
            data = extract_json(self.llm.complete(prompt, system=JUDGE_SYSTEM))
        except LLMError as err:
            return Verdict(INVALID, f"unreadable judge reply: {err}")
        if not isinstance(data, dict):
            return Verdict(INVALID, "judge reply was not a JSON object")
        label = _match_label(str(data.get("label", "")), self.labels)
        return Verdict(label, str(data.get("reason") or "").strip())

    def judge_all(self, rows: list[dict], max_workers: int = 8) -> list[Verdict]:
        """Judge many rows in parallel; results keep the input order."""
        if not rows:
            return []
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(rows)))) as pool:
            return list(pool.map(self.judge, rows))

    # --- persistence --------------------------------------------------------

    def save(self, path: str | Path, calibration: dict | None = None) -> None:
        data = {
            "evalpen_judge": 1,
            "model": self.llm.name,
            "model_version": getattr(self.llm, "resolved_model", None),
            "temperature": TEMPERATURE,
            "evalpen_version": __version__,
            "labels": self.labels,
            "rubric": self.rubric,
            "saved": datetime.now(timezone.utc).date().isoformat(),
        }
        if calibration:
            data["calibration"] = calibration
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, llm: LLM | None = None) -> "Judge":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("evalpen_judge") != 1:
            raise ValueError(f"{path} is not an EvalPen judge file")
        return cls(
            rubric=data["rubric"],
            labels=data["labels"],
            llm=llm or get_llm(data.get("model")),
            meta={k: v for k, v in data.items() if k not in {"rubric", "labels"}},
        )


def _match_label(raw: str, labels: list[str]) -> str:
    cleaned = raw.strip().strip("\"'").lower()
    for label in labels:
        if cleaned == label.lower():
            return label
    return INVALID


def read_rubric(value: str) -> str:
    """A rubric argument is a file path if that file exists, otherwise the text itself."""
    path = Path(value)
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except OSError:
        pass
    return value
