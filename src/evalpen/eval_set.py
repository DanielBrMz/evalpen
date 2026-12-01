"""create_eval_set: build a test set worth running evals on.

Two sources:

- From logs (no LLM, free, deterministic): pick N inputs that are as different
  from each other as possible, so 50 cases cover 50 situations instead of 50
  variations of the most common question. Duplicates are removed first.

- From a description (LLM): first list the scenarios a real user base would
  produce (typical, edge cases, ambiguous, out of scope, adversarial), then
  write cases for each scenario. Each case says what a good answer should do,
  which makes human labeling faster later.

Either way the output is JSONL that compare_prompts, check_faithfulness and
align_judge read directly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from evalpen.llm import LLM, LLMError, extract_json

WORD = re.compile(r"\w+", re.UNICODE)

SCENARIO_SYSTEM = "You design test sets for LLM applications. Reply with JSON only."

SCENARIO_PROMPT = """An LLM application is described below. List {k} distinct SCENARIOS that its
real users would produce, so that a test set covering them all would catch most problems.

Mix: typical requests, edge cases, ambiguous or incomplete requests, requests the
application should refuse or redirect, and inputs that try to trick it.

APPLICATION:
<<<
{description}
>>>

Reply with a JSON array of objects, in the language of the description:
[{{"scenario": "<short name>", "why": "<what it tests, one sentence>"}}]"""

CASES_PROMPT = """Write {n} test inputs for the scenario below, as a real user of this
application would type them: varied wording, length and tone, in the language of the
description. Do not number them or reuse the same phrasing.

APPLICATION:
<<<
{description}
>>>

SCENARIO: {scenario}
WHAT IT TESTS: {why}

Reply with a JSON array of objects:
[{{"input": "<what the user sends>", "expected_behavior": "<what a good answer must do, one sentence>"}}]"""


# --- from logs ------------------------------------------------------------------

def _tokens(text: str) -> frozenset[str]:
    return frozenset(w.lower() for w in WORD.findall(text))


def _distance(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def _normalize(text: str) -> str:
    return " ".join(WORD.findall(text.lower()))


def sample_diverse(texts: list[str], n: int) -> list[int]:
    """Indices of n texts spread as far apart as possible (farthest-point sampling,
    Jaccard distance on words). Deterministic: starts from the most typical text."""
    if n >= len(texts):
        return list(range(len(texts)))
    toks = [_tokens(t) for t in texts]
    # Start from the text closest to everything else on average (the "typical" one).
    probe = range(0, len(toks), max(1, len(toks) // 200))
    start = min(range(len(toks)), key=lambda i: sum(_distance(toks[i], toks[j]) for j in probe))
    chosen = [start]
    nearest = [_distance(toks[i], toks[start]) for i in range(len(toks))]
    while len(chosen) < n:
        nxt = max(range(len(toks)), key=lambda i: (nearest[i], -i))
        if nearest[nxt] == 0.0:
            break  # everything left is a duplicate of something chosen
        chosen.append(nxt)
        for i in range(len(toks)):
            d = _distance(toks[i], toks[nxt])
            if d < nearest[i]:
                nearest[i] = d
    return chosen


def from_logs(rows: list[dict], n: int, field_name: str = "input") -> list[dict]:
    """Pick n diverse cases from production logs (one dict per log line)."""
    seen, unique = set(), []
    for i, row in enumerate(rows):
        value = row.get(field_name)
        if value is None:
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        key = _normalize(text)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append((i, text, row))
    if not unique:
        raise ValueError(f"no usable '{field_name}' values in the logs")
    picks = sample_diverse([t for _, t, _ in unique], n)
    cases = []
    for rank, k in enumerate(picks, start=1):
        i, text, row = unique[k]
        case = {"id": f"log_{rank:03d}", "input": text, "source_line": i + 1}
        if row.get("context") not in (None, ""):
            case["context"] = row["context"]
        cases.append(case)
    return cases


# --- from a description ---------------------------------------------------------

def from_description(description: str, n: int, model: LLM, n_scenarios: int | None = None) -> list[dict]:
    """Generate about n synthetic cases spread over scenarios."""
    if not description.strip():
        raise ValueError("the description is empty")
    k = n_scenarios or max(3, min(10, round(n / 4)))
    scenarios = extract_json(model.complete(
        SCENARIO_PROMPT.format(k=k, description=description.strip()), system=SCENARIO_SYSTEM))
    if not isinstance(scenarios, list) or not scenarios:
        raise LLMError("the model did not return a list of scenarios")
    scenarios = [s for s in scenarios if isinstance(s, dict) and str(s.get("scenario", "")).strip()][:k]

    per = [n // len(scenarios) + (1 if i < n % len(scenarios) else 0) for i in range(len(scenarios))]
    cases, seen = [], set()
    for s, count in zip(scenarios, per):
        if count == 0:
            continue
        try:
            batch = extract_json(model.complete(CASES_PROMPT.format(
                n=count, description=description.strip(), scenario=s["scenario"], why=s.get("why", "")),
                system=SCENARIO_SYSTEM))
        except LLMError:
            continue  # one bad scenario should not sink the whole set
        if not isinstance(batch, list):
            continue
        for item in batch[:count]:
            text = str(item.get("input", "")).strip() if isinstance(item, dict) else str(item).strip()
            key = _normalize(text)
            if not key or key in seen:
                continue
            seen.add(key)
            case = {"id": f"syn_{len(cases) + 1:03d}", "input": text,
                    "scenario": str(s["scenario"]).strip(), "synthetic": True}
            if isinstance(item, dict) and item.get("expected_behavior"):
                case["expected_behavior"] = str(item["expected_behavior"]).strip()
            cases.append(case)
    if not cases:
        raise LLMError("no test cases could be generated")
    return cases


# --- output ---------------------------------------------------------------------

@dataclass
class EvalSetSummary:
    cases: list[dict]

    def to_markdown(self, preview: int = 8) -> str:
        n = len(self.cases)
        lines = [f"Created {n} test cases"]
        scenarios: dict[str, int] = {}
        for c in self.cases:
            if c.get("scenario"):
                scenarios[c["scenario"]] = scenarios.get(c["scenario"], 0) + 1
        if scenarios:
            lines += ["", "By scenario:"] + [f"- {s}: {k}" for s, k in scenarios.items()]
        lines += ["", "First cases:"]
        for c in self.cases[:preview]:
            text = c["input"] if len(c["input"]) <= 120 else c["input"][:117] + "..."
            lines.append(f"- {c['id']}: {text}")
        if any(c.get("synthetic") for c in self.cases):
            lines += ["", "These cases are synthetic: read them, delete the unrealistic ones, "
                      "and mix in real inputs when you have them."]
        return "\n".join(lines)


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(cases: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
