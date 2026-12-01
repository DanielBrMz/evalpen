"""compare_prompts: is prompt B really better than prompt A?

1. Generate: run both prompts (or two models) on every test case.
   Cases may also bring their own outputs ("output_a" / "output_b"), for
   example answers exported from production, and then nothing is generated.
2. Judge each pair TWICE, swapping which answer comes first. LLM judges
   tend to prefer the first answer they read; if the verdict flips with the
   order, the pair counts as a tie and is flagged as inconsistent.
3. Report B's win rate among decisive pairs with a 95% confidence interval
   and an exact sign test, so a 6-4 "win" is not mistaken for progress.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from evalpen.judge import format_item
from evalpen.llm import LLM, LLMError, extract_json
from evalpen.stats import wilson_interval

DEFAULT_CRITERIA = (
    "Which response better answers the input: correct, complete, faithful to any "
    "given context, clear, and no longer than needed?"
)

PAIR_SYSTEM = (
    "You compare two responses fairly. The order in which they appear means nothing. "
    "Reply with JSON only."
)

PAIR_PROMPT = """Compare two responses to the same item, using the CRITERIA.

CRITERIA:
<<<
{criteria}
>>>

ITEM:
{item}

RESPONSE 1:
<<<
{first}
>>>

RESPONSE 2:
<<<
{second}
>>>

Which response is better according to the criteria? Use "tie" only if they are
truly equivalent. Reply with JSON only:
{{"winner": "1" | "2" | "tie", "reason": "<one short sentence>"}}"""


# --- generation -------------------------------------------------------------------

def render(template: str, case: dict) -> tuple[str, str | None]:
    """Turn a prompt template and a case into (user prompt, system prompt).

    A template with {input} (and optionally {context}) is filled in and sent as
    the user message. A template without {input} is used as the system prompt,
    and the case input becomes the user message.
    """
    text_input = _as_text(case.get("input", ""))
    if "{input}" in template:
        filled = template.replace("{input}", text_input).replace("{context}", _as_text(case.get("context", "")))
        return filled, None
    user = text_input
    if case.get("context"):
        user = f"Context:\n{_as_text(case['context'])}\n\nQuestion:\n{text_input}"
    return user, template


def _as_text(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def generate(template: str, cases: list[dict], model: LLM, max_workers: int = 8) -> list[str]:
    def one(case):
        prompt, system = render(template, case)
        return model.complete(prompt, system=system)

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(cases)))) as pool:
        return list(pool.map(one, cases))


# --- judging ----------------------------------------------------------------------

@dataclass
class PairResult:
    id: str
    winner: str  # "A", "B" or "tie"
    consistent: bool  # same verdict in both orders
    reason: str = ""
    output_a: str = ""
    output_b: str = ""


def _ask(judge: LLM, criteria: str, case: dict, first: str, second: str) -> tuple[str, str]:
    prompt = PAIR_PROMPT.format(criteria=criteria.strip(), item=format_item(case) or "(no input)",
                                first=first, second=second)
    try:
        data = extract_json(judge.complete(prompt, system=PAIR_SYSTEM))
    except LLMError:
        return "invalid", ""
    if not isinstance(data, dict):
        return "invalid", ""
    winner = str(data.get("winner", "")).strip().strip("\"'").lower()
    if winner not in {"1", "2", "tie"}:
        winner = "invalid"
    return winner, str(data.get("reason") or "").strip()


def judge_pair(judge: LLM, criteria: str, case: dict, out_a: str, out_b: str) -> PairResult:
    # Round 1: A shown first. Round 2: B shown first.
    w1, r1 = _ask(judge, criteria, case, out_a, out_b)
    w2, r2 = _ask(judge, criteria, case, out_b, out_a)
    first = {"1": "A", "2": "B"}.get(w1, "tie")
    second = {"1": "B", "2": "A"}.get(w2, "tie")
    cid = str(case.get("id", ""))
    if first == second:
        return PairResult(cid, first, True, r1 or r2, out_a, out_b)
    # The verdict depends on the order (or one round failed): not trustworthy.
    return PairResult(cid, "tie", False, f"order-dependent verdict: {r1} / {r2}".strip(" /"), out_a, out_b)


# --- report -----------------------------------------------------------------------

def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test: chance of a split at least this lopsided if A and B were equal."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


@dataclass
class CompareReport:
    pairs: list[PairResult] = field(default_factory=list)
    label_a: str = "A"
    label_b: str = "B"
    judge: str = ""
    model: str = ""

    @property
    def wins_b(self) -> int:
        return sum(p.winner == "B" for p in self.pairs)

    @property
    def wins_a(self) -> int:
        return sum(p.winner == "A" for p in self.pairs)

    @property
    def ties(self) -> int:
        return sum(p.winner == "tie" for p in self.pairs)

    @property
    def inconsistent(self) -> int:
        return sum(not p.consistent for p in self.pairs)

    @property
    def decisive(self) -> int:
        return self.wins_a + self.wins_b

    @property
    def win_rate_b(self) -> float | None:
        return self.wins_b / self.decisive if self.decisive else None

    @property
    def ci_b(self) -> tuple[float, float] | None:
        return wilson_interval(self.wins_b, self.decisive) if self.decisive else None

    @property
    def p_value(self) -> float:
        return sign_test_p(self.wins_b, self.wins_a)

    @property
    def verdict(self) -> str:
        """'B', 'A' or 'none': which side is better with 95% confidence."""
        ci = self.ci_b
        if ci and ci[0] > 0.5:
            return "B"
        if ci and ci[1] < 0.5:
            return "A"
        return "none"

    @property
    def regressions(self) -> list[PairResult]:
        return [p for p in self.pairs if p.winner == "A"]

    def to_markdown(self, max_examples: int = 10) -> str:
        a, b = self.label_a, self.label_b
        n = len(self.pairs)
        if not self.decisive:
            head = f"No decisive comparison out of {n}: {a} and {b} look equivalent to the judge."
        else:
            lo, hi = self.ci_b
            conclusion = {
                "B": f"**{b} is better**",
                "A": f"**{a} is better** ({b} is a regression)",
                "none": "**no significant difference**",
            }[self.verdict]
            p = "p < 0.001" if self.p_value < 0.001 else f"p = {self.p_value:.3f}"
            head = (
                f"{b} wins {self.wins_b} of {self.decisive} decisive comparisons "
                f"({self.win_rate_b:.0%}, 95% CI {lo:.0%}–{hi:.0%}): {conclusion} "
                f"(sign test {p})"
            )
        lines = [
            head,
            "",
            f"- {b} better: {self.wins_b}",
            f"- {a} better: {self.wins_a}",
            f"- Ties: {self.ties} (of which {self.inconsistent} changed verdict when the order was swapped)",
        ]
        meta = ", ".join(x for x in (f"judge: {self.judge}" if self.judge else "",
                                     f"model: {self.model}" if self.model else "") if x)
        if meta:
            lines.append(f"- {meta}")
        if self.regressions:
            lines += ["", f"Cases where {a} beats {b} (look here before shipping {b}):"]
            for p in self.regressions[:max_examples]:
                lines.append(f"- {p.id}: {p.reason}" if p.reason else f"- {p.id}")
            if len(self.regressions) > max_examples:
                lines.append(f"- ... and {len(self.regressions) - max_examples} more")
        if self.inconsistent and self.inconsistent >= max(2, n // 5):
            lines += ["", "Many verdicts depend on the order of the answers: the criteria may be too vague "
                      "for this judge. Make them more specific, or calibrate the judge first (evalpen align)."]
        return "\n".join(lines)

    def write_jsonl(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for p in self.pairs:
                f.write(json.dumps({"id": p.id, "winner": p.winner, "consistent": p.consistent,
                                    "reason": p.reason, "output_a": p.output_a, "output_b": p.output_b},
                                   ensure_ascii=False) + "\n")


# --- entry point ------------------------------------------------------------------

def load_cases(path: str | Path) -> list[dict]:
    cases = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if line.strip():
                case = json.loads(line)
                if not isinstance(case, dict):
                    raise ValueError(f"line {i} is not a JSON object")
                case.setdefault("id", f"case_{i}")
                cases.append(case)
    if not cases:
        raise ValueError(f"no test cases in {path}")
    return cases


def compare_prompts(
    cases: list[dict],
    judge: LLM,
    prompt_a: str | None = None,
    prompt_b: str | None = None,
    model: LLM | None = None,
    model_b: LLM | None = None,
    criteria: str = DEFAULT_CRITERIA,
    label_a: str = "A",
    label_b: str = "B",
    max_workers: int = 8,
) -> CompareReport:
    """Compare two prompts (same model), two models (same prompt), or pre-generated outputs.

    - Pre-generated: every case has "output_a" and "output_b"; prompts and model are ignored.
    - Otherwise prompt_a and model are required. prompt_b defaults to prompt_a (to compare
      models), and model_b defaults to model (to compare prompts).
    """
    if not cases:
        raise ValueError("need at least one test case")
    cases = [{**c, "id": str(c.get("id", f"case_{i}"))} for i, c in enumerate(cases, start=1)]

    if all("output_a" in c and "output_b" in c for c in cases):
        outs_a = [_as_text(c["output_a"]) for c in cases]
        outs_b = [_as_text(c["output_b"]) for c in cases]
        model_name = ""
    else:
        if not prompt_a or model is None:
            raise ValueError("give prompt_a and a model, or cases with output_a and output_b")
        prompt_b = prompt_b if prompt_b is not None else prompt_a
        model_b = model_b or model
        if prompt_b == prompt_a and model_b is model:
            raise ValueError("A and B are identical: change the prompt or the model")
        outs_a = generate(prompt_a, cases, model, max_workers)
        outs_b = generate(prompt_b, cases, model_b, max_workers)
        model_name = model.name if model_b is model else f"{model.name} vs {model_b.name}"

    jobs = list(zip(cases, outs_a, outs_b))
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
        pairs = list(pool.map(lambda j: judge_pair(judge, criteria, *j), jobs))
    return CompareReport(pairs, label_a, label_b, judge.name, model_name)
