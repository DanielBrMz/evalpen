"""check_faithfulness: is this answer supported by its sources?

Two steps, two LLM calls:
1. Split the answer into atomic claims (one checkable fact each).
2. Check every claim against the numbered sources in a single call:
   supported, contradicted, or unverifiable (the sources don't say).

The score is the share of supported claims. Contradicted claims are
the dangerous ones (the answer says the opposite of the source);
unverifiable claims are what people usually call hallucinations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from evalpen.llm import LLM, LLMError, extract_json

VERDICTS = ("supported", "contradicted", "unverifiable")

EXTRACT_SYSTEM = (
    "You split text into atomic factual claims for fact-checking. "
    "Reply with JSON only."
)

EXTRACT_PROMPT = """Split the ANSWER below into atomic claims.

Rules:
- One claim = one checkable fact (a number, a name, a date, a relation, a property).
- Make each claim self-contained: replace pronouns with what they refer to.
- Keep the answer's own wording and language as much as possible.
- Skip greetings, hedges and opinions that state no fact.
- Do not add facts that are not in the answer.

Reply with a JSON array of strings, nothing else.

ANSWER:
<<<
{answer}
>>>"""

VERIFY_SYSTEM = (
    "You are a strict fact-checker. You judge claims ONLY against the given "
    "sources, never against your own knowledge. Reply with JSON only."
)

VERIFY_PROMPT = """Check each CLAIM against the SOURCES only.

For each claim, choose one verdict:
- "supported": a source states it, or it follows directly from a source.
- "contradicted": a source states something incompatible with it.
- "unverifiable": the sources say nothing that confirms or contradicts it,
  even if you believe it is true.

Reply with a JSON array, one object per claim, in the same order:
{{"claim": <claim number>, "verdict": "supported" | "contradicted" | "unverifiable",
  "source": <source number or null>, "evidence": "<short exact quote from the source, or empty>",
  "reason": "<one short sentence>"}}

SOURCES:
{sources}

CLAIMS:
{claims}"""


@dataclass
class ClaimResult:
    claim: str
    verdict: str
    source: int | None = None
    evidence: str = ""
    reason: str = ""


@dataclass
class FaithfulnessReport:
    claims: list[ClaimResult] = field(default_factory=list)
    judge: str = ""

    def count(self, verdict: str) -> int:
        return sum(c.verdict == verdict for c in self.claims)

    @property
    def score(self) -> float:
        """Share of supported claims. 1.0 when the answer makes no claim."""
        return self.count("supported") / len(self.claims) if self.claims else 1.0

    def to_markdown(self) -> str:
        n = len(self.claims)
        if n == 0:
            return "No factual claims found in the answer: nothing to check."
        noun = "claim" if n == 1 else "claims"
        header = f"Faithfulness: **{self.score:.0%}** of {n} {noun} supported by the sources"
        if self.judge:
            header += f" (judge: {self.judge})"
        lines = [
            header,
            "",
            f"- Supported: {self.count('supported')}",
            f"- Contradicted: {self.count('contradicted')}",
            f"- Unverifiable: {self.count('unverifiable')}",
        ]
        for verdict, title in (
            ("contradicted", "Contradicted by the sources"),
            ("unverifiable", "Not found in the sources (possible hallucinations)"),
        ):
            bad = [c for c in self.claims if c.verdict == verdict]
            if bad:
                lines += ["", f"{title}:"]
                for c in bad:
                    where = f" [source {c.source}]" if c.source else ""
                    lines.append(f"- {c.claim}{where}")
                    if c.reason:
                        lines.append(f"  - {c.reason}")
                    if c.evidence:
                        lines.append(f"  - Source says: \"{c.evidence}\"")
        return "\n".join(lines)


def extract_claims(answer: str, judge: LLM) -> list[str]:
    reply = judge.complete(EXTRACT_PROMPT.format(answer=answer.strip()), system=EXTRACT_SYSTEM)
    data = extract_json(reply)
    if not isinstance(data, list):
        raise LLMError(f"expected a JSON array of claims, got: {reply[:200]!r}")
    return [str(c).strip() for c in data if str(c).strip()]


def verify_claims(claims: list[str], sources: list[str], judge: LLM) -> list[ClaimResult]:
    if not claims:
        return []
    src_block = "\n\n".join(f"[{i}]\n{s.strip()}" for i, s in enumerate(sources, start=1))
    claim_block = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))
    reply = judge.complete(
        VERIFY_PROMPT.format(sources=src_block, claims=claim_block), system=VERIFY_SYSTEM
    )
    data = extract_json(reply)
    if not isinstance(data, list):
        raise LLMError(f"expected a JSON array of verdicts, got: {reply[:200]!r}")

    by_index: dict[int, dict] = {}
    for pos, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("claim", pos))
        except (TypeError, ValueError):
            idx = pos
        by_index.setdefault(idx, item)

    results = []
    for i, claim in enumerate(claims, start=1):
        item = by_index.get(i, {})
        verdict = str(item.get("verdict", "")).lower().strip()
        if verdict not in VERDICTS:
            # A missing or malformed verdict is never counted as supported.
            verdict = "unverifiable"
        source = item.get("source")
        try:
            source = int(source) if source is not None else None
        except (TypeError, ValueError):
            source = None
        if source is not None and not 1 <= source <= len(sources):
            source = None
        results.append(
            ClaimResult(
                claim=claim,
                verdict=verdict,
                source=source,
                evidence=str(item.get("evidence") or "").strip(),
                reason=str(item.get("reason") or "").strip(),
            )
        )
    return results


def check_faithfulness(answer: str, sources: list[str] | str, judge: LLM) -> FaithfulnessReport:
    """Check every factual claim in `answer` against `sources`."""
    if isinstance(sources, str):
        sources = [sources]
    sources = [s for s in sources if s and s.strip()]
    if not answer or not answer.strip():
        raise ValueError("answer is empty")
    if not sources:
        raise ValueError("need at least one non-empty source")
    claims = extract_claims(answer, judge)
    return FaithfulnessReport(claims=verify_claims(claims, sources, judge), judge=judge.name)


def read_text_arg(value: str) -> str:
    """A CLI value is a file path if that file exists, otherwise literal text."""
    path = Path(value)
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except OSError:
        pass
    return value
