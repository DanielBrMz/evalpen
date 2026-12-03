"""Statistics used across EvalPen. Pure Python, no dependencies."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Hashable, Sequence


def raw_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Share of items where both raters gave the same label."""
    _check_pairs(a, b)
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa between two raters: agreement corrected for chance.

    kappa = (p_o - p_e) / (1 - p_e)

    Returns 1.0 when both raters agree perfectly and only one label is used
    (p_e == 1), since there is no disagreement to correct for.
    """
    _check_pairs(a, b)
    n = len(a)
    p_o = raw_agreement(a, b)
    count_a, count_b = Counter(a), Counter(b)
    p_e = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1 - p_e)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% by default).

    More reliable than the normal approximation on small samples,
    which is the usual case for prompt evals (20 to 100 cases).
    """
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def kappa_interval(
    a: Sequence[Hashable],
    b: Sequence[Hashable],
    level: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap confidence interval for Cohen's kappa (percentile method).

    Resamples the items with replacement and recomputes kappa each time.
    Deterministic for a given seed. On small label sets the interval is wide:
    that is the point, it tells you when you need more labels.
    """
    _check_pairs(a, b)
    n = len(a)
    rng = random.Random(seed)
    idx = range(n)
    values = []
    for _ in range(n_boot):
        pick = [rng.choice(idx) for _ in idx]
        values.append(cohen_kappa([a[i] for i in pick], [b[i] for i in pick]))
    values.sort()
    tail = (1 - level) / 2
    lo = values[math.floor(tail * (n_boot - 1))]
    hi = values[math.ceil((1 - tail) * (n_boot - 1))]
    return max(-1.0, lo), min(1.0, hi)


def paired_win_rate(
    truth: Sequence[Hashable],
    a: Sequence[Hashable],
    b: Sequence[Hashable],
    n_boot: int = 2000,
    seed: int = 0,
) -> float:
    """Share of bootstrap resamples where rater b agrees with `truth` better than rater a.

    Both raters are scored on the SAME resampled items (a paired comparison), so
    noise that hits both equally cancels out. Ties count as half a win.
    0.5 means "no evidence either way"; close to 1 means b is reliably better.
    """
    _check_pairs(truth, a)
    _check_pairs(truth, b)
    n = len(truth)
    rng = random.Random(seed)
    idx = range(n)
    wins = 0.0
    for _ in range(n_boot):
        pick = [rng.choice(idx) for _ in idx]
        t = [truth[i] for i in pick]
        ka = cohen_kappa(t, [a[i] for i in pick])
        kb = cohen_kappa(t, [b[i] for i in pick])
        wins += 1.0 if kb > ka else 0.5 if kb == ka else 0.0
    return wins / n_boot


def interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) scale, the usual reading of kappa."""
    if kappa < 0:
        return "poor (worse than chance)"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost perfect"


def _check_pairs(a: Sequence[Hashable], b: Sequence[Hashable]) -> None:
    if len(a) != len(b):
        raise ValueError(f"raters have different lengths: {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("need at least one item")
