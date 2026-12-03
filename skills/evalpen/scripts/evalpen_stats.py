#!/usr/bin/env python3
"""EvalPen statistics, standalone (no dependencies), for the EvalPen skill.

  python evalpen_stats.py kappa labels.json        # {"human": [...], "judge": [...]}
  python evalpen_stats.py compare --a 12 --b 31    # pairwise wins after order swap
  python evalpen_stats.py interval --k 34 --n 50   # Wilson 95% interval for a rate
"""

import argparse
import json
import math
import random
import sys
from collections import Counter


def wilson(k, n, z=1.96):
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def kappa(a, b):
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[label] * cb[label] for label in ca) / (n * n)
    return p_o, (1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e))


def kappa_ci(a, b, level=0.95, n_boot=2000, seed=0):
    """Bootstrap interval for kappa (same method and seed as the EvalPen library)."""
    n = len(a)
    rng = random.Random(seed)
    idx = range(n)
    values = []
    for _ in range(n_boot):
        pick = [rng.choice(idx) for _ in idx]
        values.append(kappa([a[i] for i in pick], [b[i] for i in pick])[1])
    values.sort()
    tail = (1 - level) / 2
    lo = values[int(math.floor(tail * (n_boot - 1)))]
    hi = values[int(math.ceil((1 - tail) * (n_boot - 1)))]
    return max(-1.0, lo), min(1.0, hi)


def reading(k):
    if k < 0:
        return "poor (worse than chance)"
    for limit, name in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if k <= limit:
            return name
    return "almost perfect"


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kappa")
    k.add_argument("file")
    c = sub.add_parser("compare")
    c.add_argument("--a", type=int, required=True, help="pairs won by A")
    c.add_argument("--b", type=int, required=True, help="pairs won by B")
    c.add_argument("--ties", type=int, default=0)
    i = sub.add_parser("interval")
    i.add_argument("--k", type=int, required=True)
    i.add_argument("--n", type=int, required=True)
    args = parser.parse_args()

    if args.cmd == "kappa":
        data = json.load(open(args.file, encoding="utf-8"))
        human, judge = [str(x) for x in data["human"]], [str(x) for x in data["judge"]]
        if len(human) != len(judge) or not human:
            sys.exit("error: 'human' and 'judge' must be non-empty lists of the same length")
        p_o, kap = kappa(human, judge)
        lo, hi = wilson(round(p_o * len(human)), len(human))
        k_lo, k_hi = kappa_ci(human, judge)
        verdict = ("reliable" if k_lo >= 0.6 else "reliable on average, not proven yet (label more examples)"
                   if kap >= 0.6 else "NOT reliable yet")
        print(f"Judge calibration on {len(human)} examples: {verdict}")
        print(f"- Raw agreement: {p_o:.0%} (95% CI {lo:.0%}-{hi:.0%})")
        print(f"- Cohen's kappa: {kap:.2f} ({reading(kap)}), 95% CI {k_lo:.2f} to {k_hi:.2f}, threshold 0.6")
        for idx, (h, j) in enumerate(zip(human, judge), start=1):
            if h != j:
                print(f"- disagreement on item {idx}: human={h}, judge={j}")
    elif args.cmd == "compare":
        decisive = args.a + args.b
        if decisive == 0:
            print(f"No decisive comparison ({args.ties} ties): A and B look equivalent.")
            return
        lo, hi = wilson(args.b, decisive)
        p = sign_test(args.b, args.a)
        verdict = "B is better" if lo > 0.5 else "A is better (B is a regression)" if hi < 0.5 \
            else "no significant difference"
        p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        print(f"B wins {args.b} of {decisive} decisive comparisons ({args.b / decisive:.0%}, "
              f"95% CI {lo:.0%}-{hi:.0%}): {verdict} (sign test {p_text}); ties: {args.ties}")
    else:
        lo, hi = wilson(args.k, args.n)
        print(f"{args.k}/{args.n} = {args.k / args.n:.0%} (95% CI {lo:.0%}-{hi:.0%})")


if __name__ == "__main__":
    main()
