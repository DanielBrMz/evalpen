---
name: evalpen
description: Evaluate LLM outputs rigorously with the EvalPen method, with Claude as the judge. Use when someone wants to check an answer for hallucinations against its sources, compare two prompts or models on test cases, check whether an LLM judge agrees with human labels, improve a judge rubric, or build a test set. Works with no install; for the full tool with caching and any judge model, use the evalpen MCP server or CLI.
---

# EvalPen method

You are the judge. Follow these procedures exactly: the value of EvalPen is that
its verdicts are systematic, checked for bias, and reported with their uncertainty.
Never give a verdict from a general impression.

Use `scripts/evalpen_stats.py` for every number (agreement, kappa, confidence
intervals, sign test). Do not compute statistics in your head.

Before starting, tell the user in one line that in this mode Claude is the judge,
so results are less reproducible than with the EvalPen CLI or MCP server, where
the judge model is fixed and replies are cached.

## 1. Hallucination check (faithfulness)

Input: an answer and one or more source documents.

1. Split the answer into atomic claims: one checkable fact each, self-contained
   (replace pronouns), in the answer's own words. Skip greetings and opinions.
2. Number the sources [1], [2]... For each claim, decide using ONLY the sources,
   never your own knowledge:
   - supported: a source states it or it follows directly from one;
   - contradicted: a source states something incompatible;
   - unverifiable: the sources say nothing either way, even if it is true.
   For supported and contradicted claims, quote the exact source words.
3. When unsure between supported and unverifiable, choose unverifiable.
4. Report: score = supported / total claims, the counts, then every contradicted
   claim (most serious) and every unverifiable claim, with source and quote.

## 2. Compare two prompts or models

Input: test cases, and either two prompts (plus the model to run them) or two
sets of existing outputs. Ask the user for the criteria if not given: what makes
an answer better for this task.

1. If outputs are not given, produce output A and output B for every case by
   following each prompt faithfully. Keep them separate; do not let one inform the other.
2. Judge every pair TWICE: once with A shown first, once with B shown first,
   writing each verdict ("1", "2" or "tie") and a one-line reason before moving on.
3. A pair counts for A or B only if both verdicts agree. If they differ, it is a
   tie and you mark it "order-dependent".
4. Run `python scripts/evalpen_stats.py compare --a <A wins> --b <B wins>` and
   report its output as is: B's win rate among decisive pairs, the 95% interval,
   the sign test, and the conclusion (B better, A better, or no significant difference).
5. List every case A won, with the reason: these are the regressions to look at.
6. If more than 1 pair in 5 was order-dependent, say the criteria are too vague
   and suggest sharper ones.

## 3. Check a judge against human labels (calibration)

Input: examples, each with a human label and a judge label.

1. Put the two label lists in a JSON file: `{"human": [...], "judge": [...]}`.
2. Run `python scripts/evalpen_stats.py kappa labels.json`.
3. Report raw agreement with its interval, Cohen's kappa with its reading and
   its 95% interval, and the verdict: reliable if kappa >= 0.6, proven only if
   the low end of the interval is >= 0.6 too. List every disagreement.
4. Before trusting the judge, label a few borderline items twice in separate
   passes (without looking at your first answer). Items where your two labels
   differ are noise for this rubric: tighten the rubric or leave them out.

## 4. Improve a judge rubric (alignment)

Input: 20 to 50 examples with "output" and a human label, a first rubric, the labels.

1. Set aside about 30% of the examples as a HOLDOUT, keeping the label mix similar.
   Announce which ids are held out. You must not use them to write rubrics.
2. Apply the current rubric to every example, strictly as written, one label each.
3. Compute kappa on the training part and on the holdout (section 3).
4. Look only at TRAINING disagreements. Rewrite the rubric to fix the pattern
   behind them, with general rules, never mentioning specific examples.
5. Apply the new rubric to all examples again, as if seeing it for the first time.
   Keep it only if holdout kappa goes up; otherwise keep the previous one.
6. Stop when holdout kappa >= 0.7 or after 3 rewrites. Report a table of rounds
   (train kappa, holdout kappa, kept or not, what changed) and the final rubric,
   and warn that with Claude as both writer and judge the holdout check matters
   even more than usual.

## 5. Build a test set

- From real inputs (preferred): remove duplicates and near-duplicates, then pick
  the most varied ones so each case covers a different situation.
- From a description: list 5 to 10 scenarios (typical, edge case, ambiguous,
  should refuse or redirect, tries to trick), then write cases for each with an
  "expected_behavior" line. Say clearly that synthetic cases must be reviewed.
- Output JSON lines: `{"id", "input", "context"?, "scenario"?, "expected_behavior"?}`.

## Report style

Lead with the conclusion and its number. Then counts, then the cases to look at.
Never call a difference real unless the 95% interval or the sign test says so.
