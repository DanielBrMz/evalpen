"""Command-line interface: `evalpen ...`"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from evalpen import __version__
from evalpen.align import DEFAULT_TARGET_KAPPA, align_judge, load_examples
from evalpen.calibrate import calibrate_judge_file
from evalpen.consistency import DEFAULT_RUNS, check_consistency, drop_unstable
from evalpen.compare import DEFAULT_CRITERIA, compare_prompts, load_cases
from evalpen.eval_set import EvalSetSummary, from_description, from_logs, read_jsonl, write_jsonl
from evalpen.faithfulness import check_faithfulness, read_text_arg
from evalpen.judge import Judge, read_rubric
from evalpen.llm import LLMError, get_llm
from evalpen.recheck import recheck_judge


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evalpen",
        description="LLM evaluation you can trust.",
    )
    parser.add_argument("--version", action="version", version=f"evalpen {__version__}")
    sub = parser.add_subparsers(dest="command")

    cal = sub.add_parser("calibrate", help="Check judge vs. human agreement (Cohen's kappa).")
    cal.add_argument("file", help="JSONL file with 'human' and 'judge' labels per line.")
    cal.add_argument(
        "--fail-if-unreliable",
        action="store_true",
        help="Exit with code 1 if the judge is not reliable (for CI).",
    )
    cal.add_argument(
        "--require-proof",
        action="store_true",
        help="With --fail-if-unreliable: also fail when kappa is high on average but its "
        "95%% interval dips below 0.6 (too few labels to be sure).",
    )
    cal.add_argument(
        "--fields",
        default="human,judge",
        help="The two columns to compare (default human,judge). Use human,human2 to measure "
        "how much two humans agree: the ceiling for any judge.",
    )

    con = sub.add_parser(
        "consistency",
        help="Run the judge several times on the same items: does it agree with itself?",
    )
    con.add_argument("file", help="JSONL items: output, and optionally id, input, context, human.")
    con.add_argument("--judge-file", help="A judge saved by `evalpen align` (rubric, labels, model).")
    con.add_argument("--rubric", help="Rubric (file path or text), if no --judge-file.")
    con.add_argument("--labels", help="Allowed labels, comma-separated, if no --judge-file.")
    con.add_argument("--judge", help="Judge model as provider:model. Defaults to the judge file, then EVALPEN_JUDGE.")
    con.add_argument("--runs", type=int, default=DEFAULT_RUNS, help=f"Runs per item (default {DEFAULT_RUNS}).")
    con.add_argument("--out", help="Write the items that never changed label here (JSONL), to align on clear cases.")
    con.add_argument("--fail-below", type=float, metavar="SHARE",
                     help="Exit with code 1 if the share of stable items is below SHARE (0 to 1).")

    rc = sub.add_parser(
        "recheck",
        help="Is a saved judge still calibrated? Grade freshly labeled examples and compare.",
    )
    rc.add_argument("file", help="JSONL of NEW labeled examples: output, human, optionally id, input, context.")
    rc.add_argument("--judge-file", default="judge.json", help="Judge saved by `evalpen align`.")
    rc.add_argument("--judge", help="Use another model than the one saved in the judge file.")

    faith = sub.add_parser(
        "faithfulness",
        help="Check that every claim in an answer is supported by the sources.",
    )
    faith.add_argument("--answer", required=True, help="Answer to check: a file path or the text itself.")
    faith.add_argument(
        "--sources", required=True, nargs="+", help="One or more source documents (file paths or text)."
    )
    faith.add_argument(
        "--judge",
        help="Judge model as provider:model (anthropic:..., openai:..., ollama:...). "
        "Defaults to the EVALPEN_JUDGE env var.",
    )
    faith.add_argument(
        "--fail-below",
        type=float,
        metavar="SCORE",
        help="Exit with code 1 if the faithfulness score is below SCORE (0 to 1), for CI.",
    )
    faith.add_argument("--no-cache", action="store_true", help="Do not reuse cached LLM replies.")

    al = sub.add_parser(
        "align",
        help="Improve a judge's rubric until it agrees with your human labels.",
    )
    al.add_argument("file", help="JSONL of labeled examples: output, human, and optionally id, input, context.")
    al.add_argument("--rubric", required=True, help="Starting rubric: a file path or the text itself.")
    al.add_argument("--labels", required=True, help="Allowed labels, comma-separated, e.g. pass,fail.")
    al.add_argument("--judge", help="Judge model as provider:model. Defaults to EVALPEN_JUDGE.")
    al.add_argument("--optimizer", help="Model that rewrites the rubric. Defaults to the judge model.")
    al.add_argument("--target", type=float, default=DEFAULT_TARGET_KAPPA, help="Target holdout kappa (default 0.7).")
    al.add_argument("--rounds", type=int, default=3, help="Maximum improvement rounds (default 3).")
    al.add_argument("--min-wins", type=float, default=0.7,
                    help="Keep a rewrite only if it beats the previous best on at least this share "
                    "of holdout resamples (default 0.7). Lower it to accept smaller gains.")
    al.add_argument("--out", default="judge.json", help="Where to save the calibrated judge (default judge.json).")

    gr = sub.add_parser("grade", help="Label new outputs with a saved, calibrated judge.")
    gr.add_argument("file", help="JSONL of items to grade: output, and optionally id, input, context.")
    gr.add_argument("--judge-file", default="judge.json", help="Judge saved by `evalpen align`.")
    gr.add_argument("--judge", help="Use another model than the one saved in the judge file.")
    gr.add_argument("--out", help="Write the graded items here as JSONL (default: print a summary only).")

    cmp = sub.add_parser("compare", help="Is prompt (or model) B really better than A?")
    cmp.add_argument("file", help="JSONL test cases: input, optional id and context. "
                     "Cases with output_a and output_b are compared as-is.")
    cmp.add_argument("--a", help="Prompt A: a file path or the text. Use {input} and {context} as placeholders, "
                     "or give a system prompt.")
    cmp.add_argument("--b", help="Prompt B. Defaults to prompt A (to compare two models).")
    cmp.add_argument("--model", help="Model that runs the prompts, as provider:model.")
    cmp.add_argument("--model-b", help="Model for B. Defaults to --model (to compare two prompts).")
    cmp.add_argument("--criteria", help="What 'better' means: a file path or the text. "
                     "Defaults to the rubric of --judge-file, or a general quality criterion.")
    cmp.add_argument("--judge-file", help="A judge saved by `evalpen align`: its rubric and model are used.")
    cmp.add_argument("--judge", help="Judge model as provider:model. Defaults to the judge file, then EVALPEN_JUDGE.")
    cmp.add_argument("--label-a", default="A", help="Name for A in the report (e.g. prod).")
    cmp.add_argument("--label-b", default="B", help="Name for B in the report (e.g. candidate).")
    cmp.add_argument("--out", help="Write every pair (outputs, winner, reason) here as JSONL.")
    cmp.add_argument("--fail-if-worse", action="store_true",
                     help="Exit with code 1 if A is significantly better than B (a regression), for CI.")

    es = sub.add_parser("eval-set", help="Build a test set from your logs or from a description.")
    src = es.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-logs", metavar="FILE", help="JSONL of real inputs: picks the most varied ones, no LLM.")
    src.add_argument("--describe", metavar="TEXT", help="What the application does (file path or text): "
                     "an LLM writes scenarios and cases.")
    es.add_argument("--n", type=int, default=30, help="Number of cases (default 30).")
    es.add_argument("--field", default="input", help="Log field holding the user input (default input).")
    es.add_argument("--model", help="Model for --describe, as provider:model. Defaults to EVALPEN_JUDGE.")
    es.add_argument("--out", default="cases.jsonl", help="Output JSONL (default cases.jsonl).")

    mcp_cmd = sub.add_parser("mcp", help="Run the EvalPen MCP server (stdio by default).")
    mcp_cmd.add_argument(
        "--http", action="store_true", help="Serve over HTTP for a team (hosted mode)."
    )
    mcp_cmd.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default 127.0.0.1).")
    mcp_cmd.add_argument("--port", type=int, default=8000, help="HTTP port (default 8000).")

    args = parser.parse_args(argv)

    if args.command == "calibrate":
        try:
            fields = tuple(x.strip() for x in args.fields.split(","))
            if len(fields) != 2 or not all(fields):
                raise ValueError("--fields needs exactly two column names, e.g. human,judge")
            report = calibrate_judge_file(args.file, fields)
        except (OSError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(report.to_markdown())
        failed = not report.reliable or (args.require_proof and not report.proven)
        return 1 if args.fail_if_unreliable and failed else 0

    if args.command == "consistency":
        try:
            if args.judge_file:
                judge = Judge.load(args.judge_file, llm=get_llm(args.judge) if args.judge else None)
            else:
                if not args.rubric or not args.labels:
                    raise ValueError("give --judge-file, or both --rubric and --labels")
                labels = [x.strip() for x in args.labels.split(",") if x.strip()]
                judge = Judge(read_rubric(args.rubric), labels, get_llm(args.judge))
            items = _read_items(args.file)
            report = check_consistency(judge, items, args.runs)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as f:
                    for row in drop_unstable(items, report):
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except (OSError, LLMError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(report.to_markdown())
        if args.out:
            print(f"\nWrote the {len(items) - len(report.unstable)} stable items to {args.out}")
        if args.fail_below is not None and report.stability < args.fail_below:
            return 1
        return 0

    if args.command == "recheck":
        try:
            judge = Judge.load(args.judge_file, llm=get_llm(args.judge) if args.judge else None)
            report = recheck_judge(judge, load_examples(args.file))
        except (OSError, LLMError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(report.to_markdown())
        return 0 if report.ok else 1

    if args.command == "faithfulness":
        try:
            judge = get_llm(args.judge, use_cache=False if args.no_cache else None)
            report = check_faithfulness(
                read_text_arg(args.answer),
                [read_text_arg(s) for s in args.sources],
                judge,
            )
        except (LLMError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(report.to_markdown())
        if args.fail_below is not None and report.score < args.fail_below:
            return 1
        return 0

    if args.command == "align":
        try:
            labels = [x.strip() for x in args.labels.split(",") if x.strip()]
            judge_llm = get_llm(args.judge)
            optimizer = get_llm(args.optimizer) if args.optimizer else None
            result = align_judge(
                load_examples(args.file), read_rubric(args.rubric), labels, judge_llm,
                optimizer, target_kappa=args.target, max_rounds=args.rounds,
                min_win_rate=args.min_wins,
            )
            Judge(result.best_rubric, labels, judge_llm).save(args.out, result.calibration_summary())
        except (OSError, LLMError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(result.to_markdown())
        print(f"\nSaved the calibrated judge to {args.out}")
        return 0 if result.reached_target else 1

    if args.command == "grade":
        try:
            judge = Judge.load(args.judge_file, llm=get_llm(args.judge) if args.judge else None)
            items = _read_items(args.file)
            verdicts = judge.judge_all(items)
        except (OSError, LLMError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        counts = Counter(v.label for v in verdicts)
        cal = judge.meta.get("calibration", {})
        trust = f", calibrated holdout kappa {cal['holdout_kappa']:.2f}" if "holdout_kappa" in cal else ", NOT calibrated"
        print(f"Graded {len(items)} items with {judge.llm.name}{trust}")
        for label in judge.labels + [l for l in counts if l not in judge.labels]:
            print(f"- {label}: {counts.get(label, 0)}")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                for item, v in zip(items, verdicts):
                    f.write(json.dumps({**item, "judge": v.label, "judge_reason": v.reason}, ensure_ascii=False) + "\n")
            print(f"Wrote {args.out}")
        return 0

    if args.command == "compare":
        try:
            saved = Judge.load(args.judge_file, llm=get_llm(args.judge) if args.judge else None) if args.judge_file else None
            judge_llm = saved.llm if saved else get_llm(args.judge)
            criteria = read_rubric(args.criteria) if args.criteria else (saved.rubric if saved else DEFAULT_CRITERIA)
            report = compare_prompts(
                load_cases(args.file),
                judge_llm,
                prompt_a=read_rubric(args.a) if args.a else None,
                prompt_b=read_rubric(args.b) if args.b else None,
                model=get_llm(args.model) if args.model else None,
                model_b=get_llm(args.model_b) if args.model_b else None,
                criteria=criteria,
                label_a=args.label_a,
                label_b=args.label_b,
            )
        except (OSError, LLMError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(report.to_markdown())
        if args.out:
            report.write_jsonl(args.out)
            print(f"\nWrote every pair to {args.out}")
        if args.fail_if_worse and report.verdict == "A":
            return 1
        return 0

    if args.command == "eval-set":
        try:
            if args.n < 1:
                raise ValueError("--n must be at least 1")
            if args.from_logs:
                cases = from_logs(read_jsonl(args.from_logs), args.n, args.field)
            else:
                cases = from_description(read_text_arg(args.describe), args.n, get_llm(args.model))
            write_jsonl(cases, args.out)
        except (OSError, LLMError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(EvalSetSummary(cases).to_markdown())
        print(f"\nWrote {args.out}")
        return 0

    if args.command == "mcp":
        from evalpen.mcp_server import run

        run(http=args.http, host=args.host, port=args.port)
        return 0

    parser.print_help()
    return 0


def _read_items(path: str) -> list[dict]:
    """JSONL items to judge: each needs an 'output'."""
    items = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if line.strip():
                item = json.loads(line)
                if "output" not in item:
                    raise ValueError(f"line {i}: missing 'output'")
                items.append(item)
    if not items:
        raise ValueError(f"no items in {path}")
    return items


if __name__ == "__main__":
    sys.exit(main())
