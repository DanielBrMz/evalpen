"""Command-line interface: `evalpen ...`"""

from __future__ import annotations

import argparse
import sys

from evalpen import __version__
from evalpen.calibrate import calibrate_judge_file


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

    sub.add_parser("mcp", help="Run the EvalPen MCP server (stdio).")

    args = parser.parse_args(argv)

    if args.command == "calibrate":
        try:
            report = calibrate_judge_file(args.file)
        except (OSError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(report.to_markdown())
        if args.fail_if_unreliable and not report.reliable:
            return 1
        return 0

    if args.command == "mcp":
        from evalpen.mcp_server import run

        run()
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
