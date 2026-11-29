"""EvalPen MCP server. A thin layer over the core library.

Run with: `evalpen mcp` (or `uvx evalpen mcp`).
Add to Claude Code: `claude mcp add evalpen -- uvx evalpen mcp`
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from evalpen import __version__
from evalpen.calibrate import calibrate_judge_file

mcp = MCPServer(
    "evalpen",
    version=__version__,
    instructions=(
        "EvalPen evaluates LLM outputs. Use calibrate_judge to check whether an "
        "LLM judge agrees with human labels before trusting its scores."
    ),
)


@mcp.tool()
def calibrate_judge(path: str) -> str:
    """Check how far an LLM judge can be trusted, by comparing it with human labels.

    Args:
        path: Path to a JSONL file. Each line is one example with a "human"
            label, a "judge" label, and optionally an "id".
            Example line: {"id": "case_1", "human": "pass", "judge": "fail"}

    Returns a Markdown report: raw agreement with a 95% confidence interval,
    Cohen's kappa, a reliable / not reliable verdict, and the disagreements
    to review by hand.
    """
    try:
        return calibrate_judge_file(path).to_markdown()
    except (OSError, ValueError) as err:
        return f"Error: {err}"


def run() -> None:
    mcp.run()
