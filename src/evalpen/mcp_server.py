"""EvalPen MCP server. A thin layer over the core library.

Two ways to run it:

- Local (stdio), one user on their own machine:
      claude mcp add evalpen -- uvx evalpen mcp

- Hosted (HTTP), shared by a team, usually in a company's own cloud:
      EVALPEN_AUTH_TOKEN=... evalpen mcp --http --host 0.0.0.0 --port 8000
  The MCP endpoint is then http(s)://<host>/mcp, with GET /healthz for probes.

Environment variables for hosted mode:
  EVALPEN_AUTH_TOKEN     shared secret; clients send "Authorization: Bearer <token>"
  EVALPEN_ALLOW_NO_AUTH  set to 1 only if a gateway in front already authenticates users
  EVALPEN_ALLOWED_HOSTS  comma-separated Host values to accept (DNS-rebinding protection)
  EVALPEN_JUDGE          default judge model, e.g. openai:<model> behind a company gateway
  EVALPEN_LOCK_JUDGE     set to 1 so callers cannot pick another judge than EVALPEN_JUDGE
"""

from __future__ import annotations

import hmac
import json
import os
import sys

from mcp.server.mcpserver import MCPServer

from evalpen import __version__
from evalpen.align import DEFAULT_TARGET_KAPPA
from evalpen.align import align_judge as _align_judge
from evalpen.calibrate import calibrate_judge as _calibrate_rows
from evalpen.calibrate import calibrate_judge_file
from evalpen.faithfulness import check_faithfulness as _check_faithfulness
from evalpen.llm import LLMError, get_llm

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
PUBLIC_PATHS = {"/healthz"}

mcp = MCPServer(
    "evalpen",
    version=__version__,
    instructions=(
        "EvalPen evaluates LLM outputs. Use check_faithfulness to find claims in an "
        "answer that its sources do not support (hallucinations). Use calibrate_judge "
        "to check whether an LLM judge agrees with human labels, and align_judge to "
        "improve a judge's rubric until it does."
    ),
)


def _judge_spec(requested: str | None) -> str | None:
    if os.environ.get("EVALPEN_LOCK_JUDGE") == "1":
        return None  # always the server's EVALPEN_JUDGE
    return requested


@mcp.tool()
def calibrate_judge(path: str | None = None, labels: list[dict] | None = None) -> str:
    """Check how far an LLM judge can be trusted, by comparing it with human labels.

    Give either `labels` (preferred, works on a hosted server) or `path`.

    Args:
        labels: List of examples, each with a "human" label, a "judge" label,
            and optionally an "id". Example: [{"id": "case_1", "human": "pass", "judge": "fail"}]
        path: Path to a JSONL file with the same fields, one example per line.
            Only works when the server runs on the same machine as the file.

    Returns a Markdown report: raw agreement with a 95% confidence interval,
    Cohen's kappa, a reliable / not reliable verdict, and the disagreements
    to review by hand.
    """
    try:
        if labels:
            rows = []
            for i, row in enumerate(labels, start=1):
                if not isinstance(row, dict) or not {"human", "judge"} <= row.keys():
                    return f"Error: example {i} needs 'human' and 'judge' fields"
                rows.append({"id": row.get("id", f"item_{i}"), **row})
            return _calibrate_rows(rows).to_markdown()
        if path:
            return calibrate_judge_file(path).to_markdown()
        return "Error: give either labels or path"
    except (OSError, ValueError) as err:
        return f"Error: {err}"


@mcp.tool()
def check_faithfulness(answer: str, sources: list[str], judge: str | None = None) -> str:
    """Check whether every factual claim in an answer is supported by its sources.

    Use it on the output of a RAG system or any answer that should only state
    what given documents say. Claims are judged ONLY against the sources.

    Args:
        answer: The answer text to check.
        sources: The source documents, as text (one string per document).
            Read files or fetch records first and pass their content.
        judge: Judge model as "provider:model" (anthropic:..., openai:...,
            ollama:...). Defaults to the server's EVALPEN_JUDGE.

    Returns a Markdown report: the share of supported claims, and every
    contradicted or unverifiable claim with the reason and source evidence.
    """
    try:
        return _check_faithfulness(answer, sources, get_llm(_judge_spec(judge))).to_markdown()
    except (LLMError, ValueError) as err:
        return f"Error: {err}"


@mcp.tool()
def align_judge(
    examples: list[dict],
    rubric: str,
    labels: list[str],
    judge: str | None = None,
    target_kappa: float = DEFAULT_TARGET_KAPPA,
    max_rounds: int = 3,
) -> str:
    """Improve an LLM judge's rubric until its labels agree with a human's.

    Use it when someone has labeled examples by hand (ideally 20 to 50) and wants
    an LLM judge they can trust. Part of the examples is held out and never shown
    to the rewriting step; a new rubric is kept only if agreement (Cohen's kappa)
    on that holdout goes up.

    Args:
        examples: Labeled examples. Each has "output" (the text to judge), "human"
            (the human's label), and optionally "id", "input" and "context".
        rubric: The starting rubric: what the judge should check, in plain words.
        labels: The allowed labels, e.g. ["pass", "fail"]. Every human label must be one of them.
        judge: Judge model as "provider:model". Defaults to the server's EVALPEN_JUDGE.
        target_kappa: Stop once the holdout kappa reaches this value (default 0.7).
        max_rounds: Maximum number of rewrite rounds (default 3).

    Returns a Markdown report: kappa before and after, each round, the remaining
    disagreements, and the best rubric. Save that rubric to reuse the judge.
    """
    try:
        llm = get_llm(_judge_spec(judge))
        return _align_judge(
            examples, rubric, labels, llm, target_kappa=target_kappa, max_rounds=max_rounds
        ).to_markdown()
    except (LLMError, ValueError) as err:
        return f"Error: {err}"


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(request):  # noqa: ARG001 - Starlette passes the request
    from starlette.responses import JSONResponse

    return JSONResponse({"status": "ok", "version": __version__})


class BearerAuth:
    """Tiny ASGI middleware: every request except /healthz needs the shared token."""

    def __init__(self, app, token: str):
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") in PUBLIC_PATHS:
            return await self.app(scope, receive, send)
        given = dict(scope.get("headers") or []).get(b"authorization", b"")
        if hmac.compare_digest(given, self.expected):
            return await self.app(scope, receive, send)
        body = json.dumps({"error": "unauthorized"}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def build_http_app(host: str = "127.0.0.1"):
    """The ASGI app for hosted mode, with auth and host checks applied."""
    from mcp.server.transport_security import TransportSecuritySettings

    allowed = [h.strip() for h in os.environ.get("EVALPEN_ALLOWED_HOSTS", "").split(",") if h.strip()]
    security = None
    if allowed:
        security = TransportSecuritySettings(
            allowed_hosts=allowed,
            allowed_origins=[f"https://{h}" for h in allowed] + [f"http://{h}" for h in allowed],
        )
    # Stateless: every request stands alone, so several copies can run
    # behind a load balancer with no shared session store.
    app = mcp.streamable_http_app(stateless_http=True, transport_security=security, host=host)
    token = os.environ.get("EVALPEN_AUTH_TOKEN")
    return BearerAuth(app, token) if token else app


def run(http: bool = False, host: str = "127.0.0.1", port: int = 8000) -> None:
    if not http:
        mcp.run()
        return

    token = os.environ.get("EVALPEN_AUTH_TOKEN")
    if not token and host not in LOCAL_HOSTS and os.environ.get("EVALPEN_ALLOW_NO_AUTH") != "1":
        print(
            "error: refusing to serve on a network address without authentication.\n"
            "Set EVALPEN_AUTH_TOKEN, or EVALPEN_ALLOW_NO_AUTH=1 if a gateway in front "
            "already authenticates users.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    import uvicorn

    print(f"EvalPen {__version__} MCP server on http://{host}:{port}/mcp", file=sys.stderr)
    uvicorn.run(build_http_app(host), host=host, port=port, log_level="info")
