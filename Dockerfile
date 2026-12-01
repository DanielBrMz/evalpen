# EvalPen hosted MCP server.
#
# Build:  docker build -t evalpen .
# Run:    docker run -p 8000:8000 \
#           -e EVALPEN_AUTH_TOKEN=change-me \
#           -e EVALPEN_JUDGE=openai:<model> \
#           -e OPENAI_BASE_URL=https://llm-gateway.internal/v1 \
#           -e OPENAI_API_KEY=... \
#           evalpen
# MCP endpoint: http://<host>:8000/mcp    Health check: GET /healthz

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EVALPEN_CACHE_DIR=/data/cache

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

# Run as an unprivileged user, never as root.
RUN useradd --create-home --uid 10001 evalpen \
    && mkdir -p /data/cache \
    && chown -R evalpen /data
USER evalpen

# Optional: mount a volume on /data to keep the LLM reply cache across restarts.
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"

CMD ["evalpen", "mcp", "--http", "--host", "0.0.0.0", "--port", "8000"]
