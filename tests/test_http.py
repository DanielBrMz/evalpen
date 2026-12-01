"""Hosted (HTTP) mode: auth, health check, host checks."""

import pytest
from starlette.testclient import TestClient

from evalpen.mcp_server import build_http_app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("EVALPEN_AUTH_TOKEN", "s3cret")
    monkeypatch.delenv("EVALPEN_ALLOWED_HOSTS", raising=False)
    with TestClient(build_http_app("0.0.0.0")) as c:
        yield c


def test_healthz_is_public(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_mcp_requires_token(client):
    assert client.post("/mcp", json={}).status_code == 401
    bad = client.post("/mcp", json={}, headers={"Authorization": "Bearer wrong"})
    assert bad.status_code == 401


def test_mcp_accepts_token(client):
    r = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        headers={
            "Authorization": "Bearer s3cret",
            "Accept": "application/json, text/event-stream",
        },
    )
    assert r.status_code == 200


def test_allowed_hosts(monkeypatch):
    monkeypatch.setenv("EVALPEN_AUTH_TOKEN", "s3cret")
    monkeypatch.setenv("EVALPEN_ALLOWED_HOSTS", "evalpen.internal")
    with TestClient(build_http_app("0.0.0.0"), base_url="http://attacker.example") as c:
        r = c.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={
                "Authorization": "Bearer s3cret",
                "Accept": "application/json, text/event-stream",
            },
        )
        assert r.status_code in (400, 403, 421)
