"""Minimal LLM client layer. No SDK dependency: plain HTTPS via urllib.

A model is named "provider:model", for example:

    anthropic:<model-id>     uses ANTHROPIC_API_KEY
    openai:<model-id>        uses OPENAI_API_KEY (and OPENAI_BASE_URL if set,
                             for any OpenAI-compatible endpoint)
    ollama:<model-name>      local Ollama server, no key, free

Responses are cached on disk (~/.cache/evalpen) so re-running an eval
on the same inputs costs nothing. Set EVALPEN_NO_CACHE=1 to disable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEFAULT_MAX_TOKENS = 4096
RETRY_STATUSES = {429, 500, 502, 503, 529}


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    """Anything with a complete() method can act as a judge (handy for tests)."""

    name: str

    def complete(self, prompt: str, system: str | None = None) -> str: ...


@dataclass
class HTTPLLM:
    provider: str
    model: str
    api_key: str | None
    base_url: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout: float = 120.0
    retries: int = 2
    use_cache: bool = True

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def complete(self, prompt: str, system: str | None = None) -> str:
        key = _cache_key(self.name, system, prompt)
        if self.use_cache:
            cached = _cache_get(key)
            if cached is not None:
                return cached
        text = self._call(prompt, system)
        if self.use_cache:
            _cache_put(key, text)
        return text

    def _call(self, prompt: str, system: str | None) -> str:
        if self.provider == "anthropic":
            url = f"{self.base_url}/messages"
            headers = {
                "x-api-key": self.api_key or "",
                "anthropic-version": "2023-06-01",
            }
            body: dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                body["system"] = system
            data = self._post(url, headers, body)
            parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
            return "".join(parts)

        # OpenAI-compatible (OpenAI, Ollama, OpenRouter, vLLM...)
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        body = {"model": self.model, "messages": messages, "temperature": 0}
        data = self._post(url, headers, body)
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as err:
            raise LLMError(f"unexpected response from {self.name}: {data}") from err

    def _post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict:
        payload = json.dumps(body).encode("utf-8")
        all_headers = {"content-type": "application/json", **headers}
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=payload, headers=all_headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", errors="replace")[:500]
                if err.code in RETRY_STATUSES and attempt < self.retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise LLMError(f"{self.name} returned HTTP {err.code}: {detail}") from err
            except urllib.error.URLError as err:
                if attempt < self.retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise LLMError(f"could not reach {url}: {err.reason}") from err
        raise LLMError("unreachable")  # pragma: no cover


def get_llm(spec: str | None = None, use_cache: bool | None = None) -> HTTPLLM:
    """Build a client from "provider:model" (or the EVALPEN_JUDGE env var)."""
    spec = spec or os.environ.get("EVALPEN_JUDGE")
    if not spec:
        raise LLMError(
            "no judge model given. Pass --judge provider:model "
            "(e.g. anthropic:<model-id>, openai:<model-id>, ollama:<model>) "
            "or set EVALPEN_JUDGE."
        )
    provider, sep, model = spec.partition(":")
    provider = provider.lower().strip()
    if not sep or not model:
        raise LLMError(f"judge must look like provider:model, got {spec!r}")
    if use_cache is None:
        use_cache = os.environ.get("EVALPEN_NO_CACHE") != "1"

    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
    elif provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMError("OPENAI_API_KEY is not set")
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    elif provider == "ollama":
        key = None
        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    else:
        raise LLMError(f"unknown provider {provider!r}: use anthropic, openai or ollama")

    return HTTPLLM(provider, model, key, base.rstrip("/"), use_cache=use_cache)


def extract_json(text: str) -> Any:
    """Parse the first JSON object or array in a model reply.

    Models often wrap JSON in ```json fences or add a sentence around it.
    """
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    for chunk in candidates:
        chunk = chunk.strip()
        try:
            return json.loads(chunk)
        except json.JSONDecodeError:
            pass
        starts = [i for i in (chunk.find("{"), chunk.find("[")) if i != -1]
        if not starts:
            continue
        start = min(starts)
        decoder = json.JSONDecoder()
        try:
            value, _ = decoder.raw_decode(chunk[start:])
            return value
        except json.JSONDecodeError:
            continue
    raise LLMError(f"could not find JSON in model reply: {text[:300]!r}")


# --- disk cache -------------------------------------------------------------

def _cache_dir() -> Path:
    root = os.environ.get("EVALPEN_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "evalpen"
    )
    return Path(root)


def _cache_key(name: str, system: str | None, prompt: str) -> str:
    raw = json.dumps([name, system, prompt], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> str | None:
    path = _cache_dir() / f"{key}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["text"]
    except (OSError, ValueError, KeyError):
        return None


def _cache_put(key: str, text: str) -> None:
    try:
        d = _cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{key}.json").write_text(json.dumps({"text": text}), encoding="utf-8")
    except OSError:
        pass  # the cache is a convenience, never a failure
