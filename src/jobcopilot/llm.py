"""Structured (Pydantic) LLM outputs from Claude or a free local model.

Backends
- claude (default): the Anthropic API. Needs ANTHROPIC_API_KEY or `ant auth login`.
- ollama: a model running on your own machine through Ollama (https://ollama.com).
  Free, no key, nothing leaves your computer. Set JOBCOPILOT_BACKEND=ollama and
  optionally OLLAMA_MODEL (default qwen3:8b) and OLLAMA_HOST.
"""

from __future__ import annotations

import contextvars
import json
import os
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, TypeVar

import anthropic
from pydantic import BaseModel

DEFAULT_MODEL = "claude-opus-5-5"
T = TypeVar("T", bound=BaseModel)


class RefusalError(RuntimeError):
    pass


DEFAULT_OLLAMA_MODEL = "qwen3:8b"
BACKENDS = ("claude", "ollama")


def backend() -> str:
    override = _backend_override.get()
    if override:
        return override
    return os.environ.get("JOBCOPILOT_BACKEND", "claude").strip().lower() or "claude"


def model_name() -> str:
    if backend() == "ollama":
        return os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    return os.environ.get("JOBCOPILOT_MODEL", DEFAULT_MODEL)


def ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    return host if "://" in host else f"http://{host}"


# USD per million tokens (input, output). Used only for the cost readout.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


@dataclass
class Usage:
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def cost_usd(self) -> float | None:
        if self.model.startswith("ollama/"):
            return 0.0
        if self.model not in PRICES:
            return None
        pin, pout = PRICES[self.model]
        return (self.input_tokens * pin + self.output_tokens * pout) / 1e6


_client: anthropic.Anthropic | None = None
# Per-request overrides, so a web app can use a visitor's own key and track
# their usage without touching other sessions.
_client_override: contextvars.ContextVar[anthropic.Anthropic | None] = contextvars.ContextVar("client", default=None)
_usage_log: contextvars.ContextVar[list[Usage] | None] = contextvars.ContextVar("usage", default=None)
_backend_override: contextvars.ContextVar[str | None] = contextvars.ContextVar("backend", default=None)


def client() -> anthropic.Anthropic:
    override = _client_override.get()
    if override is not None:
        return override
    # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


@contextmanager
def session(api_key: str | None = None, backend: str | None = None) -> Iterator[list[Usage]]:
    """Use `api_key` and/or `backend` (if given) for calls in this block and collect their token usage."""
    if backend is not None and backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")
    log: list[Usage] = []
    t1 = _client_override.set(anthropic.Anthropic(api_key=api_key) if api_key else None)
    t2 = _usage_log.set(log)
    t3 = _backend_override.set(backend)
    try:
        yield log
    finally:
        _client_override.reset(t1)
        _usage_log.reset(t2)
        _backend_override.reset(t3)


class BackendUnavailable(RuntimeError):
    pass


def ollama_available(timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"{ollama_host()}/api/tags", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _parse_ollama(*, system: str, user: str, schema: type[T]) -> T:
    """Ollama's /api/chat with `format` set to the JSON schema constrains decoding to that schema."""
    body = {
        "model": model_name(),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user + "\n\nAnswer with JSON that matches the schema."}],
        "format": schema.model_json_schema(),
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 16384},
    }
    req = urllib.request.Request(f"{ollama_host()}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=float(os.environ.get("OLLAMA_TIMEOUT", "600"))) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise BackendUnavailable(f"Ollama error {e.code}: {e.read().decode(errors='replace')[:300]}") from e
    except (urllib.error.URLError, OSError) as e:
        raise BackendUnavailable(f"Could not reach Ollama at {ollama_host()} ({e}). Is `ollama serve` running?") from e
    log = _usage_log.get()
    if log is not None:
        log.append(Usage(f"ollama/{model_name()}", data.get("prompt_eval_count", 0), data.get("eval_count", 0)))
    return schema.model_validate_json(data["message"]["content"])


def parse(*, system: str, user: str, schema: type[T], effort: str = "medium") -> T:
    """One call that returns a validated instance of `schema`.

    Server-side fallbacks are on: if the main model declines, the API retries
    on a fallback model inside the same call instead of failing.
    """
    if backend() == "ollama":
        return _parse_ollama(system=system, user=user, schema=schema)
    response = client().beta.messages.parse(
        model=model_name(),
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=schema,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    log = _usage_log.get()
    if log is not None:
        log.append(Usage(response.model, response.usage.input_tokens, response.usage.output_tokens))
    if response.stop_reason == "refusal":
        raise RefusalError("The model declined this request.")
    if response.parsed_output is None:
        raise RuntimeError(f"No structured output (stop_reason={response.stop_reason}).")
    return response.parsed_output
