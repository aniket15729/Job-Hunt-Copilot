"""Structured (Pydantic) LLM outputs from Claude or Google Gemini.

Backends
- claude (default): the Anthropic API. Needs ANTHROPIC_API_KEY or `ant auth login`.
- gemini: the Gemini API, whose free tier costs nothing. Needs GEMINI_API_KEY (a key
  from https://aistudio.google.com/apikey). Set JOBCOPILOT_BACKEND=gemini to use it
  from the CLI; GEMINI_MODEL picks the model (default gemini-3.8-flash).
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import time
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


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
BACKENDS = ("claude", "gemini")


def backend() -> str:
    override = _backend_override.get()
    if override:
        return override
    return os.environ.get("JOBCOPILOT_BACKEND", "claude").strip().lower() or "claude"


def model_name() -> str:
    if backend() == "gemini":
        return os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return os.environ.get("JOBCOPILOT_MODEL", DEFAULT_MODEL)


# USD per million tokens (input, output). Used only for the cost readout.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


@dataclass
class Usage:
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def cost_usd(self) -> float | None:
        if self.model.startswith("gemini"):
            return 0.0  # free tier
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
_gemini_key: contextvars.ContextVar[str | None] = contextvars.ContextVar("gemini_key", default=None)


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
def session(api_key: str | None = None, backend: str | None = None,
            gemini_key: str | None = None) -> Iterator[list[Usage]]:
    """Use the given backend and keys (if any) for calls in this block and collect their token usage."""
    if backend is not None and backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")
    log: list[Usage] = []
    t1 = _client_override.set(anthropic.Anthropic(api_key=api_key) if api_key else None)
    t2 = _usage_log.set(log)
    t3 = _backend_override.set(backend)
    t4 = _gemini_key.set(gemini_key)
    try:
        yield log
    finally:
        _client_override.reset(t1)
        _usage_log.reset(t2)
        _backend_override.reset(t3)
        _gemini_key.reset(t4)


# ---------- Gemini ----------

class BackendError(RuntimeError):
    """A non-Claude backend failed: bad key, bad request or network error."""


class RateLimited(BackendError):
    """The free quota is used up for now (HTTP 429)."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


def gemini_key() -> str | None:
    return _gemini_key.get() or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def inline_refs(schema: dict) -> dict:
    """Pydantic puts nested models under $defs and points at them with $ref; Gemini wants them inline."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                target = walk(defs[node["$ref"].rsplit("/", 1)[-1]])
                return {**target, **{k: walk(v) for k, v in node.items() if k != "$ref"}}
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def _retry_delay(body: str) -> float | None:
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', body)
    return float(m.group(1)) if m else None


# Gemini 3 thinks at "high" by default, which can take minutes on a long prompt.
# The app's effort levels map to lighter levels so a request finishes in seconds.
GEMINI_THINKING = {"low": "low", "medium": "low", "high": "medium"}
DEFAULT_GEMINI_FALLBACK = "gemini-3.5-flash-lite"


def _gemini_body(system: str, user: str, schema: type[BaseModel], model: str, effort: str) -> dict:
    config: dict = {"responseMimeType": "application/json",
                    "responseJsonSchema": inline_refs(schema.model_json_schema())}
    if model.startswith("gemini-3"):
        level = os.environ.get("GEMINI_THINKING") or GEMINI_THINKING.get(effort, "low")
        config["thinkingConfig"] = {"thinkingLevel": level}
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": config,
    }


def _post_gemini(body: dict, model: str, key: str, timeout: float, max_wait: float) -> dict:
    req = urllib.request.Request(GEMINI_URL.format(model=model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            if e.code == 429:
                wait = _retry_delay(text)
                # Short waits are retried in place; longer ones surface so the app can fall back.
                if attempt < 3 and wait is not None and wait <= max_wait:
                    time.sleep(wait + 0.5)
                    continue
                raise RateLimited("The free Gemini quota is used up for now.", wait) from e
            if e.code in (400, 401, 403) and "API key" in text:
                raise BackendError("The Gemini API key was rejected. Check GEMINI_API_KEY.") from e
            if e.code in (500, 502, 503, 504) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise BackendError(f"Gemini error {e.code} from {model}: {text[:300]}") from e
        except TimeoutError as e:  # the socket read timed out: the model is slow, not unreachable
            raise _Slow(f"{model} took longer than {timeout:.0f}s") from e
        except (urllib.error.URLError, OSError) as e:
            if isinstance(getattr(e, "reason", None), TimeoutError):
                raise _Slow(f"{model} took longer than {timeout:.0f}s") from e
            raise BackendError(f"Could not reach the Gemini API ({e}).") from e
    raise BackendError(f"Gemini kept failing on {model}.")


class _Slow(BackendError):
    pass


def _parse_gemini(*, system: str, user: str, schema: type[T], effort: str = "medium") -> T:
    key = gemini_key()
    if not key:
        raise BackendError("No Gemini API key. Set GEMINI_API_KEY (get one free at https://aistudio.google.com/apikey).")
    timeout = float(os.environ.get("GEMINI_TIMEOUT", "90"))
    max_wait = float(os.environ.get("GEMINI_MAX_RETRY_WAIT", "8"))
    primary = model_name()
    fallback = os.environ.get("GEMINI_FALLBACK_MODEL", DEFAULT_GEMINI_FALLBACK)
    models = [primary] + ([fallback] if fallback and fallback != primary else [])
    errors: list[str] = []
    data = None
    for model in models:
        # A slow model or a full quota on one model moves on to the lighter fallback model.
        try:
            data = _post_gemini(_gemini_body(system, user, schema, model, effort), model, key, timeout, max_wait)
            used = model
            break
        except (_Slow, RateLimited) as e:
            errors.append(str(e))
            last = e
    if data is None:
        if isinstance(last, RateLimited):
            raise last
        raise BackendError("Gemini did not answer in time (" + "; ".join(errors) + "). Please try again.")

    meta = data.get("usageMetadata", {})
    log = _usage_log.get()
    if log is not None:
        log.append(Usage(used, meta.get("promptTokenCount", 0),
                         meta.get("candidatesTokenCount", 0) + meta.get("thoughtsTokenCount", 0)))
    candidates = data.get("candidates") or []
    if not candidates:
        reason = data.get("promptFeedback", {}).get("blockReason", "no candidates")
        raise RefusalError(f"Gemini returned no answer ({reason}).")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text:
        raise RefusalError(f"Gemini returned no text (finishReason={candidates[0].get('finishReason')}).")
    return schema.model_validate_json(text)


def parse(*, system: str, user: str, schema: type[T], effort: str = "medium") -> T:
    """One call that returns a validated instance of `schema`.

    Server-side fallbacks are on: if the main model declines, the API retries
    on a fallback model inside the same call instead of failing.
    """
    if backend() == "gemini":
        return _parse_gemini(system=system, user=user, schema=schema, effort=effort)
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
