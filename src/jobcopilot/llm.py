"""Thin wrapper around the Anthropic SDK for structured (Pydantic) outputs."""

from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, TypeVar

import anthropic
from pydantic import BaseModel

DEFAULT_MODEL = "claude-opus-5-5"
T = TypeVar("T", bound=BaseModel)


class RefusalError(RuntimeError):
    pass


def model_name() -> str:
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
        if self.model not in PRICES:
            return None
        pin, pout = PRICES[self.model]
        return (self.input_tokens * pin + self.output_tokens * pout) / 1e6


_client: anthropic.Anthropic | None = None
# Per-request overrides, so a web app can use a visitor's own key and track
# their usage without touching other sessions.
_client_override: contextvars.ContextVar[anthropic.Anthropic | None] = contextvars.ContextVar("client", default=None)
_usage_log: contextvars.ContextVar[list[Usage] | None] = contextvars.ContextVar("usage", default=None)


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
def session(api_key: str | None = None) -> Iterator[list[Usage]]:
    """Use `api_key` (if given) for calls in this block and collect their token usage."""
    log: list[Usage] = []
    t1 = _client_override.set(anthropic.Anthropic(api_key=api_key) if api_key else None)
    t2 = _usage_log.set(log)
    try:
        yield log
    finally:
        _client_override.reset(t1)
        _usage_log.reset(t2)


def parse(*, system: str, user: str, schema: type[T], effort: str = "medium") -> T:
    """One call that returns a validated instance of `schema`.

    Server-side fallbacks are on: if the main model declines, the API retries
    on a fallback model inside the same call instead of failing.
    """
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
