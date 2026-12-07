"""Thin wrapper around the Anthropic SDK for structured (Pydantic) outputs."""

from __future__ import annotations

import os
from typing import TypeVar

import anthropic
from pydantic import BaseModel

DEFAULT_MODEL = "claude-opus-5-5"
T = TypeVar("T", bound=BaseModel)


class RefusalError(RuntimeError):
    pass


def model_name() -> str:
    return os.environ.get("JOBCOPILOT_MODEL", DEFAULT_MODEL)


_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic:
    # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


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
    if response.stop_reason == "refusal":
        raise RefusalError("The model declined this request.")
    if response.parsed_output is None:
        raise RuntimeError(f"No structured output (stop_reason={response.stop_reason}).")
    return response.parsed_output
