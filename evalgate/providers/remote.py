"""Adapters for hosted LLM APIs. SDKs are imported lazily so they stay optional."""
from __future__ import annotations

import os
import time
from typing import Optional

from .base import Completion


class _Retrying:
    max_retries = 4

    def _with_retries(self, fn):
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:  # SDK-specific errors vary; retry rate limits and 5xx
                status = getattr(exc, "status_code", None)
                retryable = status in (408, 409, 429, 500, 502, 503, 529) or exc.__class__.__name__ in (
                    "APIConnectionError",
                    "APITimeoutError",
                )
                if not retryable or attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2


class AnthropicProvider(_Retrying):
    name = "anthropic"

    def __init__(self, model: str, client=None):
        self.model = model
        if client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("pip install 'evalgate[anthropic]' to use the Anthropic provider") from e
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            client = anthropic.Anthropic()
        self.client = client

    def complete(self, system, user, *, temperature=0.0, max_tokens=800, seed: Optional[int] = None) -> Completion:
        # The Claude API (version 2026-10-21) and Python SDK 1.0+ no longer accept temperature, top_p or top_k,
        # so `temperature` is ignored here. Anthropic has no seed either: repeats vary through default sampling,
        # and the judge is not perfectly deterministic, which is one more reason to calibrate it.
        start = time.perf_counter()
        resp = self._with_retries(
            lambda: self.client.messages.create(
                model=self.model,
                system=system,
                messages=[{"role": "user", "content": user}],
                max_tokens=max_tokens,
            )
        )
        text = "".join(getattr(b, "text", "") for b in resp.content)
        return Completion(
            text=text,
            model=self.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=(time.perf_counter() - start) * 1000,
        )


class OpenAIProvider(_Retrying):
    name = "openai"

    def __init__(self, model: str, client=None, base_url: Optional[str] = None):
        self.model = model
        if client is None:
            try:
                import openai
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("pip install 'evalgate[openai]' to use the OpenAI provider") from e
            client = openai.OpenAI(base_url=base_url) if base_url else openai.OpenAI()
        self.client = client

    def complete(self, system, user, *, temperature=0.0, max_tokens=800, seed: Optional[int] = None) -> Completion:
        start = time.perf_counter()
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if seed is not None:
            kwargs["seed"] = seed
        resp = self._with_retries(lambda: self.client.chat.completions.create(**kwargs))
        return Completion(
            text=resp.choices[0].message.content or "",
            model=self.model,
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
