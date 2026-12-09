"""Provider-agnostic LLM interface.

The platform only ever talks to `LLMProvider.complete`. Adapters exist for
Anthropic, OpenAI and an offline mock, so the same evaluation can run against
any vendor, and CI can run without API keys.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

# USD per million tokens (input, output). Override in run config under `pricing`.
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "mock-bot-1": (0.0, 0.0),
    "claude-haiku-5-5": (1.0, 5.0),
    "claude-sonnet-5-5": (3.0, 15.0),
}


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False

    def cost(self, pricing: dict[str, tuple[float, float]]) -> float:
        """New spend for this call. A cache hit costs nothing, so re-scoring a run shows ~$0."""
        if self.cached:
            return 0.0
        p_in, p_out = pricing.get(self.model, (0.0, 0.0))
        return (self.input_tokens * p_in + self.output_tokens * p_out) / 1_000_000


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 800,
        seed: Optional[int] = None,
    ) -> Completion: ...


class CachedProvider:
    """Wraps a provider with a content-addressed disk cache.

    Re-scoring an old run, or re-running a judge calibration, should not pay
    for the same call twice. The cache key includes the seed, so repeated runs
    (which use different seeds) still produce independent samples.
    """

    def __init__(self, inner: LLMProvider, cache_dir: Path):
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def complete(self, system, user, *, temperature=0.0, max_tokens=800, seed=None) -> Completion:
        key = hashlib.sha256(
            json.dumps([self.name, self.model, system, user, temperature, max_tokens, seed]).encode()
        ).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return Completion(**{**data, "cached": True})
        start = time.perf_counter()
        c = self.inner.complete(system, user, temperature=temperature, max_tokens=max_tokens, seed=seed)
        if not c.latency_ms:
            c.latency_ms = (time.perf_counter() - start) * 1000
        with self._lock:
            path.write_text(json.dumps(c.__dict__), encoding="utf-8")
        return c
