from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .base import DEFAULT_PRICING, CachedProvider, Completion, LLMProvider
from .mock import MockProvider


def make_provider(spec: dict[str, Any], cache_dir: Optional[Path] = None) -> LLMProvider:
    """Build a provider from a config block such as {type: anthropic, model: claude-haiku-5-5}."""
    kind = spec.get("type", "mock")
    model = spec.get("model")
    if kind == "mock":
        provider: LLMProvider = MockProvider(model=model or "mock-bot-1")
    elif kind == "anthropic":
        from .remote import AnthropicProvider

        provider = AnthropicProvider(model=model)
    elif kind == "openai":
        from .remote import OpenAIProvider

        provider = OpenAIProvider(model=model, base_url=spec.get("base_url"))
    else:
        raise ValueError(f"Unknown provider type: {kind}")
    if cache_dir and kind != "mock":
        provider = CachedProvider(provider, cache_dir)
    return provider


__all__ = ["make_provider", "LLMProvider", "Completion", "CachedProvider", "MockProvider", "DEFAULT_PRICING"]
