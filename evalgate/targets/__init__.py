from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..providers import make_provider
from .base import Target
from .demo_rag import DemoRagBot
from .http_target import HttpTarget


def make_target(spec: dict[str, Any], pricing: Optional[dict] = None, cache_dir: Optional[Path] = None) -> Target:
    kind = spec.get("type")
    if kind == "demo_rag":
        provider = make_provider(spec.get("provider", {"type": "mock"}), cache_dir)
        return DemoRagBot(
            provider=provider,
            docs_dir=spec["docs_dir"],
            prompt_path=spec["prompt"],
            top_k=spec.get("top_k", 4),
            temperature=spec.get("temperature", 0.7),
            max_chunk_chars=spec.get("max_chunk_chars", 700),
            pricing=pricing,
        )
    if kind == "http":
        return HttpTarget(
            url=spec["url"],
            request_template=spec.get("request_template", {"message": "{question}"}),
            answer_path=spec.get("answer_path", "answer"),
            contexts_path=spec.get("contexts_path"),
            headers=spec.get("headers"),
        )
    raise ValueError(f"Unknown target type: {kind}")


__all__ = ["make_target", "Target", "DemoRagBot", "HttpTarget"]
