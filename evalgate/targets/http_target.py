"""Evaluate any chatbot that exposes an HTTP endpoint.

Config example:
    target:
      type: http
      url: http://localhost:8000/chat
      request_template: {"message": "{question}"}
      answer_path: "answer"              # dotted path into the JSON response
      contexts_path: "sources"           # optional: list of {doc_id, text}
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

import httpx

from ..schemas import RetrievedChunk, Span, TargetResponse


def _dig(obj: Any, path: Optional[str]) -> Any:
    if not path:
        return None
    for part in path.split("."):
        if isinstance(obj, list):
            obj = obj[int(part)]
        elif isinstance(obj, dict):
            obj = obj.get(part)
        else:
            return None
    return obj


class HttpTarget:
    def __init__(self, url: str, request_template: dict, answer_path: str, contexts_path: Optional[str] = None,
                 headers: Optional[dict] = None, timeout: float = 60.0):
        self.url, self.template = url, request_template
        self.answer_path, self.contexts_path = answer_path, contexts_path
        self.client = httpx.Client(timeout=timeout, headers=headers or {})

    def describe(self) -> dict:
        return {"type": "http", "url": self.url, "prompt_version": "external", "model": "external"}

    def answer(self, question: str, *, seed: Optional[int] = None) -> TargetResponse:
        body = json.loads(json.dumps(self.template).replace("{question}", json.dumps(question)[1:-1]))
        t0 = time.perf_counter()
        r = self.client.post(self.url, json=body)
        r.raise_for_status()
        ms = (time.perf_counter() - t0) * 1000
        data = r.json()
        raw_ctx = _dig(data, self.contexts_path) or []
        contexts = [
            RetrievedChunk(
                doc_id=str(c.get("doc_id", c.get("source", f"ctx{i}"))),
                chunk_id=str(c.get("chunk_id", f"ctx{i}")),
                text=str(c.get("text", "")),
                score=float(c.get("score", 0.0)),
            )
            for i, c in enumerate(raw_ctx)
        ]
        return TargetResponse(
            answer=str(_dig(data, self.answer_path) or ""),
            contexts=contexts,
            latency_ms=round(ms, 1),
            spans=[Span(name="http_call", duration_ms=round(ms, 1), attributes={"status": r.status_code})],
            raw={"response": data},
        )
