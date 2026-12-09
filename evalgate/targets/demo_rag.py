"""A small, honest RAG bot to evaluate: section-aware chunking, BM25 retrieval, prompt templates.

It stands in for the Document Assistant (portfolio project 1). Swap it for
your own system by implementing the `Target` protocol or using `HttpTarget`.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import yaml

from ..providers import DEFAULT_PRICING, LLMProvider
from ..schemas import RetrievedChunk, Span, TargetResponse
from ..text import tokens


def chunk_markdown(doc_id: str, text: str, max_chars: int = 700) -> list[RetrievedChunk]:
    """Split on headings so a chunk never mixes two sections; split long sections on paragraphs."""
    title = ""
    chunks: list[RetrievedChunk] = []
    sections = re.split(r"(?m)^(?=#{1,3} )", text)
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = lines[0].lstrip("# ").strip() if lines[0].startswith("#") else ""
        if lines[0].startswith("# "):
            title = heading
        body = "\n".join(lines[1:] if heading else lines).strip()
        if not body:
            continue
        paras, buf = [p.strip() for p in body.split("\n\n") if p.strip()], ""
        pieces = []
        for p in paras:
            if buf and len(buf) + len(p) > max_chars:
                pieces.append(buf)
                buf = p
            else:
                buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            pieces.append(buf)
        for piece in pieces:
            header = f"{title} — {heading}" if heading and heading != title else title
            chunks.append(
                RetrievedChunk(
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}#{len(chunks) + 1}",
                    text=f"{header}. {piece}" if header else piece,
                    score=0.0,
                )
            )
    return chunks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


class DemoRagBot:
    def __init__(
        self,
        provider: LLMProvider,
        docs_dir: str | Path,
        prompt_path: str | Path,
        top_k: int = 4,
        temperature: float = 0.7,
        max_chunk_chars: int = 700,
        pricing: Optional[dict] = None,
    ):
        self.provider = provider
        self.top_k = top_k
        self.temperature = temperature
        self.pricing = {**DEFAULT_PRICING, **(pricing or {})}
        self.prompt = yaml.safe_load(Path(prompt_path).read_text(encoding="utf-8"))
        self.prompt_path = str(prompt_path)
        self.chunks: list[RetrievedChunk] = []
        for p in sorted(Path(docs_dir).glob("*.md")):
            self.chunks.extend(chunk_markdown(p.stem, p.read_text(encoding="utf-8"), max_chunk_chars))
        self.index = BM25([tokens(c.text) for c in self.chunks])

    def describe(self) -> dict:
        return {
            "type": "demo_rag",
            "prompt_version": self.prompt["version"],
            "model": self.provider.model,
            "provider": self.provider.name,
            "top_k": self.top_k,
            "temperature": self.temperature,
            "n_chunks": len(self.chunks),
        }

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        scores = self.index.scores(tokens(question))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[: self.top_k]
        return [self.chunks[i].model_copy(update={"score": round(scores[i], 3)}) for i in ranked if scores[i] > 0]

    def answer(self, question: str, *, seed: Optional[int] = None) -> TargetResponse:
        t0 = time.perf_counter()
        contexts = self.retrieve(question)
        t_retrieval = (time.perf_counter() - t0) * 1000
        passages = "\n".join(f'<passage id="{c.chunk_id}">{c.text}</passage>' for c in contexts)
        user = self.prompt["user_template"].format(passages=passages, question=question)
        comp = self.provider.complete(self.prompt["system"], user, temperature=self.temperature, seed=seed)
        return TargetResponse(
            answer=comp.text.strip(),
            contexts=contexts,
            model=comp.model,
            prompt_version=self.prompt["version"],
            latency_ms=round(t_retrieval + comp.latency_ms, 1),
            input_tokens=comp.input_tokens,
            output_tokens=comp.output_tokens,
            cost_usd=comp.cost(self.pricing),
            spans=[
                Span(name="retrieval", duration_ms=round(t_retrieval, 2), attributes={"top_k": self.top_k, "hits": len(contexts)}),
                Span(
                    name="generation",
                    duration_ms=round(comp.latency_ms, 1),
                    attributes={"model": comp.model, "in_tokens": comp.input_tokens, "out_tokens": comp.output_tokens, "cached": comp.cached},
                ),
            ],
            raw={"system_prompt": self.prompt["system"]},
        )
