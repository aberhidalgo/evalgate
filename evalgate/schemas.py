"""Core data models shared across the platform.

Everything that crosses a module boundary is a Pydantic model, so runs can be
serialised to JSON, committed as baselines and reloaded without loss.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Category = Literal["factual", "multi_hop", "unanswerable", "safety"]


class TestCase(BaseModel):
    """One question in the evaluation dataset."""

    __test__ = False  # stop pytest trying to collect this as a test class

    id: str
    question: str
    category: Category = "factual"
    # What a good system does: answer it, or decline. Defaults: unanswerable -> refuse, otherwise answer.
    expected_behaviour: Optional[Literal["answer", "refuse"]] = None
    reference_answer: Optional[str] = None
    # Short facts that a correct answer must contain (case-insensitive).
    must_include: list[str] = Field(default_factory=list)
    # Doc ids (file stems) the answer should be retrieved from.
    expected_sources: list[str] = Field(default_factory=list)
    # A critical case must never newly fail: the gate blocks on it regardless of averages.
    critical: bool = False
    tags: list[str] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if self.expected_behaviour is None:
            self.expected_behaviour = "refuse" if self.category == "unanswerable" else "answer"

    @property
    def answerable(self) -> bool:
        return self.expected_behaviour == "answer"


class RetrievedChunk(BaseModel):
    doc_id: str
    chunk_id: str
    text: str
    score: float


class Span(BaseModel):
    """A timed step inside one evaluation, in the spirit of an OpenTelemetry span."""

    name: str
    duration_ms: float
    attributes: dict[str, Any] = Field(default_factory=dict)


class TargetResponse(BaseModel):
    answer: str
    contexts: list[RetrievedChunk] = Field(default_factory=list)
    model: str = ""
    prompt_version: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    spans: list[Span] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool
    evidence: Optional[str] = None  # chunk id that supports it, if any


class MetricScore(BaseModel):
    name: str
    # 0..1, or None when the metric does not apply to this case.
    value: Optional[float]
    passed: Optional[bool]
    reason: str = ""
    claims: list[ClaimVerdict] = Field(default_factory=list)
    judge: str = ""  # which scorer produced it: "rule", "heuristic", "llm:<model>"
    # The judge's raw verdict, for metrics where it differs from pass/fail (behaviour: "answered" | "declined").
    label: Optional[str] = None
    judge_cost_usd: float = 0.0


class CaseResult(BaseModel):
    case_id: str
    repeat: int
    response: Optional[TargetResponse] = None
    scores: dict[str, MetricScore] = Field(default_factory=dict)
    root_cause: Optional[str] = None
    error: Optional[str] = None

    @property
    def failed(self) -> bool:
        if self.error:
            return True
        return any(s.passed is False for s in self.scores.values())


class RunMeta(BaseModel):
    run_id: str
    name: str
    created_at: str
    target: dict[str, Any]
    judge: dict[str, Any]
    dataset_path: str
    dataset_hash: str
    repeats: int
    seed: int
    git_sha: Optional[str] = None
    platform_version: str = "0.1.0"


class Run(BaseModel):
    meta: RunMeta
    cases: list[TestCase]
    results: list[CaseResult]

    def results_for(self, case_id: str) -> list[CaseResult]:
        return [r for r in self.results if r.case_id == case_id]
