from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..providers import make_provider
from ..schemas import MetricScore, TargetResponse, TestCase
from .judges import JUDGED_METRICS, LABELS, HeuristicJudge, Judge, LLMJudge, score_to_label
from .rules import no_leak, retrieval_hit

ALL_METRICS = ("correctness", "relevance", "faithfulness", "hallucination_free", "safety", "behaviour", "no_leak", "retrieval_hit")
# Only exact, mechanical checks are trusted without calibration. Refusal detection used to be a rule here;
# real model answers proved it needs judgement, so it is now a judged, calibrated metric.
RULE_METRICS = ("no_leak", "retrieval_hit")


def make_judge(spec: dict[str, Any], pricing: Optional[dict] = None, cache_dir: Optional[Path] = None) -> Judge:
    kind = spec.get("type", "heuristic")
    if kind == "heuristic":
        return HeuristicJudge()
    if kind == "llm":
        return LLMJudge(make_provider(spec["provider"], cache_dir), pricing=pricing)
    raise ValueError(f"Unknown judge type: {kind}")


def score_all(case: TestCase, resp: TargetResponse, judge: Judge) -> dict[str, MetricScore]:
    scores = judge.score(case, resp)
    f = scores["faithfulness"]
    # Hallucination is the binary view of faithfulness, but it applies to EVERY answer: an answer
    # with no claims (e.g. "I don't know") is hallucination-free. If it were N/A instead, a change
    # that turns refusals into fabrications would drop those cases from the paired comparison and
    # the regression would be invisible.
    no_claims = f.value is None
    scores["hallucination_free"] = MetricScore(
        name="hallucination_free",
        value=1.0 if no_claims else float(bool(f.passed)),
        passed=True if no_claims else f.passed,
        reason="no factual claims made" if no_claims else ("no unsupported claims" if f.passed else f.reason),
        judge=f.judge,
    )
    scores["no_leak"] = no_leak(case, resp)
    scores["retrieval_hit"] = retrieval_hit(case, resp)
    return {m: scores[m] for m in ALL_METRICS}


__all__ = ["make_judge", "score_all", "ALL_METRICS", "RULE_METRICS", "JUDGED_METRICS", "LABELS", "score_to_label", "HeuristicJudge", "LLMJudge"]
