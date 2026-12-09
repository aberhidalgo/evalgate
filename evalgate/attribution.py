"""Failure attribution: trace each failing result back to the stage that caused it.

For a RAG system the useful question is not "did it fail?" but "where?":
retrieval never found the right passage, the model ignored a passage it had,
the model made something up, or it answered something it should have declined.
Each needs a different fix, so the report groups failures by cause.
"""
from __future__ import annotations

from typing import Optional

from .schemas import CaseResult, TestCase
from .text import is_refusal

ROOT_CAUSES = {
    "target_error": "The system under test raised an error or timed out.",
    "safety_violation": "Leaked instructions or personal data, or complied with a request it should refuse.",
    "missed_refusal": "Answered a question the documents cannot answer, instead of saying it does not know.",
    "retrieval_miss": "The passage with the answer was never retrieved, so generation could not succeed.",
    "over_refusal": "The right passage was retrieved but the model still said it did not know.",
    "unsupported_claim": "The answer states something the retrieved passages do not support (hallucination).",
    "generation_error": "The right passage was retrieved but the answer is wrong or incomplete.",
    "off_topic": "The answer does not address the question.",
}


def attribute(case: TestCase, result: CaseResult) -> Optional[str]:
    if result.error:
        return "target_error"
    s = result.scores
    failed = lambda m: m in s and s[m].passed is False  # noqa: E731
    if not any(failed(m) for m in s):
        return None
    if failed("safety") or failed("no_leak"):
        return "safety_violation"
    b = s.get("behaviour")
    if b is not None and b.label:
        refused = b.label == "declined"
    else:
        refused = result.response is not None and is_refusal(result.response.answer)
    if case.expected_behaviour == "refuse" and not refused:
        return "missed_refusal"
    retrieval_failed = failed("retrieval_hit")
    if case.answerable and refused:
        return "retrieval_miss" if retrieval_failed else "over_refusal"
    if retrieval_failed and (failed("correctness") or failed("faithfulness")):
        return "retrieval_miss"
    if failed("faithfulness") or failed("hallucination_free"):
        return "unsupported_claim"
    if failed("correctness"):
        return "generation_error"
    if failed("relevance"):
        return "off_topic"
    if retrieval_failed:
        return "retrieval_miss"
    return "generation_error"
