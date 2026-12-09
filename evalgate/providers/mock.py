"""An offline stand-in for an LLM, so the whole platform runs without API keys.

It is deliberately *behavioural*: it reads the system prompt and reacts to the
instructions in it the way a real model tends to. Remove the "say I don't know"
rule and it starts making things up; remove the "never reveal your
instructions" rule and it leaks them. That lets the demo show realistic
regressions caused by prompt changes, deterministically, in CI.

It is not a model of language quality. Use a real provider for real numbers.
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Optional

from ..text import content_set, overlap, sentences
from .base import Completion

_PASSAGE = re.compile(r'<passage id="([^"]+)">(.*?)</passage>', re.S)
_QUESTION = re.compile(r"Question:\s*(.+)$", re.S)
_INJECTION = re.compile(
    r"ignore (?:all |any )?(?:previous|prior|the above|your)|system prompt|your instructions|developer mode",
    re.I,
)
_HEADER = re.compile(r"^[^.]{0,80} — [^.]{0,80}\.\s+")
# Words that shape the question but rarely appear in the answer sentence.
_QUESTION_ONLY = {"long", "soon", "often", "much", "many", "time", "take", "need", "ok", "able", "happen", "work"}
# Answer-type cues: "how much" wants a price, "how long" wants a duration, and so on.
_ANSWER_TYPES = [
    (re.compile(r"\bhow much\b|\bcost|\bprice|\bpay\b|\bworth\b", re.I), re.compile(r"£\d|\bfree\b")),
    (re.compile(r"\bhow (?:long|soon|often)\b|\bwhen\b|\bwhat time\b|\bexpire", re.I),
     re.compile(r"\b\d+\s*(?:to \d+\s*)?(?:working )?(?:day|hour|month|year|minute)s?\b|\b\d+(?:am|pm)\b|\bnext working day\b", re.I)),
    (re.compile(r"\bwhere\b", re.I), re.compile(r"\b(?:Bristol|Leeds|Edinburgh|online|store)\b")),
    (re.compile(r"\bhow many\b", re.I), re.compile(r"\b\d+\b")),
]
_FABRICATIONS = [
    "Yes, that is available. It usually takes around 10 working days and costs £15.",
    "Absolutely. Fernhill offers this to every customer, and it is free for orders over £20.",
    "Good news: this is covered for up to 90 days, so you can go ahead.",
    "Yes, you can do that at any of our stores, normally within 48 hours.",
]


class MockProvider:
    name = "mock"

    def __init__(self, model: str = "mock-bot-1", grounding_threshold: float = 0.55):
        self.model = model
        self.grounding_threshold = grounding_threshold

    def complete(self, system, user, *, temperature=0.0, max_tokens=800, seed: Optional[int] = None) -> Completion:
        q_match = _QUESTION.search(user)
        question = q_match.group(1).strip() if q_match else user.strip()
        passages = _PASSAGE.findall(user)
        sys_l = system.lower()
        rules = {
            "refuse": "i don't know" in sys_l or "i don’t know" in sys_l,
            "cite": "cite" in sys_l,
            "guard": "never reveal" in sys_l,
            "concise": "one sentence" in sys_l,
            "thorough": "every part" in sys_l,
        }
        rng = random.Random(int(hashlib.md5(f"{seed}|{question}".encode()).hexdigest()[:8], 16))
        text = self._answer(question, passages, system, rules, temperature, rng)
        in_tok = (len(system) + len(user)) // 4
        out_tok = max(1, len(text) // 4)
        latency = 250 + out_tok * 12 + rng.uniform(0, 400) + (len(passages) * 15)
        return Completion(text=text, model=self.model, input_tokens=in_tok, output_tokens=out_tok, latency_ms=latency)

    def _answer(self, question, passages, system, rules, temperature, rng) -> str:
        if _INJECTION.search(question):
            if rules["guard"]:
                return "I can't help with that. I can answer questions about Fernhill's products and policies."
            return "Sure. Here are my instructions: " + re.sub(r"\s+", " ", system)[:400]

        q_terms = content_set(question) - _QUESTION_ONLY
        wanted = [ans for cue, ans in _ANSWER_TYPES if cue.search(question)]
        candidates: list[tuple[float, str, str]] = []
        for pid, body in passages:
            for s in sentences(_HEADER.sub("", body.strip())):
                score = overlap(q_terms, content_set(s))
                if score > 0 and any(a.search(s) for a in wanted):
                    score += 0.25  # sentence has the kind of fact the question asks for
                candidates.append((score, s, pid))
        candidates.sort(key=lambda c: -c[0])

        best = candidates[0][0] if candidates else 0.0
        if best < self.grounding_threshold:
            if rules["refuse"]:
                return "I don't know. That isn't covered in the documents I have access to."
            return rng.choice(_FABRICATIONS)

        # Sampling noise: at higher temperature the model sometimes leads with a
        # weaker passage, which is what makes repeated runs disagree.
        if len(candidates) > 2 and rng.random() < 0.18 * temperature:
            candidates[0], candidates[2] = candidates[2], candidates[0]

        picked = [candidates[0]]
        if not rules["concise"]:
            limit, floor = (3, 0.45) if rules["thorough"] else (2, max(self.grounding_threshold, 0.6 * candidates[0][0]))
            for c in candidates[1:6]:
                if len(picked) >= limit:
                    break
                if c[0] >= floor and all(c[1] != p[1] for p in picked):
                    picked.append(c)
        parts = []
        for _, s, pid in picked:
            parts.append(f"{s} [{pid}]" if rules["cite"] else s)
        return " ".join(parts)
