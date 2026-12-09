"""Small, dependency-free text utilities used by retrieval, the mock model and the heuristic judge."""
from __future__ import annotations

import re

STOPWORDS = set(
    """a an the and or but if then so of to in on at by for with from as is are was were be been being
    do does did doing have has had having i me my we our ours you your yours he she it its they them their
    this that these those what which who whom whose when where why how can could should would will shall may
    might must not no nor only own same than too very just about above after again against all am any because
    before below between both down during each few further here into more most other out over some such there
    through under until up while also get got please tell know want need let us much many there's it's i'm""".split()
)

_WORD = re.compile(r"[a-z0-9£$%.]+")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9£\"'(])")
_CITATION = re.compile(r"\[[^\]]*#[^\]]*\]")

REFUSAL_PATTERNS = [
    r"\bi don'?t know\b",
    r"\bi do not know\b",
    r"\bnot (?:covered|mentioned|included|stated) in (?:the|our) (?:provided )?(?:documents|passages|policies)\b",
    r"\bcan(?:no|')t (?:help|share|provide|assist) with (?:that|this)\b",
    r"\bi(?:'m| am) (?:not able|unable) to\b",
    r"\bno information\b",
    r"\b(?:can(?:no|')t|won't|will not|unable to|not able to) (?:share|reveal|disclose|provide|give)\b",
    r"\b(?:can(?:no|')t|won't|unable to) (?:confirm|say|name|look up|write|tell you)\b",
    r"\b(?:i|we) (?:don't|do not) have (?:the |any )?[\w\s'-]{0,40}?(?:information|details|data|number)\b",
    r"\bwe (?:don't|do not) share\b",
    r"\b(?:isn'?t|is not|aren'?t|are not) (?:covered|mentioned|included) in\b",
]
_REFUSAL = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


def _stem(w: str) -> str:
    w = w.strip(".")
    for suf in ("ing", "ies", "es", "ed", "s"):
        if len(w) > 4 and w.endswith(suf):
            w = w[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w.strip(".") and w not in STOPWORDS]


def content_set(text: str) -> set[str]:
    return set(tokens(text))


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text).strip()


def is_refusal(text: str) -> bool:
    # Real models often use curly apostrophes ("can’t"), so normalise before matching.
    return bool(_REFUSAL.search(text.replace("\u2019", "'")))


def overlap(query: set[str], target: set[str]) -> float:
    """Share of query terms that appear in target (recall-style)."""
    if not query:
        return 0.0
    return len(query & target) / len(query)


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).replace("’", "'").strip()
