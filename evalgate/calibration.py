"""Judge calibration: measure an automated judge against human labels before trusting it.

An LLM judge is itself a model with its own errors. Before its scores can
block a release, we check how often it agrees with a person on the same
answers, per metric, using Cohen's kappa (agreement corrected for chance).
With small label sets kappa is noisy, so we also report a bootstrap CI.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .metrics import JUDGED_METRICS, LABELS, score_to_label
from .metrics.judges import Judge
from .schemas import RetrievedChunk, TargetResponse, TestCase


def cohen_kappa(a: list[str], b: list[str]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("label lists must be non-empty and equal length")
    cats = sorted(set(a) | set(b))
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    p_e = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1 - p_e)


def kappa_ci(a: list[str], b: list[str], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(a)
    ks = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ks.append(cohen_kappa([a[i] for i in idx], [b[i] for i in idx]))
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


@dataclass
class MetricAgreement:
    metric: str
    n: int
    accuracy: float
    kappa: float
    kappa_ci: tuple[float, float]
    status: str  # trusted | caution | untrusted
    confusion: dict[str, dict[str, int]]  # human -> judge -> count
    disagreements: list[dict] = field(default_factory=list)


@dataclass
class CalibrationResult:
    judge: str
    labels_path: str
    n_items: int
    min_kappa: float
    metrics: dict[str, MetricAgreement]
    trust_on: str = "point"

    def trusted(self, metric: str) -> bool:
        m = self.metrics.get(metric)
        return bool(m and m.status == "trusted")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationResult":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["metrics"] = {k: MetricAgreement(**{**v, "kappa_ci": tuple(v["kappa_ci"])}) for k, v in d["metrics"].items()}
        return cls(**d)


def load_label_items(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def item_to_objects(item: dict) -> tuple[TestCase, TargetResponse]:
    case = TestCase(**item["case"])
    resp = TargetResponse(answer=item["answer"], contexts=[RetrievedChunk(**c) for c in item.get("contexts", [])])
    return case, resp


def calibrate(labels_path: str | Path, judge: Judge, min_kappa: float = 0.6, min_items: int = 20,
              trust_on: str = "point") -> CalibrationResult:
    """trust_on="point" trusts a judge whose kappa estimate clears min_kappa;
    trust_on="lower_bound" demands the bottom of the 95% CI clears it (stricter; needs more labels)."""
    items = [i for i in load_label_items(labels_path) if i.get("labels")]
    human: dict[str, list[str]] = {m: [] for m in JUDGED_METRICS}
    machine: dict[str, list[str]] = {m: [] for m in JUDGED_METRICS}
    rows: dict[str, list[dict]] = {m: [] for m in JUDGED_METRICS}
    for item in items:
        case, resp = item_to_objects(item)
        scores = judge.score(case, resp)
        for m in JUDGED_METRICS:
            h = item["labels"].get(m)
            j = score_to_label(m, scores[m])
            if h is None or j is None:
                continue
            human[m].append(h)
            machine[m].append(j)
            rows[m].append({"id": item["id"], "question": case.question, "answer": resp.answer, "human": h, "judge": j, "judge_reason": scores[m].reason})

    out = {}
    for m in JUDGED_METRICS:
        h, j = human[m], machine[m]
        if not h:
            continue
        k = cohen_kappa(h, j)
        lo, hi = kappa_ci(h, j)
        if len(h) < min_items:
            status = "untrusted"
        elif (lo if trust_on == "lower_bound" else k) >= min_kappa:
            status = "trusted"
        elif k >= min_kappa - 0.2:
            status = "caution"
        else:
            status = "untrusted"
        cats = LABELS[m]
        conf = {a: {b: sum(1 for x, y in zip(h, j) if x == a and y == b) for b in cats} for a in cats}
        out[m] = MetricAgreement(
            metric=m, n=len(h), accuracy=sum(x == y for x, y in zip(h, j)) / len(h), kappa=k, kappa_ci=(lo, hi),
            status=status, confusion=conf, disagreements=[r for r in rows[m] if r["human"] != r["judge"]],
        )
    return CalibrationResult(judge=judge.name, labels_path=str(labels_path), n_items=len(items), min_kappa=min_kappa, metrics=out, trust_on=trust_on)


def sample_for_labelling(run, n: int = 40, seed: int = 0, repeat: int = 0) -> list[dict]:
    """Pick answers from a run for a person to label: one per question, about half failures where possible.

    `repeat` chooses which of each question's repeated answers to take. Labelling repeat 0 and then
    repeat 1 gives a held-out set: same questions, different answers the judge was not tuned on.
    """
    rng = np.random.default_rng(seed)
    first = {}
    for r in run.results:
        if r.response and r.repeat == repeat and r.case_id not in first:
            first[r.case_id] = r
    cases = {c.id: c for c in run.cases}
    fails = [r for r in first.values() if r.root_cause]
    passes = [r for r in first.values() if not r.root_cause]
    rng.shuffle(fails)
    rng.shuffle(passes)
    picked = (fails[: n // 2] + passes)[:n]
    if len(picked) < n:
        picked += fails[n // 2 : n // 2 + n - len(picked)]
    items = []
    for r in picked:
        items.append({
            "id": f"{run.meta.name}:{r.case_id}:{r.repeat}",
            "case": cases[r.case_id].model_dump(),
            "answer": r.response.answer,
            "contexts": [c.model_dump() for c in r.response.contexts],
            "labels": {},
            "labeller": None,
        })
    return items
