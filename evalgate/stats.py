"""Statistics that treat an eval score as a noisy measurement, not a single number.

- Each case is run several times; a case's score is the mean over its repeats.
- The run score is the mean over cases, with a 95% bootstrap confidence interval (resampling cases).
- Run-to-run spread is the standard deviation of whole-run scores across repeats.
- Comparisons are paired by case, so the noise from which questions happen to be easy cancels out.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .metrics import ALL_METRICS
from .schemas import Run


@dataclass
class MetricSummary:
    metric: str
    mean: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    n_cases: int
    run_std: Optional[float]  # std of whole-run means across repeats
    per_repeat: list[float] = field(default_factory=list)


@dataclass
class Comparison:
    metric: str
    base_mean: Optional[float]
    cand_mean: Optional[float]
    diff: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    p_regression: Optional[float]  # one-sided bootstrap p-value for 'candidate is worse'
    n_paired: int
    n_base: int = 0
    n_cand: int = 0


def case_values(run: Run, metric: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in run.results:
        s = r.scores.get(metric)
        if s is not None and s.value is not None:
            out.setdefault(r.case_id, []).append(s.value)
    return out


def _bootstrap_mean_ci(x: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(run: Run, n_boot: int = 2000, seed: int = 0) -> dict[str, MetricSummary]:
    rng = np.random.default_rng(seed)
    out = {}
    for m in ALL_METRICS:
        cv = case_values(run, m)
        if not cv:
            out[m] = MetricSummary(m, None, None, None, 0, None)
            continue
        x = np.array([np.mean(v) for v in cv.values()])
        lo, hi = _bootstrap_mean_ci(x, n_boot, rng)
        per_repeat = []
        for rep in range(run.meta.repeats):
            vals = [r.scores[m].value for r in run.results if r.repeat == rep and m in r.scores and r.scores[m].value is not None]
            if vals:
                per_repeat.append(float(np.mean(vals)))
        run_std = float(np.std(per_repeat, ddof=1)) if len(per_repeat) > 1 else None
        out[m] = MetricSummary(m, float(x.mean()), lo, hi, len(x), run_std, per_repeat)
    return out


def compare(base: Run, cand: Run, n_boot: int = 4000, seed: int = 0) -> dict[str, Comparison]:
    rng = np.random.default_rng(seed)
    out = {}
    for m in ALL_METRICS:
        b, c = case_values(base, m), case_values(cand, m)
        common = sorted(set(b) & set(c))
        bm = float(np.mean([np.mean(v) for v in b.values()])) if b else None
        cm = float(np.mean([np.mean(v) for v in c.values()])) if c else None
        if not common:
            out[m] = Comparison(m, bm, cm, None, None, None, None, 0, len(b), len(c))
            continue
        d = np.array([np.mean(c[k]) - np.mean(b[k]) for k in common])
        if len(d) > 1 and d.std() > 0:
            idx = rng.integers(0, len(d), size=(n_boot, len(d)))
            boots = d[idx].mean(axis=1)
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            p_reg = float((boots >= 0).mean())
        else:
            lo = hi = float(d.mean())
            p_reg = 0.0 if d.mean() < 0 else 1.0
        out[m] = Comparison(m, bm, cm, float(d.mean()), lo, hi, p_reg, len(common), len(b), len(c))
    return out


def case_pass_rates(run: Run, metrics: Optional[set[str]] = None) -> dict[str, float]:
    """Share of repeats in which a case passed every (selected) metric."""
    per: dict[str, list[bool]] = {}
    for r in run.results:
        if r.error:
            ok = False
        else:
            ok = all(s.passed is not False for k, s in r.scores.items() if metrics is None or k in metrics)
        per.setdefault(r.case_id, []).append(ok)
    return {k: sum(v) / len(v) for k, v in per.items()}


def flaky_cases(run: Run) -> dict[str, float]:
    return {k: v for k, v in case_pass_rates(run).items() if 0 < v < 1}


def root_cause_counts(run: Run) -> Counter:
    return Counter(r.root_cause for r in run.results if r.root_cause)


def ops_summary(run: Run) -> dict[str, float]:
    resp = [r.response for r in run.results if r.response]
    if not resp:  # every call failed: still report errors so the report renders
        return {"latency_p50_ms": 0.0, "latency_p95_ms": 0.0, "target_cost_usd": 0.0, "target_cost_per_answer_usd": 0.0,
                "judge_cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
                "errors": sum(1 for r in run.results if r.error), "n_results": len(run.results)}
    lat = np.array([r.latency_ms for r in resp])
    judge_cost = sum(s.judge_cost_usd for r in run.results for s in r.scores.values())
    return {
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "target_cost_usd": float(sum(r.cost_usd for r in resp)),
        "target_cost_per_answer_usd": float(np.mean([r.cost_usd for r in resp])),
        "judge_cost_usd": float(judge_cost),
        "input_tokens": int(sum(r.input_tokens for r in resp)),
        "output_tokens": int(sum(r.output_tokens for r in resp)),
        "errors": sum(1 for r in run.results if r.error),
        "n_results": len(run.results),
    }
