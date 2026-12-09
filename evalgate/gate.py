"""Regression gate: decide whether a candidate (new prompt, model, retriever) may replace the baseline.

A check fails the gate only if all of these hold:
  1. the metric is trustworthy: rule-based, or its judge passed calibration against human labels;
  2. the drop is bigger than the tolerance for that metric, and
  3. the drop is statistically real: a paired bootstrap over cases gives p < significance.
A drop that is big but not significant is a warning: the eval set is too small or noisy to tell.

Independently, the gate fails if the candidate is below a metric's absolute floor, or if any
case marked `critical` passed every repeat in the baseline and fails in the candidate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .calibration import CalibrationResult
from .config import load_yaml
from .metrics import RULE_METRICS
from .schemas import Run
from .stats import Comparison, case_pass_rates, compare, ops_summary

# hallucination_free is derived from the faithfulness judge, so it inherits its calibration.
JUDGE_SOURCE = {"hallucination_free": "faithfulness"}


@dataclass
class Check:
    name: str
    status: str  # pass | warn | fail
    message: str


@dataclass
class GateResult:
    passed: bool
    checks: list[Check]
    comparisons: dict[str, Comparison]
    trusted: dict[str, bool]
    critical_regressions: list[str] = field(default_factory=list)
    newly_failing: list[str] = field(default_factory=list)
    newly_passing: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return "PASS" if self.passed else "BLOCKED"


def metric_trust(metric: str, calib: Optional[CalibrationResult], require_calibration: bool, judge_name: str) -> tuple[bool, str]:
    if metric in RULE_METRICS:
        return True, "rule-based"
    if calib is None:
        return (not require_calibration), "no calibration provided"
    if calib.judge != judge_name:
        return False, f"calibration is for judge '{calib.judge}', run used '{judge_name}'"
    src = JUDGE_SOURCE.get(metric, metric)
    m = calib.metrics.get(src)
    if not m:
        return False, "no human labels for this metric"
    return m.status == "trusted", f"kappa {m.kappa:.2f} ({m.status})"


def evaluate_gate(base: Run, cand: Run, gate_cfg: dict, calib: Optional[CalibrationResult] = None) -> GateResult:
    sig = gate_cfg.get("significance", 0.05)
    default = gate_cfg.get("default", {"max_drop": 0.02})
    require_cal = gate_cfg.get("require_calibration", True)
    checks: list[Check] = []

    if base.meta.dataset_hash != cand.meta.dataset_hash:
        checks.append(Check("dataset", "warn", "Baseline and candidate used different datasets; only shared cases are compared."))
    if base.meta.judge.get("name") != cand.meta.judge.get("name"):
        checks.append(Check("judge", "warn", "Baseline and candidate were scored by different judges; differences may be judge effects."))

    comps = compare(base, cand)
    trusted: dict[str, bool] = {}
    for metric, rule in (gate_cfg.get("metrics") or {}).items():
        rule = {**default, **(rule or {})}
        comp = comps.get(metric)
        if comp is None or comp.cand_mean is None:
            continue
        ok_trust, why = metric_trust(metric, calib, require_cal, cand.meta.judge.get("name", ""))
        trusted[metric] = ok_trust
        severity = "fail" if ok_trust else "warn"
        suffix = "" if ok_trust else f" (not blocking: judge not trusted, {why})"

        if comp.n_base and abs(comp.n_cand - comp.n_base) / comp.n_base > 0.1:
            checks.append(Check(metric, "warn", f"applies to {comp.n_base} cases in baseline but {comp.n_cand} in candidate, "
                                                f"so the paired Δ covers only {comp.n_paired}; compare the unpaired means"))
        floor = rule.get("min")
        if floor is not None and comp.cand_mean < floor - 1e-9:
            was = f", was {comp.base_mean:.3f}" if comp.base_mean is not None else ""
            checks.append(Check(metric, severity, f"{comp.cand_mean:.3f} is below the floor of {floor:.2f}{was}{suffix}"))
            continue
        if comp.diff is None:
            continue
        max_drop = rule.get("max_drop", 0.02)
        drop = -comp.diff
        if drop > max_drop and comp.p_regression is not None and comp.p_regression < sig:
            checks.append(Check(metric, severity, f"dropped {drop:.3f} (95% CI {comp.ci_low:+.3f} to {comp.ci_high:+.3f}, p={comp.p_regression:.3f}){suffix}"))
        elif drop > max_drop:
            checks.append(Check(metric, "warn", f"dropped {drop:.3f} but not significant (p={comp.p_regression:.2f}); add cases or repeats"))
        else:
            delta = f"{comp.diff:+.3f}"
            checks.append(Check(metric, "pass", f"{comp.cand_mean:.3f} ({delta} vs baseline)"))

    # Critical cases: judged only on trusted metrics, so an untrusted judge cannot block a release.
    trusted_metrics = {m for m, t in trusted.items() if t} | set(RULE_METRICS)
    b_rates = case_pass_rates(base, trusted_metrics)
    c_rates = case_pass_rates(cand, trusted_metrics)
    critical_ids = {c.id for c in cand.cases if c.critical}
    critical_reg = sorted(k for k in critical_ids if b_rates.get(k) == 1.0 and c_rates.get(k, 0) < 1.0)
    if gate_cfg.get("critical_cases", "block") == "block":
        for k in critical_reg:
            checks.append(Check(f"critical:{k}", "fail", f"critical case passed every baseline repeat, passes {c_rates[k]:.0%} of candidate repeats"))
    newly_failing = sorted(k for k in c_rates if b_rates.get(k) == 1.0 and c_rates[k] == 0.0)
    newly_passing = sorted(k for k in c_rates if b_rates.get(k) == 0.0 and c_rates[k] == 1.0)

    ops = gate_cfg.get("ops") or {}
    bo, co = ops_summary(base), ops_summary(cand)
    if bo and co and bo["n_results"] and co["n_results"]:
        lim = ops.get("max_latency_p95_increase")
        if lim is not None and bo["latency_p95_ms"] > 0:
            inc = co["latency_p95_ms"] / bo["latency_p95_ms"] - 1
            if inc > lim:
                checks.append(Check("latency_p95", ops.get("severity", "warn"), f"p95 latency up {inc:.0%} ({bo['latency_p95_ms']:.0f} → {co['latency_p95_ms']:.0f} ms)"))
        lim = ops.get("max_cost_increase")
        if lim is not None and bo["target_cost_usd"] > 0:
            inc = co["target_cost_usd"] / bo["target_cost_usd"] - 1
            if inc > lim:
                checks.append(Check("cost", ops.get("severity", "warn"), f"cost per run up {inc:.0%}"))
        if co["errors"] > bo["errors"]:
            checks.append(Check("errors", "fail", f"target errors rose from {bo['errors']} to {co['errors']}"))

    passed = not any(c.status == "fail" for c in checks)
    return GateResult(passed, checks, comps, trusted, critical_reg, newly_failing, newly_passing)


def load_gate_config(path: Optional[str | Path]) -> dict:
    return load_yaml(path) if path else {"metrics": {}}
