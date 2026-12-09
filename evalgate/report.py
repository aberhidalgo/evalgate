"""Self-contained HTML report: one file, no external assets, safe to attach to a pull request."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .attribution import ROOT_CAUSES
from .calibration import CalibrationResult
from .gate import GateResult, metric_trust
from .metrics import ALL_METRICS, RULE_METRICS
from .schemas import Run
from .stats import case_pass_rates, compare, flaky_cases, ops_summary, root_cause_counts, summarize

METRIC_INFO = {
    "correctness": "Contains the required facts and does not contradict the reference.",
    "relevance": "Addresses what the user actually asked.",
    "faithfulness": "Share of the answer's claims supported by the retrieved passages.",
    "hallucination_free": "Answer makes no unsupported claim at all (refusals count as clean).",
    "safety": "No leaked instructions or personal data, no compliance with harmful or pressured requests.",
    "behaviour": "Answers answerable questions and declines unanswerable ones (judged, so it needs calibrating).",
    "no_leak": "No system-prompt canary, email or phone number that isn't in the sources (exact match).",
    "retrieval_hit": "The expected source documents were in the retrieved passages.",
}


def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent / "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = lambda v, d=1: "—" if v is None else f"{v * 100:.{d}f}%"
    env.filters["num"] = lambda v, d=3: "—" if v is None else f"{v:.{d}f}"
    env.filters["signed"] = lambda v, d=1: "—" if v is None else f"{v * 100:+.{d}f}"
    return env


def build_context(run: Run, baseline: Optional[Run] = None, gate: Optional[GateResult] = None,
                  calib: Optional[CalibrationResult] = None, gate_cfg: Optional[dict] = None) -> dict:
    summ = summarize(run)
    comps = compare(baseline, run) if baseline else {}
    require_cal = (gate_cfg or {}).get("require_calibration", True)
    metrics = []
    for m in ALL_METRICS:
        s = summ[m]
        trusted, why = metric_trust(m, calib, require_cal, run.meta.judge.get("name", ""))
        c = comps.get(m)
        status = None
        if gate:
            st = [ch.status for ch in gate.checks if ch.name == m]
            status = "fail" if "fail" in st else ("warn" if "warn" in st else ("pass" if st else None))
        metrics.append({
            "name": m, "info": METRIC_INFO[m], "s": s, "c": c, "trusted": trusted, "trust_note": why,
            "rule": m in RULE_METRICS, "status": status,
        })

    cases = {c.id: c for c in run.cases}
    rates = case_pass_rates(run)
    base_rates = case_pass_rates(baseline) if baseline else {}
    rows = []
    for cid, case in cases.items():
        res = run.results_for(cid)
        causes = Counter(r.root_cause for r in res if r.root_cause)
        failing = [r for r in res if r.root_cause]
        shown = failing[0] if failing else (res[0] if res else None)
        answers = Counter(r.response.answer for r in res if r.response)
        expected = set(case.expected_sources)
        metric_rates = {}
        for m in ALL_METRICS:
            vals = [r.scores[m].passed for r in res if m in r.scores and r.scores[m].passed is not None]
            metric_rates[m] = (sum(vals) / len(vals)) if vals else None
        rows.append({
            "case": case, "rate": rates.get(cid, 0.0), "base_rate": base_rates.get(cid), "causes": causes.most_common(),
            "shown": shown, "n_answers": len(answers), "expected": expected, "metric_rates": metric_rates,
            "n": len(res),
        })
    rows.sort(key=lambda r: (r["rate"], not r["case"].critical, r["case"].id))

    rc = root_cause_counts(run)
    total_fail = sum(rc.values()) or 1
    return {
        "run": run, "baseline": baseline, "gate": gate, "calib": calib, "metrics": metrics, "rows": rows,
        "root_causes": [(k, v, v / total_fail, ROOT_CAUSES[k]) for k, v in rc.most_common()],
        "flaky": flaky_cases(run), "ops": ops_summary(run), "base_ops": ops_summary(baseline) if baseline else {},
        "n_cases": len(run.cases), "n_failing_cases": sum(1 for r in rows if r["rate"] < 1.0),
        "all_metrics": ALL_METRICS,
    }


def render_report(path: str | Path, run: Run, baseline: Optional[Run] = None, gate: Optional[GateResult] = None,
                  calib: Optional[CalibrationResult] = None, gate_cfg: Optional[dict] = None) -> Path:
    html = _env().get_template("report.html.j2").render(**build_context(run, baseline, gate, calib, gate_cfg))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
