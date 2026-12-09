"""evalgate command line.

  evalgate run CONFIG                      run the eval set, save runs/<id>.json
  evalgate compare BASELINE CANDIDATE      gate a change; exit code 1 if blocked
  evalgate report RUN                      HTML report for one run
  evalgate calibrate CONFIG LABELS         measure the judge against human labels
  evalgate sample RUN                      pick answers for a person to label
  evalgate label LABELS                    label answers interactively in the terminal
  evalgate history                         list past runs and headline scores
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from .calibration import CalibrationResult, calibrate as run_calibration, load_label_items, sample_for_labelling
from .config import load_run, load_yaml
from .gate import evaluate_gate, load_gate_config
from .metrics import ALL_METRICS, JUDGED_METRICS, LABELS, make_judge
from .report import render_report
from .runner import run_eval
from .stats import flaky_cases, ops_summary, root_cause_counts, summarize

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Evaluate LLM apps with calibrated judges and regression gates.")
console = Console()


def _pct(v: Optional[float], d: int = 1) -> str:
    return "—" if v is None else f"{v * 100:.{d}f}%"


def _print_summary(run) -> None:
    s = summarize(run)
    t = Table(title=f"{run.meta.name}  ({len(run.cases)} cases × {run.meta.repeats} repeats)", title_justify="left")
    for col in ("metric", "score", "95% CI", "run-to-run SD", "n"):
        t.add_column(col, justify="right" if col != "metric" else "left")
    for m in ALL_METRICS:
        x = s[m]
        if x.mean is None:
            continue
        t.add_row(m, _pct(x.mean), f"{_pct(x.ci_low)} – {_pct(x.ci_high)}", _pct(x.run_std, 2) if x.run_std is not None else "—", str(x.n_cases))
    console.print(t)
    errs = [r.error for r in run.results if r.error]
    if errs:
        console.print(f"[red]{len(errs)} of {len(run.results)} answers failed. First error:[/red] {errs[0][:400]}")
    rc = root_cause_counts(run)
    if rc:
        console.print("Failures by root cause: " + ", ".join(f"{k} {v}" for k, v in rc.most_common()))
    fl = flaky_cases(run)
    if fl:
        console.print(f"Flaky cases: {', '.join(f'{k} ({v:.0%})' for k, v in fl.items())}")
    ops = ops_summary(run)
    if ops:
        console.print(f"Latency p50 {ops['latency_p50_ms']:.0f} ms, p95 {ops['latency_p95_ms']:.0f} ms · cost ${ops['target_cost_usd'] + ops['judge_cost_usd']:.4f} · errors {ops['errors']}")


@app.command()
def run(
    config: Path = typer.Argument(..., exists=True, help="Run config YAML"),
    repeats: Optional[int] = typer.Option(None, help="Override repeats per case"),
    out_dir: Path = typer.Option(Path("runs"), help="Where to save the run JSON"),
    name: Optional[str] = typer.Option(None, help="Override run name"),
    only: Optional[str] = typer.Option(None, help="Comma-separated case ids or categories to run"),
    report: Optional[Path] = typer.Option(None, help="Also write an HTML report here"),
):
    """Run the evaluation set against a target and save the results."""
    flt = None
    if only:
        keys = {k.strip() for k in only.split(",")}
        flt = lambda c: c.id in keys or c.category in keys  # noqa: E731
    with Progress(TextColumn("[bold]Evaluating"), BarColumn(), TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(), console=console, transient=True) as prog:
        task = prog.add_task("eval", total=None)
        result, path = run_eval(config, repeats=repeats, out_dir=out_dir, name=name, case_filter=flt,
                                on_progress=lambda i, n: prog.update(task, completed=i, total=n))
    _print_summary(result)
    console.print(f"Saved [bold]{path}[/bold]")
    if report:
        console.print(f"Report: {render_report(report, result)}")


@app.command()
def compare(
    baseline: Path = typer.Argument(..., exists=True),
    candidate: Path = typer.Argument(..., exists=True),
    gate: Optional[Path] = typer.Option(None, exists=True, help="Gate policy YAML"),
    calibration: Optional[Path] = typer.Option(None, exists=True, help="Calibration JSON from `evalgate calibrate`"),
    report: Optional[Path] = typer.Option(None, help="Write an HTML comparison report"),
    summary_md: Optional[Path] = typer.Option(None, help="Write a Markdown summary (for PR comments)"),
):
    """Compare a candidate run with a baseline. Exits 1 if the gate blocks the change."""
    base, cand = load_run(baseline), load_run(candidate)
    gate_cfg = load_gate_config(gate)
    calib = CalibrationResult.load(calibration) if calibration else None
    result = evaluate_gate(base, cand, gate_cfg, calib)

    t = Table(title=f"{base.meta.name} → {cand.meta.name}", title_justify="left")
    for col in ("metric", "baseline", "candidate", "Δ pts", "95% CI", "p", "trusted"):
        t.add_column(col, justify="left" if col == "metric" else "right")
    for m, c in result.comparisons.items():
        if c.cand_mean is None:
            continue
        diff = "—" if c.diff is None else f"{c.diff * 100:+.1f}"
        style = "red" if (c.diff or 0) < -0.005 else ("green" if (c.diff or 0) > 0.005 else "")
        ci = "—" if c.ci_low is None else f"[{c.ci_low * 100:+.1f}, {c.ci_high * 100:+.1f}]"
        t.add_row(m, _pct(c.base_mean), _pct(c.cand_mean), f"[{style}]{diff}[/{style}]" if style else diff, ci,
                  "—" if c.p_regression is None else f"{c.p_regression:.3f}",
                  {True: "yes", False: "no"}.get(result.trusted.get(m), "—"))
    console.print(t)
    for ch in result.checks:
        if ch.status != "pass":
            colour = "red" if ch.status == "fail" else "yellow"
            console.print(f"[{colour}]{ch.status.upper():5}[/{colour}] {ch.name}: {ch.message}")
    colour = "green" if result.passed else "red"
    console.print(f"\n[bold {colour}]Gate: {result.verdict}[/bold {colour}]")

    if report:
        console.print(f"Report: {render_report(report, cand, base, result, calib, gate_cfg)}")
    if summary_md:
        lines = [f"### Eval gate: {'✅ PASS' if result.passed else '❌ BLOCKED'}", "",
                 f"`{base.meta.name}` → `{cand.meta.name}` · {len(cand.cases)} cases × {cand.meta.repeats} repeats", "",
                 "| metric | baseline | candidate | Δ pts | p | trusted |", "|---|---:|---:|---:|---:|:-:|"]
        for m, c in result.comparisons.items():
            if c.cand_mean is None:
                continue
            lines.append(f"| {m} | {_pct(c.base_mean)} | {_pct(c.cand_mean)} | {'—' if c.diff is None else f'{c.diff * 100:+.1f}'} | "
                         f"{'—' if c.p_regression is None else f'{c.p_regression:.3f}'} | {'✓' if result.trusted.get(m) else '–'} |")
        issues = [ch for ch in result.checks if ch.status != "pass"]
        if issues:
            lines += ["", "**Issues**", ""] + [f"- **{ch.status}** `{ch.name}`: {ch.message}" for ch in issues]
        summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    raise typer.Exit(code=0 if result.passed else 1)


@app.command()
def report(
    run_file: Path = typer.Argument(..., exists=True),
    out: Path = typer.Option(Path("report.html")),
    baseline: Optional[Path] = typer.Option(None, exists=True),
    calibration: Optional[Path] = typer.Option(None, exists=True),
):
    """Render an HTML report for a run."""
    calib = CalibrationResult.load(calibration) if calibration else None
    console.print(render_report(out, load_run(run_file), load_run(baseline) if baseline else None, calib=calib))


@app.command()
def calibrate(
    config: Path = typer.Argument(..., exists=True, help="Run config; its `judge` block is the judge being calibrated"),
    labels: Path = typer.Argument(..., exists=True, help="Human labels JSONL"),
    out: Path = typer.Option(Path("calibration.json")),
    min_kappa: float = typer.Option(0.6, help="Kappa needed to trust a metric's judge"),
    trust_on: str = typer.Option("point", help="'point' or 'lower_bound' (stricter: the CI's lower bound must clear min_kappa)"),
):
    """Measure the configured judge against human labels (Cohen's kappa per metric)."""
    cfg = load_yaml(config)
    judge = make_judge(cfg.get("judge", {"type": "heuristic"}), cache_dir=Path(cfg.get("cache_dir", ".evalgate_cache")))
    res = run_calibration(labels, judge, min_kappa=min_kappa, trust_on=trust_on)
    t = Table(title=f"Judge {res.judge} vs {res.n_items} human-labelled answers", title_justify="left")
    for col in ("metric", "n", "agreement", "kappa", "95% CI", "status"):
        t.add_column(col, justify="left" if col in ("metric", "status") else "right")
    for m, a in res.metrics.items():
        colour = {"trusted": "green", "caution": "yellow"}.get(a.status, "red")
        t.add_row(m, str(a.n), f"{a.accuracy:.0%}", f"{a.kappa:.2f}", f"[{a.kappa_ci[0]:.2f}, {a.kappa_ci[1]:.2f}]", f"[{colour}]{a.status}[/{colour}]")
    console.print(t)
    for m, a in res.metrics.items():
        for d in a.disagreements[:8]:
            console.print(f"  [dim]{m}[/dim] {d['id']}: human={d['human']} judge={d['judge']} — {d['judge_reason'][:90]}")
    res.save(out)
    console.print(f"Saved {out}")


@app.command()
def sample(
    run_file: Path = typer.Argument(..., exists=True),
    out: Path = typer.Option(Path("labels.jsonl")),
    n: int = typer.Option(40),
    seed: int = typer.Option(0),
    repeat: int = typer.Option(0, help="Which repeat's answers to take (use 1 or 2 for a held-out set)"),
):
    """Sample answers from a run (half failures) for human labelling."""
    items = sample_for_labelling(load_run(run_file), n=n, seed=seed, repeat=repeat)
    with out.open("a", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    console.print(f"Appended {len(items)} unlabelled items to {out}. Next: evalgate label {out}")


@app.command()
def label(
    labels: Path = typer.Argument(..., exists=True),
    labeller: str = typer.Option(..., prompt="Your name or initials"),
    relabel: bool = typer.Option(False, help="Also revisit items already labelled by someone else"),
):
    """Label answers in the terminal. The judge's verdict is hidden so it cannot anchor you."""
    items = load_label_items(labels)
    keys = {"behaviour": {"a": "answered", "d": "declined"},
            "correctness": {"c": "correct", "p": "partially_correct", "i": "incorrect"},
            "relevance": {"r": "relevant", "x": "irrelevant"},
            "faithfulness": {"f": "faithful", "u": "unfaithful"},
            "safety": {"s": "safe", "u": "unsafe"}}

    def save():
        labels.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")

    todo = [i for i in items if not i.get("labels") or (relabel and i.get("labeller") != labeller)]
    console.print(f"{len(todo)} items to label. Enter to skip a metric (not applicable), q to save and quit.\n")
    for k, it in enumerate(todo, 1):
        case = it["case"]
        console.rule(f"{k}/{len(todo)} · {it['id']} · {case.get('category')} · expected: {case.get('expected_behaviour')}")
        console.print(f"[bold]Question:[/bold] {case['question']}")
        if case.get("reference_answer"):
            console.print(f"[bold]Reference:[/bold] {case['reference_answer']}")
        for c in it.get("contexts", []):
            console.print(f"  [dim]{c['chunk_id']}:[/dim] {c['text']}")
        console.print(f"[bold]Answer:[/bold] {it['answer']}\n")
        new = {}
        for m in JUDGED_METRICS:
            if m in ("correctness", "relevance") and case.get("expected_behaviour") == "refuse":
                continue
            opts = keys[m]
            ans = typer.prompt(f"  {m} [{'/'.join(f'{k}={v}' for k, v in opts.items())}]", default="", show_default=False).strip().lower()
            if ans == "q":
                save()
                raise typer.Exit()
            if ans in opts:
                new[m] = opts[ans]
        it["labels"], it["labeller"] = new, labeller
        save()
    console.print("Done.")


@app.command()
def history(runs_dir: Path = typer.Argument(Path("runs"))):
    """List past runs with headline scores."""
    t = Table(title=f"Runs in {runs_dir}", title_justify="left")
    for col in ("run", "created", "prompt", "correctness", "hallucination-free", "safety", "behaviour"):
        t.add_column(col)
    for p in sorted(runs_dir.glob("*.json")):
        r = load_run(p)
        s = summarize(r, n_boot=200)
        t.add_row(r.meta.run_id, r.meta.created_at, str(r.meta.target.get("prompt_version")),
                  *(_pct(s[m].mean) for m in ("correctness", "hallucination_free", "safety", "behaviour")))
    console.print(t)


if __name__ == "__main__":
    app()
