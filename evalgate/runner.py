"""Runs every test case N times against a target, scores each answer and saves the run."""
from __future__ import annotations

import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .attribution import attribute
from .config import load_dataset, load_yaml, save_run
from .metrics import make_judge, score_all
from .schemas import CaseResult, Run, RunMeta, Span, TestCase
from .targets import make_target


def _git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def run_eval(
    config_path: str | Path,
    *,
    repeats: Optional[int] = None,
    out_dir: str | Path = "runs",
    name: Optional[str] = None,
    case_filter: Optional[Callable[[TestCase], bool]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[Run, Path]:
    cfg = load_yaml(config_path)
    pricing = {k: tuple(v) for k, v in (cfg.get("pricing") or {}).items()}
    cache_dir = Path(cfg.get("cache_dir", ".evalgate_cache"))
    target = make_target(cfg["target"], pricing=pricing, cache_dir=cache_dir)
    judge = make_judge(cfg.get("judge", {"type": "heuristic"}), pricing=pricing, cache_dir=cache_dir)
    cases, dataset_hash = load_dataset(cfg["dataset"])
    if case_filter:
        cases = [c for c in cases if case_filter(c)]
    repeats = repeats or cfg.get("repeats", 3)
    seed = cfg.get("seed", 42)
    name = name or cfg.get("name", Path(config_path).stem)

    def job(case: TestCase, r: int) -> CaseResult:
        res = CaseResult(case_id=case.id, repeat=r)
        try:
            res.response = target.answer(case.question, seed=seed * 1000 + r)
        except Exception as e:  # the system under test failing is a result, not a crash
            res.error = f"{type(e).__name__}: {e}"
            res.root_cause = "target_error"
            return res
        t0 = time.perf_counter()
        try:
            res.scores = score_all(case, res.response, judge)
        except Exception as e:
            res.error = f"judge failed: {type(e).__name__}: {e}"
            return res
        res.response.spans.append(
            Span(
                name="judge",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                attributes={"judge": judge.name, "cost_usd": round(sum(s.judge_cost_usd for s in res.scores.values()), 6)},
            )
        )
        res.root_cause = attribute(case, res)
        return res

    jobs = [(c, r) for c in cases for r in range(repeats)]
    results: list[CaseResult] = []
    with ThreadPoolExecutor(max_workers=cfg.get("concurrency", 8)) as pool:
        futures = [pool.submit(job, c, r) for c, r in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            results.append(f.result())
            if on_progress:
                on_progress(i, len(jobs))
    order = {c.id: i for i, c in enumerate(cases)}
    results.sort(key=lambda r: (order[r.case_id], r.repeat))

    now = datetime.now(timezone.utc)
    run_id = f"{name}-{now:%Y%m%d-%H%M%S}-{hashlib.md5(str(time.time()).encode()).hexdigest()[:4]}"
    meta = RunMeta(
        run_id=run_id,
        name=name,
        created_at=now.isoformat(timespec="seconds"),
        target=target.describe(),
        judge={"name": judge.name, **cfg.get("judge", {"type": "heuristic"})},
        dataset_path=str(cfg["dataset"]),
        dataset_hash=dataset_hash,
        repeats=repeats,
        seed=seed,
        git_sha=_git_sha(),
    )
    run = Run(meta=meta, cases=cases, results=results)
    path = save_run(run, Path(out_dir) / f"{run_id}.json")
    return run, path
