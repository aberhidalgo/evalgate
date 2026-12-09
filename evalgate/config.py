from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

from .schemas import Run, TestCase


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_dataset(path: str | Path) -> tuple[list[TestCase], str]:
    raw = Path(path).read_bytes()
    data = yaml.safe_load(raw)
    cases = [TestCase(**c) for c in data["cases"]]
    ids = [c.id for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate case ids: {sorted(dupes)}")
    return cases, hashlib.sha256(raw).hexdigest()[:12]


def load_run(path: str | Path) -> Run:
    return Run.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_run(run: Run, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(indent=1), encoding="utf-8")
    return path
