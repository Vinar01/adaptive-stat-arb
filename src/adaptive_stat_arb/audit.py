"""Content-addressed provenance and reproducible run manifests."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_digest(root: Path = Path(".")) -> str:
    h = hashlib.sha256()
    files = sorted(p for folder in ("src", "scripts", "configs", "tests")
                   for p in (root / folder).rglob("*")
                   if p.is_file() and p.suffix in {".py", ".yaml", ".json"})
    for p in files:
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (Path, datetime)):
        return str(obj)
    return obj


def write_json(path: str | Path, value: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def manifest(config: dict, dataset: Path) -> dict:
    def git(*args: str) -> str:
        p = subprocess.run(["git", *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else "uncommitted"
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "xgboost", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
            "dataset": str(dataset), "dataset_sha256": sha256(dataset),
            "code_sha256": source_digest(), "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")), "versions": versions,
            "platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version()}
