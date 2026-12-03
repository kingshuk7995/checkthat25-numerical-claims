"""Lightweight CSV experiment logger (one row per dev/test run)."""

from __future__ import annotations

import csv
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from src.config import PATHS

LOG_PATH = PATHS.root / "experiments" / "log.csv"

FIELDNAMES = [
    "timestamp",
    "git_hash",
    "seed",
    "config",
    "dev_macro_f1",
    "f1_true",
    "f1_false",
    "f1_conflicting",
    "runtime_sec",
    "notes",
]


def _git_short_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PATHS.root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def log_experiment(
    *,
    config: str,
    seed: int,
    dev_macro_f1: float | None = None,
    f1_true: float | None = None,
    f1_false: float | None = None,
    f1_conflicting: float | None = None,
    runtime_sec: float | None = None,
    notes: str = "",
    log_path: Path = LOG_PATH,
) -> None:
    """Append a single experiment row to experiments/log.csv."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    row = {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_hash": _git_short_hash(),
        "seed": seed,
        "config": config,
        "dev_macro_f1": f"{dev_macro_f1:.4f}" if dev_macro_f1 is not None else "",
        "f1_true": f"{f1_true:.4f}" if f1_true is not None else "",
        "f1_false": f"{f1_false:.4f}" if f1_false is not None else "",
        "f1_conflicting": f"{f1_conflicting:.4f}" if f1_conflicting is not None else "",
        "runtime_sec": f"{runtime_sec:.1f}" if runtime_sec is not None else "",
        "notes": notes,
    }
    with log_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
