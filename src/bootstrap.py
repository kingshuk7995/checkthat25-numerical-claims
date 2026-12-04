"""Paired bootstrap evaluation harness for CheckThat! 2025 Task 3.

Computes Macro-F1, per-class F1, and 95% confidence intervals over claims,
plus paired bootstrap differences between two prediction files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import LABELS
from src.data import normalize_label


def _macro_and_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
    per_cls = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    macro = float(np.mean(per_cls))
    return macro, per_cls


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point estimates and 95% percentile bootstrap CIs for Macro-F1 and per-class F1."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = len(y_true)
    assert n == len(y_pred) and n > 0

    point_macro, point_cls = _macro_and_per_class(y_true, y_pred)
    rng = np.random.default_rng(seed)

    macros = np.empty(n_resamples, dtype=np.float64)
    cls_scores = np.empty((n_resamples, 3), dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        m, c = _macro_and_per_class(y_true[idx], y_pred[idx])
        macros[b] = m
        cls_scores[b] = c

    return {
        "n": int(n),
        "n_resamples": int(n_resamples),
        "macro_f1": round(point_macro, 4),
        "macro_f1_ci95": [
            round(float(np.percentile(macros, 2.5)), 4),
            round(float(np.percentile(macros, 97.5)), 4),
        ],
        "macro_f1_se": round(float(np.std(macros, ddof=1)), 4),
        "per_class_f1": {
            LABELS[i]: {
                "f1": round(float(point_cls[i]), 4),
                "ci95": [
                    round(float(np.percentile(cls_scores[:, i], 2.5)), 4),
                    round(float(np.percentile(cls_scores[:, i], 97.5)), 4),
                ],
            }
            for i in range(3)
        },
    }


def paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap comparing system B against baseline A (delta = B - A)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_a = np.asarray(pred_a, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    n = len(y_true)
    assert n == len(pred_a) == len(pred_b) and n > 0

    macro_a, cls_a = _macro_and_per_class(y_true, pred_a)
    macro_b, cls_b = _macro_and_per_class(y_true, pred_b)
    rng = np.random.default_rng(seed)

    deltas = np.empty(n_resamples, dtype=np.float64)
    cls_deltas = np.empty((n_resamples, 3), dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        ma, ca = _macro_and_per_class(y_true[idx], pred_a[idx])
        mb, cb = _macro_and_per_class(y_true[idx], pred_b[idx])
        deltas[b] = mb - ma
        cls_deltas[b] = cb - ca

    p_pos = float(np.mean(deltas > 0.0))
    return {
        "n": int(n),
        "n_resamples": int(n_resamples),
        "macro_f1_a": round(macro_a, 4),
        "macro_f1_b": round(macro_b, 4),
        "delta_macro_f1": round(macro_b - macro_a, 4),
        "delta_ci95": [
            round(float(np.percentile(deltas, 2.5)), 4),
            round(float(np.percentile(deltas, 97.5)), 4),
        ],
        "p_b_beats_a": round(p_pos, 4),
        "accept_90pct": bool(p_pos >= 0.90),
        "per_class_delta": {
            LABELS[i]: {
                "delta": round(float(cls_b[i] - cls_a[i]), 4),
                "p_b_beats_a": round(float(np.mean(cls_deltas[:, i] > 0.0)), 4),
            }
            for i in range(3)
        },
    }


def _load_gold_ids(gold_path: Path) -> np.ndarray:
    label_to_id = {lbl: idx for idx, lbl in enumerate(LABELS)}
    with gold_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return np.array([label_to_id[normalize_label(row["label"])] for row in raw], dtype=np.int64)


def _load_pred_ids(pred_path: Path) -> np.ndarray:
    label_to_id = {lbl: idx for idx, lbl in enumerate(LABELS)}
    df = pd.read_csv(pred_path).sort_values("index")
    return np.array([label_to_id[normalize_label(v)] for v in df["verdict"]], dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired bootstrap evaluation harness.")
    ap.add_argument("--gold", required=True, help="Path to gold labels JSON.")
    ap.add_argument("--pred", required=True, help="Path to candidate predictions CSV.")
    ap.add_argument(
        "--baseline", default=None, help="Optional baseline predictions CSV for pairing."
    )
    ap.add_argument("--n-resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    y_true = _load_gold_ids(Path(args.gold))
    y_pred = _load_pred_ids(Path(args.pred))
    res: dict[str, Any] = {
        "candidate": bootstrap_metrics(y_true, y_pred, args.n_resamples, args.seed)
    }

    if args.baseline:
        y_base = _load_pred_ids(Path(args.baseline))
        res["paired"] = paired_bootstrap(y_true, y_base, y_pred, args.n_resamples, args.seed)

    print(json.dumps(res, indent=2))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
