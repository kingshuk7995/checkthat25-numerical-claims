"""Macro-F1 probability post-processing, blending, CSV export, and taxonomy error analysis."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from src.config import ID2LABEL, LABELS
from src.data import ClaimRecord

logger = logging.getLogger(__name__)


def save_predictions_csv(
    path: Path,
    records: list[ClaimRecord],
    verdicts: list[str],
) -> None:
    """Save predictions in the exact CSV schema expected by evaluate_t3.py."""
    assert len(records) == len(verdicts), "Mismatch between records and verdicts length."
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "index": [r.index for r in records],
            "claim": [r.claim for r in records],
            "verdict": verdicts,
        }
    )
    df.to_csv(path, index=False)
    logger.info("Wrote %d predictions to %s", len(df), path)


def apply_class_multipliers(probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Predict argmax after multiplying class probabilities by per-class weights."""
    return (probs * weights[None, :]).argmax(axis=1)


def prior_match_multipliers(
    probs: np.ndarray,
    target_prior: np.ndarray,
    n_iter: int = 300,
    step: float = 0.3,
) -> np.ndarray:
    """Label-free class multipliers making argmax predictions follow ``target_prior``.

    Uses only the (unlabelled) probabilities of the split being predicted plus a prior
    estimated elsewhere (e.g. train labels), so it never touches the split's gold labels.
    Damped multiplicative updates; returns the multipliers whose predicted class
    distribution is closest (L1) to the target, normalized so the first class is 1.
    """
    target = np.asarray(target_prior, dtype=np.float64)
    target = target / target.sum()
    n_cls = probs.shape[1]
    m = np.ones(n_cls, dtype=np.float64)
    best_m, best_gap = m.copy(), np.inf
    for _ in range(n_iter):
        dist = np.bincount((probs * m).argmax(1), minlength=n_cls) / len(probs)
        gap = float(np.abs(dist - target).sum())
        if gap < best_gap:
            best_gap, best_m = gap, m.copy()
        if gap < 1e-3:
            break
        m = m * (target / np.maximum(dist, 1e-6)) ** step
        m = m / m[0]
    logger.info(
        "Prior matching: target=%s -> multipliers=%s (L1 gap=%.4f)",
        np.round(target, 3).tolist(),
        np.round(best_m / best_m[0], 4).tolist(),
        best_gap,
    )
    return best_m / best_m[0]


def _fit_multipliers_single(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Optimize positive class multipliers (w0=1, w1, w2) for Macro-F1 via Nelder-Mead."""

    def objective(log_w: np.ndarray) -> float:
        w = np.array([1.0, float(np.exp(log_w[0])), float(np.exp(log_w[1]))])
        preds = apply_class_multipliers(probs, w)
        return -float(f1_score(y_true, preds, average="macro", labels=[0, 1, 2]))

    best_score = objective(np.zeros(2))
    best_log_w = np.zeros(2)

    # Multi-start grid over log-multipliers to avoid local flat regions of F1
    for g1 in (-0.4, -0.2, 0.0, 0.2, 0.4):
        for g2 in (-0.4, -0.2, 0.0, 0.2, 0.4):
            init = np.array([g1, g2], dtype=np.float64)
            res = minimize(
                objective,
                init,
                method="Nelder-Mead",
                options={"maxiter": 150, "xatol": 1e-2, "fatol": 1e-4},
            )
            if res.fun < best_score:
                best_score = float(res.fun)
                best_log_w = res.x.copy()

    w = np.array([1.0, float(np.exp(best_log_w[0])), float(np.exp(best_log_w[1]))])
    return w / w.mean()


def tune_class_multipliers_cv(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, float, float]:
    """Cross-validated multiplier tuning on dev to prevent threshold overfitting.

    Returns:
        (mean_weights, raw_macro_f1, oof_tuned_macro_f1)
    """
    raw_f1 = float(f1_score(y_val, val_probs.argmax(axis=1), average="macro"))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_preds = np.zeros_like(y_val)
    fold_weights: list[np.ndarray] = []

    for fit_idx, eval_idx in skf.split(val_probs, y_val):
        w = _fit_multipliers_single(val_probs[fit_idx], y_val[fit_idx])
        fold_weights.append(w)
        oof_preds[eval_idx] = apply_class_multipliers(val_probs[eval_idx], w)

    oof_f1 = float(f1_score(y_val, oof_preds, average="macro"))
    mean_w = np.mean(fold_weights, axis=0)
    mean_w = mean_w / mean_w.mean()
    logger.info(
        "Dev threshold tuning: raw_macro_f1=%.4f -> cv_oof_macro_f1=%.4f | weights=%s",
        raw_f1,
        oof_f1,
        {LABELS[i]: round(float(mean_w[i]), 4) for i in range(len(LABELS))},
    )
    return mean_w, raw_f1, oof_f1


def tune_blend_weight(
    primary_probs: np.ndarray,
    secondary_probs: np.ndarray,
    y_val: np.ndarray,
) -> tuple[float, float]:
    """Grid-search blend weight alpha in p = alpha * primary + (1 - alpha) * secondary."""
    best_alpha = 1.0
    best_f1 = -1.0
    for alpha in np.linspace(0.5, 1.0, 21):
        blended = alpha * primary_probs + (1.0 - alpha) * secondary_probs
        score = float(f1_score(y_val, blended.argmax(axis=1), average="macro"))
        if score > best_f1:
            best_f1 = score
            best_alpha = float(alpha)
    logger.info("Best blend alpha=%.2f (dev raw macro_f1=%.4f)", best_alpha, best_f1)
    return best_alpha, best_f1


def taxonomy_error_analysis(
    records: list[ClaimRecord],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute Macro-F1 and per-class F1 grouped by taxonomy_label."""
    groups: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        groups.setdefault(rec.taxonomy_label, []).append(idx)

    report: dict[str, dict[str, Any]] = {}
    for tax, idxs in sorted(groups.items()):
        yt = y_true[idxs]
        yp = y_pred[idxs]
        per_cls = f1_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0)
        report[tax] = {
            "count": len(idxs),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            "f1_true": round(float(per_cls[0]), 4),
            "f1_false": round(float(per_cls[1]), 4),
            "f1_conflicting": round(float(per_cls[2]), 4),
        }
    return report


def format_evaluation_summary(
    records: list[ClaimRecord],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Log and optionally save full classification report, confusion matrix, and taxonomy breakdown."""
    macro = float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2]))
    per_cls = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    tax = taxonomy_error_analysis(records, y_true, y_pred)

    summary = {
        "macro_f1": round(macro, 4),
        "per_class_f1": {LABELS[i]: round(float(per_cls[i]), 4) for i in range(len(LABELS))},
        "confusion_matrix": {"labels": LABELS, "matrix": cm},
        "taxonomy_breakdown": tax,
    }
    print(
        classification_report(
            [ID2LABEL[int(i)] for i in y_true],
            [ID2LABEL[int(i)] for i in y_pred],
            labels=LABELS,
            digits=4,
            zero_division=0,
        )
    )
    print("Taxonomy breakdown:", json.dumps(tax, indent=2))
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
