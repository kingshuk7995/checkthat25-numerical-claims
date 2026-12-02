"""Per-model temperature scaling, ECE, diversity checks, and calibration-shift diagnostics."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from src.config import LABELS

logger = logging.getLogger(__name__)
_EPS = 1e-7


def _to_log_probs(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0)
    return np.log(p)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Scale log-probabilities by 1/T and renormalize via softmax."""
    t = max(float(temperature), 1e-3)
    scaled = _to_log_probs(probs) / t
    scaled -= scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over max-confidence predictions."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> tuple[float, float, float]:
    """Fit scalar temperature T > 0 minimizing negative log-likelihood on dev.

    Returns:
        (best_T, ece_before, ece_after)
    """
    log_p = _to_log_probs(probs)
    y_true = np.asarray(y_true, dtype=np.int64)
    idx = np.arange(len(y_true))

    def nll(t: float) -> float:
        scaled = log_p / t
        scaled -= scaled.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(scaled).sum(axis=1))
        return float(-np.mean(scaled[idx, y_true] - log_z))

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    best_t = float(res.x)
    ece_before = compute_ece(probs, y_true)
    ece_after = compute_ece(apply_temperature(probs, best_t), y_true)
    return best_t, ece_before, ece_after


def pairwise_diversity_report(
    tags: list[str],
    probs_list: list[np.ndarray],
    agree_threshold: float = 0.90,
) -> dict[str, Any]:
    """Compute pairwise prediction agreement and probability correlation on dev."""
    m = len(tags)
    preds = [p.argmax(axis=1) for p in probs_list]
    flat_p = [p.ravel() for p in probs_list]

    agreement = np.ones((m, m), dtype=np.float64)
    prob_corr = np.ones((m, m), dtype=np.float64)
    redundant_pairs: list[dict[str, Any]] = []

    for i in range(m):
        for j in range(i + 1, m):
            agr = float(np.mean(preds[i] == preds[j]))
            corr = float(np.corrcoef(flat_p[i], flat_p[j])[0, 1])
            agreement[i, j] = agreement[j, i] = round(agr, 4)
            prob_corr[i, j] = prob_corr[j, i] = round(corr, 4)
            if agr > agree_threshold:
                redundant_pairs.append(
                    {"model_a": tags[i], "model_b": tags[j], "agreement": round(agr, 4)}
                )
                logger.warning(
                    "High pairwise agreement (%.2f%% > %.0f%%) between %s and %s",
                    agr * 100,
                    agree_threshold * 100,
                    tags[i],
                    tags[j],
                )

    return {
        "tags": tags,
        "agreement_matrix": agreement.tolist(),
        "prob_corr_matrix": prob_corr.tolist(),
        "redundant_pairs": redundant_pairs,
    }


def calibration_shift_check(
    tags: list[str],
    train_only_test_probs: list[np.ndarray],
    full_data_test_probs: list[np.ndarray],
) -> dict[str, Any]:
    """Compare predicted class mix and mean confidence on unlabelled test inputs."""
    report: dict[str, Any] = {}
    for tag, p_tr, p_full in zip(tags, train_only_test_probs, full_data_test_probs, strict=True):
        mix_tr = np.bincount(p_tr.argmax(axis=1), minlength=3) / len(p_tr)
        mix_full = np.bincount(p_full.argmax(axis=1), minlength=3) / len(p_full)
        report[tag] = {
            "train_only_mean_conf": round(float(p_tr.max(axis=1).mean()), 4),
            "full_data_mean_conf": round(float(p_full.max(axis=1).mean()), 4),
            "train_only_mix": {LABELS[i]: round(float(mix_tr[i]), 4) for i in range(3)},
            "full_data_mix": {LABELS[i]: round(float(mix_full[i]), 4) for i in range(3)},
        }
    return report
