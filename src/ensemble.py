"""Multi-family dev-tuned probability ensemble and final test prediction exporter.

Blend selection is honest: every candidate blend (equal arithmetic mean, equal geometric
mean, and simplex-optimized weights in probability or log space) is scored by 5-fold
cross-validation on dev, where weights are fitted on 4 folds and scored on the held-out
fold. ``--blend auto`` picks the candidate with the best CV OOF Macro-F1, and the CV score
(not the in-sample one) is what gets reported.

``--prior-match`` applies a label-free class-threshold adjustment on test so that the
predicted class distribution follows the train label prior, correcting the systematic
under-prediction of ``Conflicting`` observed on test.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.config import ID2LABEL, LABELS, PATHS
from src.data import load_claims
from src.postprocess import (
    apply_class_multipliers,
    format_evaluation_summary,
    prior_match_multipliers,
    save_predictions_csv,
    tune_class_multipliers_cv,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MODELS = [
    "qwen3_4b_qlora_r16_rrf_rerank_k5",
    "qwen2_5_3b_instruct_qlora_r16_rrf_rerank_k3",
    "roberta_large_mnli_rrf_rerank_k3",
    "roberta_base_rrf_rerank_k5",
    "lgbm_rrf_rerank",
]

# name -> (combination space, whether weights are optimized)
BLEND_METHODS: dict[str, tuple[str, bool]] = {
    "mean": ("arith", False),
    "geo": ("geo", False),
    "optimized": ("arith", True),
    "optimized_geo": ("geo", True),
}

_EPS = 1e-6


def _macro_f1(y: np.ndarray, scores: np.ndarray) -> float:
    return float(f1_score(y, scores.argmax(1), average="macro", labels=[0, 1, 2]))


def combine(probs_list: list[np.ndarray], weights: np.ndarray, space: str) -> np.ndarray:
    """Weighted arithmetic mean of probabilities, or weighted geometric mean (renormalized)."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w = w / max(float(w.sum()), 1e-12)
    if space == "arith":
        out = np.zeros_like(probs_list[0], dtype=np.float64)
        for wi, pi in zip(w, probs_list, strict=True):
            out += wi * pi
        return out
    if space == "geo":
        log_out = np.zeros_like(probs_list[0], dtype=np.float64)
        for wi, pi in zip(w, probs_list, strict=True):
            log_out += wi * np.log(np.clip(pi, _EPS, 1.0))
        log_out -= log_out.max(axis=1, keepdims=True)
        out = np.exp(log_out)
        return out / out.sum(axis=1, keepdims=True)
    raise ValueError(f"Unknown combination space: {space}")


def _load_available_models(tags: list[str]) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    found_tags: list[str] = []
    val_list: list[np.ndarray] = []
    test_list: list[np.ndarray] = []
    for tag in tags:
        vp = PATHS.preds_dir / f"{tag}_val_probs.npy"
        tp = PATHS.preds_dir / f"{tag}_test_probs.npy"
        if vp.exists() and tp.exists():
            found_tags.append(tag)
            val_list.append(np.load(vp))
            test_list.append(np.load(tp))
        else:
            logger.info("Skipping unavailable model tag: %s", tag)
    assert found_tags, "No model probability arrays found in artifacts/preds/."
    return found_tags, val_list, test_list


def optimize_ensemble_weights(
    val_probs_list: list[np.ndarray],
    y_val: np.ndarray,
    space: str = "arith",
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Find non-negative simplex weights maximizing Macro-F1 via Dirichlet search + Nelder-Mead."""
    m = len(val_probs_list)
    if m == 1:
        w = np.array([1.0], dtype=np.float64)
        return w, _macro_f1(y_val, val_probs_list[0])

    rng = np.random.default_rng(seed)

    def score(weights: np.ndarray) -> float:
        return _macro_f1(y_val, combine(val_probs_list, weights, space))

    candidates = [np.ones(m) / m]
    for i in range(m):
        e = np.zeros(m)
        e[i] = 1.0
        candidates.append(e)
    for _ in range(1200):
        candidates.append(rng.dirichlet(np.ones(m)))

    best_w = candidates[0]
    best_score = -1.0
    for c in candidates:
        s = score(c)
        if s > best_score:
            best_score = s
            best_w = c.copy()

    res = minimize(
        lambda raw_w: -score(raw_w),
        best_w,
        method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-4},
    )
    if -res.fun > best_score:
        best_w = np.maximum(res.x, 0.0)
        best_score = float(-res.fun)
    best_w = best_w / max(float(best_w.sum()), 1e-12)
    return best_w, best_score


def fit_blend(method: str, probs_list: list[np.ndarray], y: np.ndarray) -> tuple[np.ndarray, str]:
    """Fit a blend method on (probs_list, y); returns (weights, combination space)."""
    space, optimized = BLEND_METHODS[method]
    if optimized:
        w, _ = optimize_ensemble_weights(probs_list, y, space=space)
    else:
        w = np.ones(len(probs_list)) / len(probs_list)
    return w, space


def cv_blend_score(
    method: str,
    probs_list: list[np.ndarray],
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> float:
    """Honest dev estimate: fit blend on k-1 folds, score the held-out fold (OOF Macro-F1)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(probs_list[0], dtype=np.float64)
    for fit_idx, eval_idx in skf.split(probs_list[0], y):
        w, space = fit_blend(method, [p[fit_idx] for p in probs_list], y[fit_idx])
        oof[eval_idx] = combine([p[eval_idx] for p in probs_list], w, space)
    return _macro_f1(y, oof)


def _dist(preds: np.ndarray) -> dict[str, float]:
    frac = np.bincount(preds, minlength=3) / len(preds)
    return {LABELS[i]: round(float(frac[i]), 4) for i in range(3)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-family ensemble evaluation & test export.")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument(
        "--blend",
        choices=["auto", *BLEND_METHODS],
        default="auto",
        help="Blend method; 'auto' picks the best by 5-fold CV OOF Macro-F1 on dev.",
    )
    ap.add_argument(
        "--prior-match",
        action="store_true",
        help="Label-free test threshold adjustment so predicted class mix follows the train prior.",
    )
    ap.add_argument(
        "--predict-test", action="store_true", help="Write test_predictions.csv & score."
    )
    args = ap.parse_args()

    PATHS.ensure_dirs()
    val_recs = load_claims("val")
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)
    y_train = np.array([r.label_id for r in load_claims("train")], dtype=np.int64)
    train_prior = np.bincount(y_train, minlength=3) / len(y_train)

    tags, val_list, test_list = _load_available_models(args.models)
    for tag, vp in zip(tags, val_list, strict=True):
        logger.info("Component %-46s | Dev raw Macro-F1 = %.4f", tag, _macro_f1(y_val, vp))

    # ---- Honest blend selection via CV on dev --------------------------------
    methods = list(BLEND_METHODS) if args.blend == "auto" else [args.blend]
    cv_scores = {m: cv_blend_score(m, val_list, y_val) for m in methods}
    for m, s in cv_scores.items():
        logger.info("Blend %-14s | Dev 5-fold CV OOF Macro-F1 = %.4f", m, s)
    blend = max(cv_scores, key=cv_scores.__getitem__)
    blend_cv_f1 = cv_scores[blend]
    logger.info("Selected blend: %s (CV OOF Macro-F1 = %.4f)", blend, blend_cv_f1)

    ens_w, space = fit_blend(blend, val_list, y_val)
    val_blend = combine(val_list, ens_w, space)
    in_sample_f1 = _macro_f1(y_val, val_blend)
    logger.info(
        "Final weights (fit on full dev): %s | in-sample dev Macro-F1 = %.4f (optimistic)",
        {t: round(float(w), 4) for t, w in zip(tags, ens_w, strict=True)},
        in_sample_f1,
    )

    # ---- Class multipliers (CV-guarded) --------------------------------------
    cls_w, raw_f1, cv_mult_f1 = tune_class_multipliers_cv(val_blend, y_val)
    if cv_mult_f1 > raw_f1:
        final_cls_w = cls_w
        logger.info("Keeping CV class multipliers (cv_oof=%.4f > raw=%.4f).", cv_mult_f1, raw_f1)
    else:
        final_cls_w = np.ones(3, dtype=np.float64)
        logger.info("Using unweighted argmax (raw=%.4f >= cv_oof=%.4f).", raw_f1, cv_mult_f1)

    final_val_preds = apply_class_multipliers(val_blend, final_cls_w)

    # Dev-side diagnostic for prior matching. The target is the TRAIN prior, so dev
    # labels are never used: an honest estimate of the adjustment's effect on dev.
    dev_pm_w = prior_match_multipliers(val_blend, train_prior)
    dev_pm_f1 = float(
        f1_score(y_val, apply_class_multipliers(val_blend, dev_pm_w), average="macro")
    )
    logger.info("Prior-match diagnostic on dev: %.4f -> %.4f", in_sample_f1, dev_pm_f1)

    save_predictions_csv(
        PATHS.public_preds_dir / "dev_predictions.csv",
        val_recs,
        [ID2LABEL[int(i)] for i in final_val_preds],
    )
    summary = format_evaluation_summary(
        val_recs,
        y_val,
        final_val_preds,
        out_json=PATHS.artifacts_dir / "dev_ensemble_summary.json",
    )

    locked: dict[str, Any] = {
        "models": tags,
        "blend": blend,
        "blend_space": space,
        "blend_cv_oof_macro_f1": {k: round(v, 4) for k, v in cv_scores.items()},
        "ensemble_weights": [float(w) for w in ens_w],
        "class_multipliers": [float(w) for w in final_cls_w],
        "dev_cv_oof_macro_f1": round(blend_cv_f1, 4),
        "dev_in_sample_macro_f1": summary["macro_f1"],
        "dev_prior_match_diagnostic_macro_f1": round(dev_pm_f1, 4),
        "prior_match": bool(args.prior_match),
        "train_prior": {LABELS[i]: round(float(train_prior[i]), 4) for i in range(3)},
    }

    out_root = PATHS.root / "test_predictions.csv"
    if args.predict_test:
        test_recs = load_claims("test")
        test_blend = combine(test_list, ens_w, space)
        test_cls_w = (
            prior_match_multipliers(test_blend, train_prior) if args.prior_match else final_cls_w
        )
        test_preds = apply_class_multipliers(test_blend, test_cls_w)
        locked["test_class_multipliers"] = [float(w) for w in test_cls_w]
        locked["test_pred_distribution"] = _dist(test_preds)
        logger.info("Test predicted class distribution: %s", locked["test_pred_distribution"])
        verdicts = [ID2LABEL[int(i)] for i in test_preds]
        save_predictions_csv(out_root, test_recs, verdicts)
        save_predictions_csv(PATHS.public_preds_dir / "test_predictions.csv", test_recs, verdicts)

    (PATHS.artifacts_dir / "locked_ensemble_config.json").write_text(
        json.dumps(locked, indent=2), encoding="utf-8"
    )

    if args.predict_test and PATHS.test_gold.exists():
        subprocess.run(
            [
                sys.executable,
                str(PATHS.root / "evaluate_t3.py"),
                "--gold",
                str(PATHS.test_gold),
                "--pred",
                str(out_root),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
