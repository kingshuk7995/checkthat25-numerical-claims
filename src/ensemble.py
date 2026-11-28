"""Multi-family dev-tuned probability ensemble and final test prediction exporter."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score

from src.config import ID2LABEL, PATHS
from src.data import load_claims
from src.postprocess import (
    apply_class_multipliers,
    format_evaluation_summary,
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
) -> tuple[np.ndarray, float]:
    """Find non-negative simplex weights maximizing Macro-F1 on dev via Dirichlet + Nelder-Mead."""
    m = len(val_probs_list)
    if m == 1:
        w = np.array([1.0], dtype=np.float64)
        score = float(f1_score(y_val, val_probs_list[0].argmax(1), average="macro"))
        return w, score

    rng = np.random.default_rng(42)

    def blend(weights: np.ndarray) -> np.ndarray:
        w = np.maximum(weights, 0.0)
        w = w / max(float(w.sum()), 1e-12)
        out = np.zeros_like(val_probs_list[0], dtype=np.float64)
        for wi, pi in zip(w, val_probs_list, strict=True):
            out += wi * pi
        return out

    # Random Dirichlet search + individual corners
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
        s = float(f1_score(y_val, blend(c).argmax(1), average="macro"))
        if s > best_score:
            best_score = s
            best_w = c.copy()

    # Refine best weights with Nelder-Mead
    def neg_f1(raw_w: np.ndarray) -> float:
        return -float(f1_score(y_val, blend(raw_w).argmax(1), average="macro"))

    res = minimize(
        neg_f1,
        best_w,
        method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-4},
    )
    if -res.fun > best_score:
        best_w = np.maximum(res.x, 0.0)
        best_w = best_w / max(float(best_w.sum()), 1e-12)
        best_score = float(-res.fun)

    return best_w, best_score


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-family ensemble evaluation & test export.")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument(
        "--predict-test", action="store_true", help="Write test_predictions.csv & score."
    )
    args = ap.parse_args()

    PATHS.ensure_dirs()
    val_recs = load_claims("val")
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)

    tags, val_list, test_list = _load_available_models(args.models)
    for tag, vp in zip(tags, val_list, strict=True):
        s = float(f1_score(y_val, vp.argmax(1), average="macro"))
        logger.info("Component %-46s | Dev raw Macro-F1 = %.4f", tag, s)

    ens_w, raw_ens_f1 = optimize_ensemble_weights(val_list, y_val)
    logger.info(
        "Optimized ensemble weights: %s -> Dev raw Macro-F1 = %.4f",
        {t: round(float(w), 4) for t, w in zip(tags, ens_w, strict=True)},
        raw_ens_f1,
    )

    val_blend = sum(w * p for w, p in zip(ens_w, val_list, strict=True))
    cls_w, raw_f1, cv_f1 = tune_class_multipliers_cv(val_blend, y_val)

    # Use CV multipliers only if they improve CV OOF Macro-F1 over raw blend
    if cv_f1 > raw_f1:
        final_cls_w = cls_w
        logger.info("Keeping CV class multipliers (cv_oof=%.4f > raw=%.4f).", cv_f1, raw_f1)
    else:
        final_cls_w = np.ones(3, dtype=np.float64)
        logger.info("Using unweighted argmax (raw=%.4f >= cv_oof=%.4f).", raw_f1, cv_f1)

    final_val_preds = apply_class_multipliers(val_blend, final_cls_w)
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

    locked = {
        "models": tags,
        "ensemble_weights": [float(w) for w in ens_w],
        "class_multipliers": [float(w) for w in final_cls_w],
        "dev_raw_macro_f1": round(raw_f1, 4),
        "dev_cv_oof_macro_f1": round(cv_f1, 4),
        "dev_final_macro_f1": summary["macro_f1"],
    }
    (PATHS.artifacts_dir / "locked_ensemble_config.json").write_text(
        json.dumps(locked, indent=2), encoding="utf-8"
    )

    if args.predict_test:
        test_recs = load_claims("test")
        test_blend = sum(w * p for w, p in zip(ens_w, test_list, strict=True))
        test_preds = apply_class_multipliers(test_blend, final_cls_w)
        verdicts = [ID2LABEL[int(i)] for i in test_preds]

        out_root = PATHS.root / "test_predictions.csv"
        save_predictions_csv(out_root, test_recs, verdicts)
        save_predictions_csv(PATHS.public_preds_dir / "test_predictions.csv", test_recs, verdicts)

        if PATHS.test_gold.exists():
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
