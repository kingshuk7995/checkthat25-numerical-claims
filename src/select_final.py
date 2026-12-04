"""Strict, dev-only selection of the final ensemble recipe (nested, repeated CV).

Protocol (fixed before any test scoring):

* Candidates: per-model temperature calibration {off, on} x blend {mean, geo, optimized,
  optimized_geo, stacker} x decision rule {argmax, CV-fitted class multipliers,
  label-free prior matching to the TRAIN label mix}: 30 recipes.
* Each recipe is scored by 5-fold stratified CV on dev, repeated 5 times with different
  splits. Everything a recipe fits (temperatures, blend weights, stacker, multipliers) is
  fitted on the 4 training folds only and applied to the held-out fold.
* Selection uses the one-standard-error rule: among recipes whose mean CV Macro-F1 is within
  one standard error of the best, pick the simplest (fewest fitted components); ties go to
  the higher mean. This guards against choosing a recipe that won by noise.
* The chosen recipe is then fitted on all of dev and locked in
  ``artifacts/locked_ensemble_config.json``. ``python -m src.ensemble --full`` applies it to
  the members retrained on train + dev and scores test once.

Test labels are never read here.
"""

from __future__ import annotations

import argparse
import json
import logging
from itertools import product
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.calibrate import apply_temperature, fit_temperature
from src.config import ID2LABEL, LABELS, PATHS
from src.data import load_claims
from src.ensemble import (
    BLEND_METHODS,
    DEFAULT_MODELS,
    _stacker_features,
    combine,
    fit_blend,
    fit_stacker,
)
from src.postprocess import (
    apply_class_multipliers,
    format_evaluation_summary,
    prior_match_multipliers,
    save_predictions_csv,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DECISION_RULES = ("argmax", "multipliers", "prior_match")
_BLEND_COMPLEXITY = {"mean": 0, "geo": 0, "optimized": 1, "optimized_geo": 1, "stacker": 2}


def fast_macro_f1(y: np.ndarray, pred: np.ndarray, n_cls: int = 3) -> float:
    """Macro-F1 from a confusion matrix (same value as sklearn, much faster)."""
    cm = np.bincount(y * n_cls + pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean())


def fit_multipliers_grid(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Class multipliers (True fixed at 1) maximizing Macro-F1 over a log-spaced grid."""
    grid = np.exp(np.linspace(-0.7, 0.7, 29))
    best_w, best_s = np.ones(3), fast_macro_f1(y, probs.argmax(1))
    for w1, w2 in product(grid, grid):
        w = np.array([1.0, w1, w2])
        s = fast_macro_f1(y, (probs * w).argmax(1))
        if s > best_s + 1e-12:
            best_s, best_w = s, w
    return best_w


def complexity(calibrate: bool, blend: str, rule: str) -> int:
    return int(calibrate) + _BLEND_COMPLEXITY[blend] + (rule != "argmax")


class FittedBlend:
    """A blend (with optional temperatures) fitted on one set of dev rows."""

    def __init__(self, calibrate: bool, blend: str, probs: list[np.ndarray], y: np.ndarray):
        self.calibrate, self.blend = calibrate, blend
        self.temps = [fit_temperature(p, y)[0] for p in probs] if calibrate else None
        cal = self._cal(probs)
        if blend == "stacker":
            self.stacker = fit_stacker(cal, y)
            self.weights, self.space = np.ones(len(probs)) / len(probs), "stacker"
        else:
            self.stacker = None
            self.weights, self.space = fit_blend(blend, cal, y)

    def _cal(self, probs: list[np.ndarray]) -> list[np.ndarray]:
        if self.temps is None:
            return probs
        return [apply_temperature(p, t) for p, t in zip(probs, self.temps, strict=True)]

    def predict(self, probs: list[np.ndarray]) -> np.ndarray:
        cal = self._cal(probs)
        if self.stacker is not None:
            return self.stacker.predict_proba(_stacker_features(cal))
        return combine(cal, self.weights, self.space)


def _decide(
    rule: str, fit_scores: np.ndarray, y_fit: np.ndarray, eval_scores: np.ndarray, prior: np.ndarray
) -> np.ndarray:
    if rule == "argmax":
        return eval_scores.argmax(1)
    if rule == "multipliers":
        return apply_class_multipliers(eval_scores, fit_multipliers_grid(fit_scores, y_fit))
    return apply_class_multipliers(eval_scores, prior_match_multipliers(eval_scores, prior))


def nested_cv(
    val_list: list[np.ndarray],
    y: np.ndarray,
    train_prior: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 5,
) -> dict[tuple[bool, str, str], np.ndarray]:
    """Fold-level Macro-F1, shape (n_repeats, n_splits), for every candidate recipe."""
    keys = list(product((False, True), BLEND_METHODS, DECISION_RULES))
    scores = {k: np.zeros((n_repeats, n_splits)) for k in keys}
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1000 + r)
        for f, (fit_idx, ev_idx) in enumerate(skf.split(val_list[0], y)):
            fit_p = [p[fit_idx] for p in val_list]
            ev_p = [p[ev_idx] for p in val_list]
            for calibrate, blend in product((False, True), BLEND_METHODS):
                fb = FittedBlend(calibrate, blend, fit_p, y[fit_idx])
                fit_s, ev_s = fb.predict(fit_p), fb.predict(ev_p)
                for rule in DECISION_RULES:
                    pred = _decide(rule, fit_s, y[fit_idx], ev_s, train_prior)
                    scores[(calibrate, blend, rule)][r, f] = fast_macro_f1(y[ev_idx], pred)
        logger.info("Repeat %d/%d done", r + 1, n_repeats)
    return scores


def select(scores: dict[tuple[bool, str, str], np.ndarray]) -> tuple[tuple, list[dict]]:
    """One-standard-error rule over the candidate recipes."""
    table = []
    for (calibrate, blend, rule), s in scores.items():
        se = float(np.mean(s.std(axis=1, ddof=1) / np.sqrt(s.shape[1])))
        table.append(
            {
                "calibrate": calibrate,
                "blend": blend,
                "decision": rule,
                "cv_macro_f1": round(float(s.mean()), 4),
                "se": round(se, 4),
                "complexity": complexity(calibrate, blend, rule),
            }
        )
    table.sort(key=lambda row: -row["cv_macro_f1"])
    best = table[0]
    threshold = best["cv_macro_f1"] - best["se"]
    eligible = [row for row in table if row["cv_macro_f1"] >= threshold]
    chosen = min(eligible, key=lambda row: (row["complexity"], -row["cv_macro_f1"]))
    return (chosen["calibrate"], chosen["blend"], chosen["decision"]), table


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict dev-only selection of the final recipe.")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    val_recs = load_claims("val")
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)
    y_train = np.array([r.label_id for r in load_claims("train")], dtype=np.int64)
    train_prior = np.bincount(y_train, minlength=3) / len(y_train)
    val_list = [np.load(PATHS.preds_dir / f"{t}_val_probs.npy") for t in args.models]

    scores = nested_cv(val_list, y_val, train_prior, n_repeats=args.repeats)
    (calibrate, blend, rule), table = select(scores)
    chosen_row = next(
        r for r in table if (r["calibrate"], r["blend"], r["decision"]) == (calibrate, blend, rule)
    )
    logger.info("Top recipes by CV Macro-F1:")
    for row in table[:8]:
        logger.info("  %s", row)
    logger.info("Selected (1-SE rule): %s", chosen_row)

    # Fit the chosen recipe on all of dev and lock it.
    fb = FittedBlend(calibrate, blend, val_list, y_val)
    dev_scores = fb.predict(val_list)
    cls_w = fit_multipliers_grid(dev_scores, y_val) if rule == "multipliers" else np.ones(3)
    dev_preds = apply_class_multipliers(dev_scores, cls_w)

    save_predictions_csv(
        PATHS.public_preds_dir / "dev_predictions.csv",
        val_recs,
        [ID2LABEL[int(i)] for i in dev_preds],
    )
    summary = format_evaluation_summary(
        val_recs, y_val, dev_preds, out_json=PATHS.artifacts_dir / "dev_ensemble_summary.json"
    )
    locked: dict[str, Any] = {
        "selection": (
            f"strict nested CV on dev, 5 folds x {args.repeats} repeats, one-standard-error rule"
        ),
        "models": args.models,
        "calibrate": calibrate,
        "blend": blend,
        "blend_space": fb.space,
        "decision": rule,
        "prior_match": rule == "prior_match",
        "ensemble_weights": [float(w) for w in fb.weights],
        "class_multipliers": [float(w) for w in cls_w],
        "temperatures": (
            {t: round(float(v), 4) for t, v in zip(args.models, fb.temps, strict=True)}
            if fb.temps is not None
            else {}
        ),
        "dev_cv_macro_f1": chosen_row["cv_macro_f1"],
        "dev_cv_se": chosen_row["se"],
        "dev_in_sample_macro_f1": summary["macro_f1"],
        "train_prior": {LABELS[i]: round(float(train_prior[i]), 4) for i in range(3)},
        "candidates": table,
    }
    if fb.stacker is not None:
        locked["stacker"] = {
            "coef": fb.stacker.coef_.tolist(),
            "intercept": fb.stacker.intercept_.tolist(),
            "classes": fb.stacker.classes_.tolist(),
        }
    (PATHS.artifacts_dir / "locked_ensemble_config.json").write_text(
        json.dumps(locked, indent=2), encoding="utf-8"
    )
    logger.info("Locked recipe written to artifacts/locked_ensemble_config.json")


if __name__ == "__main__":
    main()
