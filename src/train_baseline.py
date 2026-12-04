"""Classical IR + ML baselines for ablation studies and probability ensembling."""

from __future__ import annotations

import logging
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.config import ID2LABEL, LABELS, PATHS, set_seed
from src.data import ClaimRecord, load_claims
from src.features import build_feature_matrix
from src.nli_features import nli_agg_path
from src.postprocess import save_predictions_csv
from src.retrieval import load_retrieved, retrieval_cache_path

logger = logging.getLogger(__name__)


def _format_claim_evidence_text(
    records: list[ClaimRecord],
    evidences: list[list[dict[str, Any]]],
    top_k: int = 5,
) -> list[str]:
    texts: list[str] = []
    for rec, evs in zip(records, evidences, strict=False):
        ev_str = " ".join(e["text"] for e in evs[:top_k])
        texts.append(f"{rec.claim} [SEP] {ev_str}")
    return texts


def train_claim_only_baseline(seed: int = 42) -> dict[str, Any]:
    """Ablation 0: Claim-only TF-IDF + class-balanced Logistic Regression (no retrieval)."""
    set_seed(seed)
    PATHS.ensure_dirs()

    train_recs = load_claims("train")
    val_recs = load_claims("val")
    test_recs = load_claims("test")

    y_train = np.array([r.label_id for r in train_recs], dtype=np.int64)
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)

    vec_word = TfidfVectorizer(ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2)
    vec_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, min_df=3
    )

    tr_txt = [r.claim for r in train_recs]
    va_txt = [r.claim for r in val_recs]
    te_txt = [r.claim for r in test_recs]

    X_tr = hstack([vec_word.fit_transform(tr_txt), vec_char.fit_transform(tr_txt)])
    X_va = hstack([vec_word.transform(va_txt), vec_char.transform(va_txt)])
    X_te = hstack([vec_word.transform(te_txt), vec_char.transform(te_txt)])

    clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(X_tr, y_train)

    val_probs = clf.predict_proba(X_va)
    test_probs = clf.predict_proba(X_te)
    val_preds = val_probs.argmax(axis=1)
    macro_f1 = float(f1_score(y_val, val_preds, average="macro"))

    np.save(PATHS.preds_dir / "claim_only_val_probs.npy", val_probs)
    np.save(PATHS.preds_dir / "claim_only_test_probs.npy", test_probs)
    save_predictions_csv(
        PATHS.public_preds_dir / "dev_claim_only.csv",
        val_recs,
        [ID2LABEL[int(i)] for i in val_preds],
    )
    logger.info("Baseline [claim_only] Dev Macro-F1: %.4f", macro_f1)
    return {"name": "claim_only", "dev_macro_f1": macro_f1}


def train_ir_lgbm_baseline(
    retrieval_mode: str = "rrf_rerank",
    top_k: int = 5,
    seed: int = 42,
    full_data: bool = False,
) -> dict[str, Any]:
    """Ablation 1: Out-of-fold TF-IDF linear stack + numerical/IR features -> LightGBM.

    The boosting-round count is chosen by 5-fold CV inside the training set (dev is never
    used for early stopping). With ``full_data=True``, additionally refits on train + dev
    with that round count and saves ``lgbm_<mode>_full_test_probs.npy``.
    """
    set_seed(seed)
    PATHS.ensure_dirs()

    train_recs = load_claims("train")
    val_recs = load_claims("val")
    test_recs = load_claims("test")

    tr_ev = load_retrieved(retrieval_cache_path("train", retrieval_mode))
    va_ev = load_retrieved(retrieval_cache_path("val", retrieval_mode))
    te_ev = load_retrieved(retrieval_cache_path("test", retrieval_mode))

    y_train = np.array([r.label_id for r in train_recs], dtype=np.int64)
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)

    # 1. Domain numerical + IR features (+ optional cached zero-shot NLI features)
    F_tr = build_feature_matrix(train_recs, tr_ev, top_k=top_k)
    F_va = build_feature_matrix(val_recs, va_ev, top_k=top_k)
    F_te = build_feature_matrix(test_recs, te_ev, top_k=top_k)

    if (
        nli_agg_path("train", retrieval_mode).exists()
        and nli_agg_path("val", retrieval_mode).exists()
        and nli_agg_path("test", retrieval_mode).exists()
    ):
        F_tr = np.hstack([F_tr, np.load(nli_agg_path("train", retrieval_mode))])
        F_va = np.hstack([F_va, np.load(nli_agg_path("val", retrieval_mode))])
        F_te = np.hstack([F_te, np.load(nli_agg_path("test", retrieval_mode))])
        logger.info("Stacked cached NLI features -> feature dim=%d", F_tr.shape[1])

    # 2. Out-of-fold TF-IDF LogisticRegression probabilities (claim + evidence)
    tr_txt = _format_claim_evidence_text(train_recs, tr_ev, top_k=top_k)
    va_txt = _format_claim_evidence_text(val_recs, va_ev, top_k=top_k)
    te_txt = _format_claim_evidence_text(test_recs, te_ev, top_k=top_k)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=80000, sublinear_tf=True, min_df=2)
    X_tr_txt = vec.fit_transform(tr_txt)
    X_va_txt = vec.transform(va_txt)
    X_te_txt = vec.transform(te_txt)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros((len(train_recs), len(LABELS)), dtype=np.float32)
    va_lr_probs = np.zeros((len(val_recs), len(LABELS)), dtype=np.float32)
    te_lr_probs = np.zeros((len(test_recs), len(LABELS)), dtype=np.float32)

    for tr_idx, hold_idx in skf.split(X_tr_txt, y_train):
        lr = LogisticRegression(C=1.5, class_weight="balanced", max_iter=1000, random_state=seed)
        lr.fit(X_tr_txt[tr_idx], y_train[tr_idx])
        oof_probs[hold_idx] = lr.predict_proba(X_tr_txt[hold_idx])
        va_lr_probs += lr.predict_proba(X_va_txt) / skf.n_splits
        te_lr_probs += lr.predict_proba(X_te_txt) / skf.n_splits

    # 3. Combine OOF linear probs + numerical/IR features for LightGBM
    X_tr_all = np.hstack([F_tr, oof_probs])
    X_va_all = np.hstack([F_va, va_lr_probs])
    X_te_all = np.hstack([F_te, te_lr_probs])

    lgbm_params: dict[str, Any] = {
        "objective": "multiclass",
        "num_class": len(LABELS),
        "class_weight": "balanced",
        "n_estimators": 1000,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "subsample_for_bin": 50000,
        # Row bagging is inactive: LightGBM applies `subsample` only when `subsample_freq`
        # > 0, which is not set. Left unchanged so the saved lgbm_* probabilities reproduce.
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 30,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    # Choose the number of boosting rounds by 5-fold CV inside the training set only.
    # Dev is never used for early stopping, so dev scores of this model stay unbiased.
    n_rounds = _select_rounds_on_train(X_tr_all, y_train, lgbm_params, seed=seed)
    model = lgb.LGBMClassifier(**{**lgbm_params, "n_estimators": n_rounds})
    model.fit(X_tr_all, y_train)

    val_probs = model.predict_proba(X_va_all)
    test_probs = model.predict_proba(X_te_all)
    val_preds = val_probs.argmax(axis=1)
    macro_f1 = float(f1_score(y_val, val_preds, average="macro"))

    tag = f"lgbm_{retrieval_mode}"
    np.save(PATHS.preds_dir / f"{tag}_val_probs.npy", val_probs)
    np.save(PATHS.preds_dir / f"{tag}_test_probs.npy", test_probs)
    save_predictions_csv(
        PATHS.public_preds_dir / f"dev_{tag}.csv",
        val_recs,
        [ID2LABEL[int(i)] for i in val_preds],
    )
    logger.info("Baseline [%s] Dev Macro-F1: %.4f", tag, macro_f1)

    if full_data:
        _refit_ir_lgbm_full(
            train_recs + val_recs,
            tr_ev + va_ev,
            test_recs,
            te_ev,
            F_all=np.vstack([F_tr, F_va]),
            F_te=F_te,
            n_estimators=n_rounds,
            params=model.get_params(),
            top_k=top_k,
            seed=seed,
            tag=f"{tag}_full",
        )
    return {"name": tag, "dev_macro_f1": macro_f1}


def _select_rounds_on_train(
    X: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    seed: int = 42,
    n_splits: int = 5,
    patience: int = 50,
) -> int:
    """Mean early-stopping round over a stratified K-fold split of the training data."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rounds: list[int] = []
    for fit_idx, hold_idx in skf.split(X, y):
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X[fit_idx],
            y[fit_idx],
            eval_set=[(X[hold_idx], y[hold_idx])],
            callbacks=[lgb.early_stopping(patience, verbose=False)],
        )
        rounds.append(int(m.best_iteration_ or params["n_estimators"]))
    n_rounds = max(int(round(float(np.mean(rounds)))), 1)
    logger.info("LightGBM rounds from train-only %d-fold CV: %s -> %d", n_splits, rounds, n_rounds)
    return n_rounds


def _refit_ir_lgbm_full(
    fit_recs: list,
    fit_ev: list,
    test_recs: list,
    te_ev: list,
    *,
    F_all: np.ndarray,
    F_te: np.ndarray,
    n_estimators: int,
    params: dict[str, Any],
    top_k: int,
    seed: int,
    tag: str,
) -> None:
    """Refit the TF-IDF OOF stack + LightGBM on train + dev with the train-CV round count."""
    y_all = np.array([r.label_id for r in fit_recs], dtype=np.int64)
    all_txt = _format_claim_evidence_text(fit_recs, fit_ev, top_k=top_k)
    te_txt = _format_claim_evidence_text(test_recs, te_ev, top_k=top_k)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=80000, sublinear_tf=True, min_df=2)
    X_all_txt = vec.fit_transform(all_txt)
    X_te_txt = vec.transform(te_txt)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros((len(fit_recs), len(LABELS)), dtype=np.float32)
    te_lr_probs = np.zeros((len(test_recs), len(LABELS)), dtype=np.float32)
    for tr_idx, hold_idx in skf.split(X_all_txt, y_all):
        lr = LogisticRegression(C=1.5, class_weight="balanced", max_iter=1000, random_state=seed)
        lr.fit(X_all_txt[tr_idx], y_all[tr_idx])
        oof_probs[hold_idx] = lr.predict_proba(X_all_txt[hold_idx])
        te_lr_probs += lr.predict_proba(X_te_txt) / skf.n_splits

    full_params = {**params, "n_estimators": n_estimators}
    model = lgb.LGBMClassifier(**full_params)
    model.fit(np.hstack([F_all, oof_probs]), y_all)
    test_probs = model.predict_proba(np.hstack([F_te, te_lr_probs]))
    np.save(PATHS.preds_dir / f"{tag}_test_probs.npy", test_probs)
    logger.info(
        "Full-data refit [%s]: %d claims, %d boosting rounds (from train-only CV).",
        tag,
        len(fit_recs),
        n_estimators,
    )
