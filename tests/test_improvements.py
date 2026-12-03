"""Unit tests for Phase 0, 2, 3, and 4 improvements (no GPU or dataset required)."""

from __future__ import annotations

import numpy as np

from src.bootstrap import bootstrap_metrics, paired_bootstrap
from src.calibrate import (
    apply_temperature,
    calibration_shift_check,
    compute_ece,
    fit_temperature,
    pairwise_diversity_report,
)
from src.nli_features import (
    NLI_FEATURE_NAMES,
    aggregate_nli_features,
    build_evidence_pool,
    resolve_nli_label_indices,
)
from src.train_verifier import compute_nli_head_perm


def test_nli_head_permutations() -> None:
    deberta_id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
    assert compute_nli_head_perm(deberta_id2label) == [0, 2, 1]

    roberta_id2label = {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}
    assert compute_nli_head_perm(roberta_id2label) == [2, 0, 1]

    assert resolve_nli_label_indices(deberta_id2label) == (0, 1, 2)
    assert resolve_nli_label_indices(roberta_id2label) == (2, 1, 0)


def test_bootstrap_and_paired_bootstrap() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 3, size=300)
    pred_a = y.copy()
    pred_a[:120] = (pred_a[:120] + 1) % 3  # 60% acc
    pred_b = y.copy()
    pred_b[:30] = (pred_b[:30] + 1) % 3  # 90% acc

    m = bootstrap_metrics(y, pred_b, n_resamples=200, seed=42)
    assert m["macro_f1_ci95"][0] <= m["macro_f1"] <= m["macro_f1_ci95"][1]

    pb = paired_bootstrap(y, pred_a, pred_b, n_resamples=200, seed=42)
    assert pb["delta_macro_f1"] > 0.2
    assert pb["accept_90pct"] is True


def test_nli_pool_and_aggregation() -> None:
    cevs = [{"doc_id": f"d{i}", "text": f"ev {i}", "rerank_score": 5.0 - i} for i in range(5)]
    sqevs = [
        [{"doc_id": "d1", "text": "ev 1"}, {"doc_id": "sq1", "text": "sq 1"}],
        [{"doc_id": "sq2", "text": "sq 2"}],
    ]
    pool, sq_ids = build_evidence_pool(cevs, sqevs)
    assert len(pool) == 7  # 5 + 2 unique subq docs
    assert sq_ids == [["d1", "sq1"], ["sq2"]]

    pair_probs = np.array(
        [
            [0.85, 0.10, 0.05],  # strong entail
            [0.10, 0.10, 0.80],  # strong contra
            [0.20, 0.60, 0.20],
            [0.30, 0.40, 0.30],
            [0.40, 0.40, 0.20],
            [0.75, 0.15, 0.10],
            [0.10, 0.20, 0.70],
        ],
        dtype=np.float32,
    )
    scores = np.linspace(5.0, 1.0, len(pool), dtype=np.float32)
    feats = aggregate_nli_features(pair_probs, scores, [p["doc_id"] for p in pool], sq_ids)
    assert feats.shape == (len(NLI_FEATURE_NAMES),)
    assert np.all(np.isfinite(feats))
    dis_idx = NLI_FEATURE_NAMES.index("nli_disagreement_flag")
    assert feats[dis_idx] == 1.0


def test_calibration_and_diversity() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, size=200)
    logits = np.zeros((200, 3), dtype=np.float64)
    logits[np.arange(200), y] = 0.8
    logits += rng.normal(0, 1.2, size=(200, 3))
    # Overconfident logits (scale by 4)
    overconf = np.exp(logits * 4.0)
    overconf /= overconf.sum(axis=1, keepdims=True)

    t, ece_b, ece_a = fit_temperature(overconf, y)
    assert t > 1.0
    assert ece_a <= ece_b + 1e-4
    assert compute_ece(apply_temperature(overconf, t), y) <= ece_b + 1e-4

    div = pairwise_diversity_report(["m1", "m2"], [overconf, overconf], agree_threshold=0.90)
    assert len(div["redundant_pairs"]) == 1

    shift = calibration_shift_check(["m1"], [overconf], [apply_temperature(overconf, t)])
    assert shift["m1"]["full_data_mean_conf"] < shift["m1"]["train_only_mean_conf"]


if __name__ == "__main__":
    test_nli_head_permutations()
    test_bootstrap_and_paired_bootstrap()
    test_nli_pool_and_aggregation()
    test_calibration_and_diversity()
    print("All improvement tests passed!")
