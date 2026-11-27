"""Lightweight unit and smoke tests (no GPU or full corpus required)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import LABELS
from src.data import ClaimRecord, normalize_label, normalize_taxonomy
from src.features import build_feature_matrix, extract_numbers, extract_years
from src.postprocess import (
    apply_class_multipliers,
    save_predictions_csv,
    taxonomy_error_analysis,
    tune_class_multipliers_cv,
)


def test_label_and_taxonomy_normalization() -> None:
    assert normalize_label("Half True/False") == "Conflicting"
    assert normalize_label("conflicting") == "Conflicting"
    assert normalize_label("  true ") == "True"
    assert normalize_label("FALSE") == "False"
    assert normalize_taxonomy("temporal   ") == "temporal"
    assert normalize_taxonomy(None) == "unknown"


def test_claim_record_has_no_doc_field() -> None:
    rec = ClaimRecord(index=0, claim="40,000 children disappear each year.")
    assert not hasattr(rec, "doc")


def test_numerical_extraction_and_features() -> None:
    nums = extract_numbers("Govt distributed 35,000 crore LED bulbs and 40% saved.")
    assert any(abs(n - 35000e7) < 1.0 for n in nums)
    assert any(abs(n - 40.0) < 1e-6 for n in nums)
    assert extract_years("Between 2019 and 2022") == {2019, 2022}

    recs = [
        ClaimRecord(
            index=0,
            claim="35,000 crore LED bulbs were distributed in 2019.",
            label="False",
            label_id=1,
            taxonomy_label="statistical",
            sub_questions=("Were 35,000 crore LED bulbs distributed?",),
        )
    ]
    evs = [
        [
            {
                "doc_id": "1",
                "bm25_score": 12.5,
                "rrf_score": 0.04,
                "rerank_score": 3.2,
                "text": "False: approximately 35 crore LED bulbs were distributed in 2019.",
            }
        ]
    ]
    X = build_feature_matrix(recs, evs, top_k=5)
    assert X.shape == (1, 33)
    assert np.all(np.isfinite(X))


def test_postprocess_and_csv_schema() -> None:
    rng = np.random.default_rng(42)
    probs = rng.dirichlet([1.0, 2.0, 1.0], size=90)
    y = np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64)
    w, raw_f1, cv_f1 = tune_class_multipliers_cv(probs, y, n_splits=3, seed=42)
    assert w.shape == (3,)
    assert np.all(w > 0)
    preds = apply_class_multipliers(probs, w)
    assert set(preds.tolist()).issubset({0, 1, 2})

    recs = [
        ClaimRecord(
            index=i, claim=f"Claim {i}", taxonomy_label="temporal" if i % 2 == 0 else "statistical"
        )
        for i in range(90)
    ]
    tax = taxonomy_error_analysis(recs, y, preds)
    assert set(tax.keys()) == {"statistical", "temporal"}

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "preds.csv"
        save_predictions_csv(out, recs[:5], [LABELS[int(i)] for i in preds[:5]])
        df = pd.read_csv(out)
        assert list(df.columns) == ["index", "claim", "verdict"]
        assert list(df["index"]) == [0, 1, 2, 3, 4]


if __name__ == "__main__":
    test_label_and_taxonomy_normalization()
    test_claim_record_has_no_doc_field()
    test_numerical_extraction_and_features()
    test_postprocess_and_csv_schema()
    print("All smoke tests passed!")
