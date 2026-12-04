"""Tests for the strict dev-only recipe selection (src/select_final.py)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from src.select_final import (
    FittedBlend,
    complexity,
    fast_macro_f1,
    fit_multipliers_grid,
    select,
)


def test_fast_macro_f1_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = rng.integers(0, 3, 300)
        p = rng.integers(0, 3, 300)
        expected = f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)
        assert abs(fast_macro_f1(y, p) - expected) < 1e-12


def test_one_standard_error_rule_prefers_simpler_recipe() -> None:
    # A complex recipe wins by less than one SE, so the simple one must be chosen.
    simple = np.full((5, 5), 0.60) + np.random.default_rng(1).normal(0, 0.02, (5, 5))
    complex_ = simple + 0.002
    scores = {
        (False, "geo", "argmax"): simple,
        (True, "stacker", "multipliers"): complex_,
    }
    chosen, table = select(scores)
    assert chosen == (False, "geo", "argmax")
    assert table[0]["blend"] == "stacker"  # best mean is still reported first


def test_one_standard_error_rule_keeps_clear_winner() -> None:
    base = np.full((5, 5), 0.60) + np.random.default_rng(2).normal(0, 0.002, (5, 5))
    scores = {
        (False, "geo", "argmax"): base,
        (False, "optimized", "argmax"): base + 0.05,
    }
    chosen, _ = select(scores)
    assert chosen == (False, "optimized", "argmax")


def test_complexity_ordering() -> None:
    assert complexity(False, "geo", "argmax") == 0
    assert complexity(True, "stacker", "prior_match") == 4


def test_multiplier_grid_does_not_hurt_in_sample() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 3, 400)
    probs = rng.dirichlet(np.ones(3), 400)
    w = fit_multipliers_grid(probs, y)
    assert w[0] == 1.0
    assert fast_macro_f1(y, (probs * w).argmax(1)) >= fast_macro_f1(y, probs.argmax(1))


def test_stacker_round_trip_matches_saved_coefficients() -> None:
    """run_full rebuilds the stacker from its saved coefficients; outputs must match."""
    from sklearn.linear_model import LogisticRegression

    from src.ensemble import _stacker_features

    rng = np.random.default_rng(4)
    y = rng.integers(0, 3, 300)
    probs = [rng.dirichlet(np.ones(3), 300) for _ in range(3)]
    fb = FittedBlend(False, "stacker", probs, y)
    clf = LogisticRegression()
    clf.coef_ = np.asarray(fb.stacker.coef_.tolist())
    clf.intercept_ = np.asarray(fb.stacker.intercept_.tolist())
    clf.classes_ = np.asarray(fb.stacker.classes_.tolist())
    np.testing.assert_allclose(
        clf.predict_proba(_stacker_features(probs)), fb.predict(probs), atol=1e-12
    )
