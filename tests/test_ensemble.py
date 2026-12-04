"""Tests for the final ensemble recipe and its reproducibility (CPU only, no GPU)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import ID2LABEL, PATHS
from src.ensemble import DEFAULT_MODELS, combine, cv_blend_score
from src.postprocess import apply_class_multipliers, prior_match_multipliers
from src.run_pipeline import build_parser
from src.train_soft_prompt import _format_user_input
from src.train_verifier import VerifierConfig


def test_combine_geo_and_arith_are_normalized() -> None:
    rng = np.random.default_rng(0)
    probs = [rng.dirichlet([1.0, 1.0, 1.0], size=20) for _ in range(3)]
    w = np.ones(3) / 3
    for space in ("arith", "geo"):
        out = combine(probs, w, space)
        assert out.shape == (20, 3)
        assert np.allclose(out.sum(axis=1), 1.0)
    # A single member with weight 1 is returned unchanged by both spaces.
    one_hot_w = np.array([1.0, 0.0, 0.0])
    assert np.allclose(combine(probs, one_hot_w, "arith"), probs[0])
    assert np.allclose(combine(probs, one_hot_w, "geo"), probs[0], atol=1e-6)


def test_prior_match_reaches_target_distribution() -> None:
    rng = np.random.default_rng(1)
    probs = rng.dirichlet([1.0, 4.0, 1.0], size=2000)  # heavily skewed to class 1
    target = np.array([0.2, 0.55, 0.25])
    w = prior_match_multipliers(probs, target)
    dist = np.bincount(apply_class_multipliers(probs, w), minlength=3) / len(probs)
    assert np.abs(dist - target).sum() < 0.02
    assert w[0] == pytest.approx(1.0)


def test_cv_blend_score_equal_weights_is_label_free() -> None:
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, size=300)
    probs = [rng.dirichlet([1.0, 1.0, 1.0], size=300) for _ in range(2)]
    score, oof = cv_blend_score("geo", probs, y, n_splits=3)
    # Equal-weight geo involves no fitting, so OOF predictions equal the full-data blend.
    assert np.allclose(oof, combine(probs, np.ones(2) / 2, "geo"))
    assert 0.0 <= score <= 1.0


def test_verifier_and_prompt_defaults_match_saved_members() -> None:
    """Ensemble members were trained without the computed 'Facts:' prefix."""
    cfg = VerifierConfig(model_name="FacebookAI/roberta-large-mnli", top_k=3)
    assert cfg.use_numeric_facts is False
    assert cfg.tag == "roberta_large_mnli_rrf_rerank_k3"
    assert VerifierConfig(full_data=True).tag == "roberta_base_rrf_rerank_k5_full"

    args = build_parser().parse_args(["--stage", "train"])
    assert args.numeric_facts is False and args.run_tag is None

    text = _format_user_input("GDP grew 5% in 2020.", [{"text": "GDP grew 3% in 2020."}], 3)
    assert text.startswith("Claim: GDP grew 5% in 2020.\nEvidence:\n[1]")


def test_default_models_match_locked_config() -> None:
    locked_path = PATHS.artifacts_dir / "locked_ensemble_config.json"
    if not locked_path.exists():
        pytest.skip("locked_ensemble_config.json not available (run fetch_data --with-artifacts)")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    assert DEFAULT_MODELS == locked["models"]


def test_final_test_predictions_reproduce_from_saved_probs() -> None:
    """Re-derive test_predictions.csv from the saved train+dev member probabilities."""
    locked_path = PATHS.artifacts_dir / "locked_ensemble_config.json"
    needed = [PATHS.preds_dir / f"{t}_full_test_probs.npy" for t in DEFAULT_MODELS]
    if not locked_path.exists() or not all(p.exists() for p in needed):
        pytest.skip("cached artifacts not available (run fetch_data --with-artifacts)")
    if not (PATHS.train_claims.exists() and PATHS.val_claims.exists()):
        pytest.skip("dataset not available")
    from src.calibrate import apply_temperature
    from src.data import load_claims

    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    temps = locked.get("temperatures", {})
    probs = [
        apply_temperature(np.load(p), float(temps[t])) if t in temps else np.load(p)
        for t, p in zip(DEFAULT_MODELS, needed, strict=True)
    ]
    assert locked["blend_space"] != "stacker", "extend this test for a stacker recipe"
    blend = combine(probs, np.asarray(locked["ensemble_weights"]), locked["blend_space"])
    if locked.get("prior_match"):
        y_all = np.array([r.label_id for s in ("train", "val") for r in load_claims(s)])
        w = prior_match_multipliers(blend, np.bincount(y_all, minlength=3) / len(y_all))
    else:
        w = np.asarray(locked["class_multipliers"])
    preds = [ID2LABEL[int(i)] for i in apply_class_multipliers(blend, w)]

    committed = pd.read_csv(PATHS.root / "test_predictions.csv")
    assert list(committed["index"]) == list(range(len(preds)))
    assert committed["verdict"].tolist() == preds


def test_dev_predictions_reproduce_from_saved_probs() -> None:
    """Re-derive predictions/dev_predictions.csv from the train-only dev probabilities."""
    locked_path = PATHS.artifacts_dir / "locked_ensemble_config.json"
    needed = [PATHS.preds_dir / f"{t}_val_probs.npy" for t in DEFAULT_MODELS]
    dev_csv = PATHS.public_preds_dir / "dev_predictions.csv"
    if not locked_path.exists() or not dev_csv.exists() or not all(p.exists() for p in needed):
        pytest.skip("saved dev probabilities or locked config not available")
    from src.calibrate import apply_temperature

    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    if locked["blend_space"] == "stacker" or locked.get("prior_match"):
        pytest.skip("extend this test for stacker / prior-matching recipes")
    temps = locked.get("temperatures", {})
    probs = [
        apply_temperature(np.load(p), float(temps[t])) if t in temps else np.load(p)
        for t, p in zip(DEFAULT_MODELS, needed, strict=True)
    ]
    blend = combine(probs, np.asarray(locked["ensemble_weights"]), locked["blend_space"])
    preds = apply_class_multipliers(blend, np.asarray(locked["class_multipliers"]))
    committed = pd.read_csv(dev_csv)
    assert committed["verdict"].tolist() == [ID2LABEL[int(i)] for i in preds]


def test_submission_files_follow_the_brief_format() -> None:
    """test_predictions.csv: header, 3,656 rows in test-file order, valid verdicts."""
    root_csv = PATHS.root / "test_predictions.csv"
    copy_csv = PATHS.public_preds_dir / "test_predictions.csv"
    if not root_csv.exists():
        pytest.skip("test_predictions.csv not available")
    df = pd.read_csv(root_csv)
    assert list(df.columns) == ["index", "claim", "verdict"]
    assert list(df["index"]) == list(range(3656))
    assert set(df["verdict"]) <= {"True", "False", "Conflicting"}
    if copy_csv.exists():
        assert root_csv.read_bytes() == copy_csv.read_bytes()
    if PATHS.test_claims.exists():
        test = json.loads(PATHS.test_claims.read_text(encoding="utf-8"))
        assert df["claim"].tolist() == [c["claim"] for c in test]
