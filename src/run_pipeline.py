"""End-to-end reproducible CLI for CheckThat! 2025 Task 3."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.config import ID2LABEL, PATHS
from src.data import load_claims
from src.nli_features import run_nli_extraction
from src.postprocess import (
    apply_class_multipliers,
    format_evaluation_summary,
    save_predictions_csv,
    tune_blend_weight,
    tune_class_multipliers_cv,
)
from src.retrieval import run_retrieval
from src.train_baseline import train_claim_only_baseline, train_ir_lgbm_baseline
from src.train_mil import MILConfig, train_mil
from src.train_verifier import VerifierConfig, train_verifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _locked_config_path() -> Path:
    return PATHS.artifacts_dir / "locked_dev_config.json"


def stage_eval_dev(
    primary_tag: str,
    secondary_tag: str | None = "lgbm_rrf_rerank",
) -> None:
    """Legacy v1 system: tune a two-model blend + class multipliers on dev and lock them.

    Superseded by ``src.ensemble`` (the final 5-model system); kept to reproduce the v1 row.
    """
    PATHS.ensure_dirs()
    val_recs = load_claims("val")
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)

    p_val = np.load(PATHS.preds_dir / f"{primary_tag}_val_probs.npy")
    alpha = 1.0

    if secondary_tag:
        sec_path = PATHS.preds_dir / f"{secondary_tag}_val_probs.npy"
        if sec_path.exists():
            s_val = np.load(sec_path)
            alpha, _ = tune_blend_weight(p_val, s_val, y_val)
            p_val = alpha * p_val + (1.0 - alpha) * s_val
        else:
            logger.warning("Secondary probs not found (%s); using primary only.", sec_path)
            secondary_tag = None

    weights, raw_f1, cv_f1 = tune_class_multipliers_cv(p_val, y_val)
    final_val_preds = apply_class_multipliers(p_val, weights)

    save_predictions_csv(
        PATHS.public_preds_dir / "dev_predictions.csv",
        val_recs,
        [ID2LABEL[int(i)] for i in final_val_preds],
    )
    summary = format_evaluation_summary(
        val_recs,
        y_val,
        final_val_preds,
        out_json=PATHS.artifacts_dir / "dev_eval_summary.json",
    )

    locked = {
        "primary_tag": primary_tag,
        "secondary_tag": secondary_tag,
        "blend_alpha": alpha,
        "class_multipliers": [float(w) for w in weights],
        "dev_raw_macro_f1": raw_f1,
        "dev_cv_oof_macro_f1": cv_f1,
        "dev_final_macro_f1": summary["macro_f1"],
    }
    _locked_config_path().write_text(json.dumps(locked, indent=2), encoding="utf-8")
    logger.info("Locked dev configuration written to %s", _locked_config_path())


def stage_predict_test(run_scorer: bool = True) -> None:
    """Legacy v1 system: write test_predictions.csv from locked_dev_config.json and score it."""
    locked_path = _locked_config_path()
    assert locked_path.exists(), "Run --stage eval-dev before --stage predict-test."
    locked = json.loads(locked_path.read_text(encoding="utf-8"))

    test_recs = load_claims("test")
    p_test = np.load(PATHS.preds_dir / f"{locked['primary_tag']}_test_probs.npy")
    if locked.get("secondary_tag") and locked["blend_alpha"] < 1.0:
        s_test = np.load(PATHS.preds_dir / f"{locked['secondary_tag']}_test_probs.npy")
        alpha = float(locked["blend_alpha"])
        p_test = alpha * p_test + (1.0 - alpha) * s_test

    weights = np.asarray(locked["class_multipliers"], dtype=np.float64)
    test_preds = apply_class_multipliers(p_test, weights)

    verdicts = [ID2LABEL[int(i)] for i in test_preds]
    out_csv = PATHS.root / "test_predictions.csv"
    save_predictions_csv(out_csv, test_recs, verdicts)
    save_predictions_csv(PATHS.public_preds_dir / "test_predictions.csv", test_recs, verdicts)

    if run_scorer and PATHS.test_gold.exists():
        logger.info("Running official scorer evaluate_t3.py on test_predictions.csv...")
        subprocess.run(
            [
                sys.executable,
                str(PATHS.root / "evaluate_t3.py"),
                "--gold",
                str(PATHS.test_gold),
                "--pred",
                str(out_csv),
            ],
            check=True,
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="CheckThat! 2025 Task 3: Fact-Checking Numerical Claims Pipeline"
    )
    ap.add_argument(
        "--stage",
        choices=["retrieve", "nli", "baseline", "train", "mil", "eval-dev", "predict-test", "all"],
        required=True,
        help=(
            "Pipeline stage. 'all' runs retrieve, nli, baseline and train. 'eval-dev' and "
            "'predict-test' are the legacy v1 two-model blend and overwrite "
            "test_predictions.csv and predictions/dev_predictions.csv, so they only run when "
            "requested explicitly; the final 5-model system is built with "
            "`python -m src.select_final` and `python -m src.ensemble --full` (see README)."
        ),
    )
    ap.add_argument(
        "--retrieval-mode",
        choices=[
            "bm25_claim",
            "rrf",
            "prf_rrf",
            "rrf_rerank",
            "prf_rrf_rerank",
            "dense_rrf_rerank",
        ],
        default="rrf_rerank",
    )
    ap.add_argument("--reranker-model", default="BAAI/bge-reranker-base")
    ap.add_argument(
        "--verifier-model",
        default="FacebookAI/roberta-base",
    )
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing (recommended for large models on 8GB VRAM).",
    )
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile.")
    ap.add_argument(
        "--loss-type",
        choices=["ce", "logit_adjusted", "label_smooth_only"],
        default="ce",
    )
    ap.add_argument(
        "--numeric-facts",
        action="store_true",
        help="Prepend computed numeric 'Facts:' to the evidence (ablation; off for the ensemble).",
    )
    ap.add_argument(
        "--run-tag",
        default=None,
        help="Override the output tag (e.g. roberta_large_mnli_numfacts_ce_k3 for ablations).",
    )
    ap.add_argument("--force", action="store_true", help="Recompute cached retrieval.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--full-data",
        action="store_true",
        help="train/baseline: also train on dev for a fixed --epochs (saves *_full test probs).",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    use_compile = not args.no_compile

    verifier_cfg = VerifierConfig(
        model_name=args.verifier_model,
        retrieval_mode=args.retrieval_mode,
        top_k=args.top_k,
        max_length=args.max_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        use_grad_checkpointing=args.grad_checkpointing,
        use_compile=use_compile,
        loss_type=args.loss_type,
        use_numeric_facts=args.numeric_facts,
        seed=args.seed,
        run_tag=args.run_tag,
        full_data=args.full_data,
    )

    if args.stage in ("retrieve", "all"):
        run_retrieval(
            mode=args.retrieval_mode,
            reranker_model=args.reranker_model,
            use_compile=use_compile,
            force=args.force,
        )

    if args.stage in ("nli", "all"):
        run_nli_extraction(
            retrieval_mode=args.retrieval_mode,
            force=args.force,
        )

    if args.stage in ("baseline", "all"):
        train_claim_only_baseline(seed=args.seed)
        train_ir_lgbm_baseline(
            retrieval_mode=args.retrieval_mode,
            top_k=args.top_k,
            seed=args.seed,
            full_data=args.full_data,
        )

    if args.stage in ("train", "all"):
        train_verifier(verifier_cfg)

    if args.stage == "mil":
        train_mil(
            MILConfig(
                model_name=args.verifier_model,
                retrieval_mode=args.retrieval_mode,
                top_k=args.top_k,
                max_length=min(args.max_length, 256),
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                lr=args.lr,
                seed=args.seed,
                full_data=args.full_data,
            )
        )

    # The legacy v1 stages are deliberately not part of "all": they would overwrite the
    # final system's prediction files.
    if args.stage == "eval-dev":
        stage_eval_dev(
            primary_tag=verifier_cfg.tag,
            secondary_tag=f"lgbm_{args.retrieval_mode}",
        )

    if args.stage == "predict-test":
        stage_predict_test(run_scorer=True)


if __name__ == "__main__":
    main()
