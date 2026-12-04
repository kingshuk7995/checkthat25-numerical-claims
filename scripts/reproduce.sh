#!/usr/bin/env bash
# End-to-end reproduction script for CheckThat! 2025 Task 3 (final 5-model system).
# Usage:
#   bash scripts/reproduce.sh --cached   # Rebuild the ensemble from saved probabilities (minutes, CPU)
#   bash scripts/reproduce.sh --full     # Retrain everything from scratch (many GPU hours)
#
# --cached needs only the dataset (scripts/fetch_data.py) and the tracked artifacts/preds/; it reproduces
# test_predictions.csv exactly (test Macro-F1 0.5730). --full retrains on GPU; expect about
# +/- 0.005 Macro-F1 drift from bf16, torch.compile and 4-bit QLoRA non-determinism.

set -euo pipefail

MODE="${1:---cached}"
SEED=42

if [[ "$MODE" != "--cached" && "$MODE" != "--full" ]]; then
  echo "Usage: $0 [--cached | --full]"
  exit 1
fi

echo "[reproduce.sh] Mode: $MODE (seed=$SEED)"

if [[ "$MODE" == "--full" ]]; then
  echo "[1/8] Fetching dataset (if missing)..."
  uv run python scripts/fetch_data.py

  echo "[2/8] Stage 1 & 2 retrieval (BM25 + sub-question RRF + BGE reranker)..."
  uv run python main.py --stage retrieve --retrieval-mode rrf_rerank --seed "$SEED"

  echo "[3/8] Evidence-pool zero-shot NLI features (inputs to LightGBM)..."
  uv run python main.py --stage nli --retrieval-mode rrf_rerank --seed "$SEED"

  echo "[4/8] Claim-only baseline + LightGBM (49 numeric/IR + 20 NLI features), train-only and train+dev..."
  uv run python main.py --stage baseline --retrieval-mode rrf_rerank --full-data --seed "$SEED"

  echo "[5/8] Encoder verifiers (train-only, dev-selected epoch)..."
  uv run python main.py --stage train --verifier-model FacebookAI/roberta-base \
    --retrieval-mode rrf_rerank --top-k 5 --max-length 512 --epochs 4 \
    --batch-size 8 --grad-accum 4 --lr 2e-5 --seed "$SEED"
  uv run python main.py --stage train --verifier-model FacebookAI/roberta-large-mnli \
    --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 \
    --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --seed "$SEED"

  echo "[6/8] 4-bit QLoRA open LLMs (train-only)..."
  uv run python -m src.train_qlora --model Qwen/Qwen2.5-3B-Instruct \
    --lora-r 16 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4 \
    --top-k 3 --max-length 448 --seed "$SEED"
  uv run python -m src.train_qlora --model Qwen/Qwen3-4B \
    --lora-r 16 --epochs 2 --batch-size 2 --grad-accum 16 --lr 1.5e-4 \
    --top-k 5 --max-length 576 --seed "$SEED"

  echo "[7/8] Lock the recipe on dev (nested 5x5-fold CV, one-SE rule), then retrain members on train + dev..."
  uv run python -m src.select_final
  uv run python main.py --stage train --verifier-model FacebookAI/roberta-base \
    --retrieval-mode rrf_rerank --top-k 5 --max-length 512 --epochs 4 \
    --batch-size 8 --grad-accum 4 --lr 2e-5 --full-data --seed "$SEED"
  uv run python main.py --stage train --verifier-model FacebookAI/roberta-large-mnli \
    --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 \
    --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --full-data --seed "$SEED"
  uv run python -m src.train_qlora --model Qwen/Qwen2.5-3B-Instruct \
    --lora-r 16 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4 \
    --top-k 3 --max-length 448 --full-data --seed "$SEED"
  uv run python -m src.train_qlora --model Qwen/Qwen3-4B \
    --lora-r 16 --epochs 2 --batch-size 2 --grad-accum 16 --lr 1.5e-4 \
    --top-k 5 --max-length 576 --full-data --seed "$SEED"
else
  echo "[cached] Re-selecting the recipe on dev from saved probabilities (nested CV)..."
  uv run python -m src.select_final
fi

echo "[8/8] Final system: locked recipe on the train+dev members (scores test once)..."
uv run python -m src.ensemble --full

echo "[Official Scorer] Evaluating dev & test predictions..."
uv run python evaluate_t3.py --gold data/English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
uv run python -m src.bootstrap --gold data/English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
if [[ -f "data/English/english_test_gold_labels.json" && -f "test_predictions.csv" ]]; then
  uv run python evaluate_t3.py --gold data/English/english_test_gold_labels.json --pred test_predictions.csv
  uv run python -m src.bootstrap --gold data/English/english_test_gold_labels.json --pred test_predictions.csv
fi
