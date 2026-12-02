#!/usr/bin/env bash
# End-to-end reproduction script for CheckThat! 2025 Task 3.
# Usage:
#   bash scripts/reproduce.sh --cached   # Uses saved retrieval & model probs (minutes)
#   bash scripts/reproduce.sh --full     # Retrains everything from scratch (hours)
#
# Expected tolerance: +/- 0.005 Macro-F1 across runs due to bf16, torch.compile,
# and 4-bit QLoRA non-determinism on CUDA.

set -euo pipefail

MODE="${1:---cached}"
SEED=42

if [[ "$MODE" != "--cached" && "$MODE" != "--full" ]]; then
  echo "Usage: $0 [--cached | --full]"
  exit 1
fi

echo "[reproduce.sh] Mode: $MODE (seed=$SEED)"

if [[ "$MODE" == "--full" ]]; then
  echo "[1/7] Fetching dataset (if missing)..."
  uv run python scripts/fetch_data.py

  echo "[2/7] Stage 1 & 2 retrieval (BM25 + Sub-Question RRF + BGE Reranker)..."
  uv run python main.py --stage retrieve --retrieval-mode rrf_rerank --seed "$SEED"

  echo "[3/7] Evidence-pool zero-shot NLI features..."
  uv run python main.py --stage nli --retrieval-mode rrf_rerank --seed "$SEED"

  echo "[4/7] Classical baselines (claim-only + LightGBM with numeric & NLI features)..."
  uv run python main.py --stage baseline --retrieval-mode rrf_rerank --seed "$SEED"

  echo "[5/7] Fine-tuning encoder verifiers (DeBERTa-v3-large & RoBERTa-large-mnli)..."
  uv run python main.py --stage train \
    --verifier-model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli \
    --retrieval-mode rrf_rerank --top-k 5 --max-length 512 --epochs 3 \
    --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --no-compile --seed "$SEED"

  uv run python main.py --stage train \
    --verifier-model FacebookAI/roberta-large-mnli \
    --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 \
    --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --seed "$SEED"

  echo "[6/7] Fine-tuning 4-bit QLoRA open LLMs (Qwen2.5-3B & Qwen3-4B)..."
  uv run python -m src.train_qlora --model Qwen/Qwen2.5-3B-Instruct \
    --lora-r 16 --epochs 3 --batch-size 4 --grad-accum 8 --lr 1e-4 \
    --lora-dropout 0.1 --weight-decay 0.05 --top-k 3 --max-length 448 --seed "$SEED"

  uv run python -m src.train_qlora --model Qwen/Qwen3-4B \
    --lora-r 16 --epochs 2 --batch-size 2 --grad-accum 16 --lr 1.5e-4 \
    --top-k 5 --max-length 576 --seed "$SEED"

  echo "[7/7] Full-data retrain on train+dev (fixed epochs)..."
  uv run python main.py --stage baseline --retrieval-mode rrf_rerank --full-data --seed "$SEED"
  uv run python main.py --stage train \
    --verifier-model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli \
    --retrieval-mode rrf_rerank --top-k 5 --max-length 512 --epochs 3 \
    --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --no-compile --full-data --seed "$SEED"
  uv run python main.py --stage train \
    --verifier-model FacebookAI/roberta-large-mnli \
    --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 \
    --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --full-data --seed "$SEED"
  uv run python -m src.train_qlora --model Qwen/Qwen2.5-3B-Instruct \
    --lora-r 16 --epochs 3 --batch-size 4 --grad-accum 8 --lr 1e-4 \
    --lora-dropout 0.1 --weight-decay 0.05 --top-k 3 --max-length 448 --full-data --seed "$SEED"
  uv run python -m src.train_qlora --model Qwen/Qwen3-4B \
    --lora-r 16 --epochs 2 --batch-size 2 --grad-accum 16 --lr 1.5e-4 \
    --top-k 5 --max-length 576 --full-data --seed "$SEED"
fi

echo "[Ensemble & Evaluation] Running calibrated ensemble + bootstrap CIs..."
uv run python -m src.ensemble --calibrate --predict-test --prior-match
if [[ -f "artifacts/preds/qwen3_4b_qlora_r16_rrf_rerank_k5_full_test_probs.npy" ]]; then
  uv run python -m src.ensemble --full --calibrate --prior-match
fi

echo "[Official Scorer] Evaluating dev & test predictions..."
uv run python evaluate_t3.py --gold data/English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
uv run python -m src.bootstrap --gold data/English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
if [[ -f "data/English/english_test_gold_labels.json" && -f "test_predictions.csv" ]]; then
  uv run python evaluate_t3.py --gold data/English/english_test_gold_labels.json --pred test_predictions.csv
  uv run python -m src.bootstrap --gold data/English/english_test_gold_labels.json --pred test_predictions.csv
fi
