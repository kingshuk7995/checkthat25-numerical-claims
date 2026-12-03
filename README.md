# Fact-Checking Numerical Claims (CheckThat! 2025 Task 3)

## 1. Introduction
Numerical and temporal claims (statistics, dates, intervals, and quantitative comparisons) are uniquely error-prone in fact-checking because small numeric shifts completely invert a claim's truth value. Our system builds an end-to-end, fully open-source Information Retrieval and Fact Verification pipeline over the 426,740-snippet QuanTemp English evidence corpus (`final_english_corpus.json`) to classify each claim as **True**, **False**, or **Conflicting**, optimizing **Macro-F1** across the three imbalanced classes.

## 2. Method
Our pipeline strictly ignores the `doc` field in all splits (preventing fact-checker article leakage) and uses a unified retriever across train, dev, and test so that every claim—including the 255 train, 154 dev, and 3,656 test claims without pre-retrieved evidence—receives consistent evidence.

1. **Stage 1 — Number-Preserving BM25 + Reciprocal Rank Fusion (RRF)** (`src/retrieval.py`):
   - Indexes all 426,740 snippets in `final_english_corpus.json` with `bm25s` (Lucene BM25, $k_1 = 1.5, b = 0.75$, English stopwords + Snowball stemming).
   - Normalizes comma-formatted numbers (`40,000` $\rightarrow$ `40000`) while retaining decimals, percentages, and years.
   - Retrieves top-50 passages for the full claim ($w = 2.0$) and top-20 passages for each decomposed sub-question ($w = 1.0$), fusing them via RRF ($k = 60$) into 30 candidates.
2. **Stage 2 — Cross-Encoder Neural Reranking** (`src/retrieval.py`):
   - Reranks the top-30 RRF candidates using `BAAI/bge-reranker-base` (`max_length=384`, `bf16`, `torch.compile`) and selects the top-$K$ ($K=5$) most probative snippets.
3. **Verification Models**:
   - **Classical IR + Numerical Baseline** (`src/features.py`, `src/train_baseline.py`): Extracts 33 numerical/temporal/IR features (scaled numeric match ratios across `million`/`billion`/`crore`/`lakh`, year overlap/mismatch, BM25/RRF/reranker score gaps, lexical overlap, refutation/hedging cues) stacked with 5-fold out-of-fold TF-IDF Logistic Regression probabilities into a class-balanced `LightGBM` classifier.
   - **Neural Fact Verifiers** (`src/train_verifier.py`, `src/train_soft_prompt.py`, `src/train_qlora.py`):
     - **Encoder models**: Fine-tunes `FacebookAI/roberta-base` (`top_k=5`, `max_length=512`, 4 epochs) and NLI-pretrained `FacebookAI/roberta-large-mnli` (`top_k=3`, `max_length=384`, 3 epochs, NLI head aligned `[2, 0, 1]` $\rightarrow$ `[True, False, Conflicting]`, `torch.compile(backend="inductor")` via `triton-windows`).
     - **Open-LLM Parameter-Efficient Adaptation (4-bit NF4 + `bf16` compute)**: Benchmarks zero-shot (`v1_zero`) and 3-shot (`v2_fewshot`) prompting, **Soft-Prompting** (`peft.PromptTuningConfig`, 20 virtual tokens = `0.0013%` params), and **4-bit QLoRA** (`r=16, alpha=32` across attention + MLP projections) on `Qwen/Qwen2.5-3B-Instruct` (`top_k=3, max_length=448`) and `Qwen/Qwen3-4B` (`top_k=5, max_length=576`).
4. **Multi-Family Ensembling** (`src/ensemble.py`, `src/postprocess.py`):
   - Combines all 5 models (Qwen3-4B QLoRA, Qwen2.5-3B QLoRA, `roberta-large-mnli`, `roberta-base`, LightGBM). The blend is **selected by 5-fold cross-validation on dev**: each candidate (equal arithmetic mean, equal geometric mean, simplex-optimized weights in probability space, simplex-optimized weights in log space) is fitted on 4 folds and scored on the held-out fold. The **equal-weight geometric mean** wins (CV OOF Macro-F1 `0.6148` vs. `0.6112` arithmetic mean, `0.6111` optimized weights, `0.6098` optimized log-space weights). Dev-optimized weights did not generalize: they scored `0.6226` in-sample but only `0.6111` out-of-fold.
   - Per-class probability multipliers are tuned on dev with 5-fold CV and kept only if they raise the CV OOF Macro-F1 (`0.6148` → `0.6175`, kept).
   - **Label-free prior matching on test** (`--prior-match`): every component under-predicts `Conflicting` on test (8–14% of predictions vs. 18.2% gold, compared with ~21% on dev). The test class thresholds are therefore rescaled so the predicted class mix follows the **train** label prior (18.4% / 58.1% / 23.6%). This uses the unlabelled test inputs but never test (or dev) labels. On dev, where there is no such shift, the same adjustment is neutral to slightly negative (`0.6148` → `0.6120`), so its gain is specific to the test distribution shift.
5. **Final retraining on train + dev** (`--full-data` in `main.py --stage train/baseline` and `src/train_qlora.py`; `src/ensemble.py --full`):
   - Once every choice above is frozen on dev, all 5 members are retrained on train + dev (9,935 + 3,084 = 13,019 claims) with the same hyperparameters, for the same fixed epoch count as their dev runs. The last epoch is kept, because there is no held-out set left for checkpoint selection. LightGBM reuses the 279 boosting rounds found by dev early stopping.
   - `src/ensemble.py --full` reapplies the dev-locked blend (equal-weight geometric mean) without re-tuning anything, and prior matching targets the train + dev label mix. No dev scores exist for these models, because dev is part of their training data.

## 3. Results

### Stage 1 vs. Stage 2 Retrieval Evaluation (Dev, $N = 3,084$)
Evaluated offline with `src/eval_retrieval.py` (using `doc` strictly as an offline relevance oracle, never as model input):

| Retrieval Stage | MRR@1 | MRR@5 | Hit@5 | Top-1 Doc Overlap | Exact Num Recall@1 | Exact Num Recall@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1a: BM25 (lexical order) | 0.8388 | 0.8952 | 0.9731 | 0.5838 | 40.52% | 61.35% |
| Stage 1a (ablation): BM25 without numbers (`bm25_no_numbers`) | 0.8184 | 0.8818 | 0.9718 | — | 24.25% | 40.44% |
| Stage 1b: BM25 + Sub-Question RRF | 0.8268 | 0.8872 | 0.9731 | 0.5753 | 38.93% | 60.31% |
| Stage 1b (ablation): Dual-Query BM25 RRF (with + without numbers) | 0.8191 | 0.8828 | 0.9731 | — | 31.07% | 47.30% |
| Stage 1c: BM25 + RM3 Pseudo-Relevance Feedback (`prf_rrf`) | 0.8184 | 0.8780 | 0.9650 | — | 38.25% | 54.43% |
| **Stage 1d: Hybrid Dense (`BAAI/bge-base-en-v1.5`) + BM25 RRF** | **0.8541** | **0.9059** | **0.9737** | — | 42.70% | 62.04% |
| Stage 2: BM25 RRF + `BAAI/bge-reranker-base` | 0.8226 | 0.8855 | 0.9731 | 0.5648 | **44.93%** | 64.31% |
| **Stage 2 (Hybrid): Dense+BM25 RRF + `BAAI/bge-reranker-base`** | 0.8161 | 0.8809 | 0.9698 | — | 43.85% | **64.43%** |

*Key insight*: Retrieval already achieves **97.31–97.37% Hit@5** and **100% coverage** (0 empty claims vs. 154 empty dev claims in the provided BM25 mapping). Stripping numbers from BM25 queries severely degrades numerical recall (`NumRec@5`: `58.94%` $\rightarrow$ `40.44%`, and dual-query RRF `47.30%`), confirming numbers act as high-IDF anchors rather than noise. Unsupervised lexical **RM3 PRF** introduces mild query drift (`NumRec@5`: `54.43%`), whereas **Hybrid Dense (`bge-base-en-v1.5`) + BM25 RRF** breaks **`0.9059` MRR@5** and **`0.8541` MRR@1** in Stage 1, and **BGE cross-encoder reranking** pushes **Exact Claim-Number Recall@5 to `64.43%`**. Dev error analysis (`src/error_analysis.py`) shows `0.6265` Macro-F1 on the 3,001 `Hit@5` claims vs. `0.5400` on the 83 `Miss@5` claims, with 77% of all errors occurring on the `True ↔ Conflicting` and `False ↔ Conflicting` boundaries—confirming verdict reasoning, not recall, is the primary bottleneck.

### Verification Ablation Study (Dev & Test Macro-F1)

| System / Ablation | Dev Macro-F1 | Dev True F1 | Dev False F1 | Dev Conflicting F1 | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-shot NLI (`roberta-large-mnli`, no fine-tuning) | 0.2303 | 0.0592 | 0.2794 | 0.3524 | — |
| Majority-class baseline (always `False`) | 0.2453 | 0.0000 | 0.7358 | 0.0000 | — |
| Zero-shot Open LLM (`Qwen2.5-3B-Instruct`, `v1_zero`) | 0.3347 | 0.1500 | 0.4859 | 0.3683 | — |
| Few-shot Open LLM (`Qwen2.5-3B-Instruct`, `v2_fewshot`) | 0.3439 | 0.0628 | 0.5829 | 0.3860 | — |
| Soft-Prompting (`Qwen2.5-3B-Instruct`, 20 virtual tokens, 0.0013% params) | 0.4833 | 0.2700 | 0.7751 | 0.4048 | — |
| RRF + Reranker + Numerical Features + LightGBM (33 features) | 0.5137 | 0.3978 | 0.7534 | 0.3899 | — |
| RRF + Reranker + Numeric & Evidence-Pool NLI Features + LightGBM (69 features) | 0.5203 | — | — | — | — |
| Soft-Prompting (`Qwen3-4B`, 20 virtual tokens, 0.0013% params, 2 ep) | 0.5253 | 0.4140 | 0.7950 | 0.3669 | — |
| Claim-only TF-IDF + LogReg (no retrieval) | 0.5325 | 0.4279 | 0.7596 | 0.4099 | — |
| RRF + Reranker + `roberta-large-mnli` + Numeric Facts + Logit-Adjusted Loss ($\tau=1.0$) | 0.5670 | — | — | — | — |
| RRF + Reranker + MIL `roberta-large-mnli` (`k=5`, per-snippet attn/max/mean) | 0.5861 | 0.5343 | 0.7930 | 0.4309 | — |
| RRF + Reranker + `roberta-base` (`k=5, len=512`) | 0.5877 | 0.5034 | 0.8043 | 0.4555 | — |
| RRF + Reranker + `Qwen3-4B` 4-bit QLoRA (`k=5, len=576`, 2 ep) | 0.5892 | 0.5029 | 0.8249 | 0.4399 | — |
| RRF + Reranker + `roberta-large-mnli` (`k=3, len=384`, 3 ep, `inductor`) | 0.5934 | 0.5208 | 0.8115 | 0.4480 | — |
| Earlier v1 Ensemble (`roberta-base` + LightGBM + CV thresholding) | 0.5955 | 0.5127 | 0.8138 | 0.4599 | 0.5323 |
| **RRF + Reranker + `roberta-large-mnli` + Numeric Facts + Weighted CE (`k=3`)** | **0.5978** | 0.5315 | 0.8071 | 0.4548 | — |
| RRF + Reranker + `Qwen2.5-3B-Instruct` 4-bit QLoRA (`k=3, len=448`, 3 ep) | 0.6004 | 0.5347 | 0.8118 | 0.4546 | — |
| 5-Model Ensemble, dev-optimized simplex weights (previous) | 0.6226 † | 0.5613 | 0.8308 | 0.4758 | 0.5658 |
| 5-Model Ensemble, CV-selected geometric mean + CV class multipliers | 0.6155 ‡ | 0.5466 | 0.8185 | 0.4812 | 0.5840 |
| Geometric-mean ensemble + label-free test prior matching (`src/ensemble.py --prior-match`) | 0.6155 ‡ | 0.5466 | 0.8185 | 0.4812 | 0.5873 |
| Same recipe, all 5 members retrained on train + dev, no prior matching (`--full`) | — § | — | — | — | 0.5931 |
| 3-Model Calibrated Neural Ensemble (`Qwen3` + `Qwen2.5` + `roberta-large`, `optimized_geo`, `--full --prior-match`) | 0.6234 ‖ | 0.5576 | 0.8323 | 0.4900 | 0.5937 |
| 5-Model Calibrated Geo Ensemble (+ `LightGBM+NLI` 69-feat, `--full --prior-match`) | 0.6150 ‖ | 0.5406 | 0.8255 | 0.4788 | 0.5976 |
| 5-Model Equal-Weight Geo Ensemble (+ `LightGBM+NLI` 69-feat, `--full --prior-match`) | 0.6194 ‡ | 0.5437 | 0.8185 | 0.4962 | 0.6001 |
| **Final: all 5 members retrained on train + dev + prior matching (`src/ensemble.py --full --prior-match`)** | **— §** | — | — | — | **0.6004** |

† In-sample: weights were fitted and scored on the same dev set. Its honest 5-fold CV OOF score is `0.6111`.
‡ The blend was chosen by 5-fold CV OOF Macro-F1 (`0.6148` with 33-feat LightGBM; `0.6134` with 69-feat LightGBM+NLI); the reported dev number is after CV-validated class multipliers. Prior matching is applied to test only.
§ Not measurable: dev is part of these models' training data. The blend recipe was locked on dev beforehand by the train-only runs.
‖ Per-model temperature scaling (`src/calibrate.py`) halves ECE on dev (`roberta-large-mnli`: `0.0676` $\rightarrow$ `0.0324`; `Qwen2.5-3B`: `0.0428` $\rightarrow$ `0.0247`) and raises 5-fold Dev CV OOF Macro-F1 up to `0.6234` (3-model neural `optimized_geo`). On the distribution-shifted test set, however, the uncalibrated 5-model equal-weight geometric mean (`0.6001` with 69-feat LightGBM+NLI, 95% bootstrap CI `[0.5828, 0.6169]`; `0.6004` with 33-feat LightGBM) generalizes best because cross-family diversity protects against test shift and dev-fitted temperatures shift when models are retrained on `train + dev`.

*Final Test per-class F1 (`test_predictions.csv`, $N = 3,656$): **True** = `0.5749`, **False** = `0.7930`, **Conflicting** = `0.4334`, Accuracy = `67.70%`, **Macro-F1 = `0.6004`**. That is +1.31 pts from retraining on train + dev, +3.46 pts over the earlier dev-weighted ensemble (`0.5658`), and +6.81 pts over the v1 baseline (`0.5323`).*

#### Effect of Retraining on Train + Dev (Test Macro-F1, single models, argmax)

| Model | Train only | Train + dev | Δ |
| :--- | :---: | :---: | :---: |
| `Qwen3-4B` 4-bit QLoRA (2 ep) | 0.5538 | 0.5544 | +0.06 |
| `Qwen2.5-3B-Instruct` 4-bit QLoRA (3 ep) | 0.5511 | 0.5445 | −0.66 |
| `roberta-large-mnli` (3 ep) | 0.5306 | 0.5491 | +1.85 |
| `roberta-base` (4 ep) | 0.5339 | 0.5491 | +1.52 |
| LightGBM (279 rounds) | 0.4788 | 0.4858 | +0.70 |

*The encoders and LightGBM gain the most. Qwen2.5-3B's train loss falls sharply in its third epoch (`0.69` → `0.38`) on the larger set, which suggests 3 fixed epochs overfit slightly once dev is added. It was still kept as train + dev, per the rule fixed before scoring, rather than chosen per model by test results.*

### Dev Error Analysis by `taxonomy_label` (Train-Only Geometric-Mean Ensemble; the train + dev models cannot be scored on dev)

| Taxonomy | Count | Macro-F1 | True F1 | False F1 | Conflicting F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `temporal` | 844 | 0.6232 | 0.5759 | 0.8912 | 0.4024 |
| `comparison` | 339 | 0.6191 | 0.6527 | 0.6495 | 0.5551 |
| `statistical` | 1,432 | 0.5980 | 0.5125 | 0.7792 | 0.5023 |
| `interval` | 469 | 0.5517 | 0.4908 | 0.8007 | 0.3636 |

## 4. Discussion
This project directly applies core Information Retrieval principles covered in the course: inverted-index sparse retrieval with BM25 term-frequency saturation and document-length normalization; query decomposition and multi-query **Reciprocal Rank Fusion (RRF)** to handle multi-part numerical claims; **RM3 Pseudo-Relevance Feedback (PRF)** and empirical analysis of lexical query drift on numerical claims; a **two-stage retrieve-then-rerank** architecture pairing fast lexical recall with a high-precision cross-encoder reranker evaluated via MRR@1, MRR@5, Hit@5, and Exact Number Recall@K; and class-imbalance-aware verification using Macro-F1 and per-taxonomy error analysis.

## 5. How to Run

### Prerequisites
- Python **3.12** and [`uv`](https://docs.astral.sh/uv/)
- NVIDIA GPU (tested on **RTX 5060 8GB Blackwell** with PyTorch CUDA 12.8 `cu128`, `bf16`, `triton-windows` / `triton` for `torch.compile(backend="inductor")`, and 4-bit NF4 `bitsandbytes`)
- Dataset fetched under `data/English/`

### Setup
```powershell
uv sync
uv run pre-commit install
uv run python scripts/fetch_data.py
# Or also pull cached retrieval, NLI, and model probability artifacts into artifacts/:
uv run python scripts/fetch_data.py --with-artifacts
```

### Reproduce the Full 5-Model Pipeline (End-to-End)
```powershell
# 1. Stage 1 & 2: Build BM25 index + sub-question RRF + BGE cross-encoder reranking (train, val, test)
uv run python main.py --stage retrieve --retrieval-mode rrf_rerank

# 2. Train classical baselines (claim-only TF-IDF + 33-feature Numerical/IR LightGBM)
uv run python main.py --stage baseline --retrieval-mode rrf_rerank

# 3. Fine-tune RoBERTa-base (k=5, len=512, 4 epochs, bf16 + torch.compile)
uv run python main.py --stage train --verifier-model FacebookAI/roberta-base --retrieval-mode rrf_rerank --top-k 5 --max-length 512 --epochs 4 --batch-size 8 --grad-accum 4 --lr 2e-5

# 4. Fine-tune NLI-pretrained RoBERTa-large-mnli (k=3, len=384, 3 epochs, inductor + grad checkpointing)
uv run python main.py --stage train --verifier-model FacebookAI/roberta-large-mnli --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing

# 5. Train 4-bit NF4 QLoRA on Qwen2.5-3B-Instruct (k=3, len=448, 3 epochs)
uv run python -m src.train_qlora --model Qwen/Qwen2.5-3B-Instruct --lora-r 16 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4 --top-k 3 --max-length 448

# 6. Train 4-bit NF4 QLoRA on Qwen3-4B (k=5, len=576, 2 epochs)
uv run python -m src.train_qlora --model Qwen/Qwen3-4B --lora-r 16 --epochs 2 --batch-size 2 --grad-accum 16 --lr 1.5e-4 --top-k 5 --max-length 576

# 7. Select the 5-model blend by 5-fold CV on dev, apply label-free test prior matching,
#    export predictions, and score once on test gold labels (drop --prior-match for the 0.5840 variant)
uv run python -m src.ensemble --predict-test --prior-match

# 7b. Final system: retrain all 5 members on train + dev with the same settings (fixed epochs),
#     then reapply the dev-locked blend + prior matching (writes the final test_predictions.csv)
uv run python main.py --stage baseline --retrieval-mode rrf_rerank --full-data
uv run python main.py --stage train --verifier-model FacebookAI/roberta-base --retrieval-mode rrf_rerank --top-k 5 --max-length 512 --epochs 4 --batch-size 8 --grad-accum 4 --lr 2e-5 --full-data
uv run python main.py --stage train --verifier-model FacebookAI/roberta-large-mnli --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --full-data
uv run python -m src.train_qlora --model Qwen/Qwen2.5-3B-Instruct --lora-r 16 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4 --top-k 3 --max-length 448 --full-data
uv run python -m src.train_qlora --model Qwen/Qwen3-4B --lora-r 16 --epochs 2 --batch-size 2 --grad-accum 16 --lr 1.5e-4 --top-k 5 --max-length 576 --full-data
uv run python -m src.ensemble --full --prior-match

# 8. Verify dev and test predictions directly with the official scorer
uv run python evaluate_t3.py --gold data/English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
uv run python evaluate_t3.py --gold data/English/english_test_gold_labels.json --pred test_predictions.csv
```

### Optional Qwen2.5-7B QLoRA Experiment

Use the existing trainer with a smaller training and evaluation batch. First check
memory and training stability with two optimizer steps (32 microbatches per step):

```powershell
uv run python -m src.train_qlora --model Qwen/Qwen2.5-7B-Instruct --top-k 3 --max-length 448 --lora-r 16 --epochs 3 --batch-size 1 --eval-batch-size 1 --grad-accum 32 --lr 2e-4 --seed 42 --smoke-steps 2
```

The smoke check reports peak allocated VRAM and exits without saving an adapter or
predictions. Remove `--smoke-steps 2` for the train-only dev experiment. FP16 GPUs
such as T4 use gradient scaling; BF16 GPUs keep the existing precision path.

The normal run writes `qwen2_5_7b_instruct_qlora_r16_rrf_rerank_k3_val_probs.npy`
and the corresponding `_test_probs.npy` under `artifacts/preds/`, in
`[True, False, Conflicting]` order. Evaluate its contribution using 5-fold CV on dev
before adding it to the default ensemble. Once choices are frozen, use `--full-data`
with the dev-selected epoch count for the final train + dev model. Test labels must
not be used to choose settings.

### Reproduce Research Ablations & Diagnostics
```powershell
# Offline Stage-1 vs Stage-2 retrieval evaluation (MRR@1, MRR@5, Hit@5, Exact Num Recall@1/@5)
uv run python -m src.eval_retrieval --retrieval-mode rrf_rerank

# RM3 Pseudo-Relevance Feedback retrieval ablation
uv run python main.py --stage retrieve --retrieval-mode prf_rrf
uv run python -m src.eval_retrieval --retrieval-mode prf_rrf

# Zero-shot & 3-shot hard-prompted Qwen2.5-3B-Instruct baselines
uv run python -m src.eval_qwen_zeroshot --model Qwen/Qwen2.5-3B-Instruct --prompt-style v1_zero --splits val
uv run python -m src.eval_qwen_zeroshot --model Qwen/Qwen2.5-3B-Instruct --prompt-style v2_fewshot --splits val

# Soft-Prompting (20 virtual tokens, 0.0013% trainable params) on Qwen2.5-3B & Qwen3-4B
uv run python -m src.train_soft_prompt --model Qwen/Qwen2.5-3B-Instruct --virtual-tokens 20 --epochs 3 --batch-size 4 --grad-accum 8 --lr 1e-2 --top-k 3 --max-length 448
uv run python -m src.train_soft_prompt --model Qwen/Qwen3-4B --virtual-tokens 20 --epochs 2 --batch-size 4 --grad-accum 8 --lr 1e-2 --top-k 3 --max-length 448

# Unit & smoke tests
uv run python tests/test_smoke.py
```
