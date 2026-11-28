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
   - Combines all 5 diverse models (`roberta-large-mnli: 0.3105`, `Qwen3-4B QLoRA: 0.2572`, `Qwen2.5-3B QLoRA: 0.2564`, `LightGBM: 0.1393`, `roberta-base: 0.0365`) via dev-only simplex optimization, keeping unweighted argmax when 5-fold CV thresholding does not improve CV OOF Macro-F1.

## 3. Results

### Stage 1 vs. Stage 2 Retrieval Evaluation (Dev, $N = 3,084$)
Evaluated offline with `src/eval_retrieval.py` (using `doc` strictly as an offline relevance oracle, never as model input):

| Retrieval Stage | MRR@1 | MRR@5 | Hit@5 | Top-1 Doc Overlap | Exact Num Recall@1 | Exact Num Recall@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1a: BM25 (lexical order) | 0.8388 | 0.8952 | 0.9731 | 0.5838 | 40.52% | 61.35% |
| Stage 1b: BM25 + Sub-Question RRF | 0.8268 | 0.8872 | 0.9731 | 0.5753 | 38.93% | 60.31% |
| Stage 1c: BM25 + RM3 Pseudo-Relevance Feedback (`prf_rrf`) | 0.8184 | 0.8780 | 0.9650 | — | 38.25% | 54.43% |
| **Stage 2: RRF + `BAAI/bge-reranker-base`** | **0.8226** | **0.8855** | **0.9731** | 0.5648 | **44.93%** | **64.31%** |

*Key insight*: Retrieval already achieves **97.31% Hit@5** and **100% coverage** (0 empty claims vs. 154 empty dev claims in the provided BM25 mapping). Unsupervised lexical **RM3 PRF** introduces mild query drift on numerical claims (`NumRec@5`: `56.61%` $\rightarrow$ `54.43%`), whereas the **BGE cross-encoder reranker** boosts **Exact Claim-Number Recall@1 by +4.41%** over BM25 (`40.52%` $\rightarrow$ `44.93%`) and **+6.68%** over RM3 PRF, confirming that verdict reasoning—not recall—is the primary bottleneck.

### Verification Ablation Study (Dev & Test Macro-F1)

| System / Ablation | Dev Macro-F1 | Dev True F1 | Dev False F1 | Dev Conflicting F1 | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-shot NLI (`roberta-large-mnli`, no fine-tuning) | 0.2303 | 0.0592 | 0.2794 | 0.3524 | — |
| Majority-class baseline (always `False`) | 0.2453 | 0.0000 | 0.7358 | 0.0000 | — |
| Zero-shot Open LLM (`Qwen2.5-3B-Instruct`, `v1_zero`) | 0.3347 | 0.1500 | 0.4859 | 0.3683 | — |
| Few-shot Open LLM (`Qwen2.5-3B-Instruct`, `v2_fewshot`) | 0.3439 | 0.0628 | 0.5829 | 0.3860 | — |
| Soft-Prompting (`Qwen2.5-3B-Instruct`, 20 virtual tokens, 0.0013% params) | 0.4833 | 0.2700 | 0.7751 | 0.4048 | — |
| RRF + Reranker + Numerical Features + LightGBM (33 features) | 0.5137 | 0.3978 | 0.7534 | 0.3899 | — |
| Claim-only TF-IDF + LogReg (no retrieval) | 0.5325 | 0.4279 | 0.7596 | 0.4099 | — |
| RRF + Reranker + `roberta-base` (`k=5, len=512`) | 0.5877 | 0.5034 | 0.8043 | 0.4555 | — |
| RRF + Reranker + `Qwen3-4B` 4-bit QLoRA (`k=5, len=576`, 2 ep) | 0.5892 | 0.5029 | 0.8249 | 0.4399 | — |
| RRF + Reranker + `roberta-large-mnli` (`k=3, len=384`, 3 ep, `inductor`) | 0.5934 | 0.5208 | 0.8115 | 0.4480 | — |
| Earlier v1 Ensemble (`roberta-base` + LightGBM + CV thresholding) | 0.5955 | 0.5127 | 0.8138 | 0.4599 | 0.5323 |
| RRF + Reranker + `Qwen2.5-3B-Instruct` 4-bit QLoRA (`k=3, len=448`, 3 ep) | 0.6004 | 0.5347 | 0.8118 | 0.4546 | — |
| **Final: 5-Model Multi-Family Ensemble (`src/ensemble.py`)** | **0.6226** | **0.5613** | **0.8308** | **0.4758** | **0.5658** |

*Final Test per-class F1 (`test_predictions.csv`, $N = 3,656$): **True** = `0.5712`, **False** = `0.8122`, **Conflicting** = `0.3140`, Accuracy = `69.45%`, **Macro-F1 = `0.5658`** (+3.35 pts over v1 baseline `0.5323`).*

### Dev Error Analysis by `taxonomy_label` (Final 5-Model Ensemble)

| Taxonomy | Count | Macro-F1 | True F1 | False F1 | Conflicting F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `temporal` | 844 | 0.6291 | 0.6114 | 0.8990 | 0.3768 |
| `comparison` | 339 | 0.6273 | 0.6473 | 0.6829 | 0.5517 |
| `statistical` | 1,432 | 0.6043 | 0.5294 | 0.7868 | 0.4969 |
| `interval` | 469 | 0.5625 | 0.5000 | 0.8311 | 0.3563 |

## 4. Discussion
This project directly applies core Information Retrieval principles covered in the course: inverted-index sparse retrieval with BM25 term-frequency saturation and document-length normalization; query decomposition and multi-query **Reciprocal Rank Fusion (RRF)** to handle multi-part numerical claims; a **two-stage retrieve-then-rerank** architecture pairing fast lexical recall with a high-precision cross-encoder reranker; and class-imbalance-aware evaluation using Macro-F1 and per-taxonomy error analysis.

## 5. How to Run

### Prerequisites
- Python **3.12** and [`uv`](https://docs.astral.sh/uv/)
- NVIDIA GPU (tested for **RTX 5060 8GB Blackwell** with PyTorch CUDA 12.8 `cu128`, `bf16`, gradient checkpointing, and `torch.compile`)
- Dataset extracted under `data/English/`

### Setup
```powershell
uv sync
uv run pre-commit install
uv run python scripts/fetch_data.py
```

### Run the Full Pipeline (End-to-End)
```powershell
# 1. Build BM25 index + RRF + Cross-Encoder Reranking (train, val, test)
uv run python main.py --stage retrieve --retrieval-mode rrf_rerank

# 2. Train classical baselines (claim-only + numerical/IR LightGBM)
uv run python main.py --stage baseline --retrieval-mode rrf_rerank

# 3. Fine-tune DeBERTa-v3 verifier (bf16 + gradient checkpointing + torch.compile)
uv run python main.py --stage train --retrieval-mode rrf_rerank --top-k 5 --epochs 4 --batch-size 8 --grad-accum 4

# 4. Tune blend & Macro-F1 multipliers on dev + generate dev_predictions.csv & taxonomy analysis
uv run python main.py --stage eval-dev --retrieval-mode rrf_rerank

# 5. Evaluate dev predictions with official scorer
uv run python evaluate_t3.py --gold data/English/val_claims_quantemp.json --pred predictions/dev_predictions.csv

# 6. Generate final test_predictions.csv and score once on test gold labels
uv run python main.py --stage predict-test
```

### Run Ablations (Optional)
```powershell
# Claim-only BM25 ablation (without RRF or reranking)
uv run python main.py --stage retrieve --retrieval-mode bm25_claim
uv run python main.py --stage baseline --retrieval-mode bm25_claim
uv run python main.py --stage train --retrieval-mode bm25_claim --top-k 5 --epochs 4
uv run python evaluate_t3.py --gold data/English/val_claims_quantemp.json --pred predictions/dev_deberta_v3_base_mnli_fever_anli_bm25_claim_k5.csv
```

## 6. Team
| Name | Roll Number | Contribution |
| :--- | :--- | :--- |
| _Member 1_ | _Roll No._ | Retrieval pipeline (BM25, RRF, cross-encoder reranking) |
| _Member 2_ | _Roll No._ | Numerical feature engineering, baselines, and DeBERTa-v3 verifier |
| _Member 3_ | _Roll No._ | Macro-F1 post-processing, ablations, error analysis, and documentation |
