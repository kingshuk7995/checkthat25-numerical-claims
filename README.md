# Fact-Checking Numerical Claims (CheckThat! 2025 Task 3)

## 1. Introduction
Numerical and temporal claims (statistics, dates, intervals, and quantitative comparisons) are uniquely error-prone in fact-checking because small numeric shifts completely invert a claim's truth value. Our system builds an end-to-end, fully open-source Information Retrieval and Fact Verification pipeline over the 426,740-snippet QuanTemp English evidence corpus (`final_english_corpus.json`) to classify each claim as **True**, **False**, or **Conflicting**, optimizing **Macro-F1** across the three imbalanced classes. It retrieves evidence with number-preserving BM25 + sub-question Reciprocal Rank Fusion, reranks it with a cross-encoder, and verifies the claim with an ensemble of five verifiers from three model families (QLoRA-tuned open LLMs, fine-tuned RoBERTa encoders, and a LightGBM model over numeric/IR/NLI features). Every modelling choice is made on dev with nested, repeated cross-validation, and test is scored once at the end. **Final test Macro-F1: `0.5730`** (95% CI `[0.5545, 0.5915]`, `test_predictions.csv`). A variant whose ensemble recipe was chosen with test scores in view reached `0.6001`; it is kept and disclosed in "Protocol notes" but is not the reported result.

## 2. Method
Our pipeline never reads the `doc` field as model input (it is not even loaded by `src/data.py`; only the offline retrieval diagnostics use it as a relevance oracle on dev). It uses one retriever for train, dev, and test, so every claim, including the 255 train and 154 dev claims that have no passages in the provided `claim_to_bm25_evidence_mapping` and all 3,656 test claims, gets evidence from the same procedure.

1. **Stage 1: number-preserving BM25 + Reciprocal Rank Fusion (RRF)** (`src/retrieval.py`):
   - Indexes all 426,740 snippets with `bm25s` (Lucene BM25, $k_1 = 1.5, b = 0.75$, English stopwords + Snowball stemming).
   - Normalizes comma-formatted numbers (`40,000` $\rightarrow$ `40000`) and keeps decimals (`4.5`) and years (`2020`) as single tokens. For percentages the number is kept and the `%` sign is dropped by the tokenizer (`4.5%` $\rightarrow$ `4.5`).
   - Retrieves the top 50 passages for the full claim ($w = 2.0$) and the top 20 for each provided decomposed sub-question ($w = 1.0$), and fuses them with weighted RRF ($k = 60$) into 30 candidates.
2. **Stage 2: cross-encoder reranking** (`src/retrieval.py`):
   - Reranks the 30 RRF candidates with `BAAI/bge-reranker-base` (`max_length=384`, `bf16`) and keeps the top 10; verifiers read the top $K$ of these ($K = 3$ or $5$, see below).
   - For each sub-question, the top 5 BM25 hits are also reranked against the sub-question and the best 2 are cached (used only by the NLI feature pool).
3. **Verification models**:
   - **LightGBM over numeric, IR, and NLI features** (`src/features.py`, `src/numeric.py`, `src/nli_features.py`, `src/train_baseline.py`): 69 features per claim: 33 lexical/IR/number-match features (scaled numeric matches across `million`/`billion`/`crore`/`lakh`, year overlap/mismatch, BM25/RRF/reranker score gaps, lexical overlap, refutation/hedging cues), 16 structured quantity-comparison features (unit-aware matching, relative differences, interval containment), and 20 zero-shot NLI features (a frozen `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` scores every (snippet, claim) pair in an evidence pool of the claim's top-5 and each sub-question's top-2 snippets; max/mean entailment/contradiction etc.). These are stacked with 5-fold out-of-fold TF-IDF Logistic Regression probabilities and fed to a class-balanced `LightGBM` classifier (lr 0.03, 31 leaves). The number of boosting rounds is chosen by 5-fold cross-validation inside the training set (mean early-stopping round: 424); dev is never used to fit or stop it.
   - **Encoder verifiers** (`src/train_verifier.py`): input is `Claim: ...` paired with the numbered top-$K$ snippets. `FacebookAI/roberta-base` (`top_k=5`, `max_length=512`, 4 epochs, lr 2e-5, effective batch 32) and NLI-pretrained `FacebookAI/roberta-large-mnli` (`top_k=3`, `max_length=384`, 3 epochs, lr 1e-5, effective batch 32, NLI head rows re-ordered so entailment/contradiction/neutral initialize True/False/Conflicting). Both use class-weighted cross-entropy (inverse-sqrt frequency, label smoothing 0.05), cosine schedule with 10% warm-up, and keep the epoch with the best dev Macro-F1.
   - **Open LLMs with parameter-efficient adaptation (4-bit NF4, `bf16` compute)** (`src/train_qlora.py`, `src/train_soft_prompt.py`, `src/eval_qwen_zeroshot.py`): zero-shot (`v1_zero`) and 3-shot (`v2_fewshot`) prompting, soft prompting (`peft.PromptTuningConfig`, 20 virtual tokens), and **QLoRA** (`r=16, alpha=32, dropout=0.05`, attention + MLP projections, lr 2e-4 / weight decay 0.01) on `Qwen/Qwen2.5-3B-Instruct` (`top_k=3, max_length=448`, 3 epochs) and `Qwen/Qwen3-4B` (`top_k=5, max_length=576`, 2 epochs, lr 1.5e-4). The verdict is read from the next-token logits of the three label words.
4. **Ensembling: strict dev-only recipe selection** (`src/select_final.py`, `src/ensemble.py`):
   - Members: Qwen3-4B QLoRA, Qwen2.5-3B QLoRA, `roberta-large-mnli`, `roberta-base`, and LightGBM.
   - 30 candidate recipes: per-model temperature calibration {off, on} × blend {arithmetic mean, geometric mean, simplex-optimized weights, optimized log-space weights, logistic-regression stacker} × decision rule {argmax, fitted per-class multipliers, label-free prior matching to the train label mix}.
   - Each recipe is scored by **nested 5-fold cross-validation on dev, repeated 5 times**. Everything a recipe fits (temperatures, weights, stacker, multipliers) is fitted on the 4 training folds only. The recipe is chosen with the **one-standard-error rule**: the simplest recipe whose mean CV Macro-F1 is within one standard error of the best.
   - Best recipe: calibrated stacker + multipliers, CV `0.6267` (SE `0.0064`). Selected: **uncalibrated optimized log-space weights with plain argmax**, CV `0.6205` (SE `0.0090`), which is within one SE and fits far fewer components. On dev, prior matching helped some blends (uncalibrated stacker `0.6166` → `0.6225`) and hurt others (uncalibrated `optimized_geo` `0.6205` → `0.6167`). No prior-matching recipe was selected. The full candidate table is stored in `artifacts/locked_ensemble_config.json`.
5. **Final retraining on train + dev** (`--full-data` in `main.py --stage train/baseline` and `src/train_qlora.py`; `src/ensemble.py --full`):
   - After the recipe was fixed on dev, all 5 members were retrained on train + dev (9,935 + 3,084 = 13,019 claims) with the same hyperparameters for the same fixed number of epochs, keeping the last epoch (no held-out set remains for checkpoint selection). LightGBM reuses its 424 train-CV boosting rounds.
   - `src/ensemble.py --full` applies the locked recipe without re-tuning and scores test once. These models have no dev scores because dev is in their training data.

## 3. Results

All numbers below were re-checked against the saved outputs: test scores with `evaluate_t3.py` on the saved prediction CSVs or on the argmax of the saved probabilities in `artifacts/preds/`, retrieval numbers with `src/eval_retrieval.py` on the cached runs in `artifacts/retrieval/`.

### Retrieval: Stage 1 vs. Stage 2 (Dev, $N = 3,084$)
Computed offline with `src/eval_retrieval.py` on the cached runs in `artifacts/retrieval/` (results in `artifacts/retrieval_eval_dev_<mode>.json`). The QuanTemp files have no relevance judgments, so a passage is counted as **relevant** when it overlaps the claim's fact-checking article (`doc`): at least 35% of its tokens appear in the article and at least 20% of its non-claim tokens are article tokens that are not in the claim. `doc` is used only for this offline measurement, never as model input. MRR@1 and MRR@5 are therefore proxy metrics. **They cannot be computed on test**, because the test files (`test_set_english_claim.json`, `english_test_gold_labels.json`) contain no `doc` field and no other relevance labels, so the test columns of the brief's MRR table are N/A.

Each run caches its final top 10 passages per claim, and every metric is computed on that list. Rows marked ↳ are not separate runs: they re-order the same 10 passages of the run above them by a different score.

| Retrieval run (top 10 per claim) | MRR@1 (dev) | MRR@5 (dev) | Hit@5 | Top-1 doc overlap | Exact num. recall@1 | Exact num. recall@5 | MRR@1/@5 (test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1: BM25 + sub-question RRF, RRF order (`rrf`) | 0.8110 | 0.8747 | 0.9676 | 0.5667 | 34.86% | 54.95% | N/A |
| ↳ same 10 passages, ordered by BM25 score | 0.8256 | 0.8849 | 0.9682 | 0.5799 | 37.95% | 56.62% | N/A |
| Stage 1 + RM3 pseudo-relevance feedback in the fusion (`prf_rrf`), RRF order | 0.8210 | 0.8827 | 0.9708 | 0.5743 | 36.21% | 54.88% | N/A |
| **Stage 2 (used by the system): RRF top 30 → `BAAI/bge-reranker-base` top 10 (`rrf_rerank`)** | **0.8226** | **0.8855** | **0.9731** | 0.5648 | **44.93%** | 64.31% | N/A |
| ↳ same 10 passages, ordered by BM25 score | 0.8388 | 0.8952 | 0.9731 | 0.5838 | 40.52% | 61.35% | N/A |
| Hybrid Stage 2: dense (`BAAI/bge-base-en-v1.5`) + BM25 RRF top 30 → reranker top 10 (`dense_rrf_rerank`) | 0.8161 | 0.8809 | 0.9698 | 0.5588 | 43.85% | **64.43%** | N/A |
| ↳ same 10 passages, ordered by the fused dense + BM25 RRF score | 0.8541 | 0.9059 | 0.9737 | 0.5891 | 42.70% | 62.04% | N/A |
| Exploratory\*: BM25 without numbers in the query | 0.8184 | 0.8818 | 0.9718 | — | 24.25% | 40.44% | N/A |
| Exploratory\*: dual-query BM25 RRF (with + without numbers) | 0.8191 | 0.8828 | 0.9731 | — | 31.07% | 47.30% | N/A |

\* Produced by earlier code whose retrieval caches and code paths are no longer in the repository. They cannot be re-run, and their candidate lists may differ from the runs above, so compare them only with each other.

*Reading the table*: Stage 2 improves every proxy metric over the Stage-1 RRF ranking (MRR@1 `0.8110` → `0.8226`, MRR@5 `0.8747` → `0.8855`, Hit@5 `96.8%` → `97.3%`), and it brings many more passages that contain the claim's exact numbers to the top (`NumRec@1` `34.9%` → `44.9%`, `NumRec@5` `55.0%` → `64.3%`). The ↳ rows show where this gain comes from. Within the reranker's own 10 passages, plain BM25 order gets a higher proxy MRR than the reranker's order (`0.8952` vs `0.8855`), because the proxy rewards lexical overlap with the article. So the reranker helps mainly by choosing *which* 10 of the 30 candidates to keep (only about half of them are in the RRF top 10). Adding RM3 PRF to the fusion changes little (MRR@5 `0.8827` vs `0.8747`, `NumRec@5` `54.9%` vs `55.0%`). The full hybrid dense pipeline does not beat `rrf_rerank` (MRR@5 `0.8809` vs `0.8855`). It was also evaluated after the verifiers had been trained on `rrf_rerank` evidence, so it was not adopted. The exploratory query without numbers had the lowest exact-number recall of any run (`NumRec@5` `40.4%`), which suggests numbers act as high-IDF anchors rather than noise. Our retriever covers every claim (no empty evidence lists, against 154 empty dev claims in the provided mapping). Dev error analysis (`src/error_analysis.py` on the final dev predictions) gives `0.6272` Macro-F1 on the 3,001 Hit@5 claims vs. `0.5526` on the 83 Miss@5 claims, and 78% of all errors lie on the `True ↔ Conflicting` and `False ↔ Conflicting` boundaries. Verdict reasoning, not recall, is the main bottleneck.

*Correction.* An earlier version of this table labelled the ↳ re-orderings of the reranker's 10 passages as "Stage 1" and concluded that the cross-encoder lowers the proxy MRR. That comparison held the passage set fixed to the reranker's choice. The `rrf` rows above are the actual Stage-1 output.

### Does reranking help verification? (Dev, end-task ablation)
To test Stage 2 on the task itself rather than on the proxy, `roberta-base` was trained twice with identical settings (`k=5`, `len=512`, 4 epochs, seed 42, epoch picked on dev). Only the evidence differed: the top 5 passages after Stage 2 reranking (`rrf_rerank`), or the top 5 of the same RRF candidate list without reranking (`rrf`).

| Evidence given to `roberta-base` | Dev Macro-F1 | Dev True F1 | Dev False F1 | Dev Conflicting F1 |
| :--- | :---: | :---: | :---: | :---: |
| Stage 1 only: BM25 + sub-question RRF (`rrf`) | 0.5824 | 0.5156 | 0.8021 | 0.4294 |
| Stage 1 + Stage 2 cross-encoder reranking (`rrf_rerank`) | 0.5877 | 0.5034 | 0.8043 | 0.4555 |

Reranking adds `+0.54` points of dev Macro-F1, mostly on `Conflicting` (`+2.6` F1), which is consistent with the reranker surfacing more passages that contain the claim's exact numbers. A paired bootstrap on dev (`src/bootstrap.py`, 1,000 resamples) favours reranking in 76% of resamples, which is below a 90% threshold, so the gain is small and **not statistically significant** for a single training seed. This ablation was evaluated on dev only. Reproduce it with `main.py --stage retrieve --retrieval-mode rrf` followed by the `roberta-base` training command with `--retrieval-mode rrf`.

### Verification: Ablations (Dev & Test Macro-F1)
Single models are scored by argmax and trained on **train only**, with the epoch picked on dev. Their test column comes from the saved test probabilities and is reported for completeness. It was not used to choose anything listed in "Method".

| System / ablation | Dev Macro-F1 | Dev True F1 | Dev False F1 | Dev Conflicting F1 | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-shot NLI (`roberta-large-mnli`, no fine-tuning) | 0.2303 | 0.0592 | 0.2794 | 0.3524 | — |
| Majority-class baseline (always `False`) | 0.2453 | 0.0000 | 0.7358 | 0.0000 | — |
| Zero-shot open LLM (`Qwen2.5-3B-Instruct`, `v1_zero`) | 0.3347 | 0.1500 | 0.4859 | 0.3683 | — |
| Few-shot open LLM (`Qwen2.5-3B-Instruct`, `v2_fewshot`) | 0.3439 | 0.0628 | 0.5829 | 0.3860 | — |
| Soft prompting (`Qwen2.5-3B-Instruct`, 20 virtual tokens) | 0.4833 | 0.2700 | 0.7751 | 0.4048 | 0.3820 |
| RRF + reranker + LightGBM (69 numeric/IR/NLI features, rounds chosen on train) † | 0.5207 | 0.3964 | 0.7753 | 0.3904 | 0.4890 |
| Soft prompting (`Qwen3-4B`, 20 virtual tokens, 2 ep) | 0.5253 | 0.4140 | 0.7950 | 0.3669 | 0.4724 |
| Claim-only TF-IDF + LogReg (no retrieval) | 0.5325 | 0.4279 | 0.7596 | 0.4099 | 0.5046 |
| `roberta-large-mnli` + numeric "Facts" prefix + logit-adjusted loss ($\tau=1.0$) | 0.5670 | 0.5142 | 0.7652 | 0.4215 | 0.5365 |
| MIL `roberta-large-mnli` (`k=5`, per-snippet attention/max/mean pooling) | 0.5861 | 0.5343 | 0.7930 | 0.4309 | 0.5394 |
| RRF + reranker + `roberta-base` (`k=5, len=512`) | 0.5877 | 0.5034 | 0.8043 | 0.4555 | 0.5339 |
| RRF + reranker + `Qwen3-4B` 4-bit QLoRA (`k=5, len=576`, 2 ep) | 0.5892 | 0.5029 | 0.8249 | 0.4399 | 0.5538 |
| RRF + reranker + `roberta-large-mnli` (`k=3, len=384`, 3 ep) | 0.5934 | 0.5208 | 0.8115 | 0.4480 | 0.5306 |
| `roberta-large-mnli` + numeric "Facts" prefix + weighted CE (`k=3`) | 0.5978 | 0.5315 | 0.8071 | 0.4548 | 0.5491 |
| RRF + reranker + `Qwen2.5-3B-Instruct` 4-bit QLoRA (`k=3, len=448`, 3 ep) | **0.6004** | 0.5347 | 0.8118 | 0.4546 | 0.5511 |
| *Development history (previous LightGBM member, early-stopped on dev):* ¶ | | | | | |
| 5-model equal-weight geo ensemble + CV class multipliers (train-only members) ¶ | 0.6194 ‡ | 0.5437 | 0.8185 | 0.4962 | 0.5885 |
| Same + label-free test prior matching (train-only members) ¶ | 0.6194 ‡ | 0.5437 | 0.8185 | 0.4962 | 0.5853 |
| Same recipe, members retrained on train + dev, CV class multipliers (no prior matching) ¶ | — § | — | — | — | 0.5989 |
| Calibrated 5-model ensemble, `optimized_geo`, `--full --prior-match` ¶ | 0.6245 ‖ | — | — | — | 0.5987 |
| Test-informed variant: equal-weight geo + prior matching, members retrained on train + dev ¶ (`predictions/test_predictions_test_informed.csv`) | — § | — | — | — | 0.6001 |
| *Final system (strict protocol):* | | | | | |
| **Strict dev-only recipe (nested 5×5-fold CV, one-SE rule): `optimized_geo`, argmax, members retrained on train + dev** | **0.6205** ** | 0.5627 | 0.8325 | 0.4878 | **0.5730** |

† Boosting rounds chosen by 5-fold CV inside train, so this dev score is unbiased. An earlier 33-feature LightGBM without the structured-quantity and NLI features scored `0.5137` on dev; the current code no longer produces it.
‡ In-sample dev score after the class multipliers.
§ Not measurable: dev is part of these models' training data.
‖ 5-fold dev CV OOF Macro-F1 with per-model temperature scaling. Temperature scaling roughly halves dev ECE (`roberta-large-mnli` `0.0676` → `0.0324`, `Qwen2.5-3B` `0.0428` → `0.0247`; in-sample, because the temperatures are fitted and measured on all of dev).
¶ Recorded during development with the previous LightGBM member, whose rounds were picked by early stopping on dev, so their dev numbers are slightly optimistic. Several of these were scored on test while choices were still being made (see "Protocol notes"). They are kept for transparency, not as results.
\*\* Mean nested-CV Macro-F1 (5 folds × 5 repeats, SE `0.0090`). The per-class columns are the recipe refitted on all of dev (in-sample Macro-F1 `0.6277`).

**Final test result** (`test_predictions.csv`, $N = 3,656$, official scorer, scored once after the recipe was locked): **Macro-F1 = `0.5730`** (95% bootstrap CI `[0.5545, 0.5915]`, `src/bootstrap.py`), per-class F1 **True** = `0.5149`, **False** = `0.8134`, **Conflicting** = `0.3908`, accuracy = `69.23%`. The best single model on test is Qwen3-4B QLoRA (`0.5538` train-only).

**Why the strict system scores lower on test than the test-informed variant** (`0.5730` vs. `0.6001`; paired bootstrap, the difference is significant). Dev cross-validation favoured fitted weights, which put 43% of the weight on Qwen2.5-3B. That member got worse after retraining on train + dev (see the retraining table below), which dev cannot detect because dev is then part of training. The strict recipe also has no correction for the test shift toward `False` (it predicts `Conflicting` for 16.4% of test claims against 18.2% gold, and `True` recall drops to `0.42`). Prior matching corrects that shift on test but lowered the selected blend's dev CV score (`0.6205` → `0.6167`), so the strict protocol does not use it. The gap is the measured cost of choosing on dev alone when test is distributed differently from dev.

#### Protocol notes (honest disclosure)
- **How the final number was produced.** The selection rule (nested 5×5-fold dev CV, one-standard-error rule, 30 candidate recipes, `src/select_final.py`) was written down before the final scoring. The selected recipe was locked in `artifacts/locked_ensemble_config.json` using dev only, then applied once to the retrained members and scored once on test (`0.5730`). No test result was used to change it.
- **Test labels were scored more than once earlier in development.** Earlier versions of this README reported test scores for intermediate systems: v1 ensemble `0.5323`, dev-optimized weights `0.5658`, a 33-feature-LightGBM version of the equal-weight geo + prior-matching recipe at `0.5840`/`0.5873`/`0.5931`/`0.6004` (commit `3591e5b`), and the 69-feature version at `0.6001`. That recipe used two choices made with test scores in view. Prior matching was added after the test class shift was observed (it is neutral on dev). The equal-weight blend was also kept over the dev-preferred calibrated `optimized_geo` blend after comparing test scores. Its predictions are kept as `predictions/test_predictions_test_informed.csv` for transparency, but it is not the reported result.
- **Remaining dev optimism.** Each neural member keeps the epoch with the best dev Macro-F1, so member dev scores (and the CV of blends over them) are somewhat optimistic. The ensemble recipe and LightGBM no longer fit anything on the dev rows they are scored on.

#### Effect of Retraining on Train + Dev (Test Macro-F1, single models, argmax)

| Model | Train only | Train + dev | Δ |
| :--- | :---: | :---: | :---: |
| `Qwen3-4B` 4-bit QLoRA (2 ep) | 0.5538 | 0.5544 | +0.06 |
| `Qwen2.5-3B-Instruct` 4-bit QLoRA (3 ep) | 0.5511 | 0.5445 | −0.66 |
| `roberta-large-mnli` (3 ep) | 0.5306 | 0.5491 | +1.85 |
| `roberta-base` (4 ep) | 0.5339 | 0.5491 | +1.52 |
| LightGBM, 69 features (424 train-CV rounds) | 0.4890 | 0.4941 | +0.51 |

*The encoders gain the most. Qwen2.5-3B's train loss falls sharply in its third epoch (`0.69` → `0.38`) on the larger set, which suggests 3 fixed epochs overfit slightly once dev is added. It was still used as retrained on train + dev, following the rule fixed before scoring.*

### Dev Error Analysis by `taxonomy_label` (locked recipe on train-only members, refitted on all of dev, so in-sample; `predictions/dev_predictions.csv`; the train + dev models cannot be scored on dev)

| Taxonomy | Count | Macro-F1 | True F1 | False F1 | Conflicting F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `comparison` | 339 | 0.6284 | 0.6500 | 0.6768 | 0.5583 |
| `temporal` | 844 | 0.6278 | 0.5946 | 0.8996 | 0.3893 |
| `statistical` | 1,432 | 0.6085 | 0.5312 | 0.7890 | 0.5054 |
| `interval` | 469 | 0.5830 | 0.5185 | 0.8350 | 0.3956 |

Interval claims are hardest: a range can be partly right, which is exactly what `Conflicting` encodes, and that is the weakest class everywhere.

## 4. Discussion
This project applies the core Information Retrieval material from the course. We built an inverted-index sparse retriever with BM25, using term-frequency saturation ($k_1$) and document-length normalization ($b$), with stemming, stopword removal, and number-aware tokenization. Query decomposition and weighted **Reciprocal Rank Fusion** handle multi-part numerical claims. **RM3 pseudo-relevance feedback** let us measure query drift on numerical claims, and a dense bi-encoder served as a hybrid lexical + semantic retrieval baseline. The **two-stage retrieve-then-rerank** architecture pairs fast lexical recall with a high-precision cross-encoder. We evaluated it offline with **MRR@1, MRR@5, Hit@5**, and exact-number recall, using a document-overlap relevance proxy that we built because the collection has no qrels. On the classification side, we handled class imbalance with Macro-F1, class-weighted losses, and threshold tuning. We avoided overfitting the evaluation through cross-validated model selection on dev, paired-bootstrap significance tests, and bootstrap confidence intervals. Per-taxonomy error analysis, plus a split by retrieval hit vs. miss, connects retrieval quality to verification quality.

## 5. How to Run

### Prerequisites
- Python **3.12** and [`uv`](https://docs.astral.sh/uv/)
- NVIDIA GPU for retrieval reranking and model training (tested on an **RTX 5060 8GB**, PyTorch CUDA 12.8 `cu128`, `bf16`, `triton-windows` / `triton` for `torch.compile`, 4-bit NF4 `bitsandbytes`). Rebuilding the final predictions from cached probabilities (option A) needs only a CPU.
- Dataset fetched under `data/English/`

### Setup
```powershell
uv sync
uv run pre-commit install
uv run python scripts/fetch_data.py
# Optionally also pull the large caches (BM25 index, retrieval runs, NLI features) into artifacts/:
uv run python scripts/fetch_data.py --with-artifacts
```

The repository already tracks every saved model probability file (`artifacts/preds/*.npy`, about 1.4 MB) and the locked ensemble configs (`artifacts/*.json`), so option A and every model-level number in Section 3 can be checked from a fresh clone plus the dataset, without a GPU or the large caches. The Drive artifacts folder may also contain files under `preds/`. After `--with-artifacts`, run `git status artifacts/` and restore any changed tracked file with `git checkout -- artifacts/` so option A uses the committed probabilities.

### A. Reproduce the final predictions from cached probabilities (CPU, minutes)
Needs only the dataset (`fetch_data.py`) and the tracked `artifacts/preds/`. This reproduces `test_predictions.csv` exactly (Macro-F1 `0.5730`) and `predictions/dev_predictions.csv` (in-sample dev `0.6277`):
```powershell
uv run python -m src.select_final    # strict dev-only selection (nested 5x5-fold CV, ~3 min); locks the recipe
uv run python -m src.ensemble --full # apply the locked recipe to the train+dev members -> test_predictions.csv
uv run python evaluate_t3.py --gold data/English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
uv run python evaluate_t3.py --gold data/English/english_test_gold_labels.json --pred test_predictions.csv
```
`src/select_final.py` never reads test labels. Only `--full` and the explicit `evaluate_t3.py` calls score test. `uv run pytest -q tests` includes tests that re-derive `test_predictions.csv` and `predictions/dev_predictions.csv` from the cached probabilities and the locked recipe, and that check the submission file against the format in the brief.

### B. Reproduce the full 5-model pipeline from scratch (GPU, hours)
`bash scripts/reproduce.sh --full` runs these steps:
```powershell
# 1. Stage 1 & 2: BM25 index + sub-question RRF + BGE cross-encoder reranking (train, val, test)
uv run python main.py --stage retrieve --retrieval-mode rrf_rerank

# 2. Zero-shot evidence-pool NLI features (frozen DeBERTa-v3-large NLI); LightGBM uses them if cached
uv run python main.py --stage nli --retrieval-mode rrf_rerank

# 3. Claim-only TF-IDF baseline + 69-feature LightGBM (train-only, plus the train+dev refit)
uv run python main.py --stage baseline --retrieval-mode rrf_rerank --full-data

# 4. Fine-tune RoBERTa-base (k=5, len=512, 4 epochs)
uv run python main.py --stage train --verifier-model FacebookAI/roberta-base --retrieval-mode rrf_rerank --top-k 5 --max-length 512 --epochs 4 --batch-size 8 --grad-accum 4 --lr 2e-5

# 5. Fine-tune NLI-pretrained RoBERTa-large-mnli (k=3, len=384, 3 epochs)
uv run python main.py --stage train --verifier-model FacebookAI/roberta-large-mnli --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing

# 6. 4-bit NF4 QLoRA on Qwen2.5-3B-Instruct (k=3, len=448, 3 epochs) and Qwen3-4B (k=5, len=576, 2 epochs)
uv run python -m src.train_qlora --model Qwen/Qwen2.5-3B-Instruct --lora-r 16 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4 --top-k 3 --max-length 448
uv run python -m src.train_qlora --model Qwen/Qwen3-4B --lora-r 16 --epochs 2 --batch-size 2 --grad-accum 16 --lr 1.5e-4 --top-k 5 --max-length 576

# 7. Select and lock the ensemble recipe on dev only (nested 5x5-fold CV, one-SE rule)
uv run python -m src.select_final

# 8. Retrain the neural members on train + dev (fixed epochs), then apply the locked blend
uv run python main.py --stage train --verifier-model FacebookAI/roberta-base --retrieval-mode rrf_rerank --top-k 5 --max-length 512 --epochs 4 --batch-size 8 --grad-accum 4 --lr 2e-5 --full-data
uv run python main.py --stage train --verifier-model FacebookAI/roberta-large-mnli --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --full-data
uv run python -m src.train_qlora --model Qwen/Qwen2.5-3B-Instruct --lora-r 16 --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-4 --top-k 3 --max-length 448 --full-data
uv run python -m src.train_qlora --model Qwen/Qwen3-4B --lora-r 16 --epochs 2 --batch-size 2 --grad-accum 16 --lr 1.5e-4 --top-k 5 --max-length 576 --full-data
uv run python -m src.ensemble --full

# 9. Score with the official scorer
uv run python evaluate_t3.py --gold data/English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
uv run python evaluate_t3.py --gold data/English/english_test_gold_labels.json --pred test_predictions.csv
```
GPU training is not bit-deterministic (bf16, `torch.compile`, 4-bit kernels), so retrained members can move the final score by about ±0.005. The LightGBM member reproduces exactly on CPU.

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
not be used to choose settings. No results from this 7B experiment are reported in this README, and it is not part of the final system.

### Reproduce Research Ablations & Diagnostics
```powershell
# Offline retrieval evaluation (writes artifacts/retrieval_eval_dev_<mode>.json)
uv run python -m src.eval_retrieval --retrieval-mode rrf_rerank
# Stage 1 alone needs the `rrf` cache (main.py --stage retrieve --retrieval-mode rrf)
uv run python -m src.eval_retrieval --retrieval-mode rrf

# RM3 pseudo-relevance feedback and hybrid dense retrieval ablations
uv run python main.py --stage retrieve --retrieval-mode prf_rrf
uv run python -m src.eval_retrieval --retrieval-mode prf_rrf
uv run python main.py --stage retrieve --retrieval-mode dense_rrf_rerank
uv run python -m src.eval_retrieval --retrieval-mode dense_rrf_rerank

# Zero-shot & 3-shot prompted Qwen2.5-3B-Instruct baselines
uv run python -m src.eval_qwen_zeroshot --model Qwen/Qwen2.5-3B-Instruct --prompt-style v1_zero --splits val
uv run python -m src.eval_qwen_zeroshot --model Qwen/Qwen2.5-3B-Instruct --prompt-style v2_fewshot --splits val

# Soft prompting (20 virtual tokens) on Qwen2.5-3B & Qwen3-4B
uv run python -m src.train_soft_prompt --model Qwen/Qwen2.5-3B-Instruct --virtual-tokens 20 --epochs 3 --batch-size 4 --grad-accum 8 --lr 1e-2 --top-k 3 --max-length 448
uv run python -m src.train_soft_prompt --model Qwen/Qwen3-4B --virtual-tokens 20 --epochs 2 --batch-size 4 --grad-accum 8 --lr 1e-2 --top-k 3 --max-length 448

# roberta-large-mnli with the computed numeric "Facts:" prefix (weighted CE, and logit-adjusted loss)
uv run python main.py --stage train --verifier-model FacebookAI/roberta-large-mnli --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --numeric-facts --run-tag roberta_large_mnli_numfacts_ce_k3
uv run python main.py --stage train --verifier-model FacebookAI/roberta-large-mnli --retrieval-mode rrf_rerank --top-k 3 --max-length 384 --epochs 3 --batch-size 2 --grad-accum 16 --lr 1e-5 --grad-checkpointing --numeric-facts --loss-type logit_adjusted --run-tag roberta_large_mnli_num_logitadj_k3

# Multiple-instance (per-snippet) roberta-large-mnli verifier
uv run python main.py --stage mil --verifier-model FacebookAI/roberta-large-mnli --retrieval-mode rrf_rerank --top-k 5 --epochs 3 --batch-size 2 --grad-accum 16 --lr 1e-5

# Older single-split blend selection (development history; superseded by src.select_final,
# which already covers calibration, all blends and decision rules)
uv run python -m src.ensemble --calibrate --predict-test --prior-match

# Dev error analysis (taxonomy, retrieval hit vs miss) and bootstrap CIs
uv run python -m src.error_analysis
uv run python -m src.bootstrap --gold data/English/english_test_gold_labels.json --pred test_predictions.csv

# Unit tests and lint
uv run pytest -q tests
uv run ruff check . && uv run ruff format --check .
```
Note: `--stage train` and the Qwen trainers use no numeric "Facts:" prefix by default, matching how the ensemble members were trained. The older `src.ensemble --predict-test` command overwrites `test_predictions.csv`, `predictions/dev_predictions.csv`, and `artifacts/locked_ensemble_config.json`, so re-run option A afterwards to restore the final system.

## 6. Team

| Name | Roll No. | Contribution |
| --- | --- | --- |
| Kingshuk Patra | 24AI10031 | Architected the end-to-end pipeline (`src/run_pipeline.py`, `src/data.py`, `src/config.py`), built the two-stage BM25 + hybrid dense/sub-question RRF + BGE cross-encoder retrieval system (`src/retrieval.py`), implemented and trained the RoBERTa cross-encoder and Multiple-Instance Learning (MIL) verifiers along with numeric-facts and logit-adjusted loss ablations (`src/train_verifier.py`, `src/train_mil.py`), and led the nested-CV ensemble selection (`src/select_final.py`, `src/ensemble.py`). |
| Shubhajeet Das | 24AI10013 | Engineered the numeric, unit-aware, temporal, IR, and DeBERTa-v3-large NLI features and trained the TF-IDF + LightGBM baseline (`src/numeric.py`, `src/features.py`, `src/nli_features.py`, `src/train_baseline.py`). |
| Kothagundla Reshmitha | 24AI10033 | Implemented the QLoRA, soft-prompt, and zero-/few-shot Qwen LLM verifiers (`src/train_qlora.py`, `src/train_soft_prompt.py`, `src/eval_qwen_zeroshot.py`). |
| Aditya Mondal | 24AI10016 | Built per-model temperature calibration, Macro-F1 post-processing/prior matching, and offline retrieval evaluation metrics (`src/calibrate.py`, `src/postprocess.py`, `src/eval_retrieval.py`). |
| Algubelli Sreeja | 24AI10010 | Developed the paired-bootstrap confidence interval harness, taxonomy/retrieval error analysis, data/reproducibility scripts, and unit test suite (`src/bootstrap.py`, `src/error_analysis.py`, `scripts/fetch_data.py`, `scripts/reproduce.sh`, `tests/`). |
