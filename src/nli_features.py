"""Evidence-pool zero-shot NLI feature extraction (Phase 2: merges Ideas 2 and 5).

Builds a deduplicated pool per claim from:
  - top-5 reranked snippets for the full claim
  - top-2 reranked snippets for each decomposed sub-question
Scores every (premise=snippet, hypothesis=claim) pair with a frozen NLI model
(`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`), caches the 3-way
probabilities, and aggregates 20 claim-level features for LightGBM and MIL.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from src.config import LABEL2ID, PATHS, configure_torch_blackwell
from src.data import SplitName, load_claims

logger = logging.getLogger(__name__)

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

NLI_FEATURE_NAMES: list[str] = [
    "nli_max_entail",
    "nli_mean_entail",
    "nli_max_contra",
    "nli_mean_contra",
    "nli_max_neutral",
    "nli_mean_neutral",
    "nli_entail_minus_contra_max",
    "nli_entail_minus_contra_mean",
    "nli_count_entail_gt_07",
    "nli_count_contra_gt_07",
    "nli_disagreement_flag",
    "nli_mean_dist_entropy",
    "nli_subq_support_frac",
    "nli_subq_refute_frac",
    "nli_weighted_entail_mean",
    "nli_weighted_contra_mean",
    "nli_weighted_neutral_mean",
    "nli_top1_entail",
    "nli_top1_contra",
    "nli_pool_size",
]


def nli_dir() -> Path:
    return PATHS.artifacts_dir / "nli"


def nli_agg_path(split: SplitName, mode: str) -> Path:
    return nli_dir() / f"{split}_{mode}_agg.npy"


def nli_pairs_path(split: SplitName, mode: str) -> Path:
    return nli_dir() / f"{split}_{mode}_pairs.jsonl"


def resolve_nli_label_indices(id2label: dict[int, str]) -> tuple[int, int, int]:
    """Return (entail_idx, neutral_idx, contra_idx) from a checkpoint's id2label."""
    lower = {str(v).lower(): int(k) for k, v in id2label.items()}
    for key in ("entailment", "neutral", "contradiction"):
        if key not in lower:
            raise ValueError(f"Expected NLI label {key!r} in id2label={id2label}")
    return lower["entailment"], lower["neutral"], lower["contradiction"]


def build_evidence_pool(
    claim_evs: list[dict[str, Any]],
    subq_evs: list[list[dict[str, Any]]] | None = None,
    claim_top_k: int = 5,
    subq_top_k: int = 2,
) -> tuple[list[dict[str, Any]], list[list[str]]]:
    """Deduplicate top-K full-claim and per-sub-question snippets by doc_id.

    Returns:
        (pool_items, subq_doc_ids_per_subq)
    """
    pool: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for ev in claim_evs[:claim_top_k]:
        did = str(ev.get("doc_id", ev.get("text", "")[:64]))
        if did not in seen_ids:
            seen_ids.add(did)
            pool.append(ev)

    subq_doc_ids: list[list[str]] = []
    if subq_evs:
        for sq_list in subq_evs:
            sq_ids: list[str] = []
            for ev in sq_list[:subq_top_k]:
                did = str(ev.get("doc_id", ev.get("text", "")[:64]))
                sq_ids.append(did)
                if did not in seen_ids:
                    seen_ids.add(did)
                    pool.append(ev)
            subq_doc_ids.append(sq_ids)

    return pool, subq_doc_ids


def aggregate_nli_features(
    pair_probs: np.ndarray,
    rerank_scores: np.ndarray,
    pool_doc_ids: list[str],
    subq_doc_ids: list[list[str]],
) -> np.ndarray:
    """Aggregate (M, 3) [entail, neutral, contra] pair probabilities into 20 features."""
    if len(pair_probs) == 0:
        return np.zeros(len(NLI_FEATURE_NAMES), dtype=np.float32)

    ent = pair_probs[:, 0]
    neu = pair_probs[:, 1]
    con = pair_probs[:, 2]

    max_ent = float(np.max(ent))
    mean_ent = float(np.mean(ent))
    max_con = float(np.max(con))
    mean_con = float(np.mean(con))
    max_neu = float(np.max(neu))
    mean_neu = float(np.mean(neu))

    cnt_ent = float(np.sum(ent > 0.7))
    cnt_con = float(np.sum(con > 0.7))
    disagree = float(cnt_ent > 0 and cnt_con > 0)

    mean_dist = np.clip(np.array([mean_ent, mean_neu, mean_con], dtype=np.float64), 1e-8, 1.0)
    mean_dist /= mean_dist.sum()
    entropy = float(-np.sum(mean_dist * np.log(mean_dist)))

    # Sub-question support / refute fractions using each sub-question's top snippet
    doc_to_prob = {did: pair_probs[i] for i, did in enumerate(pool_doc_ids)}
    if subq_doc_ids:
        sq_sup = 0
        sq_ref = 0
        valid_sq = 0
        for sq_ids in subq_doc_ids:
            if not sq_ids:
                continue
            p = doc_to_prob.get(sq_ids[0])
            if p is None:
                continue
            valid_sq += 1
            if p[0] > 0.5 and p[0] > p[2]:
                sq_sup += 1
            if p[2] > 0.5 and p[2] > p[0]:
                sq_ref += 1
        subq_sup_frac = sq_sup / max(valid_sq, 1)
        subq_ref_frac = sq_ref / max(valid_sq, 1)
    else:
        subq_sup_frac = 0.0
        subq_ref_frac = 0.0

    # Softmax-weighted mean using reranker / BM25 score
    sc = np.asarray(rerank_scores, dtype=np.float64)
    sc = sc - np.max(sc)
    w = np.exp(sc)
    w /= max(float(w.sum()), 1e-12)
    w_ent = float(np.sum(w * ent))
    w_con = float(np.sum(w * con))
    w_neu = float(np.sum(w * neu))

    return np.array(
        [
            max_ent,
            mean_ent,
            max_con,
            mean_con,
            max_neu,
            mean_neu,
            max_ent - max_con,
            mean_ent - mean_con,
            cnt_ent,
            cnt_con,
            disagree,
            entropy,
            float(subq_sup_frac),
            float(subq_ref_frac),
            w_ent,
            w_con,
            w_neu,
            float(ent[0]),
            float(con[0]),
            float(len(pair_probs)),
        ],
        dtype=np.float32,
    )


def run_nli_extraction(
    splits: tuple[SplitName, ...] = ("train", "val", "test"),
    retrieval_mode: str = "rrf_rerank",
    nli_model: str = DEFAULT_NLI_MODEL,
    batch_size: int = 32,
    max_length: int = 384,
    force: bool = False,
) -> None:
    """Compute and cache zero-shot NLI pair scores and aggregated features for all splits."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from src.retrieval import (
        load_retrieved,
        load_subq_retrieved,
        retrieval_cache_path,
        subq_retrieval_cache_path,
    )

    nli_dir().mkdir(parents=True, exist_ok=True)
    needed = [sp for sp in splits if force or not nli_agg_path(sp, retrieval_mode).exists()]
    if not needed:
        logger.info("All NLI feature caches already exist for mode=%s.", retrieval_mode)
        return

    device, dtype = configure_torch_blackwell()
    logger.info("Loading frozen NLI model: %s", nli_model)
    tokenizer = AutoTokenizer.from_pretrained(nli_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        nli_model,
        torch_dtype=dtype if device.type == "cuda" else torch.float32,
    )
    model.eval()
    model.to(device)
    ent_i, neu_i, con_i = resolve_nli_label_indices(model.config.id2label)
    logger.info("NLI id2label mapping -> entail=%d, neutral=%d, contra=%d", ent_i, neu_i, con_i)

    for split in needed:
        records = load_claims(split)
        claim_evs = load_retrieved(retrieval_cache_path(split, retrieval_mode))
        sq_path = subq_retrieval_cache_path(split, retrieval_mode)
        subq_evs = load_subq_retrieved(sq_path) if sq_path.exists() else [None] * len(records)

        pools: list[list[dict[str, Any]]] = []
        subq_id_lists: list[list[list[str]]] = []
        flat_premises: list[str] = []
        flat_hypotheses: list[str] = []
        spans: list[tuple[int, int]] = []

        for rec, cevs, sqevs in zip(records, claim_evs, subq_evs, strict=True):
            pool, sq_ids = build_evidence_pool(cevs, sqevs)
            pools.append(pool)
            subq_id_lists.append(sq_ids)
            s = len(flat_premises)
            for item in pool:
                flat_premises.append(str(item["text"]))
                flat_hypotheses.append(rec.claim)
            spans.append((s, len(flat_premises)))

        all_probs = np.zeros((len(flat_premises), 3), dtype=np.float32)
        with torch.inference_mode():
            for start in tqdm(
                range(0, len(flat_premises), batch_size),
                desc=f"NLI ({split})",
                leave=False,
            ):
                end = min(start + batch_size, len(flat_premises))
                enc = tokenizer(
                    flat_premises[start:end],
                    flat_hypotheses[start:end],
                    padding=True,
                    truncation="only_first",
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=dtype,
                    enabled=device.type == "cuda",
                ):
                    logits = model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                # Reorder to [entail, neutral, contra]
                all_probs[start:end] = probs[:, [ent_i, neu_i, con_i]]

        agg_rows = np.zeros((len(records), len(NLI_FEATURE_NAMES)), dtype=np.float32)
        with nli_pairs_path(split, retrieval_mode).open("w", encoding="utf-8") as fh:
            for i, (rec, pool, sq_ids, (s, e)) in enumerate(
                zip(records, pools, subq_id_lists, spans, strict=True)
            ):
                p_probs = all_probs[s:e]
                r_scores = np.array(
                    [float(item.get("rerank_score", item.get("bm25_score", 0.0))) for item in pool],
                    dtype=np.float32,
                )
                doc_ids = [str(item.get("doc_id", "")) for item in pool]
                agg_rows[i] = aggregate_nli_features(p_probs, r_scores, doc_ids, sq_ids)
                fh.write(
                    json.dumps(
                        {
                            "index": rec.index,
                            "doc_ids": doc_ids,
                            "probs": np.round(p_probs, 5).tolist(),
                        }
                    )
                    + "\n"
                )

        np.save(nli_agg_path(split, retrieval_mode), agg_rows)
        logger.info(
            "Saved NLI aggregated features %s -> %s",
            agg_rows.shape,
            nli_agg_path(split, retrieval_mode),
        )

        if split == "train":
            y = np.array([r.label_id for r in records], dtype=np.int64)
            conf_id = LABEL2ID["Conflicting"]
            dis_idx = NLI_FEATURE_NAMES.index("nli_disagreement_flag")
            mask = agg_rows[:, dis_idx] > 0.5
            base_rate = float(np.mean(y == conf_id))
            dis_rate = float(np.mean(y[mask] == conf_id)) if np.any(mask) else 0.0
            logger.info(
                "Train Conflicting rate: base=%.4f vs disagreement_flag=1 -> %.4f (%d claims)",
                base_rate,
                dis_rate,
                int(np.sum(mask)),
            )
