"""Two-stage Information Retrieval pipeline: BM25 + RRF + Cross-Encoder Reranker."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
import Stemmer
from tqdm import tqdm

from src.config import PATHS, configure_torch_blackwell, maybe_compile_model
from src.data import ClaimRecord, SplitName, load_claims, load_corpus

logger = logging.getLogger(__name__)

# Normalize commas inside numbers ("40,000" -> "40000") so BM25 matches both formats.
_NUM_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9%\.\-]*\b"
_PRF_TERM_RE = re.compile(r"\b[a-z0-9][a-z0-9%\.\-]{2,}\b")
_PRF_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "you",
        "your",
        "they",
        "their",
        "them",
        "she",
        "her",
        "his",
        "him",
        "its",
        "our",
        "out",
        "about",
        "into",
        "over",
        "after",
        "before",
        "between",
        "under",
        "more",
        "most",
        "some",
        "such",
        "only",
        "also",
        "than",
        "then",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "what",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "other",
        "can",
        "will",
        "just",
        "should",
        "could",
        "would",
        "may",
        "might",
        "been",
        "being",
        "does",
        "did",
        "doing",
        "said",
        "says",
        "claim",
        "claims",
        "claimed",
        "according",
        "video",
        "post",
        "facebook",
        "twitter",
        "shared",
        "image",
        "photo",
        "article",
        "news",
        "report",
        "reported",
        "http",
        "https",
        "www",
        "com",
        "org",
        "html",
        "pages",
        "page",
    }
)


def preprocess_for_bm25(text: str) -> str:
    """Normalize formatted numbers while preserving dates, percentages, and decimals."""
    return _NUM_COMMA_RE.sub("", text.lower())


class BM25CorpusIndex:
    """Fast BM25 index over the 426k English evidence corpus using bm25s."""

    def __init__(self, index_dir: Path | None = None) -> None:
        self.index_dir = index_dir or PATHS.index_dir
        self.stemmer = Stemmer.Stemmer("english")
        self.retriever: bm25s.BM25 | None = None
        self.doc_ids: list[str] = []
        self.texts: list[str] = []

    def build_or_load(self, force_rebuild: bool = False) -> None:
        """Load cached BM25 index from disk, or build and persist it."""
        self.doc_ids, self.texts = load_corpus()
        marker = self.index_dir / "vocab.index.json"

        if not force_rebuild and marker.exists():
            logger.info("Loading existing BM25 index from %s", self.index_dir)
            self.retriever = bm25s.BM25.load(str(self.index_dir), load_corpus=False)
            return

        logger.info("Building BM25 index over %d snippets...", len(self.texts))
        cleaned = [preprocess_for_bm25(t) for t in self.texts]
        corpus_tokens = bm25s.tokenize(
            cleaned,
            stopwords="en",
            stemmer=self.stemmer,
            token_pattern=_TOKEN_PATTERN,
            show_progress=True,
        )
        self.retriever = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
        self.retriever.index(corpus_tokens, show_progress=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(self.index_dir))
        logger.info("Saved BM25 index to %s", self.index_dir)

    def _query_batch(self, queries: list[str], top_k: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.retriever is not None, "Call build_or_load() first."
        cleaned = [preprocess_for_bm25(q) for q in queries]
        q_tokens = bm25s.tokenize(
            cleaned,
            stopwords="en",
            stemmer=self.stemmer,
            token_pattern=_TOKEN_PATTERN,
            show_progress=False,
        )
        results, scores = self.retriever.retrieve(q_tokens, k=top_k, show_progress=False)
        return results, scores

    def retrieve_claim_only(
        self,
        records: list[ClaimRecord],
        top_k: int = 30,
        batch_size: int = 512,
    ) -> list[list[dict[str, Any]]]:
        """Retrieve top_k BM25 passages using only the claim text."""
        all_hits: list[list[dict[str, Any]]] = []
        for start in tqdm(
            range(0, len(records), batch_size),
            desc="BM25 (claim-only)",
            leave=False,
        ):
            batch = records[start : start + batch_size]
            res, sc = self._query_batch([r.claim for r in batch], top_k=top_k)
            for row_idx in range(len(batch)):
                hits: list[dict[str, Any]] = []
                for rank in range(res.shape[1]):
                    doc_idx = int(res[row_idx, rank])
                    score = float(sc[row_idx, rank])
                    hits.append(
                        {
                            "doc_id": self.doc_ids[doc_idx],
                            "bm25_score": score,
                            "rrf_score": 1.0 / (60.0 + rank + 1),
                            "text": self.texts[doc_idx],
                        }
                    )
                all_hits.append(hits)
        return all_hits

    def retrieve_with_rrf(
        self,
        records: list[ClaimRecord],
        claim_k: int = 50,
        subq_k: int = 20,
        out_k: int = 30,
        rrf_k: float = 60.0,
        claim_weight: float = 2.0,
        subq_weight: float = 1.0,
        batch_size: int = 512,
    ) -> list[list[dict[str, Any]]]:
        """Fuse claim-level and decomposed sub-question BM25 rankings via RRF."""
        # 1. Batch-retrieve for all claims
        claim_res_list: list[np.ndarray] = []
        claim_sc_list: list[np.ndarray] = []
        for start in tqdm(
            range(0, len(records), batch_size),
            desc="BM25 (claims)",
            leave=False,
        ):
            batch = records[start : start + batch_size]
            res, sc = self._query_batch([r.claim for r in batch], top_k=claim_k)
            claim_res_list.append(res)
            claim_sc_list.append(sc)
        claim_res = np.vstack(claim_res_list)
        claim_sc = np.vstack(claim_sc_list)

        # 2. Flatten all sub-questions for fast batched BM25 lookup
        flat_subqs: list[str] = []
        subq_spans: list[tuple[int, int]] = []
        for rec in records:
            s = len(flat_subqs)
            flat_subqs.extend(rec.sub_questions)
            subq_spans.append((s, len(flat_subqs)))

        subq_res = np.empty((0, subq_k), dtype=np.int64)
        subq_sc = np.empty((0, subq_k), dtype=np.float32)
        if flat_subqs:
            sq_res_list: list[np.ndarray] = []
            sq_sc_list: list[np.ndarray] = []
            for start in tqdm(
                range(0, len(flat_subqs), batch_size),
                desc="BM25 (sub-questions)",
                leave=False,
            ):
                res, sc = self._query_batch(flat_subqs[start : start + batch_size], top_k=subq_k)
                sq_res_list.append(res)
                sq_sc_list.append(sc)
            subq_res = np.vstack(sq_res_list)
            subq_sc = np.vstack(sq_sc_list)

        # 3. Reciprocal Rank Fusion per claim
        fused_all: list[list[dict[str, Any]]] = []
        for i in range(len(records)):
            rrf_scores: dict[int, float] = {}
            best_bm25: dict[int, float] = {}

            for rank in range(claim_res.shape[1]):
                d_idx = int(claim_res[i, rank])
                b_sc = float(claim_sc[i, rank])
                rrf_scores[d_idx] = rrf_scores.get(d_idx, 0.0) + claim_weight / (rrf_k + rank + 1)
                best_bm25[d_idx] = max(best_bm25.get(d_idx, 0.0), b_sc)

            s, e = subq_spans[i]
            for sq_i in range(s, e):
                for rank in range(subq_res.shape[1]):
                    d_idx = int(subq_res[sq_i, rank])
                    b_sc = float(subq_sc[sq_i, rank])
                    rrf_scores[d_idx] = rrf_scores.get(d_idx, 0.0) + subq_weight / (
                        rrf_k + rank + 1
                    )
                    best_bm25[d_idx] = max(best_bm25.get(d_idx, 0.0), b_sc)

            top_docs = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:out_k]
            hits = [
                {
                    "doc_id": self.doc_ids[d_idx],
                    "bm25_score": best_bm25.get(d_idx, 0.0),
                    "rrf_score": float(r_sc),
                    "text": self.texts[d_idx],
                }
                for d_idx, r_sc in top_docs
            ]
            fused_all.append(hits)

        return fused_all

    def _expand_query_rm3(
        self,
        claim: str,
        fb_doc_indices: np.ndarray,
        fb_scores: np.ndarray,
        fb_terms: int = 10,
    ) -> str:
        """Compute RM3 relevance-model expansion terms from top-M pseudo-relevant docs."""
        claim_clean = preprocess_for_bm25(claim)
        claim_terms = set(_PRF_TERM_RE.findall(claim_clean))

        scores = fb_scores.astype(np.float64)
        scores = scores - np.max(scores)
        doc_weights = np.exp(scores)
        doc_weights /= max(float(doc_weights.sum()), 1e-12)

        term_scores: dict[str, float] = {}
        for d_idx, w_d in zip(fb_doc_indices, doc_weights, strict=True):
            toks = _PRF_TERM_RE.findall(preprocess_for_bm25(self.texts[int(d_idx)]))
            if not toks:
                continue
            inv_len = 1.0 / len(toks)
            for tok in toks:
                if tok in _PRF_STOPWORDS or tok in claim_terms:
                    continue
                term_scores[tok] = term_scores.get(tok, 0.0) + float(w_d) * inv_len

        top_terms = [
            t for t, _ in sorted(term_scores.items(), key=lambda kv: kv[1], reverse=True)[:fb_terms]
        ]
        if not top_terms:
            return claim
        return f"{claim} {' '.join(top_terms)}"

    def retrieve_with_prf_rrf(
        self,
        records: list[ClaimRecord],
        fb_docs: int = 5,
        fb_terms: int = 10,
        claim_k: int = 50,
        prf_k: int = 50,
        subq_k: int = 20,
        out_k: int = 30,
        rrf_k: float = 60.0,
        claim_weight: float = 2.0,
        prf_weight: float = 1.5,
        subq_weight: float = 1.0,
        batch_size: int = 512,
    ) -> list[list[dict[str, Any]]]:
        """Two-round RM3 Pseudo-Relevance Feedback + sub-question Reciprocal Rank Fusion."""
        # Round 1: Initial claim-only BM25 retrieval
        claim_res_list: list[np.ndarray] = []
        claim_sc_list: list[np.ndarray] = []
        for start in tqdm(
            range(0, len(records), batch_size),
            desc="BM25 Round-1 (claims)",
            leave=False,
        ):
            batch = records[start : start + batch_size]
            res, sc = self._query_batch([r.claim for r in batch], top_k=claim_k)
            claim_res_list.append(res)
            claim_sc_list.append(sc)
        claim_res = np.vstack(claim_res_list)
        claim_sc = np.vstack(claim_sc_list)

        # Feedback step: build RM3-expanded queries from top-M Round-1 passages
        expanded_queries = [
            self._expand_query_rm3(
                records[i].claim,
                claim_res[i, :fb_docs],
                claim_sc[i, :fb_docs],
                fb_terms=fb_terms,
            )
            for i in range(len(records))
        ]

        # Round 2: Re-query corpus with RM3-expanded queries
        prf_res_list: list[np.ndarray] = []
        prf_sc_list: list[np.ndarray] = []
        for start in tqdm(
            range(0, len(expanded_queries), batch_size),
            desc="BM25 Round-2 (RM3 PRF)",
            leave=False,
        ):
            res, sc = self._query_batch(expanded_queries[start : start + batch_size], top_k=prf_k)
            prf_res_list.append(res)
            prf_sc_list.append(sc)
        prf_res = np.vstack(prf_res_list)
        prf_sc = np.vstack(prf_sc_list)

        # Sub-question retrieval
        flat_subqs: list[str] = []
        subq_spans: list[tuple[int, int]] = []
        for rec in records:
            s = len(flat_subqs)
            flat_subqs.extend(rec.sub_questions)
            subq_spans.append((s, len(flat_subqs)))

        subq_res = np.empty((0, subq_k), dtype=np.int64)
        subq_sc = np.empty((0, subq_k), dtype=np.float32)
        if flat_subqs:
            sq_res_list: list[np.ndarray] = []
            sq_sc_list: list[np.ndarray] = []
            for start in tqdm(
                range(0, len(flat_subqs), batch_size),
                desc="BM25 (sub-questions)",
                leave=False,
            ):
                res, sc = self._query_batch(flat_subqs[start : start + batch_size], top_k=subq_k)
                sq_res_list.append(res)
                sq_sc_list.append(sc)
            subq_res = np.vstack(sq_res_list)
            subq_sc = np.vstack(sq_sc_list)

        # Fuse Round-1 claim + Round-2 RM3 PRF + sub-questions via RRF
        fused_all: list[list[dict[str, Any]]] = []
        for i in range(len(records)):
            rrf_scores: dict[int, float] = {}
            best_bm25: dict[int, float] = {}
            best_prf: dict[int, float] = {}

            for rank in range(claim_res.shape[1]):
                d_idx = int(claim_res[i, rank])
                b_sc = float(claim_sc[i, rank])
                rrf_scores[d_idx] = rrf_scores.get(d_idx, 0.0) + claim_weight / (rrf_k + rank + 1)
                best_bm25[d_idx] = max(best_bm25.get(d_idx, 0.0), b_sc)

            for rank in range(prf_res.shape[1]):
                d_idx = int(prf_res[i, rank])
                p_sc = float(prf_sc[i, rank])
                rrf_scores[d_idx] = rrf_scores.get(d_idx, 0.0) + prf_weight / (rrf_k + rank + 1)
                best_prf[d_idx] = max(best_prf.get(d_idx, 0.0), p_sc)

            s, e = subq_spans[i]
            for sq_i in range(s, e):
                for rank in range(subq_res.shape[1]):
                    d_idx = int(subq_res[sq_i, rank])
                    b_sc = float(subq_sc[sq_i, rank])
                    rrf_scores[d_idx] = rrf_scores.get(d_idx, 0.0) + subq_weight / (
                        rrf_k + rank + 1
                    )
                    best_bm25[d_idx] = max(best_bm25.get(d_idx, 0.0), b_sc)

            top_docs = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:out_k]
            hits = [
                {
                    "doc_id": self.doc_ids[d_idx],
                    "bm25_score": best_bm25.get(d_idx, 0.0),
                    "prf_score": best_prf.get(d_idx, 0.0),
                    "rrf_score": float(r_sc),
                    "text": self.texts[d_idx],
                }
                for d_idx, r_sc in top_docs
            ]
            fused_all.append(hits)

        return fused_all


class CrossEncoderReranker:
    """Stage-2 neural cross-encoder reranker with bf16 + torch.compile on RTX 5060."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        max_length: int = 384,
        batch_size: int = 64,
        use_compile: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device, self.dtype = configure_torch_blackwell()

        logger.info("Loading cross-encoder reranker: %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=self.dtype if self.device.type == "cuda" else torch.float32,
        )
        model.eval()
        model.to(self.device)
        self.model = maybe_compile_model(
            model,
            enabled=use_compile and self.device.type == "cuda",
            mode="default",
            dynamic=True,
        )

    def rerank(
        self,
        records: list[ClaimRecord],
        candidates: list[list[dict[str, Any]]],
        top_k: int = 10,
    ) -> list[list[dict[str, Any]]]:
        """Score (claim, candidate_text) pairs in batches and keep top_k."""
        import torch

        flat_claims: list[str] = []
        flat_docs: list[str] = []
        spans: list[tuple[int, int]] = []

        for rec, cands in zip(records, candidates, strict=False):
            s = len(flat_claims)
            for c in cands:
                flat_claims.append(rec.claim)
                flat_docs.append(c["text"])
            spans.append((s, len(flat_claims)))

        all_scores = np.zeros(len(flat_claims), dtype=np.float32)

        with torch.inference_mode():
            for start in tqdm(
                range(0, len(flat_claims), self.batch_size),
                desc=f"Reranking ({self.model_name.split('/')[-1]})",
                leave=False,
            ):
                end = min(start + self.batch_size, len(flat_claims))
                enc = self.tokenizer(
                    flat_claims[start:end],
                    flat_docs[start:end],
                    padding=True,
                    truncation="only_second",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.dtype,
                    enabled=self.device.type == "cuda",
                ):
                    logits = self.model(**enc).logits.squeeze(-1)
                all_scores[start:end] = logits.float().cpu().numpy()

        reranked: list[list[dict[str, Any]]] = []
        for cands, (s, e) in zip(candidates, spans, strict=False):
            scored = []
            for cand, r_score in zip(cands, all_scores[s:e], strict=False):
                item = dict(cand)
                item["rerank_score"] = float(r_score)
                scored.append(item)
            scored.sort(key=lambda x: x["rerank_score"], reverse=True)
            reranked.append(scored[:top_k])

        return reranked


def retrieval_cache_path(split: SplitName, mode: str) -> Path:
    return PATHS.retrieval_dir / f"{split}_{mode}.jsonl"


def save_retrieved(
    path: Path,
    records: list[ClaimRecord],
    evidences: list[list[dict[str, Any]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec, evs in zip(records, evidences, strict=False):
            fh.write(
                json.dumps(
                    {"index": rec.index, "claim": rec.claim, "evidences": evs},
                    ensure_ascii=False,
                )
                + "\n"
            )
    logger.info("Saved %d retrieved records to %s", len(records), path)


def load_retrieved(path: Path) -> list[list[dict[str, Any]]]:
    evidences: list[list[dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            evidences.append(row["evidences"])
    return evidences


def run_retrieval(
    splits: tuple[SplitName, ...] = ("train", "val", "test"),
    mode: str = "rrf_rerank",
    reranker_model: str = "BAAI/bge-reranker-base",
    bm25_candidates: int = 30,
    keep_top_k: int = 10,
    batch_size: int = 64,
    use_compile: bool = True,
    force: bool = False,
) -> None:
    """Run and cache retrieval for the requested splits.

    Modes:
      - `bm25_claim`: Stage-1 BM25 using claim text only (for ablation).
      - `rrf`: Stage-1 BM25 with claim + decomposed sub-questions RRF (for ablation).
      - `rrf_rerank`: Stage-1 RRF + Stage-2 Cross-Encoder reranking (full IR pipeline).
    """
    PATHS.ensure_dirs()
    index = BM25CorpusIndex()
    index.build_or_load(force_rebuild=False)

    reranker: CrossEncoderReranker | None = None
    if mode in ("rrf_rerank", "prf_rrf_rerank"):
        reranker = CrossEncoderReranker(
            model_name=reranker_model,
            batch_size=batch_size,
            use_compile=use_compile,
        )

    for split in splits:
        out_path = retrieval_cache_path(split, mode)
        if out_path.exists() and not force:
            logger.info("Using cached retrieval: %s", out_path)
            continue

        records = load_claims(split)
        if mode == "bm25_claim":
            hits = index.retrieve_claim_only(records, top_k=keep_top_k)
        elif mode == "rrf":
            hits = index.retrieve_with_rrf(records, out_k=keep_top_k)
        elif mode == "prf_rrf":
            hits = index.retrieve_with_prf_rrf(records, out_k=keep_top_k)
        elif mode == "rrf_rerank":
            cands = index.retrieve_with_rrf(records, out_k=bm25_candidates)
            assert reranker is not None
            hits = reranker.rerank(records, cands, top_k=keep_top_k)
        elif mode == "prf_rrf_rerank":
            cands = index.retrieve_with_prf_rrf(records, out_k=bm25_candidates)
            assert reranker is not None
            hits = reranker.rerank(records, cands, top_k=keep_top_k)
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        empty_count = sum(1 for h in hits if not h)
        assert empty_count == 0, f"Found {empty_count} empty evidence rows in {split}"
        save_retrieved(out_path, records, hits)
