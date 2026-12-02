"""Numerical, temporal, lexical, and IR feature engineering for fact verification."""

from __future__ import annotations

import itertools
import re
from typing import Any

import numpy as np

from src.data import ClaimRecord
from src.numeric import extract_numeric_features

_NUM_UNIT_RE = re.compile(
    r"(?<!\w)(\d[\d,]*(?:\.\d+)?)\s*(%|percent|crore|crores|lakh|lakhs|thousand|million|billion|trillion)?\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20[0-3]\d)\b")
_WORD_RE = re.compile(r"\b[a-z0-9]+\b")

_UNIT_SCALE: dict[str, float] = {
    "": 1.0,
    "%": 1.0,
    "percent": 1.0,
    "thousand": 1e3,
    "lakh": 1e5,
    "lakhs": 1e5,
    "million": 1e6,
    "crore": 1e7,
    "crores": 1e7,
    "billion": 1e9,
    "trillion": 1e12,
}

_REFUTE_CUES = (
    "false",
    "fake",
    "hoax",
    "not true",
    "incorrect",
    "debunk",
    "wrong",
    "fabricated",
    "no evidence",
    "didn't",
    "did not",
    "never",
    "myth",
    "untrue",
    "baseless",
    "pants on fire",
)
_CONFLICT_CUES = (
    "misleading",
    "partly",
    "half true",
    "mixture",
    "mixed",
    "missing context",
    "out of context",
    "exaggerated",
    "however",
    "partially",
    "needs context",
    "mostly false",
    "mostly true",
)
_SUPPORT_CUES = (
    "confirmed",
    "accurate",
    "verified",
    "correct",
    "indeed",
    "according to",
    "official data",
    "true that",
    "statistics show",
)
_COMPARISON_CUES = (
    "more than",
    "less than",
    "at least",
    "higher",
    "lower",
    "double",
    "triple",
    "half",
    "increase",
    "decrease",
    "most",
    "least",
    "over",
    "under",
)


def extract_numbers(text: str) -> list[float]:
    """Extract numeric quantities scaled by common multipliers (million, crore, etc.)."""
    nums: list[float] = []
    for raw_num, unit in _NUM_UNIT_RE.findall(text):
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        scale = _UNIT_SCALE.get((unit or "").lower(), 1.0)
        nums.append(val * scale)
    return nums


def extract_years(text: str) -> set[int]:
    return {int(y) for y in _YEAR_RE.findall(text)}


def _word_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _bigrams(text: str) -> set[tuple[str, str]]:
    toks = _WORD_RE.findall(text.lower())
    return set(itertools.pairwise(toks)) if len(toks) > 1 else set()


def _cue_count(text_lower: str, cues: tuple[str, ...]) -> int:
    return sum(text_lower.count(c) for c in cues)


def build_feature_matrix(
    records: list[ClaimRecord],
    evidences: list[list[dict[str, Any]]],
    top_k: int = 5,
) -> np.ndarray:
    """Compute a dense numerical + IR + lexical feature matrix (N, F)."""
    rows: list[list[float]] = []

    for rec, ev_list in zip(records, evidences, strict=False):
        top_evs = ev_list[:top_k]
        claim_l = rec.claim.lower()
        claim_words = _word_set(claim_l)
        claim_bi = _bigrams(claim_l)
        claim_nums = extract_numbers(claim_l)
        claim_years = extract_years(claim_l)

        ev_texts = [e["text"] for e in top_evs]
        joined_ev = " ".join(ev_texts)
        joined_l = joined_ev.lower()
        top1_l = ev_texts[0].lower() if ev_texts else ""

        ev_words = _word_set(joined_l)
        top1_words = _word_set(top1_l)
        ev_bi = _bigrams(joined_l)
        ev_nums = extract_numbers(joined_l)
        ev_years = extract_years(joined_l)

        # Lexical overlap
        c_wlen = max(len(claim_words), 1)
        unigram_recall = len(claim_words & ev_words) / c_wlen
        top1_unigram_recall = len(claim_words & top1_words) / c_wlen
        jaccard = len(claim_words & ev_words) / max(len(claim_words | ev_words), 1)
        bigram_recall = len(claim_bi & ev_bi) / max(len(claim_bi), 1)

        # Numerical alignment
        exact_num_matches = 0
        close_num_matches = 0
        for cn in claim_nums:
            if any(abs(cn - en) <= 1e-6 * max(1.0, abs(cn)) for en in ev_nums):
                exact_num_matches += 1
            if any(abs(cn - en) <= 0.10 * max(1.0, abs(cn)) for en in ev_nums):
                close_num_matches += 1

        n_claim_nums = len(claim_nums)
        exact_num_ratio = exact_num_matches / max(n_claim_nums, 1)
        close_num_ratio = close_num_matches / max(n_claim_nums, 1)
        has_num_mismatch = float(n_claim_nums > 0 and len(ev_nums) > 0 and exact_num_matches == 0)

        # Temporal alignment
        year_overlap = len(claim_years & ev_years)
        year_recall = year_overlap / max(len(claim_years), 1)
        year_mismatch = float(bool(claim_years) and bool(ev_years) and year_overlap == 0)

        # IR retrieval scores
        bm25_scores = [float(e.get("bm25_score", 0.0)) for e in top_evs] or [0.0]
        rrf_scores = [float(e.get("rrf_score", 0.0)) for e in top_evs] or [0.0]
        rerank_scores = [float(e.get("rerank_score", 0.0)) for e in top_evs] or [0.0]

        bm25_top1 = bm25_scores[0]
        bm25_mean = float(np.mean(bm25_scores))
        bm25_gap = bm25_scores[0] - (bm25_scores[1] if len(bm25_scores) > 1 else 0.0)

        rrf_top1 = rrf_scores[0]
        rrf_mean = float(np.mean(rrf_scores))

        rerank_top1 = rerank_scores[0]
        rerank_mean = float(np.mean(rerank_scores))
        rerank_std = float(np.std(rerank_scores))
        rerank_gap = rerank_scores[0] - (rerank_scores[1] if len(rerank_scores) > 1 else 0.0)

        # Verdict cue counts in top-1 and top-k evidence
        refute_top1 = _cue_count(top1_l, _REFUTE_CUES)
        refute_all = _cue_count(joined_l, _REFUTE_CUES)
        conflict_top1 = _cue_count(top1_l, _CONFLICT_CUES)
        conflict_all = _cue_count(joined_l, _CONFLICT_CUES)
        support_top1 = _cue_count(top1_l, _SUPPORT_CUES)
        support_all = _cue_count(joined_l, _SUPPORT_CUES)

        # Claim surface indicators
        claim_len = float(len(rec.claim))
        claim_word_cnt = float(len(claim_words))
        has_percent = float("%" in claim_l or "percent" in claim_l)
        has_currency = float(
            any(sym in claim_l for sym in ("$", "£", "€", "₹", "rupee", "dollar", "crore", "lakh"))
        )
        has_comparison = float(any(c in claim_l for c in _COMPARISON_CUES))
        num_subqs = float(len(rec.sub_questions))

        rows.append(
            [
                unigram_recall,
                top1_unigram_recall,
                jaccard,
                bigram_recall,
                float(n_claim_nums),
                float(len(ev_nums)),
                exact_num_ratio,
                close_num_ratio,
                has_num_mismatch,
                float(len(claim_years)),
                year_recall,
                year_mismatch,
                bm25_top1,
                bm25_mean,
                bm25_gap,
                rrf_top1,
                rrf_mean,
                rerank_top1,
                rerank_mean,
                rerank_std,
                rerank_gap,
                float(refute_top1),
                float(refute_all),
                float(conflict_top1),
                float(conflict_all),
                float(support_top1),
                float(support_all),
                claim_len,
                claim_word_cnt,
                has_percent,
                has_currency,
                has_comparison,
                num_subqs,
                *extract_numeric_features(rec.claim, ev_list, top_k=top_k),
            ]
        )

    return np.asarray(rows, dtype=np.float32)
