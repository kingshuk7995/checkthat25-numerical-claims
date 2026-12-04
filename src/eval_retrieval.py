"""Offline retrieval diagnostics on the dev set.

Uses `doc` from `val_claims_quantemp.json` strictly offline as a relevance oracle
(never passed to any retrieval or verification model) to measure MRR@1, MRR@5, Hit@5,
Hit@10, and exact claim-number recall.

Every retrieval cache stores only the final top 10 passages of its mode. The orderings
below therefore re-rank *that cached list*:

* For ``--retrieval-mode rrf`` the list is the Stage-1 output (RRF top 10), so
  ``stage1b_rrf`` is the true Stage-1 ranking.
* For ``rrf_rerank`` / ``dense_rrf_rerank`` the list is the reranker's top 10 (chosen from
  30 RRF candidates), so ``stage2_bge_reranker`` is the true Stage-2 ranking, while
  ``stage1a_bm25`` / ``stage1b_rrf`` only re-order the reranker-selected passages. They are
  within-set diagnostics, not Stage-1 results.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.config import PATHS
from src.features import extract_numbers
from src.retrieval import load_retrieved, retrieval_cache_path

_WORD_RE = re.compile(r"[a-z0-9]{3,}")


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(str(text).lower()))


def is_relevant(
    passage: str, doc_toks: set[str], claim_toks: set[str], novel_doc: set[str]
) -> bool:
    """Proxy relevance: the passage overlaps the claim's fact-check article (``doc``).

    At least 35% of the passage tokens appear in the article, and at least 20% of its
    non-claim tokens are article tokens that are not in the claim (so a passage that merely
    repeats the claim does not count).
    """
    ct = _tokens(passage)
    ov = len(ct & doc_toks) / max(len(ct), 1)
    nov = len(ct & novel_doc) / max(len(ct - claim_toks), 1)
    return ov >= 0.35 and nov >= 0.20


def evaluate_ranking(
    val_raw: list[dict[str, Any]],
    evidences: list[list[dict[str, Any]]],
    order_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
) -> dict[str, float]:
    """Compute MRR@1, MRR@5, Hit@5, Hit@10, doc overlap, and exact claim-number recall."""
    mrr1: list[float] = []
    mrr5: list[float] = []
    hit5: list[float] = []
    hit10: list[float] = []
    doc_ov1: list[float] = []
    num_rec1: list[float] = []
    num_rec5: list[float] = []

    for row, cand_list in zip(val_raw, evidences, strict=True):
        ranked = order_fn(cand_list)
        doc_toks = _tokens(row.get("doc", ""))
        claim_toks = _tokens(row["claim"])
        novel_doc = doc_toks - claim_toks

        rels = [int(is_relevant(c["text"], doc_toks, claim_toks, novel_doc)) for c in ranked[:10]]

        top1_toks = _tokens(ranked[0]["text"])
        doc_ov1.append(len(top1_toks & doc_toks) / max(len(top1_toks), 1))
        mrr1.append(1.0 if rels[0] else 0.0)

        rr5 = 0.0
        for rank, rel in enumerate(rels[:5], start=1):
            if rel:
                rr5 = 1.0 / rank
                break
        mrr5.append(rr5)
        hit5.append(1.0 if any(rels[:5]) else 0.0)
        hit10.append(1.0 if any(rels[:10]) else 0.0)

        c_nums = extract_numbers(row["claim"])
        if c_nums:
            n1 = extract_numbers(ranked[0]["text"])
            n5 = extract_numbers(" ".join(c["text"] for c in ranked[:5]))
            num_rec1.append(
                sum(
                    1 for cn in c_nums if any(abs(cn - en) <= 1e-6 * max(1.0, abs(cn)) for en in n1)
                )
                / len(c_nums)
            )
            num_rec5.append(
                sum(
                    1 for cn in c_nums if any(abs(cn - en) <= 1e-6 * max(1.0, abs(cn)) for en in n5)
                )
                / len(c_nums)
            )

    return {
        "mrr@1": round(float(np.mean(mrr1)), 4),
        "mrr@5": round(float(np.mean(mrr5)), 4),
        "hit@5": round(float(np.mean(hit5)), 4),
        "hit@10": round(float(np.mean(hit10)), 4),
        "top1_doc_overlap": round(float(np.mean(doc_ov1)), 4),
        "num_recall@1": round(float(np.mean(num_rec1)), 4),
        "num_recall@5": round(float(np.mean(num_rec5)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline retrieval diagnostics on dev.")
    ap.add_argument("--retrieval-mode", default="rrf_rerank")
    ap.add_argument(
        "--out-json",
        default=None,
        help="Output JSON (default: artifacts/retrieval_eval_dev_<mode>.json).",
    )
    args = ap.parse_args()

    with PATHS.val_claims.open("r", encoding="utf-8") as fh:
        val_raw = json.load(fh)
    evidences = load_retrieved(retrieval_cache_path("val", args.retrieval_mode))

    stages: dict[str, Callable[[list[dict[str, Any]]], list[dict[str, Any]]]] = {
        "stage1a_bm25": lambda cs: sorted(cs, key=lambda x: x["bm25_score"], reverse=True),
        "stage1b_rrf": lambda cs: sorted(cs, key=lambda x: x["rrf_score"], reverse=True),
    }
    if evidences and evidences[0] and "prf_score" in evidences[0][0]:
        stages["stage1c_rm3_prf"] = lambda cs: sorted(
            cs, key=lambda x: x.get("prf_score", 0.0), reverse=True
        )
    if evidences and evidences[0] and "rerank_score" in evidences[0][0]:
        stages["stage2_bge_reranker"] = lambda cs: sorted(
            cs, key=lambda x: x.get("rerank_score", 0.0), reverse=True
        )

    results: dict[str, dict[str, float]] = {}
    for name, fn in stages.items():
        metrics = evaluate_ranking(val_raw, evidences, fn)
        results[name] = metrics
        print(
            f"{name:22s} | MRR@1={metrics['mrr@1']:.4f} | MRR@5={metrics['mrr@5']:.4f} | "
            f"Hit@5={metrics['hit@5']:.4f} | Hit@10={metrics['hit@10']:.4f} | "
            f"NumRec@1={metrics['num_recall@1']:.4f} | NumRec@5={metrics['num_recall@5']:.4f}"
        )

    if args.out_json is None:
        args.out_json = str(PATHS.artifacts_dir / f"retrieval_eval_dev_{args.retrieval_mode}.json")
    # Relative paths are resolved against the project root; absolute paths are used as given.
    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = PATHS.root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
