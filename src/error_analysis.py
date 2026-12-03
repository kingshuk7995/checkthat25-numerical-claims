"""Step 1 Dev Error Analysis: confusion matrix, taxonomy F1, and retrieval hit vs miss."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.config import LABELS, PATHS
from src.data import load_claims, normalize_label
from src.eval_retrieval import _tokens
from src.postprocess import taxonomy_error_analysis
from src.retrieval import load_retrieved, retrieval_cache_path


def run_error_analysis(
    pred_csv: Path,
    retrieval_mode: str = "rrf_rerank",
    out_json: Path | None = None,
) -> dict[str, Any]:
    val_recs = load_claims("val")
    with PATHS.val_claims.open("r", encoding="utf-8") as fh:
        val_raw = json.load(fh)
    evidences = load_retrieved(retrieval_cache_path("val", retrieval_mode))

    label_to_id = {lbl: idx for idx, lbl in enumerate(LABELS)}
    df = pd.read_csv(pred_csv).sort_values("index")
    y_true = np.array([r.label_id for r in val_recs], dtype=np.int64)
    y_pred = np.array([label_to_id[normalize_label(v)] for v in df["verdict"]], dtype=np.int64)

    # Retrieval hit@5 using the offline doc relevance criterion from eval_retrieval.py
    hit_mask = np.zeros(len(val_recs), dtype=bool)
    for i, (row, cands) in enumerate(zip(val_raw, evidences, strict=True)):
        doc_toks = _tokens(row.get("doc", ""))
        claim_toks = _tokens(row["claim"])
        novel_doc = doc_toks - claim_toks
        for cand in cands[:5]:
            ct = _tokens(cand["text"])
            ov = len(ct & doc_toks) / max(len(ct), 1)
            nov = len(ct & novel_doc) / max(len(ct - claim_toks), 1)
            if ov >= 0.35 and nov >= 0.20:
                hit_mask[i] = True
                break

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"count": 0, "macro_f1": 0.0}
        per = f1_score(y_true[mask], y_pred[mask], average=None, labels=[0, 1, 2], zero_division=0)
        return {
            "count": int(np.sum(mask)),
            "macro_f1": round(float(np.mean(per)), 4),
            "per_class_f1": {LABELS[j]: round(float(per[j]), 4) for j in range(3)},
        }

    report = {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2])), 4),
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        },
        "taxonomy": taxonomy_error_analysis(val_recs, y_true, y_pred),
        "retrieval_hit5": _slice_stats(hit_mask),
        "retrieval_miss5": _slice_stats(~hit_mask),
    }

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run dev error analysis.")
    ap.add_argument("--pred", default=str(PATHS.public_preds_dir / "dev_predictions.csv"))
    ap.add_argument("--retrieval-mode", default="rrf_rerank")
    ap.add_argument("--out-json", default=str(PATHS.artifacts_dir / "dev_error_analysis.json"))
    args = ap.parse_args()
    res = run_error_analysis(Path(args.pred), args.retrieval_mode, Path(args.out_json))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
