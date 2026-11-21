"""Leakage-safe data loading for QuanTemp / CheckThat! 2025 Task 3."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.config import LABEL2ID, LABELS, PATHS

logger = logging.getLogger(__name__)

SplitName = Literal["train", "val", "test"]


def normalize_label(raw: str) -> str:
    """Normalize label strings across claim and evidence files."""
    cleaned = str(raw).strip()
    if cleaned.lower() in {"conflicting", "half true/false"}:
        return "Conflicting"
    cap = cleaned.capitalize()
    if cap not in LABELS:
        raise ValueError(f"Unexpected label value: {raw!r}")
    return cap


def normalize_taxonomy(raw: str | None) -> str:
    """Strip trailing whitespace from taxonomy_label (e.g. 'temporal   ')."""
    if not raw:
        return "unknown"
    return str(raw).strip().lower()


@dataclass(frozen=True)
class ClaimRecord:
    """Single claim record. Note: the `doc` field is intentionally NEVER loaded."""

    index: int
    claim: str
    label: str | None = None
    label_id: int | None = None
    taxonomy_label: str = "unknown"
    sub_questions: tuple[str, ...] = ()


def _load_decomposed_map(path: Path) -> dict[str, tuple[str, ...]]:
    """Load decomposed sub-questions keyed by exact claim string."""
    if not path.exists():
        logger.warning("Decomposed questions file not found: %s", path)
        return {}

    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    mapping: dict[str, tuple[str, ...]] = {}
    for row in raw:
        claim = row["claim"]
        entries = row.get("evidences") or row.get("questions") or []
        questions: list[str] = []
        seen: set[str] = set()
        for entry in entries:
            q = str(entry.get("questions", "")).strip()
            if q and q not in seen:
                questions.append(q)
                seen.add(q)
        mapping[claim] = tuple(questions)
    return mapping


def load_claims(split: SplitName) -> list[ClaimRecord]:
    """Load train, val, or test claims with sub-questions attached.

    Strictly ignores the `doc` field so fact-checker articles can never leak.
    """
    if split == "train":
        claims_path = PATHS.train_claims
        decomp_path = PATHS.train_decomposed
    elif split == "val":
        claims_path = PATHS.val_claims
        decomp_path = PATHS.val_decomposed
    elif split == "test":
        claims_path = PATHS.test_claims
        decomp_path = PATHS.test_decomposed
    else:
        raise ValueError(f"Unknown split: {split}")

    with claims_path.open("r", encoding="utf-8") as fh:
        raw_claims = json.load(fh)

    decomp_map = _load_decomposed_map(decomp_path)
    records: list[ClaimRecord] = []
    matched_decomp = 0

    for idx, row in enumerate(raw_claims):
        claim_text = str(row["claim"])
        lbl = normalize_label(row["label"]) if "label" in row and split != "test" else None
        lbl_id = LABEL2ID[lbl] if lbl is not None else None
        tax = normalize_taxonomy(row.get("taxonomy_label"))
        sub_qs = decomp_map.get(claim_text, ())
        if sub_qs:
            matched_decomp += 1

        records.append(
            ClaimRecord(
                index=idx,
                claim=claim_text,
                label=lbl,
                label_id=lbl_id,
                taxonomy_label=tax,
                sub_questions=sub_qs,
            )
        )

    logger.info(
        "Loaded %d %s claims (%d matched decomposed sub-questions).",
        len(records),
        split,
        matched_decomp,
    )
    return records


def load_corpus(corpus_path: Path | None = None) -> tuple[list[str], list[str]]:
    """Load final_english_corpus.json as aligned (doc_ids, texts) lists."""
    path = corpus_path or PATHS.corpus
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, str] = json.load(fh)

    doc_ids = list(raw.keys())
    texts = [str(raw[k]) for k in doc_ids]
    logger.info("Loaded corpus from %s (%d snippets).", path.name, len(doc_ids))
    return doc_ids, texts
