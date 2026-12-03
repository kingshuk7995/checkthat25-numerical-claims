"""Fetch the CheckThat! 2025 Task 3 (QuanTemp) dataset and optional cached artifacts from Google Drive.

Usage:
    uv run python scripts/fetch_data.py
    uv run python scripts/fetch_data.py --with-artifacts
    uv run python scripts/fetch_data.py --artifacts-only
    # or before uv sync:
    uv run --with gdown python scripts/fetch_data.py --with-artifacts
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

GDRIVE_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1j62-d7MkVf0_wxAzmRLxl3EchYYRkMn5?usp=sharing"
)
GDRIVE_ARTIFACTS_URL = (
    "https://drive.google.com/drive/folders/1su3jSp8DfzLEwW7h8RGW1tVZiDNbVJxj?usp=sharing"
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ENGLISH_DIR = DATA_DIR / "English"
ARTIFACTS_DIR = ROOT / "artifacts"

REQUIRED_FILES = [
    "train_claims_quantemp.json",
    "val_claims_quantemp.json",
    "test_set_english_claim.json",
    "english_test_gold_labels.json",
    "Evidence corpus/final_english_corpus.json",
    "decomposed_questions_with_mapped_bm25_evidence/train_claimdecomp_evidence_question_mapping.json",
    "decomposed_questions_with_mapped_bm25_evidence/val_claimdecomp_evidence_question_mapping.json",
    "decomposed_questions_with_mapped_bm25_evidence/test_english_final_claim_question_mapping.json",
]

REQUIRED_ARTIFACT_MARKERS = [
    "retrieval/train_rrf_rerank.jsonl",
    "retrieval/val_rrf_rerank.jsonl",
    "retrieval/test_rrf_rerank.jsonl",
    "preds/qwen3_4b_qlora_r16_rrf_rerank_k5_val_probs.npy",
]


def missing_files() -> list[str]:
    return [rel for rel in REQUIRED_FILES if not (ENGLISH_DIR / rel).exists()]


def missing_artifacts() -> list[str]:
    return [rel for rel in REQUIRED_ARTIFACT_MARKERS if not (ARTIFACTS_DIR / rel).exists()]


def extract_any_zips(base_dir: Path) -> None:
    """Extract any downloaded .zip archives in-place."""
    for zpath in list(base_dir.rglob("*.zip")):
        print(f"Extracting {zpath.relative_to(ROOT)} ...")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(zpath.parent)
        zpath.unlink()


def _move_children(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in list(src_dir.iterdir()):
        dest = dst_dir / item.name
        if dest.exists():
            if dest.is_dir():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        shutil.move(str(item), str(dest))


def normalize_layout() -> None:
    """Ensure downloaded files live under data/English/ regardless of Drive folder nesting."""
    if not missing_files():
        return

    # Case 1: Nested folder containing an 'English' directory somewhere under data/
    for candidate in DATA_DIR.rglob("train_claims_quantemp.json"):
        src_dir = candidate.parent
        if src_dir.resolve() == ENGLISH_DIR.resolve():
            return
        print(f"Moving dataset from {src_dir.relative_to(ROOT)} -> data/English/")
        _move_children(src_dir, ENGLISH_DIR)
        return


def normalize_artifacts_layout() -> None:
    """Ensure downloaded artifacts live directly under artifacts/ regardless of nesting."""
    if not missing_artifacts():
        return

    for marker in ("retrieval", "preds"):
        for candidate in ARTIFACTS_DIR.rglob(marker):
            if not candidate.is_dir():
                continue
            src_root = candidate.parent
            if src_root.resolve() == ARTIFACTS_DIR.resolve():
                return
            print(f"Moving artifacts from {src_root.relative_to(ROOT)} -> artifacts/")
            _move_children(src_root, ARTIFACTS_DIR)
            return


def _import_gdown():
    try:
        import gdown
    except ImportError:
        print(
            "Error: `gdown` is not installed. Run `uv sync` or "
            "`uv run --with gdown python scripts/fetch_data.py`.",
            file=sys.stderr,
        )
        sys.exit(1)
    return gdown


def fetch_dataset(url: str, force: bool) -> None:
    if not force and not missing_files():
        print(f"All required dataset files are already present in {ENGLISH_DIR}.")
        return

    gdown = _import_gdown()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from Google Drive into {DATA_DIR} ...")
    downloaded = gdown.download_folder(
        url=url,
        output=str(DATA_DIR),
        quiet=False,
        use_cookies=False,
    )
    if not downloaded:
        print(
            "Download returned no files. Check network access or Drive permissions.",
            file=sys.stderr,
        )
        sys.exit(1)

    extract_any_zips(DATA_DIR)
    normalize_layout()

    still_missing = missing_files()
    if still_missing:
        print("Warning: some expected files were not found under data/English/:", file=sys.stderr)
        for rel in still_missing:
            print(f"  - {rel}", file=sys.stderr)
        sys.exit(1)

    print(f"Dataset ready in {ENGLISH_DIR} ({len(REQUIRED_FILES)} core files verified).")


def fetch_artifacts(url: str, force: bool) -> None:
    if not force and not missing_artifacts():
        print(f"Cached artifacts are already present in {ARTIFACTS_DIR}.")
        return

    gdown = _import_gdown()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading cached artifacts from Google Drive into {ARTIFACTS_DIR} ...")
    downloaded = gdown.download_folder(
        url=url,
        output=str(ARTIFACTS_DIR),
        quiet=False,
        use_cookies=False,
    )
    if not downloaded:
        print(
            "Artifacts download returned no files. Check network access or Drive permissions.",
            file=sys.stderr,
        )
        sys.exit(1)

    extract_any_zips(ARTIFACTS_DIR)
    normalize_artifacts_layout()

    still_missing = missing_artifacts()
    if still_missing:
        print(
            "Note: some optional artifact markers were not found under artifacts/:", file=sys.stderr
        )
        for rel in still_missing:
            print(f"  - {rel}", file=sys.stderr)
    else:
        print(f"Cached artifacts ready in {ARTIFACTS_DIR}.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Download CheckThat! 2025 Task 3 dataset and optional cached artifacts from Google Drive."
    )
    ap.add_argument("--url", default=GDRIVE_FOLDER_URL, help="Google Drive dataset folder URL.")
    ap.add_argument(
        "--artifacts-url",
        default=GDRIVE_ARTIFACTS_URL,
        help="Google Drive cached artifacts folder URL.",
    )
    ap.add_argument(
        "--with-artifacts",
        action="store_true",
        help="Also download cached retrieval, NLI, and model probability artifacts into artifacts/.",
    )
    ap.add_argument(
        "--artifacts-only",
        action="store_true",
        help="Download only cached artifacts into artifacts/ (skip dataset download).",
    )
    ap.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    args = ap.parse_args()

    if not args.artifacts_only:
        fetch_dataset(args.url, args.force)
    if args.with_artifacts or args.artifacts_only:
        fetch_artifacts(args.artifacts_url, args.force)


if __name__ == "__main__":
    main()
