"""Fetch the CheckThat! 2025 Task 3 (QuanTemp) dataset from Google Drive.

Usage:
    uv run python scripts/fetch_data.py
    # or before uv sync:
    uv run --with gdown python scripts/fetch_data.py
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

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ENGLISH_DIR = DATA_DIR / "English"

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


def missing_files() -> list[str]:
    return [rel for rel in REQUIRED_FILES if not (ENGLISH_DIR / rel).exists()]


def extract_any_zips(base_dir: Path) -> None:
    """Extract any downloaded .zip archives in-place."""
    for zpath in list(base_dir.rglob("*.zip")):
        print(f"Extracting {zpath.relative_to(ROOT)} ...")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(zpath.parent)
        zpath.unlink()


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
        ENGLISH_DIR.mkdir(parents=True, exist_ok=True)
        for item in list(src_dir.iterdir()):
            dest = ENGLISH_DIR / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            shutil.move(str(item), str(dest))
        return


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Download CheckThat! 2025 Task 3 dataset from Google Drive."
    )
    ap.add_argument("--url", default=GDRIVE_FOLDER_URL, help="Google Drive folder URL.")
    ap.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    args = ap.parse_args()

    if not args.force and not missing_files():
        print(f"All required dataset files are already present in {ENGLISH_DIR}.")
        return

    try:
        import gdown
    except ImportError:
        print(
            "Error: `gdown` is not installed. Run `uv sync` or "
            "`uv run --with gdown python scripts/fetch_data.py`.",
            file=sys.stderr,
        )
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from Google Drive into {DATA_DIR} ...")
    downloaded = gdown.download_folder(
        url=args.url,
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


if __name__ == "__main__":
    main()
