"""Central configuration and hardware helpers (tuned for RTX 5060 8GB Blackwell)."""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Canonical label ordering matching evaluate_t3.py
LABELS: list[str] = ["True", "False", "Conflicting"]
LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(LABELS)}


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = root / "data" / "English"
    artifacts_dir: Path = root / "artifacts"
    retrieval_dir: Path = artifacts_dir / "retrieval"
    index_dir: Path = artifacts_dir / "bm25_index"
    preds_dir: Path = artifacts_dir / "preds"
    checkpoints_dir: Path = root / "checkpoints"
    public_preds_dir: Path = root / "predictions"

    @property
    def train_claims(self) -> Path:
        return self.data_dir / "train_claims_quantemp.json"

    @property
    def val_claims(self) -> Path:
        return self.data_dir / "val_claims_quantemp.json"

    @property
    def test_claims(self) -> Path:
        return self.data_dir / "test_set_english_claim.json"

    @property
    def test_gold(self) -> Path:
        return self.data_dir / "english_test_gold_labels.json"

    @property
    def corpus(self) -> Path:
        return self.data_dir / "Evidence corpus" / "final_english_corpus.json"

    @property
    def train_decomposed(self) -> Path:
        return (
            self.data_dir
            / "decomposed_questions_with_mapped_bm25_evidence"
            / "train_claimdecomp_evidence_question_mapping.json"
        )

    @property
    def val_decomposed(self) -> Path:
        return (
            self.data_dir
            / "decomposed_questions_with_mapped_bm25_evidence"
            / "val_claimdecomp_evidence_question_mapping.json"
        )

    @property
    def test_decomposed(self) -> Path:
        return (
            self.data_dir
            / "decomposed_questions_with_mapped_bm25_evidence"
            / "test_english_final_claim_question_mapping.json"
        )

    def ensure_dirs(self) -> None:
        for d in (
            self.artifacts_dir,
            self.retrieval_dir,
            self.index_dir,
            self.preds_dir,
            self.checkpoints_dir,
            self.public_preds_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


PATHS = ProjectPaths()


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def configure_torch_blackwell() -> tuple[Any, Any]:
    """Configure PyTorch for RTX 5060 8GB (Blackwell sm_120) with bf16 + TF32.

    Returns:
        (device, autocast_dtype)
    """
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        props = torch.cuda.get_device_properties(0)
        logger.info(
            "Using CUDA device: %s (%.1f GB VRAM, compute %d.%d, dtype=%s)",
            props.name,
            props.total_memory / (1024**3),
            props.major,
            props.minor,
            dtype,
        )
        return device, dtype

    logger.info("CUDA not available; falling back to CPU (float32).")
    return torch.device("cpu"), torch.float32


def maybe_compile_model(
    model: Any,
    *,
    enabled: bool = True,
    mode: str = "default",
    dynamic: bool = True,
) -> Any:
    """Compile a PyTorch module with torch.compile, gracefully falling back if unavailable."""
    if not enabled:
        return model

    import importlib.util

    import torch

    if not hasattr(torch, "compile"):
        logger.warning("torch.compile is not available in this PyTorch build; skipping.")
        return model

    try:
        import torch._dynamo as dynamo

        dynamo.config.suppress_errors = True
    except Exception:
        pass

    has_triton = importlib.util.find_spec("triton") is not None
    backend = "inductor" if has_triton else "aot_eager"

    try:
        if backend == "inductor":
            compiled = torch.compile(model, backend=backend, mode=mode, dynamic=dynamic)
        else:
            compiled = torch.compile(model, backend=backend, dynamic=dynamic)
        logger.info("Enabled torch.compile (backend=%s, dynamic=%s).", backend, dynamic)
        return compiled
    except Exception as exc:
        logger.warning("torch.compile failed (%s); continuing in eager mode.", exc)
        return model
