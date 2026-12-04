"""Fine-tuned cross-encoder fact verifier (RoBERTa / NLI encoders) for an 8GB RTX 5060.

Key hardware optimizations:
- Native bfloat16 autocast + TF32 matmuls (no GradScaler needed).
- Gradient checkpointing (use_reentrant=False) to fit max_length=512 inside 8GB VRAM.
- torch.compile(model, dynamic=True) with automatic eager fallback.
- Fused AdamW + pad_to_multiple_of=8 dynamic padding for Tensor Core throughput.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.config import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    PATHS,
    configure_torch_blackwell,
    maybe_compile_model,
    set_seed,
)
from src.data import ClaimRecord, load_claims
from src.numeric import format_computed_facts
from src.postprocess import save_predictions_csv
from src.retrieval import load_retrieved, retrieval_cache_path

logger = logging.getLogger(__name__)


def format_evidence_block(evidences: list[dict[str, Any]], top_k: int) -> str:
    """Format top-k retrieved snippets into a compact numbered evidence block."""
    parts = [
        f"[{idx + 1}] {ev['text'].strip()}"
        for idx, ev in enumerate(evidences[:top_k])
        if ev.get("text")
    ]
    return " | ".join(parts) if parts else "No relevant evidence found."


class FactCheckDataset(Dataset):
    """Tokenizes (claim, top-k evidence) pairs with claim-preserving truncation."""

    def __init__(
        self,
        records: list[ClaimRecord],
        evidences: list[list[dict[str, Any]]],
        tokenizer: Any,
        top_k: int = 5,
        max_length: int = 512,
        use_numeric_facts: bool = False,
    ) -> None:
        self.records = records
        self.evidences = evidences
        self.tokenizer = tokenizer
        self.top_k = top_k
        self.max_length = max_length
        self.use_numeric_facts = use_numeric_facts

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        ev_text = format_evidence_block(self.evidences[idx], self.top_k)
        facts = (
            format_computed_facts(rec.claim, self.evidences[idx], top_k=self.top_k)
            if self.use_numeric_facts
            else ""
        )
        second_text = f"{facts}\nEvidence: {ev_text}" if facts else f"Evidence: {ev_text}"
        enc = self.tokenizer(
            f"Claim: {rec.claim}",
            second_text,
            truncation="only_second",
            max_length=self.max_length,
            padding=False,
        )
        item: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"]
        if rec.label_id is not None:
            item["labels"] = rec.label_id
        return item


class TensorCoreCollator:
    """Dynamic padding to a multiple of 8 for optimal Blackwell Tensor Core utilization."""

    def __init__(self, tokenizer: Any, pad_to_multiple_of: int = 8) -> None:
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        labels = [f.pop("labels") for f in features] if "labels" in features[0] else None
        batch = self.tokenizer.pad(
            features,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        if labels is not None:
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


@dataclass
class VerifierConfig:
    model_name: str = "FacebookAI/roberta-base"
    retrieval_mode: str = "rrf_rerank"
    top_k: int = 5
    max_length: int = 512
    epochs: int = 4
    batch_size: int = 8  # ~3.5GB VRAM on RTX 5060 8GB (zero WDDM shared-RAM spilling)
    eval_batch_size: int = 32
    grad_accum_steps: int = 4  # Effective batch size = 32
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.05
    class_weight_power: float = 0.5  # Inverse sqrt class weighting for Macro-F1
    max_grad_norm: float = 1.0
    use_grad_checkpointing: bool = False
    use_compile: bool = True
    loss_type: str = "ce"  # "ce" | "logit_adjusted" | "label_smooth_only"
    logit_adj_tau: float = 1.0
    # Off by default: the ensemble members (roberta_base_rrf_rerank_k5,
    # roberta_large_mnli_rrf_rerank_k3 and their _full variants) were trained without the
    # computed "Facts:" prefix. Enable it only for the numeric-facts ablation.
    use_numeric_facts: bool = False
    seed: int = 42
    run_tag: str | None = None
    # Train on train + dev for a fixed number of epochs (no dev-based checkpoint selection).
    full_data: bool = False

    @property
    def tag(self) -> str:
        if self.run_tag:
            return self.run_tag
        short_name = self.model_name.split("/")[-1].lower().replace("-", "_")
        suffix = "_full" if self.full_data else ""
        return f"{short_name}_{self.retrieval_mode}_k{self.top_k}{suffix}"


def compute_nli_head_perm(orig_id2label: dict[int, str]) -> list[int] | None:
    """Compute permutation mapping NLI checkpoint rows -> [True, False, Conflicting]."""
    lower_map = {str(v).lower(): int(k) for k, v in orig_id2label.items()}
    if not {"entailment", "contradiction", "neutral"}.issubset(lower_map.keys()):
        return None
    return [
        lower_map["entailment"],  # -> 0: True
        lower_map["contradiction"],  # -> 1: False
        lower_map["neutral"],  # -> 2: Conflicting
    ]


def _align_nli_head_if_applicable(model: nn.Module, orig_id2label: dict[int, str]) -> None:
    """Align MNLI/FEVER classifier rows (entailment/neutral/contradiction) to True/False/Conflicting."""
    perm = compute_nli_head_perm(orig_id2label)
    if perm is None or perm == [0, 1, 2]:
        return

    classifier = getattr(model, "classifier", None)
    if classifier is None:
        return
    proj = getattr(classifier, "out_proj", classifier)
    if not hasattr(proj, "weight") or proj.weight.shape[0] != 3:
        return

    with torch.no_grad():
        idx = torch.tensor(perm, dtype=torch.long)
        proj.weight.copy_(proj.weight[idx].clone())
        if proj.bias is not None:
            proj.bias.copy_(proj.bias[idx].clone())
    logger.info("Aligned NLI head rows %s -> [True, False, Conflicting].", perm)


def _compute_class_weights(y_train: np.ndarray, power: float) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float64)
    weights = (counts.sum() / np.maximum(counts, 1.0)) ** power
    weights = weights / weights.mean()
    logger.info(
        "Class weights (power=%.2f): %s",
        power,
        {LABELS[i]: round(float(weights[i]), 3) for i in range(len(LABELS))},
    )
    return torch.tensor(weights, dtype=torch.float32)


@torch.inference_mode()
def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    """Run batched inference and return softmax probabilities (N, 3)."""
    model.eval()
    chunks: list[np.ndarray] = []
    for batch in tqdm(loader, desc="Inference", leave=False):
        batch.pop("labels", None)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=device.type == "cuda",
        ):
            logits = model(**batch).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        chunks.append(probs)
    return np.vstack(chunks)


def train_verifier(cfg: VerifierConfig) -> dict[str, Any]:
    """Train and evaluate the verifier, saving best weights and probabilities."""
    set_seed(cfg.seed)
    PATHS.ensure_dirs()
    device, dtype = configure_torch_blackwell()

    train_recs = load_claims("train")
    val_recs = load_claims("val")
    test_recs = load_claims("test")

    tr_ev = load_retrieved(retrieval_cache_path("train", cfg.retrieval_mode))
    va_ev = load_retrieved(retrieval_cache_path("val", cfg.retrieval_mode))
    te_ev = load_retrieved(retrieval_cache_path("test", cfg.retrieval_mode))

    if cfg.full_data:
        train_recs = train_recs + val_recs
        tr_ev = tr_ev + va_ev
        logger.info(
            "Full-data mode: training on train + dev (%d claims) for a fixed %d epochs; "
            "dev is no longer held out, so no dev scores are reported.",
            len(train_recs),
            cfg.epochs,
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    collator = TensorCoreCollator(tokenizer, pad_to_multiple_of=8)

    tr_ds = FactCheckDataset(
        train_recs, tr_ev, tokenizer, cfg.top_k, cfg.max_length, cfg.use_numeric_facts
    )
    va_ds = FactCheckDataset(
        val_recs, va_ev, tokenizer, cfg.top_k, cfg.max_length, cfg.use_numeric_facts
    )
    te_ds = FactCheckDataset(
        test_recs, te_ev, tokenizer, cfg.top_k, cfg.max_length, cfg.use_numeric_facts
    )

    pin = device.type == "cuda"
    tr_loader = DataLoader(
        tr_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=2 if pin else 0,
        pin_memory=pin,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2 if pin else 0,
        pin_memory=pin,
    )
    te_loader = DataLoader(
        te_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2 if pin else 0,
        pin_memory=pin,
    )

    hf_cfg = AutoConfig.from_pretrained(cfg.model_name)
    orig_id2label = dict(getattr(hf_cfg, "id2label", {}) or {})
    hf_cfg.num_labels = len(LABELS)
    hf_cfg.label2id = LABEL2ID
    hf_cfg.id2label = ID2LABEL

    base_model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        config=hf_cfg,
        ignore_mismatched_sizes=True,
    )
    _align_nli_head_if_applicable(base_model, orig_id2label)

    if cfg.use_grad_checkpointing:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    base_model.to(device)

    # Skip torch.compile by default for DeBERTa (disentangled attention + bf16 stability)
    compile_enabled = (
        cfg.use_compile and device.type == "cuda" and "deberta" not in cfg.model_name.lower()
    )
    model = maybe_compile_model(
        base_model,
        enabled=compile_enabled,
        mode="default",
        dynamic=True,
    )

    y_train = np.array([r.label_id for r in train_recs], dtype=np.int64)
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)

    if cfg.loss_type == "logit_adjusted":
        counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float64)
        log_prior = torch.tensor(
            np.log(np.maximum(counts, 1.0) / counts.sum()), dtype=torch.float32, device=device
        )
        base_ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

        def criterion(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            return base_ce(logits + cfg.logit_adj_tau * log_prior, labels)

        logger.info(
            "Using logit-adjusted loss (tau=%.2f, ls=%.2f)", cfg.logit_adj_tau, cfg.label_smoothing
        )
    elif cfg.loss_type == "label_smooth_only":
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        logger.info("Using unweighted label-smoothing CE (ls=%.2f)", cfg.label_smoothing)
    else:
        class_weights = _compute_class_weights(y_train, cfg.class_weight_power).to(device)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=cfg.label_smoothing,
        )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    param_groups = [
        {
            "params": [
                p
                for n, p in base_model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [
                p
                for n, p in base_model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.lr,
        fused=(device.type == "cuda"),
    )

    steps_per_epoch = math.ceil(len(tr_loader) / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    ckpt_dir = PATHS.checkpoints_dir / cfg.tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_val_probs: np.ndarray | None = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        pbar = tqdm(tr_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            labels = batch.pop("labels").to(device, non_blocking=True)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            with torch.amp.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=device.type == "cuda",
            ):
                logits = model(**batch).logits
                loss = criterion(logits.float(), labels) / cfg.grad_accum_steps

            loss.backward()
            running_loss += float(loss.item()) * cfg.grad_accum_steps

            if step % cfg.grad_accum_steps == 0 or step == len(tr_loader):
                nn.utils.clip_grad_norm_(base_model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(len(tr_loader), 1)
        if cfg.full_data:
            logger.info("Epoch %d/%d | train_loss=%.4f", epoch, cfg.epochs, avg_loss)
            continue

        val_probs = predict_probs(model, va_loader, device, dtype)
        val_preds = val_probs.argmax(axis=1)
        val_f1 = float(f1_score(y_val, val_preds, average="macro"))
        per_class = f1_score(y_val, val_preds, average=None, labels=[0, 1, 2])
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | dev_macro_f1=%.4f (True=%.4f, False=%.4f, Conflicting=%.4f)",
            epoch,
            cfg.epochs,
            avg_loss,
            val_f1,
            per_class[0],
            per_class[1],
            per_class[2],
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_val_probs = val_probs
            base_model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            logger.info("Saved new best checkpoint to %s (dev_macro_f1=%.4f)", ckpt_dir, best_f1)

    if cfg.full_data:
        base_model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        logger.info("Saved final full-data checkpoint to %s", ckpt_dir)
        test_probs = predict_probs(model, te_loader, device, dtype)
        np.save(PATHS.preds_dir / f"{cfg.tag}_test_probs.npy", test_probs)
        return {"name": cfg.tag, "checkpoint": str(ckpt_dir), "full_data": True}

    # Reload best weights for test probability generation
    best_model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
    best_model.to(device)
    best_compiled = maybe_compile_model(
        best_model,
        enabled=cfg.use_compile and device.type == "cuda",
        mode="default",
        dynamic=True,
    )
    test_probs = predict_probs(best_compiled, te_loader, device, dtype)

    assert best_val_probs is not None
    np.save(PATHS.preds_dir / f"{cfg.tag}_val_probs.npy", best_val_probs)
    np.save(PATHS.preds_dir / f"{cfg.tag}_test_probs.npy", test_probs)
    save_predictions_csv(
        PATHS.public_preds_dir / f"dev_{cfg.tag}.csv",
        val_recs,
        [ID2LABEL[int(i)] for i in best_val_probs.argmax(axis=1)],
    )

    return {
        "name": cfg.tag,
        "best_dev_macro_f1": best_f1,
        "checkpoint": str(ckpt_dir),
    }
