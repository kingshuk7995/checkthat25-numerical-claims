"""4-bit NF4 QLoRA fine-tuning for Qwen2.5 (3B/7B) and Qwen3 on CheckThat! Task 3.

Trains LoRA adapters across all attention + MLP projections while keeping the base LLM
quantized in 4-bit NF4, optimizing class-weighted Cross-Entropy
directly over the [True, False, Conflicting] verdict token logits.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from src.config import ID2LABEL, LABELS, PATHS, configure_torch_blackwell, set_seed
from src.data import load_claims
from src.postprocess import save_predictions_csv, taxonomy_error_analysis
from src.retrieval import load_retrieved, retrieval_cache_path
from src.train_soft_prompt import (
    LeftPadCollator,
    SoftPromptDataset,
    _compute_class_weights,
    _label_token_ids,
    predict_probs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class QLoRAConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    retrieval_mode: str = "rrf_rerank"
    top_k: int = 3
    max_length: int = 448
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    epochs: int = 3
    batch_size: int = 4
    eval_batch_size: int = 8
    grad_accum_steps: int = 8
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    label_smoothing: float = 0.05
    class_weight_power: float = 0.5
    seed: int = 42
    # Train on train + dev for a fixed number of epochs (no dev-based checkpoint selection).
    full_data: bool = False
    # Short training check: no checkpoint, evaluation, or prediction export.
    smoke_steps: int = 0

    @property
    def tag(self) -> str:
        short = self.model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")
        suffix = "_full" if self.full_data else ""
        return f"{short}_qlora_r{self.lora_r}_{self.retrieval_mode}_k{self.top_k}{suffix}"


def train_qlora(cfg: QLoRAConfig) -> dict[str, Any]:
    if cfg.smoke_steps < 0:
        raise ValueError("smoke_steps must be nonnegative")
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
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    label_ids = _label_token_ids(tokenizer)

    collator = LeftPadCollator(tokenizer.pad_token_id)
    tr_loader = DataLoader(
        SoftPromptDataset(train_recs, tr_ev, tokenizer, cfg.top_k, cfg.max_length),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    va_loader = DataLoader(
        SoftPromptDataset(val_recs, va_ev, tokenizer, cfg.top_k, cfg.max_length),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    te_loader = DataLoader(
        SoftPromptDataset(test_recs, te_ev, tokenizer, cfg.top_k, cfg.max_length),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    logger.info("Loading %s in 4-bit NF4 for QLoRA (compute=%s)...", cfg.model_name, dtype)
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        device_map={"": 0} if device.type == "cuda" else None,
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    y_train = np.array([r.label_id for r in train_recs], dtype=np.int64)
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)
    criterion = nn.CrossEntropyLoss(
        weight=_compute_class_weights(y_train, cfg.class_weight_power).to(device),
        label_smoothing=cfg.label_smoothing,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    # T4 uses fp16 rather than bf16 and needs gradient scaling.
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and dtype == torch.float16)
    )
    steps_per_epoch = math.ceil(len(tr_loader) / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * cfg.warmup_ratio),
        num_training_steps=total_steps,
    )

    ckpt_dir = PATHS.checkpoints_dir / cfg.tag
    if not cfg.smoke_steps:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_val_probs: np.ndarray | None = None
    optimizer_steps = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(
            tqdm(tr_loader, desc=f"QLoRA Epoch {epoch}/{cfg.epochs}", leave=False),
            start=1,
        ):
            labels = batch.pop("labels").to(device, non_blocking=True)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            with torch.amp.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=device.type == "cuda",
            ):
                logits = model(**batch, use_cache=False).logits[:, -1, label_ids]
                loss = criterion(logits.float(), labels) / cfg.grad_accum_steps

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite QLoRA training loss")
            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * cfg.grad_accum_steps

            if step % cfg.grad_accum_steps == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable_params, 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                    optimizer_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if cfg.smoke_steps and optimizer_steps >= cfg.smoke_steps:
                    peak_gb = (
                        torch.cuda.max_memory_allocated() / 1024**3
                        if device.type == "cuda"
                        else 0.0
                    )
                    logger.info(
                        "Smoke check passed: %d optimizer steps; peak allocated VRAM %.2f GiB",
                        optimizer_steps,
                        peak_gb,
                    )
                    return {
                        "name": cfg.tag,
                        "smoke_steps": optimizer_steps,
                        "peak_vram_gib": peak_gb,
                    }

        if cfg.smoke_steps:
            continue

        avg_loss = running_loss / max(len(tr_loader), 1)
        if cfg.full_data:
            logger.info("Epoch %d/%d | train_loss=%.4f", epoch, cfg.epochs, avg_loss)
            continue

        val_probs = predict_probs(model, va_loader, label_ids, device, dtype)
        val_preds = val_probs.argmax(axis=1)
        val_f1 = float(f1_score(y_val, val_preds, average="macro"))
        per = f1_score(y_val, val_preds, average=None, labels=[0, 1, 2])
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | dev_macro_f1=%.4f (True=%.4f, False=%.4f, Conflicting=%.4f)",
            epoch,
            cfg.epochs,
            avg_loss,
            val_f1,
            per[0],
            per[1],
            per[2],
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_val_probs = val_probs
            model.save_pretrained(ckpt_dir)
            logger.info("Saved new best QLoRA adapter to %s (dev_macro_f1=%.4f)", ckpt_dir, best_f1)

    if cfg.smoke_steps:
        raise RuntimeError("Training ended before the requested smoke steps completed")

    if cfg.full_data:
        model.save_pretrained(ckpt_dir)
        logger.info("Saved final full-data QLoRA adapter to %s", ckpt_dir)
        test_probs = predict_probs(model, te_loader, label_ids, device, dtype)
        np.save(PATHS.preds_dir / f"{cfg.tag}_test_probs.npy", test_probs)
        return {"name": cfg.tag, "full_data": True}

    assert best_val_probs is not None
    # Reload best LoRA weights for test inference
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    best_adapter = ckpt_dir / "adapter_model.safetensors"
    if best_adapter.exists():
        set_peft_model_state_dict(model, load_file(str(best_adapter)))

    test_probs = predict_probs(model, te_loader, label_ids, device, dtype)
    np.save(PATHS.preds_dir / f"{cfg.tag}_val_probs.npy", best_val_probs)
    np.save(PATHS.preds_dir / f"{cfg.tag}_test_probs.npy", test_probs)

    best_preds = best_val_probs.argmax(axis=1)
    save_predictions_csv(
        PATHS.public_preds_dir / f"dev_{cfg.tag}.csv",
        val_recs,
        [ID2LABEL[int(i)] for i in best_preds],
    )
    print(
        classification_report(
            [ID2LABEL[int(i)] for i in y_val],
            [ID2LABEL[int(i)] for i in best_preds],
            labels=LABELS,
            digits=4,
            zero_division=0,
        )
    )
    print("Taxonomy breakdown:", taxonomy_error_analysis(val_recs, y_val, best_preds))
    return {"name": cfg.tag, "best_dev_macro_f1": best_f1}


def main() -> None:
    ap = argparse.ArgumentParser(description="4-bit QLoRA verifier for CheckThat! Task 3.")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--retrieval-mode", default="rrf_rerank")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=448)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="Exit after this many optimizer steps without saving outputs (0 = normal training).",
    )
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--full-data",
        action="store_true",
        help="Train on train + dev for a fixed --epochs (no dev checkpoint selection).",
    )
    args = ap.parse_args()

    cfg = QLoRAConfig(
        model_name=args.model,
        retrieval_mode=args.retrieval_mode,
        top_k=args.top_k,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_dropout=args.lora_dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum_steps=args.grad_accum,
        smoke_steps=args.smoke_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        full_data=args.full_data,
    )
    train_qlora(cfg)


if __name__ == "__main__":
    main()
