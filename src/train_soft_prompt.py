"""Soft-Prompting (Prompt Tuning) on 4-bit Qwen2.5-3B-Instruct for numerical fact-checking.

Freezes the entire 3B LLM in 4-bit NF4 (~2.2 GB VRAM) and learns continuous virtual
prompt embeddings (peft.PromptTuningConfig) optimized directly with class-weighted
Cross-Entropy over the [True, False, Conflicting] verdict token logits.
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
from peft import PromptTuningConfig, PromptTuningInit, TaskType, get_peft_model
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from src.config import ID2LABEL, LABELS, PATHS, configure_torch_blackwell, set_seed
from src.data import ClaimRecord, load_claims
from src.numeric import format_computed_facts
from src.postprocess import save_predictions_csv, taxonomy_error_analysis
from src.retrieval import load_retrieved, retrieval_cache_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

INIT_PROMPT_TEXT = (
    "Verify the numerical claim against the web evidence snippets and classify it as "
    "True, False, or Conflicting:"
)


def _format_user_input(
    claim: str,
    evidences: list[dict[str, Any]],
    top_k: int,
    use_numeric_facts: bool = False,
) -> str:
    # Facts prefix is off: the saved Qwen soft-prompt and QLoRA runs (including the ensemble
    # members) were trained on the plain "Claim / Evidence / Verdict" prompt.
    ev_lines = "\n".join(
        f"[{i + 1}] {e['text'].strip()[:280]}" for i, e in enumerate(evidences[:top_k])
    )
    facts = format_computed_facts(claim, evidences, top_k=top_k) if use_numeric_facts else ""
    if facts:
        return f"Claim: {claim}\n{facts}\nEvidence:\n{ev_lines}\nVerdict:"
    return f"Claim: {claim}\nEvidence:\n{ev_lines}\nVerdict:"


class SoftPromptDataset(Dataset):
    """Tokenizes (claim, top-k evidence) inputs for causal LM verdict-token classification."""

    def __init__(
        self,
        records: list[ClaimRecord],
        evidences: list[list[dict[str, Any]]],
        tokenizer: Any,
        top_k: int = 3,
        max_length: int = 448,
    ) -> None:
        self.records = records
        self.evidences = evidences
        self.tokenizer = tokenizer
        self.top_k = top_k
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        text = _format_user_input(rec.claim, self.evidences[idx], self.top_k)
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        item: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if rec.label_id is not None:
            item["labels"] = rec.label_id
        return item


class LeftPadCollator:
    """Left-pads sequences so the final token position (-1) always aligns across the batch."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        # Align to multiple of 8 for Tensor Cores
        max_len = ((max_len + 7) // 8) * 8

        input_ids = []
        attention_mask = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append([self.pad_token_id] * pad_len + f["input_ids"])
            attention_mask.append([0] * pad_len + f["attention_mask"])

        batch: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if "labels" in features[0]:
            batch["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        return batch


@dataclass
class SoftPromptConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    retrieval_mode: str = "rrf_rerank"
    top_k: int = 3
    max_length: int = 448
    num_virtual_tokens: int = 20
    epochs: int = 3
    batch_size: int = 4
    eval_batch_size: int = 8
    grad_accum_steps: int = 8
    lr: float = 1e-2
    weight_decay: float = 0.0
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.05
    class_weight_power: float = 0.5
    resume_adapter: str | None = None
    seed: int = 42

    @property
    def tag(self) -> str:
        short = self.model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")
        return f"{short}_softprompt_v{self.num_virtual_tokens}_{self.retrieval_mode}_k{self.top_k}"


def _label_token_ids(tokenizer: Any) -> list[int]:
    ids = [int(tokenizer.encode(lbl, add_special_tokens=False)[0]) for lbl in LABELS]
    logger.info(
        "Verdict token IDs: %s",
        {lbl: (tid, tokenizer.decode([tid])) for lbl, tid in zip(LABELS, ids, strict=True)},
    )
    return ids


def _compute_class_weights(y_train: np.ndarray, power: float) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float64)
    w = (counts.sum() / np.maximum(counts, 1.0)) ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.inference_mode()
def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    label_ids: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for batch in tqdm(loader, desc="SoftPrompt eval", leave=False):
        batch.pop("labels", None)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=device.type == "cuda",
        ):
            logits = model(**batch, use_cache=False).logits[:, -1, label_ids]
        chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.vstack(chunks)


def train_soft_prompt(cfg: SoftPromptConfig) -> dict[str, Any]:
    set_seed(cfg.seed)
    PATHS.ensure_dirs()
    device, dtype = configure_torch_blackwell()

    train_recs = load_claims("train")
    val_recs = load_claims("val")
    test_recs = load_claims("test")

    tr_ev = load_retrieved(retrieval_cache_path("train", cfg.retrieval_mode))
    va_ev = load_retrieved(retrieval_cache_path("val", cfg.retrieval_mode))
    te_ev = load_retrieved(retrieval_cache_path("test", cfg.retrieval_mode))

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
    logger.info("Loading %s in 4-bit NF4 (compute=%s)...", cfg.model_name, dtype)
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        device_map={"": 0} if device.type == "cuda" else None,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    peft_cfg = PromptTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        prompt_tuning_init=PromptTuningInit.TEXT,
        prompt_tuning_init_text=INIT_PROMPT_TEXT,
        num_virtual_tokens=cfg.num_virtual_tokens,
        tokenizer_name_or_path=cfg.model_name,
    )
    model = get_peft_model(base_model, peft_cfg)
    if cfg.resume_adapter:
        from safetensors.torch import load_file

        resume_file = PATHS.root / cfg.resume_adapter / "adapter_model.safetensors"
        if resume_file.exists():
            state = load_file(str(resume_file))
            for name, param in model.named_parameters():
                if param.requires_grad:
                    for k, v in state.items():
                        if k.endswith("prompt_embeddings") or k in name:
                            with torch.no_grad():
                                param.copy_(v.to(param.device, dtype=param.dtype))
                            logger.info("Resumed soft-prompt weights from %s", resume_file)
                            break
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
    )
    steps_per_epoch = math.ceil(len(tr_loader) / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * cfg.warmup_ratio),
        num_training_steps=total_steps,
    )

    ckpt_dir = PATHS.checkpoints_dir / cfg.tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_val_probs: np.ndarray | None = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(
            tqdm(tr_loader, desc=f"SoftPrompt Epoch {epoch}/{cfg.epochs}", leave=False),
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

            loss.backward()
            running_loss += float(loss.item()) * cfg.grad_accum_steps

            if step % cfg.grad_accum_steps == 0 or step == len(tr_loader):
                nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(len(tr_loader), 1)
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
            logger.info(
                "Saved new best soft-prompt adapter to %s (dev_macro_f1=%.4f)", ckpt_dir, best_f1
            )

    assert best_val_probs is not None
    # Reload best prompt embeddings for test inference
    best_adapter = ckpt_dir / "adapter_model.safetensors"
    if best_adapter.exists():
        from safetensors.torch import load_file

        state = load_file(str(best_adapter))
        for name, param in model.named_parameters():
            if param.requires_grad:
                for k, v in state.items():
                    if k.endswith("prompt_embeddings") or k in name:
                        with torch.no_grad():
                            param.copy_(v.to(param.device, dtype=param.dtype))
                        break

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
    ap = argparse.ArgumentParser(description="Soft-Prompting on 4-bit Qwen2.5-3B-Instruct.")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--retrieval-mode", default="rrf_rerank")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=448)
    ap.add_argument("--virtual-tokens", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--resume-adapter", default=None, help="Path to saved soft-prompt adapter dir.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = SoftPromptConfig(
        model_name=args.model,
        retrieval_mode=args.retrieval_mode,
        top_k=args.top_k,
        max_length=args.max_length,
        num_virtual_tokens=args.virtual_tokens,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        resume_adapter=args.resume_adapter,
        seed=args.seed,
    )
    train_soft_prompt(cfg)


if __name__ == "__main__":
    main()
