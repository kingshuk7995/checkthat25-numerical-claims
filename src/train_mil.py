"""Multiple-Instance Learning (MIL) verifier over per-snippet (claim, snippet_i) pairs.

Encodes each of the top-K snippets independently with a shared DeBERTa-v3-large
encoder (max_length=256), pools the K hidden states via attention conditioned on
the hidden vector and reranker score, and predicts the 3-class claim verdict.
Optionally adds an auxiliary loss toward Phase 2 max-support / max-refute stats.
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
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.config import ID2LABEL, LABELS, PATHS, configure_torch_blackwell, set_seed
from src.data import ClaimRecord, load_claims
from src.nli_features import NLI_FEATURE_NAMES, nli_agg_path
from src.postprocess import save_predictions_csv
from src.retrieval import load_retrieved, retrieval_cache_path

logger = logging.getLogger(__name__)


class MILDataset(Dataset):
    """Dataset returning K (claim, snippet_i) token sequences + reranker scores per claim."""

    def __init__(
        self,
        records: list[ClaimRecord],
        evidences: list[list[dict[str, Any]]],
        tokenizer: Any,
        top_k: int = 5,
        max_length: int = 256,
        aux_targets: np.ndarray | None = None,
    ) -> None:
        self.records = records
        self.evidences = evidences
        self.tokenizer = tokenizer
        self.top_k = top_k
        self.max_length = max_length
        self.aux_targets = aux_targets

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        evs = self.evidences[idx][: self.top_k]
        if not evs:
            evs = [{"text": "No evidence available.", "rerank_score": 0.0}]
        while len(evs) < self.top_k:
            evs.append(evs[-1])

        pairs = [
            self.tokenizer(
                f"Claim: {rec.claim}",
                f"Evidence: {e.get('text', '').strip()}",
                truncation="only_second",
                max_length=self.max_length,
                padding=False,
            )
            for e in evs
        ]
        rerank_scores = [float(e.get("rerank_score", e.get("bm25_score", 0.0))) for e in evs]
        item: dict[str, Any] = {
            "pairs": pairs,
            "rerank_scores": rerank_scores,
        }
        if rec.label_id is not None:
            item["labels"] = rec.label_id
        if self.aux_targets is not None:
            item["aux_target"] = self.aux_targets[idx].tolist()
        return item


class MILCollator:
    """Pads (B * K, L) pairs to a multiple of 8 for Tensor Core efficiency."""

    def __init__(self, tokenizer: Any, pad_to_multiple_of: int = 8) -> None:
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch_size = len(features)
        top_k = len(features[0]["pairs"])
        flat_pairs = [p for f in features for p in f["pairs"]]
        padded = self.tokenizer.pad(
            flat_pairs,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        out: dict[str, torch.Tensor] = {
            "input_ids": padded["input_ids"].view(batch_size, top_k, -1),
            "attention_mask": padded["attention_mask"].view(batch_size, top_k, -1),
            "rerank_scores": torch.tensor(
                [f["rerank_scores"] for f in features], dtype=torch.float32
            ),
        }
        if "labels" in features[0]:
            out["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        if "aux_target" in features[0]:
            out["aux_target"] = torch.tensor(
                [f["aux_target"] for f in features], dtype=torch.float32
            )
        return out


class MILFactVerifier(nn.Module):
    """Shared encoder + reranker-aware attention pooling + 3-class + aux NLI head."""

    def __init__(self, model_name: str, num_labels: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.attn_proj = nn.Sequential(
            nn.Linear(hidden + 1, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)
        self.aux_head = nn.Linear(hidden, 2)  # [max_entail, max_contra]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        rerank_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, k, seq_len = input_ids.shape
        flat_ids = input_ids.view(bsz * k, seq_len)
        flat_mask = attention_mask.view(bsz * k, seq_len)

        enc_out = self.encoder(input_ids=flat_ids, attention_mask=flat_mask)
        cls_vecs = enc_out.last_hidden_state[:, 0, :].view(bsz, k, -1)

        # Normalize rerank scores per claim bag
        r_norm = torch.tanh(rerank_scores / 5.0).unsqueeze(-1)
        attn_in = torch.cat([cls_vecs, r_norm.to(cls_vecs.dtype)], dim=-1)
        attn_logits = self.attn_proj(attn_in).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)

        pooled = torch.sum(attn_weights * cls_vecs, dim=1)
        pooled_d = self.dropout(pooled)
        logits = self.classifier(pooled_d)
        aux_pred = torch.sigmoid(self.aux_head(pooled_d))
        return logits, aux_pred


@dataclass
class MILConfig:
    model_name: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    retrieval_mode: str = "rrf_rerank"
    top_k: int = 5
    max_length: int = 256
    epochs: int = 3
    batch_size: int = 2
    eval_batch_size: int = 4
    grad_accum_steps: int = 16
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.05
    class_weight_power: float = 0.5
    aux_weight: float = 0.2
    use_grad_checkpointing: bool = True
    seed: int = 42
    full_data: bool = False

    @property
    def tag(self) -> str:
        short = self.model_name.split("/")[-1].lower().replace("-", "_")
        suffix = "_full" if self.full_data else ""
        return f"mil_{short}_{self.retrieval_mode}_k{self.top_k}{suffix}"


def _load_aux_nli_targets(split: str, mode: str) -> np.ndarray | None:
    p = nli_agg_path(split, mode)  # type: ignore[arg-type]
    if not p.exists():
        return None
    arr = np.load(p)
    ent_idx = NLI_FEATURE_NAMES.index("nli_max_entail")
    con_idx = NLI_FEATURE_NAMES.index("nli_max_contra")
    return arr[:, [ent_idx, con_idx]].astype(np.float32)


@torch.inference_mode()
def _predict_mil(
    model: MILFactVerifier,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for batch in tqdm(loader, desc="MIL Inference", leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        rerank_scores = batch["rerank_scores"].to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")
        ):
            logits, _ = model(input_ids, attention_mask, rerank_scores)
        chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.vstack(chunks)


def train_mil(cfg: MILConfig) -> dict[str, Any]:
    set_seed(cfg.seed)
    PATHS.ensure_dirs()
    device, dtype = configure_torch_blackwell()

    train_recs = load_claims("train")
    val_recs = load_claims("val")
    test_recs = load_claims("test")

    tr_ev = load_retrieved(retrieval_cache_path("train", cfg.retrieval_mode))
    va_ev = load_retrieved(retrieval_cache_path("val", cfg.retrieval_mode))
    te_ev = load_retrieved(retrieval_cache_path("test", cfg.retrieval_mode))

    tr_aux = _load_aux_nli_targets("train", cfg.retrieval_mode)
    va_aux = _load_aux_nli_targets("val", cfg.retrieval_mode)

    if cfg.full_data:
        train_recs = train_recs + val_recs
        tr_ev = tr_ev + va_ev
        if tr_aux is not None and va_aux is not None:
            tr_aux = np.vstack([tr_aux, va_aux])

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    collator = MILCollator(tokenizer, pad_to_multiple_of=8)

    tr_ds = MILDataset(train_recs, tr_ev, tokenizer, cfg.top_k, cfg.max_length, tr_aux)
    va_ds = MILDataset(val_recs, va_ev, tokenizer, cfg.top_k, cfg.max_length)
    te_ds = MILDataset(test_recs, te_ev, tokenizer, cfg.top_k, cfg.max_length)

    pin = device.type == "cuda"
    tr_loader = DataLoader(
        tr_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator, pin_memory=pin
    )
    va_loader = DataLoader(
        va_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator, pin_memory=pin
    )
    te_loader = DataLoader(
        te_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator, pin_memory=pin
    )

    model = MILFactVerifier(cfg.model_name, num_labels=len(LABELS))
    if cfg.use_grad_checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.to(device)

    y_train = np.array([r.label_id for r in train_recs], dtype=np.int64)
    y_val = np.array([r.label_id for r in val_recs], dtype=np.int64)

    counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float64)
    cw = (counts.sum() / np.maximum(counts, 1.0)) ** cfg.class_weight_power
    cw = torch.tensor(cw / cw.mean(), dtype=torch.float32, device=device)
    ce_loss = nn.CrossEntropyLoss(weight=cw, label_smoothing=cfg.label_smoothing)
    mse_loss = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    steps_per_epoch = math.ceil(len(tr_loader) / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * cfg.warmup_ratio), total_steps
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
            tqdm(tr_loader, desc=f"MIL Epoch {epoch}/{cfg.epochs}", leave=False), start=1
        ):
            labels = batch["labels"].to(device, non_blocking=True)
            aux_t = (
                batch["aux_target"].to(device, non_blocking=True) if "aux_target" in batch else None
            )
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            rerank_scores = batch["rerank_scores"].to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")
            ):
                logits, aux_pred = model(input_ids, attention_mask, rerank_scores)
                loss = ce_loss(logits.float(), labels)
                if aux_t is not None and cfg.aux_weight > 0:
                    loss = loss + cfg.aux_weight * mse_loss(aux_pred.float(), aux_t)
                loss = loss / cfg.grad_accum_steps

            loss.backward()
            running_loss += float(loss.item()) * cfg.grad_accum_steps

            if step % cfg.grad_accum_steps == 0 or step == len(tr_loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(len(tr_loader), 1)
        if cfg.full_data:
            logger.info("MIL Epoch %d/%d | train_loss=%.4f", epoch, cfg.epochs, avg_loss)
            continue

        val_probs = _predict_mil(model, va_loader, device, dtype)
        val_f1 = float(f1_score(y_val, val_probs.argmax(axis=1), average="macro"))
        logger.info(
            "MIL Epoch %d/%d | train_loss=%.4f | dev_macro_f1=%.4f",
            epoch,
            cfg.epochs,
            avg_loss,
            val_f1,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_val_probs = val_probs
            torch.save(model.state_dict(), ckpt_dir / "mil_best.pt")

    if cfg.full_data:
        torch.save(model.state_dict(), ckpt_dir / "mil_full.pt")
        test_probs = _predict_mil(model, te_loader, device, dtype)
        np.save(PATHS.preds_dir / f"{cfg.tag}_test_probs.npy", test_probs)
        return {"name": cfg.tag, "full_data": True}

    model.load_state_dict(torch.load(ckpt_dir / "mil_best.pt", map_location=device))
    test_probs = _predict_mil(model, te_loader, device, dtype)
    assert best_val_probs is not None
    np.save(PATHS.preds_dir / f"{cfg.tag}_val_probs.npy", best_val_probs)
    np.save(PATHS.preds_dir / f"{cfg.tag}_test_probs.npy", test_probs)
    save_predictions_csv(
        PATHS.public_preds_dir / f"dev_{cfg.tag}.csv",
        val_recs,
        [ID2LABEL[int(i)] for i in best_val_probs.argmax(axis=1)],
    )
    return {"name": cfg.tag, "best_dev_macro_f1": best_f1}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MIL verifier over top-K snippets.")
    ap.add_argument("--model", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    ap.add_argument("--retrieval-mode", default="rrf_rerank")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--aux-weight", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full-data", action="store_true")
    args = ap.parse_args()

    train_mil(
        MILConfig(
            model_name=args.model,
            retrieval_mode=args.retrieval_mode,
            top_k=args.top_k,
            max_length=args.max_length,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            aux_weight=args.aux_weight,
            seed=args.seed,
            full_data=args.full_data,
        )
    )


if __name__ == "__main__":
    main()
