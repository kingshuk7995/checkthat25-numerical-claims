"""Zero-shot open-LLM baseline using Qwen2.5-3B-Instruct next-token log-probabilities.

Runs a single forward pass per claim in bfloat16 (no API calls, no generation parsing
errors) and extracts calibrated 3-class probabilities over True / False / Conflicting.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import ID2LABEL, LABELS, PATHS, configure_torch_blackwell
from src.data import SplitName, load_claims
from src.postprocess import save_predictions_csv, taxonomy_error_analysis
from src.retrieval import load_retrieved, retrieval_cache_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT_V1 = (
    "You are an expert numerical fact-checker. Given a claim and web evidence snippets, "
    "classify the claim into exactly one verdict:\n"
    "- True: the evidence clearly supports the claim's numbers, dates, and facts.\n"
    "- False: the evidence clearly refutes or contradicts the claim.\n"
    "- Conflicting: the evidence is mixed, partly true/partly false, missing crucial context, "
    "or insufficient to decisively prove True or False.\n"
    "Respond with a single word: True, False, or Conflicting."
)

SYSTEM_PROMPT_V2 = (
    "You are a professional fact-checker verifying numerical and temporal claims against web "
    "evidence snippets. Compare every number, date, unit, and comparison in the claim carefully "
    "against the evidence and assign exactly one verdict:\n"
    "- True: the core numerical/temporal claim is accurate and supported by the evidence.\n"
    "- False: the core number, date, or assertion is wrong, fabricated, exaggerated, or debunked.\n"
    "- Conflicting: the claim is Half True/False—partly accurate but missing key context, "
    "cherry-picked, or combining a true statistic with a misleading conclusion.\n"
    "Do NOT choose Conflicting merely because snippets are brief. Choose the single best verdict "
    "and reply with only one word: True, False, or Conflicting."
)

FEW_SHOT_TURNS: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "Claim: In her budget speech, Nirmala Sitharaman claimed that the Government "
            "distributed 35,000 crore LED bulbs in the country.\n\n"
            "Evidence:\n"
            "[1] conclusion: nirmala sitharaman didn't claim that govt distributed 35,000 crores "
            "led bulbs. from the video of the speech it is clear that she said 35 crores.\n"
            "[2] approximately 35 crore led bulbs have been distributed under ujala yojana.\n\n"
            "Verdict:"
        ),
    },
    {"role": "assistant", "content": "False"},
    {
        "role": "user",
        "content": (
            "Claim: Over 200 million doses of COVID-19 vaccine have been administered in the "
            "United States as of April 2021.\n\n"
            "Evidence:\n"
            "[1] CDC data confirms the United States surpassed 200 million COVID-19 vaccine "
            "doses administered in mid-April 2021.\n\n"
            "Verdict:"
        ),
    },
    {"role": "assistant", "content": "True"},
    {
        "role": "user",
        "content": (
            "Claim: Unemployment fell by 50% last year solely because of the new tax cut.\n\n"
            "Evidence:\n"
            "[1] Official labor statistics show unemployment dropped roughly 48% year-over-year, "
            "but economists note the decline began before the tax cut and was driven by multiple "
            "post-recession recovery factors.\n\n"
            "Verdict:"
        ),
    },
    {"role": "assistant", "content": "Conflicting"},
]


def build_prompt(
    tokenizer: Any,
    claim: str,
    evidences: list[dict[str, Any]],
    top_k: int,
    prompt_style: str = "v2_fewshot",
) -> str:
    ev_lines = "\n".join(
        f"[{i + 1}] {e['text'].strip()[:300]}" for i, e in enumerate(evidences[:top_k])
    )
    user_msg = f"Claim: {claim}\n\nEvidence:\n{ev_lines}\n\nVerdict:"
    sys_prompt = SYSTEM_PROMPT_V1 if prompt_style == "v1_zero" else SYSTEM_PROMPT_V2
    messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    if prompt_style == "v2_fewshot":
        messages.extend(FEW_SHOT_TURNS)
    messages.append({"role": "user", "content": user_msg})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _label_token_ids(tokenizer: Any) -> list[int]:
    """Resolve the first token ID for each canonical verdict label."""
    ids: list[int] = []
    for lbl in LABELS:
        toks = tokenizer.encode(lbl, add_special_tokens=False)
        assert toks, f"Failed to tokenize label {lbl!r}"
        ids.append(int(toks[0]))
    logger.info(
        "Verdict token IDs: %s",
        {lbl: (tid, tokenizer.decode([tid])) for lbl, tid in zip(LABELS, ids, strict=True)},
    )
    return ids


@torch.inference_mode()
def score_split(
    model: Any,
    tokenizer: Any,
    split: SplitName,
    retrieval_mode: str = "rrf_rerank",
    prompt_style: str = "v2_fewshot",
    top_k: int = 5,
    max_length: int = 1024,
    batch_size: int = 4,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[Any], np.ndarray]:
    records = load_claims(split)
    evidences = load_retrieved(retrieval_cache_path(split, retrieval_mode))
    label_ids = _label_token_ids(tokenizer)

    prompts = [
        build_prompt(tokenizer, rec.claim, evs, top_k=top_k, prompt_style=prompt_style)
        for rec, evs in zip(records, evidences, strict=True)
    ]

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    all_probs = np.zeros((len(prompts), len(LABELS)), dtype=np.float32)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for start in tqdm(
        range(0, len(prompts), batch_size),
        desc=f"Zero-shot Qwen ({split})",
        leave=False,
    ):
        end = min(start + batch_size, len(prompts))
        enc = tokenizer(
            prompts[start:end],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast(
            device_type=dev.type,
            dtype=dtype,
            enabled=dev.type == "cuda",
        ):
            logits = model(**enc, use_cache=False).logits[:, -1, :]
        cls_logits = logits[:, label_ids].float()
        all_probs[start:end] = torch.softmax(cls_logits, dim=-1).cpu().numpy()

    return records, all_probs


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Zero-shot/few-shot Qwen evaluation on CheckThat! Task 3."
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--retrieval-mode", default="rrf_rerank")
    ap.add_argument(
        "--prompt-style",
        choices=["v1_zero", "v2_clean", "v2_fewshot"],
        default="v2_fewshot",
    )
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["train", "val", "test"])
    args = ap.parse_args()

    PATHS.ensure_dirs()
    device, dtype = configure_torch_blackwell()

    logger.info("Loading %s in %s...", args.model, dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype if device.type == "cuda" else torch.float32,
    )
    model.eval()
    model.to(device)

    short_tag = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    tag = f"{short_tag}_{args.prompt_style}_{args.retrieval_mode}_k{args.top_k}"

    for split in args.splits:
        records, probs = score_split(
            model,
            tokenizer,
            split=split,
            retrieval_mode=args.retrieval_mode,
            prompt_style=args.prompt_style,
            top_k=args.top_k,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=device,
            dtype=dtype,
        )
        np.save(PATHS.preds_dir / f"{tag}_{split}_probs.npy", probs)

        if split == "val":
            preds = probs.argmax(axis=1)
            y_val = np.array([r.label_id for r in records], dtype=np.int64)
            save_predictions_csv(
                PATHS.public_preds_dir / f"dev_{tag}.csv",
                records,
                [ID2LABEL[int(i)] for i in preds],
            )
            print(
                classification_report(
                    [ID2LABEL[int(i)] for i in y_val],
                    [ID2LABEL[int(i)] for i in preds],
                    labels=LABELS,
                    digits=4,
                    zero_division=0,
                )
            )
            print("Confusion matrix (rows = gold, cols = predicted):", LABELS)
            print(confusion_matrix(y_val, preds, labels=[0, 1, 2]))
            macro = f1_score(y_val, preds, average="macro", labels=[0, 1, 2])
            print(f"Macro-F1: {macro:.4f}")
            print("Taxonomy breakdown:", taxonomy_error_analysis(records, y_val, preds))


if __name__ == "__main__":
    main()
