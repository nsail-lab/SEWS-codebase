#!/usr/bin/env python3
"""
Flat Text Classifier Baseline.

Serialises each interaction prefix into a flat text string and fine-tunes
a HuggingFace model for binary classification.

Supports:
  - Any HuggingFace model (RoBERTa, BERT, LLaMA, Mistral, etc.)
  - Optional LoRA adapters for large models
  - Same data splits and evaluation metrics as SEWS for fair comparison

Usage examples:
  # RoBERTa-base (no LoRA needed)
  python baselines/flat_classifier.py --model_name roberta-base --gpu_id 0

  # LLaMA 3.2 1B with LoRA + 4-bit quantization
  python baselines/flat_classifier.py \
      --model_name meta-llama/Llama-3.2-1B \
      --use_lora --use_4bit --gpu_id 0

  # DeBERTa-v3-base
  python baselines/flat_classifier.py --model_name microsoft/deberta-v3-base --gpu_id 0
"""
import os
import sys
import copy
import csv
import json
import pickle
import logging
import argparse
import random
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SEWSConfig
from data.preprocess import build_vocabularies, encode_turns

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


# ─── Data ────────────────────────────────────────────────────────────

def serialise_prefix(turns: List[Dict], include_null: bool = True,
                      text_only: bool = False) -> str:
    """
    Flatten a prefix of turns into a single text string.

    text_only=False (default):  [actor] via channel (action): message text
    text_only=True:             message text only (no metadata)

    Turns are separated by ' || '.
    """
    parts = []
    for turn in turns:
        text = turn.get("text", None) or turn.get("message", None)
        text_str = str(text).strip() if text else ""

        if text_only:
            if text_str:
                parts.append(text_str)
            # turns without a message are silently skipped in text-only mode
        else:
            actor = turn.get("actor_str", turn.get("actor", "?"))
            channel = turn.get("channel_str", turn.get("channel", "?"))
            action = turn.get("action_str", turn.get("action", "?"))
            header = f"[{actor}] via {channel} ({action})"
            if text_str:
                parts.append(f"{header}: {text_str}")
            elif include_null:
                parts.append(header)
    return " || ".join(parts)


def serialise_prefix_raw(turns: List[Dict]) -> str:
    """Serialise from raw JSON turns (before encoding)."""
    parts = []
    for turn in turns:
        actor = turn.get("actor", "?")
        channel = turn.get("channel", "?")
        action = turn.get("action", "?")
        text = turn.get("message", None)

        header = f"[{actor}] via {channel} ({action})"
        if text and str(text).strip():
            parts.append(f"{header}: {str(text).strip()}")
        else:
            parts.append(header)
    return " || ".join(parts)


class FlatPrefixDataset(Dataset):
    """
    Expands interactions into prefix samples and serialises each to text.
    Mirrors the SEWS prefix expansion for fair comparison.
    """

    def __init__(self, encoded_interactions: List[Dict], tokenizer,
                 max_length: int = 512, text_only: bool = False):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        for inter in encoded_interactions:
            turns = inter["turns"]
            target_positions = inter["target_positions"]
            label = inter["label"]
            N = len(target_positions)

            for n_idx, t_pos in enumerate(target_positions):
                prefix = turns[: t_pos + 1]
                text = serialise_prefix(prefix, text_only=text_only)
                self.samples.append({
                    "text": text,
                    "label": label,
                    "n": n_idx + 1,
                    "N": N,
                    "interaction_id": inter["interaction_id"],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # Tokenise with truncation from the LEFT so we keep the most recent turns
        encoding = self.tokenizer(
            sample["text"],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": sample["label"],
        }


class DataCollatorWithPadding:
    """Pads to longest in batch."""

    def __init__(self, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features):
        batch = self.tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features],
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        return batch


# ─── Metrics ─────────────────────────────────────────────────────────

def compute_metrics(p):
    """Compute evaluation metrics for HF Trainer."""
    logits, labels = p
    if logits.ndim == 2:
        probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        preds = np.argmax(logits, axis=1)
    else:
        probs = 1.0 / (1.0 + np.exp(-logits))
        preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(labels, preds)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(
        labels, preds, average=None, labels=[0, 1], zero_division=0
    )
    try:
        roc_auc = roc_auc_score(labels, probs)
    except ValueError:
        roc_auc = 0.0
    try:
        pr_auc = average_precision_score(labels, probs)
    except ValueError:
        pr_auc = 0.0

    return {
        "accuracy": acc,
        "macro_f1": f1_m,
        "macro_precision": prec_m,
        "macro_recall": rec_m,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1_safe": f1_per[0],
        "precision_safe": prec_per[0],
        "recall_safe": rec_per[0],
        "f1_compromised": f1_per[1],
        "precision_compromised": prec_per[1],
        "recall_compromised": rec_per[1],
    }


# ─── Earliest Detection ─────────────────────────────────────────────

def earliest_detection_flat(
    trainer: Trainer,
    dataset: FlatPrefixDataset,
    threshold: float = 0.5,
) -> dict:
    """Compute earliest detection ratio from a flat classifier."""
    from collections import defaultdict

    predictions = trainer.predict(dataset)
    logits = predictions.predictions
    if logits.ndim == 2:
        probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    else:
        probs = 1.0 / (1.0 + np.exp(-logits))

    # Group by interaction
    interaction_data = defaultdict(list)
    for i, sample in enumerate(dataset.samples):
        if sample["label"] == 1:
            interaction_data[sample["interaction_id"]].append({
                "n": sample["n"],
                "N": sample["N"],
                "prob": float(probs[i]),
            })

    detection_ratios = []
    detected_count = 0
    total = len(interaction_data)

    for iid, samples in interaction_data.items():
        samples_sorted = sorted(samples, key=lambda x: x["n"])
        N = samples_sorted[0]["N"]
        for s in samples_sorted:
            if s["prob"] >= threshold:
                detection_ratios.append(s["n"] / N)
                detected_count += 1
                break

    result = {
        "total_compromised": total,
        "detected": detected_count,
        "missed": total - detected_count,
        "detection_rate": detected_count / max(total, 1),
    }
    if detection_ratios:
        ratios = np.array(detection_ratios)
        result["mean_earliest_ratio"] = float(np.mean(ratios))
        result["median_earliest_ratio"] = float(np.median(ratios))
        result["p25_earliest_ratio"] = float(np.percentile(ratios, 25))
        result["p75_earliest_ratio"] = float(np.percentile(ratios, 75))

    return result


# ─── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Flat text classifier baseline")
    parser.add_argument("--config", type=str,
                        help="Path to a SEWS JSON config file (same as used for train.py)")
    # CLI overrides — all optional; values from --config are used when not set
    parser.add_argument("--processed_data_path", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--num_epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--gpu_id", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--flat_max_length", type=int,
                        help="Max tokens for the serialised prefix (default from config)")
    parser.add_argument("--gradient_accumulation_steps", type=int)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--use_8bit", action="store_true")
    parser.add_argument("--text_only", action="store_true",
                        help="Serialise message text only — no actor/channel/action metadata")
    args = parser.parse_args()

    # ── Config ───────────────────────────────────────────────────────
    cfg = SEWSConfig.from_json(args.config) if args.config else SEWSConfig()
    # Apply CLI overrides (skip store_true flags that default to False)
    store_true_flags = {"use_4bit", "use_8bit", "text_only"}
    for key, value in vars(args).items():
        if key == "config":
            continue
        if key in store_true_flags and not value:
            continue
        if value is not None:
            setattr(cfg, key, value)

    # ── Setup ────────────────────────────────────────────────────────
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    model_short = cfg.text_encoder_name.split("/")[-1]
    mode_suffix = "_text_only" if args.text_only else "_with_metadata"
    run_dir = os.path.join(cfg.output_dir, f"flat_{model_short}{mode_suffix}")
    os.makedirs(run_dir, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────
    logger.info("Loading data from %s", cfg.processed_data_path)
    with open(cfg.processed_data_path, "rb") as f:
        processed = pickle.load(f)

    interactions = processed["interactions"]
    folds = processed["folds"]

    # ── Tokeniser ────────────────────────────────────────────────────
    logger.info("Loading tokeniser: %s", cfg.text_encoder_name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.text_encoder_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Serialisation mode: %s", "text only" if args.text_only else "with metadata")

    collator = DataCollatorWithPadding(tokenizer, cfg.flat_max_length)

    # ── K-fold loop ──────────────────────────────────────────────────
    import shutil
    fold_results = []

    for fold_idx, fold_info in enumerate(folds):
        tag = f"Fold {fold_idx + 1}/{len(folds)}"
        logger.info("╔══ %s ══╗", tag)

        # Build vocab on train portion, encode all splits
        train_raw = [interactions[i] for i in fold_info["train_ids"]]
        val_raw = [interactions[i] for i in fold_info["val_ids"]]
        test_raw = [interactions[i] for i in fold_info["test_ids"]]

        actor_to_idx, channel_to_idx, action_to_idx = build_vocabularies(train_raw)
        train_enc = encode_turns(train_raw, actor_to_idx, channel_to_idx, action_to_idx)
        val_enc = encode_turns(val_raw, actor_to_idx, channel_to_idx, action_to_idx)
        test_enc = encode_turns(test_raw, actor_to_idx, channel_to_idx, action_to_idx)

        train_ds = FlatPrefixDataset(train_enc, tokenizer, cfg.flat_max_length, args.text_only)
        val_ds   = FlatPrefixDataset(val_enc,   tokenizer, cfg.flat_max_length, args.text_only)
        test_ds  = FlatPrefixDataset(test_enc,  tokenizer, cfg.flat_max_length, args.text_only)

        logger.info("%s samples — train: %d, val: %d, test: %d",
                    tag, len(train_ds), len(val_ds), len(test_ds))

        # ── Model (fresh each fold) ─────────────────────────────────
        bnb_config = None
        if args.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif args.use_8bit:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)

        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.text_encoder_name,
            num_labels=2,
            quantization_config=bnb_config,
            device_map="auto" if bnb_config else None,
            trust_remote_code=True,
            torch_dtype=torch.float16 if bnb_config else None,
            use_cache=False,
        )
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.pad_token_id

        if cfg.use_lora:
            from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

            if bnb_config:
                model = prepare_model_for_kbit_training(model)

            lora_config = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=cfg.lora_target_modules,
                bias="none",
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

        # ── Training ─────────────────────────────────────────────────
        fold_dir = os.path.join(run_dir, f"fold_{fold_idx}")
        training_args = TrainingArguments(
            output_dir=fold_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=cfg.batch_size * 2,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.encoder_lr,
            warmup_ratio=cfg.warmup_fraction,
            weight_decay=cfg.weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            logging_steps=50,
            bf16=cfg.bf16 and not args.use_4bit,
            fp16=cfg.fp16 or args.use_4bit,
            report_to="none",
            remove_unused_columns=True,
            dataloader_pin_memory=True,
            seed=cfg.seed,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            data_collator=collator,
        )

        logger.info("%s starting training...", tag)
        trainer.train()

        # ── Test evaluation ──────────────────────────────────────────
        test_metrics = trainer.evaluate(test_ds)
        logger.info("═══ %s Test Results ═══", tag)
        for k, v in test_metrics.items():
            logger.info("  %s: %.4f", k, v)

        edr = earliest_detection_flat(trainer, test_ds, threshold=0.5)
        logger.info("═══ %s Earliest Detection ═══", tag)
        for k, v in edr.items():
            if isinstance(v, float):
                logger.info("  %s: %.4f", k, v)
            else:
                logger.info("  %s: %s", k, v)

        fold_metric = {}
        fold_metric.update(test_metrics)
        fold_metric.update({f"edr_{k}": v for k, v in edr.items()})
        fold_results.append(fold_metric)

        # Save per-fold results
        results_path = os.path.join(fold_dir, "test_results.txt")
        with open(results_path, "w") as f:
            f.write(f"model: {cfg.text_encoder_name}\n")
            f.write(f"use_lora: {cfg.use_lora}\n")
            f.write(f"text_only: {args.text_only}\n")
            f.write(f"flat_max_length: {cfg.flat_max_length}\n\n")
            f.write("--- Classification ---\n")
            for k, v in test_metrics.items():
                f.write(f"{k}: {v:.4f}\n")
            f.write("\n--- Earliest Detection ---\n")
            for k, v in edr.items():
                f.write(f"{k}: {v}\n")

        # Cleanup checkpoints
        for d in Path(fold_dir).glob("checkpoint-*"):
            shutil.rmtree(d)

        del model, trainer
        torch.cuda.empty_cache()

    # ── Aggregate across folds ───────────────────────────────────────
    logger.info("\n╔══════════════════════════════════════════════════╗")
    logger.info("║     %d-Fold CV Results (flat baseline)              ║", len(fold_results))
    logger.info("╚══════════════════════════════════════════════════╝")

    numeric_keys = [
        k for k in fold_results[0]
        if isinstance(fold_results[0][k], (int, float))
        and not isinstance(fold_results[0][k], bool)
    ]
    summary_rows = []
    for key in numeric_keys:
        values = [fr[key] for fr in fold_results if fr.get(key) is not None and not np.isnan(fr[key])]
        if values:
            mean, std = np.mean(values), np.std(values)
            logger.info("  %-30s  %.4f ± %.4f", key, mean, std)
            summary_rows.append({"metric": key, "mean": mean, "std": std,
                                 **{f"fold_{i}": fold_results[i].get(key) for i in range(len(folds))}})

    summary_csv_path = os.path.join(run_dir, "cv_summary.csv")
    if summary_rows:
        with open(summary_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        logger.info("CV summary saved to %s", summary_csv_path)


if __name__ == "__main__":
    main()
