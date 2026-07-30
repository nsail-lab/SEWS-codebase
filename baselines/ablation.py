#!/usr/bin/env python3
"""
SEWS Ablation Study.

Takes the best hyperparameter configuration and trains four ablation variants,
each removing one component of the multi-task objective:

  1. No temporal weighting  (α = 0)      → standard BCE
  2. No auxiliary heads      (λ₁ = 0)     → no next-channel/action prediction
  3. No contrastive loss     (λ₂ = 0)     → no trajectory contrastive learning
  4. Plain BCE only          (α=0, λ₁=0, λ₂=0) → minimal baseline

Each variant is trained for the full number of epochs, evaluated on the test
set (with threshold tuned on val), and the checkpoint is deleted to save disk.

Usage:
  # Use best config from hparam search, run all 4 ablations on GPU 0
  python baselines/ablation.py --gpu_id 0

  # Override specific best-config values
  python baselines/ablation.py --gpu_id 0 --base_lr 3e-4 --turn_embedding_dim 256

  # Run a single ablation
  python baselines/ablation.py --gpu_id 0 --ablation no_aux

  # Run on different GPUs in parallel
  python baselines/ablation.py --gpu_id 0 --ablation no_temporal &
  python baselines/ablation.py --gpu_id 1 --ablation no_aux &
  python baselines/ablation.py --gpu_id 2 --ablation no_contrastive &
"""
import os
import sys
import copy
import pickle
import logging
import argparse
import math
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

# Add parent dir to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import SEWSConfig
from data.preprocess import build_vocabularies, encode_turns
from data.dataset import SEWSDataset, SEWSInteractionDataset
from data.collate import SEWSCollator, SEWSInteractionCollator
from model.sews import SEWS
from losses.early_warning import EarlyWarningLoss
from losses.auxiliary import AuxiliaryLoss
from losses.contrastive import ContrastiveLoss

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# ─── Ablation definitions ────────────────────────────────────────────

ABLATIONS = {
    "no_temporal": {
        "description": "No temporal weighting (α=0): standard BCE, keeps aux + contrastive",
        "overrides": {"alpha_ew": 0.0},
    },
    "no_aux": {
        "description": "No auxiliary heads (λ₁=0): no next-channel/action prediction",
        "overrides": {"lambda_aux": 0.0},
    },
    "no_contrastive": {
        "description": "No contrastive loss (λ₂=0): no trajectory contrastive learning",
        "overrides": {"lambda_con": 0.0},
    },
    "plain_bce": {
        "description": "Plain BCE only (α=0, λ₁=0, λ₂=0): minimal baseline",
        "overrides": {"alpha_ew": 0.0, "lambda_aux": 0.0, "lambda_con": 0.0},
    },
}


# ─── Utilities (from train.py) ───────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    from torch.optim.lr_scheduler import LambdaLR
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model, dataloader, device, threshold=0.5):
    """Full evaluation with all metrics."""
    model.eval()
    all_logits, all_labels = [], []
    all_aux_ch_preds, all_aux_ac_preds = [], []
    all_aux_ch_labels, all_aux_ac_labels = [], []
    all_aux_mask = []

    for batch in dataloader:
        out = model(
            batch["actor_ids"].to(device),
            batch["channel_ids"].to(device),
            batch["action_ids"].to(device),
            batch["texts"],
            batch["attention_mask"].to(device),
            batch["seq_lengths"].to(device),
        )
        all_logits.append(out["risk_logits"].cpu())
        all_labels.append(batch["labels"])
        all_aux_ch_preds.append(out["aux_channel"].argmax(-1).cpu())
        all_aux_ac_preds.append(out["aux_action"].argmax(-1).cpu())
        all_aux_ch_labels.append(batch["aux_channel"])
        all_aux_ac_labels.append(batch["aux_action"])
        all_aux_mask.append(batch["aux_mask"])

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= threshold).astype(int)

    acc = accuracy_score(labels, preds)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(labels, preds, average=None, labels=[0, 1], zero_division=0)
    try:
        roc_auc = roc_auc_score(labels, probs)
    except ValueError:
        roc_auc = 0.0
    try:
        pr_auc = average_precision_score(labels, probs)
    except ValueError:
        pr_auc = 0.0

    aux_mask = torch.cat(all_aux_mask).numpy().astype(bool)
    aux_ch_acc = float((torch.cat(all_aux_ch_preds).numpy()[aux_mask] == torch.cat(all_aux_ch_labels).numpy()[aux_mask]).mean()) if aux_mask.sum() > 0 else 0.0
    aux_ac_acc = float((torch.cat(all_aux_ac_preds).numpy()[aux_mask] == torch.cat(all_aux_ac_labels).numpy()[aux_mask]).mean()) if aux_mask.sum() > 0 else 0.0

    return {
        "accuracy": acc, "macro_f1": f1_m, "macro_precision": prec_m, "macro_recall": rec_m,
        "roc_auc": roc_auc, "pr_auc": pr_auc,
        "f1_safe": f1_per[0], "precision_safe": prec_per[0], "recall_safe": rec_per[0],
        "f1_compromised": f1_per[1], "precision_compromised": prec_per[1], "recall_compromised": rec_per[1],
        "aux_next_channel_acc": aux_ch_acc, "aux_next_action_acc": aux_ac_acc,
    }


@torch.no_grad()
def earliest_detection(model, dataloader, device, threshold):
    """Compute earliest detection ratio."""
    from collections import defaultdict
    model.eval()
    interaction_data = defaultdict(list)

    for batch in dataloader:
        out = model(
            batch["actor_ids"].to(device), batch["channel_ids"].to(device),
            batch["action_ids"].to(device), batch["texts"],
            batch["attention_mask"].to(device), batch["seq_lengths"].to(device),
        )
        probs = torch.sigmoid(out["risk_logits"]).cpu().numpy()
        labels = batch["labels"].numpy()
        turn_n = batch["turn_n"].numpy()
        turn_N = batch["turn_N"].numpy()
        iids = batch["interaction_ids"]
        for i in range(len(iids)):
            if labels[i] == 1:
                interaction_data[iids[i]].append({"n": int(turn_n[i]), "N": int(turn_N[i]), "prob": float(probs[i])})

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

    result = {"total_compromised": total, "detected": detected_count, "missed": total - detected_count,
              "detection_rate": detected_count / max(total, 1)}
    if detection_ratios:
        ratios = np.array(detection_ratios)
        result.update({"mean_earliest_ratio": float(np.mean(ratios)), "median_earliest_ratio": float(np.median(ratios)),
                       "p25_earliest_ratio": float(np.percentile(ratios, 25)), "p75_earliest_ratio": float(np.percentile(ratios, 75))})
    return result


def find_optimal_threshold(model, dataloader, device):
    """Search for threshold maximising macro-F1 on val."""
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            out = model(
                batch["actor_ids"].to(device), batch["channel_ids"].to(device),
                batch["action_ids"].to(device), batch["texts"],
                batch["attention_mask"].to(device), batch["seq_lengths"].to(device),
            )
            all_logits.append(out["risk_logits"].cpu())
            all_labels.append(batch["labels"])
    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    best_f1, best_th = 0.0, 0.5
    for th in np.arange(0.05, 0.96, 0.01):
        f1 = f1_score(labels, (probs >= th).astype(int), average="macro")
        if f1 > best_f1:
            best_f1, best_th = f1, th
    return best_th


# ─── Single ablation run ─────────────────────────────────────────────

def run_ablation(ablation_name: str, config: SEWSConfig,
                 train_enc: list, val_enc: list, test_enc: list,
                 device: torch.device):
    """Train one ablation variant on a single fold's data. Returns test metrics."""
    ablation = ABLATIONS[ablation_name]
    logger.info("═══ Ablation: %s ═══", ablation_name)
    logger.info("  %s", ablation["description"])

    # Apply overrides
    config = copy.deepcopy(config)
    for k, v in ablation["overrides"].items():
        setattr(config, k, v)
        logger.info("  Override: %s = %s", k, v)

    set_seed(config.seed)

    # Data
    train_ds = SEWSInteractionDataset(train_enc)
    val_ds = SEWSDataset(val_enc)
    test_ds = SEWSDataset(test_enc)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                              collate_fn=SEWSInteractionCollator(config.max_turns), num_workers=config.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size * 4, shuffle=False,
                            collate_fn=SEWSCollator(config.max_turns), num_workers=config.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size * 4, shuffle=False,
                             collate_fn=SEWSCollator(config.max_turns), num_workers=config.num_workers, pin_memory=True)

    # Model
    model = SEWS(config).to(device)
    encoder_params = [p for p in model.get_encoder_params() if p.requires_grad]
    non_encoder_params = [p for p in model.get_non_encoder_params() if p.requires_grad]
    param_groups = [{"params": non_encoder_params, "lr": config.base_lr}]
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": config.encoder_lr})
    optimizer = AdamW(param_groups, weight_decay=config.weight_decay)

    accum_steps = config.gradient_accumulation_steps
    steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
    total_steps = config.num_epochs * steps_per_epoch
    warmup_steps = int(config.warmup_fraction * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    ew_loss_fn = EarlyWarningLoss(alpha=config.alpha_ew)
    aux_loss_fn = AuxiliaryLoss()
    con_loss_fn = ContrastiveLoss(temperature=config.contrastive_temperature)

    # Train
    best_val_f1 = 0.0
    best_state = None

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            if batch.get("is_dummy", False):
                continue

            out = model(
                batch["actor_ids"].to(device), batch["channel_ids"].to(device),
                batch["action_ids"].to(device), batch["texts"],
                batch["attention_mask"].to(device), batch["seq_lengths"].to(device),
            )
            loss_ew = ew_loss_fn(out["risk_logits"], batch["labels"].to(device),
                                 batch["turn_n"].to(device), batch["turn_N"].to(device))
            loss_aux = aux_loss_fn(out["aux_channel"], out["aux_action"],
                                   batch["aux_channel"].to(device), batch["aux_action"].to(device),
                                   batch["aux_mask"].to(device))
            if "contrastive_anchor_idx" in batch:
                loss_con = con_loss_fn(out["projections"], batch["labels"].to(device),
                                       batch["contrastive_anchor_idx"], batch["contrastive_positive_idx"],
                                       batch["sample_to_interaction"])
            else:
                loss_con = torch.tensor(0.0, device=device)

            loss = (loss_ew + config.lambda_aux * loss_aux + config.lambda_con * loss_con) / accum_steps
            loss.backward()
            epoch_loss += loss.item() * accum_steps
            n_batches += 1

            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_loss = epoch_loss / max(n_batches, 1)
        val_metrics = evaluate(model, val_loader, device)

        logger.info(
            "  [%s] Epoch %d/%d  loss=%.4f  val-F1=%.4f  AUC=%.4f",
            ablation_name, epoch, config.num_epochs, avg_loss,
            val_metrics["macro_f1"], val_metrics["roc_auc"],
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            # Keep best state in CPU memory (no disk checkpoint)
            best_state = copy.deepcopy(model.state_dict())

    # Load best and evaluate on test
    model.load_state_dict(best_state)
    threshold = find_optimal_threshold(model, val_loader, device)
    test_metrics = evaluate(model, test_loader, device, threshold)
    edr = earliest_detection(model, test_loader, device, threshold)

    logger.info("═══ [%s] Test Results (threshold=%.3f) ═══", ablation_name, threshold)
    for k, v in test_metrics.items():
        logger.info("  %s: %.4f", k, v)
    logger.info("═══ [%s] Earliest Detection ═══", ablation_name)
    for k, v in edr.items():
        if isinstance(v, float):
            logger.info("  %s: %.4f", k, v)
        else:
            logger.info("  %s: %s", k, v)

    # Clean up
    del model, best_state, optimizer
    torch.cuda.empty_cache()

    return {
        "ablation": ablation_name,
        "description": ablation["description"],
        "threshold": threshold,
        "best_val_f1": best_val_f1,
        **test_metrics,
        **{f"edr_{k}": v for k, v in edr.items()},
    }


# ─── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SEWS ablation study")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--processed_data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--ablation", type=str, default=None,
                        choices=list(ABLATIONS.keys()),
                        help="Run a single ablation (default: run all)")
    parser.add_argument("--num_epochs", type=int, default=30)

    # Best config overrides (from hparam search)
    parser.add_argument("--base_lr", type=float, default=None)
    parser.add_argument("--turn_embedding_dim", type=int, default=None)
    parser.add_argument("--seq_num_layers", type=int, default=None)
    parser.add_argument("--seq_ffn_dim", type=int, default=None)
    parser.add_argument("--seq_dropout", type=float, default=None)
    parser.add_argument("--contrastive_proj_dim", type=int, default=None)
    parser.add_argument("--contrastive_temperature", type=float, default=None)
    parser.add_argument("--alpha_ew", type=float, default=None)
    parser.add_argument("--lambda_aux", type=float, default=None)
    parser.add_argument("--lambda_con", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Load data + config
    config = SEWSConfig()
    if args.processed_data_path:
        config.processed_data_path = args.processed_data_path
    with open(config.processed_data_path, "rb") as f:
        processed = pickle.load(f)

    interactions = processed["interactions"]
    folds = processed["folds"]
    config = processed["config"]

    # Apply best-config overrides from CLI
    for key in ["base_lr", "turn_embedding_dim", "seq_num_layers", "seq_ffn_dim",
                "seq_dropout", "contrastive_proj_dim", "contrastive_temperature",
                "alpha_ew", "lambda_aux", "lambda_con", "num_epochs",
                "batch_size", "gradient_accumulation_steps"]:
        val = getattr(args, key, None)
        if val is not None:
            setattr(config, key, val)

    if args.output_dir:
        config.output_dir = args.output_dir
    ablation_dir = os.path.join(config.output_dir, "ablations")
    os.makedirs(ablation_dir, exist_ok=True)

    # Run ablations
    ablations_to_run = [args.ablation] if args.ablation else list(ABLATIONS.keys())
    all_results = []

    for abl_name in ablations_to_run:
        fold_metrics = []
        for fold_idx, fold_info in enumerate(folds):
            logger.info("── %s  Fold %d/%d ──", abl_name, fold_idx + 1, len(folds))

            train_raw = [interactions[i] for i in fold_info["train_ids"]]
            val_raw = [interactions[i] for i in fold_info["val_ids"]]
            test_raw = [interactions[i] for i in fold_info["test_ids"]]

            # Build vocab on train only
            actor_to_idx, channel_to_idx, action_to_idx = build_vocabularies(train_raw)
            fold_config = copy.deepcopy(config)
            fold_config.actor_to_idx = actor_to_idx
            fold_config.channel_to_idx = channel_to_idx
            fold_config.action_to_idx = action_to_idx
            fold_config.actor_vocab_size = len(actor_to_idx)
            fold_config.channel_vocab_size = len(channel_to_idx)
            fold_config.action_vocab_size = len(action_to_idx)
            fold_config.update_vocab_dims()

            train_enc = encode_turns(train_raw, actor_to_idx, channel_to_idx, action_to_idx)
            val_enc = encode_turns(val_raw, actor_to_idx, channel_to_idx, action_to_idx)
            test_enc = encode_turns(test_raw, actor_to_idx, channel_to_idx, action_to_idx)

            result = run_ablation(abl_name, fold_config, train_enc, val_enc, test_enc, device)
            fold_metrics.append(result)

        # Aggregate across folds for this ablation
        numeric_keys = [
            k for k in fold_metrics[0]
            if isinstance(fold_metrics[0][k], (int, float))
            and not isinstance(fold_metrics[0][k], bool)
        ]
        agg = {"ablation": abl_name, "description": ABLATIONS[abl_name]["description"]}
        for key in numeric_keys:
            values = [fm[key] for fm in fold_metrics if fm.get(key) is not None and not np.isnan(fm[key])]
            if values:
                agg[f"{key}_mean"] = np.mean(values)
                agg[f"{key}_std"] = np.std(values)
        all_results.append(agg)

        # Save individual result
        result_path = os.path.join(ablation_dir, f"{abl_name}_results.txt")
        with open(result_path, "w") as f:
            for k, v in agg.items():
                f.write(f"{k}: {v}\n")
        logger.info("Saved %s results to %s", abl_name, result_path)

    # Summary table
    if len(all_results) > 1:
        logger.info("\n═══ Ablation Summary (mean ± std across %d folds) ═══", len(folds))
        logger.info("%-20s  macro-F1          ROC-AUC          PR-AUC           EDR-mean", "Ablation")
        logger.info("-" * 100)
        for r in all_results:
            logger.info(
                "%-20s  %.4f ± %.4f   %.4f ± %.4f   %.4f ± %.4f   %.4f ± %.4f",
                r["ablation"],
                r.get("macro_f1_mean", float("nan")), r.get("macro_f1_std", float("nan")),
                r.get("roc_auc_mean", float("nan")), r.get("roc_auc_std", float("nan")),
                r.get("pr_auc_mean", float("nan")), r.get("pr_auc_std", float("nan")),
                r.get("edr_mean_earliest_ratio_mean", float("nan")),
                r.get("edr_mean_earliest_ratio_std", float("nan")),
            )

        # Save summary
        summary_path = os.path.join(ablation_dir, "ablation_summary.txt")
        with open(summary_path, "w") as f:
            f.write(f"{'Ablation':<20}  {'macro-F1':>16}  {'ROC-AUC':>16}  {'PR-AUC':>16}  {'EDR-mean':>16}\n")
            for r in all_results:
                f.write(
                    f"{r['ablation']:<20}  "
                    f"{r.get('macro_f1_mean', float('nan')):>7.4f}±{r.get('macro_f1_std', float('nan')):<7.4f}  "
                    f"{r.get('roc_auc_mean', float('nan')):>7.4f}±{r.get('roc_auc_std', float('nan')):<7.4f}  "
                    f"{r.get('pr_auc_mean', float('nan')):>7.4f}±{r.get('pr_auc_std', float('nan')):<7.4f}  "
                    f"{r.get('edr_mean_earliest_ratio_mean', float('nan')):>7.4f}±"
                    f"{r.get('edr_mean_earliest_ratio_std', float('nan')):<7.4f}\n"
                )
        logger.info("Summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
