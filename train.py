#!/usr/bin/env python3
"""
SEWS Training Script.

Implements:
  - Dual learning rates (encoder LR vs base LR)
  - Linear warmup (10%) + cosine decay
  - Gradient clipping at 1.0
  - Joint loss: L = L_ew + λ₁·L_aux + λ₂·L_con
  - Evaluation every epoch with macro-F1
  - Threshold tuning on validation set
  - Model checkpointing (best val macro-F1)
"""
import os
import sys
import pickle
import logging
import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from config import SEWSConfig
import copy
from data.preprocess import preprocess_and_save, build_vocabularies, encode_turns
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


# ─── Utilities ───────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Linear warmup then cosine decay to 0."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def find_optimal_threshold(
    model: SEWS,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Search for the risk threshold δ that maximises macro-F1 on val."""
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            actor_ids = batch["actor_ids"].to(device)
            channel_ids = batch["channel_ids"].to(device)
            action_ids = batch["action_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            seq_lengths = batch["seq_lengths"].to(device)
            labels = batch["labels"]

            out = model(
                actor_ids, channel_ids, action_ids,
                batch["texts"], attention_mask, seq_lengths,
            )
            all_logits.append(out["risk_logits"].cpu())
            all_labels.append(labels)

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))  # sigmoid

    best_f1 = 0.0
    best_thresh = 0.5
    for thresh in np.arange(0.1, 0.91, 0.01):
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(labels, preds, average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    logger.info("Optimal threshold: %.3f  (val macro-F1: %.4f)", best_thresh, best_f1)
    return best_thresh


# ─── Evaluation ──────────────────────────────────────────────────────

@torch.no_grad()
def earliest_detection_analysis(
    model: SEWS,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float,
) -> dict:
    """
    For each compromised interaction in the dataset, determine the earliest
    target turn at which the model raises an alert (ŷ >= threshold).

    Returns a dict with detection statistics.
    """
    from collections import defaultdict

    model.eval()
    interaction_data = defaultdict(list)

    for batch in dataloader:
        actor_ids = batch["actor_ids"].to(device)
        channel_ids = batch["channel_ids"].to(device)
        action_ids = batch["action_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        seq_lengths = batch["seq_lengths"].to(device)

        out = model(
            actor_ids, channel_ids, action_ids,
            batch["texts"], attention_mask, seq_lengths,
        )
        probs = torch.sigmoid(out["risk_logits"]).cpu().numpy()
        labels = batch["labels"].numpy()
        turn_n = batch["turn_n"].numpy()
        turn_N = batch["turn_N"].numpy()
        iids = batch["interaction_ids"]

        for i in range(len(iids)):
            if labels[i] == 1:  # compromised only
                interaction_data[iids[i]].append({
                    "n": int(turn_n[i]),
                    "N": int(turn_N[i]),
                    "prob": float(probs[i]),
                })

    # For each compromised interaction, walk prefixes in order and find
    # the first target turn where the model's risk score meets the threshold.
    detection_ratios = []
    detected_count = 0
    total_compromised = len(interaction_data)

    for iid, samples in interaction_data.items():
        samples_sorted = sorted(samples, key=lambda x: x["n"])
        N = samples_sorted[0]["N"]
        first_alert_n = None
        for s in samples_sorted:
            if s["prob"] >= threshold:
                first_alert_n = s["n"]
                break
        if first_alert_n is not None:
            # Ratio: what fraction of the target's turns had been observed
            # before the alert?  Lower is better (earlier detection).
            detection_ratios.append(first_alert_n / N)
            detected_count += 1

    result = {
        "total_compromised": total_compromised,
        "detected": detected_count,
        "missed": total_compromised - detected_count,
        "detection_rate": detected_count / max(total_compromised, 1),
    }
    if detection_ratios:
        ratios = np.array(detection_ratios)
        result["mean_earliest_ratio"] = float(np.mean(ratios))
        result["median_earliest_ratio"] = float(np.median(ratios))
        result["p25_earliest_ratio"] = float(np.percentile(ratios, 25))
        result["p75_earliest_ratio"] = float(np.percentile(ratios, 75))
    else:
        result["mean_earliest_ratio"] = float("nan")
        result["median_earliest_ratio"] = float("nan")
        result["p25_earliest_ratio"] = float("nan")
        result["p75_earliest_ratio"] = float("nan")

    return result


@torch.no_grad()
def evaluate(
    model: SEWS,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """Evaluate on a dataset, return comprehensive metrics dict."""
    model.eval()
    all_logits = []
    all_labels = []
    all_aux_ch_preds = []
    all_aux_ac_preds = []
    all_aux_ch_labels = []
    all_aux_ac_labels = []
    all_aux_mask = []

    for batch in dataloader:
        actor_ids = batch["actor_ids"].to(device)
        channel_ids = batch["channel_ids"].to(device)
        action_ids = batch["action_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        seq_lengths = batch["seq_lengths"].to(device)
        labels = batch["labels"]

        out = model(
            actor_ids, channel_ids, action_ids,
            batch["texts"], attention_mask, seq_lengths,
        )
        all_logits.append(out["risk_logits"].cpu())
        all_labels.append(labels)

        # Auxiliary predictions
        all_aux_ch_preds.append(out["aux_channel"].argmax(dim=-1).cpu())
        all_aux_ac_preds.append(out["aux_action"].argmax(dim=-1).cpu())
        all_aux_ch_labels.append(batch["aux_channel"])
        all_aux_ac_labels.append(batch["aux_action"])
        all_aux_mask.append(batch["aux_mask"])

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= threshold).astype(int)

    # ── Risk classification metrics ──
    acc = accuracy_score(labels, preds)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(
        labels, preds, average=None, labels=[0, 1], zero_division=0
    )

    # ROC-AUC and PR-AUC
    try:
        roc_auc = roc_auc_score(labels, probs)
    except ValueError:
        roc_auc = 0.0  # single class in batch
    try:
        pr_auc = average_precision_score(labels, probs)
    except ValueError:
        pr_auc = 0.0

    # ── Auxiliary head accuracy ──
    aux_mask_cat = torch.cat(all_aux_mask).numpy().astype(bool)
    aux_ch_preds = torch.cat(all_aux_ch_preds).numpy()
    aux_ac_preds = torch.cat(all_aux_ac_preds).numpy()
    aux_ch_labels = torch.cat(all_aux_ch_labels).numpy()
    aux_ac_labels = torch.cat(all_aux_ac_labels).numpy()

    if aux_mask_cat.sum() > 0:
        aux_ch_acc = (aux_ch_preds[aux_mask_cat] == aux_ch_labels[aux_mask_cat]).mean()
        aux_ac_acc = (aux_ac_preds[aux_mask_cat] == aux_ac_labels[aux_mask_cat]).mean()
    else:
        aux_ch_acc = 0.0
        aux_ac_acc = 0.0

    return {
        "accuracy": acc,
        "macro_f1": f1_macro,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1_safe": f1_per[0],
        "precision_safe": prec_per[0],
        "recall_safe": rec_per[0],
        "f1_compromised": f1_per[1],
        "precision_compromised": prec_per[1],
        "recall_compromised": rec_per[1],
        "aux_next_channel_acc": float(aux_ch_acc),
        "aux_next_action_acc": float(aux_ac_acc),
    }


# ─── Training loop ──────────────────────────────────────────────────

def train_one_epoch(
    model: SEWS,
    dataloader: DataLoader,
    optimizer,
    scheduler,
    ew_loss_fn: EarlyWarningLoss,
    aux_loss_fn: AuxiliaryLoss,
    con_loss_fn: ContrastiveLoss,
    config: SEWSConfig,
    device: torch.device,
    epoch: int,
) -> dict:
    """Train for one epoch. Returns dict of average losses."""
    model.train()
    total_loss = 0.0
    total_ew = 0.0
    total_aux = 0.0
    total_con = 0.0
    n_batches = 0

    accum_steps = config.gradient_accumulation_steps
    optimizer.zero_grad()

    for batch_idx, batch in enumerate(dataloader):
        # Skip empty batches (interactions with no target turns)
        if batch.get("is_dummy", False):
            continue

        actor_ids = batch["actor_ids"].to(device)
        channel_ids = batch["channel_ids"].to(device)
        action_ids = batch["action_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        seq_lengths = batch["seq_lengths"].to(device)
        labels = batch["labels"].to(device)
        turn_n = batch["turn_n"].to(device)
        turn_N = batch["turn_N"].to(device)
        aux_channel = batch["aux_channel"].to(device)
        aux_action = batch["aux_action"].to(device)
        aux_mask = batch["aux_mask"].to(device)

        # Forward
        out = model(
            actor_ids, channel_ids, action_ids,
            batch["texts"], attention_mask, seq_lengths,
        )

        # ── Loss 1: Early-warning ──
        loss_ew = ew_loss_fn(out["risk_logits"], labels, turn_n, turn_N)

        # ── Loss 2: Auxiliary ──
        loss_aux = aux_loss_fn(
            out["aux_channel"], out["aux_action"],
            aux_channel, aux_action, aux_mask,
        )

        # ── Loss 3: Contrastive ──
        if "contrastive_anchor_idx" in batch:
            loss_con = con_loss_fn(
                projections=out["projections"],
                labels=labels,
                anchor_indices=batch["contrastive_anchor_idx"],
                positive_indices=batch["contrastive_positive_idx"],
                sample_to_interaction=batch["sample_to_interaction"],
            )
        else:
            loss_con = torch.tensor(0.0, device=device)

        # ── Combined loss (scaled for accumulation) ──
        loss = loss_ew + config.lambda_aux * loss_aux + config.lambda_con * loss_con
        loss = loss / accum_steps

        # Backward (accumulate gradients)
        loss.backward()

        total_loss += loss.item() * accum_steps
        total_ew += loss_ew.item()
        total_aux += loss_aux.item()
        total_con += loss_con.item()
        n_batches += 1

        # Step optimizer every accum_steps batches (or at end of epoch)
        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(dataloader):
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (batch_idx + 1) % 50 == 0:
            logger.info(
                "  Epoch %d  batch %d/%d  loss=%.4f  (ew=%.4f  aux=%.4f  con=%.4f)  lr=%.2e",
                epoch,
                batch_idx + 1,
                len(dataloader),
                loss.item() * accum_steps,
                loss_ew.item(),
                loss_aux.item(),
                loss_con.item(),
                optimizer.param_groups[0]["lr"],
            )

    return {
        "loss": total_loss / max(n_batches, 1),
        "loss_ew": total_ew / max(n_batches, 1),
        "loss_aux": total_aux / max(n_batches, 1),
        "loss_con": total_con / max(n_batches, 1),
    }


# ─── Single-fold training ─────────────────────────────────────────────

def train_fold(
    fold_idx: int,
    train_enc: list,
    val_enc: list,
    test_enc: list,
    config: SEWSConfig,
    device: torch.device,
) -> dict:
    """
    Train on one CV fold and return test-set metrics (including earliest
    detection).  The best checkpoint (by val macro-F1) is saved as
    ``<output_dir>/model_fold_<i>.pt``.
    """
    import csv

    tag = f"Fold {fold_idx + 1}/{config.n_folds}"
    logger.info("╔══ %s ══╗", tag)

    # ── Data loaders ─────────────────────────────────────────────────
    val_prefix_ds = SEWSDataset(val_enc)
    test_prefix_ds = SEWSDataset(test_enc)

    val_loader = DataLoader(
        val_prefix_ds,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=SEWSCollator(config.max_turns),
        num_workers=config.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_prefix_ds,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=SEWSCollator(config.max_turns),
        num_workers=config.num_workers,
        pin_memory=True,
    )

    train_interaction_ds = SEWSInteractionDataset(train_enc)
    train_loader = DataLoader(
        train_interaction_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=SEWSInteractionCollator(config.max_turns),
        num_workers=config.num_workers,
        pin_memory=True,
    )

    logger.info(
        "%s data — train interactions: %d, val samples: %d, test samples: %d",
        tag, len(train_interaction_ds), len(val_prefix_ds), len(test_prefix_ds),
    )

    # ── Model ────────────────────────────────────────────────────────
    model = SEWS(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model parameters: %d total, %d trainable", total_params, trainable_params)

    # ── Optimizer with dual learning rates ───────────────────────────
    encoder_params = [p for p in model.get_encoder_params() if p.requires_grad]
    non_encoder_params = [p for p in model.get_non_encoder_params() if p.requires_grad]

    param_groups = [{"params": non_encoder_params, "lr": config.base_lr}]
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": config.encoder_lr})

    optimizer = AdamW(param_groups, weight_decay=config.weight_decay)

    # ── Scheduler ────────────────────────────────────────────────────
    steps_per_epoch = math.ceil(len(train_loader) / config.gradient_accumulation_steps)
    total_steps = config.num_epochs * steps_per_epoch
    warmup_steps = int(config.warmup_fraction * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    logger.info("%s — total steps: %d, warmup: %d", tag, total_steps, warmup_steps)

    # ── Loss functions ───────────────────────────────────────────────
    ew_loss_fn = EarlyWarningLoss(alpha=config.alpha_ew)
    aux_loss_fn = AuxiliaryLoss()
    con_loss_fn = ContrastiveLoss(temperature=config.contrastive_temperature)

    # ── Training loop ────────────────────────────────────────────────
    best_val_f1 = 0.0
    best_epoch = 0
    fold_dir = os.path.join(config.output_dir, f"fold_{fold_idx}")
    os.makedirs(fold_dir, exist_ok=True)

    fold_model_path = os.path.join(fold_dir, "best_model.pt")
    metrics_csv_path = os.path.join(fold_dir, "training_metrics.csv")
    csv_header_written = False

    for epoch in range(1, config.num_epochs + 1):
        logger.info("═══ %s  Epoch %d / %d ═══", tag, epoch, config.num_epochs)

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            ew_loss_fn, aux_loss_fn, con_loss_fn,
            config, device, epoch,
        )
        logger.info(
            "Train — loss: %.4f  (ew: %.4f  aux: %.4f  con: %.4f)",
            train_metrics["loss"], train_metrics["loss_ew"],
            train_metrics["loss_aux"], train_metrics["loss_con"],
        )

        # Evaluate on val
        val_metrics = evaluate(model, val_loader, device, threshold=0.5)
        logger.info(
            "Val   — acc: %.4f  macro-F1: %.4f  ROC-AUC: %.4f  PR-AUC: %.4f",
            val_metrics["accuracy"], val_metrics["macro_f1"],
            val_metrics["roc_auc"], val_metrics["pr_auc"],
        )
        logger.info(
            "        Safe      — P: %.4f  R: %.4f  F1: %.4f",
            val_metrics["precision_safe"], val_metrics["recall_safe"], val_metrics["f1_safe"],
        )
        logger.info(
            "        Comprom.  — P: %.4f  R: %.4f  F1: %.4f",
            val_metrics["precision_compromised"], val_metrics["recall_compromised"],
            val_metrics["f1_compromised"],
        )
        logger.info(
            "        Aux heads — next-channel acc: %.4f  next-action acc: %.4f",
            val_metrics["aux_next_channel_acc"], val_metrics["aux_next_action_acc"],
        )

        # Save to CSV
        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        with open(metrics_csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not csv_header_written:
                writer.writeheader()
                csv_header_written = True
            writer.writerow(row)

        # Checkpoint best model
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "val_metrics": val_metrics,
            }, fold_model_path)
            logger.info("  ★ %s new best (macro-F1=%.4f) → %s", tag, best_val_f1, fold_model_path)

    logger.info("%s training complete. Best epoch: %d (macro-F1=%.4f)", tag, best_epoch, best_val_f1)

    # ── Load best model & tune threshold ─────────────────────────────
    checkpoint = torch.load(fold_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info("Loaded best checkpoint from epoch %d", checkpoint["epoch"])

    optimal_threshold = find_optimal_threshold(model, val_loader, device)

    # ── Test evaluation ──────────────────────────────────────────────
    test_metrics = evaluate(model, test_loader, device, threshold=optimal_threshold)
    logger.info("═══ %s Test Results (threshold=%.3f) ═══", tag, optimal_threshold)
    for k, v in test_metrics.items():
        logger.info("  %s: %.4f", k, v)

    earliest_metrics = earliest_detection_analysis(
        model, test_loader, device, optimal_threshold
    )
    logger.info("═══ %s Earliest Detection ═══", tag)
    for k, v in earliest_metrics.items():
        if isinstance(v, float):
            logger.info("  %s: %.4f", k, v)
        else:
            logger.info("  %s: %s", k, v)

    # Save per-fold results
    results_path = os.path.join(fold_dir, "test_results.txt")
    with open(results_path, "w") as f:
        f.write(f"threshold: {optimal_threshold}\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\n--- Earliest Detection ---\n")
        for k, v in earliest_metrics.items():
            f.write(f"{k}: {v}\n")

    # Merge all metrics for aggregation
    all_metrics = {"threshold": optimal_threshold}
    all_metrics.update(test_metrics)
    all_metrics.update({f"early_{k}": v for k, v in earliest_metrics.items()})
    return all_metrics


# ─── Main ────────────────────────────────────────────────────────────

def main(config: SEWSConfig):
    set_seed(config.seed)

    # Device
    if config.gpu_id is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{config.gpu_id}")
        logger.info("Using GPU %d: %s", config.gpu_id, torch.cuda.get_device_name(config.gpu_id))
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")

    # ── Load / preprocess data ───────────────────────────────────────
    if os.path.exists(config.processed_data_path):
        logger.info("Loading pre-processed data from %s", config.processed_data_path)
        with open(config.processed_data_path, "rb") as f:
            processed = pickle.load(f)
    else:
        logger.info("Pre-processing data...")
        config = preprocess_and_save(config)
        with open(config.processed_data_path, "rb") as f:
            processed = pickle.load(f)

    interactions = processed["interactions"]
    folds = processed["folds"]
    os.makedirs(config.output_dir, exist_ok=True)

    # ── K-fold cross-validation ──────────────────────────────────────
    import csv
    fold_results: list[dict] = []

    for fold_idx, fold_info in enumerate(folds):
        set_seed(config.seed)  # reset seed each fold for reproducibility

        train_raw = [interactions[i] for i in fold_info["train_ids"]]
        val_raw = [interactions[i] for i in fold_info["val_ids"]]
        test_raw = [interactions[i] for i in fold_info["test_ids"]]

        # Build vocabulary on training data only (no leakage)
        actor_to_idx, channel_to_idx, action_to_idx = build_vocabularies(train_raw)

        # Update config copy for this fold
        fold_config = copy.deepcopy(config)
        fold_config.actor_to_idx = actor_to_idx
        fold_config.channel_to_idx = channel_to_idx
        fold_config.action_to_idx = action_to_idx
        fold_config.actor_vocab_size = len(actor_to_idx)
        fold_config.channel_vocab_size = len(channel_to_idx)
        fold_config.action_vocab_size = len(action_to_idx)
        fold_config.update_vocab_dims()

        logger.info(
            "Fold %d — embedding dims: actor=%d, channel=%d, action=%d",
            fold_idx + 1, fold_config.actor_emb_dim,
            fold_config.channel_emb_dim, fold_config.action_emb_dim,
        )

        # Encode turns (val/test may contain unseen tokens → mapped to <UNK>=0)
        train_enc = encode_turns(train_raw, actor_to_idx, channel_to_idx, action_to_idx)
        val_enc = encode_turns(val_raw, actor_to_idx, channel_to_idx, action_to_idx)
        test_enc = encode_turns(test_raw, actor_to_idx, channel_to_idx, action_to_idx)

        metrics = train_fold(fold_idx, train_enc, val_enc, test_enc, fold_config, device)
        fold_results.append(metrics)

    # ── Aggregate results across folds ───────────────────────────────
    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║           %d-Fold Cross-Validation Results          ║", config.n_folds)
    logger.info("╚══════════════════════════════════════════════════╝")

    # Collect all numeric keys
    numeric_keys = [
        k for k in fold_results[0]
        if isinstance(fold_results[0][k], (int, float))
        and not isinstance(fold_results[0][k], bool)
    ]

    summary_rows = []
    for key in numeric_keys:
        values = [fr[key] for fr in fold_results if fr[key] is not None and not np.isnan(fr[key])]
        if values:
            mean = np.mean(values)
            std = np.std(values)
            logger.info("  %-30s  %.4f ± %.4f", key, mean, std)
            summary_rows.append({"metric": key, "mean": mean, "std": std,
                                 **{f"fold_{i}": fold_results[i].get(key) for i in range(len(folds))}})

    # Save aggregated CSV
    summary_csv_path = os.path.join(config.output_dir, "cv_summary.csv")
    if summary_rows:
        with open(summary_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        logger.info("CV summary saved to %s", summary_csv_path)


# ─── CLI ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train SEWS model")
    parser.add_argument("--config", type=str, help="Path to a JSON config file (CLI args override it)")
    parser.add_argument("--data_dir", type=str, help="Path to conversations directory")
    parser.add_argument("--processed_data_path", type=str, help="Path to save/load processed data")
    parser.add_argument("--output_dir", type=str, help="Output directory")
    parser.add_argument("--text_encoder_name", type=str, help="HF model name for text encoder")
    parser.add_argument("--num_epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--base_lr", type=float)
    parser.add_argument("--encoder_lr", type=float)
    parser.add_argument("--alpha_ew", type=float, help="Early-warning temporal weight alpha")
    parser.add_argument("--lambda_aux", type=float, help="Auxiliary loss weight")
    parser.add_argument("--lambda_con", type=float, help="Contrastive loss weight")
    parser.add_argument("--gpu_id", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seq_num_layers", type=int, help="Number of Transformer layers")
    parser.add_argument("--seq_num_heads", type=int, help="Number of attention heads")
    parser.add_argument("--turn_embedding_dim", type=int, help="d_z")
    parser.add_argument("--max_turns", type=int, help="T_max")
    parser.add_argument("--freeze_text_encoder", action="store_true")
    parser.add_argument("--no_freeze_text_encoder", action="store_true",
                        help="Unfreeze the text encoder (fine-tune it)")
    parser.add_argument("--use_lora", action="store_true",
                        help="Fine-tune text encoder with LoRA (requires peft)")
    parser.add_argument("--lora_r", type=int)
    parser.add_argument("--lora_alpha", type=int)
    parser.add_argument("--lora_dropout", type=float)
    parser.add_argument("--gradient_accumulation_steps", type=int)
    parser.add_argument("--n_folds", type=int, help="Number of CV folds (default 5)")
    parser.add_argument("--text_encode_batch_size", type=int,
                        help="Chunk size for encoding texts through the LM")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = SEWSConfig.from_json(args.config) if args.config else SEWSConfig()
    # store_true flags that default to False in argparse but may have a True
    # default in SEWSConfig — only apply them when explicitly set by the user.
    store_true_flags = {"use_lora", "freeze_text_encoder"}
    for key, value in vars(args).items():
        if key == "config":
            continue
        if key == "no_freeze_text_encoder" and value:
            cfg.freeze_text_encoder = False
            continue
        if key in store_true_flags and not value:
            continue  # not passed on CLI; preserve config default
        if value is not None:
            setattr(cfg, key, value)

    main(cfg)