#!/usr/bin/env python3
"""
SEWS Evaluation Script.

Loads a trained checkpoint and evaluates on the test set with:
  - Threshold search on validation set (maximise macro-F1)
  - Per-class precision / recall / F1
  - Earliest-turn detection analysis for compromised interactions
  - Auxiliary head accuracy (next channel / action)
"""
import os
import sys
import copy
import pickle
import logging
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    classification_report,
    confusion_matrix,
)

from config import SEWSConfig
from data.preprocess import build_vocabularies, encode_turns
from data.dataset import SEWSDataset
from data.collate import SEWSCollator
from model.sews import SEWS

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


@torch.no_grad()
def collect_predictions(model, dataloader, device):
    """Run model on all batches and collect outputs."""
    model.eval()
    results = {
        "risk_logits": [],
        "labels": [],
        "turn_n": [],
        "turn_N": [],
        "interaction_ids": [],
        "aux_channel_preds": [],
        "aux_action_preds": [],
        "aux_channel_labels": [],
        "aux_action_labels": [],
        "aux_mask": [],
    }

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

        results["risk_logits"].append(out["risk_logits"].cpu())
        results["labels"].append(batch["labels"])
        results["turn_n"].append(batch["turn_n"])
        results["turn_N"].append(batch["turn_N"])
        results["interaction_ids"].extend(batch["interaction_ids"])
        results["aux_channel_preds"].append(out["aux_channel"].argmax(dim=-1).cpu())
        results["aux_action_preds"].append(out["aux_action"].argmax(dim=-1).cpu())
        results["aux_channel_labels"].append(batch["aux_channel"])
        results["aux_action_labels"].append(batch["aux_action"])
        results["aux_mask"].append(batch["aux_mask"])

    for key in ["risk_logits", "labels", "turn_n", "turn_N",
                "aux_channel_preds", "aux_action_preds",
                "aux_channel_labels", "aux_action_labels", "aux_mask"]:
        results[key] = torch.cat(results[key]).numpy()

    return results


def search_threshold(logits, labels):
    """Find threshold maximising macro-F1."""
    probs = 1.0 / (1.0 + np.exp(-logits))
    best_f1, best_th = 0.0, 0.5
    for th in np.arange(0.05, 0.96, 0.01):
        preds = (probs >= th).astype(int)
        f1 = f1_score(labels, preds, average="macro")
        if f1 > best_f1:
            best_f1, best_th = f1, th
    return best_th, best_f1


def earliest_detection_analysis(results, threshold):
    """
    For compromised interactions, find the earliest target turn where the
    model raises an alert (ŷ >= threshold).
    """
    probs = 1.0 / (1.0 + np.exp(-results["risk_logits"]))
    interaction_ids = results["interaction_ids"]
    labels = results["labels"]
    turn_n = results["turn_n"]
    turn_N = results["turn_N"]

    # Group by interaction
    from collections import defaultdict
    interactions = defaultdict(list)
    for i in range(len(interaction_ids)):
        if labels[i] == 1:  # compromised only
            interactions[interaction_ids[i]].append({
                "n": turn_n[i],
                "N": turn_N[i],
                "prob": probs[i],
            })

    detection_ratios = []
    detected_count = 0
    for iid, samples in interactions.items():
        samples_sorted = sorted(samples, key=lambda x: x["n"])
        N = samples_sorted[0]["N"]
        first_alert = None
        for s in samples_sorted:
            if s["prob"] >= threshold:
                first_alert = s["n"]
                break
        if first_alert is not None:
            detection_ratios.append(first_alert / N)
            detected_count += 1

    total = len(interactions)
    logger.info("Earliest detection analysis (compromised interactions):")
    logger.info("  Total: %d, Detected: %d (%.1f%%)", total, detected_count,
                100 * detected_count / max(total, 1))
    if detection_ratios:
        logger.info("  Mean earliest detection ratio (n/N): %.3f", np.mean(detection_ratios))
        logger.info("  Median earliest detection ratio: %.3f", np.median(detection_ratios))
        for q in [0.25, 0.50, 0.75]:
            logger.info("  Percentile %.0f%%: %.3f", q * 100, np.percentile(detection_ratios, q * 100))


def evaluate_fold(fold_idx, checkpoint_path, interactions, fold_info, base_config, device, batch_size):
    """Evaluate a single fold. Returns a metrics dict."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    train_raw = [interactions[i] for i in fold_info["train_ids"]]
    val_raw = [interactions[i] for i in fold_info["val_ids"]]
    test_raw = [interactions[i] for i in fold_info["test_ids"]]

    # Build vocab on train (must match training)
    actor_to_idx, channel_to_idx, action_to_idx = build_vocabularies(train_raw)
    val_enc = encode_turns(val_raw, actor_to_idx, channel_to_idx, action_to_idx)
    test_enc = encode_turns(test_raw, actor_to_idx, channel_to_idx, action_to_idx)

    collator = SEWSCollator(config.max_turns)
    val_ds = SEWSDataset(val_enc)
    test_ds = SEWSDataset(test_enc)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collator, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             collate_fn=collator, num_workers=4)

    model = SEWS(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info("Fold %d: loaded model from epoch %d", fold_idx + 1, checkpoint["epoch"])

    # Threshold search on val
    val_results = collect_predictions(model, val_loader, device)
    threshold, val_f1 = search_threshold(val_results["risk_logits"], val_results["labels"])
    logger.info("Fold %d: optimal threshold: %.3f (val macro-F1: %.4f)", fold_idx + 1, threshold, val_f1)

    # Test evaluation
    test_results = collect_predictions(model, test_loader, device)
    probs = 1.0 / (1.0 + np.exp(-test_results["risk_logits"]))
    preds = (probs >= threshold).astype(int)
    labels = test_results["labels"]

    logger.info("\n═══ Fold %d Test Results ═══", fold_idx + 1)
    logger.info("Threshold: %.3f", threshold)
    logger.info("Accuracy: %.4f", accuracy_score(labels, preds))
    logger.info("\nClassification Report:\n%s",
                classification_report(labels, preds, target_names=["safe", "compromised"]))
    logger.info("Confusion Matrix:\n%s", confusion_matrix(labels, preds))

    aux_mask = test_results["aux_mask"].astype(bool)
    if aux_mask.sum() > 0:
        ch_acc = float((test_results["aux_channel_preds"][aux_mask] ==
                        test_results["aux_channel_labels"][aux_mask]).mean())
        ac_acc = float((test_results["aux_action_preds"][aux_mask] ==
                        test_results["aux_action_labels"][aux_mask]).mean())
        logger.info("\nAuxiliary head accuracy:")
        logger.info("  Next-channel: %.4f", ch_acc)
        logger.info("  Next-action:  %.4f", ac_acc)
    else:
        ch_acc, ac_acc = 0.0, 0.0

    earliest_detection_analysis(test_results, threshold)

    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(
        labels, preds, average=None, labels=[0, 1], zero_division=0
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_m,
        "macro_precision": prec_m,
        "macro_recall": rec_m,
        "f1_safe": f1_per[0],
        "f1_compromised": f1_per[1],
        "aux_next_channel_acc": ch_acc,
        "aux_next_action_acc": ac_acc,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SEWS model (k-fold)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Training output dir containing fold_0/, fold_1/, ... sub-dirs")
    parser.add_argument("--processed_data_path", type=str, default=None)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    # Discover folds from output dir
    fold_dirs = sorted(
        [d for d in os.listdir(args.output_dir)
         if d.startswith("fold_") and os.path.isdir(os.path.join(args.output_dir, d))]
    )
    if not fold_dirs:
        logger.error("No fold_* directories found in %s", args.output_dir)
        return

    # Load first checkpoint to get config, then load processed data
    first_ckpt = torch.load(
        os.path.join(args.output_dir, fold_dirs[0], "best_model.pt"),
        map_location=device, weights_only=False,
    )
    config = first_ckpt["config"]
    del first_ckpt

    data_path = args.processed_data_path or config.processed_data_path
    logger.info("Loading processed data from %s", data_path)
    with open(data_path, "rb") as f:
        processed = pickle.load(f)

    interactions = processed["interactions"]
    folds = processed["folds"]

    # Evaluate each fold
    fold_results = []
    for fold_idx, fold_dir_name in enumerate(fold_dirs):
        ckpt_path = os.path.join(args.output_dir, fold_dir_name, "best_model.pt")
        if not os.path.exists(ckpt_path):
            logger.warning("Skipping %s: no best_model.pt found", fold_dir_name)
            continue
        metrics = evaluate_fold(
            fold_idx, ckpt_path, interactions, folds[fold_idx],
            config, device, args.batch_size,
        )
        fold_results.append(metrics)

    # Aggregate
    if fold_results:
        logger.info("\n╔══════════════════════════════════════════╗")
        logger.info("║     %d-Fold Evaluation Summary            ║", len(fold_results))
        logger.info("╚══════════════════════════════════════════╝")
        numeric_keys = [k for k in fold_results[0] if isinstance(fold_results[0][k], (int, float))]
        for key in numeric_keys:
            values = [r[key] for r in fold_results]
            logger.info("  %-30s  %.4f ± %.4f", key, np.mean(values), np.std(values))


if __name__ == "__main__":
    main()
