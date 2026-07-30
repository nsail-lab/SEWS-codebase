#!/usr/bin/env python3
"""
SEWS Hyperparameter Search with Optuna.

Two-phase strategy:
  Phase A — Coarse screening: 3 epochs per trial, Bayesian (TPE) search,
            MedianPruner after epoch 1, parallelisable across GPUs.
  Phase B — Manual: take top-3 configs, run full 30-epoch training.

Usage (3 GPUs in parallel):
    python hparam_search.py --gpu_id 0 --n_trials 15 --study_name sews_hpsearch &
    python hparam_search.py --gpu_id 1 --n_trials 15 --study_name sews_hpsearch &
    python hparam_search.py --gpu_id 2 --n_trials 15 --study_name sews_hpsearch &

All three processes share the same SQLite study, so Optuna coordinates them.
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
    balanced_accuracy_score,
)

import optuna
from optuna.trial import TrialState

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


# ─── Utilities (duplicated from train.py for standalone use) ─────────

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
def evaluate_quick(model, dataloader, device, threshold=0.5):
    """Evaluate model and return the full set of classification metrics."""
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

    # ── Threshold-dependent metrics ──────────────────────────────────
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(
        labels, preds, average=None, labels=[0, 1], zero_division=0
    )
    prec_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )

    # ── Threshold-independent metrics ────────────────────────────────
    try:
        roc_auc = roc_auc_score(labels, probs)
    except ValueError:
        roc_auc = 0.0
    try:
        pr_auc = average_precision_score(labels, probs)
    except ValueError:
        pr_auc = 0.0

    # ── Auxiliary head accuracy ───────────────────────────────────────
    aux_mask = torch.cat(all_aux_mask).numpy().astype(bool)
    aux_ch_acc, aux_ac_acc = 0.0, 0.0
    if aux_mask.sum() > 0:
        aux_ch_acc = float((torch.cat(all_aux_ch_preds).numpy()[aux_mask] ==
                            torch.cat(all_aux_ch_labels).numpy()[aux_mask]).mean())
        aux_ac_acc = float((torch.cat(all_aux_ac_preds).numpy()[aux_mask] ==
                            torch.cat(all_aux_ac_labels).numpy()[aux_mask]).mean())

    return {
        # aggregate
        "macro_f1":          float(f1_mac),
        "macro_precision":   float(prec_mac),
        "macro_recall":      float(rec_mac),
        "accuracy":          float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        # threshold-independent
        "roc_auc":           roc_auc,
        "pr_auc":            pr_auc,
        # per-class: safe (0)
        "f1_safe":           float(f1_per[0]),
        "precision_safe":    float(prec_per[0]),
        "recall_safe":       float(rec_per[0]),
        # per-class: compromised (1)
        "f1_compromised":    float(f1_per[1]),
        "precision_compromised": float(prec_per[1]),
        "recall_compromised":    float(rec_per[1]),
        # auxiliary heads
        "aux_next_channel_acc": aux_ch_acc,
        "aux_next_action_acc":  aux_ac_acc,
    }


def train_one_epoch_quick(model, dataloader, optimizer, scheduler,
                          ew_loss_fn, aux_loss_fn, con_loss_fn,
                          config, device, accum_steps,
                          trial_number=-1, epoch=-1):
    """Training loop for one epoch with periodic logging."""
    model.train()
    optimizer.zero_grad()
    total_batches = len(dataloader)
    log_interval = max(min(total_batches // 5, 50), 1)  # log ~5x per epoch, at most every 50 batches

    for batch_idx, batch in enumerate(dataloader):
        if batch.get("is_dummy", False):
            continue

        out = model(
            batch["actor_ids"].to(device),
            batch["channel_ids"].to(device),
            batch["action_ids"].to(device),
            batch["texts"],
            batch["attention_mask"].to(device),
            batch["seq_lengths"].to(device),
        )

        loss_ew = ew_loss_fn(
            out["risk_logits"],
            batch["labels"].to(device),
            batch["turn_n"].to(device),
            batch["turn_N"].to(device),
        )
        loss_aux = aux_loss_fn(
            out["aux_channel"], out["aux_action"],
            batch["aux_channel"].to(device),
            batch["aux_action"].to(device),
            batch["aux_mask"].to(device),
        )
        if "contrastive_anchor_idx" in batch:
            loss_con = con_loss_fn(
                out["projections"],
                batch["labels"].to(device),
                batch["contrastive_anchor_idx"],
                batch["contrastive_positive_idx"],
                batch["sample_to_interaction"],
            )
        else:
            loss_con = torch.tensor(0.0, device=device)

        loss = (loss_ew + config.lambda_aux * loss_aux + config.lambda_con * loss_con) / accum_steps
        loss.backward()

        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == total_batches:
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (batch_idx + 1) % log_interval == 0:
            logger.info(
                "  Trial %d  epoch %d  batch %d/%d  loss=%.4f  (ew=%.4f  aux=%.4f  con=%.4f)",
                trial_number, epoch, batch_idx + 1, total_batches,
                loss.item() * accum_steps,
                loss_ew.item(), loss_aux.item(), loss_con.item(),
            )


# ─── Optuna objective ────────────────────────────────────────────────

def create_objective(train_enc, val_enc, base_config, device, epochs_per_trial):
    """Factory that creates an Optuna objective function."""

    val_ds = SEWSDataset(val_enc)
    val_loader = DataLoader(
        val_ds,
        batch_size=base_config.batch_size * 4,  # larger eval batch
        shuffle=False,
        collate_fn=SEWSCollator(base_config.max_turns),
        num_workers=2,
        pin_memory=True,
    )

    def objective(trial: optuna.Trial) -> float:
        # ── Sample hyperparameters ──
        config = copy.deepcopy(base_config)

        config.alpha_ew = trial.suggest_categorical("alpha_ew", [0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
        config.lambda_aux = trial.suggest_categorical("lambda_aux", [0.0, 0.1, 0.3, 0.5, 1.0])
        config.lambda_con = trial.suggest_categorical("lambda_con", [0.0, 0.05, 0.1, 0.3, 0.5])
        config.base_lr = trial.suggest_float("base_lr", 5e-5, 2e-3, log=True)
        config.encoder_lr = trial.suggest_float("encoder_lr", 1e-5, 1e-4, log=True)
        config.turn_embedding_dim = trial.suggest_categorical("turn_embedding_dim", [128, 256])
        config.seq_num_layers = trial.suggest_categorical("seq_num_layers", [2, 4, 6])
        config.seq_ffn_dim = trial.suggest_categorical("seq_ffn_dim", [512, 1024])
        config.seq_dropout = trial.suggest_categorical("seq_dropout", [0.05, 0.1, 0.2])
        config.contrastive_proj_dim = trial.suggest_categorical("contrastive_proj_dim", [64, 128])
        config.contrastive_temperature = trial.suggest_categorical("contrastive_temperature", [0.05, 0.07, 0.1])

        # Update dependent dims
        config.update_vocab_dims()

        set_seed(config.seed)

        # ── Build model ──
        try:
            model = SEWS(config).to(device)
        except Exception as e:
            logger.warning("Trial %d: model creation failed: %s", trial.number, e)
            raise optuna.TrialPruned()

        # ── Optimizer ──
        encoder_params = [p for p in model.get_encoder_params() if p.requires_grad]
        non_encoder_params = [p for p in model.get_non_encoder_params() if p.requires_grad]
        param_groups = [{"params": non_encoder_params, "lr": config.base_lr}]
        if encoder_params:
            param_groups.append({"params": encoder_params, "lr": config.encoder_lr})
        optimizer = AdamW(param_groups, weight_decay=config.weight_decay)

        # ── Data loader ──
        train_ds = SEWSInteractionDataset(train_enc)
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=SEWSInteractionCollator(config.max_turns),
            num_workers=2,
            pin_memory=True,
        )

        # ── Scheduler ──
        accum_steps = config.gradient_accumulation_steps
        steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
        total_steps = epochs_per_trial * steps_per_epoch
        warmup_steps = int(config.warmup_fraction * total_steps)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        # ── Losses ──
        ew_loss_fn = EarlyWarningLoss(alpha=config.alpha_ew)
        aux_loss_fn = AuxiliaryLoss()
        con_loss_fn = ContrastiveLoss(temperature=config.contrastive_temperature)

        # ── Train for N epochs ──
        for epoch in range(1, epochs_per_trial + 1):
            logger.info(
                "Trial %d  epoch %d/%d  starting  (lr=%.2e)",
                trial.number, epoch, epochs_per_trial, config.base_lr,
            )
            train_one_epoch_quick(
                model, train_loader, optimizer, scheduler,
                ew_loss_fn, aux_loss_fn, con_loss_fn,
                config, device, accum_steps,
                trial_number=trial.number, epoch=epoch,
            )

            val_metrics = evaluate_quick(model, val_loader, device)
            macro_f1 = val_metrics["macro_f1"]
            roc_auc  = val_metrics["roc_auc"]

            logger.info(
                "Trial %d  epoch %d/%d  "
                "macro-F1=%.4f  AUC=%.4f  PR-AUC=%.4f  "
                "rec-comp=%.4f  prec-comp=%.4f  "
                "aux-ch=%.4f  aux-ac=%.4f",
                trial.number, epoch, epochs_per_trial,
                macro_f1, roc_auc, val_metrics["pr_auc"],
                val_metrics["recall_compromised"], val_metrics["precision_compromised"],
                val_metrics["aux_next_channel_acc"], val_metrics["aux_next_action_acc"],
            )

            # Store every metric as user attributes for post-hoc analysis
            for key, value in val_metrics.items():
                trial.set_user_attr(f"ep{epoch}_{key}", value)
            if epoch == epochs_per_trial:
                for key, value in val_metrics.items():
                    trial.set_user_attr(f"final_{key}", value)

            # Report ROC-AUC to Optuna (threshold-independent; enables pruning)
            trial.report(roc_auc, epoch)
            if trial.should_prune():
                logger.info("Trial %d pruned at epoch %d", trial.number, epoch)
                raise optuna.TrialPruned()

        # Clean up GPU memory
        del model, optimizer, scheduler
        torch.cuda.empty_cache()

        return roc_auc

    return objective


# ─── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SEWS hyperparameter search")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to a model JSON config file (e.g. configs/roberta_base.json)")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--n_trials", type=int, default=15,
                        help="Number of trials for this process")
    parser.add_argument("--epochs_per_trial", type=int, default=3)
    parser.add_argument("--study_name", type=str, default=None,
                        help="Optuna study name. Defaults to hpsearch_<model_short_name>")
    parser.add_argument("--storage", type=str, default=None,
                        help="Optuna storage URL. Default: sqlite:///<output_dir>/<study_name>.db")
    args = parser.parse_args()

    # ── Config: load from JSON, then restore vocab fields from pickle ──
    config = SEWSConfig.from_json(args.config)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    logger.info("Model: %s", config.text_encoder_name)

    logger.info("Loading data from %s", config.processed_data_path)
    with open(config.processed_data_path, "rb") as f:
        processed = pickle.load(f)

    interactions = processed["interactions"]
    folds = processed["folds"]

    # Use fold 0 for hparam search (searching over all folds is too expensive)
    fold_info = folds[0]
    train_raw = [interactions[i] for i in fold_info["train_ids"]]
    val_raw = [interactions[i] for i in fold_info["val_ids"]]

    # Build vocab on train only
    actor_to_idx, channel_to_idx, action_to_idx = build_vocabularies(train_raw)
    config.actor_to_idx = actor_to_idx
    config.channel_to_idx = channel_to_idx
    config.action_to_idx = action_to_idx
    config.actor_vocab_size = len(actor_to_idx)
    config.channel_vocab_size = len(channel_to_idx)
    config.action_vocab_size = len(action_to_idx)
    config.update_vocab_dims()

    # Encode
    train_enc = encode_turns(train_raw, actor_to_idx, channel_to_idx, action_to_idx)
    val_enc = encode_turns(val_raw, actor_to_idx, channel_to_idx, action_to_idx)
    logger.info("Hparam search using fold 0: train=%d, val=%d interactions",
                len(train_enc), len(val_enc))

    # ── Study name defaults to model short name ───────────────────────
    model_short = config.text_encoder_name.split("/")[-1]
    study_name = args.study_name or f"hpsearch_{model_short}"

    # ── Optuna storage ────────────────────────────────────────────────
    os.makedirs(config.output_dir, exist_ok=True)
    if args.storage is None:
        db_path = os.path.join(config.output_dir, f"{study_name}.db")
        storage = f"sqlite:///{db_path}"
    else:
        storage = args.storage

    # ── Create or load study ──────────────────────────────────────────
    # Objective: ROC-AUC (threshold-independent; more informative than macro-F1
    # for early-detection tasks where λ_aux / λ_con may improve separability
    # without shifting the F1-optimal threshold).  All metrics are also stored
    # as trial user_attrs for post-hoc analysis in hparam_analysis.ipynb.
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=1,
        ),
        sampler=optuna.samplers.TPESampler(seed=config.seed + args.gpu_id),
    )

    objective = create_objective(train_enc, val_enc, config, device, args.epochs_per_trial)

    logger.info("Starting %d trials on GPU %d  (study: %s)", args.n_trials, args.gpu_id, study_name)
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)

    # ── Report results ────────────────────────────────────────────────
    logger.info("\n═══ Search Complete ═══")
    logger.info("Total trials: %d", len(study.trials))
    pruned = len([t for t in study.trials if t.state == TrialState.PRUNED])
    complete = len([t for t in study.trials if t.state == TrialState.COMPLETE])
    logger.info("Completed: %d, Pruned: %d", complete, pruned)

    trials_sorted = sorted(
        [t for t in study.trials if t.state == TrialState.COMPLETE],
        key=lambda t: t.value,
        reverse=True,
    )

    logger.info("\n── Top 10 Trials (sorted by ROC-AUC) ──")
    for i, trial in enumerate(trials_sorted[:10]):
        f1_str = f"  macro-F1={trial.user_attrs.get('final_macro_f1', float('nan')):.4f}" \
                 if 'final_macro_f1' in trial.user_attrs else ""
        logger.info(
            "  #%d  Trial %d  ROC-AUC=%.4f%s  params: %s",
            i + 1, trial.number, trial.value, f1_str, trial.params,
        )

    # ── Save best config as a ready-to-use JSON ───────────────────────
    if trials_sorted:
        best = trials_sorted[0]
        logger.info("\n── Best Trial: %d  ROC-AUC=%.4f ──", best.number, best.value)

        best_config = copy.deepcopy(config)
        for k, v in best.params.items():
            setattr(best_config, k, v)

        best_json_path = os.path.join(config.output_dir, f"{study_name}_best.json")
        best_config.to_json(best_json_path)
        logger.info("Best config saved to %s", best_json_path)
        logger.info("Run full training with:")
        logger.info("  python train.py --config %s", best_json_path)

        # Human-readable results summary
        results_path = os.path.join(config.output_dir, f"{study_name}_results.txt")
        with open(results_path, "w") as f:
            f.write(f"Model: {config.text_encoder_name}\n")
            f.write(f"Study: {study_name}\n\n")
            f.write("Top 10 trials (sorted by ROC-AUC):\n")
            for i, trial in enumerate(trials_sorted[:10]):
                f1 = trial.user_attrs.get('final_macro_f1', float('nan'))
                f.write(f"  #{i+1}  Trial {trial.number}  ROC-AUC={trial.value:.4f}  macro-F1={f1:.4f}  {trial.params}\n")
            f.write(f"\nBest config saved to: {best_json_path}\n")
            f.write(f"Train command: python train.py --config {best_json_path}\n")
        logger.info("Results summary saved to %s", results_path)


if __name__ == "__main__":
    main()