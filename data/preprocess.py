"""
Data preprocessing for SEWS.

Walks the conversation directory, loads JSON files, builds vocabularies,
performs interaction-level stratified splits, and saves a processed pickle.
"""
import os
import json
import pickle
import logging
import hashlib
from pathlib import Path
from collections import Counter
from typing import List, Dict, Tuple, Any

import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SEWSConfig

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─── helpers ─────────────────────────────────────────────────────────

def _stable_id(path: str) -> str:
    """Create a deterministic interaction ID from its file path."""
    return hashlib.md5(path.encode()).hexdigest()[:12]


def load_conversations(data_dir: str) -> List[Dict[str, Any]]:
    """
    Recursively walk *data_dir* and load every JSON file.

    Label is derived from the `state` field of the last turn (case-insensitive):
      - "safe"        → label 0
      - "compromised" → label 1
      - anything else → skipped

    Returns a list of dicts, each with keys:
        interaction_id, label, turns, file_path
    """
    interactions = []
    skipped = 0
    for dirpath, _, filenames in os.walk(data_dir):
        for fname in sorted(filenames):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    turns = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.warning("Skipping %s: %s", fpath, exc)
                skipped += 1
                continue
            if not isinstance(turns, list):
                logger.debug("Skipping %s: not a conversation list", fpath)
                skipped += 1
                continue
            if not turns:
                logger.warning("Skipping %s: empty conversation", fpath)
                skipped += 1
                continue
            final_state = str(turns[-1].get("state", "")).strip().lower()
            if final_state == "safe":
                label = 0
            elif final_state == "compromised":
                label = 1
            else:
                logger.debug("Skipping %s: unrecognised final state %r", fpath, final_state)
                skipped += 1
                continue
            interactions.append({
                "interaction_id": _stable_id(fpath),
                "label": label,
                "turns": turns,
                "file_path": fpath,
            })
    logger.info(
        "Loaded %d interactions  (safe=%d, compromised=%d, skipped=%d)",
        len(interactions),
        sum(1 for i in interactions if i["label"] == 0),
        sum(1 for i in interactions if i["label"] == 1),
        skipped,
    )
    return interactions


def filter_rare_tokens(
    interactions: List[Dict],
    min_channel_count: int = 5,
    min_action_count: int = 5,
) -> List[Dict]:
    """
    Remove conversations that contain any channel or action whose total
    occurrence count (across ALL conversations) is below the threshold.
    """
    # Count global occurrences
    channel_counter: Counter = Counter()
    action_counter: Counter = Counter()
    for inter in interactions:
        for turn in inter["turns"]:
            channel_counter[str(turn.get("channel", "<UNK>"))] += 1
            action_counter[str(turn.get("action", "<UNK>"))] += 1

    rare_channels = {c for c, n in channel_counter.items() if n < min_channel_count}
    rare_actions = {a for a, n in action_counter.items() if n < min_action_count}

    if rare_channels:
        logger.info("Rare channels (count<%d): %s", min_channel_count, rare_channels)
    if rare_actions:
        logger.info("Rare actions  (count<%d): %s", min_action_count, rare_actions)

    filtered = []
    for inter in interactions:
        dominated = False
        for turn in inter["turns"]:
            if str(turn.get("channel", "<UNK>")) in rare_channels:
                dominated = True
                break
            if str(turn.get("action", "<UNK>")) in rare_actions:
                dominated = True
                break
        if not dominated:
            filtered.append(inter)

    n_removed = len(interactions) - len(filtered)
    logger.info(
        "Filtered rare tokens: kept %d, removed %d (safe=%d, compromised=%d remaining)",
        len(filtered), n_removed,
        sum(1 for i in filtered if i["label"] == 0),
        sum(1 for i in filtered if i["label"] == 1),
    )
    return filtered


def balanced_sample(
    interactions: List[Dict],
    max_conversations: int,
    seed: int = 42,
) -> List[Dict]:
    """
    Balanced down-sample to *max_conversations* (half safe, half compromised).
    If a class has fewer samples than its quota, keep all and give the
    remainder to the other class.
    """
    if max_conversations <= 0 or len(interactions) <= max_conversations:
        return interactions

    rng = np.random.RandomState(seed)

    safe = [i for i in interactions if i["label"] == 0]
    comp = [i for i in interactions if i["label"] == 1]

    per_class = max_conversations // 2
    # If one class is smaller, give surplus quota to the other
    if len(safe) < per_class:
        n_safe = len(safe)
        n_comp = min(len(comp), max_conversations - n_safe)
    elif len(comp) < per_class:
        n_comp = len(comp)
        n_safe = min(len(safe), max_conversations - n_comp)
    else:
        n_safe = per_class
        n_comp = max_conversations - n_safe  # handles odd max_conversations

    safe_sample = [safe[i] for i in rng.choice(len(safe), n_safe, replace=False)]
    comp_sample = [comp[i] for i in rng.choice(len(comp), n_comp, replace=False)]
    sampled = safe_sample + comp_sample
    rng.shuffle(sampled)

    logger.info(
        "Balanced sample: %d total (safe=%d, compromised=%d)",
        len(sampled), n_safe, n_comp,
    )
    return sampled


def build_vocabularies(interactions: List[Dict]) -> Tuple[Dict, Dict, Dict]:
    """
    Build token→index maps for actor, channel, action.
    Index 0 is reserved for <UNK>.
    """
    actor_counter: Counter = Counter()
    channel_counter: Counter = Counter()
    action_counter: Counter = Counter()

    for inter in interactions:
        for turn in inter["turns"]:
            actor_val = turn.get("actor", "<UNK>")
            channel_val = turn.get("channel", "<UNK>")
            action_val = turn.get("action", "<UNK>")
            # Coerce to string in case a field is unexpectedly non-string
            actor_str = str(actor_val) if not isinstance(actor_val, str) else actor_val
            channel_str = str(channel_val) if not isinstance(channel_val, str) else channel_val
            action_str = str(action_val) if not isinstance(action_val, str) else action_val
            actor_counter[actor_str] += 1
            channel_counter[channel_str] += 1
            action_counter[action_str] += 1

    def _make_vocab(counter: Counter) -> Dict[str, int]:
        vocab = {"<UNK>": 0}
        for idx, key in enumerate(sorted(counter.keys()), start=1):
            if key != "<UNK>":
                vocab[key] = idx
        return vocab

    actor_to_idx = _make_vocab(actor_counter)
    channel_to_idx = _make_vocab(channel_counter)
    action_to_idx = _make_vocab(action_counter)

    logger.info("Vocab sizes — actor: %d, channel: %d, action: %d",
                len(actor_to_idx), len(channel_to_idx), len(action_to_idx))
    for name, counter in [("actor", actor_counter), ("channel", channel_counter), ("action", action_counter)]:
        for value, count in sorted(counter.items(), key=lambda x: -x[1]):
            logger.info("  %-10s  %-30r  count=%d", name, value, count)
    return actor_to_idx, channel_to_idx, action_to_idx


def generate_cv_folds(
    interactions: List[Dict],
    n_folds: int = 5,
    val_ratio: float = 0.125,
    seed: int = 42,
) -> List[Dict[str, List[int]]]:
    """
    Generate *n_folds* stratified CV folds.

    For each fold the held-out 1/k portion is the test set.  The remaining
    (k-1)/k portion is further split into train and val (val_ratio is
    relative to the train+val portion).

    Returns a list of dicts, each with keys: train_ids, val_ids, test_ids.
    """
    labels = [i["label"] for i in interactions]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    folds = []
    for fold_idx, (train_val_ids, test_ids) in enumerate(skf.split(range(len(interactions)), labels)):
        train_val_labels = [labels[i] for i in train_val_ids]
        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=val_ratio,
            stratify=train_val_labels,
            random_state=seed,
        )
        folds.append({
            "train_ids": train_ids.tolist(),
            "val_ids": val_ids.tolist(),
            "test_ids": test_ids.tolist(),
        })
        n_tr = len(train_ids)
        n_va = len(val_ids)
        n_te = len(test_ids)
        logger.info(
            "Fold %d/%d — train: %d, val: %d, test: %d",
            fold_idx + 1, n_folds, n_tr, n_va, n_te,
        )

    return folds


def encode_turns(
    interactions: List[Dict],
    actor_to_idx: Dict[str, int],
    channel_to_idx: Dict[str, int],
    action_to_idx: Dict[str, int],
) -> List[Dict]:
    """
    Replace string fields with integer indices and extract target-turn positions.
    Also extracts auxiliary labels (next attacker channel / action).
    """
    encoded = []
    for inter in interactions:
        turns = inter["turns"]
        enc_turns = []
        target_positions = []  # indices of target turns

        for idx, turn in enumerate(turns):
            actor_str = turn.get("actor", "<UNK>")
            channel_str = turn.get("channel", "<UNK>")
            action_str = turn.get("action", "<UNK>")
            text = turn.get("message", None)  # may be None
            # Coerce to string for safety
            if not isinstance(actor_str, str):
                actor_str = str(actor_str)
            if not isinstance(channel_str, str):
                channel_str = str(channel_str)
            if not isinstance(action_str, str):
                action_str = str(action_str)
            if text is not None and not isinstance(text, str):
                text = str(text)

            enc_turns.append({
                "actor_idx": actor_to_idx.get(actor_str, 0),
                "channel_idx": channel_to_idx.get(channel_str, 0),
                "action_idx": action_to_idx.get(action_str, 0),
                "text": text if text else None,
                "actor_str": actor_str,
            })
            if actor_str == "target":
                target_positions.append(idx)

        # Build auxiliary labels for each target turn
        # For target turn at position idx, find next attacker turn after idx
        aux_labels = []
        for t_pos in target_positions:
            next_attacker_channel = None
            next_attacker_action = None
            for future_idx in range(t_pos + 1, len(turns)):
                if turns[future_idx].get("actor") == "attacker":
                    next_attacker_channel = channel_to_idx.get(
                        turns[future_idx].get("channel", "<UNK>"), 0
                    )
                    next_attacker_action = action_to_idx.get(
                        turns[future_idx].get("action", "<UNK>"), 0
                    )
                    break
            aux_labels.append({
                "next_channel": next_attacker_channel,  # None if no subsequent attacker turn
                "next_action": next_attacker_action,
            })

        encoded.append({
            "interaction_id": inter["interaction_id"],
            "label": inter["label"],
            "turns": enc_turns,
            "target_positions": target_positions,
            "aux_labels": aux_labels,
            "file_path": inter["file_path"],
        })
    return encoded


def preprocess_and_save(config: SEWSConfig) -> SEWSConfig:
    """
    Preprocessing pipeline: load → filter → sample → generate CV folds.

    Vocabulary building and turn encoding are **not** done here; they happen
    per-fold in the training script so that the vocabulary is derived from
    the training portion only (no information leakage).
    """
    # 1. Load raw data
    interactions = load_conversations(config.data_dir)
    if not interactions:
        raise RuntimeError(f"No conversations found in {config.data_dir}")

    # 2. Filter conversations with rare channels / actions
    interactions = filter_rare_tokens(
        interactions, config.min_channel_count, config.min_action_count
    )

    # 3. Balanced down-sample
    interactions = balanced_sample(
        interactions, config.max_conversations, config.split_seed
    )

    # 4. Generate stratified k-fold indices
    folds = generate_cv_folds(
        interactions, config.n_folds, config.val_ratio, config.split_seed
    )

    # 5. Save
    processed = {
        "config": config,
        "interactions": interactions,
        "folds": folds,
    }
    os.makedirs(os.path.dirname(config.processed_data_path), exist_ok=True)
    with open(config.processed_data_path, "wb") as f:
        pickle.dump(processed, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved processed data to %s", config.processed_data_path)

    return config


if __name__ == "__main__":
    cfg = SEWSConfig()
    preprocess_and_save(cfg)