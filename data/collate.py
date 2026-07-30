"""
Custom collation for SEWS batches.

Handles:
  - Padding turn sequences to the longest in the batch
  - Building causal attention masks
  - Preparing auxiliary label masks (exclude last target turn)
  - Sampling contrastive pairs within interactions
"""
import random
from typing import Dict, List, Any, Optional

import torch


class SEWSCollator:
    """
    Collates a list of sample dicts (from SEWSDataset) into a batched dict
    suitable for the SEWS forward pass.

    Returned keys
    ─────────────
    actor_ids       : LongTensor  [B, T_pad]
    channel_ids     : LongTensor  [B, T_pad]
    action_ids      : LongTensor  [B, T_pad]
    texts           : list[list[str|None]]   B × T_pad  (ragged; None for padding)
    seq_lengths     : LongTensor  [B]
    attention_mask  : BoolTensor  [B, T_pad]  (True = keep, False = pad)
    labels          : LongTensor  [B]
    turn_n          : LongTensor  [B]         1-based target-turn index
    turn_N          : LongTensor  [B]         total target turns in source interaction
    aux_channel     : LongTensor  [B]         next-channel label (-1 if invalid)
    aux_action      : LongTensor  [B]         next-action label  (-1 if invalid)
    aux_mask        : BoolTensor  [B]         True where aux labels are valid
    interaction_ids : list[str]   [B]
    """

    def __init__(self, max_turns: int = 64):
        self.max_turns = max_turns

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)

        # Determine padded length (capped at max_turns)
        lengths = [min(len(s["turns"]), self.max_turns) for s in batch]
        T_pad = max(lengths)

        actor_ids = torch.zeros(B, T_pad, dtype=torch.long)
        channel_ids = torch.zeros(B, T_pad, dtype=torch.long)
        action_ids = torch.zeros(B, T_pad, dtype=torch.long)
        attention_mask = torch.zeros(B, T_pad, dtype=torch.bool)
        texts: List[List[Optional[str]]] = []

        labels = torch.zeros(B, dtype=torch.long)
        turn_n = torch.zeros(B, dtype=torch.long)
        turn_N = torch.zeros(B, dtype=torch.long)
        aux_channel = torch.full((B,), -1, dtype=torch.long)
        aux_action = torch.full((B,), -1, dtype=torch.long)
        aux_mask = torch.zeros(B, dtype=torch.bool)
        interaction_ids: List[str] = []

        for i, sample in enumerate(batch):
            turns = sample["turns"]
            L = lengths[i]
            # If conversation is longer than max_turns, take the LAST max_turns turns
            # (to preserve the most recent context including the target turn)
            if len(turns) > self.max_turns:
                turns = turns[-self.max_turns:]

            row_texts: List[Optional[str]] = []
            for t in range(T_pad):
                if t < L:
                    turn = turns[t]
                    actor_ids[i, t] = turn["actor_idx"]
                    channel_ids[i, t] = turn["channel_idx"]
                    action_ids[i, t] = turn["action_idx"]
                    attention_mask[i, t] = True
                    row_texts.append(turn["text"])  # may be None
                else:
                    row_texts.append(None)
            texts.append(row_texts)

            labels[i] = sample["label"]
            turn_n[i] = sample["n"]
            turn_N[i] = sample["N"]

            if sample["aux_channel"] is not None:
                aux_channel[i] = sample["aux_channel"]
                aux_action[i] = sample["aux_action"]
                aux_mask[i] = True

            interaction_ids.append(sample["interaction_id"])

        return {
            "actor_ids": actor_ids,
            "channel_ids": channel_ids,
            "action_ids": action_ids,
            "texts": texts,
            "seq_lengths": torch.tensor(lengths, dtype=torch.long),
            "attention_mask": attention_mask,
            "labels": labels,
            "turn_n": turn_n,
            "turn_N": turn_N,
            "aux_channel": aux_channel,
            "aux_action": aux_action,
            "aux_mask": aux_mask,
            "interaction_ids": interaction_ids,
        }


class SEWSInteractionCollator:
    """
    Collates interaction-level data.

    For each interaction we randomly sample *two* target-turn prefixes
    (for the contrastive objective) plus one randomly chosen target-turn
    prefix for the risk + auxiliary losses.

    If an interaction has only one target turn, the contrastive pair
    degenerates to (same, same) — handled gracefully by the loss.
    """

    def __init__(self, max_turns: int = 64):
        self.max_turns = max_turns

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Returns the same structure as SEWSCollator but with additional
        contrastive-pair information.

        Extra keys:
            contrastive_anchor_idx : list[int]  — index into the expanded samples for anchor
            contrastive_positive_idx : list[int] — index into the expanded samples for positive
        """
        expanded_samples = []
        contrastive_anchors = []
        contrastive_positives = []

        for inter in batch:
            target_positions = inter["target_positions"]
            N = len(target_positions)
            turns = inter["turns"]
            label = inter["label"]
            iid = inter["interaction_id"]
            aux_labels = inter["aux_labels"]

            # Skip interactions with no target turns (can't produce samples)
            if N == 0:
                continue

            # Choose two distinct target turn indices for contrastive pair
            if N >= 2:
                pair = random.sample(range(N), 2)
            else:
                pair = [0, 0]

            anchor_global = len(expanded_samples) + pair[0]
            positive_global = len(expanded_samples) + pair[1]

            # Expand all target-turn prefixes for this interaction
            for n_idx in range(N):
                t_pos = target_positions[n_idx]
                prefix = turns[: t_pos + 1]
                if len(prefix) > self.max_turns:
                    prefix = prefix[-self.max_turns:]

                expanded_samples.append({
                    "interaction_id": iid,
                    "label": label,
                    "turns": prefix,
                    "n": n_idx + 1,
                    "N": N,
                    "aux_channel": aux_labels[n_idx]["next_channel"],
                    "aux_action": aux_labels[n_idx]["next_action"],
                    "all_target_positions": target_positions,
                })

            contrastive_anchors.append(anchor_global)
            contrastive_positives.append(positive_global)

        # Guard against empty batch (all interactions had 0 target turns)
        if not expanded_samples:
            # Return a minimal empty-like batch
            collator = SEWSCollator(max_turns=self.max_turns)
            # Create one dummy sample to avoid downstream errors
            dummy = {
                "interaction_id": "dummy",
                "label": 0,
                "turns": [{"actor_idx": 0, "channel_idx": 0, "action_idx": 0, "text": None}],
                "n": 1, "N": 1,
                "aux_channel": None, "aux_action": None,
                "all_target_positions": [0],
            }
            collated = collator([dummy])
            collated["contrastive_anchor_idx"] = []
            collated["contrastive_positive_idx"] = []
            collated["sample_to_interaction"] = []
            collated["is_dummy"] = True
            return collated

            contrastive_anchors.append(anchor_global)
            contrastive_positives.append(positive_global)

        # Now collate the expanded samples using the standard collator logic
        collator = SEWSCollator(max_turns=self.max_turns)
        collated = collator(expanded_samples)

        # Add contrastive indices
        collated["contrastive_anchor_idx"] = contrastive_anchors
        collated["contrastive_positive_idx"] = contrastive_positives

        # Map each expanded sample back to its interaction index in the batch
        sample_to_interaction = []
        idx = 0
        for inter_idx, inter in enumerate(batch):
            N = len(inter["target_positions"])
            for _ in range(N):
                sample_to_interaction.append(inter_idx)
                idx += 1
        collated["sample_to_interaction"] = sample_to_interaction

        return collated