"""
PyTorch Dataset for SEWS.

Each sample corresponds to one target-turn prefix of an interaction:
    prefix = (m_1, ..., m_{t_n})   with label y and temporal position n/N.
"""
import random
from typing import Dict, List, Optional, Any

import torch
from torch.utils.data import Dataset


class SEWSDataset(Dataset):
    """
    Expands interactions into per-target-turn prefix samples.

    Each element returned is a dict with:
        interaction_id  : str
        label           : int  (0 = safe, 1 = compromised)
        turns           : list[dict]   — the prefix of turns up to this target turn
        n               : int          — 1-based index of this target turn among all target turns
        N               : int          — total number of target turns in the interaction
        aux_channel     : int | None   — next attacker channel index (None if last target turn)
        aux_action      : int | None   — next attacker action index  (None if last target turn)
        all_target_positions : list[int] — positions of *all* target turns (for contrastive pairing)
    """

    def __init__(self, encoded_interactions: List[Dict[str, Any]]):
        super().__init__()
        self.samples: List[Dict[str, Any]] = []
        self._interaction_lookup: Dict[str, Dict] = {}

        for inter in encoded_interactions:
            iid = inter["interaction_id"]
            label = inter["label"]
            turns = inter["turns"]
            target_positions = inter["target_positions"]
            aux_labels = inter["aux_labels"]
            N = len(target_positions)

            self._interaction_lookup[iid] = inter

            for n_idx, (t_pos, aux) in enumerate(zip(target_positions, aux_labels)):
                prefix = turns[: t_pos + 1]  # inclusive
                self.samples.append({
                    "interaction_id": iid,
                    "label": label,
                    "turns": prefix,
                    "n": n_idx + 1,        # 1-based
                    "N": N,
                    "aux_channel": aux["next_channel"],   # None for last target turn
                    "aux_action": aux["next_action"],
                    "all_target_positions": target_positions,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]

    # ── Utility for contrastive pairing (used by collator) ───────────
    def get_interaction(self, interaction_id: str) -> Dict:
        return self._interaction_lookup[interaction_id]


class SEWSInteractionDataset(Dataset):
    """
    Interaction-level dataset used for contrastive training.

    Each element is a full interaction (not expanded into prefixes).
    The training loop handles prefix expansion internally so that
    contrastive pairs can be constructed within each interaction.
    """

    def __init__(self, encoded_interactions: List[Dict[str, Any]]):
        super().__init__()
        self.interactions = encoded_interactions

    def __len__(self) -> int:
        return len(self.interactions)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.interactions[idx]
