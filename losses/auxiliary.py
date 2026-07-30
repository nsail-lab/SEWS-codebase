"""
Auxiliary Prediction Loss (Section 3.5).

Mean cross-entropy over next-channel and next-action predictions:
    L_aux^(n) = -1/2 Σ_{k∈{ch,ac}} log â_n^(k)[a_n^(k)]

Samples where no subsequent attacker turn exists are excluded (aux_mask).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AuxiliaryLoss(nn.Module):
    """
    Auxiliary anticipatory prediction loss.
    """

    def forward(
        self,
        aux_channel_logits: torch.Tensor,  # [B, |H|]
        aux_action_logits: torch.Tensor,   # [B, |K|]
        aux_channel_labels: torch.Tensor,  # [B]   LongTensor
        aux_action_labels: torch.Tensor,   # [B]   LongTensor
        aux_mask: torch.Tensor,            # [B]   BoolTensor, True = valid
    ) -> torch.Tensor:
        """
        Returns scalar loss averaged over valid samples.
        Returns 0 if no valid samples in batch.
        """
        if not aux_mask.any():
            return torch.tensor(0.0, device=aux_channel_logits.device, requires_grad=True)

        # Select valid samples
        ch_logits = aux_channel_logits[aux_mask]
        ac_logits = aux_action_logits[aux_mask]
        ch_labels = aux_channel_labels[aux_mask]
        ac_labels = aux_action_labels[aux_mask]

        # Cross-entropy for each task
        loss_ch = F.cross_entropy(ch_logits, ch_labels, reduction="mean")
        loss_ac = F.cross_entropy(ac_logits, ac_labels, reduction="mean")

        # Mean over the two tasks (Eq. 11)
        return 0.5 * (loss_ch + loss_ac)
