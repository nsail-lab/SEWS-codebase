"""
Contrastive Loss on Interaction Trajectories (Section 3.6).

Supervised NT-Xent:
  - Positive pair: two target-turn prefixes from the *same* interaction.
  - Negatives: all projections from interactions with the *opposite* outcome.

    ℓ^(i) = -log  exp(sim(p_a, p_b)/τ)
                  ─────────────────────────────────────
                  Σ_{j: y^j≠y^i} Σ_{t_c} exp(sim(p_a, p^j_{t_c})/τ) + exp(sim(p_a, p_b)/τ)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class ContrastiveLoss(nn.Module):
    """
    Supervised NT-Xent for interaction trajectories.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        projections: torch.Tensor,      # [N_total, d_p]  all L2-normalised projections
        labels: torch.Tensor,           # [N_total]       0 or 1 per sample
        anchor_indices: List[int],       # [B_interactions] index into projections for anchor
        positive_indices: List[int],     # [B_interactions] index into projections for positive
        sample_to_interaction: List[int],  # [N_total] maps each sample to its interaction index
    ) -> torch.Tensor:
        """
        Args:
            projections: all contrastive projections for every expanded sample in the batch.
            labels: label for every expanded sample.
            anchor_indices: for each interaction, which sample is the anchor.
            positive_indices: for each interaction, which sample is the positive.
            sample_to_interaction: maps each sample index back to its interaction index.

        Returns:
            Scalar contrastive loss averaged over interactions.
        """
        device = projections.device
        B = len(anchor_indices)

        if B == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        losses = []

        for i in range(B):
            anchor_idx = anchor_indices[i]
            positive_idx = positive_indices[i]

            p_anchor = projections[anchor_idx]      # [d_p]
            p_positive = projections[positive_idx]  # [d_p]
            anchor_label = labels[anchor_idx]

            # Positive similarity
            sim_pos = torch.dot(p_anchor, p_positive) / self.temperature

            # Collect negative similarities:
            # all projections from interactions with opposite label
            neg_sims = []
            for j in range(projections.size(0)):
                if labels[j] != anchor_label:
                    sim_neg = torch.dot(p_anchor, projections[j]) / self.temperature
                    neg_sims.append(sim_neg)

            if len(neg_sims) == 0:
                # No negatives available (entire batch has same label)
                # Skip this interaction's loss
                continue

            neg_sims = torch.stack(neg_sims)  # [num_negs]

            # Denominator: sum of negative sims + positive sim
            denom = torch.logsumexp(
                torch.cat([neg_sims, sim_pos.unsqueeze(0)]), dim=0
            )

            loss_i = -sim_pos + denom
            losses.append(loss_i)

        if len(losses) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        return torch.stack(losses).mean()
