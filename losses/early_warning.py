"""
Early-Warning Loss (Section 3.4).

Temporally weighted binary cross-entropy:
    L_ew^(n) = -w_n [ y log ŷ + (1-y) log(1-ŷ) ]
    w_n = 1 + α · (n / N)

Later turns receive higher weight, penalising missed detections
when more evidence is available.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EarlyWarningLoss(nn.Module):
    """
    Temporally weighted BCE loss.

    Args:
        alpha: controls how much extra weight later turns receive.
               alpha=0  → standard BCE.
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(
        self,
        risk_logits: torch.Tensor,  # [B]   raw logits
        labels: torch.Tensor,       # [B]   0 or 1
        turn_n: torch.Tensor,       # [B]   1-based position among target turns
        turn_N: torch.Tensor,       # [B]   total target turns in source interaction
    ) -> torch.Tensor:
        """
        Returns scalar loss (mean over batch).
        """
        # Temporal weights: w_n = 1 + α · (n / N)
        w = 1.0 + self.alpha * (turn_n.float() / turn_N.float().clamp(min=1))

        # Per-sample BCE (with logits for numerical stability)
        bce = F.binary_cross_entropy_with_logits(
            risk_logits, labels.float(), reduction="none"
        )

        # Weighted mean
        loss = (w * bce).mean()
        return loss
