"""
Phase 3: Multi-Task Prediction Heads.

  - RiskHead:        linear → sigmoid, produces ŷ_t ∈ [0,1]
  - AuxiliaryHead:   2-layer MLP with ReLU → softmax
  - ContrastiveHead: 2-layer MLP with ReLU → L2 normalise
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RiskHead(nn.Module):
    """
    Binary risk classifier.  ŷ = σ(w^T c_t + b)
    """

    def __init__(self, d_z: int):
        super().__init__()
        self.linear = nn.Linear(d_z, 1)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            c: [B, d_z]  contextualised state at a target turn.
        Returns:
            logits: [B]  raw logits (apply sigmoid outside for probability).
        """
        return self.linear(c).squeeze(-1)


class AuxiliaryHead(nn.Module):
    """
    2-layer MLP for next-channel or next-action prediction.
    """

    def __init__(self, d_z: int, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_z, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            c: [B, d_z]
        Returns:
            logits: [B, num_classes]
        """
        return self.mlp(c)


class ContrastiveHead(nn.Module):
    """
    2-layer projection to unit-norm vector for contrastive learning.
    p_t = g(c_t) / ‖g(c_t)‖
    """

    def __init__(self, d_z: int, d_p: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_z, d_p),
            nn.ReLU(),
            nn.Linear(d_p, d_p),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            c: [B, d_z]
        Returns:
            p: [B, d_p]  L2-normalised projections.
        """
        h = self.mlp(c)
        return F.normalize(h, p=2, dim=-1)
