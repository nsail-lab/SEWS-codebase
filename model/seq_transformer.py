"""
Phase 2: Sequence-Level Modelling.

A small causal Transformer that operates over turn embeddings (z_1, ..., z_T)
to produce contextualised interaction states (c_1, ..., c_T).

Uses:
  - Learned positional embeddings
  - Pre-layer normalisation
  - GELU activations
  - Causal (left-to-right) masking
"""
import math
import torch
import torch.nn as nn
from config import SEWSConfig


class CausalTransformerLayer(nn.Module):
    """Single Transformer layer with pre-layer norm and causal self-attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,          # [B, T, d_model]
        causal_mask: torch.Tensor,  # [T, T] additive mask
        key_padding_mask: torch.Tensor,  # [B, T] True = ignore
    ) -> torch.Tensor:
        # Pre-norm self-attention with causal mask
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(
            x_norm, x_norm, x_norm,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(attn_out)

        # Pre-norm feed-forward
        x = x + self.ffn(self.norm2(x))
        return x


class SequenceTransformer(nn.Module):
    """
    Causal Transformer that maps turn embeddings to contextualised states.

    (z_1, ..., z_T) → (c_1, ..., c_T)
    """

    def __init__(self, config: SEWSConfig):
        super().__init__()
        d_z = config.turn_embedding_dim

        # Learned positional embeddings
        self.pos_emb = nn.Embedding(config.max_turns, d_z)

        # Transformer layers
        self.layers = nn.ModuleList([
            CausalTransformerLayer(
                d_model=d_z,
                n_heads=config.seq_num_heads,
                d_ff=config.seq_ffn_dim,
                dropout=config.seq_dropout,
            )
            for _ in range(config.seq_num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(d_z)

    @staticmethod
    def _generate_causal_mask(T: int, device: torch.device) -> torch.Tensor:
        """
        Returns an additive causal mask [T, T].
        Positions that should be *masked* get -inf, allowed positions get 0.
        """
        mask = torch.triu(torch.ones(T, T, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask

    def forward(
        self,
        z: torch.Tensor,             # [B, T, d_z]
        attention_mask: torch.Tensor,  # [B, T] bool, True = valid
    ) -> torch.Tensor:
        """
        Returns:
            c: [B, T, d_z]  contextualised interaction states.
        """
        B, T, _ = z.shape
        device = z.device

        # Add positional embeddings
        positions = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        x = z + self.pos_emb(positions)  # [B, T, d_z]

        # Build masks
        causal_mask = self._generate_causal_mask(T, device)  # [T, T]
        # key_padding_mask: True = ignore; our attention_mask is True = valid
        key_padding_mask = ~attention_mask  # [B, T]

        for layer in self.layers:
            x = layer(x, causal_mask, key_padding_mask)

        c = self.final_norm(x)

        # Zero out padding positions
        c = c * attention_mask.unsqueeze(-1).float()

        return c
