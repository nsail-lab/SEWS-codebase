"""
SEWS — Scam Early Warning System.

Combines:
  Phase 1: TurnEncoder     (categorical embeddings + text encoder + gated fusion)
  Phase 2: SequenceTransformer (causal Transformer over turn embeddings)
  Phase 3: RiskHead, AuxiliaryHeads, ContrastiveHead
"""
import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional

from config import SEWSConfig
from model.turn_encoder import TurnEncoder
from model.seq_transformer import SequenceTransformer
from model.heads import RiskHead, AuxiliaryHead, ContrastiveHead


class SEWS(nn.Module):
    """
    Full SEWS architecture.
    """

    def __init__(self, config: SEWSConfig):
        super().__init__()
        self.config = config

        # Phase 1
        self.turn_encoder = TurnEncoder(config)

        # Phase 2
        self.seq_transformer = SequenceTransformer(config)

        # Phase 3
        d_z = config.turn_embedding_dim
        self.risk_head = RiskHead(d_z)
        self.aux_channel_head = AuxiliaryHead(d_z, config.channel_vocab_size)
        self.aux_action_head = AuxiliaryHead(d_z, config.action_vocab_size)
        self.contrastive_head = ContrastiveHead(d_z, config.contrastive_proj_dim)

    def forward(
        self,
        actor_ids: torch.Tensor,       # [B, T]
        channel_ids: torch.Tensor,     # [B, T]
        action_ids: torch.Tensor,      # [B, T]
        texts: List[List[Optional[str]]],  # B × T
        attention_mask: torch.Tensor,  # [B, T] bool
        seq_lengths: torch.Tensor,     # [B]
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all three phases.

        Returns dict with:
            z           : [B, T, d_z]   turn embeddings
            c           : [B, T, d_z]   contextualised states
            risk_logits : [B]           risk logits at the last valid position per sample
            aux_channel : [B, num_ch]   next-channel logits at last valid position
            aux_action  : [B, num_ac]   next-action logits at last valid position
            projections : [B, d_p]      contrastive projections at last valid position
        """
        # Phase 1: turn-level encoding
        z = self.turn_encoder(actor_ids, channel_ids, action_ids, texts, attention_mask)
        # z: [B, T, d_z]

        # Phase 2: sequence-level modelling
        c = self.seq_transformer(z, attention_mask)
        # c: [B, T, d_z]

        # Phase 3: extract the state at the *last valid position* for each sample
        B = c.size(0)
        last_idx = (seq_lengths - 1).clamp(min=0)  # [B]
        c_last = c[torch.arange(B, device=c.device), last_idx]  # [B, d_z]

        # Prediction heads
        risk_logits = self.risk_head(c_last)              # [B]
        aux_ch_logits = self.aux_channel_head(c_last)     # [B, |H|]
        aux_ac_logits = self.aux_action_head(c_last)      # [B, |K|]
        projections = self.contrastive_head(c_last)       # [B, d_p]

        return {
            "z": z,
            "c": c,
            "risk_logits": risk_logits,
            "aux_channel": aux_ch_logits,
            "aux_action": aux_ac_logits,
            "projections": projections,
        }

    # ── Parameter groups for dual learning rates ─────────────────────
    def get_encoder_params(self):
        """Pre-trained text encoder parameters (low LR)."""
        return self.turn_encoder.get_encoder_params()

    def get_non_encoder_params(self):
        """All parameters except the pre-trained text encoder (base LR)."""
        non_enc = self.turn_encoder.get_non_encoder_params()
        non_enc += list(self.seq_transformer.parameters())
        non_enc += list(self.risk_head.parameters())
        non_enc += list(self.aux_channel_head.parameters())
        non_enc += list(self.aux_action_head.parameters())
        non_enc += list(self.contrastive_head.parameters())
        return non_enc
