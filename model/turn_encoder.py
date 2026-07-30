"""
Phase 1: Turn-Level Encoding.

Encodes each turn by fusing learned categorical embeddings (actor, channel, action)
with a pre-trained text representation of the message via gated fusion.
"""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import List, Optional

from config import SEWSConfig


def _apply_lora(encoder, config):
    """Wrap encoder with LoRA adapters via peft. Returns the wrapped module."""
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        raise ImportError("Install peft to use LoRA: pip install peft")

    target_modules = config.lora_target_modules
    if target_modules is None:
        # Auto-detect: collect projection layer names that look like q/k/v/o/gate/up/down
        candidate_suffixes = ("q_proj", "v_proj", "k_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj")
        target_modules = [
            name.split(".")[-1]
            for name, _ in encoder.named_modules()
            if any(name.endswith(s) for s in candidate_suffixes)
        ]
        # Deduplicate while preserving order
        seen = set()
        target_modules = [x for x in target_modules if not (x in seen or seen.add(x))]
        if not target_modules:
            target_modules = ["q_proj", "v_proj"]

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    return get_peft_model(encoder, lora_cfg)


class TextEncoder(nn.Module):
    """
    Wraps a pre-trained language model (e.g. RoBERTa-base).
    Extracts the [CLS] token and projects to d_m.
    """

    def __init__(self, config: SEWSConfig):
        super().__init__()
        self.config = config
        self.encoder = AutoModel.from_pretrained(
            config.text_encoder_name, trust_remote_code=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.text_encoder_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"  # required for last-token pooling

        if config.use_lora:
            # Freeze base weights first, then wrap with trainable LoRA adapters
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder = _apply_lora(self.encoder, config)
            # Gradient checkpointing trades compute for memory by recomputing
            # activations during backward instead of storing them all.
            self.encoder.enable_input_require_grads()
            self.encoder.gradient_checkpointing_enable()
        elif config.freeze_text_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        # Linear projection: encoder hidden → d_m
        self.proj = nn.Linear(config.text_encoder_cls_dim, config.message_projection_dim)

        # Learned embedding for null / empty messages
        if config.null_message_learned:
            self.null_embedding = nn.Parameter(
                torch.randn(config.message_projection_dim) * 0.02
            )

    def forward(
        self, texts: List[Optional[str]], device: torch.device
    ) -> torch.Tensor:
        """
        Args:
            texts: flat list of N strings (or None for null messages).
            device: target device.

        Returns:
            h_msg: [N, d_m]
        """
        N = len(texts)
        d_m = self.config.message_projection_dim
        h_msg = torch.zeros(N, d_m, device=device)

        # Separate non-null texts and their indices
        non_null_indices = []
        non_null_texts = []
        for i, t in enumerate(texts):
            if t is not None and len(t.strip()) > 0:
                non_null_indices.append(i)
                non_null_texts.append(t)

        # Encode non-null texts in chunks to control GPU memory
        if non_null_texts:
            chunk_size = self.config.text_encode_batch_size
            all_projected = []
            grad_enabled = self.config.use_lora or not self.config.freeze_text_encoder

            for start in range(0, len(non_null_texts), chunk_size):
                chunk_texts = non_null_texts[start : start + chunk_size]
                tok = self.tokenizer(
                    chunk_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.config.text_max_length,
                    return_tensors="pt",
                ).to(device)

                with torch.set_grad_enabled(grad_enabled):
                    out = self.encoder(**tok)

                # Use pooler_output (encoder models e.g. RoBERTa) or last
                # non-padding token (decoder-only models e.g. LLaMA).
                if hasattr(out, "pooler_output") and out.pooler_output is not None:
                    cls_rep = out.pooler_output
                else:
                    last_idx = tok["attention_mask"].sum(dim=1) - 1  # [chunk]
                    cls_rep = out.last_hidden_state[
                        torch.arange(out.last_hidden_state.shape[0]), last_idx
                    ]

                projected = self.proj(cls_rep.to(self.proj.weight.dtype))  # [chunk, d_m]
                all_projected.append(projected)

                # Free intermediate activations
                del tok, out, cls_rep
                if not grad_enabled:
                    torch.cuda.empty_cache()

            all_projected = torch.cat(all_projected, dim=0)  # [num_non_null, d_m]
            for local_idx, global_idx in enumerate(non_null_indices):
                h_msg[global_idx] = all_projected[local_idx]

        # Fill null positions with learned embedding
        null_indices = [i for i in range(N) if i not in set(non_null_indices)]
        if null_indices and self.config.null_message_learned:
            h_msg[null_indices] = self.null_embedding.unsqueeze(0).expand(len(null_indices), -1)

        return h_msg

    def get_encoder_params(self):
        """Return trainable encoder parameters (LoRA adapters or full weights)."""
        return [p for p in self.encoder.parameters() if p.requires_grad]

    def get_non_encoder_params(self):
        """Return parameters that are NOT the pre-trained encoder."""
        encoder_param_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in encoder_param_ids]


class TurnEncoder(nn.Module):
    """
    Full turn-level encoder (Phase 1).

    For each turn:
      1. Look up categorical embeddings (actor, channel, action).
      2. Encode the message text via a pre-trained LM.
      3. Concatenate and apply gated fusion to produce z_t ∈ R^{d_z}.
    """

    def __init__(self, config: SEWSConfig):
        super().__init__()
        self.config = config

        # Categorical embedding tables
        self.actor_emb = nn.Embedding(config.actor_vocab_size, config.actor_emb_dim)
        self.channel_emb = nn.Embedding(config.channel_vocab_size, config.channel_emb_dim)
        self.action_emb = nn.Embedding(config.action_vocab_size, config.action_emb_dim)

        # Text encoder
        self.text_encoder = TextEncoder(config)

        # Gated fusion
        D = config.concat_dim  # d_a + d_c + d_k + d_m
        d_z = config.turn_embedding_dim

        self.W_g = nn.Linear(D, D)          # gate
        self.W_o = nn.Linear(D, d_z)        # output projection

    def forward(
        self,
        actor_ids: torch.Tensor,     # [B, T]
        channel_ids: torch.Tensor,   # [B, T]
        action_ids: torch.Tensor,    # [B, T]
        texts: List[List[Optional[str]]],  # B × T
        attention_mask: torch.Tensor,  # [B, T] bool
    ) -> torch.Tensor:
        """
        Returns:
            z: [B, T, d_z]  turn embeddings (zero for padding positions).
        """
        B, T = actor_ids.shape
        device = actor_ids.device
        d_z = self.config.turn_embedding_dim

        # 1. Categorical embeddings  [B, T, d_*]
        e_act = self.actor_emb(actor_ids)
        e_ch = self.channel_emb(channel_ids)
        e_ac = self.action_emb(action_ids)

        # 2. Text embeddings — flatten to process all turns at once
        flat_texts: List[Optional[str]] = []
        for b in range(B):
            for t in range(T):
                flat_texts.append(texts[b][t] if attention_mask[b, t] else None)

        h_msg = self.text_encoder(flat_texts, device)  # [B*T, d_m]
        h_msg = h_msg.view(B, T, -1)  # [B, T, d_m]

        # 3. Concatenate → u_t ∈ R^D
        u = torch.cat([e_act, e_ch, e_ac, h_msg], dim=-1)  # [B, T, D]

        # 4. Gated fusion
        g = torch.sigmoid(self.W_g(u))       # [B, T, D]
        z = self.W_o(g * u)                  # [B, T, d_z]

        # Zero out padding positions
        z = z * attention_mask.unsqueeze(-1).float()

        return z

    def get_encoder_params(self):
        """Pre-trained text encoder parameters (low LR)."""
        return self.text_encoder.get_encoder_params()

    def get_non_encoder_params(self):
        """All other parameters (base LR)."""
        non_enc = self.text_encoder.get_non_encoder_params()
        non_enc += list(self.actor_emb.parameters())
        non_enc += list(self.channel_emb.parameters())
        non_enc += list(self.action_emb.parameters())
        non_enc += list(self.W_g.parameters())
        non_enc += list(self.W_o.parameters())
        return non_enc