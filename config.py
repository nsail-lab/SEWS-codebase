"""
SEWS configuration — all hyperparameters from Table 1 and training settings.
"""
from dataclasses import dataclass, field, asdict
from typing import Optional, List
import json
import math

# Fields populated at preprocessing time — excluded from JSON config files.
_RUNTIME_FIELDS = frozenset({
    "actor_vocab_size", "channel_vocab_size", "action_vocab_size",
    "actor_emb_dim", "channel_emb_dim", "action_emb_dim",
    "actor_to_idx", "channel_to_idx", "action_to_idx",
})


@dataclass
class SEWSConfig:
    """Complete configuration for the SEWS framework."""

    # ── Paths (override via CLI flags or the JSON configs in configs/) ──
    # Root folder of the raw conversation dataset. Must contain the
    # sub-folders `safe/` and `compromised/`, each holding per-interaction
    # JSON files (see README "Preprocess data" for the expected layout).
    data_dir: str = "data/conversations"
    # Where preprocessing writes / reads the cached, tokenised dataset.
    processed_data_path: str = "outputs/processed.pkl"
    # Directory for all run artifacts (checkpoints, metrics, logs).
    output_dir: str = "outputs"
    # Destination for the best model checkpoint saved during training.
    model_save_path: str = "outputs/sews_model.pt"

    # ── Data sampling / filtering ────────────────────────────────────
    max_conversations: int = 2000  # 0 = keep all; otherwise balanced-sample this many
    min_channel_count: int = 5    # drop conversations with channels appearing fewer times
    min_action_count: int = 5     # drop conversations with actions appearing fewer times

    # ── Data splits (k-fold CV) ─────────────────────────────────────
    n_folds: int = 5             # number of cross-validation folds
    val_ratio: float = 0.125     # fraction of each fold's train portion held out for validation
    split_seed: int = 42

    # ── Turn encoder (Phase 1) ───────────────────────────────────────
    text_encoder_name: str = "meta-llama/Llama-3.2-1B" # "roberta-base"  # or e.g. "meta-llama/Llama-3.2-1B"
    freeze_text_encoder: bool = True  # freeze initially; unfreeze later if desired
    text_encoder_cls_dim: int = 2048  # 768 -RoBERTa-base hidden size; set to match model
    message_projection_dim: int = 128  # d_m
    turn_embedding_dim: int = 256  # d_z
    null_message_learned: bool = True  # use a learned vector for null messages
    text_encode_batch_size: int = 8   # chunk size for encoding texts through the LM
    text_max_length: int = 128  # max token length per message (shorter = less memory)
    flat_max_length: int = 512  # max tokens for flat baseline (full serialised prefix)

    # LoRA (applied to the text encoder; requires peft)
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None  # None = auto-detect q/v projections

    # Categorical embedding dims are auto-computed via Eq. 3,
    # but we store overrides / defaults here for reference.
    # Actual dims are set by preprocess.py after vocabulary construction.
    actor_vocab_size: int = 2
    channel_vocab_size: int = 0  # filled at preprocessing
    action_vocab_size: int = 0   # filled at preprocessing
    actor_emb_dim: int = 2       # 2^ceil(log2(2)) = 2
    channel_emb_dim: int = 0     # filled at preprocessing
    action_emb_dim: int = 0      # filled at preprocessing

    # ── Sequence Transformer (Phase 2) ───────────────────────────────
    seq_num_layers: int = 6 # - HP
    seq_num_heads: int = 8
    seq_ffn_dim: int = 1024
    seq_dropout: float = 0.2 # - HP
    max_turns: int = 64  # T_max

    # ── Contrastive head (Phase 3) ───────────────────────────────────
    contrastive_proj_dim: int = 128  # d_p
    contrastive_temperature: float = 0.05  # tau

    # ── Loss weights ─────────────────────────────────────────────────
    alpha_ew: float = 3.0       # early-warning temporal weight - HP
    lambda_aux: float = 0.5     # lambda_1 - HP
    lambda_con: float = 0.3     # lambda_2 - HP

    # ── Training ─────────────────────────────────────────────────────
    base_lr: float = 5.99e-04 # - HP
    encoder_lr: float = 3e-5
    batch_size: int = 2  # interaction-level batch size (each expands to many prefixes)
    gradient_accumulation_steps: int = 16  # effective batch = 2 * 16 = 32
    num_epochs: int = 30
    warmup_fraction: float = 0.10  # 10 % of total steps
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    num_workers: int = 4
    fp16: bool = False
    bf16: bool = True
    seed: int = 42

    # ── Inference ────────────────────────────────────────────────────
    risk_threshold: float = 0.5  # delta, tuned on val set

    # ── GPU ───────────────────────────────────────────────────────────
    gpu_id: Optional[int] = 0

    # ── Vocabulary mappings (populated by preprocess) ────────────────
    actor_to_idx: dict = field(default_factory=dict)
    channel_to_idx: dict = field(default_factory=dict)
    action_to_idx: dict = field(default_factory=dict)

    # ──────────────────────────────────────────────────────────────────
    @staticmethod
    def auto_emb_dim(vocab_size: int) -> int:
        """Eq. 3: smallest power of 2 >= vocab_size."""
        if vocab_size <= 0:
            return 0
        return int(2 ** math.ceil(math.log2(max(vocab_size, 1))))

    def update_vocab_dims(self):
        """Recompute embedding dimensions after vocabulary is built."""
        self.actor_emb_dim = self.auto_emb_dim(self.actor_vocab_size)
        self.channel_emb_dim = self.auto_emb_dim(self.channel_vocab_size)
        self.action_emb_dim = self.auto_emb_dim(self.action_vocab_size)

    @property
    def concat_dim(self) -> int:
        """D = d_a + d_c + d_k + d_m (input to gated fusion)."""
        return (
            self.actor_emb_dim
            + self.channel_emb_dim
            + self.action_emb_dim
            + self.message_projection_dim
        )

    def to_json(self, path: str) -> None:
        """Save hyperparameters to a JSON file (runtime/vocab fields excluded)."""
        data = {k: v for k, v in asdict(self).items() if k not in _RUNTIME_FIELDS}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "SEWSConfig":
        """Load a config from a JSON file; unset fields use SEWSConfig defaults."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = cls()
        for key, value in data.items():
            if key not in _RUNTIME_FIELDS and hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg