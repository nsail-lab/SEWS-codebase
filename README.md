# SEWS — Scam Early Warning System

A hierarchical multi-task framework for early detection of social engineering attacks
in multi-turn, multi-channel interaction sequences.

## Architecture

```
Phase 1: Turn-Level Encoding
  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌──────────────┐
  │  Actor   │  │ Channel │  │ Action  │  │ Message text │
  └────┬─────┘  └────┬────┘  └────┬────┘  └──────┬───────┘
       │             │            │               │
  ┌────▼─────┐  ┌────▼────┐  ┌───▼────┐  ┌───────▼───────┐
  │ Embed d_a│  │Embed d_c│  │Embed d_k│  │ RoBERTa → d_m │
  └────┬─────┘  └────┬────┘  └───┬────┘  └───────┬───────┘
       └──────┬──────┬────────────┘               │
              │  Gated Fusion                     │
              └──────────────┬────────────────────┘
                             ▼
                        z_t ∈ R^d_z

Phase 2: Sequence-Level Modelling
  (z_1, ..., z_T) → Causal Transformer → (c_1, ..., c_T)

Phase 3: Multi-Task Prediction Heads
  c_t → Risk Head       → ŷ_t ∈ [0,1]     (early-warning weighted BCE)
  c_t → Auxiliary Heads  → next channel/action (cross-entropy)
  c_t → Contrastive Head → p_t              (supervised NT-Xent)
```

## Project Structure

```
sews/
├── config.py              # All hyperparameters (Table 1)
├── data/
│   ├── preprocess.py      # Walk JSONs, build vocab, interaction-level splits
│   ├── dataset.py         # PyTorch Datasets (prefix-level and interaction-level)
│   └── collate.py         # Custom collators with contrastive pair construction
├── model/
│   ├── turn_encoder.py    # Categorical embeddings + text encoder + gated fusion
│   ├── seq_transformer.py # Causal Transformer with learned positional embeddings
│   ├── heads.py           # Risk, auxiliary, and contrastive projection heads
│   └── sews.py            # Full SEWS model wiring all phases together
├── losses/
│   ├── early_warning.py   # Temporally weighted BCE (Eq. 6-8)
│   ├── auxiliary.py       # Mean CE over next-channel + next-action (Eq. 11)
│   └── contrastive.py     # Supervised NT-Xent (Eq. 13)
├── train.py               # Training loop with dual LR, warmup+cosine, clipping
├── evaluate.py            # Evaluation: threshold search, per-class metrics, earliest detection
├── inference.py           # Turn-by-turn incremental inference demo
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Preprocess data

Data is automatically preprocessed on the first training run.
Or run standalone:

```bash
python data/preprocess.py
```

Point `data_dir` (see [Paths](#paths) below) at the root of your conversation
dataset. That folder must contain two sub-folders, `safe/` and `compromised/`,
each holding the per-interaction JSON files:
```
<data_dir>/
├── safe/
│   └── <domain>/<model>/<file>.json
└── compromised/
    └── <domain>/<model>/<file>.json
```

> **Data availability.** The dataset used in the paper is not publicly released
> yet; it will be made available in a future update. To run the pipeline in the
> meantime, supply your own conversations in the structure above.

### Paths

All paths are configurable in `config.py`, overridable per-run via the CLI flags
below, or set in the JSON files under `configs/`. Nothing is hardcoded to an
absolute location — set these to wherever your data and outputs should live:

| Field                 | What to put there                                                        |
|-----------------------|--------------------------------------------------------------------------|
| `data_dir`            | Root of the raw dataset, containing `safe/` and `compromised/` (above).  |
| `processed_data_path` | File where the cached, tokenised dataset is written / read (`*.pkl`).     |
| `output_dir`          | Directory for run artifacts — checkpoints, metrics, logs.                 |
| `model_save_path`     | Destination file for the best model checkpoint (`*.pt`).                  |

### 3. Train

```bash
python train.py --gpu_id 0
```

Key arguments:
```
--data_dir              Path to conversations folder
--text_encoder_name     HF model (default: roberta-base)
--num_epochs            (default: 30)
--batch_size            (default: 32)
--base_lr               LR for non-encoder params (default: 3e-4)
--encoder_lr            LR for text encoder (default: 3e-5)
--alpha_ew              Early-warning weight α (default: 1.0)
--lambda_aux            Auxiliary loss weight (default: 0.3)
--lambda_con            Contrastive loss weight (default: 0.1)
--freeze_text_encoder   Freeze the pre-trained text encoder
```

### 4. Evaluate

```bash
python evaluate.py --checkpoint /path/to/best_model.pt --gpu_id 0
```

Produces:
- Classification report (precision/recall/F1 per class)
- Confusion matrix
- Auxiliary head accuracy (next-channel, next-action)
- Earliest detection analysis for compromised interactions

### 5. Incremental Inference

```bash
python inference.py \
  --checkpoint /path/to/best_model.pt \
  --conversation /path/to/conversation.json \
  --gpu_id 0
```

Processes the conversation turn-by-turn, printing the evolving risk score
and auxiliary predictions at each step.

## Default Hyperparameters

| Component          | Parameter                | Value      |
|--------------------|--------------------------|------------|
| Turn encoder       | Pre-trained model        | RoBERTa-base |
|                    | Actor embedding dim      | 2          |
|                    | Channel embedding dim    | auto (Eq.3)|
|                    | Action embedding dim     | auto (Eq.3)|
|                    | Message projection dim   | 128        |
|                    | Turn embedding dim d_z   | 256        |
| Seq. Transformer   | Layers                  | 4          |
|                    | Attention heads          | 8          |
|                    | FFN dim                  | 1024       |
|                    | Dropout                  | 0.1        |
|                    | Max turns                | 64         |
| Contrastive head   | Projection dim           | 128        |
|                    | Temperature τ            | 0.07       |
| Training           | Base LR                  | 3e-4       |
|                    | Encoder LR               | 3e-5       |
|                    | Batch size               | 32         |
|                    | Epochs                   | 30         |
|                    | α (early-warning)        | 1.0        |
|                    | λ₁ (auxiliary)           | 0.3        |
|                    | λ₂ (contrastive)         | 0.1        |
