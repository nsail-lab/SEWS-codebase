#!/usr/bin/env python3
"""
SEWS Incremental Inference Demo.

Demonstrates turn-by-turn processing of a single interaction,
showing how the risk score evolves and how auxiliary predictions
forecast the attacker's next move.
"""
import os
import sys
import json
import pickle
import argparse
import logging

import torch
import numpy as np

from config import SEWSConfig
from model.sews import SEWS

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


class SEWSInference:
    """
    Stateful incremental inference wrapper.

    Usage:
        infer = SEWSInference(checkpoint_path, device)
        infer.reset()
        for turn in conversation:
            result = infer.process_turn(turn)
            print(result)
    """

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        self.device = torch.device(device)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.config = checkpoint["config"]

        # Build model
        self.model = SEWS(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # Reverse vocab maps for interpretable output
        self.idx_to_channel = {v: k for k, v in self.config.channel_to_idx.items()}
        self.idx_to_action = {v: k for k, v in self.config.action_to_idx.items()}

        # Optimal threshold (if stored)
        self.threshold = self.config.risk_threshold

        # State
        self.turns = []

    def reset(self):
        """Clear accumulated turns."""
        self.turns = []

    def process_turn(self, turn: dict) -> dict:
        """
        Process a single new turn and return predictions.

        Args:
            turn: dict with keys: actor, channel, action, message

        Returns:
            dict with: risk_prob, alert, predicted_next_channel, predicted_next_action
        """
        # Encode the turn
        actor_idx = self.config.actor_to_idx.get(turn.get("actor", "<UNK>"), 0)
        channel_idx = self.config.channel_to_idx.get(turn.get("channel", "<UNK>"), 0)
        action_idx = self.config.action_to_idx.get(turn.get("action", "<UNK>"), 0)
        text = turn.get("message", None)

        self.turns.append({
            "actor_idx": actor_idx,
            "channel_idx": channel_idx,
            "action_idx": action_idx,
            "text": text,
        })

        # Build batch of size 1
        T = min(len(self.turns), self.config.max_turns)
        turns_window = self.turns[-T:]

        actor_ids = torch.tensor([[t["actor_idx"] for t in turns_window]], dtype=torch.long, device=self.device)
        channel_ids = torch.tensor([[t["channel_idx"] for t in turns_window]], dtype=torch.long, device=self.device)
        action_ids = torch.tensor([[t["action_idx"] for t in turns_window]], dtype=torch.long, device=self.device)
        attention_mask = torch.ones(1, T, dtype=torch.bool, device=self.device)
        seq_lengths = torch.tensor([T], dtype=torch.long, device=self.device)
        texts = [[t["text"] for t in turns_window]]

        with torch.no_grad():
            out = self.model(actor_ids, channel_ids, action_ids, texts, attention_mask, seq_lengths)

        risk_prob = torch.sigmoid(out["risk_logits"]).item()
        alert = risk_prob >= self.threshold

        # Auxiliary predictions
        pred_ch_idx = out["aux_channel"].argmax(dim=-1).item()
        pred_ac_idx = out["aux_action"].argmax(dim=-1).item()

        return {
            "turn_number": len(self.turns),
            "risk_probability": round(risk_prob, 4),
            "alert": alert,
            "predicted_next_channel": self.idx_to_channel.get(pred_ch_idx, "<UNK>"),
            "predicted_next_action": self.idx_to_action.get(pred_ac_idx, "<UNK>"),
        }


def main():
    parser = argparse.ArgumentParser(description="SEWS incremental inference demo")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--conversation", type=str, required=True, help="Path to a JSON conversation file")
    parser.add_argument("--gpu_id", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    device = f"cuda:{args.gpu_id}" if args.gpu_id is not None and torch.cuda.is_available() else "cpu"
    infer = SEWSInference(args.checkpoint, device=device)

    if args.threshold is not None:
        infer.threshold = args.threshold

    # Load conversation
    with open(args.conversation, "r") as f:
        conversation = json.load(f)

    logger.info("Processing conversation: %s (%d turns)", args.conversation, len(conversation))
    logger.info("Threshold: %.3f", infer.threshold)
    logger.info("")

    infer.reset()
    for i, turn in enumerate(conversation):
        result = infer.process_turn(turn)
        actor = turn.get("actor", "?")
        channel = turn.get("channel", "?")
        action = turn.get("action", "?")
        msg_preview = (turn.get("message") or "")[:60]

        alert_str = " *** ALERT ***" if result["alert"] else ""
        logger.info(
            "Turn %2d | %-8s | %-12s | %-14s | risk=%.3f%s",
            result["turn_number"], actor, channel, action,
            result["risk_probability"], alert_str,
        )
        if msg_preview:
            logger.info("         msg: %s...", msg_preview)
        if actor == "target":
            logger.info(
                "         → predicted next attacker: channel=%s, action=%s",
                result["predicted_next_channel"],
                result["predicted_next_action"],
            )
        logger.info("")


if __name__ == "__main__":
    main()
