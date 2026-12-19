"""Multi-Token Prediction (MTP) module.

Provides denser training signal for ES fitness by predicting multiple future
tokens from a single forward pass. Each MTP head combines the main hidden
states with the previous head's output to predict a further-ahead token.

Based on Nemotron-3 / DeepSeek-V3 MTP design. The lm_head is shared with the
main model (set after construction).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MTPHead(nn.Module):
    """Single MTP prediction head.

    Combines the current hidden state with the previous head's hidden output
    via a linear projection, applies RMSNorm, then reuses the shared lm_head.

    Args:
        d_model: Model hidden dimension.
        vocab_size: Vocabulary size (unused directly — lm_head is shared).
    """

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        from mesh.participant.backends.spark_native.graph.hybrid import RMSNorm

        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.lm_head: nn.Linear | None = None  # shared, set after init

    def forward(
        self, hidden: torch.Tensor, prev_head_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for one MTP head.

        Args:
            hidden: (batch, seq_len, d_model) — main model hidden states.
            prev_head_hidden: (batch, seq_len, d_model) — previous head's hidden output.

        Returns:
            logits: (batch, seq_len, vocab_size)
            h: (batch, seq_len, d_model) — this head's hidden output (for chaining).
        """
        combined = torch.cat([hidden, prev_head_hidden], dim=-1)
        h = self.proj(combined)
        h = self.norm(h)
        assert self.lm_head is not None, "MTPHead.lm_head must be set before forward"
        return self.lm_head(h), h

    def forward_hidden(self, hidden: torch.Tensor, prev_head_hidden: torch.Tensor) -> torch.Tensor:
        """Return MTP hidden state before the shared LM head."""
        combined = torch.cat([hidden, prev_head_hidden], dim=-1)
        h = self.proj(combined)
        return self.norm(h)


def mtp_loss(
    main_logits: torch.Tensor,
    mtp_logits_list: list[torch.Tensor],
    targets: torch.Tensor,
    mtp_weight: float = 0.3,
) -> torch.Tensor:
    """Compute combined main + MTP loss.

    Args:
        main_logits: (B, S, V) — model output logits.
        mtp_logits_list: List of (B, S, V) — one per MTP head.
        targets: (B, S) — already shifted by 1 from input_ids.
        mtp_weight: Weight for the MTP loss component.

    Returns:
        Scalar loss (main_loss + mtp_weight * avg_mtp_loss).
    """
    V = main_logits.size(-1)
    main = F.cross_entropy(main_logits.reshape(-1, V), targets.reshape(-1))

    mtp_total = 0.0
    n_valid = 0
    for k, ml in enumerate(mtp_logits_list, start=1):
        if targets.size(1) <= k:
            continue
        pred = ml[:, :-k].reshape(-1, V)
        tgt = targets[:, k:].reshape(-1)
        mtp_total = mtp_total + F.cross_entropy(pred, tgt)
        n_valid += 1

    if n_valid > 0:
        mtp_total = mtp_total / n_valid

    return main + mtp_weight * mtp_total
