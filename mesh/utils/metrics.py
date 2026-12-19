"""Training metrics: loss, perplexity, expert utilization, router entropy.

Shared between the ES and backprop training scripts to ensure
identical evaluation methodology.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from mesh.model.moe import MoELayer
from mesh.model.mtp import mtp_loss


def chunked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Memory-efficient cross-entropy that chunks along the token dimension.

    Avoids materializing (n_tokens, vocab_size) softmax buffer all at once.
    Critical for large vocab (128K) with large batch*seq products.

    Args:
        logits: (n_tokens, vocab_size) or (batch, seq, vocab_size)
        targets: (n_tokens,) or (batch, seq)
        chunk_size: tokens per chunk (4096 = ~1GB for 128K vocab in bf16)

    Returns:
        Scalar loss tensor (mean reduction).
    """
    logits_flat = logits.reshape(-1, logits.shape[-1])
    targets_flat = targets.reshape(-1)
    n = logits_flat.shape[0]

    if n <= chunk_size:
        return F.cross_entropy(logits_flat, targets_flat)

    total_loss = torch.tensor(0.0, device=logits.device, dtype=torch.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk_loss = F.cross_entropy(
            logits_flat[start:end], targets_flat[start:end], reduction="sum"
        )
        total_loss = total_loss + chunk_loss
    return total_loss / n


def compute_model_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    mtp_weight: float = 0.0,
) -> torch.Tensor:
    """Shared loss computation: CE or CE+MTP depending on config.

    Args:
        model: The model (forward returns logits, forward_with_mtp returns logits + mtp_logits).
        input_ids: (batch, seq_len)
        targets: (batch, seq_len)
        mtp_weight: Weight for MTP loss component. 0 = plain CE.

    Returns:
        Scalar loss tensor.
    """
    if hasattr(model, "forward_hidden") and hasattr(model, "lm_head"):
        from mesh.utils.linear_cross_entropy import chunked_lm_mtp_loss

        hidden = model.forward_hidden(input_ids)
        return chunked_lm_mtp_loss(
            model,
            hidden,
            targets,
            mtp_weight=mtp_weight,
        )

    if (
        mtp_weight > 0
        and hasattr(model, "forward_with_mtp")
        and hasattr(model, "mtp_heads")
        and len(model.mtp_heads) > 0
    ):
        main_logits, mtp_logits = model.forward_with_mtp(input_ids)
        return mtp_loss(main_logits, mtp_logits, targets, mtp_weight)
    else:
        logits = model(input_ids)
        return chunked_cross_entropy(logits, targets)


def cross_entropy_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute cross-entropy loss for language modeling.

    Args:
        model: The model (forward returns logits).
        input_ids: (batch, seq_len)
        targets: (batch, seq_len)

    Returns:
        Scalar loss tensor.
    """
    logits = model(input_ids)  # (batch, seq_len, vocab_size)
    # Flatten for cross_entropy.
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
    )
    return loss


def perplexity(loss: float) -> float:
    """Compute perplexity from cross-entropy loss."""
    return math.exp(min(loss, 100))  # clamp to avoid overflow


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    dataset,
    batch_size: int,
    n_batches: int,
    seq_len: int,
    device: torch.device,
    mtp_weight: float = 0.0,
) -> float:
    """Evaluate average loss over multiple contiguous batches.

    Uses contiguous batches from the start of the dataset for
    deterministic evaluation.

    Args:
        model: The model.
        dataset: TokenDataset instance.
        batch_size: Sequences per batch.
        n_batches: Number of batches to evaluate.
        seq_len: Sequence length.
        device: Device to run on.
        mtp_weight: Weight for MTP loss component. 0 = plain CE.

    Returns:
        Average loss (CE or CE+MTP).
    """
    was_training = model.training
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.inference_mode():
        for i in range(n_batches):
            offset = i * batch_size * seq_len
            try:
                ids, tgt = dataset.get_contiguous_batch(batch_size, offset=offset)
            except ValueError:
                break
            ids, tgt = ids.to(device), tgt.to(device)
            loss = compute_model_loss(model, ids, tgt, mtp_weight)
            total_loss += loss.item()
            count += 1
    if was_training:
        model.train()
    if count == 0:
        return float("inf")
    return total_loss / count


@dataclass
class ExpertUtilization:
    """Track per-expert token routing statistics."""

    n_experts: int
    counts: torch.Tensor = field(init=False)
    total_tokens: int = 0

    def __post_init__(self):
        self.counts = torch.zeros(self.n_experts)

    def update(self, indices: torch.Tensor) -> None:
        """Update counts from router indices.

        Args:
            indices: (n_tokens, top_k) expert indices from router.
        """
        for idx in indices.reshape(-1):
            self.counts[idx.item()] += 1
        self.total_tokens += indices.shape[0]

    def fractions(self) -> torch.Tensor:
        """Per-expert fraction of total token-expert assignments."""
        total = self.counts.sum()
        if total == 0:
            return torch.zeros(self.n_experts)
        return self.counts / total

    def min_fraction(self) -> float:
        """Minimum expert utilization fraction."""
        f = self.fractions()
        return f.min().item()

    def has_collapse(self, threshold: float = 0.05) -> bool:
        """Check if any expert is below threshold of fair share.

        Args:
            threshold: Fraction of fair-share below which is "collapsed".
        """
        fair_share = 1.0 / self.n_experts
        return self.min_fraction() < (threshold * fair_share)

    def reset(self):
        self.counts.zero_()
        self.total_tokens = 0


def collect_expert_utilization(model: nn.Module) -> dict[int, torch.Tensor]:
    """Collect expert load counts from all MoE layers.

    Args:
        model: MeshModel with MoE layers.

    Returns:
        Dict mapping layer index to expert load counts tensor.
    """
    result = {}
    for i, layer in enumerate(model.layers):
        if isinstance(layer, MoELayer):
            result[i] = layer.router.expert_load_counts.clone()
    return result


def router_entropy(model: nn.Module) -> dict[int, float]:
    """Compute router gate entropy for each MoE layer.

    Higher entropy = more uniform routing. Decreasing entropy over
    training indicates the router is learning to specialize.

    Must be called after a forward pass (uses stored load counts).

    Args:
        model: MeshModel with MoE layers.

    Returns:
        Dict mapping layer index to entropy value.
    """
    result = {}
    for i, layer in enumerate(model.layers):
        if isinstance(layer, MoELayer):
            counts = layer.router.expert_load_counts
            total = counts.sum()
            if total == 0:
                result[i] = 0.0
                continue
            probs = counts / total
            # Avoid log(0).
            probs = probs.clamp(min=1e-10)
            entropy = -(probs * probs.log()).sum().item()
            result[i] = entropy
    return result


class ThroughputTracker:
    """Track training throughput (tokens/sec, evals/sec)."""

    def __init__(self):
        self.start_time = time.time()
        self.total_tokens = 0
        self.total_evals = 0
        self._round_start = None

    def start_round(self):
        self._round_start = time.time()

    def end_round(self, tokens: int, evals: int = 1) -> dict[str, float]:
        """Record end of round and return timing info.

        Args:
            tokens: Tokens processed this round.
            evals: Number of forward evaluations this round.

        Returns:
            Dict with round_time, tokens_per_sec, evals_per_sec.
        """
        now = time.time()
        round_time = now - (self._round_start or now)
        self.total_tokens += tokens
        self.total_evals += evals

        elapsed = now - self.start_time
        return {
            "round_time": round_time,
            "tokens_per_sec": self.total_tokens / max(elapsed, 1e-6),
            "evals_per_sec": self.total_evals / max(elapsed, 1e-6),
            "elapsed": elapsed,
        }
