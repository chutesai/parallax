"""Checkpoint save/load and model versioning utilities.

Provides:
- Full checkpoint save/load (model + optimizer + ES state)
- Model weight hashing for cache manifest compatibility
- Per-expert weight extraction for breeder distribution
- Version tracking (round → weight hash mapping)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


def model_weight_hash(model: nn.Module) -> str:
    """Compute a deterministic hash of the model's weights.

    Used for cache manifest compatibility checking — breeders verify
    their activation cache was generated from the same model version.

    Args:
        model: The model to hash.

    Returns:
        Hex SHA-256 hash string (first 16 chars for brevity).
    """
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        h.update(name.encode())
        # Use float32 bytes for determinism regardless of param dtype.
        h.update(param.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: object,
    round_num: int,
    extra: Optional[dict] = None,
) -> str:
    """Save a full training checkpoint.

    Saves model weights, optimizer state (from optimizer.state_dict()),
    round number, and model weight hash.

    Args:
        path: File path for the checkpoint.
        model: The model.
        optimizer: The EggrollOptimizer (or any object with state_dict()).
        round_num: Current ES round number.
        extra: Optional additional metadata to save.

    Returns:
        Model weight hash string.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    weight_hash = model_weight_hash(model)

    checkpoint = {
        "round_num": round_num,
        "weight_hash": weight_hash,
        "model_state_dict": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    if extra:
        checkpoint["extra"] = extra

    torch.save(checkpoint, path)
    return weight_hash


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: object,
) -> dict:
    """Load a training checkpoint.

    Args:
        path: Checkpoint file path.
        model: The model (weights will be loaded).
        optimizer: The EggrollOptimizer (state will be loaded).

    Returns:
        Dict with "round_num", "weight_hash", and optional "extra".
    """
    checkpoint = torch.load(path, weights_only=False)

    # Load model weights explicitly (don't rely on optimizer embedding them).
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    return {
        "round_num": checkpoint["round_num"],
        "weight_hash": checkpoint["weight_hash"],
        "extra": checkpoint.get("extra"),
    }


def save_version_log(
    path: str | Path,
    round_num: int,
    weight_hash: str,
    metrics: Optional[dict] = None,
) -> None:
    """Append to a version log tracking round → weight hash.

    Args:
        path: Path to the JSON log file.
        round_num: ES round number.
        weight_hash: Model weight hash at this round.
        metrics: Optional training metrics (loss, etc.).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    entries = []
    if path.exists():
        with open(path) as f:
            entries = json.load(f)

    entry = {"round_num": round_num, "weight_hash": weight_hash}
    if metrics:
        entry["metrics"] = metrics
    entries.append(entry)

    with open(path, "w") as f:
        json.dump(entries, f, indent=2)


def load_version_log(path: str | Path) -> list[dict]:
    """Load the version log.

    Returns:
        List of entries with "round_num", "weight_hash", optional "metrics".
    """
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def extract_expert_weights(
    model: nn.Module,
    layer_idx: int,
    expert_idx: int,
) -> dict[str, torch.Tensor]:
    """Extract a single expert's weights from the model.

    Convenience wrapper around model.extract_expert() that also works
    with raw MoELayer instances.

    Args:
        model: MeshModel or MoELayer.
        layer_idx: Layer index (ignored if model is MoELayer directly).
        expert_idx: Expert index.

    Returns:
        Expert state dict.
    """
    from mesh.model.moe import MoELayer

    if isinstance(model, MoELayer):
        return model.extract_expert(expert_idx)

    # Assume MeshModel with .layers attribute.
    layer = model.layers[layer_idx]
    if not isinstance(layer, MoELayer):
        raise TypeError(f"Layer {layer_idx} is {type(layer).__name__}, not MoELayer")
    return layer.extract_expert(expert_idx)
