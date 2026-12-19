"""Activation caching for the tiered worker system.

Composers run full forward passes and cache the post-norm activations
at each MoE layer, along with router decisions. Expert breeders then
use these cached activations to evaluate individual experts in isolation
without needing the full model or running inference.

Cache format on disk:
    cache_dir/
        manifest.json          — CacheManifest metadata
        layer_{i}_activations.pt  — post-norm activations (optionally quantized)
        layer_{i}_routing.pt      — router indices and weights
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class CacheManifest:
    """Metadata for a cached activation set.

    Breeders verify this manifest matches the current model version
    before consuming cached activations.
    """

    model_weight_hash: str  # SHA-256 of model state_dict
    seq_len: int
    n_tokens: int  # total tokens cached
    n_moe_layers: int
    layer_indices: list[int]  # which model layers are MoE
    dtype: str  # "float32", "float16", "int8"
    round_num: int = -1  # ES round when cache was created
    created_at: str = ""  # ISO timestamp

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> CacheManifest:
        with open(path) as f:
            data = json.load(f)
        return cls(**data)

    def is_compatible(self, model_hash: str) -> bool:
        """Check if this cache is compatible with the given model version."""
        return self.model_weight_hash == model_hash


@dataclass
class LayerCache:
    """Cached activations and routing decisions for one MoE layer."""

    activations: torch.Tensor  # (n_tokens, d_model) — post-norm
    indices: torch.Tensor  # (n_tokens, top_k) — selected expert indices
    weights: torch.Tensor  # (n_tokens, top_k) — routing weights


class ActivationCache:
    """Captures and stores MoE layer activations via forward hooks.

    Usage:
        cache = ActivationCache(model)
        cache.capture(input_ids)  # runs forward pass, captures activations
        cache.save("cache_dir/")

        # Later, on a breeder:
        cache = ActivationCache.load("cache_dir/")
        acts = cache.get_expert_activations(layer_idx=3, expert_idx=2)
    """

    def __init__(self, model: Optional[nn.Module] = None) -> None:
        self.model = model
        self.layer_caches: dict[int, LayerCache] = {}
        self.manifest: Optional[CacheManifest] = None

    def capture(
        self,
        input_ids: torch.Tensor,
        round_num: int = -1,
        quantize: Optional[str] = None,
    ) -> None:
        """Run a forward pass and capture MoE layer activations.

        Args:
            input_ids: (batch, seq_len) token IDs.
            round_num: ES round number for manifest.
            quantize: Optional compression — "float16" or "int8".
        """
        if self.model is None:
            raise RuntimeError("No model attached — use ActivationCache(model)")

        from mesh.model.moe import MoELayer

        # Find MoE layers.
        moe_layers: list[tuple[int, MoELayer]] = []
        for i, layer in enumerate(self.model.layers):
            if isinstance(layer, MoELayer):
                moe_layers.append((i, layer))

        if not moe_layers:
            raise ValueError("Model has no MoE layers")

        # Switch to eval mode to avoid mutating router load-tracking state.
        was_training = self.model.training
        self.model.eval()

        # Register hooks to capture post-norm activations and routing.
        captured: dict[int, dict] = {}
        handles = []

        for layer_idx, moe_layer in moe_layers:

            def make_norm_hook(idx, moe):
                def hook(module, input, output):
                    # output is the post-norm tensor.
                    captured.setdefault(idx, {})["activations"] = output.detach()

                return hook

            def make_router_hook(idx, moe):
                def hook(module, input, output):
                    indices, weights, logits = output
                    captured.setdefault(idx, {})["indices"] = indices.detach()
                    captured.setdefault(idx, {})["weights"] = weights.detach()

                return hook

            h1 = moe_layer.norm.register_forward_hook(make_norm_hook(layer_idx, moe_layer))
            h2 = moe_layer.router.register_forward_hook(make_router_hook(layer_idx, moe_layer))
            handles.append(h1)
            handles.append(h2)

        try:
            with torch.no_grad():
                self.model(input_ids)
        finally:
            for h in handles:
                h.remove()
            if was_training:
                self.model.train()

        # Store captured data.
        self.layer_caches.clear()
        n_tokens = 0
        for layer_idx, _ in moe_layers:
            data = captured[layer_idx]
            acts = data["activations"]
            # Flatten batch dimension.
            if acts.dim() == 3:
                acts = acts.reshape(-1, acts.shape[-1])
            n_tokens = acts.shape[0]

            if quantize == "float16":
                acts = acts.half()
            elif quantize == "int8":
                raise NotImplementedError(
                    "True int8 quantization with scale tracking is not yet implemented. "
                    "Use quantize='float16' for 2x compression."
                )

            self.layer_caches[layer_idx] = LayerCache(
                activations=acts.cpu(),
                indices=data["indices"].cpu(),
                weights=data["weights"].cpu(),
            )

        # Build manifest.
        from mesh.utils.checkpointing import model_weight_hash

        self.manifest = CacheManifest(
            model_weight_hash=model_weight_hash(self.model),
            seq_len=input_ids.shape[1],
            n_tokens=n_tokens,
            n_moe_layers=len(moe_layers),
            layer_indices=[idx for idx, _ in moe_layers],
            dtype=quantize or "float32",
            round_num=round_num,
        )

    def get_expert_activations(
        self, layer_idx: int, expert_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get cached activations for tokens routed to a specific expert.

        Args:
            layer_idx: Model layer index (must be an MoE layer).
            expert_idx: Expert index within the MoE layer.

        Returns:
            activations: (n_routed_tokens, d_model) — post-norm activations
            weights: (n_routed_tokens,) — routing weights for this expert
        """
        if layer_idx not in self.layer_caches:
            available = list(self.layer_caches.keys())
            raise KeyError(f"Layer {layer_idx} not cached. Available: {available}")
        lc = self.layer_caches[layer_idx]
        # Find tokens where this expert was selected.
        mask = (lc.indices == expert_idx).any(dim=-1)
        token_indices = mask.nonzero(as_tuple=True)[0]

        if len(token_indices) == 0:
            d_model = lc.activations.shape[-1]
            return torch.empty(0, d_model), torch.empty(0)

        acts = lc.activations[token_indices]

        # Extract the weight for this expert for each selected token.
        expert_mask = lc.indices[token_indices] == expert_idx
        expert_weights = (lc.weights[token_indices] * expert_mask.float()).sum(dim=-1)

        return acts, expert_weights

    def get_all_activations(self, layer_idx: int) -> torch.Tensor:
        """Get all cached activations for a layer (not filtered by expert).

        Args:
            layer_idx: Model layer index.

        Returns:
            (n_tokens, d_model) post-norm activations.
        """
        if layer_idx not in self.layer_caches:
            raise KeyError(f"Layer {layer_idx} not cached")
        return self.layer_caches[layer_idx].activations

    def save(self, cache_dir: str | Path) -> None:
        """Save cache to disk.

        Args:
            cache_dir: Directory to save into (created if needed).
        """
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        if self.manifest is None:
            raise RuntimeError("No cache captured yet — call capture() first")

        self.manifest.save(cache_dir / "manifest.json")

        for layer_idx, lc in self.layer_caches.items():
            torch.save(lc.activations, cache_dir / f"layer_{layer_idx}_activations.pt")
            torch.save(
                {"indices": lc.indices, "weights": lc.weights},
                cache_dir / f"layer_{layer_idx}_routing.pt",
            )

    @classmethod
    def load(cls, cache_dir: str | Path) -> ActivationCache:
        """Load cache from disk.

        Args:
            cache_dir: Directory containing cached files.

        Returns:
            ActivationCache with loaded data (no model attached).
        """
        cache_dir = Path(cache_dir)
        manifest = CacheManifest.load(cache_dir / "manifest.json")

        cache = cls(model=None)
        cache.manifest = manifest

        for layer_idx in manifest.layer_indices:
            acts = torch.load(
                cache_dir / f"layer_{layer_idx}_activations.pt",
                weights_only=True,
            )
            routing = torch.load(
                cache_dir / f"layer_{layer_idx}_routing.pt",
                weights_only=True,
            )
            cache.layer_caches[layer_idx] = LayerCache(
                activations=acts,
                indices=routing["indices"],
                weights=routing["weights"],
            )

        return cache
