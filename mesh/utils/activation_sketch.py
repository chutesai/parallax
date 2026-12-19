"""Activation sketches for v4 production-faithful expert breeders.

A sketch captures the minimal information a Tier 3 worker needs to evaluate
expert perturbations WITHOUT access to the full model:
  - expert_inputs: subsampled post-norm activations routed to this expert
  - output_gradients: d(loss)/d(expert_output) via VJP (not full backward)

Workers compute reference_outputs locally by running the unperturbed expert
on expert_inputs once at startup, so we don't need to ship them.

Sketches are transported as int8+scale or HQ4-compressed. After deserialization,
HQ4 data is stored as float with scale=1.0 (no int8 round-trip); non-HQ4 paths
remain int8+scale. At Nemotron-3 Nano scale, a 1K-token sketch is ~5.4 MB per expert.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class ExpertControlSignal:
    """Control signals from Composer to Worker (~50 bytes per expert per cycle).

    Workers adapt their search strategy based on these signals.
    """

    improvement: float = 0.0
    accept_rate_ema: float = 0.5
    routing_drift: int = 0
    sketch_age: int = 0
    cache_validity: int = 255
    support_count: int = 0
    grad_norm: float = 0.0
    proxy_calibration: int = 128
    delta_norm_budget: float = 1.0
    interference_score: int = 0

    def to_bytes(self) -> bytes:
        """Serialize to compact binary (~28 bytes)."""
        import struct

        return struct.pack(
            "<eeBBBHeBBe",
            self.improvement,
            self.accept_rate_ema,
            self.routing_drift,
            self.sketch_age,
            self.cache_validity,
            self.support_count,
            self.grad_norm,
            self.proxy_calibration,
            self.interference_score,
            self.delta_norm_budget,
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> ExpertControlSignal:
        import struct

        vals = struct.unpack("<eeBBBHeBBe", data)
        return cls(
            improvement=vals[0],
            accept_rate_ema=vals[1],
            routing_drift=vals[2],
            sketch_age=vals[3],
            cache_validity=vals[4],
            support_count=vals[5],
            grad_norm=vals[6],
            proxy_calibration=vals[7],
            interference_score=vals[8],
            delta_norm_budget=vals[9],
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> ExpertControlSignal:
        with open(path) as f:
            data = json.load(f)
        return cls(**data)


@dataclass
class ExpertSketch:
    """Activation sketch for one expert at one MoE layer.

    Contains the minimal information for Taylor proxy fitness evaluation.
    Tensors are stored as int8 + scale for transport, or as float with
    scale=1.0 when HQ4 decompression produces floats directly.
    """

    layer_idx: int
    expert_idx: int
    n_tokens: int
    d_model: int

    # Core sketch tensors (int8+scale for transport, or float+scale=1.0 after HQ4 decompress)
    expert_inputs: torch.Tensor  # (n_tokens, dim)
    expert_inputs_scale: float
    output_gradients: torch.Tensor  # (n_tokens, dim)
    output_gradients_scale: float

    # Optional routing weights for weighted proxy
    routing_weights: Optional[torch.Tensor] = None  # (n_tokens,) float16

    def dequantize_inputs(self) -> torch.Tensor:
        """Dequantize expert_inputs to float32."""
        return self.expert_inputs.float() * self.expert_inputs_scale

    def dequantize_gradients(self) -> torch.Tensor:
        """Dequantize output_gradients to float32."""
        return self.output_gradients.float() * self.output_gradients_scale

    def size_bytes(self) -> int:
        """Total sketch size in bytes."""
        total = self.expert_inputs.nelement() * self.expert_inputs.element_size()
        total += self.output_gradients.nelement() * self.output_gradients.element_size()
        total += 8  # two float32 scales
        if self.routing_weights is not None:
            total += self.routing_weights.nelement() * self.routing_weights.element_size()
        return total

    def to(self, device: torch.device) -> ExpertSketch:
        """Move sketch tensors to device (returns new ExpertSketch)."""
        rw = self.routing_weights.to(device) if self.routing_weights is not None else None
        return ExpertSketch(
            layer_idx=self.layer_idx,
            expert_idx=self.expert_idx,
            n_tokens=self.n_tokens,
            d_model=self.d_model,
            expert_inputs=self.expert_inputs.to(device),
            expert_inputs_scale=self.expert_inputs_scale,
            output_gradients=self.output_gradients.to(device),
            output_gradients_scale=self.output_gradients_scale,
            routing_weights=rw,
        )

    def save(self, path: Path) -> None:
        """Save sketch to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "layer_idx": self.layer_idx,
            "expert_idx": self.expert_idx,
            "n_tokens": self.n_tokens,
            "d_model": self.d_model,
            "expert_inputs": self.expert_inputs,
            "expert_inputs_scale": self.expert_inputs_scale,
            "output_gradients": self.output_gradients,
            "output_gradients_scale": self.output_gradients_scale,
            "routing_weights": self.routing_weights,
        }
        torch.save(data, path)

    @classmethod
    def load(cls, path: Path) -> ExpertSketch:
        """Load sketch from disk."""
        data = torch.load(path, weights_only=True)
        return cls(**data)


def quantize_to_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Per-tensor symmetric int8 quantization.

    Args:
        tensor: Float tensor to quantize.

    Returns:
        (int8_tensor, scale) where original ≈ int8_tensor.float() * scale
    """
    amax = tensor.abs().amax().item()
    if amax == 0:
        return torch.zeros_like(tensor, dtype=torch.int8), 1.0
    scale = amax / 127.0
    quantized = (tensor / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def generate_sketches(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    max_tokens_per_expert: int = 1024,
    include_routing_weights: bool = True,
    loss_fn: Optional[callable] = None,
    mtp_weight: float = 0.0,
) -> dict[tuple[int, int], ExpertSketch]:
    """Generate activation sketches for all experts in all MoE layers.

    Runs a forward + backward pass with hooks to capture:
    - Post-norm activations and routing decisions (forward hooks)
    - d(loss)/d(layer_output) for each MoE layer (backward hooks)

    Note: this does a full backward pass (not a cheap VJP). At production
    scale, the Composer has the full model anyway, so backward cost is
    acceptable — it's a one-time cost per cycle amortized over many workers.

    Args:
        model: The full MeshModel (Composer has this).
        input_ids: (batch, seq_len) input token IDs.
        targets: (batch, seq_len) target token IDs for loss.
        max_tokens_per_expert: Maximum tokens to include per expert sketch.
        include_routing_weights: Include routing weights in sketch.
        loss_fn: Optional custom loss function(logits, targets) -> scalar.
            Defaults to cross-entropy. Ignored if mtp_weight > 0.
        mtp_weight: Weight for MTP loss component. 0 = plain CE.

    Returns:
        Dict mapping (layer_idx, expert_idx) -> ExpertSketch.
    """
    from mesh.model.moe import MoELayer

    # Find MoE layers
    moe_layers: list[tuple[int, MoELayer]] = []
    for i, layer in enumerate(model.layers):
        if isinstance(layer, MoELayer):
            moe_layers.append((i, layer))

    if not moe_layers:
        raise ValueError("Model has no MoE layers")

    next(model.parameters()).device
    was_training = model.training
    model.eval()

    # Capture post-norm activations, routing decisions, and output gradients.
    # Strategy: register forward hooks to capture activations + routing,
    # then use a full_backward_hook on each MoE layer to capture d(loss)/d(output).
    # This avoids the complexity of detach/reattach graph manipulation.
    captured_norms: dict[int, torch.Tensor] = {}
    captured_routing: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    output_grads: dict[int, torch.Tensor] = {}
    handles = []

    for layer_idx, moe_layer in moe_layers:

        def make_norm_hook(idx):
            def hook(module, inp, output):
                captured_norms[idx] = output.detach()

            return hook

        def make_router_hook(idx):
            def hook(module, inp, output):
                indices, weights, _logits = output
                captured_routing[idx] = (indices.detach(), weights.detach())

            return hook

        def make_grad_hook(idx):
            def hook(module, grad_input, grad_output):
                # grad_output[0] is d(loss)/d(layer_output), shape (batch, seq, d_model)
                output_grads[idx] = grad_output[0].detach()

            return hook

        handles.append(moe_layer.norm.register_forward_hook(make_norm_hook(layer_idx)))
        handles.append(moe_layer.router.register_forward_hook(make_router_hook(layer_idx)))
        handles.append(moe_layer.register_full_backward_hook(make_grad_hook(layer_idx)))

    # Enable grad temporarily for backward pass (we need the graph)
    # We don't need param gradients, just activation gradients via hooks.
    # Enable requires_grad on a minimal set: just the embedding output.
    # Actually, simplest: enable requires_grad on all params temporarily.
    params_were_grad = {}
    for name, p in model.named_parameters():
        params_were_grad[name] = p.requires_grad
        p.requires_grad_(True)

    try:
        # Forward + backward — hooks capture everything
        if mtp_weight > 0 and loss_fn is None:
            from mesh.utils.metrics import compute_model_loss

            loss = compute_model_loss(model, input_ids, targets, mtp_weight)
        elif loss_fn is not None:
            logits = model(input_ids)
            loss = loss_fn(logits, targets)
        else:
            logits = model(input_ids)
            logits_flat = logits.reshape(-1, logits.size(-1))
            targets_flat = targets.reshape(-1)
            loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)

        # Backward pass triggers the grad hooks
        loss.backward()

    finally:
        for h in handles:
            h.remove()
        # Restore requires_grad state and clear accumulated gradients
        for name, p in model.named_parameters():
            p.requires_grad_(params_were_grad.get(name, False))
            p.grad = None
        if was_training:
            model.train()

    # Build sketches for each expert
    sketches: dict[tuple[int, int], ExpertSketch] = {}

    for layer_idx, moe_layer in moe_layers:
        if layer_idx not in captured_norms or layer_idx not in captured_routing:
            continue

        norms = captured_norms[layer_idx]  # (batch, seq, d_model) or (batch*seq, d_model)
        if norms.dim() == 3:
            norms = norms.reshape(-1, norms.shape[-1])

        indices, weights = captured_routing[layer_idx]  # (n_tokens, top_k)
        grad = output_grads[layer_idx]  # (batch, seq, d_model)
        if grad.dim() == 3:
            grad = grad.reshape(-1, grad.shape[-1])

        d_model = norms.shape[-1]

        # Handle LatentMoE: if latent projections exist, apply them
        # The sketch should be in whatever space the expert operates in.
        has_latent = moe_layer.latent_dim is not None
        if has_latent:
            # Project inputs to latent space (expert operates there)
            with torch.no_grad():
                norms_for_expert = moe_layer.latent_down(norms)
            # For gradients, we need d(loss)/d(expert_output_in_latent_space)
            # expert output goes through latent_up, so grad_latent = latent_up.T @ grad
            with torch.no_grad():
                grad_for_expert = grad @ moe_layer.latent_up.weight  # (n, latent)
            sketch_dim = moe_layer.latent_dim
        else:
            norms_for_expert = norms
            grad_for_expert = grad
            sketch_dim = d_model

        for expert_idx in range(moe_layer.n_routed_experts):
            # Find tokens routed to this expert
            mask = (indices == expert_idx).any(dim=-1)
            token_indices = mask.nonzero(as_tuple=True)[0]

            if len(token_indices) == 0:
                continue

            # Get routing weights for this expert
            expert_mask = indices[token_indices] == expert_idx
            expert_weights = (weights[token_indices] * expert_mask.float()).sum(dim=-1)

            # Subsample if too many tokens
            if len(token_indices) > max_tokens_per_expert:
                # Importance sampling: prefer tokens with higher routing weight
                probs = expert_weights.float()
                probs = probs / probs.sum()
                sample_idx = torch.multinomial(probs, max_tokens_per_expert, replacement=False)
                sample_idx = sample_idx.sort().values
                token_indices = token_indices[sample_idx]
                expert_weights = expert_weights[sample_idx]

            # Extract inputs and gradients for this expert's tokens
            expert_inputs = norms_for_expert[token_indices].float()
            expert_grads = grad_for_expert[token_indices].float()

            # Quantize to int8
            inputs_q, inputs_scale = quantize_to_int8(expert_inputs)
            grads_q, grads_scale = quantize_to_int8(expert_grads)

            rw = expert_weights.half() if include_routing_weights else None

            sketches[(layer_idx, expert_idx)] = ExpertSketch(
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                n_tokens=len(token_indices),
                d_model=sketch_dim,
                expert_inputs=inputs_q.cpu(),
                expert_inputs_scale=inputs_scale,
                output_gradients=grads_q.cpu(),
                output_gradients_scale=grads_scale,
                routing_weights=rw.cpu() if rw is not None else None,
            )

    return sketches


def save_sketches(
    sketches: dict[tuple[int, int], ExpertSketch],
    output_dir: Path,
) -> None:
    """Save all sketches to a directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for (layer_idx, expert_idx), sketch in sketches.items():
        sketch.save(output_dir / f"sketch_L{layer_idx}_E{expert_idx}.pt")

    # Save manifest
    manifest = {
        "n_sketches": len(sketches),
        "experts": [
            {
                "layer_idx": li,
                "expert_idx": ei,
                "n_tokens": s.n_tokens,
                "d_model": s.d_model,
            }
            for (li, ei), s in sketches.items()
        ],
    }
    with open(output_dir / "sketch_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


def load_sketches(sketch_dir: Path) -> dict[tuple[int, int], ExpertSketch]:
    """Load all sketches from a directory."""
    manifest_path = sketch_dir / "sketch_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No sketch manifest at {manifest_path}")

    with open(manifest_path) as f:
        manifest = json.load(f)

    sketches = {}
    for entry in manifest["experts"]:
        li, ei = entry["layer_idx"], entry["expert_idx"]
        path = sketch_dir / f"sketch_L{li}_E{ei}.pt"
        sketches[(li, ei)] = ExpertSketch.load(path)

    return sketches
