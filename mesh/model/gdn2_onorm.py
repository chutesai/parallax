"""Genesis-only GDN2 output normalization controls.

The floor uses sqrt(mean(y**2) + eps).clamp_min(floor), per value head.
Defaults leave the pinned fused module and the historical reference scan
untouched. The opt-in floor uses unfused torch ops; GPU timing is required.
"""
from __future__ import annotations

import math
import os
from dataclasses import replace

import torch
from torch import nn

EPS_ENV = "MESH_GDN2_ONORM_EPS"
FLOOR_ENV = "MESH_GDN2_ONORM_RMS_FLOOR"
DEFAULT_EPS = 1e-6
DEFAULT_FLOOR = 0.0
# Both are normalization scales; values above unity are outside this experiment.
UPPER_BOUND = 1.0
FIELDS = {"gdn2_onorm_eps": (EPS_ENV, DEFAULT_EPS),
          "gdn2_onorm_rms_floor": (FLOOR_ENV, DEFAULT_FLOOR)}


def validate_onorm(eps, floor):
    values = []
    for value, key, positive in ((eps, EPS_ENV, True), (floor, FLOOR_ENV, False)):
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a finite float") from exc
        lower_ok = number > 0 if positive else number >= 0
        if not math.isfinite(number) or not lower_ok or number > UPPER_BOUND:
            raise ValueError(f"{key} must be finite and in {'(0' if positive else '[0'}, {UPPER_BOUND:g}]")
        values.append(number)
    return tuple(values)


def assert_onorm_env(eps, floor, env=None):
    """Refuse ambient disagreement when building a saved/resumed model."""
    source = os.environ if env is None else env
    for value, key in ((eps, EPS_ENV), (floor, FLOOR_ENV)):
        if key in source:
            try:
                requested = float(source[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be a finite float") from exc
            if not math.isfinite(requested) or requested != value:
                raise ValueError(f"{key}={source[key]!r} disagrees with saved/configured value {value!r}")


def resolve_training_onorm(cfg, env=None):
    """Only called for a NEW training config, never by deserialization."""
    source = os.environ if env is None else env
    values = {field: source[key] if key in source and getattr(cfg, field) == default
              else getattr(cfg, field) for field, (key, default) in FIELDS.items()}
    eps, floor = validate_onorm(*values.values())
    if eps == cfg.gdn2_onorm_eps and floor == cfg.gdn2_onorm_rms_floor:
        return cfg
    return replace(cfg, gdn2_onorm_eps=eps, gdn2_onorm_rms_floor=floor)


def restore_onorm(cfg, saved, env=None):
    """Restore checkpoint knobs; legacy missing fields mean historical defaults."""
    from mesh.model.gdn2_limits import apply_saved_gdn2_limits

    return apply_saved_gdn2_limits(cfg, saved, env)


def resume_training_onorm(cfg, checkpoint, *, rank=0, sealed_file=None):
    """Compatibility entry point using the shared GDN2 resume payload reader."""
    import json
    from pathlib import Path
    from mesh.model.gdn2_limits import read_resume_gdn2_limit_payload

    saved = read_resume_gdn2_limit_payload(str(checkpoint).format(rank=rank)) if checkpoint else {}
    if not checkpoint and sealed_file:
        saved = json.loads(Path(sealed_file).read_text())
    return restore_onorm(cfg, saved)


def normalize_output(x, eps, floor):
    # FLA accumulates fp16/bf16/fp32 inputs in fp32 and casts only the final
    # gated output back. Preserve fp64 for CPU autograd validation.
    work = x if x.dtype == torch.float64 else x.float()
    denom = (work.square().mean(-1, keepdim=True) + eps).sqrt()
    return work / denom.clamp_min(floor)


class RMSNormSwishGateFloor(nn.Module):
    """Mesh replacement for the pinned call o_norm(o, gate).

    FLA's gain Parameter is reused under exactly the same state_dict name.
    Formula/dtype order follows fla/modules/fused_norm_gate.py: normalize,
    multiply gain, multiply gate and sigmoid(gate), then cast to input dtype.
    This implements the pinned two-argument call, not residual/prenorm APIs.
    """
    def __init__(self, original, eps, floor):
        super().__init__()
        self.eps, self.rms_floor = validate_onorm(eps, floor)
        activation = getattr(original, "activation", "swish")
        if getattr(original, "bias", None) is not None or activation not in ("swish", "silu"):
            raise ValueError("GDN2 floor requires an unbiased swish-gated RMS norm")
        self.register_parameter("weight", original.weight)
        self.register_parameter("bias", None)

    def forward(self, x, g):
        y = normalize_output(x, self.eps, self.rms_floor)
        dtype = y.dtype
        if self.weight is not None:
            y = y * self.weight.to(dtype)
        gate = g.to(dtype)
        return (y * gate * torch.sigmoid(gate)).to(x.dtype)
