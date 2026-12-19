"""Owner fold policies and pure fixed-support scale fitting."""
from dataclasses import dataclass
import math
import os

import torch


@dataclass(frozen=True)
class QuantizerPolicy:
    ls_refresh: bool = False
    ls_bound: float = .01
    support_decay: float = 0.0


def snapshot_policy(controls=None, *, row_scales=False):
    enabled = os.environ.get('MESH_TERNARY_LS_REFRESH', '1' if row_scales else '0') == '1'
    bound = float(os.environ.get('MESH_TERNARY_LS_BOUND', '.01'))
    decay = float(os.environ.get('MESH_TERNARY_SUPPORT_DECAY', '0'))
    if controls is not None:
        controls.poll()
        entries = controls.active()
        entry = entries.get('ls_refresh')
        if entry is not None:
            enabled, bound = entry.enabled, entry.bound
        entry = entries.get('support_decay')
        if entry is not None:
            decay = entry.rate if entry.enabled else 0.0
    if not math.isfinite(bound) or not 0 <= bound <= .01:
        raise ValueError('LS scale bound must be finite and in [0, .01]')
    if not math.isfinite(decay) or not 0 <= decay <= .01:
        raise ValueError('support decay must be finite and in [0, .01]')
    return QuantizerPolicy(ls_refresh=enabled and row_scales, ls_bound=bound,
                           support_decay=decay)


@torch.no_grad()
def decay_nonkept_pairs(master, codes, rate):
    """One committed fold's support stabilization, preserving kept pairs."""
    if not math.isfinite(rate) or not 0 <= rate <= .01:
        raise ValueError('support decay must be finite and in [0, .01]')
    if rate == 0:
        return
    from mesh.model.federated_relora import _ternary_24_pattern
    if _ternary_24_pattern() != "pair8":
        raise ValueError("decay_nonkept_pairs requires MESH_TERNARY_24_PATTERN=pair8")
    kept = codes.to(master.device).reshape(-1, 2).ne(0).any(-1, keepdim=True)
    pairs = master.reshape(-1, 2)
    pairs.copy_(torch.where(kept, pairs, pairs * (1 - rate)))


@torch.no_grad()
def fit_row_scales(master, codes, previous, bound=.01):
    """Fit the SELECTED, frozen trits. Return canonical FP16 values as FP32."""
    if not math.isfinite(bound) or not 0 <= bound <= .01:
        raise ValueError('LS scale bound must be finite and in [0, .01]')
    trits = codes.float()
    denominator = trits.square().sum(-1)
    fitted = (master.float() * trits).sum(-1) / denominator.clamp_min(1)
    low, high = previous * (1 - bound), previous * (1 + bound)
    fitted = torch.where(denominator > 0, fitted, previous).clamp(min=low, max=high)
    half = fitted.half()
    outside = (half.float() < low) | (half.float() > high) | ((half.float() / previous - 1).abs() > bound)
    half = torch.where(outside, torch.nextafter(half, previous.half()), half)
    return half.float()
