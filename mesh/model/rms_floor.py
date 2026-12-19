"""Pre-norm rms floor: ``x / max(rms, floor)`` instead of ``x / rms``.

reports/gradnorm_family_probe_20260912.md section 4: after layer 0 the
residual stream entering the layer-1 and layer-2 pre-norms is collapsed
(median token 3.5x, p01 37x below the design scale), and an RMSNorm's
backward scales as ``1/rms(input)``, so those two pre-norms multiply the
gradient reaching layer 0 by ~45x (median) to ~800x (tail).  A floor caps
that factor at ``1/floor``.

Implementation: the unfloored output (the exact same ``F.rms_norm`` call the
class makes today) is multiplied by ``min(1, sqrt(ms + eps) / floor)``.  For
every token whose rms is at or above the floor the factor is exactly ``1.0``
and the multiplication is an identity in IEEE arithmetic -- forward AND
backward stay bit-identical to the unfloored path (the clamp's gradient is
zero there).  Below the floor the token's output is ``x * weight / floor``:
the model function changes, which is why the floor is a sealed recipe change
(restart-level), never a hot patch.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def rms_norm_floored(
    x: torch.Tensor, weight: torch.Tensor, eps: float, floor: float
) -> torch.Tensor:
    """RMSNorm whose per-token denominator is ``max(sqrt(ms + eps), floor)``."""
    if floor <= 0.0:
        raise ValueError("rms floor must be > 0")
    if hasattr(F, "rms_norm"):
        out = F.rms_norm(x, (x.shape[-1],), weight, eps).to(x.dtype)
    else:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (x.float() * scale).to(x.dtype) * weight
    mean_square = x.float().pow(2).mean(dim=-1, keepdim=True)
    ratio = ((mean_square + eps).sqrt() / float(floor)).clamp(max=1.0)
    return out * ratio.to(out.dtype)
