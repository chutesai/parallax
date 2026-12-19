"""Publication-loss sampling adapter (NEXT section 5 telemetry).

Integration item: T2 exposes a PURE ``requantize_sample(coordinator, item,
masters)`` (ternary codes + alphas for the given fp32 masters with no
incumbent, hysteresis or scale-version mutation). Until it is wired here
``publication_loss`` raises NotImplementedError and the coordinator's call
site records the gap once; the sampling cadence
``FederatedReLoRACoordinator.publication_loss_sample_every`` defaults to 0.
"""
from __future__ import annotations


def requantize_sample(coordinator, item, masters):
    raise NotImplementedError("T2 pure requantize_sample(...) is not wired into T1 yet")


def publication_loss(coordinator, item, *, owner_only, corrected):
    """Relative quantization error of the owner-only publication and of the
    owner-plus-correction publication through the real quantizer."""
    import torch
    result = {}
    for name, masters in (("owner_only", owner_only), ("corrected", corrected)):
        codes, alphas = requantize_sample(coordinator, item, masters)
        num = den = 0.0
        for master, code, alpha in zip(masters, codes, alphas, strict=True):
            dequant = code.to(master.device).float() * float(alpha)
            num += float((master.float() - dequant).square().sum())
            den += float(master.float().square().sum())
        result[f"{name}_rel_error"] = (num / max(den, 1e-30)) ** 0.5
    return result
