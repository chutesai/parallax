"""The kit's fold requantization for the configuration an owner slot runs, with fewer passes.

Used only under the sealed lean fold (``mesh.runtime.expert_owner_host_merge.SEALED_FOLD_LEAN``).
``lean_requantize_masters`` has the signature of the kit's ``requantize_masters`` and returns the
SAME codes and scales, bit for bit (``tests/runtime/test_expert_owner_host_requant.py``).  It
covers exactly one configuration and hands every other one to the kit's function unchanged:

* the 2:4 pair pattern (``pair8``), one scalar scale per matrix (no per-row scales);
* a positive hysteresis with the previous codes present;
* no least-squares scale refresh and no support decay in the fold policy;
* single precision two-dimensional masters whose scores contain no value that is not a number.

What is the same and why:

* every floating point expression that decides a code or a scale is the kit's, written the same
  way on the same types: the scale (``abs().mean()`` of the master in its own shape, the moving
  average in Python floats), ``round(master / scale).clamp(-1, 1)``, the pair score
  ``((2 * scale * |m| - scale ** 2).clamp_min(0) * (code != 0)).sum(-1) + incumbent * bonus``, and
  the element band's two comparisons of ``|m|`` with ``scale * (1 +- h) / 2``.  ``|m|`` and
  ``previous != 0`` are computed once and used by both steps; the kit computes each twice from
  the same inputs with the same operation, so the values are the same.
* the kit chooses the two kept pairs of a group of four by two stable sorts: the pairs are first
  put incumbents first (in index order within each class), then sorted by descending score, equal
  scores keeping that order.  So pair i stands before pair j exactly when its score is greater,
  or the scores are equal and (i is an incumbent and j is not, or both are alike and i < j).
  This is a total order when no score is "not a number", and a pair is kept exactly when fewer
  than two pairs stand before it.  ``_top_two_of_four`` evaluates that statement with six score
  comparisons and boolean logic: no arithmetic, nothing to round.  Scores that are not numbers
  (the library sorts them by a rule of its own) send the whole call to the kit's function.
* the kit zeroes the pairs that are not kept and then replaces, inside pairs kept before and now,
  each code by the banded one; here the two selections are made in one expression with the same
  conditions.

What is NOT computed (the kit treats all of it as telemetry; nothing but logging reads it):
``quant_residual_norm`` and ``master_norm`` are returned as "not a number" (the logged ratio
``update_over_master`` is then skipped by the kit), ``quant_near_threshold_frac`` and
``quant_near_zero_mass`` are absent, and the counts of changed codes by class are absent.
``fold_hysteresis_margin`` and ``scale_changed`` are exact.
"""
from __future__ import annotations

import math
from typing import Any


def _top_two_of_four(score, incumbent):
    """``[groups, 4]`` scores (no value that is not a number) and incumbency -> the kit's keep mask."""
    import torch

    s = score.t().contiguous()
    c = incumbent.t().contiguous()
    not_c = ~c
    # before[(i, j)] for i < j: pair i stands before pair j
    before: dict[tuple[int, int], Any] = {}
    for i in range(4):
        for j in range(i + 1, 4):
            tie = s[i] == s[j]
            tie &= c[i] | not_c[j]
            tie |= s[i] > s[j]
            before[(i, j)] = tie
    keep = torch.empty_like(c)
    for i in range(4):
        # the three statements "pair j stands before pair i"
        x, y, z = [before[(j, i)] if j < i else ~before[(i, j)] for j in range(4) if j != i]
        two = x & y
        two |= x & z
        two |= y & z
        keep[i] = ~two
    return keep.t().contiguous()


def _covered(masters, old_alphas, *, ternary_24, previous_codes, hysteresis, policy, kit) -> bool:
    import torch

    if not ternary_24 or kit._ternary_24_pattern() != "pair8":
        return False
    if previous_codes is None or not isinstance(hysteresis, float) or not math.isfinite(hysteresis):
        return False
    if not 0.0 < hysteresis <= kit.TERNARY_HYSTERESIS_MAX:
        return False
    if policy is not None and (getattr(policy, "ls_refresh", False) or getattr(policy, "support_decay", 0)):
        return False
    if len(masters) != len(old_alphas) or not masters:
        return False
    for master, alpha in zip(masters, old_alphas):
        if not isinstance(alpha, float) or not math.isfinite(alpha):
            return False
        if not isinstance(master, torch.Tensor) or master.dtype != torch.float32 or master.ndim != 2:
            return False
        if master.numel() == 0 or master.numel() % 8:
            return False
    if not isinstance(previous_codes, torch.Tensor) or previous_codes.dtype != torch.int8:
        return False
    return previous_codes.numel() == sum(m.numel() for m in masters)


def lean_requantize_masters(masters, old_alphas, *, kit_function, counters=None, arithmetic: int = 0, **kw):
    """Drop-in for the kit's ``requantize_masters`` (module docstring).  ``kit_function``: the kit's
    own function, called for every configuration that is not covered.  ``arithmetic`` 1 (the sealed
    ``expert_owner_host_merge.SEALED_FOLD_ARITH``): the mean of |master| of a scale update is the
    fixed-order double precision sum divided by the count and rounded to single precision once, instead
    of the library's single precision mean; a configuration that is not covered is then refused (the
    kit's function would take the library's mean)."""
    import torch

    import mesh.model.federated_relora as kit

    def _kit():
        if arithmetic >= 1:
            raise RuntimeError("the sealed fixed-order fold arithmetic covers the lean requantization only: this "
                               "configuration would be requantized by the kit's function with the library's mean")
        if counters is not None:
            counters["requantized_by_the_kit"] = counters.get("requantized_by_the_kit", 0) + 1
        return kit_function(masters, old_alphas, **kw)

    expected = {"scale_policy", "scale_ema", "scale_update_every", "fold_number", "permit_scale_update",
                "ternary_24", "previous_codes", "hysteresis", "policy"}
    if not set(kw) <= expected or not {"scale_policy", "scale_ema", "scale_update_every", "fold_number",
                                       "permit_scale_update", "ternary_24"} <= set(kw):
        return _kit()
    hysteresis = kw.get("hysteresis", 0.0)
    previous_codes = kw.get("previous_codes")
    policy = kw.get("policy")
    if not _covered(masters, old_alphas, ternary_24=kw["ternary_24"], previous_codes=previous_codes,
                    hysteresis=hysteresis, policy=policy, kit=kit):
        return _kit()
    scale_policy, scale_ema = kw["scale_policy"], kw["scale_ema"]
    update_scale = kw["permit_scale_update"] and (
        scale_policy == "dynamic"
        or (scale_policy == "macro_ema" and int(kw["fold_number"]) % int(kw["scale_update_every"]) == 0)
    )
    previous = previous_codes.reshape(-1).split([m.numel() for m in masters])
    codes, new_alphas = [], []
    scale_changed = 0
    for master, old_alpha, prior in zip(masters, old_alphas, previous, strict=True):
        magnitude = master.abs()
        if update_scale:
            if arithmetic >= 1:
                import numpy as np

                from mesh.runtime.trunk_syncer.merge import f64_sum
                target_alpha = float(max(np.float32(1e-5), np.float32(f64_sum(magnitude) / float(magnitude.numel()))))
            else:
                target_alpha = float(magnitude.mean().clamp_min(1e-5).item())
            if scale_policy == "macro_ema":
                new_alpha = float(scale_ema) * float(old_alpha) + (1.0 - float(scale_ema)) * target_alpha
            else:
                new_alpha = target_alpha
        else:
            new_alpha = max(1e-5, float(old_alpha))
        if not math.isfinite(new_alpha) or new_alpha <= 0:
            return _kit()                                   # the kit raises its own error
        alpha = new_alpha
        code = torch.round(master / new_alpha).clamp_(-1, 1).to(torch.int8)
        # -- pair support (the kit's _ternary_24_keep_mask) --
        flat = code.reshape(-1, 4, 2)
        mag = ((2.0 * alpha * magnitude.reshape(-1, 4, 2) - alpha * alpha).clamp_min(0)
               * (flat != 0)).sum(dim=-1)
        prior = prior.to(master.device)
        prior_nonzero = prior.reshape(-1, 4, 2).ne(0)
        incumbent = prior_nonzero.any(-1)
        bonus = hysteresis * alpha * alpha
        score = mag + incumbent * bonus
        del mag
        if bool(torch.isnan(score).any()):
            return _kit()
        keep = _top_two_of_four(score, incumbent)
        del score
        # -- the kit's _apply_ternary_24_keep and _ternary_element_band in one selection --
        enter = magnitude > alpha * ((1.0 + hysteresis) / 2.0)
        stay = magnitude >= alpha * ((1.0 - hysteresis) / 2.0)
        del magnitude
        nonzero = torch.where(prior_nonzero.reshape(master.shape), stay, enter)
        del enter, stay
        banded = torch.sign(master).to(torch.int8)
        banded.mul_(nonzero)                                # where(nonzero, sign, 0); a master that is
        del nonzero                                         # not a number is never "nonzero"
        both = (incumbent & keep).unsqueeze(-1).expand(-1, 4, 2).reshape(master.shape)
        code.mul_(keep.unsqueeze(-1).expand(-1, 4, 2).reshape(master.shape))
        code = torch.where(both, banded, code)
        del banded, both, keep
        scale_changed += int(new_alpha != old_alpha)
        codes.append(code)
        new_alphas.append(new_alpha)
    if counters is not None:
        counters["requantized_lean"] = counters.get("requantized_lean", 0) + 1
    return (
        tuple(codes),
        tuple(new_alphas),
        {
            "fold_hysteresis_margin": float(hysteresis),
            "quant_residual_norm": float("nan"),
            "master_norm": float("nan"),
            "scale_changed": scale_changed,
        },
    )
