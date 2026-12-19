"""The kit's weighted merge of a fold's contributors, one contributor at a time.

The kit's merge (``FederatedReLoRACoordinator._merge_dense_clients_chunked``)
expands a chunk of contributors (32 by default) into full matrices at once:
at launch shape about 0.27 GiB per contributor, so a fold of 32 contributors
needs about 9 GiB for a few seconds, more than the 20 experts of an owner
slot occupy.  This module computes the SAME numbers, bit for bit, while
holding one contributor's matrices at a time.

"The same numbers" means the same additions in the same order:

* each contributor's term is ``((B @ A - B0 @ A0) * scale * clip) * weight``,
  every step in single precision, as in the kit;
* within a chunk the kit adds the terms with one library sum over the
  contributor axis, which adds them in blocks of 16 (each block left to
  right from zero), every finished block into a second accumulator, and so
  on (see ``mesh.runtime.expert_fold_oracle._blocked_row_sum_f32``);
* the chunk sums are added in double precision and rounded once.

It is used only when a slot worker is started with ``--merge stream``; the
kit's own function is untouched.

**One pass** (``one_pass=True``, used when the lean fold is sealed, see
``SEALED_FOLD_LEAN``).  The kit and the merge above build every contributor's
product twice: once to take its norm (the clip factor of every contributor
depends on the median of all norms), once to add it.  A contributor that is
not clipped has the clip factor 1.0 exactly (``_clip_client_scales`` clamps
at 1.0), and ``x * 1.0`` is ``x`` for every single precision value.  So the
one-pass merge takes the norm AND adds the term (as if no contributor were
clipped) while it holds the product; when the norms are all in, it asks the
kit for the clip factors as before, and only a projection in which some
factor is not exactly 1.0 is summed again the two-pass way.  The same
products, the same additions in the same order: the same bits, with half the
products whenever nobody is clipped.  ``tests/runtime/test_expert_owner_host_merge.py``
compares the two on the same inputs, bit for bit.
"""
from __future__ import annotations

from typing import Any


# Sealed in the expert profile's environment map ("1", needs the lean fold): the fold's two library
# reductions are replaced by fixed-order double precision sums (mesh.runtime.trunk_syncer.merge.f64_norm,
# f64_sum), rounded to single precision once:
#   * a contributor's norm for the norm clip (here);
#   * the mean of |master| of the scale update (mesh/runtime/expert_owner_host_requant.py).
# Their results then do not depend on how many running sums the tensor library's build keeps, on the fold's
# thread count or on the library version, and the independent check needs none of the three
# (``KitFoldSpec.fold_arithmetic``).  Absent: the library's reductions, as before.
#   * a contributor's low-rank product (``_product``; the expert guard's and the independent check's too) is
#     the rank-ordered sum of ``rank_ordered_product`` instead of one BLAS call.  A BLAS call is the same
#     bytes on arm64 and x86_64 for ordinary factors at the launch shape, but NOT for factors a contributor
#     can send whose products are denormal (launch shape), nor for skinny shapes, ranks of 256 and more, or
#     between the tensor library's BLAS and the check's (an unpublished measurement).
SEALED_FOLD_ARITH = "MESH_EVL_OWNER_HOST_FOLD_ARITH"

# Elements of the scratch buffer of ``rank_ordered_product`` (rows are taken in tiles of about this many
# elements so that the buffer stays in the processor's cache; the tiling changes no bit).
_RANK_ORDERED_TILE = 1 << 20


def rank_ordered_product(b, a):
    """``b @ a`` for ``b`` [n, out, rank] and ``a`` [n, rank, in] in single precision, by rule:

        acc = 0;  for k = 0 .. rank-1 in this order:  acc = acc + b[:, :, k:k+1] * a[:, k:k+1, :]

    The multiply and the add are two library calls, each rounded to single precision (no fused
    multiply-add can be formed), and every element sees its ``rank`` terms in the order of ``k``.  The
    result does not depend on the BLAS build, the processor type, the thread count, the batch size or the
    memory layout of the factors.  (It does depend on the processor's flush-denormals-to-zero mode, which
    this code never turns on.)"""
    import torch

    b = b.float()
    a = a.float()
    n, out_features, rank = (int(x) for x in b.shape)
    in_features = int(a.shape[2])
    if int(a.shape[0]) != n or int(a.shape[1]) != rank:
        raise ValueError(f"factor shapes do not match: {tuple(b.shape)} and {tuple(a.shape)}")
    acc = torch.zeros((n, out_features, in_features), dtype=torch.float32, device=b.device)
    rows = max(1, min(out_features, _RANK_ORDERED_TILE // max(1, in_features)))
    buf = torch.empty((rows, in_features), dtype=torch.float32, device=b.device)
    for i in range(n):
        for r0 in range(0, out_features, rows):
            r1 = min(out_features, r0 + rows)
            b_tile = b[i, r0:r1]
            acc_tile = acc[i, r0:r1]
            scratch = buf[:r1 - r0]
            for k in range(rank):
                torch.mul(b_tile[:, k:k + 1], a[i, k:k + 1, :], out=scratch)
                acc_tile.add_(scratch)
    return acc


def _row_norm(term, arithmetic: int):
    """One contributor's norm for the clip: the library's single precision norm, or under the sealed
    fixed-order arithmetic the fixed-order double precision norm rounded to single precision."""
    if arithmetic >= 1:
        import numpy as np
        import torch

        from mesh.runtime.trunk_syncer.merge import f64_norm
        return torch.tensor([float(np.float32(f64_norm(term)))], dtype=torch.float32, device=term.device)
    return term.reshape(1, -1).norm(dim=1)


def _product(factor_parts, anchor_parts, p: int, i: int, adapter_scale: float, arithmetic: int = 0):
    import torch

    a = factor_parts[2 * p][i:i + 1]
    b = factor_parts[2 * p + 1][i:i + 1]
    if arithmetic >= 1:
        # The sealed fixed-order fold arithmetic: both products by rule, not by the BLAS build.
        product = rank_ordered_product(b, a)
        if anchor_parts is not None:
            product.sub_(rank_ordered_product(anchor_parts[2 * p + 1][i:i + 1], anchor_parts[2 * p][i:i + 1]))
        product.mul_(adapter_scale)
        return product
    product = torch.bmm(b.float(), a.float())
    if anchor_parts is not None:
        product.sub_(torch.bmm(anchor_parts[2 * p + 1][i:i + 1].float(), anchor_parts[2 * p][i:i + 1].float()))
    product.mul_(adapter_scale)
    return product


def streaming_merge(coordinator: Any, original, runtime, factor_parts, anchor_parts, dense_weights, *, chunk,
                    stats, collect_diagnostics, clip_multiplicity, clip_multiplier, owner_dense,
                    clip_scales_out=None, arithmetic: int = 0):
    """Drop-in for the kit's chunked merge.  Falls back to it for what a slot worker never
    uses (the owner's own product for a control variate).  Merge telemetry is not collected."""
    import torch

    if owner_dense is not None or chunk <= 0:
        if arithmetic >= 1:
            raise RuntimeError("the sealed fixed-order fold arithmetic does not cover the kit's own merge "
                               "(an owner's own product or no contributor chunk)")
        return original(
            runtime, factor_parts, anchor_parts, dense_weights, chunk=chunk, stats=stats,
            collect_diagnostics=collect_diagnostics, clip_multiplicity=clip_multiplicity,
            clip_multiplier=clip_multiplier, owner_dense=owner_dense, clip_scales_out=clip_scales_out,
        )
    n_dense = int(factor_parts[0].shape[0])
    n_projections = len(factor_parts) // 2
    adapter_scale = runtime.config.scale
    device = factor_parts[0].device
    shapes = [
        (int(factor_parts[2 * p + 1].shape[1]), int(factor_parts[2 * p].shape[2])) for p in range(n_projections)
    ]
    clip_scales = None
    if coordinator._robust_merge_mode == "norm_clip":
        clip_norms = [torch.empty(n_dense, dtype=torch.float32, device=device) for _ in range(n_projections)]
        for p in range(n_projections):
            for i in range(n_dense):
                product = _product(factor_parts, anchor_parts, p, i, adapter_scale, arithmetic)
                clip_norms[p][i:i + 1] = _row_norm(product, arithmetic)
                del product
        clip_scales = coordinator._clip_client_scales(
            clip_norms, torch.ones(n_dense, dtype=torch.bool, device=device),
            multiplicity=clip_multiplicity, multiplier=clip_multiplier,
        )
        if clip_scales_out is not None:
            clip_scales_out.extend(clip_scales)
    weights = dense_weights.to(device=device, dtype=torch.float32)
    merged = []
    for p in range(n_projections):
        merged.append(_sum_projection(
            factor_parts, anchor_parts, p, n_dense=n_dense, chunk=chunk, adapter_scale=adapter_scale,
            weights=weights, clip=None if clip_scales is None else clip_scales[p], shape=shapes[p], device=device,
            arithmetic=arithmetic,
        ))
    return tuple(merged), None


def _sum_projection(factor_parts, anchor_parts, p: int, *, n_dense: int, chunk: int, adapter_scale: float, weights,
                    clip, shape, device, norms_out=None, arithmetic: int = 0):
    """The weighted sum of one projection over the contributors, in the kit's order of additions.

    ``clip``: the clip factors of this projection, or None (no factor applied).  ``norms_out``: when
    given, every contributor's norm is written into it, taken from the product before any factor,
    exactly where the two-pass merge takes it."""
    import torch

    total = torch.zeros(shape, dtype=torch.float64, device=device)
    for start in range(0, n_dense, chunk):
        end = min(start + chunk, n_dense)
        rows = end - start
        # The library's sum over the contributor axis: blocks of 2**power rows, four levels.
        power = max(4, (max(1, rows) - 1).bit_length() // 4)
        step = 1 << power
        mask = step - 1
        acc: list = [None, None, None, None]

        def _add(level: int, value) -> None:
            if acc[level] is None:
                acc[level] = value
            else:
                acc[level].add_(value)

        done = 0
        for i in range(start, end):
            term = _product(factor_parts, anchor_parts, p, i, adapter_scale, arithmetic)
            if norms_out is not None:
                norms_out[i:i + 1] = _row_norm(term, arithmetic)
            if clip is not None:
                term.mul_(clip[i:i + 1, None, None])
            term = term.mul_(weights[i:i + 1, None, None])[0]
            # acc[0] starts each block at zero: 0 + x is x, so the first term is taken as it is.
            _add(0, term)
            done += 1
            if done % step == 0 and done + 0 <= rows:
                # A full block: hand it up, as far as the library does.
                for level in range(1, 4):
                    _add(level, acc[level - 1])
                    acc[level - 1] = None
                    if (done & (mask << (level * power))) != 0:
                        break
        chunk_sum = acc[0]
        for level in range(1, 4):
            if acc[level] is not None:
                chunk_sum = acc[level] if chunk_sum is None else chunk_sum.add_(acc[level])
        if chunk_sum is not None:
            total.add_(chunk_sum)
        del acc, chunk_sum
    return total.to(torch.float32)


def one_pass_merge(coordinator: Any, original, runtime, factor_parts, anchor_parts, dense_weights, *, chunk,
                   stats, collect_diagnostics, clip_multiplicity, clip_multiplier, owner_dense,
                   clip_scales_out=None, counters=None, arithmetic: int = 0):
    """``streaming_merge`` with every product built once unless a contributor is clipped (module
    docstring).  ``counters``: a dict that receives how many projections were summed once and
    how many had to be summed again."""
    import torch

    if owner_dense is not None or chunk <= 0 or coordinator._robust_merge_mode != "norm_clip":
        return streaming_merge(
            coordinator, original, runtime, factor_parts, anchor_parts, dense_weights, chunk=chunk, stats=stats,
            collect_diagnostics=collect_diagnostics, clip_multiplicity=clip_multiplicity,
            clip_multiplier=clip_multiplier, owner_dense=owner_dense, clip_scales_out=clip_scales_out,
            arithmetic=arithmetic,
        )
    n_dense = int(factor_parts[0].shape[0])
    n_projections = len(factor_parts) // 2
    adapter_scale = runtime.config.scale
    device = factor_parts[0].device
    shapes = [
        (int(factor_parts[2 * p + 1].shape[1]), int(factor_parts[2 * p].shape[2])) for p in range(n_projections)
    ]
    weights = dense_weights.to(device=device, dtype=torch.float32)
    clip_norms = [torch.empty(n_dense, dtype=torch.float32, device=device) for _ in range(n_projections)]
    merged = []
    for p in range(n_projections):
        merged.append(_sum_projection(
            factor_parts, anchor_parts, p, n_dense=n_dense, chunk=chunk, adapter_scale=adapter_scale,
            weights=weights, clip=None, shape=shapes[p], device=device, norms_out=clip_norms[p],
            arithmetic=arithmetic,
        ))
    clip_scales = coordinator._clip_client_scales(
        clip_norms, torch.ones(n_dense, dtype=torch.bool, device=device),
        multiplicity=clip_multiplicity, multiplier=clip_multiplier,
    )
    if clip_scales_out is not None:
        clip_scales_out.extend(clip_scales)
    for p in range(n_projections):
        clip = clip_scales[p]
        # Exactly 1.0 for every contributor (or no clip for this projection): the sum above is the
        # two-pass sum.  Anything else, a factor that is not a number included: sum again with the factors.
        if clip is None or bool((clip == 1.0).all()):
            if counters is not None:
                counters["projections_summed_once"] = counters.get("projections_summed_once", 0) + 1
            continue
        merged[p] = None
        merged[p] = _sum_projection(
            factor_parts, anchor_parts, p, n_dense=n_dense, chunk=chunk, adapter_scale=adapter_scale,
            weights=weights, clip=clip, shape=shapes[p], device=device, arithmetic=arithmetic,
        )
        if counters is not None:
            counters["projections_summed_again"] = counters.get("projections_summed_again", 0) + 1
    return tuple(merged), None


# Sealed in the expert profile's environment map ("1"): the lean fold of an owner slot.  Absent: nothing
# of it is installed.  It changes no bit of any expert version (tests/runtime/test_expert_owner_host_lean_fold.py):
#   * the one-pass merge above;
#   * the kit's own switch for a fold's diagnostics is turned off (``collect_diagnostics=False``): the
#     diversity of the contributors' factors (a decomposition of the stacked factors, 17 percent of a
#     fold of 20 rows at launch shape) and the stable rank of the merged update are not computed, and
#     the worker's log does not carry their lines;
#   * the requantization does not count the changed codes by class (telemetry);
#   * the requantization of the configuration a slot runs is computed with fewer passes and without
#     its remaining telemetry (mesh/runtime/expert_owner_host_requant.py: the same codes and scales).
SEALED_FOLD_LEAN = "MESH_EVL_OWNER_HOST_FOLD_LEAN"


def install(coordinator: Any, *, lean: bool = False, arithmetic: int = 0) -> None:
    """Make ``coordinator`` merge with ``streaming_merge`` (this process only).  ``lean``: with the
    one-pass merge and without the fold's diagnostics (``SEALED_FOLD_LEAN``).  ``arithmetic`` 1
    (``SEALED_FOLD_ARITH``, needs ``lean``): the clip norms, the scale mean and every contributor's
    low-rank product in fixed order."""
    arithmetic = int(arithmetic)
    if arithmetic not in (0, 1):
        raise ValueError(f"{SEALED_FOLD_ARITH} must be 1 when present, got {arithmetic!r}")
    if arithmetic >= 1 and not lean:
        raise ValueError(f"{SEALED_FOLD_ARITH}=1 needs {SEALED_FOLD_LEAN}=1: the fixed-order arithmetic is the lean fold's")
    original = coordinator._merge_dense_clients_chunked
    counters: dict = {}

    def _merge(runtime, factor_parts, anchor_parts, dense_weights, **kw):
        if lean:
            return one_pass_merge(coordinator, original, runtime, factor_parts, anchor_parts, dense_weights,
                                  counters=counters, arithmetic=arithmetic, **kw)
        return streaming_merge(coordinator, original, runtime, factor_parts, anchor_parts, dense_weights, **kw)

    coordinator._merge_dense_clients_chunked = _merge
    if arithmetic >= 1:
        # The expert guard builds the same products when it screens a fold (mesh/guards/engine.py,
        # ExpertUpdateGuard.screen_and_adjust_expert_matrices): it reads the sealed rule from the runtime
        # it is handed.  Not set when the key is absent.
        for runtime in getattr(coordinator, "runtimes", None) or ():
            runtime.sealed_fold_arithmetic = arithmetic
    coordinator._streaming_merge_original = original
    coordinator._lean_fold_counters = counters
    if lean:
        aggregate = coordinator._aggregate_owner_deltas

        def _aggregate(*a, **kw):
            kw["collect_diagnostics"] = False
            return aggregate(*a, **kw)

        coordinator._aggregate_owner_deltas = _aggregate
        # The requantization's count of changed codes by class (a dozen passes over the old and the
        # new codes, a tenth of a fold of four rows) is telemetry the kit treats as optional: for
        # the length of the call it is replaced by nothing.  The codes and scales are computed as before.
        import mesh.model.federated_relora as _kit

        requantize = coordinator._requantize_item

        # The requantization itself: for the configuration a slot runs, the same codes and scales
        # with fewer passes and without its telemetry (mesh/runtime/expert_owner_host_requant.py);
        # any other configuration goes to the kit's function.  Also swapped in for the call only.
        from mesh.runtime import expert_owner_host_requant as _requant

        def _requantize(*a, **kw):
            saved = _kit._ternary_flip_classes
            saved_requantize = _kit.requantize_masters

            def _lean(masters, old_alphas, **rk):
                return _requant.lean_requantize_masters(
                    masters, old_alphas, kit_function=saved_requantize, counters=counters, arithmetic=arithmetic, **rk)

            _kit._ternary_flip_classes = _no_flip_classes
            _kit.requantize_masters = _lean
            try:
                return requantize(*a, **kw)
            finally:
                _kit._ternary_flip_classes = saved
                _kit.requantize_masters = saved_requantize

        coordinator._requantize_item = _requantize


def _no_flip_classes(prior, code) -> dict:
    return {}
