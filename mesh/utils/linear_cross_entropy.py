"""Memory-efficient linear projection + cross entropy.

Computes CE(hidden @ weight.T, targets) without materializing the full
(tokens, vocab) logits tensor. Backward recomputes logits in chunks and
accumulates gradients for hidden and weight.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from mesh.model import doc_context

# MESH_LM_LOSS_BACKEND values that run Cut Cross Entropy (the default is
# "chunked"). "cce" is the installed package; "cce_fp32logits" its vendored
# kernels without the bf16 logit downcasts (mesh/third_party/cce_fp32logits).
CCE_BACKENDS = ("cce", "cce_fp32logits")


def _static_masked_cut_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    filter_eps: float | str | None,
    accum_e_fp32: bool,
    accum_c_fp32: bool,
    filter_e_grad: bool,
    filter_c_grad: bool,
    z_coef: float,
    fp32_logits: bool = False,
) -> torch.Tensor:
    """CCE with a fixed row set, suitable for CUDA graph capture.

    Upstream CCE compacts non-ignored rows with ``nonzero()``, whose output
    shape depends on document boundaries. Instead, keep all rows, replace
    ignored labels with an out-of-vocabulary sentinel, and zero their
    unreduced cotangents. This is algebraically identical to mean-reduced
    cross entropy with ``ignore_index`` while retaining static allocations.
    ``fp32_logits`` runs the vendored kernels without the bf16 logit downcast
    (mesh/third_party/cce_fp32logits); the row handling is the same.
    """
    if fp32_logits:
        from mesh.third_party.cce_fp32logits.cce import (
            CCEParams,
            linear_cross_entropy_apply,
        )
    else:
        from cut_cross_entropy.cce import CCEParams, linear_cross_entropy_apply
    from cut_cross_entropy.constants import IGNORE_INDEX
    from cut_cross_entropy.utils import _handle_eps

    if hidden.shape[:-1] != targets.shape:
        raise ValueError(
            "hidden leading dimensions must match targets for static masked CCE"
        )

    batch_shape = targets.size()
    embeddings = hidden.contiguous().flatten(0, -2)
    flat_targets = targets.contiguous().flatten()
    valid = flat_targets != IGNORE_INDEX
    safe_targets = torch.where(
        valid,
        flat_targets,
        flat_targets.new_full((), weight.size(0) + 1),
    ).contiguous()

    # CCE vector loads require aligned targets. A fresh torch.where allocation
    # is normally allocator-aligned; retain upstream's defensive fallback.
    if safe_targets.data_ptr() % 16:
        safe_targets = F.pad(safe_targets, (0, 1))[:-1]

    epsilon = _handle_eps(
        filter_eps,
        (
            torch.get_autocast_gpu_dtype()
            if torch.is_autocast_enabled()
            else embeddings.dtype
        ),
    )
    params = CCEParams(
        targets=safe_targets,
        valids=None,
        softcap=None,
        reduction="none",
        filter_eps=epsilon,
        shift=0,
        batch_shape=batch_shape,
        accum_e_fp32=accum_e_fp32,
        accum_c_fp32=accum_c_fp32,
        filter_e_grad=filter_e_grad and epsilon is not None,
        filter_c_grad=filter_c_grad and epsilon is not None,
        vocab_parallel_options=None,
        return_lse=z_coef > 0.0,
    )
    negative_log_likelihood, lse = linear_cross_entropy_apply(
        embeddings,
        weight,
        None,
        params,
    )
    valid_mask = valid.view(batch_shape).to(negative_log_likelihood.dtype)
    valid_count = valid_mask.sum().clamp_min(1.0)
    loss = (negative_log_likelihood * valid_mask).sum() / valid_count
    if z_coef > 0.0:
        if lse is None:
            raise RuntimeError("static masked CCE did not return requested LSE")
        z_loss = (lse.float().square() * valid_mask).sum() / valid_count
        loss = loss + float(z_coef) * z_loss
    return loss




# --- FP8 LM-head path (MESH_FP8_LM_HEAD=1), 2026-07-29. -------------------
# The head is the FAT GEMM (N=vocab~128k): rowwise-FP8 quantize overhead is
# noise here, unlike the skinny backbone families where it measured out to
# parity. fwd logits, backward recompute, and dgrad run FP8 with fp32
# accumulation (downstream CE/z-loss math unchanged); WGRAD STAYS BF16.
# Weight caches are refreshed IN PLACE once per optimizer step by the trainer
# (refresh_lm_head_fp8_) -- captured CUDA graphs read these buffers.
_LM_FP8_DT = torch.float8_e4m3fn
_lm_fp8_cache: dict[int, dict] = {}


def _lm_rowwise_quant(t: torch.Tensor):
    sc = t.abs().amax(dim=1, keepdim=True).float().clamp_(min=1e-8) / 448.0
    return (t * (1.0 / sc).to(t.dtype)).to(_LM_FP8_DT), sc


def lm_head_fp8_enabled() -> bool:
    return os.environ.get("MESH_FP8_LM_HEAD", "0") == "1"


@torch.no_grad()
def refresh_lm_head_fp8_(weight: torch.Tensor) -> None:
    """(Re)quantize head weight into persistent buffers, in place."""
    w = weight.detach()
    if w.dtype != torch.bfloat16:
        w = w.bfloat16()
    q, sc = _lm_rowwise_quant(w)
    qt, st = _lm_rowwise_quant(w.t().contiguous())
    ent = _lm_fp8_cache.get(id(weight))
    if ent is None:
        _lm_fp8_cache[id(weight)] = {"wq": q, "ws": sc, "wtq": qt, "wts": st}
    else:
        ent["wq"].copy_(q)
        ent["ws"].copy_(sc)
        ent["wtq"].copy_(qt)
        ent["wts"].copy_(st)


def _lm_fp8_entry(weight: torch.Tensor) -> dict:
    ent = _lm_fp8_cache.get(id(weight))
    if ent is None:
        refresh_lm_head_fp8_(weight)
        ent = _lm_fp8_cache[id(weight)]
    return ent


def _lm_fp8_logits_f32(h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FP8 h @ W^T with fp32 accumulation (replaces F.linear(...).float())."""
    ent = _lm_fp8_entry(weight)
    hq, hs = _lm_rowwise_quant(h.to(torch.bfloat16))
    return torch._scaled_mm(
        hq, ent["wq"].t(), scale_a=hs, scale_b=ent["ws"].t(),
        out_dtype=torch.float32,
    )


def _lm_fp8_dgrad(soft: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FP8 S @ W (S: fp32 softmax-space grads) -> bf16 grad_hidden chunk."""
    ent = _lm_fp8_entry(weight)
    gq, gs = _lm_rowwise_quant(soft.to(torch.bfloat16))
    return torch._scaled_mm(
        gq, ent["wtq"].t(), scale_a=gs, scale_b=ent["wts"].t(),
        out_dtype=torch.bfloat16,
    )


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        z_coef: float = 0.0,
        ignore_index: int | None = None,
    ):
        hidden_flat = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        targets_flat = targets.reshape(-1).contiguous()
        chunk = max(int(chunk_size), 1)
        n = hidden_flat.shape[0]

        # Packed-document pad tails (mesh/data/packed_docs.py): targets equal
        # to ``ignore_index`` carry no loss and no gradient, and the mean is
        # over the VALID positions. ``None`` (every historical caller) keeps
        # the unmasked path below byte-for-byte; the masked path never
        # indexes the ignored rows' targets (they are out of vocabulary).
        valid = None
        n_valid = None
        if ignore_index is not None:
            valid = targets_flat.ne(int(ignore_index))
            n_valid = valid.sum().to(torch.float32).clamp_min(1.0)
            targets_flat = torch.where(valid, targets_flat, torch.zeros_like(targets_flat))

        total = hidden_flat.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                h = hidden_flat[start:end]
                if lm_head_fp8_enabled():
                    logits = _lm_fp8_logits_f32(h, weight)
                else:
                    logits = F.linear(h.to(weight.dtype), weight).float()
                if valid is None:
                    total = total + F.cross_entropy(
                        logits,
                        targets_flat[start:end],
                        reduction="sum",
                    )
                else:
                    keep = valid[start:end].to(logits.dtype)
                    total = total + (F.cross_entropy(
                        logits,
                        targets_flat[start:end],
                        reduction="none",
                    ) * keep).sum()
                if z_coef > 0.0:
                    # z-loss (PaLM): coef * mean(logsumexp(logits)^2). Bounds
                    # the slow logit-scale march that ends in bf16 overflow.
                    lse = torch.logsumexp(logits, dim=-1)
                    if valid is None:
                        total = total + z_coef * (lse * lse).sum()
                    else:
                        total = total + z_coef * (lse * lse * keep).sum()

        if valid is None:
            ctx.save_for_backward(hidden_flat, weight, targets_flat)
        else:
            ctx.save_for_backward(hidden_flat, weight, targets_flat, valid, n_valid)
        ctx.masked = valid is not None
        ctx.chunk_size = chunk
        ctx.weight_grad_chunk_size = int(os.environ.get("MESH_LM_LOSS_WEIGHT_GRAD_CHUNK_SIZE", "0"))
        ctx.hidden_shape = tuple(hidden.shape)
        ctx.z_coef = float(z_coef)
        if valid is None:
            return total / max(n, 1)
        return total / n_valid

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        valid = None
        if getattr(ctx, "masked", False):
            hidden_flat, weight, targets_flat, valid, n_valid = ctx.saved_tensors
        else:
            hidden_flat, weight, targets_flat = ctx.saved_tensors
        chunk = ctx.chunk_size
        n = hidden_flat.shape[0]

        grad_hidden = torch.empty_like(hidden_flat)
        grad_weight = torch.zeros_like(weight)
        if valid is None:
            scale = (grad_output.float() / max(n, 1)).to(torch.float32)
        else:
            scale = (grad_output.float() / n_valid).to(torch.float32)

        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            h = hidden_flat[start:end]
            if lm_head_fp8_enabled():
                logits = _lm_fp8_logits_f32(h, weight)
            else:
                logits = F.linear(h.to(weight.dtype), weight).float()
            z_coef = float(getattr(ctx, "z_coef", 0.0))
            lse = torch.logsumexp(logits, dim=-1) if z_coef > 0.0 else None
            logits.sub_(logits.max(dim=-1, keepdim=True).values)
            logits.exp_()
            logits.div_(logits.sum(dim=-1, keepdim=True))
            rows = torch.arange(end - start, device=logits.device)
            if lse is not None:
                # d/dlogit_j of lse^2 = 2*lse*softmax_j; logits holds softmax
                # here, so fold the z-loss term in before the CE -1 shift.
                logits.mul_(1.0 + 2.0 * z_coef * lse.unsqueeze(1))
            logits[rows, targets_flat[start:end]] -= 1.0
            if valid is not None:
                # Ignored rows: no CE and no z-loss gradient at all.
                logits.mul_(valid[start:end].to(logits.dtype).unsqueeze(1))
            logits.mul_(scale)

            if lm_head_fp8_enabled():
                grad_hidden[start:end] = _lm_fp8_dgrad(logits, weight).to(
                    hidden_flat.dtype
                )
            else:
                grad_hidden[start:end] = logits.to(weight.dtype).matmul(weight).to(hidden_flat.dtype)
            wg_chunk = int(ctx.weight_grad_chunk_size)
            if wg_chunk > 0 and wg_chunk < weight.shape[0]:
                for v_start in range(0, weight.shape[0], wg_chunk):
                    v_end = min(v_start + wg_chunk, weight.shape[0])
                    grad_weight[v_start:v_end].addmm_(
                        logits[:, v_start:v_end].t().to(grad_weight.dtype),
                        h.to(grad_weight.dtype),
                    )
            elif lm_head_fp8_enabled() and os.environ.get(
                "MESH_FP8_LM_HEAD_WGRAD", "0"
            ) == "1":
                # FP8 wgrad: dW = S^T @ h. Separate gate -- head gradients
                # feed the tied-embedding update; qualify independently.
                sq, ss = _lm_rowwise_quant(
                    logits.t().contiguous().to(torch.bfloat16)
                )
                hq2, hs2 = _lm_rowwise_quant(
                    h.to(torch.bfloat16).t().contiguous()
                )
                grad_weight.add_(
                    torch._scaled_mm(
                        sq, hq2.t(), scale_a=ss, scale_b=hs2.t(),
                        out_dtype=grad_weight.dtype,
                    )
                )
            else:
                grad_weight.addmm_(
                    logits.t().to(grad_weight.dtype),
                    h.to(grad_weight.dtype),
                )

        return grad_hidden.reshape(ctx.hidden_shape), grad_weight, None, None, None, None


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 1024,
    z_coef: float = 0.0,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """Return mean CE for ``hidden @ weight.T`` without full logits materialization.

    ``ignore_index`` (packed-document pad tails, mesh/data/packed_docs.py):
    targets equal to it contribute neither loss nor gradient and the mean
    is over the valid positions; ``None`` is the historical unmasked path.
    """

    backend = os.environ.get("MESH_LM_LOSS_BACKEND", "chunked").strip().lower()
    if backend in CCE_BACKENDS:
        # cce_fp32logits: CCE 25.9.3 without its bf16 logit downcasts
        # (mesh/third_party/cce_fp32logits/PATCH.md); same knobs and paths.
        fp32_logits = backend == "cce_fp32logits"
        try:
            if fp32_logits:
                from mesh.third_party.cce_fp32logits import linear_cross_entropy
            else:
                from cut_cross_entropy import linear_cross_entropy
        except ImportError as exc:
            raise RuntimeError(
                f"MESH_LM_LOSS_BACKEND={backend} requires Apple's cut-cross-entropy package"
            ) from exc

        filter_eps_raw = os.environ.get("MESH_CCE_FILTER_EPS", "none").strip().lower()
        filter_eps: float | str | None
        if filter_eps_raw in {"", "none", "off", "false"}:
            filter_eps = None
        elif filter_eps_raw == "auto":
            filter_eps = "auto"
        else:
            filter_eps = float(filter_eps_raw)
        kwargs = {
            "reduction": "mean",
            "filter_eps": filter_eps,
            "accum_e_fp32": os.environ.get("MESH_CCE_ACCUM_E_FP32", "0") == "1",
            "accum_c_fp32": os.environ.get("MESH_CCE_ACCUM_C_FP32", "0") == "1",
            "filter_e_grad": os.environ.get("MESH_CCE_FILTER_E_GRAD", "0") == "1",
            "filter_c_grad": os.environ.get("MESH_CCE_FILTER_C_GRAD", "0") == "1",
        }
        if ignore_index is not None and int(ignore_index) != -100:
            kwargs["ignore_index"] = int(ignore_index)
        if (os.environ.get("MESH_CCE_STATIC_IGNORE_MASK", "0") == "1"
                or (ignore_index is not None and doc_context.current() is not None)):
            return _static_masked_cut_cross_entropy(
                hidden,
                weight,
                targets,
                filter_eps=filter_eps,
                accum_e_fp32=bool(kwargs["accum_e_fp32"]),
                accum_c_fp32=bool(kwargs["accum_c_fp32"]),
                filter_e_grad=bool(kwargs["filter_e_grad"]),
                filter_c_grad=bool(kwargs["filter_c_grad"]),
                z_coef=z_coef,
                fp32_logits=fp32_logits,
            )
        if z_coef > 0.0:
            loss, lse = linear_cross_entropy(
                hidden,
                weight,
                targets,
                return_lse=True,
                **kwargs,
            )
            return loss + float(z_coef) * lse.float().square().mean()
        return linear_cross_entropy(hidden, weight, targets, **kwargs)
    if backend != "chunked":
        raise ValueError(f"unsupported MESH_LM_LOSS_BACKEND={backend!r}")

    if ignore_index is None:
        return _ChunkedLinearCrossEntropy.apply(hidden, weight, targets, chunk_size, z_coef)
    return _ChunkedLinearCrossEntropy.apply(hidden, weight, targets, chunk_size, z_coef, int(ignore_index))


def chunked_lm_mtp_loss(
    model,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 1024,
    mtp_weight: float | None = None,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """Return main LM loss plus optional MTP loss without materializing logits.

    ``ignore_index`` (default None = unmasked, the historical call): packed-
    document pad-tail targets are masked out of the main and MTP losses.
    """
    # MESH_Z_LOSS=1e-4: PaLM-style z-loss on the main head only (not MTP).
    z_coef = float(os.environ.get("MESH_Z_LOSS", "0.0"))
    mask_kwargs = {} if ignore_index is None else {"ignore_index": int(ignore_index)}
    loss = chunked_linear_cross_entropy(
        hidden,
        model.lm_head.weight,
        targets,
        chunk_size=chunk_size,
        z_coef=z_coef,
        **mask_kwargs,
    )

    n_depths = int(getattr(model, "_mtp_n_depths", 0))
    if mtp_weight is None:
        mtp_weight = float(getattr(model.config, "mtp_loss_weight", 0.3))
    if mtp_weight <= 0 or n_depths <= 0 or not getattr(model, "mtp_heads", None):
        return loss

    mtp_total = hidden.new_zeros(())
    n_valid = 0
    prev_h = hidden
    for depth in range(1, n_depths + 1):
        if targets.size(1) <= depth:
            continue
        head = model.mtp_heads[min(depth - 1, len(model.mtp_heads) - 1)]
        if hasattr(head, "forward_hidden"):
            mtp_h = head.forward_hidden(hidden, prev_h)
        else:
            _logits, mtp_h = head(hidden, prev_h)
        # The tied head's fp32 output scalar (MeshModel.output_scale) multiplies
        # every head input; the main ``hidden`` already carries it.
        _scale_fn = getattr(model, "output_scale", None)
        _scale = _scale_fn() if callable(_scale_fn) else None
        if _scale is not None:
            mtp_h = mtp_h * _scale.to(mtp_h.dtype)
        mtp_targets = targets[:, depth:]
        if ignore_index is not None and doc_context.current() is not None:
            crossed = torch.zeros_like(mtp_targets, dtype=torch.bool)
            for offset in range(depth + 1):
                crossed = crossed | targets[:, offset:targets.size(1) - depth + offset].eq(int(ignore_index))
            mtp_targets = mtp_targets.masked_fill(crossed, int(ignore_index))
        mtp_total = mtp_total + chunked_linear_cross_entropy(
            mtp_h[:, :-depth],
            model.lm_head.weight,
            mtp_targets,
            chunk_size=chunk_size,
            **mask_kwargs,
        )
        prev_h = mtp_h
        n_valid += 1

    if n_valid == 0:
        return loss
    return loss + mtp_weight * (mtp_total / n_valid)
