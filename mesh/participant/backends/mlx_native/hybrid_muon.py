"""Sealed OP-5 HybridMuonAdamW + EX-18 Adapter AdamW for arbitrary shapes on MLX.

Implements the exact OP-5 parameter partition and math from `mesh.optim.muon` and
`mesh.participant.backends.mlx_native.optimizer`:
  - Trunk 2D matrices (excluding embeddings, router, attention indexer, vectors):
      Scaled Muon (momentum=0.95, Nesterov=True, 5-step quintic Newton-Schulz,
      Moonlight scale 0.2 * sqrt(max(rows, cols)), blockwise int8 momentum state
      with block_size=2048, weight_decay=0.01). Attention Q/K/V projections are
      split per head (head_group_size=1) into independent orthogonalization units.
  - Embeddings, router, attention indexer, 1D vectors/norms/biases:
      AdamW (beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01 on 2D / 0.0 on 1D).
  - Routed-expert adapters (`.experts.`):
      EX-18 Adapter AdamW (beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0,
      epsilon BEFORE bias correction, per-expert step counter).

Supports `ns_mode`:
  - "fp32_seq": exact unbatched FP32 Newton-Schulz (matches unoptimized MainOptimizer)
  - "bf16_batched": shape-batched BF16 Newton-Schulz (matches CUDA BatchedMuon)
  - "fp32_batched": shape-batched FP32 Newton-Schulz
"""
from __future__ import annotations

import math
import time
from typing import Any

import mlx.core as mx

from .optimizer import _dequantize, _polar, _quantize


def partition_for_config(
    params: dict[str, mx.array],
    cfg: dict[str, Any],
    *,
    scope: str = "hidden",
    head_group_size: int = 1,
) -> dict[str, tuple[str, tuple[tuple[int, int], ...]]]:
    """Build exact OP-5 parameter partition for any candidate config."""
    pattern = str(cfg["hybrid_override_pattern"])
    n_q = int(cfg["n_q_heads"])
    n_kv = int(cfg["n_kv_heads"])
    msa_hd = int(cfg.get("msa_head_dim", 128))
    d_model = int(cfg["d_model"])
    msa_n_q = d_model // msa_hd
    result: dict[str, tuple[str, tuple[tuple[int, int], ...]]] = {}
    for name, arr in params.items():
        if ".experts." in name:
            result[name] = ("adapter", ())
            continue
        shape = tuple(int(s) for s in arr.shape)
        excluded = (
            len(shape) != 2
            or min(shape) < 2
            or name == "embed.weight"
            or name == "lm_head.weight"
            or ".router." in name
            or ".index_" in name
        )
        parts = name.split(".")
        layer_idx = int(parts[1]) if name.startswith("layers.") and len(parts) > 2 else None
        kind = pattern[layer_idx] if layer_idx is not None and layer_idx < len(pattern) else None
        proj_name = parts[-2] if len(parts) >= 2 else ""
        is_attn = kind in ("W", "*") and proj_name in (
            "q_proj", "k_proj", "v_proj", "k_up_proj", "v_up_proj", "o_proj"
        )
        if excluded or (scope == "targeted" and not is_attn):
            result[name] = ("adamw", ())
        elif is_attn and proj_name != "o_proj":
            if kind == "*" and proj_name == "q_proj":
                heads = n_q if shape[0] == n_q * msa_hd else msa_n_q
            elif proj_name.startswith("q"):
                heads = n_q
            else:
                heads = n_kv
            if heads % head_group_size != 0 or shape[0] % heads != 0:
                # Fallback to whole matrix only if geometry doesn't divide cleanly
                result[name] = ("muon", ((0, shape[0]),))
            else:
                rows = (shape[0] // heads) * head_group_size
                result[name] = ("muon", tuple((i, i + rows) for i in range(0, shape[0], rows)))
        else:
            result[name] = ("muon", ((0, shape[0]),))
    return result


def _polar_batched_dtype(x_f32: mx.array, steps: int, ns_dtype) -> mx.array:
    """Quintic Newton-Schulz over [B, R, C] with FP32 Frobenius norm before cast."""
    transposed = x_f32.shape[-2] > x_f32.shape[-1]
    if transposed:
        x_f32 = mx.swapaxes(x_f32, -2, -1)
    norms = mx.sqrt(mx.sum(x_f32 * x_f32, axis=(-2, -1), keepdims=True))
    x = (x_f32 / (1.01 * mx.maximum(norms, 1e-7))).astype(ns_dtype)
    for _ in range(steps):
        gram = mx.matmul(x, mx.swapaxes(x, -2, -1))
        correction = -4.7750 * gram + 2.0315 * mx.matmul(gram, gram)
        x = 3.4445 * x + mx.matmul(correction, x)
    return mx.swapaxes(x, -2, -1) if transposed else x


def _polar_batched(x: mx.array, steps: int = 5) -> mx.array:
    return _polar_batched_dtype(x.astype(mx.float32), steps, x.dtype)


class MLXHybridMuonAdamW:
    """Sealed OP-5 HybridMuonAdamW + EX-18 Adapter AdamW on MLX."""

    def __init__(
        self,
        params: dict[str, mx.array],
        cfg: dict[str, Any],
        *,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_moment_dtype: str = "int8",
        muon_block_size: int = 2048,
        ns_mode: str = "bf16_batched",
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adapter_betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        clip_norm: float = 1.0,
        fused_adamw: bool = False,
        bf16_adamw_moments: bool = False,
        scope: str = "hidden",
        head_group_size: int = 1,
    ) -> None:
        if ns_mode not in ("fp32_seq", "fp32_batched", "fp16_batched", "bf16_batched"):
            raise ValueError(f"Unknown ns_mode: {ns_mode!r}")
        if muon_moment_dtype not in ("int8", "fp32"):
            raise ValueError(f"Unknown muon_moment_dtype: {muon_moment_dtype!r}")
        self.partition = partition_for_config(params, cfg, scope=scope, head_group_size=head_group_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.muon_momentum = float(muon_momentum)
        self.muon_nesterov = bool(muon_nesterov)
        self.muon_ns_steps = int(muon_ns_steps)
        self.muon_moment_dtype = muon_moment_dtype
        self.muon_block_size = int(muon_block_size)
        self.ns_mode = ns_mode
        self.adamw_betas = adamw_betas
        self.adapter_betas = adapter_betas
        self.eps = float(eps)
        self.clip_norm = float(clip_norm)
        self.fused_adamw = bool(fused_adamw)
        self.bf16_adamw_moments = bool(bf16_adamw_moments)
        self.step_count = 0

        self.state: dict[str, dict[str, Any]] = {}
        init_arrays = []
        for name, p in params.items():
            family, units = self.partition[name]
            if family == "muon":
                if muon_moment_dtype == "int8":
                    m = mx.zeros(p.shape, dtype=mx.int8)
                    scales = tuple(
                        mx.ones((((b - a) * p.shape[1] + self.muon_block_size - 1) // self.muon_block_size,), dtype=mx.float32)
                        for a, b in units
                    )
                    self.state[name] = {"m": m, "scales": scales}
                    init_arrays.extend([m, *scales])
                else:
                    m = mx.zeros(p.shape, dtype=mx.float32)
                    self.state[name] = {"m": m}
                    init_arrays.append(m)
            else:
                m_dt = mx.bfloat16 if bf16_adamw_moments else mx.float32
                m = mx.zeros(p.shape, dtype=m_dt)
                v = mx.zeros(p.shape, dtype=mx.float32)
                step_arr = mx.zeros((p.shape[0],), dtype=mx.int32) if family == "adapter" else mx.array(0, dtype=mx.int32)
                self.state[name] = {"m": m, "v": v, "step": step_arr}
                init_arrays.extend([m, v, step_arr])
        if init_arrays:
            mx.eval(*init_arrays)

    def summary(self) -> dict[str, Any]:
        n_muon_t = sum(1 for fam, _ in self.partition.values() if fam == "muon")
        n_muon_u = sum(len(u) for fam, u in self.partition.values() if fam == "muon")
        n_adamw = sum(1 for fam, _ in self.partition.values() if fam == "adamw")
        n_adapt = sum(1 for fam, _ in self.partition.values() if fam == "adapter")
        return dict(
            muon_tensors=n_muon_t,
            muon_units=n_muon_u,
            adamw_tensors=n_adamw,
            adapter_tensors=n_adapt,
            muon_moment_dtype=self.muon_moment_dtype,
            ns_mode=self.ns_mode,
        )

    def step(
        self,
        params: dict[str, mx.array],
        grads: dict[str, mx.array],
        *,
        lr: float | None = None,
        active: dict[str, mx.array] | None = None,
    ) -> tuple[dict[str, mx.array], dict[str, float]]:
        lr_val = self.lr if lr is None else float(lr)
        self.step_count += 1
        t0 = time.perf_counter()

        # Separate trunk and adapter global gradient norm clipping (matches MainOptimizer)
        trunk_terms = [
            mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
            for n, g in grads.items()
            if self.partition[n][0] != "adapter"
        ]
        adapt_terms = [
            mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
            for n, g in grads.items()
            if self.partition[n][0] == "adapter"
        ]
        trunk_sq = sum(trunk_terms) if trunk_terms else mx.array(0.0, dtype=mx.float32)
        adapt_sq = sum(adapt_terms) if adapt_terms else mx.array(0.0, dtype=mx.float32)
        trunk_clip = mx.minimum(mx.array(1.0, mx.float32), mx.array(self.clip_norm, mx.float32) / (mx.sqrt(trunk_sq) + 1e-6))
        adapt_clip = mx.minimum(mx.array(1.0, mx.float32), mx.array(self.clip_norm, mx.float32) / (mx.sqrt(adapt_sq) + 1e-6))
        mx.eval(trunk_sq, adapt_sq, trunk_clip, adapt_clip)
        if not (bool(mx.isfinite(trunk_sq).item()) and bool(mx.isfinite(adapt_sq).item())):
            raise RuntimeError("Nonfinite gradient norm in MLXHybridMuonAdamW")

        new_params: dict[str, mx.array] = {}
        new_state: dict[str, dict[str, Any]] = {}

        # 1. Muon parameters: group units by (rows, cols) when batched
        t_muon0 = time.perf_counter()
        if self.ns_mode == "fp32_seq":
            pending, batch_bytes = [], 0
            for name, (family, units) in self.partition.items():
                if family != "muon":
                    continue
                p = params[name]
                g_clipped = grads.pop(name).astype(mx.float32) * trunk_clip
                old = self.state[name]
                pieces, ms, scales = [], [], []
                for idx, (a, b) in enumerate(units):
                    m = old["m"][a:b]
                    if self.muon_moment_dtype == "int8":
                        m = _dequantize(m, old["scales"][idx], self.muon_block_size, mx)
                    m = m * self.muon_momentum + g_clipped[a:b]
                    direction = g_clipped[a:b] + self.muon_momentum * m if self.muon_nesterov else m
                    u = _polar(direction, self.muon_ns_steps, mx)
                    scale = 0.2 * math.sqrt(float(max(b - a, p.shape[1])))
                    pieces.append(p[a:b] - lr_val * (scale * u + self.weight_decay * p[a:b]))
                    if self.muon_moment_dtype == "int8":
                        mq, sc = _quantize(m, self.muon_block_size, mx)
                        ms.append(mq)
                        scales.append(sc)
                    else:
                        ms.append(m)
                out_p = mx.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
                out_m = mx.concatenate(ms, axis=0) if len(ms) > 1 else ms[0]
                new_params[name] = out_p
                new_state[name] = {"m": out_m, "scales": tuple(scales)} if scales else {"m": out_m}
                pending.extend([out_p, out_m, *scales])
                batch_bytes += p.nbytes
                if batch_bytes >= 256 * 2**20:
                    mx.eval(*pending)
                    pending.clear()
                    batch_bytes = 0
            if pending:
                mx.eval(*pending)
        else:
            ns_dtype = {"bf16_batched": mx.bfloat16, "fp16_batched": mx.float16, "fp32_batched": mx.float32}[self.ns_mode]
            # Bucket all Muon units by (rows, cols)
            buckets: dict[tuple[int, int], list[tuple[str, int, int, int]]] = {}
            for name, (family, units) in self.partition.items():
                if family != "muon":
                    continue
                cols = int(params[name].shape[1])
                for idx, (a, b) in enumerate(units):
                    buckets.setdefault((b - a, cols), []).append((name, idx, a, b))

            # Per-parameter accumulators for reconstructed pieces
            param_pieces: dict[str, list[mx.array | None]] = {}
            param_ms: dict[str, list[mx.array | None]] = {}
            param_scales: dict[str, list[mx.array | None]] = {}
            for name, (family, units) in self.partition.items():
                if family == "muon":
                    param_pieces[name] = [None] * len(units)
                    param_ms[name] = [None] * len(units)
                    param_scales[name] = [None] * len(units)

            max_batch_elems = 32 * 1024 * 1024
            for (rows, cols), items in buckets.items():
                chunk_size = max(1, max_batch_elems // max(1, rows * cols))
                scale = 0.2 * math.sqrt(float(max(rows, cols)))
                for c0 in range(0, len(items), chunk_size):
                    chunk = items[c0 : c0 + chunk_size]
                    dirs = []
                    m_news = []
                    for name, idx, a, b in chunk:
                        g_slice = grads[name][a:b].astype(mx.float32) * trunk_clip
                        old = self.state[name]
                        m = old["m"][a:b]
                        if self.muon_moment_dtype == "int8":
                            m = _dequantize(m, old["scales"][idx], self.muon_block_size, mx)
                        m = m * self.muon_momentum + g_slice
                        direction = g_slice + self.muon_momentum * m if self.muon_nesterov else m
                        # Normalize in FP32 BEFORE casting to FP16/BF16 so FP16 never overflows/underflows
                        dirs.append(direction)
                        m_news.append(m)
                    dir_batch = mx.stack(dirs, axis=0)
                    u_batch = _polar_batched_dtype(dir_batch, self.muon_ns_steps, ns_dtype).astype(mx.float32)
                    eval_list = []
                    for i, (name, idx, a, b) in enumerate(chunk):
                        p_slice = params[name][a:b]
                        upd = p_slice - lr_val * (scale * u_batch[i] + self.weight_decay * p_slice)
                        param_pieces[name][idx] = upd
                        eval_list.append(upd)
                        if self.muon_moment_dtype == "int8":
                            mq, sc = _quantize(m_news[i], self.muon_block_size, mx)
                            param_ms[name][idx] = mq
                            param_scales[name][idx] = sc
                            eval_list.extend([mq, sc])
                        else:
                            param_ms[name][idx] = m_news[i]
                            eval_list.append(m_news[i])
                    mx.eval(*eval_list)

            # Finalize Muon parameters and drop consumed grads
            cat_list = []
            for name, (family, units) in self.partition.items():
                if family != "muon":
                    continue
                grads.pop(name, None)
                pieces = param_pieces[name]
                ms = param_ms[name]
                out_p = mx.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
                out_m = mx.concatenate(ms, axis=0) if len(ms) > 1 else ms[0]
                new_params[name] = out_p
                if self.muon_moment_dtype == "int8":
                    new_state[name] = {"m": out_m, "scales": tuple(param_scales[name])}
                else:
                    new_state[name] = {"m": out_m}
                if len(pieces) > 1:
                    cat_list.extend([out_p, out_m])
            if cat_list:
                mx.eval(*cat_list)
        mx.synchronize()
        muon_s = time.perf_counter() - t_muon0

        # 2. AdamW (embeddings, router, indexer, 1D vectors) + EX-18 Adapter AdamW
        t_adam0 = time.perf_counter()
        if self.fused_adamw or self.bf16_adamw_moments:
            from . import adamw_metal
            adamw_fn = adamw_metal.candidate_bf16 if self.bf16_adamw_moments else adamw_metal.candidate
        else:
            adamw_fn = None

        pending, batch_bytes = [], 0
        mask_one = mx.array([1], mx.uint8)
        for name, (family, _units) in self.partition.items():
            if family == "muon":
                continue
            p = params[name]
            g_raw = grads.pop(name)
            old = self.state[name]
            is_adapter = family == "adapter"
            b1, b2 = self.adapter_betas if is_adapter else self.adamw_betas
            wd = 0.0 if (is_adapter or p.ndim < 2) else self.weight_decay
            clip_s = adapt_clip if is_adapter else trunk_clip

            if is_adapter:
                n_e = int(p.shape[0])
                mask_e = active[name] if (active is not None and name in active) else mx.ones((n_e,), dtype=mx.uint8)
                step_arr = old["step"] + mask_e.astype(mx.int32)
                bc1 = 1.0 - b1 ** mx.maximum(step_arr, 1).astype(mx.float32)
                bc2 = 1.0 - b2 ** mx.maximum(step_arr, 1).astype(mx.float32)
            else:
                step_arr = old["step"] + 1
                bc1 = mx.array(1.0 - b1 ** self.step_count, dtype=mx.float32)
                bc2 = mx.array(1.0 - b2 ** self.step_count, dtype=mx.float32)
                mask_e = mask_one

            if adamw_fn is not None and p.dtype == mx.float32:
                group = dict(beta1=b1, beta2=b2, eps=self.eps, weight_decay=wd)
                np_arr, nm, nv = adamw_fn(
                    p, g_raw, old, group, lr_val, mask_e, bc1, bc2, adapter=is_adapter, clip=clip_s,
                )
            else:
                g = g_raw.astype(mx.float32) * clip_s
                nm = b1 * old["m"].astype(mx.float32) + (1.0 - b1) * g
                nv = b2 * old["v"].astype(mx.float32) + (1.0 - b2) * (g * g)
                if is_adapter:
                    shape = (-1,) + (1,) * (p.ndim - 1)
                    delta = (lr_val * mx.sqrt(bc2) / bc1).reshape(shape) * nm / (mx.sqrt(nv) + self.eps)
                    np_arr = mx.where(mask_e.reshape(shape).astype(mx.bool_), p * (1.0 - lr_val * wd) - delta, p)
                else:
                    np_arr = p * (1.0 - lr_val * wd) - lr_val * (nm / bc1) / (mx.sqrt(nv / bc2) + self.eps)
                if self.bf16_adamw_moments:
                    nm = nm.astype(mx.bfloat16)

            new_params[name] = np_arr
            new_state[name] = {"m": nm, "v": nv, "step": step_arr}
            pending.extend([np_arr, nm, nv, step_arr])
            batch_bytes += p.nbytes
            if batch_bytes >= 512 * 2**20:
                mx.eval(*pending)
                pending.clear()
                batch_bytes = 0
        if pending:
            mx.eval(*pending)
        mx.synchronize()
        adam_s = time.perf_counter() - t_adam0
        self.state = new_state
        return new_params, dict(total_opt_s=time.perf_counter() - t0, muon_s=muon_s, adamw_s=adam_s)
