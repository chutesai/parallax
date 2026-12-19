"""[native244] Native non-2T EDA forward with an FLA surrogate VJP.

Token-chunk WY forward for the EDA recurrence (Eq.8 of eda_kernels._scan):
one program per (document, head, V-slice) carries a [D, VB] fp32 state in
registers over C-token chunks (M=2C erase/write substeps). alpha=a*exp(G),
kappa=a*exp(-G) are built from masked loads, so the 2T interleaved tensors
FLA's chunk_kda path materializes never exist. The intra-chunk solve
(I+L)R = U - alpha@S uses the exact binary expansion
(I-L)(I+L2)(I+L4)(I+L8)(I+L16) (L strictly lower, nilpotent).

Priced in fail-soft probes, iters 241-242 at live geometry
[1,4096,16,128] fp32, doc 1024: FLA fwd 12.81 ms, this kernel at
VB=16, C=8, warps=2, stages=1: 2.55 ms, rel_fwd 7.4e-4 (TF32 tl.dot).
Kernel body is verbatim the iter242-probed / iter243-wired source.

Why the autograd.Function (iter243 post-mortem): iter243 branched on
recompute_guard.is_recompute() inside the checkpointed trunk -- native on
the first pass, FLA on the replay. Non-reentrant checkpoint records the
saved-tensor metadata of the first pass and verifies the recompute
against it (check_recomputed_tensors_match); the two branches save
different tensors, so backward raised CheckpointError. Here BOTH passes
execute the identical graph: forward = native kernel, saved tensors =
the seven inputs. The gradients are the exact FLA gradients, produced in
backward by re-running the (suppressed-branch) FLA recurrence on detached
leaves and applying its VJP to grad_out -- a surrogate-gradient function
whose forward values are within the probed 7.4e-4 of the function it
differentiates. Per EDA call this trades FLA fwd x2 + bwd for native fwd
x2 + FLA fwd + bwd, i.e. ~7.7 ms of the measured 42.7 ms, plus one of the
two build_interleaved_kda_inputs copies.

[hybrid250] The surrogate backward no longer re-runs the full FLA
forward+backward through autograd. It replays FLA's own chunk stages
directly (vendored chunk_kda.py, sha256-pinned; chunk_local_cumsum ->
chunk_kda_fwd_intra -> chunk_gated_delta_rule_fwd_h -> chunk_kda_bwd,
all disable_recompute=True), skipping the forward output kernel and
the autograd graph that exist only to recompute the output values the
backward never reads. Gradients are bit-identical to the autograd
re-run: iter184 and the iter249 probe both measured deinterleaved
grad rel 0.0 for these exact call forms at the live batched geometry
[4,2048,16,128], and iter249 timed the stage replay at 22.23 ms vs
29.39 ms for FLA fwd+bwd in the same run (~86 ms/step over 12 EDA
layers; the interleave build is paid by both paths). Any failure or
geometry mismatch latches back to the iter244 autograd re-run for the
rest of the process; MESH_EDA_HYBRID250=0 disables up front.
"""
import contextlib
import contextvars
import hashlib
import os
import types
from pathlib import Path

import torch

try:
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception:  # pragma: no cover - dispatch checks before calling
    _TRITON_OK = False


if _TRITON_OK:
    @triton.jit
    def _eda_native244_fwd_kernel(
        Q, K, V, E, G, BETA, GAMMA, O,
        scale,
        H: tl.constexpr, D: tl.constexpr, DOC: tl.constexpr,
        C: tl.constexpr, VB: tl.constexpr,
    ):
        NV: tl.constexpr = D // VB
        pid = tl.program_id(0)
        vslice = pid % NV
        tmp = pid // NV
        head = tmp % H
        doc = tmp // H
        M: tl.constexpr = 2 * C
        rows = tl.arange(0, M)
        cols = tl.arange(0, D)
        vcols = vslice * VB + tl.arange(0, VB)
        tok = rows // 2
        is_write = (rows % 2) == 1
        is_erase = ~is_write
        state = tl.zeros([D, VB], dtype=tl.float32)
        for c0 in range(0, DOC, C):
            tglob = doc * DOC + c0 + tok
            base = (tglob * H + head)[:, None] * D
            offs = base + cols[None, :]
            offs_v = base + vcols[None, :]
            e_blk = tl.load(E + offs, mask=is_erase[:, None], other=0.0)
            k_blk = tl.load(K + offs, mask=is_write[:, None], other=0.0)
            a_blk = e_blk + k_blk
            u_blk = tl.load(V + offs_v, mask=is_write[:, None], other=0.0)
            q_blk = tl.load(Q + offs, mask=is_write[:, None], other=0.0)
            g_blk = tl.load(G + offs, mask=is_erase[:, None], other=0.0)
            gcum = tl.cumsum(g_blk, axis=0)
            exp_g = tl.exp(gcum)
            exp_ng = tl.exp(-gcum)
            alpha = a_blk * exp_g
            kappa = a_blk * exp_ng
            q_alpha = q_blk * exp_g
            boffs = tglob * H + head
            bvec = (tl.load(GAMMA + boffs, mask=is_erase, other=0.0)
                    + tl.load(BETA + boffs, mask=is_write, other=0.0))
            gram = tl.dot(alpha, tl.trans(kappa))
            lower = rows[:, None] > rows[None, :]
            lmat = tl.where(lower, gram * bvec[None, :], 0.0)
            rhs = u_blk - tl.dot(alpha, state)
            l2 = tl.dot(lmat, lmat)
            l4 = tl.dot(l2, l2)
            l8 = tl.dot(l4, l4)
            if M == 32:
                l16 = tl.dot(l8, l8)
                r = rhs + tl.dot(l16, rhs)
            else:
                r = rhs
            r = r + tl.dot(l8, r)
            r = r + tl.dot(l4, r)
            r = r + tl.dot(l2, r)
            r = r - tl.dot(lmat, r)
            qgram = tl.dot(q_alpha, tl.trans(kappa))
            lower_eq = rows[:, None] >= rows[None, :]
            pmat = tl.where(lower_eq, qgram * bvec[None, :], 0.0)
            o_blk = scale * (tl.dot(q_alpha, state) + tl.dot(pmat, r))
            tl.store(O + offs_v, o_blk, mask=is_write[:, None])
            state = state + tl.dot(tl.trans(kappa), bvec[:, None] * r)
            glast = tl.sum(tl.where(rows[:, None] == (M - 1), gcum, 0.0), axis=0)
            state = tl.exp(glast)[:, None] * state


def native244_forward(q, k, v, e, log_decay, beta, gamma, *, scale, doc_len,
                      vb=16, chunk=8, num_warps=2, num_stages=1):
    """Token-space EDA forward. q/k/v/e/log_decay [1,T,H,D] fp32 contiguous,
    beta/gamma [1,T,H] fp32 contiguous; documents are doc_len-token spans
    with state reset at each span start (the harness geometry).
    Forward only; carries no autograd graph."""
    if not _TRITON_OK:
        raise RuntimeError('triton import failed')
    B, T, H, D = q.shape
    if B != 1 or T % doc_len or doc_len % chunk or D % vb:
        raise ValueError('native244 expects B=1, chunk|doc_len|T, vb|D')
    o = torch.empty_like(v)
    grid = ((T // doc_len) * H * (D // vb),)
    _eda_native244_fwd_kernel[grid](
        q, k, v, e, log_decay, beta, gamma, o, float(scale),
        H=H, D=D, DOC=doc_len, C=chunk, VB=vb,
        num_warps=num_warps, num_stages=num_stages)
    return o


_SUPPRESS244 = contextvars.ContextVar('eda_native244_suppress', default=False)


def native244_suppressed():
    """True while the surrogate backward re-runs the FLA recurrence; the
    eda_recurrence branch must not re-enter the native Function there."""
    return _SUPPRESS244.get()


# [hybrid250] Vendored FLA stage replay for the surrogate backward.
# Loader and call forms are iter184/iter249's, both measured at
# deinterleaved grad rel 0.0 vs FLA autograd at this geometry.
_VENDORED250 = None
_VENDORED250_SHA256 = '6996bab8243bafa00b130cc0cb492a9e5cd1e376c6d4c228329db7007ac8d328'
_HYBRID250_OFF = False
_HYBRID250_ANNOUNCED = False


def _load_vendored250():
    """In-tree FLA chunk_kda source with the single ``@dispatch('common')``
    registry write neutralized (iter184 loader, verbatim logic)."""
    global _VENDORED250
    if _VENDORED250 is not None:
        return _VENDORED250
    path = (Path(__file__).resolve().parent.parent / 'native' / 'chunk_kda.py')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _VENDORED250_SHA256:
        raise RuntimeError('hybrid250 vendored chunk_kda hash mismatch')
    src = data.decode('utf-8')
    old = "@dispatch('common')"
    if src.count(old) != 1:
        raise RuntimeError('hybrid250 dispatch site not unique')
    src = src.replace(old, '@_hybrid250_identity', 1)
    mod = types.ModuleType('chunk_kda_hybrid250')
    mod.__file__ = str(path)
    mod.__dict__['_hybrid250_identity'] = lambda f: f
    exec(compile(src, str(path), 'exec'), mod.__dict__)
    _VENDORED250 = mod
    return mod


def _vendored250_grads(saved, grad_out, scale, doc_len):
    """Exact FLA gradients for the seven token-space inputs, via the
    vendored stage replay on the batched [nseq, 2*doc_len] geometry
    (iter249 stage sequence and deinterleave map, verbatim)."""
    from mesh.participant.backends.spark_native.graph.eda_kernels import build_interleaved_kda_inputs
    q, k, v, e, log_decay, beta, gamma = saved
    B, T, H, D = q.shape
    nseq, L2 = T // doc_len, 2 * doc_len
    vk = _load_vendored250()
    built = build_interleaved_kda_inputs(*saved)
    built = {name: x.reshape(nseq, L2, *x.shape[2:]).contiguous()
             for name, x in built.items()}
    q2, k2, v2, g2, beta2 = (built['q'], built['k'], built['v'],
                             built['g'], built['beta'])
    do2 = torch.zeros(nseq, L2, H, D, device=v.device, dtype=v.dtype)
    do2[:, 1::2] = grad_out.contiguous().reshape(nseq, doc_len, H, D)
    g_cumsum = vk.chunk_local_cumsum(
        g=g2, scale=vk.RCP_LN2, chunk_size=64,
        cu_seqlens=None, chunk_indices=None)
    w, u, qg, kg, Aqk, Akk = vk.chunk_kda_fwd_intra(
        q=q2, k=k2, v=v2, gk=g_cumsum, beta=beta2, scale=scale,
        cu_seqlens=None, chunk_size=64, chunk_indices=None,
        safe_gate=False, disable_recompute=True)
    h, v_new, _ = vk.chunk_gated_delta_rule_fwd_h(
        k=kg, w=w, u=u, gk=g_cumsum, initial_state=None,
        output_final_state=False, cu_seqlens=None,
        chunk_indices=None, use_exp2=True,
        transpose_state_layout=False)
    dq2, dk2, dv2, db2, dg2, _dh0, _dA, _dbias = vk.chunk_kda_bwd(
        q=q2, k=k2, v=v2, beta=beta2, Aqk=Aqk, Akk=Akk,
        scale=scale, initial_state=None, do=do2, dht=None,
        g=g_cumsum, cu_seqlens=None, chunk_indices=None,
        chunk_size=64, safe_gate=False, use_gate_in_kernel=False,
        A_log=None, dt_bias=None, disable_recompute=True,
        transpose_state_layout=False,
        w=w, u=u, qg=qg, kg=kg, v_new=v_new, h=h)
    got = (dq2[:, 1::2], dk2[:, 1::2], dv2[:, 1::2], dk2[:, 0::2],
           dg2[:, 0::2], db2[:, 1::2], db2[:, 0::2])
    return [g.reshape(t.shape) for g, t in zip(got, saved)]


def _hybrid250_try(ctx, grad_out):
    """Vendored-replay grads, or None to use the iter244 autograd re-run.
    Any exception latches the replay off for the process (saved tensors
    are untouched, so the fallback sees identical inputs)."""
    global _HYBRID250_OFF, _HYBRID250_ANNOUNCED
    if _HYBRID250_OFF or os.environ.get('MESH_EDA_HYBRID250', '1') != '1':
        return None
    saved = ctx.saved_tensors
    q = saved[0]
    doc_len = ctx.doc_len244
    B, T, H, D = q.shape
    if (B != 1 or not grad_out.is_cuda
            or saved[2].dtype not in (torch.float32, torch.bfloat16)
            or T % doc_len or (2 * doc_len) % 64):
        return None
    try:
        no_autocast = torch.autocast('cuda', enabled=False)
        with torch.no_grad(), no_autocast:
            grads = _vendored250_grads(saved, grad_out,
                                       ctx.scale244, doc_len)
    except Exception:
        import traceback
        _HYBRID250_OFF = True
        print(f'[hybrid250] vendored replay failed, latching to FLA '
              f'autograd re-run:\n{traceback.format_exc()[-1200:]}',
              flush=True)
        return None
    if not _HYBRID250_ANNOUNCED:
        _HYBRID250_ANNOUNCED = True
        print('[hybrid250] vendored FLA stage replay in surrogate '
              'backward (no FLA forward re-run)', flush=True)
    return grads


class _NativeFwdFlaBwd244(torch.autograd.Function):
    """Forward: native kernel. Backward: exact VJP of ref_fn (the FLA
    recurrence) at the same inputs. Identical graph in the checkpoint
    first pass and replay, so saved-tensor metadata matches by
    construction -- the iter243 CheckpointError cannot occur."""

    @staticmethod
    def forward(ctx, q, k, v, e, log_decay, beta, gamma, scale, doc_len, ref_fn):
        ctx.save_for_backward(q, k, v, e, log_decay, beta, gamma)
        ctx.ref_fn244 = ref_fn
        # [hybrid250] Plain ctx attrs, not saved tensors: checkpoint
        # saved-tensor metadata is unchanged between passes.
        ctx.scale244 = float(scale)
        ctx.doc_len244 = int(doc_len)
        return native244_forward(q, k, v, e, log_decay, beta, gamma,
                                 scale=scale, doc_len=doc_len)

    @staticmethod
    def backward(ctx, grad_out):
        needs = ctx.needs_input_grad[:7]
        result = [None] * 7
        if any(needs):
            # [hybrid250] Vendored stage replay (exact FLA grads, no
            # forward re-run); None falls through to the iter244 path.
            grads250 = _hybrid250_try(ctx, grad_out)
            if grads250 is not None:
                result = [g if need else None
                          for g, need in zip(grads250, needs)]
                return (*result, None, None, None)
            leaves, targets = [], []
            for t, need in zip(ctx.saved_tensors, needs):
                leaf = t.detach()
                if need:
                    leaf.requires_grad_(True)
                    targets.append(leaf)
                leaves.append(leaf)
            token = _SUPPRESS244.set(True)
            try:
                no_autocast = (torch.autocast('cuda', enabled=False)
                               if grad_out.is_cuda else contextlib.nullcontext())
                with torch.enable_grad(), no_autocast:
                    out = ctx.ref_fn244(*leaves)
                    grads = torch.autograd.grad(
                        out, targets, grad_outputs=grad_out.contiguous(),
                        allow_unused=True)
            finally:
                _SUPPRESS244.reset(token)
            grad_iter = iter(grads)
            result = [next(grad_iter) if need else None for need in needs]
        return (*result, None, None, None)


def native244_apply(q, k, v, e, log_decay, beta, gamma, *, scale, doc_len, ref_fn):
    return _NativeFwdFlaBwd244.apply(q, k, v, e, log_decay, beta, gamma,
                                      float(scale), int(doc_len), ref_fn)
