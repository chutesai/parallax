"""Hybrid register-accumulated expert join for GB10 (SM 12.1).

Replaces ordered_join's 297 MB/layer DZ partial plane write + second reduction pass
(5.44 s/update) and atomic_join's 3-way DB/DC/DZ global atomics (3.53 s/update) with:
  - One program per (n_tile, expert) looping over C in BM=128 tiles.
  - DB and DC accumulated purely in FP32 registers across C (ZERO DB/DC atomics,
    exact deterministic row order!).
  - Only the tiny [E, C, R] DZ tensor (56x smaller than DZ partials!) uses atomic_add.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["C"])
def _join_hybrid_kernel(
    A, ZD, CD, HV, Z, BF, D, DZ, DB, DC,
    C, N: tl.constexpr, R: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    ACC_DB: tl.constexpr, ACC_DC: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    e = tl.program_id(1).to(tl.int64)
    ni = tl.program_id(0)
    n = ni * BN + tl.arange(0, BN)
    r = tl.arange(0, R)
    nmask = n < N
    # Load expert's CD[r, n] and BF[n, r] ONCE per (n_tile, expert) — reused across all C tiles!
    cd = tl.load(CD + e * R * N + r[:, None] * N + n[None, :], nmask[None, :], other=0).to(tl.bfloat16)
    bf = tl.load(BF + e * N * R + n[:, None] * R + r[None, :], nmask[:, None], other=0).to(tl.bfloat16)
    db = tl.zeros((BN, R), tl.float32)
    dc = tl.zeros((R, BN), tl.float32)
    for mi in range(tl.cdiv(C, BM)):
        m = mi * BM + tl.arange(0, BM)
        mmask = m < C
        idx = e * C * N + m[:, None].to(tl.int64) * N + n[None, :]
        valid = mmask[:, None] & nmask[None, :]
        a = tl.load(A + idx, valid, other=0).to(tl.float32)
        zdd = tl.load(ZD + e * C * R + m[:, None] * R + r[None, :], mmask[:, None], other=0)
        b = tl.dot(zdd, cd).to(tl.bfloat16).to(tl.float32)
        hv = tl.load(HV + idx, valid, other=0).to(tl.float32)
        dc += tl.dot(tl.trans(zdd), hv.to(tl.bfloat16))
        p = tl.sqrt(hv).to(tl.bfloat16).to(tl.float32)
        dy = (a + b).to(tl.bfloat16).to(tl.float32)
        dp = tl.where(p <= 0, 0.0, dy * (2.0 * p)).to(tl.bfloat16)
        tl.store(D + idx, dp, valid)
        zu = tl.load(Z + e * C * R + m[:, None] * R + r[None, :], mmask[:, None], other=0)
        dzp = tl.dot(dp, bf)
        db += tl.dot(tl.trans(dp), zu)
        tl.atomic_add(DZ + e * C * R + m[:, None] * R + r[None, :], dzp, mask=mmask[:, None])

    db_out = db.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else db
    dc_out = dc.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else dc
    db_ptr = DB + e * N * R + n[:, None] * R + r[None, :]
    dc_ptr = DC + e * R * N + r[:, None] * N + n[None, :]
    if ACC_DB:
        db_out += tl.load(db_ptr, nmask[:, None], other=0)
    if ACC_DC:
        dc_out += tl.load(dc_ptr, nmask[None, :], other=0)
    tl.store(db_ptr, db_out, nmask[:, None])
    tl.store(dc_ptr, dc_out, nmask[None, :])


def join_hybrid(a, zd, cd, hv, z, bf, d, dz, db, dc, *, acc_db=False, acc_dc=False, round_bf16=True):
    E, C, N = a.shape
    R = z.shape[-1]
    dz.zero_()
    _join_hybrid_kernel[(triton.cdiv(N, 128), E)](
        a, zd, cd, hv, z, bf, d, dz, db, dc,
        C, N, R, 64, 128, acc_db, acc_dc, round_bf16,
        num_warps=4, num_stages=2,
    )


def install():
    """Replace fused.join_dualadapter_bwd_h400 with hybrid register-accumulated join."""
    from . import fused
    def _wrapped(a, dzd, cd, h, zu, bf, grad_dtype, dest337=None, dc_dest337=None):
        e, c, n = a.shape
        r = zu.shape[-1]
        d = torch.empty_like(a)
        dz32 = torch.zeros((e, c, r), device=a.device, dtype=torch.float32)
        if dest337 is not None:
            flat_b, mode_b = dest337
            db32 = flat_b.view(e, n, r)
            acc_db = (mode_b == "accum")
        else:
            db32 = torch.empty((e, n, r), device=a.device, dtype=torch.float32)
            acc_db = False
        if dc_dest337 is not None:
            flat_c, mode_c = dc_dest337
            dc32 = flat_c.view(e, r, n)
            acc_dc = (mode_c == "accum")
        else:
            dc32 = torch.empty((e, r, n), device=a.device, dtype=torch.float32)
            acc_dc = False
        _join_hybrid_kernel[(triton.cdiv(n, 128), e)](
            a, dzd, cd, h, zu, bf, d, dz32, db32, dc32,
            c, n, r, 64, 128, acc_db, acc_dc, True,
            num_warps=4, num_stages=2,
        )
        m = fused._beta337()
        if dest337 is not None and m is not None:
            m.BETA337_STATS["db"] += 1
        if dc_dest337 is not None and m is not None:
            m.BETA337_STATS["dc"] += 1
        db_out = db32 if (dest337 is not None or grad_dtype == torch.float32) else db32.to(grad_dtype)
        dc_out = dc32 if (dc_dest337 is not None or grad_dtype == torch.float32) else dc32.to(grad_dtype)
        return d, dz32.bfloat16(), db_out, dc_out

    fused.join_dualadapter_bwd_h400 = _wrapped
    return _wrapped
