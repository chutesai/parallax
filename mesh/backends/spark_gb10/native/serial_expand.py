"""Width-serial exact forward contraction with no ZD partial planes."""
import torch
import triton
import triton.language as tl
from .ordered_join import _add_rn


@triton.jit(do_not_specialize=['C'])
def _widths(Z, B, CD, BASE, H, ZD, C, N: tl.constexpr, R: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    m = tl.program_id(0)*BM+tl.arange(0, BM)
    r = tl.arange(0, R)
    z = tl.load(Z+e*C*R+m[:, None]*R+r[None, :], m[:, None] < C, other=0)
    acc = tl.zeros((BM, R), tl.float32)
    for ni in range(tl.cdiv(N, BN)):
        n = ni*BN+tl.arange(0, BN)
        b = tl.load(B+e*N*R+n[None, :]*R+r[:, None], n[None, :] < N, other=0).to(tl.bfloat16)
        adapter = tl.dot(z, b).to(tl.bfloat16).to(tl.float32)
        idx = e*C*N+m[:, None]*N+n[None, :]
        valid = (m[:, None] < C) & (n[None, :] < N)
        base = tl.load(BASE+idx, valid, other=0).to(tl.float32)
        p = (base+adapter).to(tl.bfloat16).to(tl.float32)
        h = tl.where(p < 0, 0., p)
        hv = (h*h).to(tl.bfloat16)
        tl.store(H+idx, hv, valid)
        cd = tl.load(CD+e*R*N+r[:, None]*N+n[None, :], n[None, :] < N, other=0).to(tl.bfloat16)
        acc = _add_rn(acc, tl.dot(hv, tl.trans(cd)))
    tl.store(ZD+e*C*R+m[:, None]*R+r[None, :], acc, m[:, None] < C)


def expand(z, b, cd, base, *, bm=32, warps=4, stages=1):
    e, c, r = z.shape
    n = b.shape[1]
    h = torch.empty_like(base)
    zd = torch.empty_like(z)
    _widths[(triton.cdiv(c, bm), e)](z, b, cd, base, h, zd, c, n, r, bm, 128,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    return h, zd

