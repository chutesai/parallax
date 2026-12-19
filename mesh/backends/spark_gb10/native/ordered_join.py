"""Fixed row-order join without materialized DB/DC partial planes.

Width-128 and row-128 MMA partials match the original ordered recipe.
Explicit add.rn separates each completed partial from the next MMA.
"""
import triton
import triton.language as tl


@triton.jit
def _add_rn(left, right):
    return tl.inline_asm_elementwise('add.rn.f32 $0, $1, $2;', constraints='=f,f,f',
        args=[left, right], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit(do_not_specialize=["C"])
def _join_rows(A, ZD, CD, HV, Z, BF, D, DZ, DB, DC,
               C, N: tl.constexpr, R: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr):
    e = tl.program_id(2).to(tl.int64)
    ni = tl.program_id(0)
    n = ni*BN+tl.arange(0, BN)
    r = tl.arange(0, R)
    cd = tl.load(CD+e*R*N+r[:, None]*N+n[None, :], n[None, :] < N, other=0).to(tl.bfloat16)
    bf = tl.load(BF+e*N*R+n[:, None]*R+r[None, :], n[:, None] < N, other=0).to(tl.bfloat16)
    db = tl.zeros((BN, R), tl.float32)
    dc = tl.zeros((R, BN), tl.float32)
    for mi in range(tl.cdiv(C, BM)):
        m = mi*BM+tl.arange(0, BM)
        idx = e*C*N+m[:, None]*N+n[None, :]
        valid = (m[:, None] < C) & (n[None, :] < N)
        a = tl.load(A+idx, valid, other=0).to(tl.float32)
        zdd = tl.load(ZD+e*C*R+m[:, None]*R+r[None, :], m[:, None] < C, other=0)
        b = tl.dot(zdd, cd).to(tl.bfloat16).to(tl.float32)
        hv = tl.load(HV+idx, valid, other=0).to(tl.float32)
        dc = _add_rn(dc, tl.dot(tl.trans(zdd), hv.to(tl.bfloat16)))
        p = tl.sqrt(hv).to(tl.bfloat16).to(tl.float32)
        dy = (a+b).to(tl.bfloat16).to(tl.float32)
        dp = tl.where(p <= 0, 0., dy*(2.*p)).to(tl.bfloat16)
        tl.store(D+idx, dp, valid)
        zu = tl.load(Z+e*C*R+m[:, None]*R+r[None, :], m[:, None] < C, other=0)
        dzp = tl.dot(dp, bf)
        db = _add_rn(db, tl.dot(tl.trans(dp), zu))
        tl.store(DZ+ni*(tl.num_programs(2)*C*R)+e*C*R+m[:, None]*R+r[None, :],
                 dzp, m[:, None] < C)
    tl.store(DB+e*N*R+n[:, None]*R+r[None, :], db, n[:, None] < N)
    tl.store(DC+e*R*N+r[:, None]*N+n[None, :], dc, n[None, :] < N)
