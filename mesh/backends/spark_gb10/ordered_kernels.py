"""Fixed CTA partial order for the versioned Spark Flex recipe.

Derived from spark_truth/tree/truth/deterministic_kernels.py (7914a4a8).
Each CTA writes its original partial into a disjoint plane; reduction is ordered.
"""

import triton

import triton.language as tl

@triton.jit
def _expand_add_relu_zd_honly_fixed(Z,B,CD,BASE,H,ZD,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    # _expand_add_relu_zd without the pre store. Backward rebuilds pre from
    # the retained h: h = bf16(max(pre,0)^2), and bf16(sqrt(h)) == pre for
    # every bf16 pre in [2^-60, 1e18] (checked over the full bf16 grid);
    # pre <= 0 gives h == 0. Saves one [C,N] bf16 write per bucket forward.
    # [pair375] paired-m grouped raster: grid is (GM*GN,1,E); groups of 2
    # m-tiles issue back-to-back at the same n before n advances.
    e=tl.program_id(2)
    GM=(C+BM-1)//BM;GN=(N+BN-1)//BN
    pid=tl.program_id(0);g375=pid//(2*GN);rem375=pid-g375*2*GN
    gs375=tl.minimum(2,GM-2*g375)
    m=(2*g375+rem375%gs375)*BM+tl.arange(0,BM)
    n=(rem375//gs375)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    z=tl.load(Z+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    b=tl.load(B+e*N*R+n[None,:]*R+r[:,None],n[None,:]<N,other=0).to(tl.bfloat16)
    adapter=tl.dot(z,b).to(tl.bfloat16).to(tl.float32)
    idx=e.to(tl.int64)*C*N+m[:,None].to(tl.int64)*N+n[None,:]
    valid=(m[:,None]<C)&(n[None,:]<N)
    base=tl.load(BASE+idx,valid,other=0).to(tl.float32)
    p=(base+adapter).to(tl.bfloat16).to(tl.float32)
    h=tl.where(p<0,0.,p)
    hv=(h*h).to(tl.bfloat16)
    tl.store(H+idx,hv,valid)
    cd=tl.load(CD+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],n[None,:]<N,other=0).to(tl.bfloat16)
    zdp=tl.dot(hv,tl.trans(cd))
    tl.store(ZD+(rem375//gs375)*(tl.num_programs(2)*C*R)+e*C*R+m[:,None]*R+r[None,:],zdp,mask=m[:,None]<C)

@triton.jit
def _join_dualadapter_bwd_h400_fixed(A,ZD,CD,HV,Z,BF,D,DZ,DB,DC,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    # [dcjoin400] _join_dualadapter_bwd_h verbatim plus the dc partial
    # dc[r,n] += sum over this m-tile of dzd[c,r]*h[c,n] (the
    # _wgrad_dc_h337 contraction on the zdd/hv tiles already loaded).
    # hv is the fp32 widening of the bf16 h, so hv.to(bf16) is the
    # identical operand the dc kernel loads; masked rows contribute 0
    # in both. DC is an fp32 accumulator (GM-way atomic order, same
    # class as DZ/DB below); the wrapper applies the bf16 rounding
    # where _wgrad_dc_h337's epilogue rounds. K-tile is BM=128 here
    # vs BC=64 in the standalone kernel, so the fp32 association of
    # the c-sum differs from stock before that rounding.
    e=tl.program_id(2)
    GM=(C+BM-1)//BM;GN=(N+BN-1)//BN
    pid=tl.program_id(0);g375=pid//(2*GN);rem375=pid-g375*2*GN
    gs375=tl.minimum(2,GM-2*g375)
    m=(2*g375+rem375%gs375)*BM+tl.arange(0,BM)
    n=(rem375//gs375)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    idx=e.to(tl.int64)*C*N+m[:,None].to(tl.int64)*N+n[None,:]
    valid=(m[:,None]<C)&(n[None,:]<N)
    a=tl.load(A+idx,valid,other=0).to(tl.float32)
    zdd=tl.load(ZD+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    cd=tl.load(CD+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],n[None,:]<N,other=0).to(tl.bfloat16)
    b=tl.dot(zdd,cd).to(tl.bfloat16).to(tl.float32)
    hv=tl.load(HV+idx,valid,other=0).to(tl.float32)
    dcp=tl.dot(tl.trans(zdd),hv.to(tl.bfloat16))
    tl.store(DC+(2*g375+rem375%gs375)*(tl.num_programs(2)*N*R)+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],dcp,mask=n[None,:]<N)
    p=tl.sqrt(hv).to(tl.bfloat16).to(tl.float32)
    dy=(a+b).to(tl.bfloat16).to(tl.float32)
    dp=tl.where(p<=0,0.,dy*(2.*p)).to(tl.bfloat16)
    tl.store(D+idx,dp,valid)
    bf=tl.load(BF+e*N*R+n[:,None]*R+r[None,:],n[:,None]<N,other=0).to(tl.bfloat16)
    zu=tl.load(Z+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    dzp=tl.dot(dp,bf)
    dbp=tl.dot(tl.trans(dp),zu)
    tl.store(DZ+(rem375//gs375)*(tl.num_programs(2)*C*R)+e*C*R+m[:,None]*R+r[None,:],dzp,mask=m[:,None]<C)
    tl.store(DB+(2*g375+rem375%gs375)*(tl.num_programs(2)*N*R)+e*N*R+n[:,None]*R+r[None,:],dbp,mask=n[:,None]<N)

@triton.jit
def _join_dualadapter_bwd_h_fixed(A,ZD,CD,HV,Z,BF,D,DZ,DB,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    # _join_dualadapter_bwd reading the retained h (= bf16(relu2(pre)))
    # instead of pre. pre is rebuilt as bf16(sqrt(h)): identity for every
    # bf16 pre in [2^-60, 1e18] (full-grid check), and h == 0 exactly where
    # pre <= 0, so the mask and the 2*pre factor are unchanged.
    # [pair375] paired-m grouped raster (see _expand_add_relu_zd_honly).
    e=tl.program_id(2)
    GM=(C+BM-1)//BM;GN=(N+BN-1)//BN
    pid=tl.program_id(0);g375=pid//(2*GN);rem375=pid-g375*2*GN
    gs375=tl.minimum(2,GM-2*g375)
    m=(2*g375+rem375%gs375)*BM+tl.arange(0,BM)
    n=(rem375//gs375)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    idx=e.to(tl.int64)*C*N+m[:,None].to(tl.int64)*N+n[None,:]
    valid=(m[:,None]<C)&(n[None,:]<N)
    a=tl.load(A+idx,valid,other=0).to(tl.float32)
    zdd=tl.load(ZD+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    cd=tl.load(CD+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],n[None,:]<N,other=0).to(tl.bfloat16)
    b=tl.dot(zdd,cd).to(tl.bfloat16).to(tl.float32)
    hv=tl.load(HV+idx,valid,other=0).to(tl.float32)
    p=tl.sqrt(hv).to(tl.bfloat16).to(tl.float32)
    dy=(a+b).to(tl.bfloat16).to(tl.float32)
    dp=tl.where(p<=0,0.,dy*(2.*p)).to(tl.bfloat16)
    tl.store(D+idx,dp,valid)
    bf=tl.load(BF+e*N*R+n[:,None]*R+r[None,:],n[:,None]<N,other=0).to(tl.bfloat16)
    zu=tl.load(Z+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    dzp=tl.dot(dp,bf)
    dbp=tl.dot(tl.trans(dp),zu)
    tl.store(DZ+(rem375//gs375)*(tl.num_programs(2)*C*R)+e*C*R+m[:,None]*R+r[None,:],dzp,mask=m[:,None]<C)
    tl.store(DB+(2*g375+rem375%gs375)*(tl.num_programs(2)*N*R)+e*N*R+n[:,None]*R+r[None,:],dbp,mask=n[:,None]<N)

@triton.jit
def _dw_fixed(X, G, DOC, DW, T, C, R, SX, BR: tl.constexpr, BC: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        t = rows % T
        doc = tl.load(DOC + rows, mask=rows < R, other=0)
        cmask = cols < C
        base = rows.to(tl.int64)[:, None] * C + cols[None, :]
        base_x = rows.to(tl.int64)[:, None] * SX + cols[None, :]
        gv = tl.load(G + base, mask=(rows < R)[:, None] & cmask[None, :],
                     other=0.0).to(tl.float32)
        for tap in range(4):
            shift = tap - 3
            valid = ((t + shift) >= doc) & (rows < R)
            xv = tl.load(X + base_x + shift * SX,
                         mask=valid[:, None] & cmask[None, :], other=0.0)
            part = tl.sum(xv.to(tl.float32) * gv, axis=0)
            tl.store(DW + tl.program_id(0)*C*4 + cols * 4 + tap, part, mask=cmask)

@triton.jit(do_not_specialize=["N", "PARTS"])
def _reduce_fixed(P,D,N,PARTS,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    acc=tl.zeros((B,),tl.float32)
    for p in range(PARTS):
        acc=acc+tl.load(P+p*N+i,i<N,other=0)
    tl.store(D+i,acc,i<N)


from .graph.triton_block_attn_res import _select_ptr

@triton.jit
def _bar_inter_fixed(
    q_ptr,
    gamma_ptr,
    grad_weighted_ptr,
    grad_max_ptr,
    grad_denom_ptr,
    saved_max_ptr,
    grad_qeff_ptr,
    src0,
    src1,
    src2,
    src3,
    src4,
    src5,
    src6,
    src7,
    src8,
    src9,
    src10,
    src11,
    src12,
    src13,
    src14,
    src15,
    grad_src0,
    grad_src1,
    grad_src2,
    grad_src3,
    grad_src4,
    grad_src5,
    grad_src6,
    grad_src7,
    grad_src8,
    grad_src9,
    grad_src10,
    grad_src11,
    grad_src12,
    grad_src13,
    grad_src14,
    grad_src15,
    n_tokens: tl.constexpr,
    d_model: tl.constexpr,
    n_blocks: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAX_BLOCK_COUNT: tl.constexpr,
):
    layer_idx = tl.program_id(0)
    token = tl.program_id(1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d_model
    q = tl.load(q_ptr + layer_idx * d_model + offs, mask=mask, other=0.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + layer_idx * d_model + offs, mask=mask, other=0.0).to(tl.float32)
    qeff = q * gamma
    grad_weighted = tl.load(
        grad_weighted_ptr + (layer_idx * n_tokens + token) * d_model + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    grad_max = tl.load(grad_max_ptr + layer_idx * n_tokens + token).to(tl.float32)
    grad_denom = tl.load(grad_denom_ptr + layer_idx * n_tokens + token).to(tl.float32)
    # [bar349] The forward kernel stored this exact max (same score
    # expression, BLOCK_D and num_warps in both launchers); load it
    # instead of a full recompute pass over every source block.
    max_score = tl.load(saved_max_ptr + layer_idx * n_tokens + token).to(tl.float32)

    weighted_dot_sum = tl.full((), 0.0, tl.float32)
    max_count = tl.full((), 0.0, tl.float32)
    for block_idx in tl.static_range(0, MAX_BLOCK_COUNT):
        if block_idx < n_blocks:
            src = _select_ptr(
                block_idx,
                src0,
                src1,
                src2,
                src3,
                src4,
                src5,
                src6,
                src7,
                src8,
                src9,
                src10,
                src11,
                src12,
                src13,
                src14,
                src15,
            )
            x = tl.load(src + token * d_model + offs, mask=mask, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) / d_model
            inv_rms = tl.rsqrt(mean_sq + eps)
            score = tl.sum(x * qeff, axis=0) * inv_rms
            weight = tl.exp(score - max_score)
            direct = tl.sum(grad_weighted * x, axis=0) + grad_denom
            weighted_dot_sum += weight * direct
            max_count += tl.where(score == max_score, 1.0, 0.0)

    grad_qeff = tl.zeros((BLOCK_D,), tl.float32)
    for block_idx in tl.static_range(0, MAX_BLOCK_COUNT):
        if block_idx < n_blocks:
            src = _select_ptr(
                block_idx,
                src0,
                src1,
                src2,
                src3,
                src4,
                src5,
                src6,
                src7,
                src8,
                src9,
                src10,
                src11,
                src12,
                src13,
                src14,
                src15,
            )
            grad_src = _select_ptr(
                block_idx,
                grad_src0,
                grad_src1,
                grad_src2,
                grad_src3,
                grad_src4,
                grad_src5,
                grad_src6,
                grad_src7,
                grad_src8,
                grad_src9,
                grad_src10,
                grad_src11,
                grad_src12,
                grad_src13,
                grad_src14,
                grad_src15,
            )
            x = tl.load(src + token * d_model + offs, mask=mask, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) / d_model
            inv_rms = tl.rsqrt(mean_sq + eps)
            score = tl.sum(x * qeff, axis=0) * inv_rms
            weight = tl.exp(score - max_score)
            direct = tl.sum(grad_weighted * x, axis=0) + grad_denom
            is_max = score == max_score
            max_share = tl.where(max_count > 0.0, 1.0 / max_count, 0.0)
            dscore = weight * direct + tl.where(
                is_max, (grad_max - weighted_dot_sum) * max_share, 0.0
            )
            dscore_dx = inv_rms * qeff - (score * x * inv_rms * inv_rms / d_model)
            grad_x = weight * grad_weighted + dscore * dscore_dx
            grad_qeff += dscore * inv_rms * x
            tl.store(
                grad_src + (layer_idx * n_tokens + token) * d_model + offs,
                grad_x,
                mask=mask,
            )

    tl.store(
        grad_qeff_ptr + (token * tl.num_programs(0) + layer_idx) * d_model + offs,
        grad_qeff,
        mask=mask,
    )
