"""Opt-in exact-rounding fused pointwise expert block; stable packed/ untouched."""
import os as _os337
import types
import torch
import triton
import triton.language as tl

# [beta337] Producer-direct wide-bank grad accumulation (see
# compact_bucket/backend.py): when the block's wide inputs are FP32 bank
# slices, db/dc are written straight into .grad and the destination view
# is returned as the slice grad; the split node skips it. Any lookup
# failure leaves every path below byte-for-byte stock.
_BETA337_ON = _os337.environ.get('MESH_BETA337', '1') == '1'
# [beta338] Same producer-direct mechanism extended to the narrow banks
# (up_A/dn_B: da/dd). Narrow grad carriers become FP32 master slices via
# the direct split (backend wiring), the cached BF16 casts become detached
# load-source masters exactly like the wide ones, and the da gather kernel
# / dd widen write straight into .grad. Iters 332/333 measured split-node
# mechanisms (foreach, cat+Triton) at -0.50/-0.21%; the producer epilogue
# was never measured for the narrow banks. MESH_BETA338=0 restores the
# beta337-only wiring.
_BETA338_ON = _os337.environ.get('MESH_BETA338', '1') == '1'
# [dcjoin400] Fuse the down-adapter wgrad dc (the standalone
# _wgrad_dc_h337 kernel, 76.0 ms/micro-batch at iter385) into
# _join_dualadapter_bwd_h, which already streams the identical
# dzd/h tiles: one extra dot + fp32 atomic per join program replaces
# dc's full re-read of h+dzd. MESH_DCJOIN400=0 restores stock.
_DCJOIN400_ON = _os337.environ.get('MESH_DCJOIN400', '1') == '1'
_DCJOIN400_PRINTED = [False]
_BETA337_MOD = [None]


def _beta337():
    if _BETA337_MOD[0] is None:
        try:
            from . import compact_bucket as _m337
            _BETA337_MOD[0] = _m337
        except Exception:
            _BETA337_MOD[0] = False
    return _BETA337_MOD[0] or None


@triton.jit
def _wgrad_dc_h337(DZD,HV,DC,C,N,R:tl.constexpr,BC:tl.constexpr,BN:tl.constexpr,ACC:tl.constexpr):
    # _wgrad_dc_h with the epilogue optionally accumulating into DC, for
    # [beta337] direct writes into the FP32 .grad slice. The BF16 rounding
    # before the add is at the identical point as stock (kernel store,
    # then split-node FP32 add), so each micro-batch contributes the same
    # rounded value to the same FP32 accumulator in the same order.
    e=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    nmask=n<N
    acc=tl.zeros((R,BN),tl.float32)
    hbase=HV+e.to(tl.int64)*C*N
    zbase=DZD+e*C*R
    for c0 in range(0,C,BC):
        c=c0+tl.arange(0,BC)
        cmask=c<C
        z=tl.load(zbase+c[:,None]*R+r[None,:],cmask[:,None],other=0)
        ht=tl.load(hbase+c[:,None].to(tl.int64)*N+n[None,:],
                   cmask[:,None]&nmask[None,:],other=0)
        acc+=tl.dot(tl.trans(z),ht)
    ptr=DC+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:]
    v=acc.to(tl.bfloat16).to(tl.float32)
    if ACC:
        v+=tl.load(ptr,nmask[None,:],other=0)
    tl.store(ptr,v,nmask[None,:])


@triton.jit
def _round_add337(SRC,DST,N,BLOCK:tl.constexpr):
    # DST += bf16_round(SRC) in one pass: stock spends _round_bf16_inplace
    # (read+write of the db temp) plus the split node's add (read temp,
    # read+write dest); this is the same rounding and the same FP32 add.
    i=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    m=i<N
    v=tl.load(SRC+i,m,other=0).to(tl.bfloat16).to(tl.float32)
    d=tl.load(DST+i,m,other=0)
    tl.store(DST+i,d+v,m)

@triton.jit
def _add_relu(A,B,P,H,N:tl.constexpr,BLOCK:tl.constexpr):
    # Fine3's padded E96 x capacity x f11264 can exceed 2**31 elements.
    # Widen before multiplying: a wrapped negative offset also passes i < N.
    i=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    a=tl.load(A+i,i<N,other=0).to(tl.float32)
    b=tl.load(B+i,i<N,other=0).to(tl.float32)
    p=(a+b).to(tl.bfloat16).to(tl.float32)
    h=tl.where(p<0,0.,p)
    tl.store(P+i,p,i<N);tl.store(H+i,h*h,i<N)

@triton.jit
def _join_relu_bwd(A,B,P,D,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    a=tl.load(A+i,i<N,other=0).to(tl.float32)
    b=tl.load(B+i,i<N,other=0).to(tl.float32)
    p=tl.load(P+i,i<N,other=0).to(tl.float32)
    dy=(a+b).to(tl.bfloat16).to(tl.float32)
    tl.store(D+i,tl.where(p<=0,0.,dy*(2.*p)),i<N)

@triton.jit
def _expand_add_relu(Z,B,BASE,P,H,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    e=tl.program_id(2)
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    z=tl.load(Z+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    # B may be the FP32 master (wide-factor cast bypass); converting here
    # yields the identical BF16 values the bank cast produced.
    b=tl.load(B+e*N*R+n[None,:]*R+r[:,None],n[None,:]<N,other=0).to(tl.bfloat16)
    adapter=tl.dot(z,b).to(tl.bfloat16).to(tl.float32)
    idx=e.to(tl.int64)*C*N+m[:,None].to(tl.int64)*N+n[None,:]
    valid=(m[:,None]<C)&(n[None,:]<N)
    base=tl.load(BASE+idx,valid,other=0).to(tl.float32)
    p=(base+adapter).to(tl.bfloat16).to(tl.float32)
    h=tl.where(p<0,0.,p)
    tl.store(P+idx,p,valid);tl.store(H+idx,h*h,valid)

@triton.jit
def _expand_add_relu_zd(Z,B,CD,BASE,P,H,ZD,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    # _expand_add_relu plus the down-adapter compress on the same h tile:
    # zd[m,r] = sum_n bf16(relu2(pre[m,n])) * dn_A[r,n] ([E,R,N] layout),
    # accumulated fp32 across n-tiles via atomics (the join kernels'
    # dz32/db32 pattern) and bf16-rounded once by the wrapper, exactly
    # where bmm(h, dn_A^T) rounds. The standalone zd bmm's full reread
    # of the [C,N] h tensor disappears; h is still stored for the
    # frozen down GEMM, which is its only remaining consumer.
    e=tl.program_id(2)
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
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
    tl.store(P+idx,p,valid);tl.store(H+idx,hv,valid)
    cd=tl.load(CD+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],n[None,:]<N,other=0).to(tl.bfloat16)
    zdp=tl.dot(hv,tl.trans(cd))
    tl.atomic_add(ZD+e*C*R+m[:,None]*R+r[None,:],zdp,mask=m[:,None]<C)

@triton.jit
def _expand_add_relu_zd_honly(Z,B,CD,BASE,H,ZD,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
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
    tl.atomic_add(ZD+e*C*R+m[:,None]*R+r[None,:],zdp,mask=m[:,None]<C)

@triton.jit
def _join_upadapter_bwd(A,B,P,Z,BF,D,DZ,DB,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    e=tl.program_id(2)
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    idx=e.to(tl.int64)*C*N+m[:,None].to(tl.int64)*N+n[None,:]
    valid=(m[:,None]<C)&(n[None,:]<N)
    a=tl.load(A+idx,valid,other=0).to(tl.float32)
    b=tl.load(B+idx,valid,other=0).to(tl.float32)
    p=tl.load(P+idx,valid,other=0).to(tl.float32)
    dy=(a+b).to(tl.bfloat16).to(tl.float32)
    dp=tl.where(p<=0,0.,dy*(2.*p)).to(tl.bfloat16)
    tl.store(D+idx,dp,valid)
    bf=tl.load(BF+e*N*R+n[:,None]*R+r[None,:],n[:,None]<N,other=0).to(tl.bfloat16)
    zu=tl.load(Z+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    dzp=tl.dot(dp,bf)
    dbp=tl.dot(tl.trans(dp),zu)
    tl.atomic_add(DZ+e*C*R+m[:,None]*R+r[None,:],dzp,mask=m[:,None]<C)
    tl.atomic_add(DB+e*N*R+n[:,None]*R+r[None,:],dbp,mask=n[:,None]<N)

@triton.jit
def _join_dualadapter_bwd(A,ZD,CD,P,Z,BF,D,DZ,DB,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    e=tl.program_id(2)
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    idx=e.to(tl.int64)*C*N+m[:,None].to(tl.int64)*N+n[None,:]
    valid=(m[:,None]<C)&(n[None,:]<N)
    a=tl.load(A+idx,valid,other=0).to(tl.float32)
    # Down-adapter expand dh_adapt = dzd @ CD ([E,R,N] layout), bf16-rounded
    # exactly where the bmm in adapter_backward rounds, then joined.
    zdd=tl.load(ZD+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    # CD/BF may be the FP32 masters (saved instead of the BF16 casts to free
    # retained bytes); converting here yields the identical BF16 values.
    cd=tl.load(CD+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],n[None,:]<N,other=0).to(tl.bfloat16)
    b=tl.dot(zdd,cd).to(tl.bfloat16).to(tl.float32)
    p=tl.load(P+idx,valid,other=0).to(tl.float32)
    dy=(a+b).to(tl.bfloat16).to(tl.float32)
    dp=tl.where(p<=0,0.,dy*(2.*p)).to(tl.bfloat16)
    tl.store(D+idx,dp,valid)
    bf=tl.load(BF+e*N*R+n[:,None]*R+r[None,:],n[:,None]<N,other=0).to(tl.bfloat16)
    zu=tl.load(Z+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    dzp=tl.dot(dp,bf)
    dbp=tl.dot(tl.trans(dp),zu)
    tl.atomic_add(DZ+e*C*R+m[:,None]*R+r[None,:],dzp,mask=m[:,None]<C)
    tl.atomic_add(DB+e*N*R+n[:,None]*R+r[None,:],dbp,mask=n[:,None]<N)

@triton.jit
def _join_dualadapter_bwd_h(A,ZD,CD,HV,Z,BF,D,DZ,DB,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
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
    tl.atomic_add(DZ+e*C*R+m[:,None]*R+r[None,:],dzp,mask=m[:,None]<C)
    tl.atomic_add(DB+e*N*R+n[:,None]*R+r[None,:],dbp,mask=n[:,None]<N)

@triton.jit
def _join_dualadapter_bwd_h400(A,ZD,CD,HV,Z,BF,D,DZ,DB,DC,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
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
    tl.atomic_add(DC+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],dcp,mask=n[None,:]<N)
    p=tl.sqrt(hv).to(tl.bfloat16).to(tl.float32)
    dy=(a+b).to(tl.bfloat16).to(tl.float32)
    dp=tl.where(p<=0,0.,dy*(2.*p)).to(tl.bfloat16)
    tl.store(D+idx,dp,valid)
    bf=tl.load(BF+e*N*R+n[:,None]*R+r[None,:],n[:,None]<N,other=0).to(tl.bfloat16)
    zu=tl.load(Z+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    dzp=tl.dot(dp,bf)
    dbp=tl.dot(tl.trans(dp),zu)
    tl.atomic_add(DZ+e*C*R+m[:,None]*R+r[None,:],dzp,mask=m[:,None]<C)
    tl.atomic_add(DB+e*N*R+n[:,None]*R+r[None,:],dbp,mask=n[:,None]<N)

@triton.jit
def _wgrad_dc_relu2(DZD,P,DC,C,N,R:tl.constexpr,BC:tl.constexpr,BN:tl.constexpr):
    # dc[r,n] = sum_c dzd[c,r] * relu2(pre[c,n]); h is rebuilt on the fly from
    # the saved pre (bf16-rounded exactly where the forward stored h), so the
    # [C,N] h tensor is never saved or materialized in the backward.
    e=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    nmask=n<N
    acc=tl.zeros((R,BN),tl.float32)
    pbase=P+e.to(tl.int64)*C*N
    zbase=DZD+e*C*R
    for c0 in range(0,C,BC):
        c=c0+tl.arange(0,BC)
        cmask=c<C
        z=tl.load(zbase+c[:,None]*R+r[None,:],cmask[:,None],other=0)
        p=tl.load(pbase+c[:,None].to(tl.int64)*N+n[None,:],
                  cmask[:,None]&nmask[None,:],other=0).to(tl.float32)
        h=tl.where(p<0,0.,p)
        acc+=tl.dot(tl.trans(z),(h*h).to(tl.bfloat16))
    # Round once to BF16, then widen: storing into a BF16 DC re-narrows to
    # the identical value; an FP32 DC keeps the widened rounded value.
    tl.store(DC+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],
             acc.to(tl.bfloat16).to(tl.float32),nmask[None,:])

def wgrad_dc_relu2(dzd,pre,grad_dtype):
    e,c,r=dzd.shape;n=pre.shape[-1]
    # The kernel rounds acc to BF16 before storing; storing into an FP32
    # buffer widens on the store, identical to the old .to(grad_dtype)
    # pass over a BF16 temporary (one wide read+write pair fewer).
    dc=torch.empty(e,r,n,device=pre.device,
                   dtype=grad_dtype if grad_dtype==torch.float32 else torch.bfloat16)
    _wgrad_dc_relu2[(triton.cdiv(n,128),e)](
        dzd,pre,dc,c,n,r,64,128,num_warps=8,enable_fp_fusion=False)
    # Match adapter_backward: bf16 bmm output, then cast to grad dtype.
    return dc if dc.dtype==grad_dtype else dc.to(grad_dtype)

@triton.jit
def _wgrad_dc_h(DZD,HV,DC,C,N,R:tl.constexpr,BC:tl.constexpr,BN:tl.constexpr):
    # dc[r,n] = sum_c dzd[c,r] * h[c,n] with h read directly: the retained
    # h is bit-identical to the relu2(pre) _wgrad_dc_relu2 rebuilds inline.
    e=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    nmask=n<N
    acc=tl.zeros((R,BN),tl.float32)
    hbase=HV+e.to(tl.int64)*C*N
    zbase=DZD+e*C*R
    for c0 in range(0,C,BC):
        c=c0+tl.arange(0,BC)
        cmask=c<C
        z=tl.load(zbase+c[:,None]*R+r[None,:],cmask[:,None],other=0)
        ht=tl.load(hbase+c[:,None].to(tl.int64)*N+n[None,:],
                   cmask[:,None]&nmask[None,:],other=0)
        acc+=tl.dot(tl.trans(z),ht)
    tl.store(DC+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],
             acc.to(tl.bfloat16).to(tl.float32),nmask[None,:])

def wgrad_dc_h(dzd,h,grad_dtype,dest337=None):
    e,c,r=dzd.shape;n=h.shape[-1]
    if dest337 is not None:
        # [beta337] Write into the flat .grad destination; return it
        # reshaped so the caller can restore the input slice shape.
        flat,mode=dest337
        dc=flat.view(e,r,n)
        _wgrad_dc_h337[(triton.cdiv(n,128),e)](
            dzd,h,dc,c,n,r,64,128,mode=='accum',
            num_warps=8,enable_fp_fusion=False)
        _m=_beta337()
        if _m is not None:_m.BETA337_STATS['dc']+=1
        return dc
    dc=torch.empty(e,r,n,device=h.device,
                   dtype=grad_dtype if grad_dtype==torch.float32 else torch.bfloat16)
    _wgrad_dc_h[(triton.cdiv(n,128),e)](
        dzd,h,dc,c,n,r,64,128,num_warps=8,enable_fp_fusion=False)
    # Match adapter_backward: bf16 bmm output, then cast to grad dtype.
    return dc if dc.dtype==grad_dtype else dc.to(grad_dtype)

@triton.jit
def _wgrad_da_gather(DZU,SRC,ROWS,DA,C,N,R:tl.constexpr,BC:tl.constexpr,BN:tl.constexpr):
    # da[r,n] = sum_c dzu[c,r] * dispatched[c,n], where dispatched rows are
    # gathered on the fly: dispatched[c] = SRC[ROWS[c]] (ROWS==-1 padding
    # reads 0, exactly as the dispatch produced it). The dispatched bucket
    # input is therefore never saved for backward nor materialized here;
    # iteration 23's separate rebuild pass cost more than the recompute it
    # retired, so the gather folds into this wgrad's existing read of x.
    e=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    nmask=n<N
    acc=tl.zeros((R,BN),tl.float32)
    zbase=DZU+e*C*R
    rbase=ROWS+e*C
    for c0 in range(0,C,BC):
        c=c0+tl.arange(0,BC)
        cmask=c<C
        row=tl.load(rbase+c,cmask,other=-1)
        z=tl.load(zbase+c[:,None]*R+r[None,:],cmask[:,None],other=0)
        x=tl.load(SRC+tl.maximum(row,0).to(tl.int64)[:,None]*N+n[None,:],
                  (row>=0)[:,None]&nmask[None,:],other=0)
        acc+=tl.dot(tl.trans(z),x)
    tl.store(DA+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],
             acc.to(tl.bfloat16),nmask[None,:])

def wgrad_da_gather(dzu,source,rows,grad_dtype):
    e,c,r=dzu.shape;n=source.shape[-1]
    da=torch.empty(e,r,n,device=dzu.device,dtype=torch.bfloat16)
    _wgrad_da_gather[(triton.cdiv(n,128),e)](
        dzu,source,rows,da,c,n,r,64,128,num_warps=8,enable_fp_fusion=False)
    # Match adapter_backward: bf16 bmm output, then cast to grad dtype.
    return da.to(grad_dtype)

@triton.jit
def _wgrad_da_gather_dx(DZU,SRC,ROWS,DA,AF,DXB,DX,C,N,R:tl.constexpr,BC:tl.constexpr,BN:tl.constexpr):
    # _wgrad_da_gather plus the up-adapter input gradient on the same dzu
    # stream: dx[c,n] = dx_base[c,n] + bf16(dot(dzu[c,:], a[:,n])). The
    # kernel already owns one n-tile and streams every dzu row-tile for da,
    # so dx_adapt for that tile is one extra dot against a's tile (loaded
    # once per program); the separate bmm(dzu,a) materialization of a full
    # [C,N] dx_adapt and the elementwise dx add rereading it both disappear.
    # dx_adapt is bf16-rounded exactly where the bmm rounds, added in fp32,
    # stored bf16 -- the torch add's rounding. da contract unchanged.
    e=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    nmask=n<N
    acc=tl.zeros((R,BN),tl.float32)
    zbase=DZU+e*C*R
    rbase=ROWS+e*C
    atile=tl.load(AF+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],
                  nmask[None,:],other=0)
    for c0 in range(0,C,BC):
        c=c0+tl.arange(0,BC)
        cmask=c<C
        row=tl.load(rbase+c,cmask,other=-1)
        z=tl.load(zbase+c[:,None]*R+r[None,:],cmask[:,None],other=0)
        x=tl.load(SRC+tl.maximum(row,0).to(tl.int64)[:,None]*N+n[None,:],
                  (row>=0)[:,None]&nmask[None,:],other=0)
        acc+=tl.dot(tl.trans(z),x)
        adapt=tl.dot(z,atile).to(tl.bfloat16).to(tl.float32)
        didx=e.to(tl.int64)*C*N+c[:,None].to(tl.int64)*N+n[None,:]
        base=tl.load(DXB+didx,cmask[:,None]&nmask[None,:],other=0).to(tl.float32)
        tl.store(DX+didx,(base+adapt).to(tl.bfloat16),
                 cmask[:,None]&nmask[None,:])
    tl.store(DA+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],
             acc.to(tl.bfloat16),nmask[None,:])

def wgrad_da_gather_dx(dzu,source,rows,a,dx_base,grad_dtype,dest338=None):
    e,c,r=dzu.shape;n=source.shape[-1]
    if dest338 is not None:
        # [beta338] da epilogue writes/accumulates straight into the FP32
        # .grad slice; return it reshaped so the split node skips it.
        flat,mode=dest338
        da=flat.view(e,r,n)
        dx=torch.empty_like(dx_base)
        _wgrad_da_gather_dx338[(triton.cdiv(n,128),e)](
            dzu,source,rows,da,a,dx_base,dx,c,n,r,64,128,mode=='accum',
            num_warps=8,enable_fp_fusion=False)
        _m=_beta337()
        if _m is not None:_m.BETA337_STATS['da']+=1
        return da,dx
    da=torch.empty(e,r,n,device=dzu.device,dtype=torch.bfloat16)
    dx=torch.empty_like(dx_base)
    _wgrad_da_gather_dx[(triton.cdiv(n,128),e)](
        dzu,source,rows,da,a,dx_base,dx,c,n,r,64,128,
        num_warps=8,enable_fp_fusion=False)
    # Match adapter_backward: bf16 bmm output, then cast to grad dtype.
    return da.to(grad_dtype),dx

@triton.jit
def _wgrad_da_gather_dx338(DZU,SRC,ROWS,DA,AF,DXB,DX,C,N,R:tl.constexpr,BC:tl.constexpr,BN:tl.constexpr,ACC:tl.constexpr):
    # _wgrad_da_gather_dx with the da epilogue optionally accumulating into
    # an FP32 DA (the .grad slice, [beta338]). The BF16 rounding before the
    # widen/add is at the identical point as stock (kernel store to a BF16
    # temp, .to(grad_dtype), split cat widen, AccumulateGrad add), so each
    # micro-batch contributes the same rounded value to the same FP32
    # accumulator in the same order. The dx stream is unchanged.
    e=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    nmask=n<N
    acc=tl.zeros((R,BN),tl.float32)
    zbase=DZU+e*C*R
    rbase=ROWS+e*C
    atile=tl.load(AF+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:],
                  nmask[None,:],other=0)
    for c0 in range(0,C,BC):
        c=c0+tl.arange(0,BC)
        cmask=c<C
        row=tl.load(rbase+c,cmask,other=-1)
        z=tl.load(zbase+c[:,None]*R+r[None,:],cmask[:,None],other=0)
        x=tl.load(SRC+tl.maximum(row,0).to(tl.int64)[:,None]*N+n[None,:],
                  (row>=0)[:,None]&nmask[None,:],other=0)
        acc+=tl.dot(tl.trans(z),x)
        adapt=tl.dot(z,atile).to(tl.bfloat16).to(tl.float32)
        didx=e.to(tl.int64)*C*N+c[:,None].to(tl.int64)*N+n[None,:]
        base=tl.load(DXB+didx,cmask[:,None]&nmask[None,:],other=0).to(tl.float32)
        tl.store(DX+didx,(base+adapt).to(tl.bfloat16),
                 cmask[:,None]&nmask[None,:])
    ptr=DA+e.to(tl.int64)*R*N+r[:,None].to(tl.int64)*N+n[None,:]
    v=acc.to(tl.bfloat16).to(tl.float32)
    if ACC:
        v+=tl.load(ptr,nmask[None,:],other=0)
    tl.store(ptr,v,nmask[None,:])

@triton.jit
def _widen_accum338(SRC,DST,N,BLOCK:tl.constexpr):
    # DST(fp32) += SRC(bf16) in one pass: [beta338] dd accumulate, the
    # qualified beta329 kernel shape. Values identical to stock's
    # .to(grad_dtype) widen + split/cat + AccumulateGrad add.
    i=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    m=i<N
    v=tl.load(SRC+i,m,other=0).to(tl.float32)
    d=tl.load(DST+i,m,other=0)
    tl.store(DST+i,d+v,m)

@triton.jit
def _expand_add_plain(Z,DF,BASE,Y,C,N,R:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    # y = base + bf16(zd @ dn_B^T): the forward down-adapter expand fused
    # with the residual add (the _expand_add_relu pattern minus the
    # activation), so the [C,N] dnadapt intermediate is never materialized
    # or reread by a separate add. Expand output is bf16-rounded exactly
    # where the bmm rounds, added in fp32, stored bf16.
    # [pair375] paired-m grouped raster (see _expand_add_relu_zd_honly).
    e=tl.program_id(2)
    GM=(C+BM-1)//BM;GN=(N+BN-1)//BN
    pid=tl.program_id(0);g375=pid//(2*GN);rem375=pid-g375*2*GN
    gs375=tl.minimum(2,GM-2*g375)
    m=(2*g375+rem375%gs375)*BM+tl.arange(0,BM)
    n=(rem375//gs375)*BN+tl.arange(0,BN)
    r=tl.arange(0,R)
    z=tl.load(Z+e*C*R+m[:,None]*R+r[None,:],m[:,None]<C,other=0)
    d=tl.load(DF+e*N*R+n[None,:]*R+r[:,None],n[None,:]<N,other=0)
    adapter=tl.dot(z,d).to(tl.bfloat16).to(tl.float32)
    idx=e.to(tl.int64)*C*N+m[:,None].to(tl.int64)*N+n[None,:]
    valid=(m[:,None]<C)&(n[None,:]<N)
    base=tl.load(BASE+idx,valid,other=0).to(tl.float32)
    tl.store(Y+idx,(base+adapter).to(tl.bfloat16),valid)

def expand_add_plain(z,d,base):
    e,c,r=z.shape;n=d.shape[1]
    y=torch.empty_like(base)
    _expand_add_plain[(triton.cdiv(c,128)*triton.cdiv(n,128),1,e)](
        z,d,base,y,c,n,r,128,128,num_warps=8,enable_fp_fusion=False)
    return y

def rebuild_dispatched(source,rows,e,c):
    # Bit-exact dispatched tensor: plain copies of source rows, zero padding
    # where rows==-1. Fallback only (CPU / non-fused backward paths).
    flat=source.index_select(0,rows.clamp(min=0).reshape(-1))
    flat=flat.masked_fill((rows.reshape(-1)<0).unsqueeze(1),0)
    return flat.reshape(e,c,source.shape[-1])

@triton.jit
def _round_bf16_inplace(X,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    v=tl.load(X+i,i<N,other=0)
    tl.store(X+i,v.to(tl.bfloat16).to(tl.float32),i<N)

def _db_out(db32,grad_dtype):
    # FP32 grad contract: round the accumulated db32 to BF16 precision in
    # place and return the buffer itself -- values identical to
    # db32.bfloat16().float() with one wide pass instead of two casts.
    if grad_dtype==torch.float32:
        _round_bf16_inplace[(triton.cdiv(db32.numel(),1024),)](
            db32,db32.numel(),1024,enable_fp_fusion=False)
        return db32
    return db32.bfloat16().to(grad_dtype)

def _reduction_buffer(kernel, *shape, device):
    # Ordered kernels replace atomic adds with complete writes. Dense/legacy
    # and unordered controls retain zero initialization for their atomics.
    allocate = torch.empty if getattr(kernel, 'overwrites_output', False) else torch.zeros
    return allocate(*shape, device=device, dtype=torch.float32)

def join_dualadapter_bwd(a,dzd,cd,p,zu,bf,grad_dtype):
    e,c,n=a.shape;r=zu.shape[-1]
    d=torch.empty_like(a)
    dz32=torch.zeros(e,c,r,device=a.device,dtype=torch.float32)
    db32=torch.zeros(e,n,r,device=a.device,dtype=torch.float32)
    _join_dualadapter_bwd[(triton.cdiv(c,128),triton.cdiv(n,128),e)](
        a,dzd,cd,p,zu,bf,d,dz32,db32,c,n,r,128,128,num_warps=8,enable_fp_fusion=False)
    # Match adapter_backward: bf16 bmm output, then cast to grad dtype.
    return d,dz32.bfloat16(),_db_out(db32,grad_dtype)

def join_dualadapter_bwd_h(a,dzd,cd,h,zu,bf,grad_dtype,dest337=None):
    e,c,n=a.shape;r=zu.shape[-1]
    d=torch.empty_like(a)
    dz32=_reduction_buffer(_join_dualadapter_bwd_h,e,c,r,device=a.device)
    if dest337 is not None and dest337[1]=='assign':
        # [beta337] The atomic accumulator IS the .grad slice (zeroed
        # here, rounded in place by _db_out): values identical to the
        # stock temp the split node used to copy from.
        db32=dest337[0].view(e,n,r)
        if not getattr(_join_dualadapter_bwd_h, 'overwrites_output', False): db32.zero_()
    else:
        db32=_reduction_buffer(_join_dualadapter_bwd_h,e,n,r,device=a.device)
    _join_dualadapter_bwd_h[(triton.cdiv(c,128)*triton.cdiv(n,128),1,e)](
        a,dzd,cd,h,zu,bf,d,dz32,db32,c,n,r,128,128,num_warps=8,enable_fp_fusion=False)
    if dest337 is not None:
        flat,mode=dest337
        if mode=='accum':
            # [beta337] Round-and-add into .grad in one pass (stock:
            # _db_out's in-place round, then split-node foreach add).
            _round_add337[(triton.cdiv(db32.numel(),1024),)](
                db32.view(-1),flat,db32.numel(),1024,enable_fp_fusion=False)
            db=flat.view(e,n,r)
        else:
            db=_db_out(db32,grad_dtype)
        _m=_beta337()
        if _m is not None:_m.BETA337_STATS['db']+=1
        # Match adapter_backward: bf16 bmm output, then cast to grad dtype.
        return d,dz32.bfloat16(),db
    # Match adapter_backward: bf16 bmm output, then cast to grad dtype.
    return d,dz32.bfloat16(),_db_out(db32,grad_dtype)

def join_dualadapter_bwd_h400(a,dzd,cd,h,zu,bf,grad_dtype,dest337=None,dc_dest337=None):
    # [dcjoin400] join_dualadapter_bwd_h plus dc: the kernel above
    # atomic-accumulates the dc partials into dc32 on the zdd/h tiles
    # it already streams, deleting the standalone _wgrad_dc_h337
    # launch and its re-read of dzd+h. dc32 handling mirrors the db
    # dest337 handling: assign atomics land in the .grad view zeroed
    # here and are rounded in place; accum atomics land in a temp
    # rounded into .grad by _round_add337; no dest returns the temp
    # rounded by _db_out -- each the value _wgrad_dc_h would return.
    e,c,n=a.shape;r=zu.shape[-1]
    d=torch.empty_like(a)
    dz32=_reduction_buffer(_join_dualadapter_bwd_h400,e,c,r,device=a.device)
    if dest337 is not None and dest337[1]=='assign':
        db32=dest337[0].view(e,n,r)
        if not getattr(_join_dualadapter_bwd_h400, 'overwrites_output', False): db32.zero_()
    else:
        db32=_reduction_buffer(_join_dualadapter_bwd_h400,e,n,r,device=a.device)
    if dc_dest337 is not None and dc_dest337[1]=='assign':
        dc32=dc_dest337[0].view(e,r,n)
        if not getattr(_join_dualadapter_bwd_h400, 'overwrites_output', False): dc32.zero_()
    else:
        dc32=_reduction_buffer(_join_dualadapter_bwd_h400,e,r,n,device=a.device)
    _join_dualadapter_bwd_h400[(triton.cdiv(c,128)*triton.cdiv(n,128),1,e)](
        a,dzd,cd,h,zu,bf,d,dz32,db32,dc32,c,n,r,128,128,num_warps=8,enable_fp_fusion=False)
    if not _DCJOIN400_PRINTED[0]:
        _DCJOIN400_PRINTED[0]=True
        print('[dcjoin400] dc fused into join_dualadapter_bwd_h400',flush=True)
    if dc_dest337 is not None:
        flat,mode=dc_dest337
        if mode=='accum':
            _round_add337[(triton.cdiv(dc32.numel(),1024),)](
                dc32.view(-1),flat,dc32.numel(),1024,enable_fp_fusion=False)
            dc=flat.view(e,r,n)
        else:
            dc=_db_out(dc32,grad_dtype)
        _m=_beta337()
        if _m is not None:_m.BETA337_STATS['dc']+=1
    else:
        dc=_db_out(dc32,grad_dtype)
    if dest337 is not None:
        flat,mode=dest337
        if mode=='accum':
            _round_add337[(triton.cdiv(db32.numel(),1024),)](
                db32.view(-1),flat,db32.numel(),1024,enable_fp_fusion=False)
            db=flat.view(e,n,r)
        else:
            db=_db_out(db32,grad_dtype)
        _m=_beta337()
        if _m is not None:_m.BETA337_STATS['db']+=1
        return d,dz32.bfloat16(),db,dc
    return d,dz32.bfloat16(),_db_out(db32,grad_dtype),dc

def join_upadapter_bwd(a,b,p,zu,bf,grad_dtype):
    e,c,n=a.shape;r=zu.shape[-1]
    d=torch.empty_like(a)
    dz32=torch.zeros(e,c,r,device=a.device,dtype=torch.float32)
    db32=torch.zeros(e,n,r,device=a.device,dtype=torch.float32)
    _join_upadapter_bwd[(triton.cdiv(c,128),triton.cdiv(n,128),e)](
        a,b,p,zu,bf,d,dz32,db32,c,n,r,128,128,num_warps=8,enable_fp_fusion=False)
    # Match adapter_backward: bf16 bmm output, then cast to grad dtype.
    return d,dz32.bfloat16(),_db_out(db32,grad_dtype)

def expand_add_relu(z,b,base):
    e,c,r=z.shape;n=b.shape[1]
    p=torch.empty_like(base);h=torch.empty_like(base)
    _expand_add_relu[(triton.cdiv(c,128),triton.cdiv(n,128),e)](
        z,b,base,p,h,c,n,r,128,128,num_warps=8,enable_fp_fusion=False)
    return p,h

def expand_add_relu_zd(z,b,cd,base):
    e,c,r=z.shape;n=b.shape[1]
    p=torch.empty_like(base);h=torch.empty_like(base)
    zd32=torch.zeros(e,c,r,device=base.device,dtype=torch.float32)
    _expand_add_relu_zd[(triton.cdiv(c,128),triton.cdiv(n,128),e)](
        z,b,cd,base,p,h,zd32,c,n,r,128,128,num_warps=8,enable_fp_fusion=False)
    # Match the replaced bmm: bf16 output rounded once from fp32 accumulation.
    return p,h,zd32.bfloat16()

def expand_add_relu_zd_honly(z,b,cd,base):
    e,c,r=z.shape;n=b.shape[1]
    h=torch.empty_like(base)
    zd32=_reduction_buffer(_expand_add_relu_zd_honly,e,c,r,device=base.device)
    _expand_add_relu_zd_honly[(triton.cdiv(c,128)*triton.cdiv(n,128),1,e)](
        z,b,cd,base,h,zd32,c,n,r,128,128,num_warps=8,enable_fp_fusion=False)
    # Match the replaced bmm: bf16 output rounded once from fp32 accumulation.
    return h,zd32.bfloat16()

def add_relu(a,b):
    p=torch.empty_like(a);h=torch.empty_like(a)
    _add_relu[(triton.cdiv(a.numel(),256),)](a,b,p,h,a.numel(),256,enable_fp_fusion=False)
    return p,h

def join_relu_bwd(a,b,p):
    out=torch.empty_like(a)
    _join_relu_bwd[(triton.cdiv(a.numel(),256),)](a,b,p,out,a.numel(),256,enable_fp_fusion=False)
    return out

def adapter_forward(x,a,b):
    z=torch.bmm(x,a.transpose(1,2))
    return z,torch.bmm(z,b.transpose(1,2))

def adapter_backward(dy,x,z,a,b,grad_dtype=torch.float32):
    dz=torch.bmm(dy,b)
    db=torch.bmm(dy.transpose(1,2),z).to(grad_dtype)
    da=torch.bmm(dz.transpose(1,2),x).to(grad_dtype)
    dx=torch.bmm(dz,a)
    return dx,da,db

def _acquire337(ctx,which,wide_dtype):
    # [beta337] Resolve the .grad destination for wide input `which`
    # (0=up_B/db, 1=dn_A/dc); None leaves the producer on its stock path.
    infos=getattr(ctx,'_b337',None)
    if infos is None or wide_dtype not in (torch.float32, torch.bfloat16):
        return None
    _m=_beta337()
    if _m is None:
        return None
    flat,mode=_m.beta337_acquire(infos[which])
    return (flat,mode) if flat is not None else None

def _acquire338(ctx,which,grad_dtype):
    # [beta338] Narrow twin of _acquire337 (0=up_A/da, 1=dn_B/dd); same
    # registry/acquire protocol in compact_bucket.backend. None leaves
    # the producer on its stock path (split node foreach-handles it).
    infos=getattr(ctx,'_b338',None)
    if infos is None or grad_dtype not in (torch.float32, torch.bfloat16):
        return None
    _m=_beta337()
    if _m is None:
        return None
    flat,mode=_m.beta337_acquire(infos[which])
    return (flat,mode) if flat is not None else None


class FusedBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,up_A,up_B,dn_A,dn_B,backend,counts,step,*masters):
        with torch.autocast('cuda',enabled=False):
            # Wide factors (up_B, dn_A) pass through in their input dtype:
            # every kernel/bmm consumer converts them to the identical BF16
            # values in-kernel (expand/join loads) or at the fallback call
            # site, so no bank/slice cast is materialized for them. Their
            # gradients are returned in the input dtype (wide_grad_dtype),
            # BF16-rounded in the producing kernel exactly where the cast
            # backward's widening rounded before.
            a,d=up_A.bfloat16(),dn_B.bfloat16()
            b,c=up_B,dn_A
            # [factorcache303] When the caller passes BF16 load sources as
            # the wide masters while the grad-carrying wide inputs stay
            # FP32, load b/c from the masters: identical BF16 values to
            # the in-kernel FP32->BF16 conversion, half the load bytes.
            # Gradients still return in the FP32 input dtype below, and
            # the backward already loads the saved masters. Same-dtype
            # masters (every pre-303 caller) leave this path untouched.
            # [beta338] len-6 masters = (up_A, dn_B, up_B, dn_A BF16 load
            # sources, source, rows): narrow a/d also load from the cached
            # casts while their grad carriers stay FP32 master slices.
            if len(masters)==6:
                if masters[0].dtype==torch.bfloat16 and masters[1].dtype==torch.bfloat16:
                    a,d=masters[0],masters[1]
                if masters[2].dtype!=up_B.dtype:
                    b,c=masters[2],masters[3]
            elif masters and masters[0].dtype!=up_B.dtype:
                b,c=masters[0],masters[1]
            upbase=backend.forward(x,counts,'up')
            zu=torch.bmm(x,a.transpose(1,2))
            zd=None
            h_saved=False
            _expand_zd_h=globals().get('expand_add_relu_zd_honly')
            _expand_zd=globals().get('expand_add_relu_zd')
            _expand=globals().get('expand_add_relu')
            if (_expand_zd_h is not None and x.is_cuda and zu.shape[-1]==32
                    and zu.is_contiguous() and b.is_contiguous()
                    and c.is_contiguous()
                    and c.dtype in (torch.bfloat16,torch.float32)
                    and b.dtype in (torch.bfloat16,torch.float32)
                    and upbase.is_contiguous()):
                # Save h in pre's slot; backward rebuilds pre from it.
                h,zd=_expand_zd_h(zu,b,c,upbase)
                pre=h
                h_saved=True
            elif (_expand_zd is not None and x.is_cuda and zu.shape[-1]==32
                    and zu.is_contiguous() and b.is_contiguous()
                    and c.is_contiguous()
                    and c.dtype in (torch.bfloat16,torch.float32)
                    and b.dtype in (torch.bfloat16,torch.float32)
                    and upbase.is_contiguous()):
                pre,h,zd=_expand_zd(zu,b,c,upbase)
            elif (_expand is not None and x.is_cuda and zu.shape[-1]==32
                    and zu.is_contiguous() and b.is_contiguous()
                    and b.dtype in (torch.bfloat16,torch.float32)
                    and upbase.is_contiguous()):
                pre,h=_expand(zu,b,upbase)
            else:
                pre,h=add_relu(upbase,torch.bmm(zu,b.bfloat16().transpose(1,2)))
            del upbase
            dnbase=backend.forward(h,counts,'dn')
            if zd is None:
                zd=torch.bmm(h,c.bfloat16().transpose(1,2))
            _expand_plain=globals().get('expand_add_plain')
            if (_expand_plain is not None and x.is_cuda and zd.shape[-1]==32
                    and zd.is_contiguous() and d.is_contiguous()
                    and dnbase.is_contiguous()):
                y=_expand_plain(zd,d,dnbase)
                del dnbase
            else:
                y=dnbase+torch.bmm(zd,d.transpose(1,2))
        ctx.backend,ctx.counts,ctx.step=backend,counts,step
        ctx.h_saved=h_saved
        # [beta337] Bank coordinates of the wide grad carriers, if they
        # came from the direct split; backward writes db/dc into .grad.
        ctx._b337=None
        if (_BETA337_ON and up_B.dtype in (torch.float32, torch.bfloat16)
                and dn_A.dtype==up_B.dtype):
            _m337=_beta337()
            if _m337 is not None:
                _ib337=_m337.beta337_info(up_B)
                _ic337=_m337.beta337_info(dn_A)
                if _ib337 is not None and _ic337 is not None:
                    ctx._b337=(_ib337,_ic337)
        # [beta338] Same stash for the narrow grad carriers (da/dd).
        ctx._b338=None
        if (_BETA338_ON and up_A.dtype in (torch.float32, torch.bfloat16)
                and dn_B.dtype==up_A.dtype):
            _m338=_beta337()
            if _m338 is not None:
                _ia338=_m338.beta337_info(up_A)
                _id338=_m338.beta337_info(dn_B)
                if _ia338 is not None and _id338 is not None:
                    ctx._b338=(_ia338,_id338)
        ctx.adapter_grad_dtype=up_A.dtype
        ctx.wide_grad_dtype=up_B.dtype
        # Normally h is not saved: relu2(pre) rebuilds it bit-exactly for
        # its only backward consumer (down-adapter wgrad dc). On the
        # h_saved path the converse holds: h occupies pre's slot and the
        # backward rebuilds pre as bf16(sqrt(h)); retained bytes identical.
        # When the caller passes the FP32 master slices for the two wide
        # factors (up_B, dn_A), save those persistent-parameter views instead
        # of the BF16 cast banks: zero marginal retained bytes, and the
        # backward join converts them to the identical BF16 values in-kernel
        # (fallbacks re-cast). The narrow a/d casts stay saved (small).
        # With two extra masters (dispatch source + bucket rows), the
        # dispatched x itself is not saved: its only backward consumer is
        # the up-adapter wgrad da, which gathers x's rows from the source
        # inside wgrad_da_gather (fallbacks rebuild x exactly). The source
        # is one [T,2048] tensor shared by all buckets of the layer and
        # already live in the layer graph; rows are already retained by
        # the dispatch/combine plan. Frees one [E,C,2048] bf16 tensor per
        # retained layer at zero extra passes over x-sized data.
        if masters:
            if len(masters) not in (2,4,6):raise ValueError('masters must be (up_B, dn_A[, source, rows]) or [beta338] (up_A, dn_B, up_B, dn_A, source, rows)')
            ctx.n_masters=len(masters)
            if len(masters)==6:
                # [beta338] Saved 9-tuple identical in shape to the len-4
                # rebuild_x branch: b/c slots hold the wide BF16 masters.
                ctx.rebuild_x=True
                ctx.save_for_backward(zu,pre,zd,a,masters[2],masters[3],d,masters[4],masters[5])
            elif len(masters)==4:
                ctx.rebuild_x=True
                ctx.save_for_backward(zu,pre,zd,a,masters[0],masters[1],d,masters[2],masters[3])
            else:
                ctx.rebuild_x=False
                ctx.save_for_backward(x,zu,pre,zd,a,masters[0],masters[1],d)
        else:
            ctx.n_masters=0
            ctx.rebuild_x=False
            ctx.save_for_backward(x,zu,pre,zd,a,b,c,d)
        return y
    @staticmethod
    def backward(ctx,dy):
        # Older subclasses still save h as the 4th tensor; accept both arities
        # (a saved h is only used by the non-fused dc fallback below).
        _saved=ctx.saved_tensors
        if getattr(ctx,'rebuild_x',False):
            zu,pre,zd,a,b,c,d,source,rows=_saved;x=None;h=None
        elif len(_saved)==9:
            x,zu,pre,h,zd,a,b,c,d=_saved;source=None;rows=None
        else:
            x,zu,pre,zd,a,b,c,d=_saved;h=None;source=None;rows=None
        def _x():
            nonlocal x
            if x is None:
                x=rebuild_dispatched(source,rows,zu.shape[0],zu.shape[1])
            return x
        def _da(dzu):
            _gather=globals().get('wgrad_da_gather')
            if (x is None and _gather is not None and zu.is_cuda
                    and dzu.shape[-1]==32 and dzu.is_contiguous()
                    and source.is_contiguous() and rows.is_contiguous()):
                return _gather(dzu,source,rows,grad_dtype)
            return torch.bmm(dzu.transpose(1,2),_x()).to(grad_dtype)
        backend,counts,step=ctx.backend,ctx.counts,ctx.step
        # BF16 factor views have disjoint expert gradients. Their shared cast
        # converts the assembled bank to FP32 once, after SplitBackward.
        # Older subclasses keep their original FP32-master gradient contract.
        # Wide factors (up_B/dn_A: db/dc) follow their own
        # input dtype: FP32 masters get the BF16-rounded kernel output
        # widened per slice -- per-element identical to the old
        # assemble-BF16-then-widen cast backward.
        grad_dtype=getattr(ctx,'adapter_grad_dtype',torch.float32)
        wide_dtype=getattr(ctx,'wide_grad_dtype',grad_dtype)
        # When set, the saved `pre` tensor actually holds h = bf16(relu2(pre)).
        h_saved=getattr(ctx,'h_saved',False)
        dy=dy.bfloat16().contiguous()
        with torch.autocast('cuda',enabled=False):
            # Down-adapter backward partials (same bmms as adapter_backward);
            # its expand dx=bmm(dzd,c) is fused into the join when eligible.
            dzd=torch.bmm(dy,d)
            # [beta338] dd producer-direct: widen the BF16 bmm output
            # straight into the dn_B .grad slice (assign = cast copy,
            # accum = one widen-accumulate pass) and return the dest view;
            # the split node skips storage-identical slices. Values are
            # the stock BF16 bmm result widened, added in mb order.
            _dd338=_acquire338(ctx,1,grad_dtype)
            if _dd338 is not None:
                _dd_bf16=torch.bmm(dy.transpose(1,2),zd)
                _flat338,_mode338=_dd338
                dd=_flat338.view_as(_dd_bf16)
                if _mode338=='accum':
                    _src338=_dd_bf16 if _dd_bf16.is_contiguous() else _dd_bf16.contiguous()
                    _widen_accum338[(triton.cdiv(_src338.numel(),1024),)](
                        _src338.view(-1),_flat338,_src338.numel(),1024,
                        enable_fp_fusion=False)
                else:
                    dd.copy_(_dd_bf16)
                del _dd_bf16
                _m338=_beta337()
                if _m338 is not None:_m338.BETA337_STATS['dd']+=1
            else:
                dd=torch.bmm(dy.transpose(1,2),zd).to(grad_dtype)
            _dc=globals().get('wgrad_dc_relu2')
            _dc_h=globals().get('wgrad_dc_h')
            _dc_defer400=None
            if (h_saved and _dc_h is not None and zu.is_cuda and dzd.shape[-1]==32
                    and dzd.is_contiguous() and pre.is_contiguous()):
                if _DCJOIN400_ON:
                    # [dcjoin400] Defer dc into the join kernel below
                    # (it streams the same dzd/pre-as-h tiles); the
                    # destination acquire stays here, once per
                    # backward, exactly as the _dc_h call did it.
                    _dc_defer400=(_acquire337(ctx,1,wide_dtype),)
                    dc=None
                else:
                    dc=_dc_h(dzd,pre,wide_dtype,_acquire337(ctx,1,wide_dtype))
            elif (not h_saved and _dc is not None and zu.is_cuda and dzd.shape[-1]==32
                    and dzd.is_contiguous() and pre.is_contiguous()):
                dc=_dc(dzd,pre,wide_dtype)
            elif h_saved:
                dc=torch.bmm(dzd.transpose(1,2),pre).to(wide_dtype)
            elif h is not None:
                dc=torch.bmm(dzd.transpose(1,2),h).to(wide_dtype)
            else:
                dc=torch.bmm(dzd.transpose(1,2),torch.relu(pre)**2).to(wide_dtype)
            dh_base=backend.backward(dy,counts,'dn',step)
            _fused_dx=False
            _dual_bwd=globals().get('join_dualadapter_bwd_h' if h_saved else 'join_dualadapter_bwd')
            if (_dual_bwd is not None and zu.is_cuda and zu.shape[-1]==32
                    and dzd.shape[-1]==32
                    and dh_base.is_contiguous() and dzd.is_contiguous()
                    and c.is_contiguous()
                    and pre.is_contiguous() and zu.is_contiguous()
                    and b.is_contiguous()):
                if h_saved and _dc_defer400 is not None:
                    # [dcjoin400] Fused join+dc; dc rides the same tiles.
                    dpre,dzu,db,dc=join_dualadapter_bwd_h400(
                        dh_base,dzd,c,pre,zu,b,wide_dtype,
                        _acquire337(ctx,0,wide_dtype),_dc_defer400[0])
                    _dc_defer400=None
                elif h_saved:
                    dpre,dzu,db=_dual_bwd(dh_base,dzd,c,pre,zu,b,wide_dtype,
                                          _acquire337(ctx,0,wide_dtype))
                else:
                    dpre,dzu,db=_dual_bwd(dh_base,dzd,c,pre,zu,b,wide_dtype)
                del dh_base,dzd
                _gather_dx=globals().get('wgrad_da_gather_dx')
                if (_gather_dx is not None and x is None and zu.is_cuda
                        and dzu.shape[-1]==32 and dzu.is_contiguous()
                        and source.is_contiguous() and rows.is_contiguous()
                        and a.is_contiguous() and a.dtype==torch.bfloat16):
                    # Defer da: the gather kernel also produces the final
                    # dx once dx_base exists (shared tail below).
                    _fused_dx=True
                else:
                    da=_da(dzu)
                    dx_adapt=torch.bmm(dzu,a)
            else:
                # Fallbacks consume BF16 factors; re-cast the saved FP32
                # masters here (a no-op when BF16 casts were saved instead).
                if _dc_defer400 is not None:
                    # [dcjoin400] Join not eligible: run the stock dc
                    # kernel while pre still holds h and dzd is live.
                    dc=_dc_h(dzd,pre,wide_dtype,_dc_defer400[0])
                    _dc_defer400=None
                if h_saved:
                    pre=pre.float().sqrt().bfloat16()
                dh_adapt=torch.bmm(dzd,c.bfloat16())
                del dzd
                _fused_bwd=globals().get('join_upadapter_bwd')
                if (_fused_bwd is not None and zu.is_cuda and zu.shape[-1]==32
                        and dh_base.is_contiguous() and dh_adapt.is_contiguous()
                        and pre.is_contiguous() and zu.is_contiguous()
                        and b.is_contiguous()):
                    dpre,dzu,db=_fused_bwd(dh_base,dh_adapt,pre,zu,b.bfloat16(),wide_dtype)
                    del dh_base,dh_adapt
                    da=_da(dzu)
                    dx_adapt=torch.bmm(dzu,a)
                else:
                    dpre=join_relu_bwd(dh_base,dh_adapt,pre)
                    del dh_base,dh_adapt
                    dx_adapt,da,db=adapter_backward(dpre,_x(),zu,a,b.bfloat16(),grad_dtype)
                    db=db.to(wide_dtype)
            dx_base=backend.backward(dpre,counts,'up',step)
            if _fused_dx:
                if (dx_base.is_contiguous() and dx_base.dtype==torch.bfloat16
                        and dx_base.shape[:2]==dzu.shape[:2]
                        and dx_base.shape[-1]==source.shape[-1]):
                    da,dx=_gather_dx(dzu,source,rows,a,dx_base,grad_dtype,
                                     _acquire338(ctx,0,grad_dtype))
                else:
                    da=_da(dzu)
                    dx=dx_base+torch.bmm(dzu,a)
            else:
                dx=dx_base+dx_adapt
        # Master inputs are value sources only; their gradients flow through
        # the BF16 factor inputs above.
        return dx,da,db,dc,dd,None,None,None,*((None,)*getattr(ctx,'n_masters',0))


def install_fused_block(layer):
    """Explicit perinstance experiment patch; returns previous forward."""
    from .layer import plan_routes,Dispatch,Combine
    previous=layer.forward
    def forward(self,x,chosen,weights,step=0,plan=None):
        if x.dtype!=torch.bfloat16 or not x.is_cuda:raise ValueError('CUDA BF16 inputs required')
        plan=plan or plan_routes(chosen,self.expert_count)
        if self.training and self.require_all_active and min(plan.counts)==0:raise ValueError('inactive experts change packed optimizer semantics')
        self.last_counts=plan.counts
        packed=Dispatch.apply(x,plan)
        y=FusedBlock.apply(packed,self.up_A,self.up_B,self.dn_A,self.dn_B,self.backend,plan.counts,step)
        return Combine.apply(y,weights,plan)
    layer.forward=types.MethodType(forward,layer)
    return previous
