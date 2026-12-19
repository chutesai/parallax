"""Rank16 BF16 expansion and exact-rounding base join, optional ReLU² VJP."""
import torch
import triton
import triton.language as tl


@triton.jit
def _expand_join(Z,W,BASE,PRE,OUT,C:tl.constexpr,N:tl.constexpr,
                 TRANSPOSED:tl.constexpr,RELU_BWD:tl.constexpr,
                 BM:tl.constexpr,BN:tl.constexpr):
    e=tl.program_id(2)
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    r=tl.arange(0,16)
    z=tl.load(Z+e*C*16+m[:,None]*16+r[None,:],m[:,None]<C,other=0)
    if TRANSPOSED:
        weight=tl.load(W+e*N*16+n[None,:]*16+r[:,None],n[None,:]<N,other=0)
    else:
        weight=tl.load(W+e*16*N+r[:,None]*N+n[None,:],n[None,:]<N,other=0)
    contribution=tl.dot(z,weight).to(tl.bfloat16).to(tl.float32)
    idx=e*C*N+m[:,None]*N+n[None,:]
    valid=(m[:,None]<C)&(n[None,:]<N)
    base=tl.load(BASE+idx,valid,other=0).to(tl.float32)
    joined=(base+contribution).to(tl.bfloat16).to(tl.float32)
    if RELU_BWD:
        pre=tl.load(PRE+idx,valid,other=0).to(tl.float32)
        joined=tl.where(pre<=0,0.,joined*(2.*pre))
    tl.store(OUT+idx,joined,valid)


def expand_join(z,weight,base,*,transposed=True,pre=None,bm=16,bn=128):
    if not all(t.is_cuda and t.dtype==torch.bfloat16 and t.is_contiguous() for t in (z,weight,base)):
        raise ValueError('Contiguous CUDA BF16 inputs required')
    if z.ndim!=3 or z.shape[-1]!=16 or weight.ndim!=3 or base.ndim!=3:
        raise ValueError('Batched rank16 operands required')
    e,c,_=z.shape;n=base.shape[-1]
    if base.shape!=(e,c,n) or weight.shape!=((e,n,16) if transposed else (e,16,n)):
        raise ValueError('Expert/capacity/weight dimensions do not match')
    if pre is not None and (pre.shape!=base.shape or pre.dtype!=torch.bfloat16 or not pre.is_contiguous() or pre.device!=base.device):
        raise ValueError('Contiguous BF16 preactivation matching base required')
    out=torch.empty_like(base)
    _expand_join[(triton.cdiv(c,bm),triton.cdiv(n,bn),e)](z,weight,base,pre if pre is not None else base,out,c,n,transposed,pre is not None,bm,bn,num_warps=4,enable_fp_fusion=False)
    return out
