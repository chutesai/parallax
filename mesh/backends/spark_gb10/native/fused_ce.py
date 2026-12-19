"""FP32 cross entropy directly from BF16 logits, without FP32 logits bank."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(X, PM, PS, V:tl.constexpr, SX:tl.constexpr, TILES:tl.constexpr, B:tl.constexpr):
    row=tl.program_id(0);tile=tl.program_id(1)
    col=tile*B+tl.arange(0,B)
    z=tl.load(X+row*SX+col,col<V,other=-float('inf')).to(tl.float32)
    m=tl.max(z,0);s=tl.sum(tl.exp(z-m),0)
    tl.store(PM+row*TILES+tile,m);tl.store(PS+row*TILES+tile,s)


@triton.jit
def _finish(X,Y,PM,PS,STATS,LOSS,V:tl.constexpr,SX:tl.constexpr,TILES:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);tile=tl.arange(0,B)
    m=tl.load(PM+row*TILES+tile,tile<TILES,other=-float('inf'))
    s=tl.load(PS+row*TILES+tile,tile<TILES,other=0.)
    maximum=tl.max(m,0);denom=tl.sum(s*tl.exp(m-maximum),0);log_denom=tl.log(denom)
    target=tl.load(Y+row)
    valid=(target>=0)&(target<V)
    target_logit=tl.load(X+row*SX+target,valid,other=0.).to(tl.float32)
    # Keep max and log(sum) separate to avoid cancellation with extreme logits.
    loss=log_denom-(target_logit-maximum)
    tl.store(LOSS+row,tl.where(valid,loss,0.))
    tl.store(STATS+row*2,maximum);tl.store(STATS+row*2+1,log_denom)


@triton.jit
def _backward(X,Y,STATS,SCALE,DX,V:tl.constexpr,SX:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);col=tl.program_id(1)*B+tl.arange(0,B)
    z=tl.load(X+row*SX+col,col<V,other=0.).to(tl.float32)
    m=tl.load(STATS+row*2);ld=tl.load(STATS+row*2+1)
    target=tl.load(Y+row);scale=tl.load(SCALE).to(tl.float32)
    prob=tl.exp((z-m)-ld)
    dx=prob*scale-tl.where(col==target,scale,0.)
    dx=tl.where((target>=0)&(target<V),dx,0.)
    tl.store(DX+row*V+col,dx,col<V)


class _CrossEntropySum(torch.autograd.Function):
    @staticmethod
    def forward(ctx,logits,targets):
        rows,vocab=logits.shape;block=2048;tiles=triton.cdiv(vocab,block)
        pm=torch.empty((rows,tiles),device=logits.device,dtype=torch.float32)
        ps=torch.empty_like(pm);stats=torch.empty((rows,2),device=logits.device,dtype=torch.float32)
        loss=torch.empty((rows,),device=logits.device,dtype=torch.float32)
        _partial[(rows,tiles)](logits,pm,ps,vocab,logits.stride(0),tiles,block)
        _finish[(rows,)](logits,targets,pm,ps,stats,loss,vocab,logits.stride(0),tiles,triton.next_power_of_2(tiles))
        ctx.save_for_backward(logits,targets,stats)
        return loss.sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,grad_loss):
        logits,targets,stats=ctx.saved_tensors;rows,vocab=logits.shape
        dx=torch.empty(logits.shape,device=logits.device,dtype=logits.dtype)
        _backward[(rows,triton.cdiv(vocab,2048))](logits,targets,stats,grad_loss,dx,vocab,logits.stride(0),2048)
        return dx,None


def cross_entropy_sum(logits,targets):
    """FP32 CE sum, BF16/FP32 input gradient; CUDA only, no label smoothing.

    Targets must already be valid vocabulary indices or -100 (ignored), as in
    the generated learner targets. Invalid labels are not bounds-checked here.
    Arbitrary row stride supported; final dimension must be contiguous.
    """
    if logits.ndim!=2 or logits.dtype not in (torch.bfloat16,torch.float32) or not logits.is_cuda:
        raise ValueError('Expected rank-two CUDA BF16/FP32 logits')
    if targets.shape!=(logits.shape[0],) or targets.dtype!=torch.int64 or targets.device!=logits.device:
        raise ValueError('Expected int64 CUDA targets, one per row')
    if logits.stride(1)!=1 or not targets.is_contiguous():raise ValueError('Contiguous vocabulary dimension and targets required')
    if logits.shape[0]==0 or logits.shape[1]==0:raise ValueError('Nonempty logits required')
    return _CrossEntropySum.apply(logits,targets)
