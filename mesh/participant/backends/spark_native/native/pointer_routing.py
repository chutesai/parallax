"""Pointer-selected bucket routing avoids full activation/gradient cat copies."""
import types
import torch
import triton
import triton.language as tl
from .bucketed import plan_buckets,BucketBackend
from .fused import FusedBlock
from . import routing_kernels
@triton.jit
def _pick(PTRS,gid):
    p=tl.full((),0,tl.int64)
    for g in tl.static_range(len(PTRS)):
        p=tl.where(gid==g,PTRS[g].to(tl.int64),p)
    return tl.multiple_of(p,16).to(tl.pointer_type(tl.bfloat16))

def _ptab(tensors):
    # Device pointer table: one int64 base address per bucket tensor
    # (data_ptr includes any storage offset). Replaces the per-program
    # len(PTRS)-way select chain in _pick (96 int64 selects per slot at
    # group_size=1) with a single scalar load.
    return torch.tensor([t.data_ptr() for t in tensors],dtype=torch.int64,device=tensors[0].device)

@triton.jit
def _pick_tab(TAB,gid):
    return tl.multiple_of(tl.load(TAB+gid),16).to(tl.pointer_type(tl.bfloat16))

@triton.jit
def _reduce_ptrs(PTAB,INDEX,ORDER,CHOSEN,OFFSETS,W,OUT,D:tl.constexpr,K:tl.constexpr,G:tl.constexpr,WEIGHTED:tl.constexpr,B:tl.constexpr):
    token=tl.program_id(0);d=tl.program_id(1)*B+tl.arange(0,B)
    acc=tl.full((B,),0,tl.float32)
    base=token*K
    for k in range(K):
        slot=tl.load(ORDER+base+k)
        assignment=base+slot
        gid=tl.load(CHOSEN+assignment)//G
        row=tl.load(INDEX+assignment)-tl.load(OFFSETS+gid)
        ptr=_pick_tab(PTAB,gid)
        val=tl.load(ptr+row*D+d,d<D,other=0).to(tl.float32)
        if WEIGHTED:val=val*tl.load(W+assignment)
        acc=acc+val
    tl.store(OUT+token*D+d,acc,d<D)

@triton.jit
def _combine_bwd_ptrs(PTAB,DYPTAB,DOUT,W,INDEX,CHOSEN,OFFSETS,DW,D:tl.constexpr,K:tl.constexpr,G:tl.constexpr,B:tl.constexpr):
    assignment=tl.program_id(0);token=assignment//K
    gid=tl.load(CHOSEN+assignment)//G
    row=tl.load(INDEX+assignment)-tl.load(OFFSETS+gid)
    ptr=_pick_tab(PTAB,gid);dyptr=_pick_tab(DYPTAB,gid)
    d=tl.arange(0,B)
    grad=tl.load(DOUT+token*D+d,d<D,other=0).to(tl.float32)
    val=tl.load(ptr+row*D+d,d<D,other=0).to(tl.float32)
    w=tl.load(W+assignment)
    tl.store(dyptr+row*D+d,grad*w,d<D)
    tl.store(DW+assignment,tl.sum(grad*val,axis=0))

class PointerDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,plan):
        ctx.plan=plan;ctx.d=x.shape[-1]
        full=routing_kernels.dispatch(x,plan.rows)
        return tuple(full[start:stop].reshape(end-first,cap,x.shape[-1]) for first,end,cap,start,stop in plan.groups)
    @staticmethod
    def backward(ctx,*grads):
        p=ctx.plan;d=ctx.d
        if any(g is None for g in grads):raise ValueError('missing bucket gradient')
        grads=tuple(g.contiguous() for g in grads)
        dx=torch.empty((p.indices.shape[0],d),dtype=torch.bfloat16,device=p.indices.device)
        _reduce_ptrs[(p.indices.shape[0],triton.cdiv(d,1024))](_ptab(grads),p.indices,p.slot_order,p.chosen,p.offsets,p.indices,dx,d,p.indices.shape[1],p.group_size,False,1024,enable_fp_fusion=False,num_warps=8)
        return dx,None

class PointerCombine(torch.autograd.Function):
    _termbf172_logged=False
    @staticmethod
    def forward(ctx,weights,plan,*ys):
        if not weights.is_contiguous() or any(not y.is_contiguous() for y in ys):
            raise ValueError('PointerCombine requires normalized contiguous banks/weights')
        ctx.plan=plan;ctx.save_for_backward(weights,*ys)
        d=ys[0].shape[-1]
        # [termbf172] Terminal-BF16 store: the live consumer
        # (census-runner-v2 SparkMoE._join_output) feeds this output only
        # through an immediate .bfloat16() cast into latent_up, so when the
        # banks are BF16 and the routing weights FP32 (the live signature)
        # the FP32 accumulator's final RNE rounding folds into the
        # _reduce_ptrs store itself. Values are bit-identical to the old
        # FP32 store + cast (both are cvt.rn.bf16.f32 of the same FP32
        # accumulator; accumulation order/dtype unchanged), and backward is
        # unchanged: _combine_bwd_ptrs already widens dout in-kernel, and
        # the old dout was exactly the widening of this BF16 grad. Any
        # other dtype signature keeps the legacy FP32 output verbatim.
        termbf172 = ys[0].dtype==torch.bfloat16 and weights.dtype==torch.float32
        out=torch.empty((plan.indices.shape[0],d),dtype=torch.bfloat16 if termbf172 else torch.float32,device=weights.device)
        if termbf172 and not PointerCombine._termbf172_logged:
            PointerCombine._termbf172_logged=True
            print('[termbf172] combine terminal bf16 store engaged',flush=True)
        _reduce_ptrs[(plan.indices.shape[0],triton.cdiv(d,1024))](_ptab(ys),plan.indices,plan.slot_order,plan.chosen,plan.offsets,weights,out,d,plan.indices.shape[1],plan.group_size,True,1024,enable_fp_fusion=False,num_warps=8)
        return out
    @staticmethod
    def backward(ctx,dout):
        weights,*ys=ctx.saved_tensors;p=ctx.plan;d=ys[0].shape[-1]
        dy=tuple(torch.zeros_like(y) for y in ys);dw=torch.empty_like(weights)
        _combine_bwd_ptrs[(p.indices.numel(),)](_ptab(tuple(ys)),_ptab(dy),dout.contiguous(),weights,p.indices,p.chosen,p.offsets,dw,d,p.indices.shape[1],p.group_size,triton.next_power_of_2(d),enable_fp_fusion=False)
        return dw,None,*dy


def install_pointer_bucketed(layer,group_size=8):
    if group_size<1 or group_size>layer.expert_count:raise ValueError('invalid group size')
    if not hasattr(layer.backend,'native_transpose_banks'):raise ValueError('native dgrad bank required')
    buckets=[BucketBackend(layer.backend,i,min(i+group_size,layer.expert_count)) for i in range(0,layer.expert_count,group_size)]
    previous=layer.forward
    def forward(self,x,chosen,weights,step=0,plan=None):
        if plan is not None:raise ValueError('external plan unsupported')
        if not x.is_cuda or x.dtype!=torch.bfloat16 or weights.dtype!=torch.float32:raise ValueError('CUDA BF16 inputs and FP32 router weights required')
        # Quantile routing returns topk(k+1).indices[:, :k], a strided
        # view. Pointer kernels flatten addresses, so normalize both inputs
        # before planning/saving them. The weight copy remains differentiable.
        chosen=chosen.contiguous();weights=weights.contiguous()
        plan=plan_buckets(chosen,self.expert_count,group_size)
        if self.training and self.require_all_active and min(plan.counts)==0:raise ValueError('inactive expert optimizer semantics')
        plan.group_size=group_size;plan.chosen=chosen
        plan.offsets=torch.tensor([start for _,_,_,start,_ in plan.groups],device=x.device,dtype=torch.int64)
        self.last_counts=plan.counts;self.last_bucket_rows=plan.rows.numel()
        xgroups=PointerDispatch.apply(x,plan)
        if isinstance(xgroups,torch.Tensor):xgroups=(xgroups,)
        factors=[torch.split(getattr(self,n),group_size,dim=0) for n in ('up_A','up_B','dn_A','dn_B')]
        outputs=[]
        for g,(first,end,cap,start,stop) in enumerate(plan.groups):
            outputs.append(FusedBlock.apply(xgroups[g],*[p[g] for p in factors],buckets[g],plan.counts[first:end],step))
        return PointerCombine.apply(weights,plan,*outputs)
    layer.forward=types.MethodType(forward,layer)
    return previous
