"""Opt-in contiguous expert capacity buckets, preserving logical expert IDs."""
from dataclasses import dataclass
import types
import torch
from .dense_batched import dense_dgrad_native_batched
from .fused import FusedBlock
from .layer import Dispatch,Combine

@dataclass
class BucketPlan:
    counts:tuple
    indices:torch.Tensor
    rows:torch.Tensor
    slot_order:torch.Tensor
    groups:tuple

def plan_buckets(chosen,experts,group_size,alignment=16):
    if chosen.ndim!=2 or chosen.dtype!=torch.int64 or not chosen.numel():raise ValueError('int64 nonempty routes required')
    flat=chosen.reshape(-1)
    cd=torch.bincount(flat,minlength=experts)
    counts=tuple(cd.cpu().tolist())
    if len(counts)!=experts:raise ValueError('invalid expert IDs')
    groups=[];offsets=[];total=0
    for first in range(0,experts,group_size):
        end=min(first+group_size,experts)
        cap=((max(counts[first:end])+alignment-1)//alignment)*alignment
        # Empty buckets retain one aligned row block; normal training rejects
        # inactive experts before execution anyway.
        cap=max(cap,alignment)
        start=total
        for _ in range(first,end):offsets.append(total);total+=cap
        groups.append((first,end,cap,start,total))
    offsets=torch.tensor(offsets,dtype=torch.int64,device=chosen.device)
    order=flat.argsort(stable=True);ids=flat[order]
    local_rows=torch.arange(flat.numel(),device=flat.device)-(cd.cumsum(0)-cd)[ids]
    dst=offsets[ids]+local_rows
    indices=torch.empty_like(flat);indices.scatter_(0,order,dst)
    rows=torch.full((total,),-1,dtype=torch.int64,device=flat.device)
    rows.scatter_(0,dst,order//chosen.shape[1])
    return BucketPlan(counts,indices.reshape_as(chosen),rows,chosen.argsort(dim=-1,stable=True),tuple(groups))

class BucketBackend:
    def __init__(self,parent,first,end):
        self.first_expert_id=parent.first_expert_id+first
        self.dims=parent.dims;self.alphas=parent.alphas
        self.projections={}
        self.weights={}
        for which in ('up','dn'):
            p=parent.projections[which]
            self.projections[which]=type(p)(p.A[first:end],p.E[first:end],p.output_dim,p.input_dim,p.alpha)
            self.weights[which]=parent.native_transpose_banks[which][first:end]
    def forward(self,x,counts,which):return self.projections[which](x)
    def backward(self,dy,counts,which,step):
        seed=(0x13579BDF+step*1000003+self.first_expert_id*1009+(which=='dn')*17)&0xffffffff
        return dense_dgrad_native_batched(dy,self.weights[which],self.dims[which][1],self.alphas[which],seed)


def install_bucketed(layer,group_size=16):
    if group_size<1 or group_size>layer.expert_count:raise ValueError('invalid group size')
    if not hasattr(layer.backend,'native_transpose_banks'):raise ValueError('qualified native dgrad backend required')
    buckets=[BucketBackend(layer.backend,i,min(i+group_size,layer.expert_count)) for i in range(0,layer.expert_count,group_size)]
    previous=layer.forward
    def forward(self,x,chosen,weights,step=0,plan=None):
        if plan is not None:raise ValueError('bucketed path constructs its own bucket plan')
        if x.dtype!=torch.bfloat16 or not x.is_cuda:raise ValueError('CUDA BF16 input required')
        plan=plan_buckets(chosen,self.expert_count,group_size)
        if self.training and self.require_all_active and min(plan.counts)==0:raise ValueError('inactive expert optimizer semantics')
        self.last_counts=plan.counts
        self.last_bucket_rows=plan.rows.numel()
        xp=Dispatch.apply(x,plan)
        # SplitBackward concatenates gradients once; repeated slice views
        # would allocate and add a full master-bank gradient per bucket.
        factors=[torch.split(getattr(self,n),group_size,dim=0) for n in ('up_A','up_B','dn_A','dn_B')]
        xgroups=torch.split(xp,[stop-start for _,_,_,start,stop in plan.groups],dim=0)
        outputs=[]
        for g,(first,end,cap,start,stop) in enumerate(plan.groups):
            xx=xgroups[g].reshape(end-first,cap,self.din)
            yy=FusedBlock.apply(xx,*[p[g] for p in factors],buckets[g],plan.counts[first:end],step)
            outputs.append(yy.reshape(-1,self.din))
        return Combine.apply(torch.cat(outputs,dim=0),weights,plan)
    layer.forward=types.MethodType(forward,layer)
    return previous
