"""Differentiable chunked GDN2 recurrence, isolated Apple experiment.

Inputs [T,H,D] are already normalized/scaled q,k and evaluated gates.
All recurrence algebra is FP32; output projection/norm/short-conv are external.
"""
import mlx.core as mx


def _chunk(q,k,v,decay,erase,write,state):
    # H,C,D layout for batched matrix products.
    q,k,v,d,e,w=[mx.transpose(z.astype(mx.float32),(1,0,2)) for z in (q,k,v,decay,erase,write)]
    n=q.shape[1]
    i=mx.arange(n)[:,None];j=mx.arange(n)[None,:]
    strict=i>j;causal=i>=j
    # P[t,j,d] = product(decay[a,d], j < a <= t).
    # Products rather than cumulative-log division remain defined at zero decay.
    pair=mx.cumprod(mx.where(strict[None,:,:,None],d[:,:,None,:],1.),axis=1)
    prefix=mx.cumprod(d,axis=1)
    ek=e*k
    lower=mx.sum(ek[:,:,None,:]*pair*k[:,None,:,:],axis=-1)
    lower=mx.where(strict[None,:,:],lower,0.)
    rhs=w*v-(ek*prefix)@state
    # Exact finite Neumann series for a strictly lower-triangular matrix.
    # Doubling needs ceil(log2 C) batched matmuls, no scalar token scan.
    power=-lower
    stride=1
    innovation=rhs
    while stride<n:
        innovation=innovation+power@innovation
        stride*=2
        if stride<n:power=power@power
    qk=mx.sum(q[:,:,None,:]*pair*k[:,None,:,:],axis=-1)
    qk=mx.where(causal[None,:,:],qk,0.)
    out=(q*prefix)@state+qk@innovation
    end=prefix[:,-1,:,None]*state+mx.swapaxes(k*pair[:,-1,:,:],-1,-2)@innovation
    return mx.transpose(out,(1,0,2)),end


_compiled_chunk=mx.compile(_chunk)

def gdn2_scan(q,k,v,decay,erase,write,initial_state=None,*,chunk_size=16,return_state=False,checkpoint_chunks=True,compile_chunks=False):
    """Exact channel-decay delta recurrence using finite chunk triangular solves.

    q/k/v/gates: [T,H,D], initial_state: FP32 [H,D,D]. q includes 1/sqrt(D).
    Gates must already be evaluated. Zero decay is supported without logarithms.
    Checkpointing recomputes each chunk in backward to bound saved intermediates.
    """
    if q.ndim!=3 or any(z.shape!=q.shape for z in (k,v,decay,erase,write)):
        raise ValueError('Expected matching [T,H,D] tensors')
    if chunk_size<1:raise ValueError('chunk_size must be positive')
    t,h,d=q.shape
    state=mx.zeros((h,d,d),dtype=mx.float32) if initial_state is None else initial_state.astype(mx.float32)
    if state.shape!=(h,d,d):raise ValueError('initial_state must be [H,D,D]')
    if t==0:
        out=mx.zeros((0,h,d),dtype=mx.float32)
        return (out,state) if return_state else out
    core=_compiled_chunk if compile_chunks else _chunk
    fn=mx.checkpoint(core) if checkpoint_chunks else core
    outputs=[]
    for begin in range(0,t,chunk_size):
        end=min(begin+chunk_size,t)
        out,state=fn(*(z[begin:end] for z in (q,k,v,decay,erase,write)),state)
        outputs.append(out)
    out=mx.concatenate(outputs,axis=0)
    return (out,state) if return_state else out


def _chunk_log(q,k,v,decay,erase,write,state):
    # H,C,D layout for batched matrix products.
    q,k,v,d,e,w=[mx.transpose(z.astype(mx.float32),(1,0,2)) for z in (q,k,v,decay,erase,write)]
    n=q.shape[1]
    i=mx.arange(n)[:,None];j=mx.arange(n)[None,:]
    strict=i>j;causal=i>=j
    # Here d contains raw nonpositive log-decays. Accumulate each causal
    # interval directly, avoiding inverse products and cancellation between
    # two very negative prefixes. Future entries have log-product zero.
    pair=mx.exp(mx.cumsum(mx.where(strict[None,:,:,None],d[:,:,None,:],0.),axis=1))
    prefix=mx.exp(mx.cumsum(d,axis=1))
    ek=e*k
    lower=mx.sum(ek[:,:,None,:]*pair*k[:,None,:,:],axis=-1)
    lower=mx.where(strict[None,:,:],lower,0.)
    rhs=w*v-(ek*prefix)@state
    # Exact finite Neumann series for a strictly lower-triangular matrix.
    # Doubling needs ceil(log2 C) batched matmuls, no scalar token scan.
    power=-lower
    stride=1
    innovation=rhs
    while stride<n:
        innovation=innovation+power@innovation
        stride*=2
        if stride<n:power=power@power
    qk=mx.sum(q[:,:,None,:]*pair*k[:,None,:,:],axis=-1)
    qk=mx.where(causal[None,:,:],qk,0.)
    out=(q*prefix)@state+qk@innovation
    end=prefix[:,-1,:,None]*state+mx.swapaxes(k*pair[:,-1,:,:],-1,-2)@innovation
    return mx.transpose(out,(1,0,2)),end



def _chunk_log_prefix(q,k,v,decay,erase,write,state):
    # H,C,D layout for batched matrix products.
    q,k,v,d,e,w=[mx.transpose(z.astype(mx.float32),(1,0,2)) for z in (q,k,v,decay,erase,write)]
    n=q.shape[1]
    i=mx.arange(n)[:,None];j=mx.arange(n)[None,:]
    strict=i>j;causal=i>=j
    # Here d contains raw nonpositive log-decays. Accumulate each causal
    # interval directly, avoiding inverse products and cancellation between
    # two very negative prefixes. Future entries have log-product zero.
    logs=mx.cumsum(d,axis=1)
    pair=mx.exp(mx.where(causal[None,:,:,None],logs[:,:,None,:]-logs[:,None,:,:],0.))
    prefix=mx.exp(logs)
    ek=e*k
    lower=mx.sum(ek[:,:,None,:]*pair*k[:,None,:,:],axis=-1)
    lower=mx.where(strict[None,:,:],lower,0.)
    rhs=w*v-(ek*prefix)@state
    # Exact finite Neumann series for a strictly lower-triangular matrix.
    # Doubling needs ceil(log2 C) batched matmuls, no scalar token scan.
    power=-lower
    stride=1
    innovation=rhs
    while stride<n:
        innovation=innovation+power@innovation
        stride*=2
        if stride<n:power=power@power
    qk=mx.sum(q[:,:,None,:]*pair*k[:,None,:,:],axis=-1)
    qk=mx.where(causal[None,:,:],qk,0.)
    out=(q*prefix)@state+qk@innovation
    end=prefix[:,-1,:,None]*state+mx.swapaxes(k*pair[:,-1,:,:],-1,-2)@innovation
    return mx.transpose(out,(1,0,2)),end



def gdn2_scan_log(q,k,v,log_decay,erase,write,initial_state=None,*,chunk_size=16,return_state=False,checkpoint_chunks=True,pair_mode="interval"):
    """GDN2 with raw nonpositive log decay (preferred fast training API).

    Unlike taking log(decay) after exponentiation, this preserves gate gradients
    and avoids NaNs when an individual exp(log_decay) underflows to zero.
    """
    if q.ndim!=3 or any(z.shape!=q.shape for z in (k,v,log_decay,erase,write)):
        raise ValueError('Expected matching [T,H,D] tensors')
    if chunk_size<1:raise ValueError('chunk_size must be positive')
    t,h,d=q.shape
    state=mx.zeros((h,d,d),dtype=mx.float32) if initial_state is None else initial_state.astype(mx.float32)
    if state.shape!=(h,d,d):raise ValueError('initial_state must be [H,D,D]')
    if t==0:
        out=mx.zeros((0,h,d),dtype=mx.float32)
        return (out,state) if return_state else out
    core=_chunk_log_prefix if pair_mode=="prefix" else _chunk_log
    fn=mx.checkpoint(core) if checkpoint_chunks else core
    outputs=[]
    for begin in range(0,t,chunk_size):
        end=min(begin+chunk_size,t)
        out,state=fn(*(z[begin:end] for z in (q,k,v,log_decay,erase,write)),state)
        outputs.append(out)
    out=mx.concatenate(outputs,axis=0)
    return (out,state) if return_state else out
