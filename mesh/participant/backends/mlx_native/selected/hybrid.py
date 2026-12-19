"""Apple hybrid learner, MLX copy for the Mac lane (fine3_f7168_k10).

Verbatim copy of the qualified session-12 learner's hybrid.py from
ops/sparknet/experimental/session12_compact_optimization/apple (the v17-lineage
learner measured at 295-311 tok/s on compact-80B), with these Mac-lane deltas:
(1) the GGUF / common-checkpoint loaders are replaced by a synthetic random
constructor for the fine3_f7168_k10 census config (E96 top-10, f=7168, rank-32
adapters, vocab 201216); (2) the census shape's shared expert is implemented in
the MoE body; (3) the embedding is tied (loss uses embed.weight as the head);
(4) the recurrent scan is segmented every `doc_tokens` tokens with a fresh
state (document masking for the recurrent mixer). All layer math, routing,
quantile router state and the checkpointed hidden/loss structure are unchanged.
"""
import json
import math
import os
from collections import OrderedDict
import numpy as np
import mlx.core as mx
from ternary import AppleExpertLayer, TernaryProjection, routes
from attention_ops import bounded_sdpa

EXEC_DTYPE=mx.bfloat16


def linear(x,w,bias=None):
    out=x.astype(EXEC_DTYPE)@w.astype(EXEC_DTYPE).swapaxes(-1,-2)
    return out if bias is None else out+bias.astype(EXEC_DTYPE)


def norm(x,w):
    # iter88: fused RMSNorm over the fp32 operands the old composed chain
    # materialised pass by pass (two casts, square, mean, two multiplies,
    # final cast). Same eps placement, fp32 weight, output cast as before.
    return mx.fast.rms_norm(x.astype(mx.float32),w.astype(mx.float32),1e-6).astype(x.dtype)


def bar(sources,p):
    if len(sources)==1:return sources[0]
    values=mx.stack(sources)
    q=p['norm.weight']*p['proj.weight'].reshape(-1)
    scores=mx.sum(values*mx.rsqrt(mx.mean(mx.square(values),axis=-1,keepdims=True)+1e-6)*q,axis=-1)
    return mx.sum(values*mx.softmax(scores,axis=0)[...,None],axis=0)


def rope(x,theta):
    # [T,H,D], interleaved positions exactly as frozen PyTorch RoPE.
    return mx.fast.rope(x.swapaxes(0,1),dims=x.shape[-1],traditional=True,base=theta,scale=1.,offset=0).swapaxes(0,1)


def block_scores(q,k,positions,block_size=128):
    """Q[T,H,D], K[T,H|1,D], causal max score per128-token block."""
    t,h,d=q.shape
    padded=((t+block_size-1)//block_size)*block_size
    kp=mx.pad(k,[(0,padded-t),(0,0),(0,0)])
    # Matrix ops stay BF16 as frozen autocast einsum; mask/max FP32.
    dots=((q[positions].swapaxes(0,1)@kp.swapaxes(0,1).swapaxes(-1,-2))/math.sqrt(d)).astype(EXEC_DTYPE).astype(mx.float32)
    mask=mx.arange(padded)[None,None,:]<=positions[None,:,None]
    dots=mx.where(mask,dots,-1e30)
    return mx.max(dots.reshape(h,positions.size,padded//block_size,block_size),axis=-1)


_STATIC_MASKS169=OrderedDict()
_STATIC_MASKS169_LIMIT=2


def _static_masks169(t,window):
    # iter169: the causal and sliding-window masks depend only on
    # (t,window), but attention rebuilt them on every call -- an
    # int32 [t,t] subtraction plus three bool [t,t] passes in the
    # staged forward dummy-VJP and again in every backward replay
    # of the 6 W layers (causal also in the 4 MSA layers). Build
    # once per (t,window) and reuse the immutable arrays; the
    # expressions are the old per-call ones verbatim, so every
    # mask element is bit-identical. No mx.eval here: the first
    # call may run inside a VJP trace (as the old build did); the
    # arrays materialise with their first downstream eval and
    # stay evaluated for reuse.
    got=_STATIC_MASKS169.get((t,window))
    if got is None:
        positions=mx.arange(t)
        causal=positions[:,None]>=positions[None,:]
        swa=(causal&(positions[:,None]-positions[None,:]<window))[None,None]
        got=_STATIC_MASKS169[(t,window)]=(causal,swa)
        if len(_STATIC_MASKS169)>_STATIC_MASKS169_LIMIT:
            _STATIC_MASKS169.popitem(last=False)
    else:
        _STATIC_MASKS169.move_to_end((t,window))
    return got


def attention(h,p,c,msa=False,step=0):
    t=h.shape[0];nh=c['n_q_heads'];kv=c['n_kv_heads'];hd=c['msa_head_dim'] if msa else c['head_dim']
    q=linear(h,p['q_proj.weight']).reshape(t,nh,hd)
    if msa:
        latent=norm(linear(h,p['kv_down_proj.weight']),p['kv_latent_norm.weight'])
        k=linear(latent,p['k_up_proj.weight']).reshape(t,kv,hd)
        v=linear(latent,p['v_up_proj.weight']).reshape(t,kv,hd)
    else:
        k=linear(h,p['k_proj.weight']).reshape(t,kv,hd)
        v=linear(h,p['v_proj.weight']).reshape(t,kv,hd)
    if c['global_attention_rope' if msa else 'sliding_attention_rope']:
        q,k=rope(q,c['rope_theta']),rope(k,c['rope_theta'])
    positions=mx.arange(t)
    causal,swa_mask=_static_masks169(t,c['sliding_window_size'])
    aux=mx.array(0.,mx.float32)
    if msa:
        detached=mx.stop_gradient(h)
        iq=linear(linear(detached,p['index_q_down.weight']),p['index_q_up.weight']).reshape(t,kv,hd)
        ik=linear(linear(detached,p['index_k_down.weight']),p['index_k_up.weight']).reshape(t,1,hd)
        if c['global_attention_rope']:
            iq,ik=rope(iq,c['rope_theta']),rope(ik,c['rope_theta'])
        bs=c['msa_block_size'];nb=(t+bs-1)//bs
        scores=mx.concatenate([block_scores(iq,ik,positions[j:j+64],bs) for j in range(0,t,64)],axis=1)
        chosen=mx.stop_gradient(mx.argsort(-mx.stop_gradient(scores),axis=-1)[...,:min(c['msa_sparse_topk'],nb)])
        local=positions//bs
        # Force the current local block by replacing the lowest selected block.
        present=mx.any(chosen==local[None,:,None],axis=-1)
        last=mx.where(present,chosen[...,-1],mx.broadcast_to(local,(kv,t)))
        chosen=mx.concatenate([chosen[...,:-1],last[...,None]],axis=-1)
        selected=mx.any(chosen[...,None]==mx.arange(nb)[None,None,None,:],axis=-2)
        mask=selected[...,positions//bs]&causal[None]
        mask=mx.repeat(mask,nh//kv,axis=0)[None]
        if c['msa_index_loss_weight']>0 and step%c['msa_index_loss_every']==0:
            probes=min(t,c['msa_index_loss_tokens']) if c['msa_index_loss_tokens']>0 else t
            pos=mx.array(np.rint(np.linspace(0,t-1,probes)).astype(np.int32))
            qgroup=q.reshape(t,kv,nh//kv,hd).astype(mx.float32).mean(axis=2).astype(EXEC_DTYPE)
            teacher=mx.stop_gradient(block_scores(qgroup,k,pos,bs))
            predicted=block_scores(iq,ik,pos,bs)
            target=mx.softmax(teacher,axis=-1)
            logp=predicted-mx.logsumexp(predicted,axis=-1,keepdims=True)
            kl=mx.mean(mx.sum(target*(mx.log(mx.maximum(target,1e-12))-logp),axis=-1))
            aux=mx.minimum(kl,512.)*c['msa_index_loss_weight']
    else:
        mask=swa_mask
    out=bounded_sdpa(q.swapaxes(0,1)[None],k.swapaxes(0,1)[None],v.swapaxes(0,1)[None],mask,1/math.sqrt(hd),
                     window=None if msa else c['sliding_window_size'])
    return linear(out[0].swapaxes(0,1).reshape(t,nh*hd),p['o_proj.weight']).astype(mx.float32),aux


def sigmoid_router(h,weight,beta,topk,scale=1.):
    logits=linear(h,weight).astype(mx.float32)
    scores=mx.stop_gradient(logits)-beta
    chosen=mx.stop_gradient(mx.argsort(-scores,axis=-1)[:,:topk+1])
    indices=chosen[:,:topk]
    gates=mx.sigmoid(mx.take_along_axis(logits,indices,axis=1))
    weights=gates/mx.maximum(gates.sum(axis=-1,keepdims=True),1e-6)*scale
    # Frozen harness quantile price update, committed only after optimizer step.
    alpha=mx.take_along_axis(scores,chosen[:,-1:],axis=1)
    ordered=mx.sort(mx.stop_gradient(logits)-alpha,axis=0)[::-1]
    position=min(h.shape[0]*topk/weight.shape[0],h.shape[0]-1)
    lower=int(math.floor(position));upper=int(math.ceil(position));fraction=position-lower
    target=ordered[lower]+(ordered[upper]-ordered[lower])*fraction
    return indices,weights,mx.stop_gradient(target)


def quantile_commit(beta,target,ema=.9):
    if not 0<=ema<1:raise ValueError('Invalid quantile EMA')
    updated=ema*beta+(1-ema)*target
    return updated-mx.mean(updated)


def gdn(h,p,c,backend="reference"):
    from gdn2.scan import gdn2_scan
    t=h.shape[0];heads=c['gdn2_n_heads'];d=c['gdn2_head_dim']
    pre='_fast_impl.'
    vectors=[]
    for name in 'qkv':
        raw=linear(h,p[pre+name+'_proj.weight'])
        taps=p[pre+name+'_conv1d.weight'].reshape(-1,4)
        padded=mx.pad(raw.astype(mx.float32),[(3,0),(0,0)])
        conv=sum(padded[j:j+t]*taps[:,j] for j in range(4))
        vectors.append((conv*mx.sigmoid(conv)).astype(mx.bfloat16).reshape(t,heads,d))
    q,k,v=vectors
    # iter89: fused L2 norms. rsqrt(sum+eps)=rsqrt(mean+eps/d)/sqrt(d), so
    # rms_norm with eps/d and constant weights 1/d (q, incl. its /sqrt(d))
    # and 1/sqrt(d) (k) is the old chain on the same fp32 operands.
    qw=mx.full((d,),1./d,mx.float32);kw=mx.full((d,),1./math.sqrt(d),mx.float32)
    q=mx.fast.rms_norm(q.astype(mx.float32),qw,1e-6/d).astype(mx.bfloat16)
    k=mx.fast.rms_norm(k.astype(mx.float32),kw,1e-6/d).astype(mx.bfloat16)
    f=linear(linear(h,p[pre+'f_proj.0.weight']),p[pre+'f_proj.1.weight']).astype(mx.float32)
    z=f+p[pre+'dt_bias']
    softplus=mx.maximum(z,0)+mx.log1p(mx.exp(-mx.abs(z)))
    a=mx.repeat(mx.exp(p[pre+'A_log']),d)
    log_decay=(-a*softplus).reshape(t,heads,d)
    erase=mx.sigmoid(linear(h,p[pre+'b_proj.weight']).astype(mx.float32)).reshape(t,heads,d)
    write=mx.sigmoid(linear(h,p[pre+'w_proj.weight']).astype(mx.float32)).reshape(t,heads,d)
    # Document masking: restart the recurrent state every doc_tokens tokens by
    # scanning each document segment independently and concatenating outputs.
    doc=c.get('doc_tokens') or t
    lengths=c.get('doc_lengths')
    if lengths is not None:
        if any(type(n) is not int or n<1 for n in lengths) or sum(lengths)!=t:
            raise ValueError('Positive document lengths must cover every recurrent token')
        ends=np.cumsum([0,*lengths]).tolist()
        segments=list(zip(ends[:-1],ends[1:]))
    if backend=="metal":
        from gdn2.metal_scan import gdn2_scan_log_metal
        if lengths is None:
            parts=[gdn2_scan_log_metal(q[s:s+doc],k[s:s+doc],v[s:s+doc],log_decay[s:s+doc],erase[s:s+doc],write[s:s+doc],chunk_size=64) for s in range(0,t,doc)]
        else:
            parts=[gdn2_scan_log_metal(q[s:end],k[s:end],v[s:end],log_decay[s:end],erase[s:end],write[s:end],chunk_size=64) for s,end in segments]
    else:
        decay=mx.exp(log_decay)
        if lengths is None:
            parts=[gdn2_scan(q[s:s+doc],k[s:s+doc],v[s:s+doc],decay[s:s+doc],erase[s:s+doc],write[s:s+doc]) for s in range(0,t,doc)]
        else:
            parts=[gdn2_scan(q[s:end],k[s:end],v[s:end],decay[s:end],erase[s:end],write[s:end]) for s,end in segments]
    out=(parts[0] if len(parts)==1 else mx.concatenate(parts,axis=0)).astype(mx.bfloat16)
    gate=linear(linear(h,p[pre+'g_proj.0.weight']),p[pre+'g_proj.1.weight'],p[pre+'g_proj.1.bias']).reshape(t,heads,d)
    value=norm(out,p[pre+'o_norm.weight'])* (gate.astype(mx.float32)*mx.sigmoid(gate.astype(mx.float32))).astype(mx.bfloat16)
    return linear(value.reshape(t,heads*d),p[pre+'o_proj.weight']).astype(mx.float32)


class AppleHybrid:
    def __init__(self,*args,**kwargs):
        raise RuntimeError('Mac-lane copy: construct via fine3_synth.build_fine3(cfg, rank)')

    def subset(self,params,prefix):
        return {k[len(prefix):]:v for k,v in params.items() if k.startswith(prefix)}

    def hidden(self,params,ids,step=0):
        sources=[params['embed.weight'][ids]];partial=None;aux=[];targets=[]
        block=self.c.get('block_attn_res_block_size') or max(1,len(self.c['hybrid_override_pattern'])//self.c['block_attn_res_n_blocks'])
        for i,kind in enumerate(self.pattern):
            if os.environ.get('APPLE_TRAIN_TRACE_LAYERS')=='1':
                print(json.dumps({'event':'layer_begin','layer':i,'kind':kind,'tokens':int(ids.size),
                                  'mlx_active':mx.get_active_memory(),'mlx_peak':mx.get_peak_memory()}),flush=True)
            h=bar(sources+([] if partial is None else [partial]),self.subset(params,f'block_attn_res.{i}.'))
            p=self.subset(params,f'layers.{i}.')
            def body(p,h,_i=i,_kind=kind):
                h=norm(h,p['norm.weight'])
                if _kind=='R':return gdn(h,p,self.c,self.gdn_backend),mx.array(0.),mx.array(0.)
                if _kind in 'W*':
                    delta,loss=attention(h,p,self.c,_kind=='*',step)
                    return delta,loss,mx.array(0.)
                latent=linear(h,p['latent_down.weight'])
                chosen,weights,beta=sigmoid_router(latent,p['router.gate.weight'],self.beta[_i],self.c['num_experts_per_tok'],self.c['routed_scaling_factor'])
                # Explicit sync/hostplan remains a measured prototype cost.
                chosen_host=np.asarray(mx.stop_gradient(chosen))
                if getattr(self,'expert_buckets',False):
                    from bounded_experts import make_plan,forward as bucket_forward
                    capacity_mode=getattr(self,'expert_capacity_mode','global')
                    plan=make_plan(chosen_host,self.c['n_routed_experts'],capacity_mode=capacity_mode,
                                   minimum_capacity=64 if capacity_mode=='compact' else 16)
                else:
                    plan=routes(chosen_host,self.c['n_routed_experts'])
                if os.environ.get('APPLE_TRAIN_TRACE_LAYERS')=='1':
                    print(json.dumps({'event':'expert_plan','layer':_i,'capacity':getattr(plan,'capacity',getattr(plan,'dense_capacity',0)),
                                      'active_experts':int(np.count_nonzero(plan.counts)),
                                      'assignments':int(plan.counts.sum()),'padded_rows':int(plan.rows.size),
                                      'mlx_active':mx.get_active_memory(),'mlx_peak':mx.get_peak_memory()}),flush=True)
                ep={n:p['experts.'+n] for n in ('up_A','up_B','dn_A','dn_B')}
                out=(bucket_forward(self.experts[_i],ep,latent,weights,plan,projection_mode='materialized')
                     if getattr(self,'expert_buckets',False) else self.experts[_i].forward(ep,latent,weights,plan))
                counts=mx.array(plan.counts.astype(np.int32))
                delta=linear(out,p['latent_up.weight']).astype(mx.float32)
                # Census shared expert: dense relu2 MLP on the normed input,
                # added to the routed output at d_model width (scale 1.0).
                if 'shared_up.weight' in p:
                    shared_pre=linear(h,p['shared_up.weight'])
                    shared_h=mx.square(mx.maximum(shared_pre,0))
                    delta=delta+linear(shared_h,p['shared_down.weight']).astype(mx.float32)*self.c.get('shared_expert_output_scale',1.)
                return delta,mx.array(0.),mx.concatenate([beta,counts.astype(mx.float32)])
            delta,loss,beta=(mx.checkpoint(body)(p,h) if self.checkpoint else body(p,h))
            partial=delta if partial is None else partial+delta
            if kind=='*':aux.append(loss)
            if kind=='E':targets.append((i,beta))
            if (i+1)%block==0 or i+1==len(self.pattern):sources.append(partial);partial=None
        h=norm(bar(sources,self.subset(params,'block_attn_res_head.')),params['final_norm.weight'])
        return h,aux,targets

    def loss(self,params,ids,labels,step=0):
        h,aux,targets=self.hidden(params,ids,step)
        def ce(x,y,head):
            y=mx.stop_gradient(y)
            logits=linear(x,head).astype(mx.float32)
            return mx.sum(mx.logsumexp(logits,axis=-1)-mx.take_along_axis(logits,y[:,None],axis=-1).reshape(-1))
        # Tied embedding (census tie_word_embeddings): embed.weight is the head.
        value=sum(mx.checkpoint(ce)(h[j:j+64],labels[j:j+64],params['embed.weight']) for j in range(0,ids.size,64))/ids.size
        return value+sum(aux),targets
