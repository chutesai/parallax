"""Unqualified deferred-evaluation v3 of the bit-exact v2 saved expert core.

Capture and VJP must run OUTSIDE any enclosing autodiff/compile transform.
Evaluated BF16 preactivation/output caches replace frozen forward replay. Native
LoRA joins, activation VJP, routing VJP, and frozen dgrad remain unchanged.

Caller supplies a monotonic generation and must invalidate before any in-place
mutation. Ordinary optimizer replacement of master arrays is detected by identity;
MLX exposes no general public in-place array version counter. Generation is the
explicit update version, not an unsupported claim of automatic mutation tracking.
"""
import ast
import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BOUNDED_SHA256='b703dc90d09fce5f476114c1b5d94795239e440ef9e9e217340c75231d5a9c3a'
NAMES=('up_A','up_B','dn_A','dn_B')


def _route_digest(plan):
    h=hashlib.sha256()
    h.update(json.dumps(plan.metadata(),sort_keys=True).encode())
    for a in (plan.rows,plan.indices,plan.counts,plan.order,plan.inverse):
        h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    h.update(repr(plan.buckets).encode())
    return h.hexdigest()


@lru_cache(maxsize=1)
def _dgrad_code():
    source=(HERE/'bounded_experts.py').read_bytes()
    if hashlib.sha256(source).hexdigest()!=BOUNDED_SHA256:
        raise ValueError('Frozen projection source changed; requalify saved-core dgrad extraction')
    tree=ast.parse(source)
    outer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_projection_apply')
    fn=copy.deepcopy(next(n for n in outer.body if isinstance(n,ast.FunctionDef) and n.name=='vjp'))
    fn.decorator_list=[];fn.name='_qualified_dgrad'
    module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
    # Extract original code verbatim rather than silently reimplementing its
    # materialization/transpose/singleton dispatch choices.
    return compile(module,str(HERE/'bounded_experts.py')+'::<qualified_dgrad>','exec')


def _dgrad_jt146(projection,ids):
    """iter146: direct form of the qualified jit_transpose dgrad branch
    (bounded_experts._projection_apply's vjp, jit_transpose arm, gather
    projection mode), with ONE substitution: packing's
    transpose2_gather(words, ids) for transpose2(words[ids]) -- bit-
    identical output words, no materialized gathered copy. The iter73
    planes cache, broadcast scales/biases and the closing
    quantized_matmul are the qualified branch's verbatim."""
    import mlx.core as mx
    from packing import transpose2_gather
    def fn(dy):
        words=transpose2_gather(projection.words,ids)
        planes=getattr(projection,'_jt_planes',None)
        if planes is None:
            plane=mx.full((1,*words.shape[1:-1],words.shape[-1]//4),
                          projection.alpha,mx.bfloat16)
            planes=projection._jt_planes=(plane,-plane)
        scales=mx.broadcast_to(planes[0],(*words.shape[:-1],words.shape[-1]//4))
        biases=mx.broadcast_to(planes[1],scales.shape)
        if getattr(projection,'streamed_transpose',False):
            # Preserve the baseline up-bank gather-QMM entry point. Only the
            # selected experts' bit-identical transposes are transient now.
            local_ids=mx.array(np.arange(ids.size,dtype=np.int32))
            return mx.gather_qmm(dy,words,scales,biases,rhs_indices=local_ids,
                                 transpose=True,group_size=64,bits=2)
        return mx.quantized_matmul(dy,words,scales,biases,
                                   transpose=True,group_size=64,bits=2)
    return fn


def _dgrad(projection,ids):
    import mlx.core as mx
    # iter146: jit_transpose projections (the dn side; up is banked
    # since iter125) take the direct gather-transpose closure above.
    # Every other configuration keeps the extracted qualified VJP.
    if projection.jit_transpose:
        return _dgrad_jt146(projection,ids)
    from bounded_experts import _materialized_qmm
    ns={'projection':projection,'expert_ids':ids,'projection_mode':'gather',
        'mx':mx,'_materialized_qmm':_materialized_qmm}
    exec(_dgrad_code(),ns)
    fn=ns['_qualified_dgrad']
    return lambda dy:fn(None,dy,None)


def _activation(pre):
    import mlx.core as mx
    # iter86: bf16 relu2. pre is bf16 at both call sites, so the old
    # fp32 widening was exact and its square exact in fp32 (bf16
    # significands multiply to <=16 bits); both paths round the exact
    # product once to bf16. Deletes the fp32 intermediates over
    # [rows,7168] in capture and in the composed down-join VJP.
    return mx.square(mx.maximum(pre,0))


def _join_vjp(px,a,b,dy,frozen_dgrad,saved_shape_value,u):
    """Hand join derivative (iter115): the VJP of the formerly traced
    frozen_stub(x)+(x@A.astype(bf16).swapaxes(-1,-2))@B.astype(bf16)
    .swapaxes(-1,-2) written out, so no mx.vjp trace and no
    mx.custom_function stub is built per bucket (2 traces + 2 stub
    definitions per bucket, ~47 buckets x 22 layers per step).
    saved_shape_value stays in the signature for the call sites; the
    stub's forward value never affected the derivative. Operand
    order mirrors the traced VJP: u=x@A', gB=(u'@dy)' cast to the
    fp32 master, du=dy@B'', gA=(x'@du)' cast, dx=frozen+du@A''.
    Iter164: u=px@A' is the capture-retained adapter intermediate
    (the identical GEMM capture already computed), passed in
    instead of being recomputed here per bucket."""
    import mlx.core as mx
    at=a.astype(mx.bfloat16).swapaxes(-1,-2)
    bt=b.astype(mx.bfloat16).swapaxes(-1,-2)
    gb=(u.swapaxes(-1,-2)@dy).swapaxes(-1,-2).astype(mx.float32)
    du=dy@bt.swapaxes(-1,-2)
    ga=(px.swapaxes(-1,-2)@du).swapaxes(-1,-2).astype(mx.float32)
    dx=frozen_dgrad(dy)+du@at.swapaxes(-1,-2)
    return dx,ga,gb


def _join_activation_vjp(m,a,b,dy,frozen_dgrad,saved_shape_value,u):
    """Hand derivative of the composed down-join (iter115): _join_vjp's
    formula at x=_activation(pre)=square(maximum(pre,0)), closed with
    the relu2 derivative 2*maximum(pre,0), which is zero exactly where
    pre<=0 as the traced square/maximum VJP gives. Returns
    (dpre,ga,gb) with dpre scaled by 1/2 (iter145, see the return).
    Iter141: the first argument is the saved m=maximum(pre,0) itself
    (capture retains m, not pre), so the maximum recompute over
    [rows,7168] per bucket is deleted."""
    import mlx.core as mx
    at=a.astype(mx.bfloat16).swapaxes(-1,-2)
    bt=b.astype(mx.bfloat16).swapaxes(-1,-2)
    x=mx.square(m)
    gb=(u.swapaxes(-1,-2)@dy).swapaxes(-1,-2).astype(mx.float32)
    du=dy@bt.swapaxes(-1,-2)
    ga=(x.swapaxes(-1,-2)@du).swapaxes(-1,-2).astype(mx.float32)
    dx=frozen_dgrad(dy)+du@at.swapaxes(-1,-2)
    # iter145: return dx*m = dpre/2 and let the caller restore the
    # factor of 2 on the up-join's outputs (assembled up_A/up_B banks
    # and the dispatched dx). Every consumer of dpre in _join_vjp is
    # linear in it, and bf16/fp32 round-to-nearest-even commutes with
    # power-of-two scaling, so the halved intermediates are exact
    # halves bit-for-bit outside the subnormal/overflow bands
    # (check_half144). Deletes the [rows,7168] 2*m pass per bucket.
    return dx*m,ga,gb


class SavedExpertCore:
    def __init__(self):
        self.state='building'

    def metadata(self):
        return dict(state=self.state,generation=self.generation,route_digest=self.route_digest,
                    projection_mode='gather',backward_capacity_mode='compact',eval_group=self.eval_group,
                    saved_pre_bytes=self.saved_pre_bytes,saved_y_bytes=self.saved_y_bytes,
                    saved_u_bytes=self.saved_u_bytes,
                    cache_payload_bytes=self.saved_pre_bytes+self.saved_y_bytes+self.saved_u_bytes,
                    borrowed_input_bytes=self.input_bytes,borrowed_weight_bytes=self.weight_bytes,
                    plan=self.plan_metadata,qualified_dgrad_sha256=BOUNDED_SHA256,
                    frozen_forward_replay_in_vjp=0,
                    mutation_contract='immutable arrays + caller generation; invalidate before in-place mutation')

    def validate(self,params,x,weights,plan,generation):
        if self.state!='ready':raise RuntimeError('Saved expert cache is not live: '+self.state)
        if generation!=self.generation:raise ValueError('Cache generation changed')
        if x is not self.x or weights is not self.weights:raise ValueError('Input/router identity changed')
        if any(params[n] is not self.params[n] for n in NAMES):raise ValueError('Master identity changed after capture')
        if _route_digest(plan)!=self.route_digest:raise ValueError('Routes changed after capture')
        base=(self.layer.up,self.layer.dn)
        current=tuple((id(p.words),id(p.scales),id(p.biases),id(p.transpose_words),p.alpha,p.jit_transpose,p.dequant_gemm,getattr(p,'streamed_transpose',False)) for p in base)
        if current!=self.base_identity:raise ValueError('Frozen base identity/configuration changed')

    def invalidate(self):
        self.state='invalid'
        for name in ('pres','u_up','u_dn','y','x','weights','params','layer','plan','rows','indices','inverse'):
            if hasattr(self,name):delattr(self,name)

    def vjp(self,params,x,weights,plan,dy,*,generation):
        """Return(dx,drouter,dictfourmastergrads), consuming this cache once."""
        import mlx.core as mx
        from routing import dispatch,combine
        self.validate(params,x,weights,plan,generation)
        if dy.shape!=(plan.tokens,x.shape[-1]) or dy.dtype!=mx.float32:
            raise ValueError('Expected native FP32 combined-output cotangent')
        self.state='consuming'
        try:
            # Native router VJP gets the exact evaluated individual expert y.
            unused,(ys,gw)=mx.vjp(lambda yy,ww:combine(yy,ww,self.indices),[self.y,weights],[dy])
            del unused
            packed=dispatch(x,self.rows,self.indices)
            mx.async_eval(packed,ys,gw)
            dxs=[];banks=[[],[],[],[]]
            # iter137: cast each adapter bank to bf16 once per layer pass;
            # per-bucket slices then gather bf16 instead of gathering fp32
            # and casting per bucket. Elementwise RNE cast commutes with
            # gather, and the joins'/capture's .astype(bf16) on already-bf16
            # slices is value-identical, so every operand bit is unchanged.
            bf16_params={n:params[n].astype(mx.bfloat16) for n in NAMES}
            for bucket_index,(bucket,pre,uu,ud) in enumerate(zip(plan.buckets,self.pres,self.u_up,self.u_dn)):
                ids=mx.array(bucket.expert_ids,mx.int32)
                begin,end=bucket.offset,bucket.offset+bucket.rows
                shape=(len(bucket.expert_ids),bucket.capacity,x.shape[-1])
                px=packed[begin:end].reshape(shape)
                by=ys[begin:end].reshape(shape)
                saved_y=self.y[begin:end].reshape(shape)
                a,b,c,d=[bf16_params[n][ids] for n in NAMES]
                dpre,gc,gd=_join_activation_vjp(pre,c,d,by,_dgrad(self.layer.dn,ids),saved_y,ud)
                dx,ga,gb=_join_vjp(px,a,b,dpre,_dgrad(self.layer.up,ids),pre,uu)
                # Evaluate outside local VJP/RetainGraph, grouped or once at
                # whole compact-layer boundary. Group0 retains temporary graphs
                # within this one layer to reduce submission/synchronization.
                dxs.append(dx.reshape(-1,x.shape[-1]))
                for bank,g in zip(banks,(ga,gb,gc,gd)):bank.append(g)
                if self.eval_group and (bucket_index+1)%self.eval_group==0:
                    mx.eval(dxs[-self.eval_group:],[bank[-self.eval_group:] for bank in banks])
                # iter95: submit each built group without blocking,
                # mirroring iter94 on the capture side. Bucket VJPs
                # are host-traced; submitting as they are built keeps
                # the GPU fed during the remaining traces.
                if self.vjp_async_group and (bucket_index+1)%self.vjp_async_group==0:
                    mx.async_eval(dxs[-self.vjp_async_group:],[bank[-self.vjp_async_group:] for bank in banks])
                del ids,px,by,saved_y,a,b,c,d,dpre,dx,ga,gb,gc,gd,uu,ud
            packed_dx=mx.concatenate(dxs,axis=0)
            unused,(dx,)=mx.vjp(lambda xx:dispatch(xx,self.rows,self.indices),[x],[packed_dx])
            del unused
            # iter145: packed_dx was built from dpre/2, so the dispatch
            # VJP (linear, fp32-accumulated) returned dx/2; restore it
            # with one exact power-of-two scaling of [tokens,2048].
            dx=dx*2
            grads={}
            for name,parts in zip(NAMES,banks):
                missing=plan.counts.size-plan.active_experts
                if missing:parts.append(mx.zeros((missing,*params[name].shape[1:]),params[name].dtype))
                # iter150: assemble in canonical expert order directly.
                # parts follow plan.order (bucket order, then the zeros
                # block for inactive experts), so placing each expert
                # slice at its plan.order position and concatenating
                # once is the old concatenate(parts)[inverse] with the
                # second full-bank copy (the inverse gather) deleted.
                # Pure copies of disjoint slices: bit-identical banks.
                ordered=[None]*plan.counts.size;pos=0
                for part in parts:
                    for j in range(part.shape[0]):
                        ordered[int(plan.order[pos])]=part[j:j+1];pos+=1
                grads[name]=mx.concatenate(ordered,axis=0)
            # iter145: up_A/up_B accumulated from dpre/2; restore the
            # factor of 2 once on the assembled fp32 banks (exact).
            # dn_A/dn_B came from the unscaled dy and are untouched.
            grads['up_A']=grads['up_A']*2;grads['up_B']=grads['up_B']*2
            mx.async_eval(dx,gw,grads)
            return dx,gw,grads
        finally:
            self.invalidate()


def capture(layer,params,x,weights,plan,*,generation,eval_group=0,capture_async_group=0,vjp_async_group=0):
    """Capture normal forward and return(output,one-use evaluated cache).

    Supports the working active-global or compact Plan, with the caller's
    capacities unchanged. Does not itself wrap the layer in autodiff/checkpoint.
    """
    import mlx.core as mx
    from bounded_experts import Plan,_projection_apply
    from routing import dispatch,combine
    if not isinstance(generation,int) or generation<0:raise ValueError('Explicit nonnegative update generation required')
    if not isinstance(plan,Plan) or not layer.metal_routing:raise ValueError('Expected selected Metal route Plan')
    if x.dtype!=mx.bfloat16 or x.shape[0]!=plan.tokens or weights.dtype!=mx.float32 or weights.shape!=plan.indices.shape:
        raise ValueError('Expected native BF16 expert input and FP32 routing weights')
    if any(params[n].dtype!=mx.float32 or params[n].shape[0]!=plan.counts.size for n in NAMES):
        raise ValueError('Expected canonical FP32 adapter banks')
    if hashlib.sha256((HERE/'bounded_experts.py').read_bytes()).hexdigest()!=BOUNDED_SHA256:
        raise ValueError('Frozen projection changed')
    if eval_group not in (0,1,4):raise ValueError('Evaluation group must be0(wholelayer),1,or4')
    if capture_async_group not in (0,4):raise ValueError('Capture async group must be 0 or 4')
    if vjp_async_group not in (0,4):raise ValueError('VJP async group must be 0 or 4')
    cache=SavedExpertCore();cache.eval_group=eval_group;cache.vjp_async_group=vjp_async_group;cache.generation=generation;cache.route_digest=_route_digest(plan)
    cache.x=x;cache.weights=weights;cache.params={n:params[n] for n in NAMES};cache.layer=layer;cache.plan=plan
    cache.rows=mx.array(plan.rows);cache.indices=mx.array(plan.indices);cache.inverse=mx.array(plan.inverse)
    cache.base_identity=tuple((id(p.words),id(p.scales),id(p.biases),id(p.transpose_words),p.alpha,p.jit_transpose,p.dequant_gemm,getattr(p,'streamed_transpose',False)) for p in (layer.up,layer.dn))
    cache.pres=[];cache.u_up=[];cache.u_dn=[];outputs=[]
    packed=dispatch(x,cache.rows,cache.indices);mx.async_eval(packed)
    try:
        bf16_params={n:params[n].astype(mx.bfloat16) for n in NAMES}  # iter137, see vjp
        for bucket_index,bucket in enumerate(plan.buckets):
            ids=mx.array(bucket.expert_ids,mx.int32)
            px=packed[bucket.offset:bucket.offset+bucket.rows].reshape(len(bucket.expert_ids),bucket.capacity,x.shape[-1])
            a,b,c,d=[bf16_params[n][ids] for n in NAMES]
            up=_projection_apply(layer.up,ids,'gather');dn=_projection_apply(layer.dn,ids,'gather')
            uu=px@a.astype(mx.bfloat16).swapaxes(-1,-2)  # iter164: retained for _join_vjp
            if getattr(layer,'native_fused',False) and px.shape[1]>=64:
                from native_experts import fused_up
                m,h=fused_up(layer.up,ids,px,uu,b)
                pre=None
            else:
                pre=up(px)+uu@b.astype(mx.bfloat16).swapaxes(-1,-2)
                m=mx.maximum(pre,0)  # iter141: retained in pres, see _join_activation_vjp
                h=mx.square(m)
            ud=h@c.astype(mx.bfloat16).swapaxes(-1,-2)  # iter164: retained for _join_activation_vjp
            y=dn(h)+ud@d.astype(mx.bfloat16).swapaxes(-1,-2)
            cache.pres.append(m);cache.u_up.append(uu);cache.u_dn.append(ud);outputs.append(y.reshape(-1,x.shape[-1]))
            if eval_group and (bucket_index+1)%eval_group==0:
                mx.eval(cache.pres[-eval_group:],outputs[-eval_group:])
            # iter94: submit each built group without blocking. The
            # caller's prefix fence left the GPU queue empty, so
            # building every bucket before the final eval idles it.
            if capture_async_group and (bucket_index+1)%capture_async_group==0:
                mx.async_eval(cache.pres[-capture_async_group:],outputs[-capture_async_group:])
            del ids,px,a,b,c,d,up,dn,pre,m,h,y,uu,ud
        cache.y=mx.concatenate(outputs,axis=0);mx.async_eval(cache.pres,cache.u_up,cache.u_dn,cache.y)
        del outputs,packed
        out=combine(cache.y,weights,cache.indices);mx.async_eval(out)
        cache.saved_pre_bytes=sum(v.nbytes for v in cache.pres);cache.saved_y_bytes=cache.y.nbytes
        cache.saved_u_bytes=sum(v.nbytes for v in cache.u_up)+sum(v.nbytes for v in cache.u_dn)
        cache.input_bytes=x.nbytes;cache.weight_bytes=weights.nbytes;cache.plan_metadata=plan.metadata()
        cache.state='ready'
        return out,cache
    except BaseException:
        cache.invalidate();raise



def _cpu_lifetime_gate():
    from types import SimpleNamespace
    from bounded_experts import make_plan
    plan=make_plan(np.arange(8,dtype=np.int32)[None,:],8)
    x=object();w=object();params={n:object() for n in NAMES}
    def projection():
        return SimpleNamespace(words=object(),scales=object(),biases=object(),transpose_words=None,
                               alpha=1/64,jit_transpose=True,dequant_gemm=False)
    cache=SavedExpertCore();cache.state='ready';cache.generation=7
    cache.x=x;cache.weights=w;cache.params=params;cache.plan=plan
    cache.route_digest=_route_digest(plan);cache.layer=SimpleNamespace(up=projection(),dn=projection())
    cache.base_identity=tuple((id(p.words),id(p.scales),id(p.biases),id(p.transpose_words),p.alpha,p.jit_transpose,p.dequant_gemm,getattr(p,'streamed_transpose',False)) for p in (cache.layer.up,cache.layer.dn))
    cache.pres=[object()];cache.y=object()
    cache.validate(params,x,w,plan,7)
    for call in (lambda:cache.validate(params,x,w,plan,8),
                 lambda:cache.validate(params,object(),w,plan,7),
                 lambda:cache.validate(params,x,object(),plan,7),
                 lambda:cache.validate({**params,'up_A':object()},x,w,plan,7)):
        try:call()
        except ValueError:pass
        else:raise AssertionError('Stale cache accepted')
    plan.indices[0,0]+=1
    try:cache.validate(params,x,w,plan,7)
    except ValueError:pass
    else:raise AssertionError('Changed routes accepted')
    plan.indices[0,0]-=1
    cache.layer.up.words=object()
    try:cache.validate(params,x,w,plan,7)
    except ValueError:pass
    else:raise AssertionError('Changed base accepted')
    cache.invalidate()
    assert not hasattr(cache,'pres') and not hasattr(cache,'y') and not hasattr(cache,'params')
    try:cache.validate(params,x,w,plan,7)
    except RuntimeError:pass
    else:raise AssertionError('Consumed cache accepted')
    return {'status':'PASS_CPU_ONLY','rejection_cases':7,'storage_refs_released':True}


def _main():
    import argparse,gc,os,time,traceback
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--gpu',action='store_true');parser.add_argument('--external-guard',action='store_true')
    parser.add_argument('--actual',action='store_true');parser.add_argument('--experts',type=int,default=20)
    parser.add_argument('--tokens',type=int,nargs='+',default=[129,257]);parser.add_argument('--memory-gib',type=int,default=8)
    parser.add_argument('--modes',nargs='+',choices=('global','compact'),default=['global','compact'])
    parser.add_argument('--timing',action='store_true')
    parser.add_argument('--eval-group',type=int,choices=(0,1,4),default=0)
    args=parser.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    _dgrad_code()
    result={'status':'PASS_CPU_EXTRACTION_ONLY','dgrad_source_hash':BOUNDED_SHA256,'rows':[],
            'cpu_lifetime':_cpu_lifetime_gate()}
    names=('saved_expert_core_deferred.py','saved_expert_core.py','bounded_experts.py','ternary.py','routing.py','packing.py')
    pins={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}
    if args.gpu:
        if not args.external_guard or os.environ.get('MLX_ENABLE_TF32')!='0':raise RuntimeError('Guard/disabledTF32 required')
        from job_lock import try_gpu_lock
        lock=try_gpu_lock()
        if lock is None:raise RuntimeError('Another Apple job owns GPU')
        import psutil
        swap=psutil.swap_memory().used
        def reserve():
            if psutil.virtual_memory().available<8*2**30 or psutil.swap_memory().used>swap+64*2**20:raise RuntimeError('Resource reserve exceeded')
        reserve()
        import mlx.core as mx
        from ternary import make_layer
        from bounded_experts import make_plan,forward
        from compact_expert_study import chosen_routes
        mx.set_memory_limit(args.memory_gib*2**30);mx.set_cache_limit(128*2**20)
        d,h=(2048,2304) if args.actual else (64,128)
        layer,_=make_layer(args.experts,din=d,hidden=h,rank=16,transpose=False)
        layer.metal_routing=True;layer.up.jit_transpose=layer.dn.jit_transpose=True
        try:
            for tokens in args.tokens:
                for mode in args.modes:
                    chosen=chosen_routes(args.experts,tokens,'skewed',912+tokens)
                    plan=make_plan(chosen,args.experts,capacity_mode=mode,minimum_capacity=64 if mode=='compact' else 16)
                    rng=np.random.default_rng(839+tokens)
                    x=mx.array(rng.normal(0,.3,(tokens,d)).astype(np.float32)).astype(mx.bfloat16)
                    w=mx.array(rng.uniform(.03,.4,(tokens,8)).astype(np.float32))
                    dy=mx.array(rng.normal(0,.2,(tokens,d)).astype(np.float32));mx.eval(x,w,dy)
                    def reference():
                        value,grad=mx.vjp(lambda *arrays:forward(layer,dict(zip(NAMES,arrays[:4])),arrays[4],arrays[5],plan,projection_mode='materialized'),
                                          [*(layer.params[n] for n in NAMES),x,w],[dy])
                        mx.eval(value,grad);return (value[0] if isinstance(value,(list,tuple)) else value,dict(zip(NAMES,grad[:4])),grad[4],grad[5])
                    ref=reference();rep=reference()
                    value,cache=capture(layer,layer.params,x,w,plan,generation=7,eval_group=args.eval_group)
                    metadata=cache.metadata()
                    rejected={}
                    for case,call in [('generation',lambda:cache.validate(layer.params,x,w,plan,8)),
                                      ('master',lambda:cache.validate({**layer.params,'up_A':layer.params['up_A']+0},x,w,plan,7)),
                                      ('input',lambda:cache.validate(layer.params,x+0,w,plan,7))]:
                        try:call();rejected[case]=False
                        except ValueError:rejected[case]=True
                    dx,gw,dp=cache.vjp(layer.params,x,w,plan,dy,generation=7)
                    cand=(value,dp,dx,gw)
                    try:cache.vjp(layer.params,x,w,plan,dy,generation=7);rejected['reuse']=False
                    except RuntimeError:rejected['reuse']=True
                    def fields(v):return {'output':v[0],'input':v[2],'router':v[3],**v[1]}
                    metrics={}
                    for arm,values in [('repeat',rep),('candidate',cand)]:
                        metrics[arm]={}
                        for name,a in fields(ref).items():
                            b=fields(values)[name]
                            if a.shape!=b.shape or a.dtype!=b.dtype:raise AssertionError(('shape/dtype',name))
                            bits=mx.uint16 if a.dtype==mx.bfloat16 else mx.uint32
                            neq=int(mx.sum(a.view(bits)!=b.view(bits)))
                            finite=bool(mx.all(mx.isfinite(a))) and bool(mx.all(mx.isfinite(b)))
                            metrics[arm][name]={'exact':neq==0 and finite,'finite':finite,'unequal':neq,'max_abs':float(mx.max(mx.abs(a.astype(mx.float32)-b.astype(mx.float32))))}
                    row={'tokens':tokens,'width':d,'hidden':h,'experts':args.experts,'mode':mode,'metadata':metadata,
                         'rejections':rejected,'metrics':metrics,'cache_released':cache.state=='invalid' and not hasattr(cache,'pres') and not hasattr(cache,'y')}
                    row['exact']=all(m['exact'] for a in metrics.values() for m in a.values()) and all(rejected.values()) and row['cache_released']
                    result['rows'].append(row);print(json.dumps(row),flush=True)
                    del ref,rep,cand,value,cache,dx,gw,dp,values,a,b
                    gc.collect();mx.clear_cache();reserve()
                    if args.timing and row['exact']:
                        import statistics
                        def candidate():
                            output,cache=capture(layer,layer.params,x,w,plan,generation=7,eval_group=args.eval_group)
                            dx,gw,dp=cache.vjp(layer.params,x,w,plan,dy,generation=7)
                            return output,dp,dx,gw
                        def staged_reference():
                            first=forward(layer,layer.params,x,w,plan,projection_mode='materialized')
                            mx.eval(first)
                            del first
                            return reference()
                        row['timings']={}
                        for arm,fn in [('native_combined_vjp',reference),('native_staged_forward_then_vjp',staged_reference),('saved_core',candidate)]:
                            samples=[];mx.reset_peak_memory()
                            for trial in range(6):
                                reserve();start=time.perf_counter();values=fn();mx.synchronize()
                                samples.append(time.perf_counter()-start)
                                del values;gc.collect()
                            row['timings'][arm]={'samples_seconds':samples,'median_seconds':statistics.median(samples[3:]),
                                'warmups':3,'measured':3,'peak_mlx_bytes':mx.get_peak_memory(),
                                'scope':'completeforward+backward; routeplan constructed before both arms'}
                            mx.clear_cache()
                        print(json.dumps({'timings':row['timings'],'tokens':tokens,'mode':mode}),flush=True)
                    del x,w,dy
                    gc.collect();mx.clear_cache();reserve()
            result['status']='PASS' if all(r['exact'] for r in result['rows']) else 'FAIL_NUMERICAL'
        except BaseException:
            result['status']='FAIL';result['error']=traceback.format_exc()
    result['source_hashes']=pins;result['sources_unchanged']=pins=={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}
    if not result['sources_unchanged']:result['status']='FAIL_SOURCE_DRIFT'
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'output':str(out)}),flush=True)
    if not result['status'].startswith('PASS'):raise SystemExit(1)

if __name__=='__main__':_main()
