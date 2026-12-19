"""Unqualified staged expert-layer wrapper around saved_expert_core.

First-order capture/VJP drivers only: never call within an enclosing autodiff or
compile transform. No selected model, router, optimizer, or trainer is patched.
Caches are immutable-generation, identity-checked and consumed once.

Mac-lane copy (fine3_f7168_k10, iter10): the census shape's E-layer carries two
extra masters (shared_up/shared_down) and the shared-expert branch reads the
normed input, so LAYER_NAMES has ten entries, _prefix also returns the normed
input, capture retains it, and vjp differentiates the shared branch against it
before the prefix VJP folds all three cotangents (normed, latent, weights)
back to (norm/latent_down/router grads, dh). Math per line matches hybrid.py's
E body; the source learner's GPU _main harness is dropped (its make_layer /
job_lock deps are not part of this lane).
"""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CORE_NAMES=('up_A','up_B','dn_A','dn_B')
PREFIX_NAMES=('norm.weight','latent_down.weight','router.gate.weight')
SHARED_NAMES=('shared_up.weight','shared_down.weight')
LAYER_NAMES=(*PREFIX_NAMES,'latent_up.weight',*SHARED_NAMES,*('experts.'+n for n in CORE_NAMES))


def _config(config,mode):
    if mode not in ('global','compact'):raise ValueError('Expected explicit global or compact capacity recipe')
    return (int(config['n_routed_experts']),int(config['num_experts_per_tok']),
            float(config['routed_scaling_factor']),mode)


def _prefix(params,h,beta,config):
    from hybrid import norm,linear,sigmoid_router
    normalized=norm(h,params['norm.weight'])
    latent=linear(normalized,params['latent_down.weight'])
    chosen,weights,target=sigmoid_router(latent,params['router.gate.weight'],beta,
                                         config['num_experts_per_tok'],config['routed_scaling_factor'])
    return normalized,latent,chosen,weights,target


def _suffix(value,weight):
    import mlx.core as mx
    from hybrid import linear
    return linear(value,weight).astype(mx.float32)


def _shared(normalized,up_weight,down_weight,scale):
    # hybrid.py E body, verbatim: dense relu2 MLP on the normed input.
    import mlx.core as mx
    from hybrid import linear
    pre=linear(normalized,up_weight)
    # iter87: bf16 relu2, same form as iter86's routed _activation.
    # pre is a bf16 linear output, so the old fp32 widening was exact
    # and its square exact in fp32 (bf16 significands multiply to
    # <=16 bits); both paths round the exact product once to bf16.
    # Deletes the fp32 intermediates over [4096,4096] in capture and
    # in this function's VJP trace (see structural/check_recovered.py).
    h=mx.square(mx.maximum(pre,0))
    return linear(h,down_weight).astype(mx.float32)*scale


class SavedExpertLayer:
    def __init__(self):self.state='building'

    def metadata(self):
        return dict(state=self.state,generation=self.generation,config_key=self.config_key,
                    saved_core=self.core_metadata,core_payload_bytes=self.core_metadata['cache_payload_bytes'],
                    retained_h_bytes=self.h_bytes,retained_latent_bytes=self.latent_bytes,
                    retained_normalized_bytes=self.normalized_bytes,
                    retained_router_bytes=self.weights_bytes,retained_core_output_bytes=self.output_bytes,
                    extra_array_bytes=self.h_bytes+self.latent_bytes+self.normalized_bytes+self.weights_bytes+self.output_bytes,
                    single_use=True,router_target_from_original_forward_only=True)

    def validate(self,params,h,beta,config,*,generation):
        if self.state!='ready':raise RuntimeError('Saved expert layer is not live: '+self.state)
        if generation!=self.generation:raise ValueError('Update generation changed')
        if h is not self.h or beta is not self.beta:raise ValueError('Layer input/router state identity changed')
        if set(params)!=set(LAYER_NAMES):raise ValueError('Unexpected layer parameter namespace')
        if any(params[n] is not self.params[n] for n in LAYER_NAMES):raise ValueError('Layer master identity changed')
        if _config(config,self.capacity_mode)!=self.config_key:raise ValueError('Layer configuration changed')
        self.core.validate({n:params['experts.'+n] for n in CORE_NAMES},self.latent,self.weights,self.plan,generation)

    def invalidate(self):
        self.state='invalid'
        if hasattr(self,'core'):self.core.invalidate()
        for name in ('core','params','h','beta','normalized','latent','weights','plan','core_output','target'):
            if hasattr(self,name):delattr(self,name)

    def vjp(self,params,h,beta,config,dy,*,generation):
        """Return(input_gradient,all_ten_parameter_gradients); no state update."""
        import mlx.core as mx
        self.validate(params,h,beta,config,generation=generation)
        if dy.shape!=h.shape or dy.dtype!=mx.float32:raise ValueError('Expected FP32 layer-output cotangent')
        self.state='consuming'
        try:
            unused,(dout,dup)=mx.vjp(_suffix,[self.core_output,params['latent_up.weight']],[dy])
            del unused
            mx.async_eval(dout,dup)
            # Shared branch: same dy, retained normed primal. Its normalized
            # cotangent joins the latent/routing cotangents in the prefix VJP
            # below, so dh and the norm gradient sum both consumers exactly as
            # the single-graph body would (MLX addition order may differ in
            # the last ulp from native; shapes/dtypes are identical).
            scale=config.get('shared_expert_output_scale',1.)
            unused,(dnormalized,dsup,dsdn)=mx.vjp(
                lambda n,u,d:_shared(n,u,d,scale),
                [self.normalized,params['shared_up.weight'],params['shared_down.weight']],[dy])
            del unused
            mx.async_eval(dnormalized,dsup,dsdn)
            dlatent,dweights,core_grads=self.core.vjp(
                {n:params['experts.'+n] for n in CORE_NAMES},self.latent,self.weights,self.plan,dout,generation=generation)
            # Return order follows the direct latent edge and routing edge.
            # Native same-recipe component gate must establish exact sum order.
            def prefix(*arrays):
                p=dict(zip(PREFIX_NAMES,arrays[:3]));x=arrays[3]
                normalized,latent,chosen,weights,target=_prefix(p,x,beta,config)
                return normalized,latent,weights
            unused,derivatives=mx.vjp(prefix,[*(params[n] for n in PREFIX_NAMES),h],[dnormalized,dlatent,dweights])
            prefix_grads=dict(zip(PREFIX_NAMES,derivatives[:3]));dh=derivatives[3]
            del unused
            grads={**prefix_grads,'latent_up.weight':dup,
                   'shared_up.weight':dsup,'shared_down.weight':dsdn,
                   **{'experts.'+n:core_grads[n] for n in CORE_NAMES}}
            if set(grads)!=set(params):raise AssertionError('Missing layer gradient')
            mx.async_eval(dh,grads)
            return dh,grads
        finally:self.invalidate()


def capture(layer,params,h,beta,config,*,generation,capacity_mode='global'):
    """Return((delta,zero_aux,original_beta_and_counts),one_use_cache)."""
    import mlx.core as mx
    from bounded_experts import make_plan
    from saved_expert_core_deferred import capture as capture_core
    if set(params)!=set(LAYER_NAMES):raise ValueError('Exact ten-parameter expert layer required')
    if any(v.dtype!=mx.float32 for v in params.values()):raise ValueError('Canonical FP32 masters required')
    key=_config(config,capacity_mode)
    if h.ndim!=2 or h.dtype!=mx.float32 or beta.shape!=(key[0],):raise ValueError('Expected selected FP32 residual input/router state')
    cache=SavedExpertLayer();cache.params=dict(params);cache.h=h;cache.beta=beta
    cache.generation=generation;cache.capacity_mode=capacity_mode;cache.config_key=key
    try:
        normalized,latent,chosen,weights,target=_prefix(params,h,beta,config)
        mx.eval(normalized,latent,chosen,weights,target)
        # Only integer route planning is host-side. Activations/caches stay GPU.
        plan=make_plan(np.asarray(mx.stop_gradient(chosen)),key[0],capacity_mode=capacity_mode,
                       minimum_capacity=64 if capacity_mode=='compact' else 16)
        value,core=capture_core(layer,{n:params['experts.'+n] for n in CORE_NAMES},
                                latent,weights,plan,generation=generation,capture_async_group=4,vjp_async_group=4)
        cache.core=core;cache.normalized=normalized;cache.latent=latent;cache.weights=weights;cache.plan=plan;cache.core_output=value
        delta=_suffix(value,params['latent_up.weight'])+_shared(
            normalized,params['shared_up.weight'],params['shared_down.weight'],
            config.get('shared_expert_output_scale',1.))
        combined=mx.concatenate([target,mx.array(plan.counts.astype(np.int32)).astype(mx.float32)])
        zero=mx.array(0.)
        mx.async_eval(delta,combined,zero)
        cache.target=combined;cache.core_metadata=core.metadata()
        cache.h_bytes=h.nbytes;cache.latent_bytes=latent.nbytes;cache.normalized_bytes=normalized.nbytes;cache.weights_bytes=weights.nbytes;cache.output_bytes=value.nbytes
        cache.state='ready'
        return (delta,zero,combined),cache
    except BaseException:
        cache.invalidate();raise


def _cpu_contract():
    # Selected helpers are referenced directly, not approximated in this file.
    tree=ast.parse((HERE/'hybrid.py').read_text())
    helpers={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
             for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('linear','norm','sigmoid_router')}
    assert len(helpers)==3 and len(set(LAYER_NAMES))==10
    config={'n_routed_experts':96,'num_experts_per_tok':10,'routed_scaling_factor':1.}
    assert _config(config,'compact')==(96,10,1.,'compact')
    try:_config(config,'other')
    except ValueError:pass
    else:raise AssertionError('Invalid capacity recipe accepted')
    return {'status':'PASS_CPU_SOURCE_ONLY','selected_helper_ast_sha256':helpers,
            'parameter_names':list(LAYER_NAMES),'gpu_qualified':False}



if __name__=='__main__':
    print(json.dumps(_cpu_contract(),indent=2))
