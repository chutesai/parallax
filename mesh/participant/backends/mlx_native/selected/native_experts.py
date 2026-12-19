"""First-order fine3 native projections; exact fallbacks remain explicit."""
from pathlib import Path
import sys,types


def extension(name):
    root=Path(__file__).resolve().parent/'native/lib'
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    return __import__(name)


def dgrad(projection,ids):
    import mlx.core as mx
    import saved_expert_core_deferred as selected
    fallback=selected._dgrad(projection,ids)
    def run(dy):
        # Apply only to the down projection. Large buckets keep the original
        # path until the fine3 microbench justifies extending this interval.
        if not projection.jit_transpose or not (64<=dy.shape[1]<=128):return fallback(dy)
        return extension('_nax_direct_nn').apply(mx.contiguous(dy),
                    mx.contiguous(projection.words[ids]),
                    mx.contiguous(projection.scales[ids]),
                    mx.contiguous(projection.biases[ids]),mx.default_stream(mx.gpu))
    def joined(dy,m,du,a):
        if not projection.jit_transpose or not (64<=dy.shape[1]<=128):return None
        return extension('_nax_indexed_nn_join').apply(
            mx.contiguous(dy),projection.words,projection.scales,projection.biases,
            ids,mx.contiguous(du),mx.contiguous(a),mx.contiguous(m),mx.default_stream(mx.gpu))
    run.joined=joined
    return run


def join_activation(m,a,b,dy,frozen_dgrad,saved_shape_value,u):
    import mlx.core as mx
    import saved_expert_core_deferred as selected
    if not hasattr(frozen_dgrad,'joined') or not 64<=dy.shape[1]<=128:
        return selected._join_activation_vjp(m,a,b,dy,frozen_dgrad,saved_shape_value,u)
    at=a.astype(mx.bfloat16).swapaxes(-1,-2)
    bt=b.astype(mx.bfloat16).swapaxes(-1,-2)
    x=mx.square(m)
    gb=(u.swapaxes(-1,-2)@dy).swapaxes(-1,-2).astype(mx.float32)
    du=dy@bt.swapaxes(-1,-2)
    ga=(x.swapaxes(-1,-2)@du).swapaxes(-1,-2).astype(mx.float32)
    joined=frozen_dgrad.joined(dy,m,du,at)
    if joined is None:return selected._join_activation_vjp(m,a,b,dy,frozen_dgrad,saved_shape_value,u)
    return joined,ga,gb


def attach(cache):
    import saved_expert_core_deferred as selected
    class NativeCore(selected.SavedExpertCore):
        def vjp(self,*args,**kwargs):
            fn=selected.SavedExpertCore.vjp
            local=types.FunctionType(fn.__code__,{**fn.__globals__,'_dgrad':dgrad,'_join_activation_vjp':join_activation},
                                     fn.__name__,fn.__defaults__,fn.__closure__)
            local.__kwdefaults__=fn.__kwdefaults__
            return local(self,*args,**kwargs)
    cache.__class__=NativeCore
    return cache


def capture_layer(*args,**kwargs):
    import saved_expert_layer
    layer=args[0]
    old=getattr(layer,'native_fused',False)
    layer.native_fused=True
    try: result,cache=saved_expert_layer.capture(*args,**kwargs)
    finally: layer.native_fused=old
    attach(cache.core)
    return result,cache


def fused_up(projection,ids,x,u,b):
    import mlx.core as mx
    return extension('_nax_indexed_nt_lora_v1').apply(
        mx.contiguous(x),projection.words,projection.scales,projection.biases,
        ids,mx.contiguous(u),mx.contiguous(b),mx.default_stream(mx.gpu))
