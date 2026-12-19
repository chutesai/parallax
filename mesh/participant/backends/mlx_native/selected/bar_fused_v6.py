"""Unqualified v6: exact native source fold fused with weighted products only.

RMS, scores and softmax are the unchanged v5 expressions. The source reduction
fuses products only on explicitly admitted geometry; other cases use native.
The v4 backward stays unchanged.
Backward reuses v4 pointwise fusion with native reductions; it MUST pass exact
native component gates before use. No selected runtime edits or quality claim.
"""
from functools import lru_cache

def native_order_forward(values,norm,proj):
 import mlx.core as mx
 from bar_fused_v4 import _kernels
 s,t,d=values.shape;n=values.size
 if n>=2**32:raise ValueError('Metal uint indexing bound exceeded')
 q=norm*proj.reshape(-1)
 denominator=mx.mean(mx.square(values),axis=-1,keepdims=True)+1e-6
 radius=mx.rsqrt(denominator)
 score_kernel,_,_=_kernels()
 terms=score_kernel(inputs=[values,radius,q],template=[('N',n),('D',d),('T',t)],grid=(n,1,1),threadgroup=(256,1,1),output_shapes=[values.shape],output_dtypes=[mx.float32])[0]
 scores=mx.sum(terms,axis=-1)
 weights=mx.softmax(scores,axis=0)
 # Native multiplication produces FP32 rounded products before native S sum.
 return _weighted_reduce(values,weights)

@lru_cache(maxsize=1)
def _primitive():
 import mlx.core as mx
 from bar_fused_v4 import native_order_backward
 @mx.custom_function
 def apply(values,norm,proj):
  return native_order_forward(values,norm,proj)
 @apply.vjp
 def backward(primals,cotangent,output):
  return native_order_backward(*primals,cotangent)
 return apply

# Mac-lane adaptation (fine3_f7168_k10, iter11): the only delta from the
# qualified source file. This shape's BAR fan-in reaches 10 sources (layers
# 41-43 and the final head BAR; boundary_plan with block=5 over 44 layers),
# outside v6's exact 2..9 scope. Inadmissible geometry falls back to the
# native hybrid.bar expression verbatim (autodiff-differentiable, exactly
# the pre-iter11 math) instead of raising; admissible calls are unchanged.
def _native_bar(sources,p):
 import mlx.core as mx
 if len(sources)==1:return sources[0]
 values=mx.stack(sources)
 q=p['norm.weight']*p['proj.weight'].reshape(-1)
 scores=mx.sum(values*mx.rsqrt(mx.mean(mx.square(values),axis=-1,keepdims=True)+1e-6)*q,axis=-1)
 return mx.sum(values*mx.softmax(scores,axis=0)[...,None],axis=0)

def bar(sources,p):
 import mlx.core as mx
 if len(sources)==1:return sources[0]
 shape=sources[0].shape
 n=p['norm.weight'];q=p['proj.weight']
 admissible=(2<=len(sources)<=9 and len(shape)==2
  and all(x.shape==shape and x.dtype==mx.float32 for x in sources)
  and min(shape)>=1 and n.shape==(shape[1],) and q.size==shape[1]
  and n.dtype==mx.float32 and q.dtype==mx.float32)
 if not admissible:return _native_bar(sources,p)
 return _primitive()(mx.stack(sources),n,q)

# Native MLX0.32.2 col_reduce_small: x32, y=min(S,8), four columns/x-thread.
# A single output owner reproduces the exact arithmetic DAG, including initial
# +0 on every lane partial and Sum::operator(input, accumulator) argument order.
WEIGHTED_SOURCE = r'''
 uint i=thread_position_in_grid.x;
 if(i>=OUT)return;
 uint t=i/D;
 float partials[8];
 for(uint lane=0;lane<Y;++lane){
  float acc=0.f;
  for(uint src=lane;src<S;src+=Y){
   float product=values[src*OUT+i]*weights[src*T+t];
   acc=product+acc;
  }
  partials[lane]=acc;
 }
 float acc=partials[0];
 for(uint lane=1;lane<Y;++lane)acc=partials[lane]+acc;
 output[i]=acc;
'''

def supports_geometry(s,t,d,mlx_version):
 # Selected Metal MLX0.32.2, row-contiguous FP32 stack/products; native x32
 # and y<=8. D/T tail/general dispatches deliberately fall back to native.
 return (mlx_version=='0.32.2' and 2<=s<=9 and d==2048 and t>=16
         and (t*d)%128==0 and s*t*d<2**31)

@lru_cache(maxsize=1)
def _weighted_kernel():
 import mlx.core as mx
 from bar_fused_v4 import HEADER
 return mx.fast.metal_kernel(name='sparknet_bar_v6_weighted_native_source',
  input_names=['values','weights'],output_names=['output'],
  source=WEIGHTED_SOURCE,header=HEADER,compile_options={'math_mode':'safe'})

@lru_cache(maxsize=1)
def _mlx_version():
 from importlib.metadata import version
 return version('mlx')

def _weighted_reduce(values,weights):
 import mlx.core as mx
 s,t,d=values.shape
 if not supports_geometry(s,t,d,_mlx_version()):
  return mx.sum(values*weights[...,None],axis=0)
 return _weighted_kernel()(inputs=[values,weights],
  template=[('S',s),('T',t),('D',d),('OUT',t*d),('Y',min(s,8))],
  grid=(t*d,1,1),threadgroup=(256,1,1),
  output_shapes=[(t,d)],output_dtypes=[mx.float32])[0]
