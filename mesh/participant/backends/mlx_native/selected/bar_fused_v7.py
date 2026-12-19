"""Unqualified v7: fused q terms and native-order radius-gradient row reduction.

RMS, scores and softmax are the unchanged v5 expressions. The source reduction
fuses products only on explicitly admitted geometry; other cases use native.
One backward intermediate is eliminated on admitted row geometry; other
backward geometry falls back to the qualified v4 implementation.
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
 # Global native_order_backward below uses the isolated v7 row fusion.
 @mx.custom_function
 def apply(values,norm,proj):
  return native_order_forward(values,norm,proj)
 @apply.vjp
 def backward(primals,cotangent,output):
  return native_order_backward(*primals,cotangent)
 return apply

def bar(sources,p):
 import mlx.core as mx
 if len(sources)==1:return sources[0]
 if not 2<=len(sources)<=9:raise ValueError('Scope requires 2..9 sources')
 shape=sources[0].shape
 if len(shape)!=2 or any(x.shape!=shape or x.dtype!=mx.float32 for x in sources):raise ValueError('Matching FP32 [T,D] sources required')
 n=p['norm.weight'];q=p['proj.weight'];t,d=shape
 if min(t,d)<1 or n.shape!=(d,) or q.size!=d or n.dtype!=mx.float32 or q.dtype!=mx.float32:raise ValueError('FP32 BAR weights required')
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

# Native D2048 row_reduce_simple:512 threads,4 adjacent values/thread,
# 4 output rows/group, simd_sum perwarp then simd_sum of16partials+16zeros.
QR_REDUCE = r'''
 uint tid=thread_position_in_threadgroup.x;
 uint warp=tid/32,lane=tid%32;
 uint row0=threadgroup_position_in_grid.x*4;
 threadgroup float partials[64];
 float totals[4];
 for(uint j=0;j<4;++j)totals[j]=0.f;
 for(uint j=0;j<4;++j){
  uint row=row0+j;
  float r=radius[row],g=ds[row];
  for(uint k=0;k<4;++k){
   uint d=tid*4+k;uint offset=row*2048+d;
   float x=values[offset];
   float normalized=x*r;
   qterms[offset]=normalized*g;
   float dnormalized=q[d]*g;
   float product=x*dnormalized;
   totals[j]=product+totals[j];
  }
 }
 for(uint j=0;j<4;++j){
  totals[j]=simd_sum(totals[j]);
  if(lane==0)partials[warp*4+j]=totals[j];
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint j=0;j<4;++j){
  float v=(tid<16)?partials[tid*4+j]:0.f;
  float total=simd_sum(v);
  if(tid==0)dradius[row0+j]=total;
 }
'''

def supports_backward_geometry(s,t,d,mlx_version):
 return (mlx_version=='0.32.2' and 2<=s<=9 and d==2048
         and s*t>=32 and (s*t)%4==0 and s*t*d<2**31)

@lru_cache(maxsize=1)
def _qr_reduce_kernel():
 import mlx.core as mx
 from bar_fused_v4 import HEADER
 return mx.fast.metal_kernel(name='sparknet_bar_v7_qterms_native_radius_reduce',
  input_names=['values','radius','q','ds'],output_names=['qterms','dradius'],
  source=QR_REDUCE,header=HEADER,compile_options={'math_mode':'safe'})

def native_order_backward(values,norm,proj,dy):
 import mlx.core as mx
 from bar_fused_v4 import _kernels,native_order_backward as fallback
 s,t,d=values.shape;n=values.size
 if not supports_backward_geometry(s,t,d,_mlx_version()):
  return fallback(values,norm,proj,dy)
 q=norm*proj.reshape(-1)
 denominator=mx.mean(mx.square(values),axis=-1,keepdims=True)+1e-6
 radius=mx.rsqrt(denominator)
 score_kernel,_,dx_kernel=_kernels()
 def launch(kernel,inputs,count):
  return kernel(inputs=inputs,template=[('N',n),('D',d),('T',t)],grid=(n,1,1),threadgroup=(256,1,1),output_shapes=[values.shape]*count,output_dtypes=[mx.float32]*count)
 score_terms=launch(score_kernel,[values,radius,q],1)[0]
 scores=mx.sum(score_terms,axis=-1)
 weights=mx.softmax(scores,axis=0)
 da=mx.sum(values*dy,axis=-1)
 _,softmax_grad=mx.vjp(lambda a:mx.softmax(a,axis=0),[scores],[da])
 ds=softmax_grad[0][...,None]
 qterms,dradius=_qr_reduce_kernel()(inputs=[values,radius,q,ds],
  grid=((s*t//4)*512,1,1),threadgroup=(512,1,1),
  output_shapes=[values.shape,(s,t,1)],output_dtypes=[mx.float32,mx.float32])
 dq=mx.sum(qterms,axis=(0,1))
 ddenominator=(-.5*dradius)*(radius/denominator)
 dsquare=(mx.array(1.,mx.float32)/d)*ddenominator
 dx=launch(dx_kernel,[values,radius,q,ds,dsquare,weights,dy],1)[0]
 return dx,dq*proj.reshape(-1),(dq*norm).reshape(proj.shape)
