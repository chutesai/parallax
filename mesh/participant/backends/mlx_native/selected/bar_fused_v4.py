"""Unqualified v4: fuse ONLY pointwise parts of qualified v3 backward.

Reduction shapes, softmax VJP graph, denominator operations, scalar mean
normalizer and final query parameter products remain native. Three safe Metal
kernels replace pointwise graph segments. No reassociation or contraction is
allowed. Exact v3 output/gradient bits are a prospective gate, not a claim.
"""
from functools import lru_cache
HEADER='#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n'
SCORE=r'''
 uint i=thread_position_in_grid.x;
 if(i>=N)return;
 uint d=i%D;uint st=i/D;
 float normalized=values[i]*radius[st];
 score_terms[i]=normalized*q[d];
'''
TERMS=r'''
 uint i=thread_position_in_grid.x;
 if(i>=N)return;
 uint d=i%D;uint st=i/D;
 float normalized=values[i]*radius[st];
 qterms[i]=normalized*ds[st];
 float dnormalized=q[d]*ds[st];
 rterms[i]=values[i]*dnormalized;
'''
DX=r'''
 uint i=thread_position_in_grid.x;
 if(i>=N)return;
 uint d=i%D;uint st=i/D;uint t=st%T;
 float direct=weights[st]*dy[t*D+d];
 float dnormalized=q[d]*ds[st];
 float via_normalized=radius[st]*dnormalized;
 float twice=2.f*dsquare[st];
 float via_square=values[i]*twice;
 float partial=direct+via_normalized;
 dx[i]=partial+via_square;
'''
@lru_cache(maxsize=1)
def _kernels():
 import mlx.core as mx
 def make(name,inputs,outputs,source):
  return mx.fast.metal_kernel(name=name,input_names=inputs,output_names=outputs,source=source,header=HEADER,compile_options={'math_mode':'safe'})
 return (make('sparknet_bar_v4_score',['values','radius','q'],['score_terms'],SCORE),
         make('sparknet_bar_v4_terms',['values','radius','q','ds'],['qterms','rterms'],TERMS),
         make('sparknet_bar_v4_dx',['values','radius','q','ds','dsquare','weights','dy'],['dx'],DX))

def native_order_backward(values,norm,proj,dy):
 import mlx.core as mx
 s,t,d=values.shape;n=values.size
 if n>=2**32:raise ValueError('Metal uint indexing bound exceeded')
 q=norm*proj.reshape(-1)
 denominator=mx.mean(mx.square(values),axis=-1,keepdims=True)+1e-6
 radius=mx.rsqrt(denominator)
 score_kernel,terms_kernel,dx_kernel=_kernels()
 def launch(kernel,inputs,count):
  return kernel(inputs=inputs,template=[('N',n),('D',d),('T',t)],grid=(n,1,1),threadgroup=(256,1,1),output_shapes=[values.shape]*count,output_dtypes=[mx.float32]*count)
 score_terms=launch(score_kernel,[values,radius,q],1)[0]
 scores=mx.sum(score_terms,axis=-1)
 weights=mx.softmax(scores,axis=0)
 da=mx.sum(values*dy,axis=-1)
 _,softmax_grad=mx.vjp(lambda a:mx.softmax(a,axis=0),[scores],[da])
 ds=softmax_grad[0][...,None]
 qterms,rterms=launch(terms_kernel,[values,radius,q,ds],2)
 dq=mx.sum(qterms,axis=(0,1))
 dradius=mx.sum(rterms,axis=-1,keepdims=True)
 ddenominator=(-.5*dradius)*(radius/denominator)
 dsquare=(mx.array(1.,mx.float32)/d)*ddenominator
 dx=launch(dx_kernel,[values,radius,q,ds,dsquare,weights,dy],1)[0]
 return dx,dq*proj.reshape(-1),(dq*norm).reshape(proj.shape)

@lru_cache(maxsize=1)
def _primitive():
 import mlx.core as mx
 import bar_fused_v2
 @mx.custom_function
 def apply(values,norm,proj):
  return bar_fused_v2._primitive(*values.shape)(values,norm,proj)[0]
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
