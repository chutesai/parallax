"""Unit triangular substitution, avoiding Neumann-series cancellation.

Each thread owns one RHS column and its C computed rows. Only the strictly
lower triangle is read. Reverse mode solves the transposed original matrix.
Used inside metal_scan_stable's manually differentiated propagation primitive;
this helper itself must not be differentiated independently.
"""
import mlx.core as mx
_kernel=mx.fast.metal_kernel(name='sparknet_gdn2_stable_unit_triangular',input_names=['lower','rhs'],output_names=['out'],source=r'''
 uint id=thread_position_in_grid.x;
 if(id>=H*D)return;
 uint h=id/D,d=id%D;
 float solved[C];
 for(uint step=0;step<C;++step){
   uint row=REVERSE?(C-1-step):step;
   float value=rhs[(h*C+row)*D+d];
   for(uint prev=0;prev<step;++prev){
     uint j=REVERSE?(C-1-prev):prev;
     uint index=REVERSE?((h*C+j)*C+row):((h*C+row)*C+j);
     value-=lower[index]*solved[prev];
   }
   solved[step]=value;
   out[(h*C+row)*D+d]=value;
 }
''')

def solve(lower,rhs,*,reverse=False):
 h,c,d=rhs.shape
 if lower.shape!=(h,c,c):raise ValueError('Unit triangular solve shape mismatch')
 if rhs.dtype!=mx.float32 or lower.dtype!=mx.float32:raise ValueError('FP32 operands required')
 return _kernel(inputs=[lower,rhs],template=[('H',h),('C',c),('D',d),('REVERSE',bool(reverse))],grid=(h*d,1,1),threadgroup=(128,1,1),output_shapes=[rhs.shape],output_dtypes=[mx.float32])[0]
