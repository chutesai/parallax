"""Fused causal GDN2 matrices and custom VJP, with FP32 chunk state solves."""
import mlx.core as mx

_pair_forward=mx.fast.metal_kernel(name='sparknet_gdn2_pair_forward',input_names=['q','k','decay','erase'],output_names=['lower','query'],source=r'''
    uint group=threadgroup_position_in_grid.x;
    uint lane=thread_index_in_simdgroup;
    uint row=group%C, bh=group/C;
    float qrow[D/32], ek[D/32], product[D/32];
    for(uint z=0;z<D/32;++z){
        uint d=lane+32*z,off=(bh*C+row)*D+d;
        qrow[z]=q[off];ek[z]=erase[off]*k[off];product[z]=1.f;
    }
    for(int j=int(row);j>=0;--j){
        float ag=0.f,al=0.f;
        for(uint z=0;z<D/32;++z){
            uint off=(bh*C+uint(j))*D+lane+32*z;
            float p=product[z]*k[off];
            ag+=qrow[z]*p;al+=ek[z]*p;
            product[z]*=decay[off];
        }
        ag=simd_sum(ag);al=simd_sum(al);
        if(lane==0){uint out=(bh*C+row)*C+uint(j);query[out]=ag;lower[out]=(uint(j)<row)?al:0.f;}
    }
    for(uint j=row+1+lane;j<C;j+=32){uint out=(bh*C+row)*C+j;query[out]=0.f;lower[out]=0.f;}
''')

_pair_backward=mx.fast.metal_kernel(name='sparknet_gdn2_pair_backward',input_names=['q','k','decay','erase','glower','gquery'],output_names=['gq','gk','glog','ge'],source=r'''
    uint id=thread_position_in_grid.x;
    if(id>=BH*D)return;
    uint bh=id/D,d=id%D;
    float dq[C],dk[C],de[C],range[C+1];
    for(uint i=0;i<C;++i){dq[i]=0.f;dk[i]=0.f;de[i]=0.f;range[i]=0.f;}range[C]=0.f;
    for(uint i=0;i<C;++i){
        uint ri=(bh*C+i)*D+d;
        float qi=q[ri],ki=k[ri],ei=erase[ri],product=1.f;
        for(int j=int(i);j>=0;--j){
            uint cj=(bh*C+uint(j))*D+d,m=(bh*C+i)*C+uint(j);
            float gg=gquery[m],gl=(uint(j)<i)?glower[m]:0.f,kj=k[cj];
            float row_grad=gg*qi+gl*ei*ki;
            dq[i]+=gg*product*kj;
            dk[i]+=gl*ei*product*kj;
            de[i]+=gl*ki*product*kj;
            dk[j]+=row_grad*product;
            if(uint(j)<i){float contribution=row_grad*product*kj;range[j+1]+=contribution;range[i+1]-=contribution;}
            product*=decay[cj];
        }
    }
    float carry=0.f;
    for(uint i=0;i<C;++i){uint out=(bh*C+i)*D+d;carry+=range[i];gq[out]=dq[i];gk[out]=dk[i];ge[out]=de[i];glog[out]=carry;}
''')


def pair_matrices(q,k,g,e):
    b,h,c,d=q.shape
    if d%32:raise ValueError('Metal GDN2 head_dim must be a multiple of 32')
    @mx.custom_function
    def apply(q,k,g,e):
        return tuple(_pair_forward(inputs=[q,k,mx.exp(g),e],template=[('D',d),('C',c)],grid=(b*h*c*32,1,1),threadgroup=(32,1,1),output_shapes=[(b,h,c,c)]*2,output_dtypes=[mx.float32]*2))
    @apply.vjp
    def vjp(primals,cotangents,outputs):
        q,k,g,e=primals;gl,gq=cotangents
        return tuple(_pair_backward(inputs=[q,k,mx.exp(g),e,gl,gq],template=[('D',d),('C',c),('BH',b*h)],grid=(b*h*d,1,1),threadgroup=(128,1,1),output_shapes=[q.shape]*4,output_dtypes=[mx.float32]*4))
    return apply(q,k,g,e)


def gdn2_scan_log_metal(q,k,v,log_decay,erase,write,initial_state=None,*,chunk_size=64,return_state=False):
    """Raw log-decay API, with fused matrix precomputation and manual exact VJP.

    Head dimension must be a multiple of 32. Finite nonpositive log-decays are required.
    q must already contain its normalization and 1/sqrt(D) scale.
    """
    if q.ndim!=3 or any(z.shape!=q.shape for z in (k,v,log_decay,erase,write)):
        raise ValueError('Expected matching [T,H,D] tensors')
    t,h,d=q.shape;c=chunk_size
    if c<1 or d%32:raise ValueError('Positive chunk size and head_dim divisible by32 required')
    state=mx.zeros((h,d,d),dtype=mx.float32) if initial_state is None else initial_state.astype(mx.float32)
    if state.shape!=(h,d,d):raise ValueError('initial_state must be [H,D,D]')
    if t==0:
        out=mx.zeros(q.shape,dtype=mx.float32)
        return (out,state) if return_state else out
    b=(t+c-1)//c;pad=b*c-t
    arrays=[]
    for x in (q,k,v,log_decay,erase,write):
        x=x.astype(mx.float32)
        if pad:x=mx.pad(x,((0,pad),(0,0),(0,0)))
        arrays.append(mx.transpose(x.reshape(b,c,h,d),(0,2,1,3)))
    q,k,v,g,e,w=arrays
    lower,query=pair_matrices(q,k,g,e)
    prefix=mx.exp(mx.cumsum(g,axis=2))
    reversed_prefix=mx.cumsum(mx.flip(g,axis=2),axis=2)
    reverse_exclusive=mx.concatenate([mx.zeros((b,h,1,d),dtype=mx.float32),reversed_prefix[:,:,:-1,:]],axis=2)
    suffix=mx.exp(mx.flip(reverse_exclusive,axis=2))
    ekp=e*k*prefix;qp=q*prefix;endk=k*suffix;wv=w*v
    from .stable_solve import solve
    @mx.custom_function
    def propagate(lower,query,ekp,qp,endk,wv,p,state):
        outputs=[]
        for i in range(b):
            u=solve(lower[i],wv[i]-ekp[i]@state)
            outputs.append(qp[i]@state+query[i]@u)
            state=p[i,:,:,None]*state+mx.swapaxes(endk[i],-1,-2)@u
        return mx.stack(outputs),state
    @propagate.vjp
    def propagate_vjp(primals,cotangents,outputs):
        lower,query,ekp,qp,endk,wv,p,state=primals
        gy,gs=cotangents
        # Recompute only innovations and chunk-boundary states. Crucially,
        # gradients of each sliced bank are stacked once; no repeated full-bank
        # SliceUpdate/scatter gradients from an autodiff loop over chunks.
        states=[];innovations=[]
        for i in range(b):
            states.append(state)
            u=solve(lower[i],wv[i]-ekp[i]@state)
            innovations.append(u)
            state=p[i,:,:,None]*state+mx.swapaxes(endk[i],-1,-2)@u
        banks=[[] for _ in range(7)]
        for i in range(b-1,-1,-1):
            state=states[i];u=innovations[i];go=gy[i]
            gu=mx.swapaxes(query[i],-1,-2)@go+endk[i]@gs
            gr=solve(lower[i],gu,reverse=True)
            grads=(
                -(gr@mx.swapaxes(u,-1,-2)),
                go@mx.swapaxes(u,-1,-2),
                -(gr@mx.swapaxes(state,-1,-2)),
                go@mx.swapaxes(state,-1,-2),
                u@mx.swapaxes(gs,-1,-2),
                gr,
                mx.sum(gs*state,axis=-1),
            )
            for bank,gpart in zip(banks,grads):bank.append(gpart)
            gs=mx.swapaxes(qp[i],-1,-2)@go+p[i,:,:,None]*gs-mx.swapaxes(ekp[i],-1,-2)@gr
        return (*[mx.stack(parts[::-1]) for parts in banks],gs)
    out,state=propagate(lower,query,ekp,qp,endk,wv,prefix[:,:,-1,:],state)
    out=mx.transpose(out,(0,2,1,3)).reshape(b*c,h,d)[:t]
    return (out,state) if return_state else out
