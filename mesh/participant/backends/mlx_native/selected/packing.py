"""Lossless2-bit transpose packing on AppleGPU for transient dgrad weights."""
import mlx.core as mx

_transpose=mx.fast.metal_kernel(name='sparknet_ternary_transpose2',input_names=['words'],output_names=['out'],source=r'''
    uint i=thread_position_in_grid.x;
    if(i>=EXPERTS*K*(M/16))return;
    uint e=i/(K*(M/16)), rem=i%(K*(M/16));
    uint k=rem/(M/16), block=rem%(M/16);
    uint packed=0;
    for(uint j=0;j<16;++j){
        uint original=words[(e*M+block*16+j)*(K/16)+k/16];
        uint code=(original>>(2*(k%16)))&3;
        packed|=code<<(2*j);
    }
    out[i]=packed;
''')


# iter134: threadgroup-tiled form of the same bit transpose. The scalar
# kernel above reads each input word 16 times (once per 2-bit code it
# contributes to), scattered a full row apart; the tiled kernel loads each
# word of a 64x64 (row x k-element) tile exactly once, unpacks it into
# threadgroup memory, and packs each output word from the tile. Output
# bits are identical by construction: out[e,k,m//16] holds codes
# (m+j,k) at bit 2*j in both kernels.
_transpose_tiled134=mx.fast.metal_kernel(name='sparknet_ternary_transpose2_tiled134',input_names=['words'],output_names=['out'],source=r'''
    threadgroup uchar tile[4160];
    uint tg=threadgroup_position_in_grid.x;
    uint tid=thread_position_in_threadgroup.x;
    uint kt=tg%(K/64), rem=tg/(K/64);
    uint mt=rem%(M/64), e=rem/(M/64);
    uint r=tid>>2, w=tid&3;
    uint word=words[((e*M+mt*64+r)*(K/16))+kt*4+w];
    for(uint s=0;s<16;++s)tile[r*65+w*16+s]=(uchar)((word>>(2*s))&3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint kk=tid>>2, mw=tid&3;
    uint packed=0;
    for(uint j=0;j<16;++j)packed|=(uint)tile[(mw*16+j)*65+kk]<<(2*j);
    out[((e*K+kt*64+kk)*(M/16))+mt*4+mw]=packed;
''')


def transpose2(words):
    e,m,kwords=words.shape;k=kwords*16
    if m%64==0 and k%64==0:
        return _transpose_tiled134(inputs=[words],template=[('M',m),('K',k)],
                       grid=(e*(m//64)*(k//64)*256,1,1),threadgroup=(256,1,1),
                       output_shapes=[(e,k,m//16)],output_dtypes=[mx.uint32])[0]
    return _transpose(inputs=[words],template=[('EXPERTS',e),('M',m),('K',k)],
                       grid=(e*k*(m//16),1,1),threadgroup=(256,1,1),
                       output_shapes=[(e,k,m//16)],output_dtypes=[mx.uint32])[0]


# iter146: gather form of the iter134 tiled transpose. The dn dgrad's
# qualified branch runs transpose2(words[expert_ids]), and the
# words[ids] gather materializes a contiguous copy of the bucket's
# packed words (352 MB per layer across buckets) only for the
# transpose to read once. This kernel is the tiled kernel with the
# gather folded into its single word load: local expert e reads bank
# slab ids[e]. Every other index is iter134's verbatim, so the output
# is transpose2(words[ids]) bit-for-bit (check_transpose146).
_transpose_gather_tiled146=mx.fast.metal_kernel(name='sparknet_ternary_transpose2_gather_tiled146',input_names=['words','ids'],output_names=['out'],source=r'''
    threadgroup uchar tile[4160];
    uint tg=threadgroup_position_in_grid.x;
    uint tid=thread_position_in_threadgroup.x;
    uint kt=tg%(K/64), rem=tg/(K/64);
    uint mt=rem%(M/64), e=rem/(M/64);
    uint se=(uint)ids[e];
    uint r=tid>>2, w=tid&3;
    uint word=words[((se*M+mt*64+r)*(K/16))+kt*4+w];
    for(uint s=0;s<16;++s)tile[r*65+w*16+s]=(uchar)((word>>(2*s))&3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint kk=tid>>2, mw=tid&3;
    uint packed=0;
    for(uint j=0;j<16;++j)packed|=(uint)tile[(mw*16+j)*65+kk]<<(2*j);
    out[((e*K+kt*64+kk)*(M/16))+mt*4+mw]=packed;
''')


def transpose2_gather(words,ids):
    e=ids.size;m,kwords=words.shape[1],words.shape[2];k=kwords*16
    if m%64==0 and k%64==0:
        return _transpose_gather_tiled146(inputs=[words,ids],template=[('M',m),('K',k)],
                       grid=(e*(m//64)*(k//64)*256,1,1),threadgroup=(256,1,1),
                       output_shapes=[(e,k,m//16)],output_dtypes=[mx.uint32])[0]
    return transpose2(words[ids])
