"""Lossless ternary transpose storage; expands real FP4 bytes only at dgrad call."""
import types
import torch
import triton
import triton.language as tl

@triton.jit
def _or(a,b):return a|b

@triton.jit
def _pack(SRC,DST,ALPHABET,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    v=tl.load(SRC+i,i<N,other=0).to(tl.uint32)
    a=v&255;b=v>>8
    ca=((a>>1)&1)|((a>>2)&2)|((a>>3)&4)|((a>>4)&8)
    cb=((b>>1)&1)|((b>>2)&2)|((b>>3)&4)|((b>>4)&8)
    tl.store(DST+i,ca|(cb<<4),i<N)
    mask=(1<<(v&15))|(1<<((v>>4)&15))|(1<<((v>>8)&15))|(1<<((v>>12)&15))
    mask=tl.where(i<N,mask,0)
    tl.store(ALPHABET+tl.program_id(0),tl.reduce(mask,0,_or))

@triton.jit
def _unpack(SRC,DST,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    c=tl.load(SRC+i,i<N,other=0).to(tl.uint32);a=c&15;b=c>>4
    va=((a&1)<<1)|((a&2)<<2)|((a&4)<<3)|((a&8)<<4)
    vb=((b&1)<<1)|((b&2)<<2)|((b&4)<<3)|((b&8)<<4)
    tl.store(DST+i,va|(vb<<8),i<N)


def pack_transpose(bank,verify=True):
    if bank.dtype!=torch.uint8 or not bank.is_cuda or not bank.is_contiguous():raise ValueError('contiguous CUDA uint8 FP4 byte bank required')
    if bank.shape[-1]%2:raise ValueError('FP4 byte row must have even length')
    out=torch.empty((*bank.shape[:-1],bank.shape[-1]//2),device=bank.device,dtype=torch.uint8)
    n=out.numel();flags=torch.empty((triton.cdiv(n,1024),),device=bank.device,dtype=torch.int32)
    _pack[(flags.numel(),)](bank.view(torch.uint16),out,flags,n,1024)
    # Untimed setup validation: preserve every nibble, including signed zero.
    mask=0
    for flag in torch.unique(flags).cpu().tolist():mask|=flag
    alphabet=[i for i in range(16) if mask&(1<<i)]
    if mask & ~sum(1<<i for i in (0,2,8,10)):
        raise ValueError(f'FP4 bank contains non-ternary nibble alphabet {alphabet}')
    if verify and not torch.equal(expand_transpose(out),bank):raise AssertionError('lossless transpose round trip failed')
    return out,alphabet


def expand_transpose(compact):
    out=torch.empty((*compact.shape[:-1],compact.shape[-1]*2),device=compact.device,dtype=torch.uint8)
    _unpack[(triton.cdiv(compact.numel(),1024),)](compact,out.view(torch.uint16),compact.numel(),1024)
    return out


def resident_base_bytes(backends,include_scale_cache=False):
    """Unique base storage without lazy properties; accepts one backend or iterable.

    Default matches the historical base-weight census. Optional runtime SF cache
    accounting requires passing ALL backends together so shared caches deduplicate.
    """
    if hasattr(backends,'bases'):backends=[backends]
    tensors=[]
    for backend in backends:
        for base in backend.bases:tensors.extend(v for v in vars(base).values() if isinstance(v,torch.Tensor))
        for name in ('native_transpose_banks','compact_transpose_banks'):
            tensors.extend(getattr(backend,name,{}).values())
        if include_scale_cache:
            for projection in backend.projections.values():
                tensors.extend(v for v in vars(projection).values() if isinstance(v,torch.Tensor))
    stores={}
    for t in tensors:
        s=t.untyped_storage();stores[(str(t.device),s.data_ptr())]=s.nbytes()
    return sum(stores.values())


def install_compact_dgrad_backend(backend,verify=True):
    """Requires native backend; destructive untimed conversion, explicit opt-in.

    The returned previous bound method cannot execute after conversion (its FP4
    banks have been released). Reconstruct from expansion before rollback.
    External references to old banks must also be dropped by the caller.
    """
    if hasattr(backend,'compact_transpose_banks'):raise ValueError('compact backend already installed')
    if not hasattr(backend,'native_transpose_banks'):raise ValueError('install qualified native backend first')
    from .dense_batched import dense_dgrad_native_batched
    previous=backend.backward
    compact={};alphabets={};original_bytes=sum(t.numel() for t in backend.native_transpose_banks.values())
    for which in ('up','dn'):
        compact[which],alphabets[which]=pack_transpose(backend.native_transpose_banks[which],verify)
    for which in ('up','dn'):
        # Validate both banks before changing any references.
        # No lazy property access after this point: that would regenerate FP4.
        for base in backend.bases:setattr(base,'_'+which+'T_packed',None)
        backend.transposes.pop(which,None)
        del backend.native_transpose_banks[which]
    del backend.native_transpose_banks
    backend.compact_transpose_banks=compact
    backend.compact_dgrad_metadata=dict(encoding='lossless 2-bit ternary transpose code, not FP4',
        alphabets=alphabets,original_transpose_bytes=original_bytes,
        compact_transpose_bytes=sum(t.numel() for t in compact.values()),
        decode_scratch_bytes=max(t.numel()*2 for t in compact.values()))
    def backward(self,dy,counts,which,step):
        fp4=expand_transpose(self.compact_transpose_banks[which])
        seed=(0x13579BDF+step*1000003+self.first_expert_id*1009+(which=='dn')*17)&0xffffffff
        # Qualified dgrad kernels/activation quantization/SR seeds are unchanged.
        return dense_dgrad_native_batched(dy,fp4,self.dims[which][1],self.alphas[which],seed)
    backend.backward=types.MethodType(backward,backend)
    return previous
