"""One authoritative packed base and a bounded derived forward cache.

Re-encoding is lossless. Dgrad reads the canonical axes with unchanged FP32
scales, SR seed and MMA order. No dense or transposed bank remains resident.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _transpose(SRC, DST, N: tl.constexpr, K: tl.constexpr, EXPERT, BLOCK: tl.constexpr):
    # Native compact transpose uses 00=+0, 01=+1, 10=-0, 11=-1;
    # main logical storage uses 00=0, 01=+1, 10=-1.
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    k = i//(N//4)
    n = (i % (N//4))*4
    packed = tl.full((BLOCK,), 0, tl.uint32)
    for lane in range(4):
        source = EXPERT*N*K+(n+lane)*K+k
        raw = tl.load(SRC+source//4, i < K*(N//4), other=0).to(tl.uint32)
        code = (raw >> ((source % 4)*2)) & 3
        native = tl.where(code == 2, 3, code)
        packed |= native << (lane*2)
    tl.store(DST+i, packed.to(tl.uint8), i < K*(N//4))


@triton.jit
def _transpose_tiled(SRC, DST, N: tl.constexpr, K: tl.constexpr, EXPERT,
                     BN: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0)*BN+tl.arange(0, BN)
    k = tl.program_id(1)*BK+tl.arange(0, BK)
    # Read neighboring original-axis bytes together. The previous gather
    # traversed N first with a K-byte stride for every output byte.
    raw = tl.load(SRC+EXPERT*(N*K//4)+n[:, None]*(K//4)+k[None, :]//4,
                  (n[:, None] < N) & (k[None, :] < K), other=0).to(tl.uint32)
    code = (raw >> ((k[None, :] % 4)*2)) & 3
    native = tl.where(code == 2, 3, code)
    words = tl.reshape(native, (BN//4, 4, BK))
    words = tl.sum(words << (tl.arange(0, 4)[None, :, None]*2), axis=1)
    ng = tl.program_id(0)*(BN//4)+tl.arange(0, BN//4)
    tl.store(DST+k[None, :]*(N//4)+ng[:, None], words.to(tl.uint8),
             (ng[:, None] < N//4) & (k[None, :] < K))


def compact_transpose(state, expert, which):
    n, k = (state.inter, state.d_in) if which == 'up' else (state.d_in, state.inter)
    source = state._packed_source_up if which == 'up' else state._packed_source_dn
    if source is None or n % 4 or k % 4:
        raise ValueError('main original-axis packed source required')
    result = torch.empty((1, n*k//4), dtype=torch.uint8, device=source.device)
    _transpose_tiled[(triton.cdiv(n, 128), triton.cdiv(k, 32))](
        source, result, n, k, expert, 128, 32, num_warps=4)
    return result


@triton.jit
def _forward_pack(SRC, DST, SIZE: tl.constexpr, EXPERT, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    raw = tl.load(SRC+EXPERT*(SIZE//4)+i//2, i < SIZE//2, other=0).to(tl.uint32)
    shift = (i & 1)*4
    a = (raw >> shift) & 3
    b = (raw >> (shift+2)) & 3
    # Logical 0,+1,-1 -> exact E2M1 nibbles 0,2,10. No FP operation.
    a = tl.where(a == 1, 2, tl.where(a == 2, 10, 0))
    b = tl.where(b == 1, 2, tl.where(b == 2, 10, 0))
    tl.store(DST+i, (a | (b << 4)).to(tl.uint8), i < SIZE//2)


def staged_forward_payload(state, expert, which):
    from .native import fp4_expert_block_fast_sr as fx
    n, k = (state.inter, state.d_in) if which == 'up' else (state.d_in, state.inter)
    source = state._packed_source_up if which == 'up' else state._packed_source_dn
    if source is None: raise ValueError('main original-axis packed source required')
    packed = torch.empty((n, k//2), dtype=torch.uint8, device=source.device)
    _forward_pack[(triton.cdiv(packed.numel(), 256),)](source, packed, n*k, expert, 256)
    # Identical constructor recipe. Its A/E layout is independent of token
    # capacity; SparseFp4Expert checks that property when qualifying the bank.
    a, e = fx.load_extension().compress_sparse_weight_streamed(packed, n, k, 1024)
    return a.reshape(1, -1), e.reshape(1, -1)


@triton.jit
def _compress_pair8(codes):
    p0, p1, p2, p3 = codes & 15, (codes >> 4) & 15, (codes >> 8) & 15, (codes >> 12) & 15
    count = (p0 != 0).to(tl.int32)+(p1 != 0).to(tl.int32)+(p2 != 0).to(tl.int32)+(p3 != 0).to(tl.int32)
    first = tl.where(p0 != 0, 0, tl.where(p1 != 0, 1, tl.where(p2 != 0, 2, tl.where(p3 != 0, 3, 0))))
    second = tl.where((first < 1) & (p1 != 0), 1, tl.where((first < 2) & (p2 != 0), 2, 3))
    a = (codes >> (first*4)) & 15
    b = tl.where(count > 1, (codes >> (second*4)) & 15, 0)
    corner = (count == 1) & (first == 3)
    b = tl.where(corner, a, b)
    a = tl.where(corner, 0, a)
    first = tl.where(corner, 0, first)
    metadata = tl.where(count > 0, first | (second << 2), 0)
    a0, a1, b0, b1 = a & 3, (a >> 2) & 3, b & 3, (b >> 2) & 3
    a0, a1 = tl.where(a0 == 2, 10, a0*2), tl.where(a1 == 2, 10, a1*2)
    b0, b1 = tl.where(b0 == 2, 10, b0*2), tl.where(b1 == 2, 10, b1*2)
    return a0 | (a1 << 4) | (b0 << 8) | (b1 << 12), metadata


@triton.jit
def _sparse_from_logical(SRC, A, E, N: tl.constexpr, K: tl.constexpr, EXPERT,
                         BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    valid = i < N*(K//16)
    source = SRC.to(tl.pointer_type(tl.uint32))
    codes = tl.load(source+EXPERT*(N*K//16)+i, valid, other=0)
    lo, e0 = _compress_pair8(codes & 65535)
    hi, e1 = _compress_pair8(codes >> 16)
    tl.store(A+i, lo | (hi << 16), valid)
    row, column = i//(K//16), i % (K//16)
    # CUTLASS 4.3.6 SM120 FP4 sparse metadata: row-major 128x256
    # logical atoms, M atoms before K atoms, sixteen logical values/byte.
    offset = (row % 128)*16+(row//128)*2048+(column % 16)+(column//16)*(N*16)
    tl.store(E+offset, (e0 | (e1 << 4)).to(tl.uint8), valid)


def direct_forward_payload(state, expert, which):
    n, k = (state.inter, state.d_in) if which == 'up' else (state.d_in, state.inter)
    source = state._packed_source_up if which == 'up' else state._packed_source_dn
    if source is None or n % 128 or k % 256:
        raise ValueError('complete frozen sparse tiles required')
    a = torch.empty((n*k//16,), dtype=torch.int32, device=source.device)
    e = torch.empty((n*k//16,), dtype=torch.uint8, device=source.device)
    _sparse_from_logical[(triton.cdiv(a.numel(), 256),)](source, a, e, n, k, expert, 256)
    return a.view(torch.uint8).reshape(1, -1), e.reshape(1, -1)


def forward_payload(state, expert, which):
    n, k = (state.inter, state.d_in) if which == 'up' else (state.d_in, state.inter)
    if n % 128 == 0 and k % 256 == 0:
        return direct_forward_payload(state, expert, which)
    return staged_forward_payload(state, expert, which)


def bucket_factory(runtime, *, forward_cache_bytes=0):
    from .native.consumer_backend import ConsumerCompactBucketBackend
    remaining = [forward_cache_bytes]
    class LogicalBucket(ConsumerCompactBucketBackend):
        def __init__(self, parent, first, end):
            if end != first+1: raise ValueError('scalar expert scale requires group1')
            super().__init__(parent, first, end)
            from .native.consumer_original import load_extension
            self._original_extension = load_extension()
            self.expert = first
            self.forward_cache = {}
            self.alphas = {'up': float(runtime.state.a_up[first]), 'dn': float(runtime.state.a_dn[first])}
            for which in ('up', 'dn'):
                self.projections[which].alpha = self.alphas[which]
                actual = compact_transpose(runtime.state, first, which)
                if not torch.equal(actual, self.compact_weights[which]):
                    raise RuntimeError('main/native compact transpose bytes differ')
                a, e = forward_payload(runtime.state, first, which)
                if not torch.equal(a, self.projections[which].A) or not torch.equal(e, self.projections[which].E):
                    raise RuntimeError('main/native sparse forward bytes differ')
                size = a.numel()*a.element_size()+e.numel()*e.element_size()
                if size <= remaining[0]:
                    self.forward_cache[which] = (a, e)
                    remaining[0] -= size
                self.projections[which].A = self.projections[which].E = None
            self.compact_weights = {}
            self.max_decode_scratch_bytes = runtime.d_in*runtime.inter//4

        def forward(self, x, counts, which):
            projection = self.projections[which]
            payload = self.forward_cache.get(which)
            projection.A, projection.E = (payload if payload is not None else
                                         forward_payload(runtime.state, self.expert, which))
            try:
                return projection(x)
            finally:
                # No autograd edge consumes these frozen operands in backward.
                # Keep the small shared SF cache, not all experts' A/E banks.
                projection.A = projection.E = None

        def backward(self, dy, counts, which, step):
            state = runtime.state
            source = state._packed_source_up if which == 'up' else state._packed_source_dn
            weight = source.reshape(runtime.n_experts, -1)[self.expert:self.expert+1]
            # The tensor-scale cache must keep one identity per expert and
            # projection. This view points into the runtime's durable packed
            # bank; a temporary allocation can recycle another expert's key.
            seed = (0x13579BDF+step*1000003+self.first_expert_id*1009+(which == 'dn')*17) & 0xffffffff
            return self._original_extension.dense_dgrad_original_batched(
                dy.contiguous(), weight, self.dims[which][1], self.alphas[which], seed, 1009, weight)
    return LogicalBucket
