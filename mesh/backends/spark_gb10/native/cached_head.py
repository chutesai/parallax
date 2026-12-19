"""Per-step BF16 head cache with per-chunk FP32 gradient contributions.

Only the detached BF16 weight is shared. Sharing its autograd cast would instead
sum chunk gradients in BF16, changing the baseline training update.

On CUDA, each chunk's BF16 wgrad is widened and accumulated into a private
FP32 pending buffer by one Triton cast-accumulate pass (the qualified
optimizer_v2/head_accum kernel) instead of widening to a full-size FP32
temporary that autograd then reads back for its own grad add. The pending
buffer is committed in end_step: an externally produced gradient for the
same weight (the tied embedding lookup grad, which arrives last in
backward) is added into it, preserving the plain path's per-element
accumulation order (chunk wgrads in backward arrival order, embedding
last). Non-CUDA (or Triton-less) use keeps the plain autograd path.
"""
import os

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - Triton-less environments keep plain path
    triton = None
    tl = None

if triton is not None:
    @triton.jit
    def _cast_accumulate(SRC, DST, N: tl.constexpr, INITIAL: tl.constexpr, BLOCK: tl.constexpr):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(SRC + offset, offset < N, other=0).to(tl.float32)
        if not INITIAL:
            value = tl.load(DST + offset, offset < N, other=0) + value
        tl.store(DST + offset, value, offset < N)

    @triton.jit
    def _cast_add(SRC, ADD, DST, N: tl.constexpr, BLOCK: tl.constexpr):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(SRC + offset, offset < N, other=0).to(tl.float32)
        value = value + tl.load(ADD + offset, offset < N, other=0)
        tl.store(DST + offset, value, offset < N)


# [dxlt384] Race-gated cuBLASLt algo enumeration for the head dx GEMM
# (dy @ wb, [4096,201216] @ [201216,2048] bf16). Stock torch.mm runs
# this K-dominant orientation at ~44 TF/s vs ~107 TF/s for the
# same-FLOP dw (iter304 KP); iter312 (transposed mm) and iter343
# (Triton) lost, but explicit Lt heuristic-index enumeration with a
# 256 MiB workspace preference was never priced here (lt377/378/383
# were FP32-beta wgrad epilogues, different orientation). First
# eligible backward races heuristic idx 0..15 against stock on the
# real operands with clone outputs, parity-checks the winner, and
# engages only at >5% median win (iter383's 3% bar engaged yet did
# not convert e2e, so the bar is higher). Engaged numerics differ
# from stock only by kernel reduction order (both fp32-accumulate,
# bf16 in/out). Any failure latches stock forever and falls through
# in the same call; MESH_HEAD_DXLT384=0 restores stock byte-for-byte.
_dx384_on = os.environ.get('MESH_HEAD_DXLT384', '1') == '1'
_dx384_ext = None
_dx384_ext_failed = False
_dx384_state = None  # None = unraced; False = stock; int = engaged idx


def _dx384_load():
    global _dx384_ext, _dx384_ext_failed
    if _dx384_ext is not None or _dx384_ext_failed:
        return _dx384_ext
    try:
        import pathlib
        from .toolchain import require_cuda_home
        require_cuda_home()
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '12.1a')
        from torch.utils import cpp_extension
        src = pathlib.Path(__file__).parent / 'csrc' / 'lt_dx384.cu'
        _dx384_ext = cpp_extension.load(
            name='mesh_lt_dx384', sources=[str(src)],
            extra_cflags=['-O3', '-std=c++17'],
            extra_cuda_cflags=['-O3', '-std=c++17'],
            extra_ldflags=['-lcublasLt'], verbose=False)
        print('[dxlt384] extension built/loaded', flush=True)
    except Exception as ex:
        print(f'[dxlt384] extension unavailable, stock latched: {ex!r}',
              flush=True)
        _dx384_ext = None
        _dx384_ext_failed = True
    return _dx384_ext


def _dx384_time(fn):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(3):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[1]


def _dx384_race(dy, wb):
    """Enumerate Lt heuristic algos vs stock mm. Returns idx or False."""
    ext = _dx384_load()
    if ext is None:
        return False
    M, K = dy.shape
    N = wb.shape[1]
    try:
        ref = dy @ wb
        out = torch.empty((M, N), dtype=torch.bfloat16, device=dy.device)
        t_stock = _dx384_time(lambda: dy @ wb)
        times = {}
        for idx in range(16):
            try:
                times[idx] = _dx384_time(
                    lambda i=idx: ext.gemm_bf16_idx(dy, wb, out, i))
            except Exception:
                break
        if not times:
            print(f'[dxlt384] M={M} N={N} K={K} no Lt algo ran, stock',
                  flush=True)
            return False
        best = min(times, key=times.get)
        ext.gemm_bf16_idx(dy, wb, out, best)
        torch.cuda.synchronize()
        if not bool(torch.isfinite(out).all()):
            print(f'[dxlt384] M={M} N={N} K={K} idx={best} non-finite, '
                  'stock', flush=True)
            return False
        rel = ((out.float() - ref.float()).norm()
               / ref.float().norm().clamp_min(1e-30)).item()
        mx = ((out.float() - ref.float()).abs().max()
              / ref.float().abs().max().clamp_min(1e-30)).item()
        engaged = times[best] < 0.95 * t_stock and rel <= 3e-3 and mx <= 3e-2
        print(f'[dxlt384] M={M} N={N} K={K} stock_ms={t_stock:.3f} '
              f'algos={ {i: round(t, 3) for i, t in times.items()} } '
              f'best={best} relfrob={rel:.2e} maxrel={mx:.2e} '
              f'engaged={best if engaged else False}', flush=True)
        return best if engaged else False
    except Exception as ex:
        print(f'[dxlt384] race failed, stock latched: {ex!r}', flush=True)
        return False


def _dx384_dx(dy, wb):
    """Engaged Lt dx, or None to use the stock expression."""
    global _dx384_state
    if _dx384_state is None:
        _dx384_state = _dx384_race(dy, wb)
    if _dx384_state is False:
        return None
    try:
        out = torch.empty((dy.shape[0], wb.shape[1]),
                          dtype=torch.bfloat16, device=dy.device)
        _dx384_ext.gemm_bf16_idx(dy, wb, out, _dx384_state)
        return out
    except Exception as ex:
        print(f'[dxlt384] engaged GEMM failed, stock latched: {ex!r}',
              flush=True)
        _dx384_state = False
        return None


class _HeadChunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, master_weight, cached_weight, owner, epoch):
        owner._validate(epoch)
        ctx.owner, ctx.epoch, ctx.consumed = owner, epoch, False
        xb = x.to(torch.bfloat16)
        ctx.input_dtype = x.dtype
        ctx.save_for_backward(xb, cached_weight)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.nn.functional.linear(xb, cached_weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        xb, wb = ctx.saved_tensors
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            dy = grad_output.to(torch.bfloat16).reshape(-1, wb.shape[0])
            dx = None
            if ctx.needs_input_grad[0]:
                dx_bf16 = None
                if (_dx384_on and dy.is_cuda and dy.is_contiguous()
                        and wb.is_contiguous()):
                    dx_bf16 = _dx384_dx(dy, wb)
                if dx_bf16 is None:
                    dx_bf16 = dy @ wb
                dx = dx_bf16.reshape(xb.shape).to(ctx.input_dtype)
            dw = None
            if ctx.needs_input_grad[1]:
                # Round each GEMM result to BF16 before its FP32 widening,
                # matching F.linear under BF16 autocast, cache_enabled=False.
                dw_bf16 = dy.T @ xb.reshape(-1, wb.shape[1])
                if ctx.owner._fused:
                    if ctx.consumed:
                        raise RuntimeError('Head accumulator supports one backward per forward graph; retained-graph replay is unsupported')
                    ctx.consumed = True
                    ctx.owner._accumulate(dw_bf16, ctx.epoch)
                else:
                    dw = dw_bf16.float()
        return dx, dw, None, None, None


class CachedBF16Head:
    """Explicit cache lifetime; begin_step once, end_step after backward.

    No Parameter._version dependence: external optimizers may mutate storage
    without bumping it. This adapter supports bias-free FP32 master heads only.
    Do not mutate weights inside a step or clear the cache before checkpoint
    replay finishes. Calls after end_step raise rather than silently reuse data.
    """
    def __init__(self, weight):
        if weight.ndim != 2 or weight.dtype != torch.float32:
            raise ValueError('Expected a rank-two FP32 master weight')
        self.weight = weight
        self.cached_weight = None
        self.pending_grad = None
        self.deferred_dw = None
        self.active = False
        self.epoch = 0
        self.conversions = 0
        self.chunks_accumulated = 0
        self._fused = bool(weight.is_cuda and triton is not None)

    def _validate(self, epoch):
        if not self.active or epoch != self.epoch:
            raise RuntimeError('Stale or inactive head cache step')

    def begin_step(self):
        if self.active:
            raise RuntimeError('Previous head cache step still active; end it after backward')
        self.cached_weight = None
        self.pending_grad = None
        self.deferred_dw = None
        self.chunks_accumulated = 0
        self.epoch += 1
        self.active = True

    def _accumulate(self, dw, epoch):
        self._validate(epoch)
        if dw.dtype != torch.bfloat16 or dw.shape != self.weight.shape:
            raise ValueError('Expected BF16 chunk dW with the master weight shape')
        if not dw.is_contiguous():
            dw = dw.contiguous()
        # Defer the first chunk's widen: if it stays the only chunk, end_step
        # fuses widen + external-grad add into one pass. A second chunk
        # materializes the FP32 pending buffer exactly as before.
        if self.pending_grad is None and self.deferred_dw is None:
            self.deferred_dw = dw
            self.chunks_accumulated += 1
            return
        if self.pending_grad is None:
            self.pending_grad = torch.empty_like(self.weight)
            _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
                self.deferred_dw, self.pending_grad, dw.numel(), True, 1024,
                enable_fp_fusion=False)
            self.deferred_dw = None
        _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
            dw, self.pending_grad, dw.numel(), False, 1024, enable_fp_fusion=False)
        self.chunks_accumulated += 1

    def end_step(self):
        if self.deferred_dw is not None:
            # Single-chunk step: one fused pass widens the BF16 dw and adds
            # the externally produced grad (tied embedding), replacing the
            # separate INITIAL widen + pending add_. Per element this is the
            # same widen-then-FP32-add, so the committed grad is bit-identical.
            dw = self.deferred_dw
            self.deferred_dw = None
            grad = self.weight.grad
            committed = torch.empty_like(self.weight)
            if grad is not None and grad.dtype == torch.float32 and grad.is_contiguous():
                _cast_add[(triton.cdiv(dw.numel(), 1024),)](
                    dw, grad, committed, dw.numel(), 1024, enable_fp_fusion=False)
            else:
                _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
                    dw, committed, dw.numel(), True, 1024, enable_fp_fusion=False)
                if grad is not None:
                    committed.add_(grad)
            self.weight.grad = committed
        if self.pending_grad is not None:
            # Commit chunk wgrads. A gradient produced outside this head
            # (tied embedding) is added in last, matching the plain
            # autograd accumulation into .grad.
            if self.weight.grad is not None:
                self.pending_grad.add_(self.weight.grad)
            self.weight.grad = self.pending_grad
            self.pending_grad = None
        self.cached_weight = None
        self.active = False

    def __call__(self, x):
        if not self.active:
            raise RuntimeError('Call begin_step before the head is used')
        if x.device != self.weight.device or x.shape[-1] != self.weight.shape[1]:
            raise ValueError('Head input device/dimension mismatch')
        if self.cached_weight is None:
            self.cached_weight = self.weight.detach().to(torch.bfloat16)
            self.conversions += 1
        return _HeadChunk.apply(x, self.weight, self.cached_weight, self, self.epoch)
