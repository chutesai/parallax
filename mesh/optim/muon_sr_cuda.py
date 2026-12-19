"""CUDA-only implementation, imported lazily so CPU harnesses need no Triton.

Specialization contract (review B2): lr / wd / scale are fp32 RUNTIME scalars,
seed / element_offset / step_offset are runtime integers excluded from Triton's
integer specialization (``do_not_specialize``), so the LR schedule, the
per-parameter seed and the per-unit element offset never trigger a recompile.
Only the shape class (N, COLS, strides) and BLOCK are ``tl.constexpr``. Triton
still types each runtime int by VALUE (i32 below 2**31, i64 above), so a runtime
int can cost at most two variants: the seed is pre-masked to 31 bits (one),
step_offset is tiny (one), and element_offset crosses 2**31 only on a unit with
more than 2**31 elements (none in the sealed model). Bound: one compile per
(dtype, shape class, pointer alignment), times at most two for element_offset.

The hash mirrors ``mesh.optim.muon_sr._noise`` bit for bit: int64 arithmetic
with explicit 32-bit masks after every multiply (the CPU reference runs the
same masked int64 ops), so a seed >= 2**31 or an index >= 2**32 cannot diverge
through integer promotion.
"""
import triton
import triton.language as tl

RUNTIME_INTS = ("seed", "element_offset", "step_offset")


@triton.jit(do_not_specialize=list(RUNTIME_INTS))
def _writeback(W, U, STEP, lr, wd, scale, seed, element_offset, step_offset,
               N: tl.constexpr, COLS: tl.constexpr,
               WS0: tl.constexpr, WS1: tl.constexpr, US0: tl.constexpr, US1: tl.constexpr,
               BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    wi = (i // COLS) * WS0 + (i % COLS) * WS1
    ui = (i // COLS) * US0 + (i % COLS) * US1
    w = tl.load(W + wi, i < N, 0).to(tl.float32)
    u = tl.load(U + ui, i < N, 0).to(tl.float32)
    new = w - lr * (scale * u + wd * w)
    mask32 = 0xFFFFFFFF
    step = (tl.load(STEP).to(tl.int64) + step_offset.to(tl.int64)) & mask32
    idx = (i.to(tl.int64) + element_offset.to(tl.int64)) & mask32
    x = (idx ^ (seed.to(tl.int64) & mask32) ^ ((step * 0x9E3779B9) & mask32)) & mask32
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask32
    x = ((x ^ (x >> 15)) * 0x846CA68B) & mask32
    noise = (x ^ (x >> 16)) & 0xFFFF
    bits = new.to(tl.uint32, bitcast=True).to(tl.int64)
    rounded = ((bits + noise) & 0xFFFF0000).to(tl.uint32).to(tl.float32, bitcast=True)
    rounded = tl.where((bits & 0x7F800000) != 0x7F800000, rounded, new)
    tl.store(W + wi, rounded, i < N)


def writeback(weight, update, lr, wd, scale, step, seed, element_offset, step_offset):
    _writeback[(triton.cdiv(weight.numel(), 256),)](
        weight, update, step, float(lr), float(wd), float(scale),
        int(seed), int(element_offset), int(step_offset),
        weight.numel(), weight.shape[1], *weight.stride(), *update.stride(),
        256, enable_fp_fusion=False)
