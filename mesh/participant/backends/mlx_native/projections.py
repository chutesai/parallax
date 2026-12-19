"""Versioned FP32 per-expert scales over the native packed ternary banks.

The original selected-B recipe is unchanged. The new recipe executes the unit
ternary QMM with FP32 operands/accumulation, multiplies by the exact received
FP32 scale, then casts once to the caller's activation dtype. Forward and dgrad
use the same rule. No BF16 rounding is applied to authoritative scale storage.
"""
from contextlib import contextmanager
import math

from mesh.runtime.fleet_formats.tensors import require
from .research_loader import LOCK, load_research


FORMAT = 'ternary-fp32-per-expert-v1'


def scales(value, experts):
    if type(value) is float:
        value = (value,) * experts
    require(type(value) is tuple and len(value) == experts and
            all(type(x) is float and math.isfinite(x) and 0 < x <= 3.4028234663852886e38 for x in value),
            'complete positive FP32 expert scales required')
    import struct
    require(all(struct.unpack('<f', struct.pack('<f', x))[0] == x for x in value),
            'authoritative expert scale must be exact FP32')
    return value


class FP32ScaleProjection:
    def __init__(self, words, alpha, *, retain_transpose):
        import mlx.core as mx
        require(isinstance(words, mx.array) and words.dtype == mx.uint32 and words.ndim == 3,
                'packed native expert bank required')
        self.alpha = scales(alpha, words.shape[0])
        self.words, self.shape = words, (*words.shape[:-1], words.shape[-1]*16)
        self.expert_scales = mx.array(self.alpha, dtype=mx.float32)
        self.read_scales()
        self.dequant_gemm, self.jit_transpose = False, not retain_transpose
        self.transpose_words = load_research('packing').transpose2(words) if retain_transpose else None
        # Zero-stride unit planes, shared across all experts. The exact scale
        # lives in expert_scales, never in these QMM affine code planes.
        shape = (*self.shape[:-1], self.shape[-1]//64)
        plane = mx.ones(shape[1:], mx.float32)
        self.scales = mx.broadcast_to(plane, shape)
        self.biases = mx.broadcast_to(-plane, shape)
        if retain_transpose:
            shape = (*self.transpose_words.shape[:-1], self.transpose_words.shape[-1]//4)
            plane = mx.ones(shape[1:], mx.float32)
            self.transpose_scales = mx.broadcast_to(plane, shape)
            self.transpose_biases = mx.broadcast_to(-plane, shape)
        mx.eval(self.arrays())

    def arrays(self):
        result = [self.words, self.scales, self.biases, self.expert_scales]
        if self.transpose_words is not None:
            result += [self.transpose_words, self.transpose_scales, self.transpose_biases]
        return result

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.arrays())

    def read_scales(self):
        from .native import from_device
        from mesh.runtime.fleet_formats.tensors import TensorSpec
        import struct
        raw = from_device(self.expert_scales,
            TensorSpec('expert-scales', 'float32', (len(self.alpha),), ('expert',)))
        require(raw.data == b''.join(struct.pack('<f', x) for x in self.alpha),
                'physical native scales differ from their exact accepted bits')
        return raw

    def product(self, x, expert_ids, *, backward=False, mode='gather'):
        import mlx.core as mx
        require(mode in ('gather', 'materialized') and x.ndim == 3 and
                x.shape[0] == expert_ids.size and expert_ids.ndim == 1 and expert_ids.dtype == mx.int32 and
                x.dtype in (mx.float32, mx.float16, mx.bfloat16), 'aligned expert bucket required')
        dtype = x.dtype
        x = x.astype(mx.float32)
        words, scale, bias, transpose = self.words, self.scales, self.biases, True
        if backward:
            if self.transpose_words is not None:
                words, scale, bias = self.transpose_words, self.transpose_scales, self.transpose_biases
            else:
                # A transpose of selected words bounds staging to this active
                # bucket; it cannot materialize a full dense expert replica.
                words = load_research('packing').transpose2(self.words[expert_ids])
                shape = (*words.shape[:-1], words.shape[-1]//4)
                plane = mx.ones(shape[1:], mx.float32)
                scale, bias = mx.broadcast_to(plane, shape), mx.broadcast_to(-plane, shape)
                expert_scale = self.expert_scales[expert_ids]
                return self._materialized(x, words, scale, bias, expert_scale, dtype)
        if mode == 'materialized':
            return self._materialized(x, words[expert_ids], scale[expert_ids], bias[expert_ids],
                                      self.expert_scales[expert_ids], dtype)
        y = mx.gather_qmm(x, words, scale, bias, rhs_indices=expert_ids,
                          transpose=transpose, group_size=64, bits=2)
        return (y*self.expert_scales[expert_ids, None, None]).astype(dtype)

    @staticmethod
    def _materialized(x, words, scale, bias, expert_scale, dtype):
        from .research_loader import load_research
        # Retain the selected singleton duplication rule, with the new
        # explicitly signed FP32 operand/scale precision at its boundary.
        qmm = load_research('bounded_experts')._materialized_qmm
        return (qmm(x, words, scale, bias, transpose=True)*expert_scale[:, None, None]).astype(dtype)


def apply(projection, expert_ids, mode):
    import mlx.core as mx
    @mx.custom_function
    def call(x):
        return projection.product(x, expert_ids, mode=mode)
    @call.vjp
    def vjp(primals, cotangent, output):
        return projection.product(cotangent, expert_ids, backward=True, mode=mode)
    return call


@contextmanager
def execution(recipe):
    """Scoped native dispatch under the SAME session/research lock.

    Both normal autodiff and the selected saved expert VJP must use the new
    scale rule. Every other recipe retains the original functions and hashes.
    Restoration happens before releasing the lock, including cancellation.
    """
    if recipe['version'] == 'main-mlx-v1':
        yield
        return
    require(recipe['version'] == 'main-mlx-v2' and recipe['projection'] == FORMAT,
            'unsupported native projection recipe')
    with LOCK:
        bounded, saved = load_research('bounded_experts'), load_research('saved_expert_core_deferred')
        original, dgrad = bounded._projection_apply, saved._dgrad
        def selected(p, ids, mode):
            require(type(p) is FP32ScaleProjection, 'recipe requires FP32-scale native projections')
            return apply(p, ids, mode)
        def backward(p, ids):
            require(type(p) is FP32ScaleProjection, 'recipe requires FP32-scale native projections')
            return lambda dy: p.product(dy, ids, backward=True)
        bounded._projection_apply, saved._dgrad = selected, backward
        try:
            yield
        finally:
            bounded._projection_apply, saved._dgrad = original, dgrad
