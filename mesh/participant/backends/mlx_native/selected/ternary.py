"""Apple-only experimental frozen ternary learner, isolated from live code.

Exact ternary weights encoded in 2-bit affine QMM codes, not approximate 2-bit
quantization. BF16 activations/dgrad and FP32 adapter masters. This is NOT the
Spark FP4 activation/SR-gradient recipe; its merge schema can remain identical
but convergence equivalence must be established separately.
"""
from dataclasses import dataclass
import numpy as np
import mlx.core as mx


def pack2(weight):
    codes = (weight.astype(np.int16) + 1).astype(np.uint32)
    shape = codes.shape
    if shape[-1] % 16:
        raise ValueError('packed axis must be divisible by16')
    codes = codes.reshape(*shape[:-1], shape[-1] // 16, 16)
    return np.bitwise_or.reduce(codes << (2 * np.arange(16, dtype=np.uint32)), axis=-1)


def paired_ternary(rng, rows, cols):
    if cols % 8:
        raise ValueError('paired4:8 needs aligned K')
    pairs = np.zeros((rows, cols // 8, 4), dtype=np.int8)
    chosen = np.argsort(rng.random(pairs.shape), axis=-1)[..., :2]
    np.put_along_axis(pairs, chosen, 1, axis=-1)
    signs = rng.integers(0, 2, size=(rows, cols // 8, 8), dtype=np.int8) * 2 - 1
    return (np.repeat(pairs, 2, axis=-1) * signs).reshape(rows, cols)


class TernaryProjection:
    def __init__(self, words, alpha, transpose_words=None):
        self.words = mx.array(words, dtype=mx.uint32)
        self.shape = (*words.shape[:-1], words.shape[-1] * 16)
        self.alpha = alpha
        self.dequant_gemm = False
        self.jit_transpose = False
        self.scales = mx.full((*self.shape[:-1], self.shape[-1] // 64), alpha, mx.bfloat16)
        self.biases = mx.full(self.scales.shape, -alpha, mx.bfloat16)
        self.transpose_words = None
        if transpose_words is not None:
            self.transpose_words = mx.array(transpose_words, dtype=mx.uint32)
            self.transpose_scales = mx.full((*transpose_words.shape[:-1], transpose_words.shape[-1] // 4), alpha, mx.bfloat16)
            self.transpose_biases = -self.transpose_scales

        @mx.custom_function
        def apply(x):
            return self.forward(x)

        @apply.vjp
        def apply_vjp(primals, cotangent, output):
            return self.dgrad(cotangent)

        self.apply = apply

    def forward(self, x):
        if self.dequant_gemm:
            # Recreate only this projection's BF16 matrix at execution time.
            # Never retain the entire model's expanded bank.
            dense = mx.dequantize(self.words, self.scales, self.biases, group_size=64, bits=2)
            return x @ dense.swapaxes(-1, -2)
        return mx.quantized_matmul(x, self.words, self.scales, self.biases, transpose=True, group_size=64, bits=2)

    def dgrad(self, dy):
        if self.dequant_gemm:
            dense = mx.dequantize(self.words, self.scales, self.biases, group_size=64, bits=2)
            return dy @ dense
        if self.jit_transpose:
            from packing import transpose2
            words=transpose2(self.words)
            scales=mx.full((*words.shape[:-1],words.shape[-1]//4),self.alpha,mx.bfloat16)
            return mx.quantized_matmul(dy,words,scales,-scales,transpose=True,group_size=64,bits=2)
        if self.transpose_words is not None:
            return mx.quantized_matmul(dy, self.transpose_words, self.transpose_scales, self.transpose_biases,
                                       transpose=True, group_size=64, bits=2)
        return mx.quantized_matmul(dy, self.words, self.scales, self.biases, transpose=False, group_size=64, bits=2)

    def arrays(self):
        values = [self.words, self.scales, self.biases]
        if self.transpose_words is not None:
            values += [self.transpose_words, self.transpose_scales, self.transpose_biases]
        return values

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.arrays())


@dataclass
class Routes:
    rows: mx.array
    indices: mx.array
    counts: np.ndarray
    tokens: int
    topk: int
    capacity: int


def routes(chosen, experts, alignment=16):
    """Untimed host route-plan prototype; router/sort dispatch remains future work."""
    chosen = np.asarray(chosen, dtype=np.int32)
    tokens, k = chosen.shape
    flat = chosen.reshape(-1)
    counts = np.bincount(flat, minlength=experts)
    capacity = int((max(counts) + alignment - 1) // alignment * alignment)
    rows = np.full((experts, capacity), -1, dtype=np.int32)
    indices = np.empty(flat.size, dtype=np.int32)
    for eid in range(experts):
        assigned = np.nonzero(flat == eid)[0]
        rows[eid, :assigned.size] = assigned // k
        indices[assigned] = eid * capacity + np.arange(assigned.size)
    return Routes(mx.array(rows), mx.array(indices.reshape(tokens, k)), counts, tokens, k, capacity)


class AppleExpertLayer:
    def __init__(self, up, dn, params, metal_routing=False):
        self.up, self.dn, self.params = up, dn, params
        self.metal_routing = metal_routing

    def forward(self, params, x, weights, plan):
        if self.metal_routing:
            from routing import dispatch, combine
            packed = dispatch(x, plan.rows, plan.indices)
        else:
            packed = mx.where((plan.rows >= 0)[..., None], x[mx.maximum(plan.rows, 0)], 0)
        pre = self.up.apply(packed) + (packed @ params['up_A'].astype(mx.bfloat16).swapaxes(-1, -2)) @ params['up_B'].astype(mx.bfloat16).swapaxes(-1, -2)
        h = mx.square(mx.maximum(pre.astype(mx.float32), 0)).astype(mx.bfloat16)
        y = self.dn.apply(h) + (h @ params['dn_A'].astype(mx.bfloat16).swapaxes(-1, -2)) @ params['dn_B'].astype(mx.bfloat16).swapaxes(-1, -2)
        if self.metal_routing:
            return combine(y, weights, plan.indices)
        selected = y.reshape(-1, y.shape[-1])[plan.indices].astype(mx.float32)
        return mx.sum(selected * weights[..., None], axis=1)

    def export_adapter_views(self, prefix):
        """Backend-independent existing per-expert names; no merge rule changes."""
        return {f'{prefix}.experts.{eid}.{name}': value[eid]
                for name, value in self.params.items() for eid in range(value.shape[0])}


def make_layer(experts, din=2048, hidden=2304, rank=16, seed=51, keep_dense=False, transpose=False):
    rng = np.random.default_rng(seed)
    all_up, all_dn, all_up_t, all_dn_t = [], [], [], []
    dense_up, dense_dn = [], []
    for eid in range(experts):
        up = paired_ternary(rng, hidden, din)
        dn = paired_ternary(rng, din, hidden)
        all_up.append(pack2(up)); all_dn.append(pack2(dn))
        if transpose:
            all_up_t.append(pack2(up.T)); all_dn_t.append(pack2(dn.T))
        if keep_dense:
            dense_up.append(up); dense_dn.append(dn)
    up = TernaryProjection(np.stack(all_up), 1/64, np.stack(all_up_t) if transpose else None)
    dn = TernaryProjection(np.stack(all_dn), 1/32, np.stack(all_dn_t) if transpose else None)
    params = {name: mx.array(rng.normal(0, std, size=shape).astype(np.float32)) for name, shape, std in [
        ('up_A', (experts, rank, din), .01), ('up_B', (experts, hidden, rank), .001),
        ('dn_A', (experts, rank, hidden), .01), ('dn_B', (experts, din, rank), .001)]}
    layer = AppleExpertLayer(up, dn, params)
    mx.eval(up.arrays(), dn.arrays(), params)
    dense = (np.stack(dense_up), np.stack(dense_dn)) if keep_dense else None
    return layer, dense
