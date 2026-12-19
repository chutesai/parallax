"""Exact-order D2048 RMS/score fusion for the saved-BAR capture (iter17).

Copied from the source learner's macos27/bar_rms_scores/candidate.py
(sha256 662f363c...) with path deltas only: PINS check the flat local
bar_fused_v7.py / bar_fused_v4.py copies (both match the source pins),
the kernel source is the byte-identical local bar_rms_scores.metal
(sha256 14fcb537...), and SavedBAR/_admit come from the local
bar_saved_stats copy. The capture computes the same five statistics
(q/denominator/radius/scores/weights) as bar_saved_stats.capture, but
denominator/radius/scores come from one fused Metal kernel instead of
the mean(square) + rsqrt + score-kernel + row-sum sequence. The
source's component gate is bit-exact over S2..9 at T4096/D2048
(813 fields) with capture+VJP paired ratios 1.214-1.312; the saved
backward is untouched.
"""
from functools import lru_cache
from pathlib import Path
import hashlib

P = Path(__file__).resolve().parent
A = P
PINS = {'bar_fused_v7.py': '162d27c373648e898b06fc0371088f868d2c2ee3632e62bc2e09f9dda4584480',
        'bar_fused_v4.py': '845e4b1d34dedf999a14593cfcc45804c3daaa1ca6b0959da6590292717b7f4b',
        'bar_rms_scores.metal': '14fcb5376b552fd9968141d7f38bdc9a86f351a7b4fa112970dc425a7182742c'}


def verify_sources():
    actual = {n: hashlib.sha256((A / n).read_bytes()).hexdigest() for n in PINS}
    if actual != PINS:
        raise RuntimeError('BAR RMS/score parent source drift')
    return actual


def supports(s, t, d, version):
    # iter172: S admission extended 9 -> 10; the kernel is ROWS-generic.
    return version == '0.32.2' and 2 <= s <= 10 and t >= 16 and d == 2048 and s * t >= 32 and s * t * d < 2**31


@lru_cache(maxsize=1)
def _version():
    from importlib.metadata import version
    return version('mlx')


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx
    from bar_fused_v4 import HEADER
    verify_sources()
    return mx.fast.metal_kernel(name='sparknet_bar_rms_scores_native2048_v1', input_names=['values', 'q'],
                                output_names=['denominator', 'radius', 'scores'],
                                source=(P / 'bar_rms_scores.metal').read_text(), header=HEADER,
                                compile_options={'math_mode': 'safe'})


def native_stats(values, q):
    import mlx.core as mx
    from bar_fused_v4 import _kernels
    s, t, d = values.shape
    n = values.size
    den = mx.mean(mx.square(values), axis=-1, keepdims=True) + 1e-6
    rad = mx.rsqrt(den)
    score = _kernels()[0](inputs=[values, rad, q], template=[('N', n), ('D', d), ('T', t)], grid=(n, 1, 1),
                          threadgroup=(256, 1, 1), output_shapes=[values.shape], output_dtypes=[mx.float32])[0]
    return den, rad, mx.sum(score, axis=-1)


def statistics(values, q):
    import mlx.core as mx
    if values.ndim != 3 or q.shape != (values.shape[2],) or values.dtype != mx.float32 or q.dtype != mx.float32:
        raise ValueError('Matching FP32 [S,T,D] values and [D] q required')
    s, t, d = values.shape
    if not supports(s, t, d, _version()):
        return native_stats(values, q)
    return tuple(_kernel()(inputs=[values, q], template=[('ROWS', s * t)], grid=(((s * t + 3) // 4) * 512, 1, 1),
                            threadgroup=(512, 1, 1), output_shapes=[(s, t, 1), (s, t, 1), (s, t)],
                            output_dtypes=[mx.float32] * 3))


def capture(sources, p, *, generation, guard=lambda: None):
    import mlx.core as mx
    from bar_saved_stats import SavedBAR, _admit
    from bar_fused_v7 import _weighted_reduce
    if type(generation) is not int or generation < 0:
        raise ValueError('Generation must be a nonnegative integer')
    _admit(sources, p)
    verify_sources()
    guard()
    if len(sources) == 1:
        output, stats = sources[0], {}
    else:
        values = mx.stack(sources)
        q = p['norm.weight'] * p['proj.weight'].reshape(-1)
        denominator, radius, scores = statistics(values, q)
        weights = mx.softmax(scores, axis=0)
        output = _weighted_reduce(values, weights)
        stats = dict(q=q, denominator=denominator, radius=radius, scores=scores, weights=weights)
    mx.async_eval(output, stats)
    guard()
    return output, SavedBAR(sources, p, generation, stats)
