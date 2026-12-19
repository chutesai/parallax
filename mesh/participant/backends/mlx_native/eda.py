"""Main EDA math on the selected B Metal delta scan, using Eq.17's 2t map.

No device import at module load. No GDN namespace is accepted as EDA.
"""
from .research_loader import load_research


def interleave(q, k, v, e, log_decay, beta, gamma, xp):
    def pair(a, b):
        return xp.stack((a, b), axis=1).reshape(-1, *a.shape[1:])
    gates = pair(gamma, beta)[..., None]
    gates = xp.broadcast_to(gates, (2 * q.shape[0], *q.shape[1:]))
    return (pair(xp.zeros_like(q), q), pair(e, k), pair(xp.zeros_like(v), v),
            pair(log_decay, xp.zeros_like(log_decay)), gates, gates)


def body(h, p, c, backend='metal'):
    import mlx.core as mx
    lengths = c.get('doc_lengths')
    if lengths is not None:
        from mesh.runtime.fleet_formats.tensors import require
        require(type(lengths) in (list, tuple) and bool(lengths) and
                all(type(n) is int and n > 0 for n in lengths) and sum(lengths) == h.shape[0],
                'EDA document lengths must cover the input')
        if len(lengths) > 1:
            child = {n: v for n, v in c.items() if n != 'doc_lengths'}
            pieces, start = [], 0
            for length in lengths:
                pieces.append(body(h[start:start+length], p, child, backend))
                start += length
            return mx.concatenate(pieces, axis=0)
    hybrid = load_research('hybrid')
    linear = hybrid.linear
    t, heads, d = h.shape[0], c['gdn2_n_heads'], c['gdn2_head_dim']
    p = {n.removeprefix('_fast_impl.'): a for n, a in p.items()}
    vectors = []
    for n in 'qkv':
        raw = linear(h, p[n + '_proj.weight'])
        # Main conv accumulates in projection dtype, then SiLU in that dtype.
        padded = mx.pad(raw, ((3, 0), (0, 0)))
        taps = p[n + '_conv1d.weight'].reshape(-1, 4).astype(raw.dtype)
        value = sum(padded[j:j+t] * taps[:, j] for j in range(4))
        vectors.append((value * mx.sigmoid(value)).reshape(t, heads, d))
    q, k, v = vectors
    e = linear(linear(h, p['e_proj.0.weight']), p['e_proj.1.weight']).reshape(t, heads, d)
    def l2(a):
        a = a.astype(mx.float32)
        return a / mx.maximum(mx.sqrt(mx.sum(a*a, axis=-1, keepdims=True)), 1e-12)
    q, k, e = (l2(a) for a in (q, k, e))
    a = linear(linear(h, p['f_proj.0.weight']), p['f_proj.1.weight']).astype(mx.float32)
    u = a.reshape(t, heads, d) + p['dt_bias'].reshape(heads, d)
    softplus = mx.maximum(u, 0) + mx.log1p(mx.exp(-mx.abs(u)))
    log_decay = -5. + 5. * mx.exp(-(mx.exp(p['A_log'])[:, None] / 5.) * softplus)
    beta, gamma = (mx.sigmoid(linear(h, p[n + '_proj.weight'], p[n + '_proj.bias']).astype(mx.float32))
                   for n in ('b', 'c'))
    args = interleave(q * (d ** -.5), k, v, e, log_decay, beta, gamma, mx)
    scan = load_research('gdn2.metal_scan').gdn2_scan_log_metal
    out = scan(*args, chunk_size=64)[1::2].astype(v.dtype)
    gate = linear(linear(h, p['g_proj.0.weight']), p['g_proj.1.weight'], p['g_proj.1.bias']).reshape(t, heads, d)
    x = out.astype(mx.float32)
    x = x / mx.sqrt(mx.mean(x*x, axis=-1, keepdims=True) + 1e-6)
    x = (x * p['o_norm.weight'] * (gate.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32)))).astype(v.dtype)
    # The staged residual graph and SavedBAR require FP32 deltas, including
    # when an R body is the first partial in a new BAR block.
    return linear(x.reshape(t, heads*d), p['o_proj.weight']).astype(mx.float32)
