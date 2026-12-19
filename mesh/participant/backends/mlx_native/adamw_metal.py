"""Lazy FP32 main-Adam kernels; candidate arrays never alias committed state.

Unlike the research MaskedAdamW, adapter moments decay on inactive rows and
epsilon precedes bias correction. The scalar operation order mirrors the
uncompiled MainOptimizer graph, including both round points in beta2*g*g.
"""
from functools import lru_cache


@lru_cache(None)
def _kernel(adapter):
    import mlx.core as mx
    update = r'''
        volatile float scaled0 = coef[4] * metal::precise::sqrt(bc2[r]);
        volatile float scaled = scaled0 / bc1[r];
        volatile float numerator = scaled * m32;
        volatile float denominator = metal::precise::sqrt(v32) + coef[5];
        float delta = numerator / denominator;
        volatile float decayed = p[i] * coef[6];
        outp[i] = mask[r] ? decayed - delta : p[i];
    ''' if adapter else r'''
        volatile float corrected_m = m32 / bc1[r];
        volatile float corrected_v = v32 / bc2[r];
        volatile float numerator = coef[4] * corrected_m;
        volatile float denominator = metal::precise::sqrt(corrected_v) + coef[5];
        float delta = numerator / denominator;
        volatile float decayed = p[i] * coef[6];
        outp[i] = decayed - delta;
    '''
    return mx.fast.metal_kernel(
        name='fleet_main_adamw_fp32_' + ('adapter' if adapter else 'trunk'),
        input_names=['p', 'g', 'm', 'v', 'mask', 'bc1', 'bc2', 'coef', 'clip'],
        output_names=['outp', 'outm', 'outv'],
        source=r'''
        uint base = thread_position_in_grid.x * 4;
        uint r = thread_position_in_grid.y;
        for (uint j = 0; j < 4; ++j) {
            uint col = base + j;
            if (col >= PER) break;
            uint i = r * PER + col;
            volatile float grad = g[i] * clip[0];
            volatile float mp = coef[0] * m[i];
            volatile float mg = coef[1] * grad;
            float m32 = mp + mg;
            volatile float vpart = coef[3] * grad;
            volatile float vp = coef[2] * v[i];
            volatile float vg = vpart * grad;
            float v32 = vp + vg;
        ''' + update + r'''
            outm[i] = m32;
            outv[i] = v32;
        }
        ''', compile_options={'math_mode': 'safe'})


def candidate(p, grad, old, group, lr, mask, bc1, bc2, *, adapter, clip=None):
    import mlx.core as mx
    rows = p.shape[0] if adapter else 1
    per = p.size // rows
    coef = mx.array([group['beta1'], 1-group['beta1'], group['beta2'], 1-group['beta2'],
                     lr, group['eps'], 1-lr*group['weight_decay']], mx.float32)
    result = _kernel(adapter)(inputs=[p.reshape(-1), grad.reshape(-1), old['m'].reshape(-1),
        old['v'].reshape(-1), mask.reshape(-1).astype(mx.uint8), bc1.reshape(-1), bc2.reshape(-1), coef,
        (mx.array(1., mx.float32) if clip is None else clip).reshape(-1)],
        template=[('PER', per)], grid=((per+3)//4, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[p.shape]*3, output_dtypes=[mx.float32]*3)
    return tuple(result)


@lru_cache(None)
def _kernel_bf16(adapter):
    import mlx.core as mx
    update = r'''
        float scaled = (coef[4] * metal::precise::sqrt(bc2[r])) / bc1[r];
        float delta = (scaled * m32) / (metal::precise::sqrt(v32) + coef[5]);
        outp[i] = mask[r] ? (p[i] * coef[6] - delta) : p[i];
    ''' if adapter else r'''
        float delta = (coef[4] * (m32 / bc1[r])) / (metal::precise::sqrt(v32 / bc2[r]) + coef[5]);
        outp[i] = p[i] * coef[6] - delta;
    '''
    return mx.fast.metal_kernel(
        name='fleet_main_adamw_bf16m_fp32v_' + ('adapter' if adapter else 'trunk'),
        input_names=['p', 'g', 'm', 'v', 'mask', 'bc1', 'bc2', 'coef', 'clip'],
        output_names=['outp', 'outm', 'outv'],
        source=r'''
        uint base = thread_position_in_grid.x * 4;
        uint r = thread_position_in_grid.y;
        for (uint j = 0; j < 4; ++j) {
            uint col = base + j;
            if (col >= PER) break;
            uint i = r * PER + col;
            float grad = g[i] * clip[0];
            float m32 = coef[0] * (float)m[i] + coef[1] * grad;
            float v32 = coef[2] * v[i] + coef[3] * grad * grad;
        ''' + update + r'''
            outm[i] = (bfloat)m32;
            outv[i] = v32;
        }
        ''')


def candidate_bf16(p, grad, old, group, lr, mask, bc1, bc2, *, adapter, clip=None):
    """BF16-m / FP32-v Metal AdamW (FP32 v prevents beta2=0.999 rounding stall)."""
    import mlx.core as mx
    rows = p.shape[0] if adapter else 1
    per = p.size // rows
    coef = mx.array([group['beta1'], 1-group['beta1'], group['beta2'], 1-group['beta2'],
                     lr, group['eps'], 1-lr*group['weight_decay']], mx.float32)
    result = _kernel_bf16(adapter)(inputs=[p.reshape(-1), grad.reshape(-1), old['m'].reshape(-1),
        old['v'].reshape(-1), mask.reshape(-1).astype(mx.uint8), bc1.reshape(-1), bc2.reshape(-1), coef,
        (mx.array(1., mx.float32) if clip is None else clip).reshape(-1)],
        template=[('PER', per)], grid=((per+3)//4, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[p.shape]*3, output_dtypes=[mx.float32, mx.bfloat16, mx.float32])
    return tuple(result)
