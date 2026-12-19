"""Custom Metal dispatch/reduction VJPs; no per-expert launch or atomics."""
import mlx.core as mx


_dispatch = mx.fast.metal_kernel(name='sparknet_apple_dispatch', input_names=['x', 'rows'], output_names=['out'], source=r'''
    uint i = thread_position_in_grid.x;
    if (i >= ROWS * D) return;
    int row = rows[i / D];
    out[i] = T(row < 0 ? 0.0f : float(x[row * D + i % D]));
''')

_dispatch_grad = mx.fast.metal_kernel(name='sparknet_apple_dispatch_grad', input_names=['dy', 'index'], output_names=['dx'], source=r'''
    uint i = thread_position_in_grid.x;
    if (i >= TOKENS * D) return;
    uint token = i / D, d = i % D;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += float(dy[index[token*K+k]*D+d]);
    dx[i] = T(acc);
''')

_combine = mx.fast.metal_kernel(name='sparknet_apple_combine', input_names=['y', 'weights', 'index'], output_names=['out'], source=r'''
    uint i = thread_position_in_grid.x;
    if (i >= TOKENS * D) return;
    uint token = i / D, d = i % D;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += float(y[index[token*K+k]*D+d]) * weights[token*K+k];
    out[i] = acc;
''')

_combine_grad = mx.fast.metal_kernel(name='sparknet_apple_combine_grad', input_names=['dy', 'y', 'weights', 'index'], output_names=['gy', 'gw'], source=r'''
    uint i = thread_position_in_grid.x;
    uint assignment = i / 32, lane = i % 32;
    if (assignment >= TOKENS*K) return;
    uint token = assignment / K, row = index[assignment];
    float acc = 0.0f;
    for (uint d = lane; d < D; d += 32) {
        float g = float(dy[token*D+d]);
        gy[row*D+d] = T(g * weights[assignment]);
        acc += g * float(y[row*D+d]);
    }
    acc = simd_sum(acc);
    if (lane == 0) gw[assignment] = acc;
''')


def dispatch(x, rows, indices):
    @mx.custom_function
    def apply(x):
        return _dispatch(inputs=[x, rows], template=[('T', x.dtype), ('D', x.shape[-1]), ('ROWS', rows.size)],
                         grid=(rows.size*x.shape[-1], 1, 1), threadgroup=(256, 1, 1),
                         output_shapes=[(*rows.shape, x.shape[-1])], output_dtypes=[x.dtype])[0]

    @apply.vjp
    def apply_vjp(primals, cotangent, output):
        return _dispatch_grad(inputs=[cotangent, indices], template=[('T', x.dtype), ('D', x.shape[-1]), ('TOKENS', indices.shape[0]), ('K', indices.shape[1])],
                              grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
                              output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
    return apply(x)


def combine(y, weights, indices):
    @mx.custom_function
    def apply(y, weights):
        return _combine(inputs=[y, weights, indices], template=[('D', y.shape[-1]), ('TOKENS', indices.shape[0]), ('K', indices.shape[1])],
                        grid=(indices.shape[0]*y.shape[-1], 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(indices.shape[0], y.shape[-1])], output_dtypes=[mx.float32])[0]

    @apply.vjp
    def apply_vjp(primals, cotangent, output):
        y, weights = primals
        outputs = _combine_grad(inputs=[cotangent, y, weights, indices], template=[('T', y.dtype), ('D', y.shape[-1]), ('TOKENS', indices.shape[0]), ('K', indices.shape[1])],
                                grid=(indices.size*32, 1, 1), threadgroup=(256, 1, 1),
                                output_shapes=[y.shape, weights.shape], output_dtypes=[y.dtype, mx.float32], init_value=0)
        return tuple(outputs)
    return apply(y, weights)
