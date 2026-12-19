"""Two-round-point FP32 window addition into private candidate storage."""
from functools import lru_cache


@lru_cache(None)
def _kernel():
    import mlx.core as mx
    return mx.fast.metal_kernel(name='fleet_window_fp32', input_names=['old', 'grad'],
        output_names=['out'], source=r'''
        uint base = thread_position_in_grid.x * 4;
        for (uint j=0; j<4; ++j) {
            uint i=base+j;
            if (i >= N) break;
            volatile float scaled = grad[i] / float(COUNT);
            out[i] = old[i] + scaled;
        }
        ''', compile_options={'math_mode': 'safe'})


def add(old, grad, count):
    import mlx.core as mx
    # Powers of two have exact reciprocals. Other divisors keep the original
    # graph's scalar-division lowering and all non-FP32 paths stay generic.
    if count & (count-1) or grad.size < 16*2**20 or old.dtype != mx.float32 or grad.dtype != mx.float32:
        return old + grad/count
    return _kernel()(inputs=[old, grad], template=[('N', grad.size), ('COUNT', count)],
        grid=((grad.size+3)//4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[grad.shape], output_dtypes=[mx.float32])[0]
