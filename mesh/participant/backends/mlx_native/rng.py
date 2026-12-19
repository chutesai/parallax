"""Raw MLX RNG state, independent of restart metadata; no device import here."""
from mesh.runtime.fleet_formats.tensors import TensorBytes, TensorSpec, pack, unpack, require


def capture(state):
    from .native import from_device
    import mlx.core as mx
    return pack(tuple(from_device(a.view(mx.int32), TensorSpec('rng', 'int32', tuple(a.shape),
        tuple('axis'+str(i) for i in range(a.ndim)))) for a in state))


def prepare(raw, template):
    from .native import to_device
    import mlx.core as mx
    row = unpack(raw)
    require(type(row) is tuple and len(row) == len(template) and all(type(v) is TensorBytes and
            v.dtype == 'int32' and v.shape == tuple(t.shape) and t.dtype == mx.uint32
            for v, t in zip(row, template, strict=True)), 'accepted native RNG layout differs')
    state = [to_device(v).view(mx.uint32) for v in row]
    require(capture(state) == raw, 'native RNG independent readback differs')
    seed_for(state)
    return state


def seed_for(state):
    """Preflight MLX 0.32.2's uint64 seed <-> uint32[2] key mapping."""
    import mlx.core as mx
    require(len(state) == 1 and state[0].dtype == mx.uint32 and tuple(state[0].shape) == (2,),
            'accepted native RNG key layout differs')
    high, low = (int(word.item()) for word in state[0])
    seed = (high << 32) | low
    require(capture([mx.random.key(seed)]) == capture(state), 'native RNG seed/key round trip differs')
    return seed


def install(state):
    """Install a preflighted key without shadowing MLX's random.state sentinel.

    The caller serializes access and guards publication; rollback restores
    the prior key even after permission is revoked. Preparing a candidate
    alone never changes the calling thread's live generator.
    """
    import mlx.core as mx
    seed = seed_for(state)
    previous = seed_for([mx.random.state[0]])
    try:
        mx.random.seed(seed)
        require(capture([mx.random.state[0]]) == capture(state), 'native RNG installed readback differs')
    except BaseException:
        mx.random.seed(previous)
        raise
