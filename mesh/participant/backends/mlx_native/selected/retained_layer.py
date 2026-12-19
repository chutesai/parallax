"""Retain MLX's original backward graph using a one-use native VJP seed.

The VJP is built during forward; its expressions reference the original
forward values, which are evaluated before backward. No handwritten adjoints
or parameter regrouping. Binding adds the real cotangent as a graph input
before the backward graph is submitted. Capture/vjp must run outside enclosing
MLX transforms.
"""
from native_experts import extension
import types


class RetainedLayer:
    def __init__(self, params, h, generation, seed, gradients):
        self.params = dict(params)
        self.h = h
        self.generation = generation
        self.seed = seed
        self.gradients = gradients
        self.live = True

    def release(self):
        self.live = False
        self.params.clear()
        self.h = None
        self.seed = None
        self.gradients = None

    def vjp(self, params, h, gout, *, generation, guard):
        import mlx.core as mx
        if not self.live:
            raise ValueError("Retained layer already consumed")
        if generation != self.generation or h is not self.h or tuple(params) != tuple(self.params):
            raise ValueError("Retained layer input/generation/namespace changed")
        if any(params[k] is not v for k, v in self.params.items()):
            raise ValueError("Layer masters changed")
        try:
            guard()
            self.seed.bind(gout)
            mx.async_eval(self.gradients)
            guard()
            return self.gradients[-1], dict(zip(params, self.gradients[:-1]))
        finally:
            self.release()


def capture(body, params, h, kind, *, generation, guard):
    import mlx.core as mx
    seed = extension("_deferred_seed").Seed(h, mx.default_stream(mx.gpu))
    keys = tuple(params)

    def local(*arrays):
        delta, auxiliary, _ = body(dict(zip(keys, arrays[:-1])), arrays[-1])
        return [delta, auxiliary]

    outputs, grads = mx.vjp(
        local,
        [*params.values(), h],
        [seed.array(), mx.array(1.0 if kind == "*" else 0.0, mx.float32)],
    )
    guard()
    mx.async_eval(outputs)
    guard()
    return (*outputs, mx.array(0.0)), RetainedLayer(params, h, generation, seed, grads)
