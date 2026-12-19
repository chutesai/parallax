"""Owned dense wgrads from the original saved native expert backward.

The selected files and their hashes stay untouched. The wrappers observe the
same saved activation/input/cotangent tensors used by the actual adapter VJP,
and return its original results unchanged. Only configured owner rows become
dense matrices; all other 2,095/2,096 experts retain the packed learner path.
"""
from contextlib import contextmanager

from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D
from .owner import owner_layer
from .research_loader import LOCK, load_research


def dense_products(inputs, positive_pre, cotangent, half_dpre, *, owned, expert_ids):
    """Native FP32 owner products, preserving the saved core's factor of two."""
    import mlx.core as mx
    require(len(set(expert_ids)) == len(expert_ids) and
        inputs.shape[0] == positive_pre.shape[0] == cotangent.shape[0] == half_dpre.shape[0] == len(expert_ids),
        D.REFUSED_BINDING)
    hidden = mx.square(positive_pre)  # Actual BF16 forward activation.
    result = {}
    for index, expert in enumerate(expert_ids):
        if expert not in owned:continue
        x, h = inputs[index].astype(mx.float32), hidden[index].astype(mx.float32)
        dy, du = cotangent[index].astype(mx.float32), half_dpre[index].astype(mx.float32)*2
        require(x.shape[0] == h.shape[0] == dy.shape[0] == du.shape[0] and
            x.shape[1] == dy.shape[1] and h.shape[1] == du.shape[1], D.REFUSED_BINDING)
        result[expert] = dict(up=mx.swapaxes(du, -1, -2)@x,
                              down=mx.swapaxes(dy, -1, -2)@h)
    return result


@contextmanager
def capture(owner):
    """Scope the real saved VJP and restore every wrapper on any exit.

    Research/session callers share LOCK; there is no process-wide patch that
    survives a numerical operation, exception, cancellation or refused cache.
    The result is transient numerical data, never work or fold authority.
    """
    gradients = {}
    if owner is None:
        yield gradients
        return
    with LOCK:
        core = load_research('saved_expert_core_deferred')
        original = core.SavedExpertCore.vjp
        def backward(cache, params, x, weights, plan, dy, *, generation):
            positions = [i for i, layer in owner.session.model.experts.items() if layer is cache.layer]
            require(len(positions) == 1, D.REFUSED_BINDING)
            layer = owner_layer(positions[0])
            owned = {e for l, e in owner.slots if l == layer}
            down, up = core._join_activation_vjp, core._join_vjp
            seen, pending = [], []
            def down_join(m, a, b, by, frozen, saved_y, u):
                value = down(m, a, b, by, frozen, saved_y, u)
                require(not pending and len(seen) < len(plan.buckets), D.REFUSED_STATE)
                pending.append((m, by, value[0]))
                return value
            def up_join(px, a, b, dpre, frozen, saved_pre, u):
                value = up(px, a, b, dpre, frozen, saved_pre, u)
                require(len(pending) == 1, D.REFUSED_STATE)
                m, by, half = pending.pop()
                require(dpre is half, D.REFUSED_BINDING)
                bucket = plan.buckets[len(seen)]
                rows = dense_products(px, m, by, half, owned=owned, expert_ids=bucket.expert_ids)
                for expert, row in rows.items():
                    key = layer, expert
                    require(key not in gradients, D.PAYLOAD_FORK, 'one saved VJP per expert/layer/document required')
                    gradients[key] = row
                seen.append(bucket)
                return value
            core._join_activation_vjp, core._join_vjp = down_join, up_join
            try:
                result = original(cache, params, x, weights, plan, dy, generation=generation)
                require(not pending and tuple(seen) == plan.buckets, D.REFUSED_STATE)
                return result
            finally:
                core._join_activation_vjp, core._join_vjp = down, up
        core.SavedExpertCore.vjp = backward
        try:yield gradients
        finally:core.SavedExpertCore.vjp = original
