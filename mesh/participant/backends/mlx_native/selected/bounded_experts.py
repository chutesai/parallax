"""Unqualified active-expert buckets; no selected runtime edits or GPU on import.

All assignments remain in token/slot order at the single dispatch/combine.
Experts sharing the same rounded capacity are grouped, at most eight per group.
The outer VJP assembles each disjoint master-gradient bank exactly once.
"""
from dataclasses import dataclass
import numpy as np


NAMES = ('up_A', 'up_B', 'dn_A', 'dn_B')


@dataclass(frozen=True)
class Bucket:
    expert_ids: tuple
    capacity: int
    offset: int

    @property
    def rows(self):
        return len(self.expert_ids) * self.capacity


@dataclass(frozen=True)
class Plan:
    rows: np.ndarray
    indices: np.ndarray
    counts: np.ndarray
    buckets: tuple
    order: np.ndarray
    inverse: np.ndarray
    active_experts: int
    tokens: int
    topk: int
    alignment: int
    dense_capacity: int
    capacity_mode: str
    minimum_capacity: int
    effective_minimum_capacity: int

    def metadata(self):
        return dict(assignments=self.tokens*self.topk, active_experts=self.active_experts,
                    padded_rows=int(self.rows.size), buckets=len(self.buckets),
                    dense_padded_rows=int(self.counts.size*self.dense_capacity),
                    capacities=[b.capacity for b in self.buckets],
                    capacity_mode=self.capacity_mode,
                    minimum_capacity=self.minimum_capacity,
                    effective_minimum_capacity=self.effective_minimum_capacity,
                    exact_assignment_count=True)


def make_plan(chosen, experts, *, group_size=8, alignment=16, capacity_mode='compact', minimum_capacity=16):
    raw = np.asarray(chosen)
    if raw.ndim != 2 or raw.dtype.kind not in 'iu' or raw.size == 0:
        raise ValueError('Expected nonempty integer [tokens,topk] route IDs')
    if experts < 1 or group_size < 1 or alignment != 16:
        raise ValueError('Require positive experts/group_size and selected alignment16')
    if minimum_capacity < alignment or minimum_capacity % alignment:
        raise ValueError('minimum_capacity must be a positive multiple of16, at least16')
    if np.any(raw < 0) or np.any(raw >= experts):
        raise ValueError('Expert ID out of range')
    chosen = raw.astype(np.int32)
    tokens, topk = chosen.shape
    flat = chosen.reshape(-1)
    counts = np.bincount(flat, minlength=experts).astype(np.int64)
    capacity = (counts + alignment - 1) // alignment * alignment
    dense_capacity = int(capacity.max())
    effective_minimum_capacity = min(minimum_capacity,dense_capacity)
    if capacity_mode not in ('compact','global'):
        raise ValueError('capacity_mode must be compact or global')
    if capacity_mode == 'global':
        if minimum_capacity != alignment:
            raise ValueError('Global mode preserves native capacity; minimum_capacity applies only to compact mode')
        capacity = np.where(counts > 0,capacity.max(),0)
    else:
        capacity = np.where(counts > 0,np.maximum(capacity,effective_minimum_capacity),0)
    rows, buckets, ordered = [], [], []
    indices = np.empty(flat.size, np.int32)
    offset = 0
    # Same-capacity grouping gives rows <= assignments+(minimum-1)*active,
    # independent of a pathological maximum count or expert distribution.
    for cap in np.unique(capacity[capacity > 0]):
        ids = np.flatnonzero(capacity == cap)
        for start in range(0, ids.size, group_size):
            group = ids[start:start+group_size]
            buckets.append(Bucket(tuple(int(x) for x in group), int(cap), offset))
            for eid in group:
                assignments = np.flatnonzero(flat == eid)
                padded = np.full(int(cap), -1, np.int32)
                padded[:assignments.size] = assignments // topk
                rows.append(padded)
                indices[assignments] = offset + np.arange(assignments.size, dtype=np.int32)
                offset += int(cap)
                ordered.append(int(eid))
    inactive = np.flatnonzero(counts == 0)
    order = np.array(ordered + inactive.tolist(), np.int32)
    if capacity_mode == 'compact':
        assert offset <= flat.size + (effective_minimum_capacity - 1)*len(ordered)
    if offset >= 2**31 or tokens*topk >= 2**31:
        raise ValueError('Flattened route exceeds int32 indexing')
    return Plan(np.concatenate(rows), indices.reshape(tokens,topk), counts,
                tuple(buckets), order, np.argsort(order).astype(np.int32),
                len(ordered), tokens, topk, alignment, dense_capacity,capacity_mode,
                minimum_capacity,effective_minimum_capacity)


def _materialized_qmm(x,words,scales,biases,*,transpose):
    """Keep small singleton buckets on the qualified batched-QMM path.

    M<512 singleton buckets retain batch2 duplication to avoid native split-K
    rounding changes. At M>=512 the actual2048/2304 projections select split1,
    and native batch1 passed exact component gates without duplicate work.
    No canonical master or input is mutated, and no duplicate is accumulated.
    Full-learner integration of this large-singleton policy is a separate gate.
    """
    import mlx.core as mx
    singleton = x.shape[0] == 1 and x.shape[-2] < 512
    if singleton:
        if any(a.ndim != 3 or a.shape[0] != 1 for a in (x,words,scales,biases)):
            raise ValueError('Singleton QMM requires aligned3D bucket operands')
        x,words,scales,biases = (mx.broadcast_to(a,(2,*a.shape[1:]))
                                for a in (x,words,scales,biases))
    out=mx.quantized_matmul(x,words,scales,biases,transpose=transpose,group_size=64,bits=2)
    return out[:1] if singleton else out


def _projection_apply(projection, expert_ids, projection_mode):
    import mlx.core as mx
    if projection.dequant_gemm:
        raise ValueError('Only selected native affine2-bit projection supported')

    @mx.custom_function
    def apply(x):
        if projection_mode == 'materialized':
            return _materialized_qmm(x,projection.words[expert_ids],
                                      projection.scales[expert_ids],projection.biases[expert_ids],
                                      transpose=True)
        # Matrix-level gather avoids copying the full frozen banks into buckets.
        return mx.gather_qmm(x, projection.words, projection.scales,
                            projection.biases, rhs_indices=expert_ids,
                            transpose=True, group_size=64, bits=2)

    @apply.vjp
    def vjp(primals, cotangent, output):
        if projection.jit_transpose:
            from packing import transpose2
            # Only this active bucket's selected original words are materialized.
            words = transpose2(projection.words[expert_ids])
            # iter73 (iter35's backward half, re-priced alone under the
            # wired/cap-85 regime): transposed scales/biases are
            # expert-invariant (scalar alpha), so broadcast one cached
            # plane pair per projection instead of a fresh dense fill +
            # negation per bucket. Every element value is bit-identical
            # to the dense fill.
            planes = getattr(projection, '_jt_planes', None)
            if planes is None:
                plane = mx.full((1, *words.shape[1:-1], words.shape[-1]//4),
                                projection.alpha, mx.bfloat16)
                planes = projection._jt_planes = (plane, -plane)
            scales = mx.broadcast_to(planes[0],
                                     (*words.shape[:-1], words.shape[-1]//4))
            biases = mx.broadcast_to(planes[1], scales.shape)
            if projection_mode == 'materialized':
                return _materialized_qmm(cotangent,words,scales,biases,transpose=True)
            return mx.quantized_matmul(cotangent,words,scales,biases,
                                      transpose=True,group_size=64,bits=2)
        if projection.transpose_words is not None:
            if projection_mode == 'materialized':
                return _materialized_qmm(cotangent,projection.transpose_words[expert_ids],
                                          projection.transpose_scales[expert_ids],projection.transpose_biases[expert_ids],
                                          transpose=True)
            return mx.gather_qmm(cotangent, projection.transpose_words,
                                projection.transpose_scales, projection.transpose_biases,
                                rhs_indices=expert_ids, transpose=True, group_size=64, bits=2)
        if projection_mode == 'materialized':
            return _materialized_qmm(cotangent,projection.words[expert_ids],
                                      projection.scales[expert_ids],projection.biases[expert_ids],
                                      transpose=False)
        return mx.gather_qmm(cotangent, projection.words, projection.scales,
                            projection.biases, rhs_indices=expert_ids,
                            transpose=False, group_size=64, bits=2)
    return apply


def forward(layer, params, x, weights, plan, *, projection_mode='gather', backward_capacity_mode='compact', backward_minimum_batch=1):
    """Same layer contract except a compact Plan, constructed from chosen IDs.

    First-order VJP only. There is no mx.eval-in-VJP memory-bound claim: the
    bound is on actual padded rows, and on full-master gradient graph edges.
    Per-bucket GEMM shapes differ and require independent numerical gates.
    """
    import mlx.core as mx
    from routing import dispatch, combine
    if not layer.metal_routing:
        raise ValueError('Qualification requires selected Metal dispatch/combine')
    if projection_mode not in ('gather','materialized'):
        raise ValueError('projection_mode must be gather or materialized')
    if backward_capacity_mode not in ('compact','global'):
        raise ValueError('backward_capacity_mode must be compact or global')
    if backward_minimum_batch not in (1,2,8,20):
        raise ValueError('backward_minimum_batch must be1,2,8 or20')
    if not isinstance(plan, Plan) or x.shape[0] != plan.tokens or weights.shape != plan.indices.shape:
        raise ValueError('Invalid compact route plan or token/weight shape')
    experts = plan.counts.size
    if any(params[name].shape[0] != experts for name in NAMES):
        raise ValueError('Canonical master expert dimension mismatch')
    rows, indices = mx.array(plan.rows), mx.array(plan.indices)
    inverse = mx.array(plan.inverse)
    prepared = []
    for bucket in plan.buckets:
        ids = mx.array(bucket.expert_ids, mx.int32)
        prepared.append((bucket, ids, _projection_apply(layer.up, ids,projection_mode),
                         _projection_apply(layer.dn, ids,projection_mode)))

    def block(px, a, b, c, d, up, dn):
        pre = up(px) + (px @ a.astype(mx.bfloat16).swapaxes(-1,-2)) @ b.astype(mx.bfloat16).swapaxes(-1,-2)
        h = mx.square(mx.maximum(pre.astype(mx.float32), 0)).astype(mx.bfloat16)
        return dn(h) + (h @ c.astype(mx.bfloat16).swapaxes(-1,-2)) @ d.astype(mx.bfloat16).swapaxes(-1,-2)

    @mx.custom_function
    def bank(packed, a, b, c, d):
        outputs = []
        for bucket, ids, up, dn in prepared:
            px = packed[bucket.offset:bucket.offset+bucket.rows].reshape(
                len(bucket.expert_ids),bucket.capacity,packed.shape[-1])
            outputs.append(block(px,a[ids],b[ids],c[ids],d[ids],up,dn).reshape(-1,x.shape[-1]))
        return mx.concatenate(outputs, axis=0)

    @bank.vjp
    def bank_vjp(primals, cotangent, output):
        packed, *masters = primals
        dxs, banks = [], [[],[],[],[]]
        for bucket, ids, up, dn in prepared:
            shape = (len(bucket.expert_ids),bucket.capacity,packed.shape[-1])
            px = packed[bucket.offset:bucket.offset+bucket.rows].reshape(shape)
            dy = cotangent[bucket.offset:bucket.offset+bucket.rows].reshape(shape)
            # Opt-in conservative backward: preserve native token-axis M/K for
            # every base/adapter GEMM, including four adapter wgrad reductions.
            # Forward rows/dispatch/combination remain compact. No input master
            # is changed and padded rows have zero activation and cotangent.
            # Actual peak needs a gate: lazy bucket graphs may coexist.
            if backward_capacity_mode == 'global':
                extra = plan.dense_capacity - bucket.capacity
                if extra < 0:
                    raise ValueError('Bucket capacity exceeds original native capacity')
                if extra:
                    px = mx.pad(px,((0,0),(0,extra),(0,0)))
                    dy = mx.pad(dy,((0,0),(0,extra),(0,0)))
            selected_masters=[master[ids] for master in masters]
            original_batch=len(bucket.expert_ids)
            duplicate = backward_minimum_batch>original_batch
            if duplicate:
                repeat=mx.arange(backward_minimum_batch)%original_batch
                px,dy = px[repeat],dy[repeat]
                selected_masters=[value[repeat] for value in selected_masters]
                # Independent duplicated batch primals: their VJP returns
                # separate expert gradients; retain only the original prefix.
                # Do not differentiate the broadcast back into the master bank.
                repeated_ids=ids[repeat]
                up=_projection_apply(layer.up,repeated_ids,projection_mode)
                dn=_projection_apply(layer.dn,repeated_ids,projection_mode)
            _, gradients = mx.vjp(lambda v,a,b,c,d: block(v,a,b,c,d,up,dn),
                                  [px,*selected_masters], [dy])
            if duplicate:
                gradients=[gradient[:original_batch] for gradient in gradients]
            dxs.append(gradients[0][:,:bucket.capacity].reshape(-1,packed.shape[-1])
                       if backward_capacity_mode == 'global'
                       else gradients[0].reshape(-1,packed.shape[-1]))
            for destination, gradient in zip(banks, gradients[1:]):
                destination.append(gradient)
        outputs = [mx.concatenate(dxs,axis=0)]
        for pieces, master in zip(banks, masters):
            inactive = experts - plan.active_experts
            if inactive:
                pieces.append(mx.zeros((inactive,*master.shape[1:]),master.dtype))
            # Unique order: one row/expert. No overlapping scatter or per-bucket
            # full master gradient, and no sum that can reorder contributions.
            outputs.append(mx.concatenate(pieces,axis=0)[inverse])
        return tuple(outputs)

    packed = dispatch(x, rows, indices)
    y = bank(packed, *(params[name] for name in NAMES))
    return combine(y, weights, indices)
