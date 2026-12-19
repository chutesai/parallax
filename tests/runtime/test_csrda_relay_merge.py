"""Streaming-merge exactness pins for the relay-side csrda accumulator.

Reference model: WSC_CSRDA_MERGE.md §2.2 — the rank-order sums the gather
collective computes over dequantized peer packets. The accumulator must
reproduce them under shuffled arrival and under 2-region partial absorption,
and its committed bytes must be identical whichever region grouping produced
them (canonical-order combination).
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.backbone.aggregate import DuplicateContribution, MergeError
from mesh.runtime.backbone.csrda_merge import CsrdaAccumulator
from mesh.runtime.coupled_sparse_rda import _encode_block_packet

BLOCK = 128
GEOM = [("attn.w", 3000, wire.LANE_NORMAL), ("embed", 1500, wire.LANE_SENSITIVE)]
SEM = wire.semantic_hash({"outer_lr": 0.7, "apply_abi": 1})
TOPO = wire.topology_digest(["relay-a:9500", "relay-b:9500"])


def _pkt(t):
    return wire.Packet(
        sparse=not t.dense,
        k=t.values.shape[1],
        values=t.values.numpy(),
        scales=t.scales.numpy() if t.scales.numel() else None,
        indices=t.indices.numpy().astype(np.uint16)
        if t.indices is not None else None,
    )


def make_contribution(box_id: int, *, boundary=9, density=0.25, seed=None,
                      debt=True, zero_normal=False, debt_mag=0.002):
    """One box's CSRC over the shared GEOM, from REAL codec packets."""
    generator = torch.Generator().manual_seed(
        seed if seed is not None else 1000 + box_id
    )
    keys = []
    raw_norm = 0.0
    for name, numel, lane in GEOM:
        delta = torch.randn(numel, generator=generator) * 0.01
        if zero_normal and lane == wire.LANE_NORMAL:
            delta = torch.zeros(numel)
        if lane == wire.LANE_NORMAL:
            raw_norm = float(delta.norm())
            source = delta / max(raw_norm, 1e-24)
            pkt = _encode_block_packet(
                source, density=density, block_size=BLOCK, value_bits=4
            )
        else:
            pkt = _encode_block_packet(
                delta, density=1.0, block_size=BLOCK, value_bits=4
            )
        debt_pkt = None
        if debt:
            offered = torch.randn(numel, generator=generator) * debt_mag
            debt_pkt = _pkt(
                _encode_block_packet(
                    offered, density=density * 0.5, block_size=BLOCK,
                    value_bits=4,
                )
            )
        keys.append(
            wire.ContributionKey(
                numel=numel, n_blocks=-(-numel // BLOCK), lane=lane,
                fresh=_pkt(pkt), debt=debt_pkt,
            )
        )
    summary = np.zeros(8, dtype=np.float32)
    summary[0] = raw_norm
    summary[2:8] = np.float32(0.1) * box_id
    return wire.Contribution(
        fragment_id=2, boundary_index=boundary, box_id=box_id,
        geometry_hash=wire.geometry_hash(GEOM, block_size=BLOCK, value_bits=4),
        semantic_hash=SEM, topology_digest=TOPO,
        ref_hash=0xAB00 + box_id, summary=summary,
        block_size=BLOCK, value_bits=4, keys=keys,
    )


def rank_order_reference(contribs):
    """§2.2 sums computed the collective's way: rank order, per-peer q_i from
    the dequantized packets, sensitive/debt plain sums."""
    ref = {}
    n_nz = 0
    for contrib in sorted(contribs, key=lambda c: c.box_id):
        q_sq = 0.0
        deq = {}
        for (name, numel, lane), key in zip(GEOM, contrib.keys):
            flat, mask = wire.dequantize_packet(
                key.fresh, numel=numel, n_blocks=key.n_blocks,
                block_size=BLOCK,
            )
            deq[name] = (flat, mask, key)
            if lane == wire.LANE_NORMAL:
                q_sq += float(
                    np.sum(np.square(flat, dtype=np.float32), dtype=np.float64)
                )
        q = float(np.sqrt(q_sq))
        if q > 0:
            n_nz += 1
        for (name, numel, lane), _ in zip(GEOM, contrib.keys):
            flat, mask, key = deq[name]
            fresh, fresh_mask, debt, debt_mask = ref.setdefault(
                name,
                (
                    np.zeros(numel, np.float32), np.zeros(numel, bool),
                    np.zeros(numel, np.float32), np.zeros(numel, bool),
                ),
            )
            if lane == wire.LANE_NORMAL:
                if q > 0:
                    fresh += flat * np.float32(1.0 / q)
                    fresh_mask |= mask
            else:
                fresh += flat
                fresh_mask |= mask
            if key.debt is not None:
                debt_flat, dmask = wire.dequantize_packet(
                    key.debt, numel=numel, n_blocks=key.n_blocks,
                    block_size=BLOCK,
                )
                debt += debt_flat
                debt_mask |= dmask
    return ref, n_nz


@pytest.mark.parametrize("n_boxes", [2, 4, 8])
def test_accumulator_matches_rank_order_reference(n_boxes):
    contribs = [make_contribution(box) for box in range(n_boxes)]
    reference, ref_nz = rank_order_reference(contribs)

    order = list(range(n_boxes))
    random.Random(7).shuffle(order)
    acc = CsrdaAccumulator.from_contribution(contribs[order[0]])
    for box in order:
        acc.add(contribs[box], composer_id=100 + box, node_id=box)

    assert acc.n_nz == ref_nz
    assert acc.n_contrib == n_boxes
    assert acc.sum_raw_norms == pytest.approx(
        sum(float(c.summary[0]) for c in contribs), rel=1e-9
    )
    for (name, _numel, _lane), state in zip(GEOM, acc.keys):
        fresh, fresh_mask, debt, debt_mask = reference[name]
        np.testing.assert_allclose(
            state.fresh_sum, fresh, rtol=1e-5, atol=1e-8
        )
        assert np.array_equal(state.fresh_mask, fresh_mask)
        np.testing.assert_allclose(
            state.debt_sum, debt, rtol=1e-5, atol=1e-8
        )
        assert np.array_equal(state.debt_mask, debt_mask)


def test_two_region_partials_match_single_region_and_commit_identically():
    contribs = [make_contribution(box) for box in range(6)]
    # single region
    single = CsrdaAccumulator.from_contribution(contribs[0])
    for box, contrib in enumerate(contribs):
        single.add(contrib, composer_id=100 + box, node_id=box)
    # two regions, canonical (sorted source_relay) absorption at committer
    region_a = CsrdaAccumulator.from_contribution(contribs[0])
    region_b = CsrdaAccumulator.from_contribution(contribs[3])
    for box in (0, 1, 2):
        region_a.add(contribs[box], composer_id=100 + box, node_id=box)
    for box in (3, 4, 5):
        region_b.add(contribs[box], composer_id=100 + box, node_id=box)
    committer = CsrdaAccumulator.from_contribution(contribs[0])
    for partial_bytes in (
        region_a.to_partial_bytes(source_relay="relay-a:9500"),
        region_b.to_partial_bytes(source_relay="relay-b:9500"),
    ):
        committer.absorb(CsrdaAccumulator.from_partial_bytes(partial_bytes))

    for state_s, state_c in zip(single.keys, committer.keys):
        np.testing.assert_allclose(
            state_c.fresh_sum, state_s.fresh_sum, rtol=1e-5, atol=1e-8
        )
        np.testing.assert_allclose(
            state_c.debt_sum, state_s.debt_sum, rtol=1e-5, atol=1e-8
        )
    assert committer.n_nz == single.n_nz
    assert committer.contributor_boxes == single.contributor_boxes

    # identical scalar/identity state => identical committed bytes for the
    # scalar sections; tensor sections compare decoded at tolerance (fp32
    # association across groupings is NOT claimed bit-stable).
    blob_s = single.to_result_bytes(result_dtype=wire.RESULT_F32)
    blob_c = committer.to_result_bytes(result_dtype=wire.RESULT_F32)
    decoded_s = wire.decode_result(blob_s)
    decoded_c = wire.decode_result(blob_c)
    assert np.array_equal(decoded_s.box_ids, decoded_c.box_ids)
    assert np.array_equal(decoded_s.ref_hashes, decoded_c.ref_hashes)
    assert decoded_s.n_nz == decoded_c.n_nz
    for key_s, key_c in zip(decoded_s.keys, decoded_c.keys):
        np.testing.assert_allclose(
            key_c.fresh.values, key_s.fresh.values, rtol=1e-5, atol=1e-8
        )
    # and re-encoding the SAME accumulator is bit-deterministic
    assert single.to_result_bytes(result_dtype=wire.RESULT_F32) == blob_s


def test_result_scalars_support_client_merge_math():
    contribs = [make_contribution(box) for box in range(3)]
    acc = CsrdaAccumulator.from_contribution(contribs[0])
    for box, contrib in enumerate(contribs):
        acc.add(contrib, composer_id=100 + box, node_id=box)
    decoded = wire.decode_result(acc.to_result_bytes(result_dtype=wire.RESULT_F32))
    # mean_raw_norm divisor semantics (contributor renormalization)
    mean_raw = decoded.sum_raw_norms / decoded.n_contrib
    assert mean_raw == pytest.approx(
        np.mean([float(c.summary[0]) for c in contribs]), rel=1e-7
    )
    # cosine stats: sum/min/max per row
    sent = np.stack([c.summary[2:8] for c in contribs]).astype(np.float64)
    np.testing.assert_allclose(decoded.cos_stats[:, 0], sent.sum(axis=0))
    np.testing.assert_allclose(decoded.cos_stats[:, 1], sent.min(axis=0))
    np.testing.assert_allclose(decoded.cos_stats[:, 2], sent.max(axis=0))


def test_zero_normal_contributor_counts_toward_contrib_not_nz():
    live = make_contribution(0)
    silent = make_contribution(1, zero_normal=True)
    acc = CsrdaAccumulator.from_contribution(live)
    acc.add(live, composer_id=100, node_id=0)
    acc.add(silent, composer_id=101, node_id=1)
    assert acc.n_contrib == 2
    assert acc.n_nz == 1  # zero-delta box contributes no direction


def test_rejections_mutate_nothing():
    contribs = [make_contribution(box) for box in range(2)]
    acc = CsrdaAccumulator.from_contribution(contribs[0])
    acc.add(contribs[0], composer_id=100, node_id=0)
    snapshot = [state.fresh_sum.copy() for state in acc.keys]
    ids = (set(acc.contributors), set(acc.contributor_boxes), acc.n_nz)

    with pytest.raises(DuplicateContribution):
        acc.add(contribs[0], composer_id=100, node_id=0)
    wrong_sem = wire.Contribution(
        **{**contribs[1].__dict__, "semantic_hash": SEM + 1}
    )
    with pytest.raises(MergeError, match="semantic"):
        acc.add(wrong_sem, composer_id=101, node_id=1)
    wrong_topo = wire.Contribution(
        **{**contribs[1].__dict__, "topology_digest": TOPO + 1}
    )
    with pytest.raises(MergeError, match="topology"):
        acc.add(wrong_topo, composer_id=101, node_id=1)
    with pytest.raises(MergeError, match="identity"):
        acc.add(contribs[1], composer_id=101, node_id=7)  # header/blob split
    with pytest.raises(MergeError, match="malformed"):
        acc.add(b"garbage", composer_id=101, node_id=1)

    for state, before in zip(acc.keys, snapshot):
        assert np.array_equal(state.fresh_sum, before)
    assert (set(acc.contributors), set(acc.contributor_boxes), acc.n_nz) == ids

    # overlap across partials is fatal
    other = CsrdaAccumulator.from_contribution(contribs[0])
    other.add(contribs[0], composer_id=100, node_id=0)
    with pytest.raises(MergeError, match="double-counts"):
        acc.absorb(other)


def test_streaming_smoke_bounded_memory_many_contributors():
    """64 contributors through one accumulator: state size must not grow
    with N (beyond the O(N) scalar identity lists), and fold cost stays flat."""
    base = make_contribution(0)
    acc = CsrdaAccumulator.from_contribution(base)
    resident_after_first = None
    for box in range(64):
        contrib = make_contribution(box, seed=2000 + box)
        acc.add(contrib, composer_id=100 + box, node_id=box)
        if resident_after_first is None:
            resident_after_first = acc.accumulator_bytes()
        else:
            assert acc.accumulator_bytes() == resident_after_first
    assert acc.n_contrib == 64
    # identity lists are the only O(N) state
    assert len(acc.contributor_boxes) == 64
    blob = acc.to_result_bytes(result_dtype=wire.RESULT_INT8)
    decoded = wire.decode_result(blob)
    assert decoded.n_contrib == 64
    # post-commit release drops arrays but keeps identity for duplicate acks
    acc.release_arrays()
    assert acc.accumulator_bytes() == 0
    assert len(acc.contributor_boxes) == 64
    with pytest.raises(DuplicateContribution):
        acc.add(base, composer_id=100, node_id=0)


@pytest.mark.parametrize(
    "result_dtype,cos_floor,rel_ceiling",
    [
        (wire.RESULT_F16, 0.99999, 1e-3),
        (wire.RESULT_INT8, 0.999, 1e-2),
        # hq4: the validated 4-bit uplink quantizer on the merged sums —
        # measured cos ~0.994-0.996, rel ~0.09-0.11 at these shapes. Coarse
        # by design (the uplink already speaks this precision class); the
        # recipe-level acceptability is the §9 qualification arm's call.
        (wire.RESULT_HQ4, 0.99, 0.15),
    ],
)
def test_quantized_result_bounds(result_dtype, cos_floor, rel_ceiling):
    contribs = [make_contribution(box) for box in range(4)]
    acc = CsrdaAccumulator.from_contribution(contribs[0])
    for box, contrib in enumerate(contribs):
        acc.add(contrib, composer_id=100 + box, node_id=box)
    exact = wire.decode_result(acc.to_result_bytes(result_dtype=wire.RESULT_F32))
    quant = wire.decode_result(acc.to_result_bytes(result_dtype=result_dtype))
    for key_e, key_q in zip(exact.keys, quant.keys):
        for tensor_e, tensor_q in (
            (key_e.fresh, key_q.fresh), (key_e.debt, key_q.debt)
        ):
            reference = tensor_e.values
            got = tensor_q.values
            norm = float(np.linalg.norm(reference))
            if norm == 0.0:
                assert float(np.linalg.norm(got)) == 0.0
                continue
            cos = float(np.dot(got, reference)) / (
                float(np.linalg.norm(got)) * norm
            )
            assert cos > cos_floor
            assert float(np.linalg.norm(got - reference)) / norm < rel_ceiling
            # union zeros bit-preserved through quantization
            assert np.all(got[~tensor_e.touched] == 0.0)


def test_same_seq_ref_cohort_ok_detects_fork() -> None:
    acc = CsrdaAccumulator(
        fragment_id=0, boundary_index=1, block_size=BLOCK,
        geometry_hash=1, semantic_hash=1, topology_digest=1,
        key_shapes=[(8, wire.LANE_NORMAL)], allocate=False,
    )
    acc._boxes[0] = (1.0, 0xAAA, 7)
    acc._boxes[1] = (1.0, 0xAAA, 7)
    assert acc.same_seq_ref_cohort_ok()
    acc._boxes[1] = (1.0, 0xBBB, 7)
    assert not acc.same_seq_ref_cohort_ok()
    # different seqs, different hashes: arrival skew, not a fork
    acc._boxes[1] = (1.0, 0xBBB, 8)
    assert acc.same_seq_ref_cohort_ok()


# ---------------------------------------------------------------------------
# End-state equivalence: the gather collective vs the relay-merge path,
# through the REAL coupled_sparse_rda_collective on both sides.
# ---------------------------------------------------------------------------

import threading

from mesh.runtime.coupled_sparse_rda import (
    CoupledSparseRDAConfig,
    RDACollective,
    TensorFragmentView,
    coupled_sparse_rda_collective,
)

CFG = CoupledSparseRDAConfig(
    density=0.25, debt_density_ratio=0.5, sensitive_density=1.0,
    block_size=BLOCK, value_bits=4, outer_lr=0.7, pull_lr=1.0,
    ramp_boundaries=8,
)
SHAPES = {"attn.w": (3000,), "embed": (1500,)}
SENSITIVE = frozenset({"embed"})
VIEWS = [TensorFragmentView(name="attn.w"), TensorFragmentView(name="embed")]


def _states(n_boxes, seed=42):
    """Replicated refs+momentum, per-box params+debts (the §2.3 invariant's
    precondition)."""
    shared = torch.Generator().manual_seed(seed)
    refs0 = {n: torch.randn(s, generator=shared) * 0.02 for n, s in SHAPES.items()}
    mom0 = {n: torch.randn(s, generator=shared) * 0.003 for n, s in SHAPES.items()}
    out = []
    for box in range(n_boxes):
        g = torch.Generator().manual_seed(seed + 1 + box)
        refs = {n: r.clone() for n, r in refs0.items()}
        mom = {n: m.clone() for n, m in mom0.items()}
        params = {n: r + torch.randn(r.shape, generator=g) * 0.01
                  for n, r in refs0.items()}
        debts = {n: torch.randn(s, generator=g) * 0.005
                 for n, s in SHAPES.items()}
        out.append((params, refs, debts, mom))
    return out


class _BarrierGather(RDACollective):
    def __init__(self, rank, n, shared):
        self._rank, self._n, self._shared = rank, n, shared

    def world_size(self):
        return self._n

    def rank(self):
        return self._rank

    def all_gather(self, out_list, tensor):
        barrier, slots, lock, _calls = self._shared
        with lock:
            call = self._shared[3].setdefault(self._rank, 0)
            self._shared[3][self._rank] = call + 1
            slots.setdefault(call, {})[self._rank] = tensor.clone()
        barrier.wait()
        with lock:
            for r in range(self._n):
                out_list[r].copy_(slots[call][r])
        barrier.wait()


class _LoopbackCoordinator:
    """In-proc relay: real CsrdaAccumulator + real CSRR bytes, one commit."""

    def __init__(self, n_boxes, *, exclude=frozenset(), result_dtype=wire.RESULT_F32):
        self.n = n_boxes
        self.exclude = set(exclude)
        self.result_dtype = result_dtype
        self.lock = threading.Lock()
        self.committed = threading.Event()
        self.acc = None
        self.result_blob = None
        self.expected = self.n - len(self.exclude)
        self.replay_store = {}  # boundary -> MergedResult

    def fold(self, payload, box_id):
        if box_id in self.exclude:
            return
        contrib = wire.decode_contribution(payload)
        with self.lock:
            if self.acc is None:
                self.acc = CsrdaAccumulator.from_contribution(contrib)
            self.acc.add(contrib, composer_id=100 + box_id, node_id=box_id)
            if self.acc.n_contrib >= self.expected:
                self.result_blob = self.acc.to_result_bytes(
                    result_dtype=self.result_dtype
                )
                self.committed.set()

    def fetch(self):
        assert self.committed.wait(timeout=30.0)
        return wire.decode_result(self.result_blob)


class _LoopbackMergeTransport:
    is_csrda_merge_transport = True

    def __init__(self, box_id, coordinator, *, boundary, fragment_id=0,
                 replays=()):
        self._box = box_id
        self._coord = coordinator
        self._boundary = boundary
        self._fragment = fragment_id
        self._replays = list(replays)
        self.topology_digest_value = TOPO

    def world_size(self):
        return self._coord.n

    def rank(self):
        return self._box

    def round_context(self):
        return (self._fragment, self._boundary)

    def settle_missed(self, *, current_boundary, expectations):
        assert expectations["topology_digest"] == TOPO
        return list(self._replays), False

    def exchange_fragment(self, payload):
        self._coord.fold(payload, self._box)
        result = self._coord.fetch()
        included = self._box in set(int(b) for b in result.box_ids)
        return result, included, len(payload), len(self._coord.result_blob)


def _run_boxes(states, group_factory, *, boundary=3):
    metrics_out = [None] * len(states)
    errors = []

    def run(i):
        try:
            params, refs, debts, mom = states[i]
            ages = {v.key: 0 for v in VIEWS}
            _, _, metrics = coupled_sparse_rda_collective(
                parameters=params, fragment_views=VIEWS,
                sensitive_names=SENSITIVE, group=group_factory(i),
                references=refs, debts=debts, momentum_buffers=mom,
                debt_pressure_ages=ages, boundary_index=boundary, config=CFG,
            )
            metrics_out[i] = metrics
        except BaseException as exc:  # noqa: BLE001 - re-raised on main
            errors.append((i, exc))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(states))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        raise AssertionError(f"box {errors[0][0]} failed") from errors[0][1]
    return metrics_out


@pytest.mark.parametrize("n_boxes", [2, 4])
def test_merge_path_matches_gather_collective_end_state(n_boxes):
    gather_states = _states(n_boxes)
    merge_states = _states(n_boxes)

    shared = (threading.Barrier(n_boxes), {}, threading.Lock(), {})
    _run_boxes(gather_states, lambda i: _BarrierGather(i, n_boxes, shared))

    coord = _LoopbackCoordinator(n_boxes)
    merge_metrics = _run_boxes(
        merge_states, lambda i: _LoopbackMergeTransport(i, coord, boundary=3)
    )

    # merge boxes: refs+momentum BIT-identical across boxes
    p0, r0, d0, m0 = merge_states[0]
    for pi, ri, di, mi in merge_states[1:]:
        for name in SHAPES:
            assert torch.equal(r0[name], ri[name])
            assert torch.equal(m0[name], mi[name])
            assert torch.equal(p0[name], pi[name])  # pull_lr=1 snaps to ref
    # and equal to the gather end state within fp32 association tolerance
    gp, gr, gd, gm = gather_states[0]
    for name in SHAPES:
        torch.testing.assert_close(r0[name], gr[name], rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(m0[name], gm[name], rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(p0[name], gp[name], rtol=1e-5, atol=1e-7)
    # per-box debts (local EF) also agree path-to-path
    for (_, _, gdi, _), (_, _, mdi, _) in zip(gather_states, merge_states):
        for name in SHAPES:
            torch.testing.assert_close(mdi[name], gdi[name], rtol=1e-5, atol=1e-7)
    # merge metrics carry the lane fields + csrda extras
    for metrics in merge_metrics:
        assert metrics["csrda_included"] == 1
        assert metrics["csrda_contributors"] == n_boxes
        assert metrics["csrda_settled_through"] == 3
        assert metrics["direction_consensus"] > 0


def test_excluded_box_conserves_delta_and_stays_replicated():
    n_boxes = 3
    states = _states(n_boxes)
    excluded = 2
    before = {
        name: (states[excluded][0][name] - states[excluded][1][name]).clone()
        for name in SHAPES
    }
    debt_before = {name: states[excluded][2][name].clone() for name in SHAPES}

    coord = _LoopbackCoordinator(n_boxes, exclude={excluded})
    metrics = _run_boxes(
        states, lambda i: _LoopbackMergeTransport(i, coord, boundary=3)
    )
    assert metrics[excluded]["csrda_included"] == 0
    assert metrics[0]["csrda_contributors"] == 2

    # replicated state: excluded box == included boxes, bitwise
    for name in SHAPES:
        assert torch.equal(states[excluded][1][name], states[0][1][name])
        assert torch.equal(states[excluded][3][name], states[0][3][name])
    # EF: debt' = debt + fresh (momentum_debt_credit_max = 0 default)
    for name in SHAPES:
        expected = debt_before[name] + before[name]
        torch.testing.assert_close(
            states[excluded][2][name], expected, rtol=1e-6, atol=1e-8
        )


def test_ordered_replay_reconverges_bitwise():
    """Box 2 misses round b=3 entirely; at b=4 it replays the committed
    result then joins the current round. Refs/momentum must be bitwise equal
    to the never-absent boxes."""
    n_boxes = 3
    states = _states(n_boxes)

    # round b=3: boxes 0,1 participate (box 2 completely absent)
    coord3 = _LoopbackCoordinator(n_boxes, exclude={2})
    _run_boxes(
        states[:2], lambda i: _LoopbackMergeTransport(i, coord3, boundary=3)
    )
    round3 = wire.decode_result(coord3.result_blob)

    # local progress on every box between rounds
    g = torch.Generator().manual_seed(9)
    for params, _, _, _ in states:
        for name in SHAPES:
            params[name] += torch.randn(params[name].shape, generator=g) * 0.004

    # round b=4: all three; box 2 replays round 3 first
    coord4 = _LoopbackCoordinator(n_boxes)
    def factory(i):
        return _LoopbackMergeTransport(
            i, coord4, boundary=4, replays=([round3] if i == 2 else ())
        )
    metrics = _run_boxes(states, factory, boundary=4)
    assert metrics[2]["csrda_replayed_rounds"] == 1
    assert metrics[0]["csrda_replayed_rounds"] == 0

    for name in SHAPES:
        assert torch.equal(states[2][1][name], states[0][1][name])
        assert torch.equal(states[2][3][name], states[0][3][name])
        assert torch.equal(states[2][0][name], states[0][0][name])


# ---------------------------------------------------------------------------
# Result-dtype (downlink quantization) EF accounting — WSC_CSRDA_MERGE.md
# §2.3: downlink quantization perturbs the SHARED applied update identically
# on every box and has NO EF residual. The debt recursion consumes only
# LOCAL tensors (delta, transmitted reconstructions) plus shared APPLIED
# terms (accepted_debt_scale, momentum credit); a per-element quantization
# error term entering debt would bias EF forever, box-privately.
# ---------------------------------------------------------------------------

from mesh.runtime.coupled_sparse_rda import (  # noqa: E402
    _apply_merged_fragment,
    _csrda_key_order,
    _csrda_merged_from_result,
    _encode_fragment_lanes,
)


def _clone_state(state):
    return tuple({k: t.clone() for k, t in mapping.items()} for mapping in state)


def _committed_pair(result_dtype, *, debt_mag=0.002):
    """One deterministic accumulator, committed as BOTH f32 and quantized."""
    acc = None
    for box in range(3):
        contrib = make_contribution(box, boundary=3, debt_mag=debt_mag)
        if acc is None:
            acc = CsrdaAccumulator.from_contribution(contrib)
        acc.add(contrib, composer_id=100 + box, node_id=box)
    exact = wire.decode_result(acc.to_result_bytes(result_dtype=wire.RESULT_F32))
    quant = wire.decode_result(acc.to_result_bytes(result_dtype=result_dtype))
    return exact, quant


def _apply_result(result, state, *, included):
    params, refs, debts, mom = state
    enc = _encode_fragment_lanes(
        parameters=params, fragment_views=VIEWS, sensitive_names=SENSITIVE,
        references=refs, debts=debts, momentum_buffers=mom,
        boundary_index=3, config=CFG,
    )
    key_order = _csrda_key_order(VIEWS)
    merged = _csrda_merged_from_result(
        result, enc, key_order=key_order, config=CFG, boundary_index=3
    )
    metrics = _apply_merged_fragment(
        enc, fragment_views=VIEWS, fresh_merged=merged[0],
        debt_merged=merged[1], rda_metrics=merged[2],
        peer_alignment_stats=merged[3], boundary_index=3, config=CFG,
        force_fresh_only=False, debt_pressure_ages=None, included=included,
    )
    return enc, metrics


@pytest.mark.parametrize(
    "result_dtype", [wire.RESULT_F16, wire.RESULT_INT8, wire.RESULT_HQ4]
)
def test_result_quantization_never_biases_ef_excluded(result_dtype):
    """Excluded/replay apply: debt' = debt + fresh − credit with ZEROED
    transmitted reconstructions. No merged tensor touches the debt at the
    production default (momentum_debt_credit_max = 0), so debts must be
    BIT-identical between an f32 and a quantized committed result — even
    though the refs they advance differ by the (shared, bounded)
    quantization of the update."""
    exact, quant = _committed_pair(result_dtype)
    state_exact = _clone_state(_states(1)[0])
    state_quant = _clone_state(state_exact)

    _apply_result(exact, state_exact, included=False)
    _apply_result(quant, state_quant, included=False)

    for name in SHAPES:
        assert torch.equal(state_exact[2][name], state_quant[2][name]), (
            f"debt for {name} absorbed a result-quantization residual"
        )
        # sanity: the shared update genuinely differed (the quantizer did
        # something), so the equality above is not vacuous
    assert any(
        not torch.equal(state_exact[1][name], state_quant[1][name])
        for name in SHAPES
    )


@pytest.mark.parametrize(
    "result_dtype", [wire.RESULT_F16, wire.RESULT_INT8, wire.RESULT_HQ4]
)
def test_result_quantization_ef_difference_is_only_the_shared_scale(
    result_dtype,
):
    """Included apply: the ONLY route by which the result dtype reaches the
    debt recursion is the lane's shared accepted_debt_scale (a scalar every
    box derives identically from the committed bytes). Pin it exactly:

        debt_quant − debt_f32 = (λ_f32 − λ_quant) · local_debt_transmitted

    element for element, so no per-element quantization error can hide in
    the difference.

    NON-VACUITY (Review r1 #10): with small offered debts the caps never
    engage, both lambdas sit at exactly 1.0, and predicted == observed == 0
    proves nothing. The fixture therefore OFFERS debt far above the debt
    caps (debt_mag >> fresh), so accepted_debt_scale = cap/debt_norm < 1 is
    a genuine function of the (quantized) merged tensors — the test asserts
    the lambdas actually DIFFER between f32 and the quantized result, and
    that the observed debt difference is nonzero, before pinning the
    identity."""
    exact, quant = _committed_pair(result_dtype, debt_mag=0.25)
    state_exact = _clone_state(_states(1)[0])
    state_quant = _clone_state(state_exact)
    debt_before = {n: state_exact[2][n].clone() for n in SHAPES}

    enc_exact, metrics_exact = _apply_result(exact, state_exact, included=True)
    _enc_quant, metrics_quant = _apply_result(quant, state_quant, included=True)

    engaged_lanes = 0
    for name in SHAPES:
        lane = "sensitive" if name in SENSITIVE else "normal"
        lam_exact = float(metrics_exact[f"{lane}_accepted_debt_scale"])
        lam_quant = float(metrics_quant[f"{lane}_accepted_debt_scale"])
        if lam_exact < 1.0 and lam_exact != lam_quant:
            engaged_lanes += 1
        predicted = (
            enc_exact.local_debt_transmitted[name].float()
            * (lam_exact - lam_quant)
        )
        observed = state_quant[2][name].float() - state_exact[2][name].float()
        torch.testing.assert_close(observed, predicted, rtol=1e-5, atol=1e-7)
        if lam_exact != lam_quant:
            # the identity is exercised with a genuinely nonzero difference
            assert float(observed.abs().max()) > 0.0
        # and the debt actually moved this boundary (non-vacuous)
        assert not torch.equal(state_exact[2][name], debt_before[name])
    # At least one lane's cap must have engaged AND produced differing
    # shared scales, or this test proved nothing about the scale route.
    assert engaged_lanes >= 1, (
        f"vacuous fixture: lambdas exact/quant identical or uncapped "
        f"(normal {metrics_exact['normal_accepted_debt_scale']}/"
        f"{metrics_quant['normal_accepted_debt_scale']}, sensitive "
        f"{metrics_exact['sensitive_accepted_debt_scale']}/"
        f"{metrics_quant['sensitive_accepted_debt_scale']})"
    )


def test_contributor_pairs_lifecycle():
    """The four `_pairs` invariants the pre-decode duplicate shortcut
    stands on (Review r5/r6): direct folds populate exact pairs; partial
    rehydration provably carries NONE (the CSRP wire's composer/box lists
    are independently sorted); absorb preserves only known provenance; and
    release_arrays retains the pairs (retry acks outlive the arrays)."""
    acc = None
    for box in (7, 8):
        contrib = make_contribution(box, boundary=5)
        if acc is None:
            acc = CsrdaAccumulator.from_contribution(contrib)
        acc.add(contrib, composer_id=100 + box, node_id=box)
    # 1. direct folds -> exact pairs, never the Cartesian product
    assert acc.contributor_pairs == {(107, 7), (108, 8)}
    assert (107, 8) not in acc.contributor_pairs

    # 2. a rehydrated partial carries NO pairs
    rehydrated = CsrdaAccumulator.from_partial_bytes(
        acc.to_partial_bytes(source_relay="relay-a:9500")
    )
    assert rehydrated.contributor_pairs == set()
    assert rehydrated.contributor_boxes == {7, 8}  # identity sets intact

    # 3. absorb unions only known-provenance pairs
    committer_contrib = make_contribution(9, boundary=5)
    committer = CsrdaAccumulator.from_contribution(committer_contrib)
    committer.add(committer_contrib, composer_id=109, node_id=9)
    committer.absorb(rehydrated)
    assert committer.contributor_pairs == {(109, 9)}
    assert committer.contributor_boxes == {7, 8, 9}

    # 4. release_arrays retains the pairs alongside the identity sets
    acc.release_arrays()
    assert acc.contributor_pairs == {(107, 7), (108, 8)}
