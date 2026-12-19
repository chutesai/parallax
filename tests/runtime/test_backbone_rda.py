"""Hub-side sparse RDA must match the torch original EXACTLY.

The backbone lane's merge is non-linear, so moving it to the hub means
re-implementing it -- and a re-implementation that drifts from the original
does not raise. Shapes stay correct, training continues, and the fleet simply
takes a slightly wrong outer step on every boundary for the rest of the run.
That is the same class of silent divergence that hid five differences inside
one hand-written Muon substep earlier in this project.

So every property is pinned against
`mesh.runtime.coupled_sparse_rda.consensus_tempered_rda` directly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mesh.runtime.backbone.aggregate import (
    MergeError,
    SparseRDAAccumulator,
    consensus_tempered_rda as rda_numpy,
    decode_sparse,
    encode_sparse,
)
from mesh.runtime.coupled_sparse_rda import (
    consensus_tempered_rda as rda_torch,
)


def _compare(directions: torch.Tensor, norms: torch.Tensor, *, cap: float):
    want, want_metrics = rda_torch(directions, norms, max_amplification=cap)
    got, got_metrics = rda_numpy(
        directions.numpy(), norms.numpy(), max_amplification=cap
    )
    return want, want_metrics, torch.from_numpy(got), got_metrics


@pytest.mark.parametrize("peers,values,cap", [
    (3, 512, 4.0), (8, 1024, 1.5), (24, 256, 2.5), (2, 4096, 4.0),
])
def test_matches_torch_implementation(peers, values, cap):
    torch.manual_seed(peers * 100 + values)
    directions = torch.randn(peers, values)
    norms = torch.rand(peers) * 10.0
    want, want_m, got, got_m = _compare(directions, norms, cap=cap)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    for key in ("direction_consensus", "rda_requested_amplification",
                "rda_accepted_amplification", "rda_output_norm"):
        assert abs(float(want_m[key]) - got_m[key]) < 1e-4, (
            f"{key}: torch {float(want_m[key])} vs numpy {got_m[key]}"
        )


def test_matches_torch_when_peers_disagree_and_the_cap_binds():
    """The cap is the whole point: disagreement must not be amplified away."""
    torch.manual_seed(7)
    # Near-orthogonal peers -> tiny consensus -> requested amplification huge.
    directions = torch.eye(6)[:6] * 3.0
    norms = torch.ones(6) * 2.0
    want, want_m, got, got_m = _compare(directions, norms, cap=1.5)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)
    assert got_m["rda_requested_amplification"] > 1.5
    assert abs(got_m["rda_accepted_amplification"] - 1.5) < 1e-6, (
        "the amplification cap did not bind"
    )


def test_matches_torch_with_silent_peers():
    """A peer contributing nothing must not drag the direction toward zero."""
    torch.manual_seed(11)
    directions = torch.randn(5, 128)
    directions[1] = 0.0
    directions[3] = 0.0
    norms = torch.rand(5) * 4.0
    want, _wm, got, got_m = _compare(directions, norms, cap=4.0)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    assert got_m["direction_consensus"] > 0.0


def test_all_silent_returns_zero_like_torch():
    directions = torch.zeros(4, 64)
    norms = torch.zeros(4)
    want, _wm, got, got_m = _compare(directions, norms, cap=2.0)
    assert torch.equal(got, want)
    assert got_m["rda_output_norm"] == 0.0


def test_sparse_wire_roundtrip_is_exact():
    rng = np.random.default_rng(0)
    numel = 100_000
    nnz = numel // 8
    indices = np.sort(rng.choice(numel, nnz, replace=False)).astype(np.int32)
    values = rng.standard_normal(nnz).astype(np.float32)
    blob = encode_sparse(indices, values, numel=numel, exact_norm=3.25)
    back = decode_sparse(blob)
    assert back["numel"] == numel
    assert back["exact_norm"] == 3.25
    assert np.array_equal(back["indices"], indices)
    assert np.array_equal(back["values"], values)
    # Sparse must actually be smaller than dense, or there is no point.
    assert len(blob) < numel * 4


def test_accumulator_merge_equals_direct_torch_merge():
    """End to end: sparse contributions in, torch-identical merge out."""
    rng = np.random.default_rng(3)
    numel, peers, density = 4096, 4, 0.125
    nnz = int(numel * density)
    acc = SparseRDAAccumulator(numel, max_amplification=3.0)
    dense = torch.zeros(peers, numel)
    norms = torch.zeros(peers)
    # Deliberately add out of composer order: the merge must densify in
    # canonical order regardless of arrival, or two backbones could differ.
    for composer_id in (2, 0, 3, 1):
        idx = np.sort(rng.choice(numel, nnz, replace=False)).astype(np.int32)
        val = rng.standard_normal(nnz).astype(np.float32)
        exact = float(abs(rng.standard_normal()) * 5 + 1)
        acc.add(
            decode_sparse(encode_sparse(idx, val, numel=numel, exact_norm=exact)),
            composer_id=composer_id,
        )
        dense[composer_id, torch.from_numpy(idx).long()] = torch.from_numpy(val)
        norms[composer_id] = exact

    merged, metrics = acc.merge()
    want, _ = rda_torch(dense, norms, max_amplification=3.0)
    torch.testing.assert_close(
        torch.from_numpy(merged), want, atol=1e-5, rtol=1e-5
    )
    assert metrics["direction_consensus"] > 0.0


def test_partial_carries_raw_contributions_not_a_pre_reduction():
    """A non-linear merge cannot be pre-reduced per region.

    Normalizing a regional average first gives a DIFFERENT answer than
    normalizing each peer, so a region partial must ship the raw set. This
    pins that, because a "clever" optimisation here would be invisible.
    """
    rng = np.random.default_rng(5)
    numel, nnz = 2048, 256
    left = SparseRDAAccumulator(numel, max_amplification=2.0)
    right = SparseRDAAccumulator(numel, max_amplification=2.0)
    everything = SparseRDAAccumulator(numel, max_amplification=2.0)
    for composer_id in range(6):
        idx = np.sort(rng.choice(numel, nnz, replace=False)).astype(np.int32)
        val = rng.standard_normal(nnz).astype(np.float32)
        item = decode_sparse(
            encode_sparse(idx, val, numel=numel, exact_norm=2.0 + composer_id)
        )
        (left if composer_id % 2 == 0 else right).add(item, composer_id=composer_id)
        everything.add(dict(item), composer_id=composer_id)

    # Ship the region partial across and combine.
    shipped = SparseRDAAccumulator.from_partial_bytes(right.to_partial_bytes())
    combined = SparseRDAAccumulator(numel, max_amplification=2.0)
    combined.absorb(left)
    combined.absorb(shipped)
    assert combined.contributors == set(range(6))

    merged_split, _ = combined.merge()
    merged_whole, _ = everything.merge()
    np.testing.assert_allclose(merged_split, merged_whole, atol=1e-6)


def test_duplicate_contribution_is_refused():
    acc = SparseRDAAccumulator(64, max_amplification=2.0)
    item = decode_sparse(
        encode_sparse(np.array([1, 2], dtype=np.int32),
                      np.array([1.0, 2.0], dtype=np.float32),
                      numel=64, exact_norm=1.0)
    )
    acc.add(item, composer_id=3)
    with pytest.raises(MergeError):
        acc.add(item, composer_id=3)
