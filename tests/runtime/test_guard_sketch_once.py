"""The guards' sketches of one offer from one pass over its positions.

A home's guards sketch every offer of a cohort at two or three sizes (duplicates 256, direction 8,192,
audit 512).  Each call hashed the offer's positions again (five 64-bit passes over 6 million positions at
launch shape).  ``_sketch_sparse_offer_dims`` hashes once; every sketch is the same array, bit for bit.
"""
from __future__ import annotations

import numpy as np
import pytest

from mesh.guards import direction as D


def _offer(n: int, numel: int, seed: int):
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(numel, size=n, replace=False)).astype(np.int64)
    vals = (rng.standard_normal(n) * 0.01).astype(np.float32)
    return pos, vals


@pytest.mark.parametrize("numel,n", [(1_000_000, 125_000), (300, 40), (8192, 1000), (5000, 0), (70_000, 70_000)])
def test_the_sketches_are_the_same_arrays(numel, n):
    pos, vals = _offer(n, numel, seed=numel + n)
    dims = [min(numel, 256), min(numel, 8192), min(numel, 512)]
    got = _three(pos, vals, numel, dims)
    for d, sk in zip(dims, got):
        want = D._sketch_sparse_offer(pos, vals, numel=numel, dim=d)
        assert sk.dtype == want.dtype and sk.shape == want.shape
        assert sk.tobytes() == want.tobytes()


def _three(pos, vals, numel, dims):
    """The three sketches the way the tree under test makes them (three calls on a tree without the function)."""
    fn = getattr(D, "_sketch_sparse_offer_dims", None)
    if fn is not None:
        return fn(pos, vals, numel=numel, dims=dims)
    return [D._sketch_sparse_offer(pos, vals, numel=numel, dim=d) for d in dims]


def test_the_positions_are_hashed_once_for_all_sizes(monkeypatch):
    pos, vals = _offer(50_000, 1_000_000, seed=3)
    passes = []
    real = np.where

    def counting(*a, **kw):                      # one sign selection for every hash pass
        passes.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(D.np, "where", counting)
    _three(pos, vals, 1_000_000, [256, 8192, 512])
    assert len(passes) == 1, f"{len(passes)} hash passes for three sketches"
