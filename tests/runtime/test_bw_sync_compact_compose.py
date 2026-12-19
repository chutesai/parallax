"""Chain compaction (BANDWIDTH_LEVERS.md lever A): a chain of exact deltas summed into ONE exact delta.

A learner that is k versions behind on a fragment needs bits(Pub[v+k]) - bits(Pub[v]). Any node that
holds the k published blobs can build it without a key: the learner checks the state it installs
against the digest in the signed record of version v+k.

1. ``compact.compose`` of the published blobs of a chain (exact deltas, plain or inside the zstd
   container) is byte for byte ``exact_delta.encode(Pub[v], Pub[v+k])``: the canonical delta.
2. Positions that return to their old value drop out; the result is never larger than the chain.
3. A chain with a blob that is not an exact delta (a standard 4-bit blob) cannot be composed: refused.
4. Router bit deltas (fp32) compose the same way.
5. Malformed, mismatched or oversized input is refused before anything large is allocated.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from mesh.runtime.trunk_syncer import compact as C
from mesh.runtime.trunk_syncer import exact_delta as XD
from mesh.runtime.trunk_syncer import router_avg as R
from mesh.runtime.trunk_syncer import zblob
from mesh.runtime.trunk_syncer.install import install

N = 50_000


def _chain(k: int, seed: int = 1, share: float = 0.03):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 65536, N, dtype=np.uint16)
    hot = rng.choice(N, N // 10, replace=False)                    # the same tenth moves again and again
    states = [bits.copy()]
    for _ in range(k):
        nxt = states[-1].copy()
        idx = rng.choice(hot, int(share * N), replace=False)
        nxt[idx] = (nxt[idx].astype(np.int32) + rng.choice([-2, -1, 1, 1, 2], idx.size)).astype(np.uint16)
        states.append(nxt)
    return [torch.from_numpy(s.astype(np.int16)).view(torch.bfloat16) for s in states]


def _same(a, b):
    return torch.equal(a.reshape(-1).view(torch.int16), b.reshape(-1).view(torch.int16))


@pytest.mark.parametrize("k", [1, 2, 5, 16])
def test_composed_chain_is_the_canonical_delta_between_the_end_states(k):
    states = _chain(k)
    blobs = [XD.encode(a, b) for a, b in zip(states, states[1:])]
    wrapped = [zblob.wrap(b, 3) if i % 2 else b for i, b in enumerate(blobs)]   # some through the container
    out = C.compose(wrapped, max_numel=N)
    assert out == XD.encode(states[0], states[-1])
    assert _same(install(states[0], out), states[-1])
    assert len(out) <= sum(len(b) for b in blobs)
    if k >= 5:
        assert XD.changed_count(out) < sum(XD.changed_count(b) for b in blobs)   # repeated positions are paid once


def test_positions_that_return_drop_out():
    a = _chain(1)[0]
    b = a.clone()
    b.view(torch.int16)[[5, 77, 4000]] += 1
    c = b.clone()
    c.view(torch.int16)[[5, 4000]] -= 1                               # two of the three go back
    out = C.compose([XD.encode(a, b), XD.encode(b, c)], max_numel=N)
    assert XD.changed_count(out) == 1 and _same(install(a, out), c)
    same = C.compose([XD.encode(a, b), XD.encode(b, a)], max_numel=N)
    assert XD.changed_count(same) == 0 and _same(install(a, same), a)


def test_a_chain_with_a_standard_blob_or_nothing_is_refused():
    states = _chain(2)
    good = XD.encode(states[0], states[1])
    with pytest.raises(C.ComposeError):
        C.compose([good, b"CSRR" + b"\x00" * 64], max_numel=N)
    with pytest.raises(C.ComposeError):
        C.compose([], max_numel=N)
    with pytest.raises(C.ComposeError):
        C.compose([good, XD.encode(states[0][:-1], states[1][:-1])], max_numel=N)      # another fragment's size
    with pytest.raises(C.ComposeError):
        C.compose([good[:-3]], max_numel=N)
    with pytest.raises(C.ComposeError):
        C.compose([good], max_numel=N - 1)                                             # larger than the caller allows
    with pytest.raises(C.ComposeError):
        C.compose([good] * (C.MAX_CHAIN + 1), max_numel=N)


def test_router_bit_deltas_compose():
    g = torch.Generator().manual_seed(4)
    states = [torch.randn(3000, generator=g) * 0.02]
    for _ in range(6):
        states.append((states[-1].double() * (1.0 + 1e-4 * torch.randn(3000, generator=g, dtype=torch.float64))).float())
    blobs = [zblob.wrap(R.bit_delta_encode(a, b), 3) for a, b in zip(states, states[1:])]
    out = C.compose(blobs, max_numel=3000)
    assert out == R.bit_delta_encode(states[0], states[-1])
    got = install(states[0], out)
    assert torch.equal(got.view(torch.int32), states[-1].view(torch.int32))
    with pytest.raises(C.ComposeError):
        C.compose([blobs[0], XD.encode(_chain(1)[0], _chain(1)[1])], max_numel=N)        # two kinds in one chain


def test_wrap_for_the_wire_is_read_by_install():
    states = _chain(8)
    blobs = [zblob.wrap(XD.encode(a, b), 3) for a, b in zip(states, states[1:])]
    wire = C.compose_for_wire(blobs, max_numel=N, zstd_level=3)
    assert zblob.is_zblob(wire) and len(wire) < sum(len(b) for b in blobs)
    assert _same(install(states[0], wire), states[-1])
