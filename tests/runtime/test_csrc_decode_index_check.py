"""The duplicate-index check of a sparse offer packet (``csrda_wire._decode_packet``).

A home decodes every offer twice (when it arrives, and again in node order when the round closes) and
a relay decodes it too.  The check that no block names a position twice sorted every block of every
packet: on the kept real offers (one learner of the hardware run a hardware run, 21.7 MB an offer) that sort
was 56 percent of the decoder's processor time.  A block whose positions rise strictly cannot hold a
duplicate, and the codec writes them so: such a packet is now settled by one comparison pass.  What is
accepted and what is refused is unchanged.
"""
from __future__ import annotations

import numpy as np
import pytest

from mesh.runtime.backbone import csrda_wire as W

BLOCK = 64
K = 8
N_BLOCKS = 5
NUMEL = BLOCK * N_BLOCKS


def _frame(indices: np.ndarray) -> bytes:
    rng = np.random.default_rng(7)
    values = rng.integers(-7, 8, size=(N_BLOCKS, K)).astype(np.int8)
    scales = np.full(N_BLOCKS, 0.01, dtype=np.float32)
    pkt = W.Packet(sparse=True, k=K, values=values, scales=scales, indices=indices.astype(np.uint16))
    head = W._CSRC_HEAD.pack(W.CSRC_MAGIC, W.WIRE_VERSION, 0, 3, 1, 9, 11, 12, 13, 14, 0, BLOCK, 4, 1)
    return b"".join([
        head, np.zeros(W._SUMMARY_LEN, dtype=np.float32).tobytes(), W._CSRC_KEY.pack(NUMEL, N_BLOCKS, W.LANE_NORMAL),
        W._encode_packet(pkt, n_blocks=N_BLOCKS, value_bits=4), b"\x00",
    ])


def _rising() -> np.ndarray:
    rng = np.random.default_rng(3)
    return np.stack([np.sort(rng.choice(BLOCK, size=K, replace=False)) for _ in range(N_BLOCKS)])


def _count_sorts(monkeypatch) -> list:
    calls: list = []
    real = np.sort

    def counting(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(np, "sort", counting)
    return calls


def test_a_packet_whose_positions_rise_is_not_sorted(monkeypatch):
    rising = _rising()
    blob = _frame(rising)
    calls = _count_sorts(monkeypatch)
    out = W.decode_contribution(blob)
    assert np.array_equal(out.keys[0].fresh.indices, rising)
    assert calls == [], f"{len(calls)} sorts for a packet in the codec's own order"


def test_unique_positions_in_another_order_are_accepted_as_before(monkeypatch):
    idx = _rising()[:, ::-1].copy()                     # every block falling: unique, not rising
    calls = _count_sorts(monkeypatch)
    out = W.decode_contribution(_frame(idx))
    assert np.array_equal(out.keys[0].fresh.indices, idx)
    assert len(calls) == 1                              # judged by the sort, as before


@pytest.mark.parametrize("how", ["neighbours", "apart", "last_block_only"])
def test_a_position_named_twice_is_refused(how):
    idx = _rising()
    if how == "neighbours":
        idx[2, 4] = idx[2, 3]                           # still not falling, but not strictly rising
    elif how == "apart":
        idx[1, 6] = idx[1, 0]
    else:
        idx[N_BLOCKS - 1, K - 1] = idx[N_BLOCKS - 1, K - 2]
    with pytest.raises(W.CsrdaWireError, match="duplicate index within a block"):
        W.decode_contribution(_frame(idx))


def test_one_position_a_block_needs_no_check():
    global K
    saved = K
    try:
        K = 1
        idx = np.arange(N_BLOCKS).reshape(N_BLOCKS, 1)
        out = W.decode_contribution(_frame(idx))
        assert np.array_equal(out.keys[0].fresh.indices, idx)
    finally:
        K = saved
