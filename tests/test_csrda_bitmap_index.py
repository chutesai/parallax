"""csrda sparse packets: bitmap index form is lossless and smaller at d>=1/16.

Review rank 4 (2026-08-23): u16 indices cost 16*k bits per block; a bitmap
costs block_size bits. Production is k=512 on 4096-wide blocks (d=0.125):
1024 B vs 512 B per block on the index half of every sparse packet. The
decoded (indices, values) must be BIT-IDENTICAL -- no mathematical change.
"""

import numpy as np
import pytest

from mesh.runtime.backbone import csrda_wire as W


def _pkt(n_blocks, block_size, k, seed, value_bits=4):
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(block_size, size=k, replace=False) for _ in range(n_blocks)])
    lo, hi = (-8, 7) if value_bits == 4 else (-127, 127)
    vals = rng.integers(lo, hi + 1, size=(n_blocks, k), dtype=np.int16)
    scales = rng.random(n_blocks, dtype=np.float32) + 0.1
    return W.Packet(sparse=True, k=k, values=vals, scales=scales, indices=idx.astype(np.uint16))


def _roundtrip(pkt, n_blocks, block_size, value_bits, bitmap):
    blob = (W._encode_packet_bitmap if bitmap else W._encode_packet)(
        pkt, n_blocks=n_blocks, value_bits=value_bits,
        **({"block_size": block_size} if bitmap else {})
    )
    numel = n_blocks * block_size
    out = W._decode_packet(W._Reader(blob), numel=numel, n_blocks=n_blocks,
                           block_size=block_size, value_bits=value_bits, field="t")
    return blob, out


@pytest.mark.parametrize("value_bits", [4, 8])
def test_bitmap_decodes_bit_identical_to_u16(value_bits):
    n, bs, k = 8, 4096, 512
    pkt = _pkt(n, bs, k, seed=1, value_bits=value_bits)
    _, a = _roundtrip(pkt, n, bs, value_bits, bitmap=False)
    _, b = _roundtrip(pkt, n, bs, value_bits, bitmap=True)
    # compare as scattered reconstructions (index/value PAIRS), order-free
    ra, ma = W.dequantize_packet(a, numel=n * bs, n_blocks=n, block_size=bs)
    rb, mb = W.dequantize_packet(b, numel=n * bs, n_blocks=n, block_size=bs)
    assert np.array_equal(ma, mb)
    assert np.array_equal(ra, rb), "reconstruction must be bit-identical"
    assert abs(W.packet_norm_sq(a) - W.packet_norm_sq(b)) < 1e-9


def test_bitmap_is_half_the_index_bytes_at_production_density():
    n, bs, k = 8, 4096, 512
    pkt = _pkt(n, bs, k, seed=2)
    u16, _ = _roundtrip(pkt, n, bs, 4, bitmap=False)
    bmp, _ = _roundtrip(pkt, n, bs, 4, bitmap=True)
    saved = len(u16) - len(bmp)
    assert saved == n * (2 * k - bs // 8), f"saved {saved}"   # 1024-512 per block
    assert len(bmp) < len(u16)


def test_chooser_picks_bitmap_only_when_cheaper():
    assert W._bitmap_cheaper(512, 4096)          # d=0.125 -> bitmap
    assert W._bitmap_cheaper(257, 4096)          # just over 1/16
    assert not W._bitmap_cheaper(256, 4096)      # exactly 1/16: tie -> u16
    assert not W._bitmap_cheaper(64, 4096)       # d=0.0156 -> u16 smaller


def test_bitmap_rejects_popcount_mismatch():
    n, bs, k = 2, 64, 4
    pkt = _pkt(n, bs, k, seed=3)
    blob = bytearray(W._encode_packet_bitmap(pkt, n_blocks=n, block_size=bs, value_bits=4))
    # flip one bitmap bit (bitmap is the trailing n*bs/8 bytes)
    blob[-1] ^= 0x01
    with pytest.raises(W.CsrdaWireError, match="popcount"):
        W._decode_packet(W._Reader(bytes(blob)), numel=n * bs, n_blocks=n,
                         block_size=bs, value_bits=4, field="t")


def test_old_decoder_flag_space_is_extended_not_reused():
    """sparse byte 2 == bitmap; 0/1 keep their meaning."""
    n, bs, k = 1, 64, 8
    pkt = _pkt(n, bs, k, seed=4)
    u16 = W._encode_packet(pkt, n_blocks=n, value_bits=4)
    bmp = W._encode_packet_bitmap(pkt, n_blocks=n, block_size=bs, value_bits=4)
    assert u16[0] == 1 and bmp[0] == 2


def test_bitmap_is_opt_in_per_generation():
    """Review P0 #6: WIRE_VERSION is unchanged, so an old relay decoder NACKs
    sparse=2 and the client treats that as fatal. Default OFF; the wrapper
    opts in only after every relay PROCESS runs the new decoder."""
    n, bs, k = 1, 4096, 512
    pkt = _pkt(n, bs, k, seed=5)
    import os
    os.environ.pop("MESH_PX_CSRDA_BITMAP_INDEX", None)
    blob = W._encode_packet_auto(pkt, n_blocks=n, block_size=bs, value_bits=4)
    assert blob[0] == 1, "default must be the u16 form"
    os.environ["MESH_PX_CSRDA_BITMAP_INDEX"] = "1"
    try:
        blob = W._encode_packet_auto(pkt, n_blocks=n, block_size=bs, value_bits=4)
        assert blob[0] == 2
    finally:
        os.environ.pop("MESH_PX_CSRDA_BITMAP_INDEX", None)


def test_bitmap_rejects_nonzero_padding():
    """The u16 branch's padding check must apply to the bitmap form too."""
    n, bs, k = 2, 64, 4
    numel = n * bs - 10          # last block has a 10-wide padding tail
    pkt = _pkt(n, bs, k, seed=6)
    # force one index into the padding region of the LAST block with a nonzero value
    pkt.indices[-1, 0] = bs - 1
    pkt.values[-1, 0] = 3
    blob = W._encode_packet_bitmap(pkt, n_blocks=n, block_size=bs, value_bits=4)
    with pytest.raises(W.CsrdaWireError, match="padding"):
        W._decode_packet(W._Reader(blob), numel=numel, n_blocks=n,
                         block_size=bs, value_bits=4, field="t")
