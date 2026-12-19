"""Wire-format pins for the relay-merged csrda lane (WSC_CSRDA_MERGE.md §3).

The load-bearing assertion in this file is the dequantization parity test:
the numpy reconstruction the relay folds must be BITWISE identical to the
torch codec's `reconstruction` — that identity is what lets the relay merge
claim exact equivalence to the gather collective's inputs.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.coupled_sparse_rda import _encode_block_packet


def _packet_from_torch(pkt) -> wire.Packet:
    """Convert a torch `_BlockPacket` to the wire Packet shape."""
    return wire.Packet(
        sparse=not pkt.dense,
        k=pkt.values.shape[1] if pkt.values.ndim == 2 else pkt.block_size,
        values=pkt.values.numpy(),
        scales=pkt.scales.numpy() if pkt.scales.numel() else None,
        indices=pkt.indices.numpy().astype(np.uint16)
        if pkt.indices is not None
        else None,
    )


def _contribution(
    *, box_id=3, boundary=7, numels=(1000, 700), lanes=(0, 1),
    density=0.25, debt=True, block_size=128, value_bits=4, seed=0,
) -> tuple:
    """Build a CSRC from REAL torch codec packets. Returns
    (Contribution, [torch reconstructions], [debt reconstructions])."""
    generator = torch.Generator().manual_seed(seed)
    keys = []
    fresh_recons = []
    debt_recons = []
    for numel, lane in zip(numels, lanes):
        source = torch.randn(numel, generator=generator) * 0.01
        pkt = _encode_block_packet(
            source,
            density=1.0 if lane == wire.LANE_SENSITIVE else density,
            block_size=block_size,
            value_bits=value_bits,
        )
        fresh_recons.append(pkt.reconstruction.clone())
        debt_pkt = None
        debt_recon = None
        if debt:
            debt_source = torch.randn(numel, generator=generator) * 0.003
            dp = _encode_block_packet(
                debt_source, density=min(1.0, density * 0.5),
                block_size=block_size, value_bits=value_bits,
            )
            debt_pkt = _packet_from_torch(dp)
            debt_recon = dp.reconstruction.clone()
        debt_recons.append(debt_recon)
        keys.append(
            wire.ContributionKey(
                numel=numel,
                n_blocks=pkt.n_blocks,
                lane=lane,
                fresh=_packet_from_torch(pkt),
                debt=debt_pkt,
            )
        )
    contrib = wire.Contribution(
        fragment_id=5, boundary_index=boundary, box_id=box_id,
        geometry_hash=wire.geometry_hash(
            [(f"key{i}", n, lane) for i, (n, lane) in
             enumerate(zip(numels, lanes))],
            block_size=block_size, value_bits=value_bits,
        ),
        semantic_hash=wire.semantic_hash({"outer_lr": 0.7, "abi": 1}),
        topology_digest=wire.topology_digest(["relay-a:9500", "relay-b:9500"]),
        ref_hash=0xDEAD_BEEF,
        summary=np.arange(8, dtype=np.float32) / 10.0,
        block_size=block_size, value_bits=value_bits, keys=keys,
    )
    return contrib, fresh_recons, debt_recons


def test_int4_pack_round_trip():
    rng = np.random.default_rng(0)
    for count in (1, 2, 7, 4096, 4097):
        values = rng.integers(-8, 8, size=count).astype(np.int8)
        packed = np.frombuffer(wire.pack_int4(values), dtype=np.uint8)
        assert np.array_equal(wire.unpack_int4(packed, count), values)


@pytest.mark.parametrize("value_bits", [4, 8, 16, 32])
@pytest.mark.parametrize("density", [0.25, 1.0])
def test_contribution_round_trip_dequant_parity(value_bits, density):
    contrib, fresh_recons, debt_recons = _contribution(
        density=density, value_bits=value_bits
    )
    blob = wire.encode_contribution(contrib)
    decoded = wire.decode_contribution(blob)
    assert decoded.box_id == contrib.box_id
    assert decoded.geometry_hash == contrib.geometry_hash
    assert decoded.semantic_hash == contrib.semantic_hash
    assert decoded.topology_digest == contrib.topology_digest
    assert decoded.ref_hash == contrib.ref_hash
    assert np.array_equal(decoded.summary, contrib.summary)
    for key, fresh_recon, debt_recon in zip(
        decoded.keys, fresh_recons, debt_recons
    ):
        flat, mask = wire.dequantize_packet(
            key.fresh, numel=key.numel, n_blocks=key.n_blocks,
            block_size=decoded.block_size,
        )
        # THE pin: numpy dequant == torch codec reconstruction, bitwise.
        assert np.array_equal(flat, fresh_recon.numpy())
        assert mask.sum() > 0
        # selected-values norm == reconstruction norm (q_i recompute path)
        assert np.isclose(
            wire.packet_norm_sq(key.fresh),
            float(np.sum(np.square(flat, dtype=np.float32), dtype=np.float64)),
            rtol=1e-6,
        )
        if debt_recon is not None:
            debt_flat, _ = wire.dequantize_packet(
                key.debt, numel=key.numel, n_blocks=key.n_blocks,
                block_size=decoded.block_size,
            )
            assert np.array_equal(debt_flat, debt_recon.numpy())


def test_contribution_peek_matches_decode():
    contrib, _, _ = _contribution()
    blob = wire.encode_contribution(contrib)
    peek = wire.peek_contribution(blob)
    assert peek["fragment_id"] == contrib.fragment_id
    assert peek["boundary_index"] == contrib.boundary_index
    assert peek["box_id"] == contrib.box_id
    assert peek["geometry_hash"] == contrib.geometry_hash
    assert peek["semantic_hash"] == contrib.semantic_hash
    assert peek["topology_digest"] == contrib.topology_digest
    assert peek["n_keys"] == len(contrib.keys)


def test_contribution_rejections():
    contrib, _, _ = _contribution()
    blob = wire.encode_contribution(contrib)
    with pytest.raises(wire.CsrdaWireError):
        wire.decode_contribution(blob[:-3])  # truncated
    with pytest.raises(wire.CsrdaWireError):
        wire.decode_contribution(blob + b"\x00")  # trailing bytes
    with pytest.raises(wire.CsrdaWireError):
        wire.decode_contribution(b"\x00" * len(blob))  # bad magic
    bad_version = bytearray(blob)
    bad_version[4] = 99
    with pytest.raises(wire.CsrdaWireError, match="version"):
        wire.decode_contribution(bytes(bad_version))
    # non-finite summary
    bad = wire.Contribution(
        **{**contrib.__dict__, "summary": np.array(
            [np.nan] + [0.0] * 7, dtype=np.float32)}
    )
    with pytest.raises(wire.CsrdaWireError, match="finite"):
        wire.encode_contribution(bad)


def test_contribution_rejects_out_of_range_index():
    contrib, _, _ = _contribution(density=0.25)
    blob = bytearray(wire.encode_contribution(contrib))
    decoded = wire.decode_contribution(bytes(blob))
    # Corrupt one index beyond block_size by patching the exact byte: find
    # the first sparse key's index array offset by re-encoding with a
    # poisoned packet instead (offset arithmetic is codec-internal).
    key = decoded.keys[0]
    assert key.fresh.sparse
    poisoned_indices = key.fresh.indices.copy()
    poisoned_indices[0, 0] = decoded.block_size  # == block_size, illegal
    poisoned = wire.Contribution(
        **{
            **decoded.__dict__,
            "keys": [
                wire.ContributionKey(
                    numel=key.numel, n_blocks=key.n_blocks, lane=key.lane,
                    fresh=wire.Packet(
                        sparse=True, k=key.fresh.k, values=key.fresh.values,
                        scales=key.fresh.scales, indices=poisoned_indices,
                    ),
                    debt=key.debt,
                ),
                *decoded.keys[1:],
            ],
        }
    )
    bad_blob = wire.encode_contribution(poisoned)
    with pytest.raises(wire.CsrdaWireError, match="index"):
        wire.decode_contribution(bad_blob)


def test_contribution_rejects_dequant_overflow():
    """Finite scales x finite int values whose PRODUCT overflows f32 must be
    wire-invalid: folded, the inf would poison the round's sums and make the
    committed result deterministically unencodable -- one box must never be
    able to do that (its delta belongs in its local EF)."""
    pkt = wire.Packet(
        sparse=False, k=4, values=np.full((1, 4), 7, dtype=np.int8),
        scales=np.array([np.finfo(np.float32).max], dtype=np.float32),
        indices=None,
    )
    contrib = wire.Contribution(
        fragment_id=1, boundary_index=1, box_id=1, geometry_hash=1,
        semantic_hash=1, topology_digest=1, ref_hash=1,
        summary=np.zeros(8, dtype=np.float32), block_size=4, value_bits=4,
        keys=[wire.ContributionKey(numel=4, n_blocks=1, lane=0, fresh=pkt,
                                   debt=None)],
    )
    blob = wire.encode_contribution(contrib)
    with pytest.raises(wire.CsrdaWireError, match="overflows"):
        wire.decode_contribution(blob)


def _one_key_contribution(pkt, *, numel, block_size):
    return wire.Contribution(
        fragment_id=1, boundary_index=1, box_id=1, geometry_hash=1,
        semantic_hash=1, topology_digest=1, ref_hash=1,
        summary=np.zeros(8, dtype=np.float32), block_size=block_size,
        value_bits=4,
        keys=[wire.ContributionKey(numel=numel, n_blocks=1, lane=0,
                                   fresh=pkt, debt=None)],
    )


def test_contribution_rejects_norm_forgery():
    """Duplicate in-block indices and nonzero padding values both break the
    packet_norm_sq == ||reconstruction||^2 identity q_i is recomputed from:
    the scatter drops/overwrites exactly what the norm still counts, so a
    hostile packet could silently fold a mis-scaled direction. Both are
    wire-invalid."""
    # nonzero padding value: numel=3 in one block of 4, dense [1, 0, 0, 7]
    padded = wire.Packet(
        sparse=False, k=4, values=np.array([[1, 0, 0, 7]], dtype=np.int8),
        scales=np.array([1.0], dtype=np.float32), indices=None,
    )
    blob = wire.encode_contribution(
        _one_key_contribution(padded, numel=3, block_size=4)
    )
    with pytest.raises(wire.CsrdaWireError, match="padding"):
        wire.decode_contribution(blob)
    # sparse index into padding with a NONZERO value: same forgery
    sparse_padded = wire.Packet(
        sparse=True, k=2, values=np.array([[1, 7]], dtype=np.int8),
        scales=np.array([1.0], dtype=np.float32),
        indices=np.array([[0, 3]], dtype=np.uint16),  # 3 >= numel=3
    )
    blob = wire.encode_contribution(
        _one_key_contribution(sparse_padded, numel=3, block_size=4)
    )
    with pytest.raises(wire.CsrdaWireError, match="padding"):
        wire.decode_contribution(blob)
    # duplicate block-local index
    doubled = wire.Packet(
        sparse=True, k=2, values=np.array([[3, 5]], dtype=np.int8),
        scales=np.array([1.0], dtype=np.float32),
        indices=np.array([[1, 1]], dtype=np.uint16),
    )
    blob = wire.encode_contribution(
        _one_key_contribution(doubled, numel=4, block_size=4)
    )
    with pytest.raises(wire.CsrdaWireError, match="duplicate"):
        wire.decode_contribution(blob)
    # LEGITIMATE zero-valued padding must pass: the in-tree top-k can
    # select a padding position when the final partial block runs out of
    # nonzero entries -- its quantized value is exactly 0.
    zero_padded = wire.Packet(
        sparse=True, k=2, values=np.array([[1, 0]], dtype=np.int8),
        scales=np.array([1.0], dtype=np.float32),
        indices=np.array([[0, 3]], dtype=np.uint16),
    )
    decoded = wire.decode_contribution(
        wire.encode_contribution(
            _one_key_contribution(zero_padded, numel=3, block_size=4)
        )
    )
    flat, _mask = wire.dequantize_packet(
        decoded.keys[0].fresh, numel=3, n_blocks=1, block_size=4
    )
    assert flat.shape == (3,) and flat[0] == 1.0
    dense_zero_padded = wire.Packet(
        sparse=False, k=4, values=np.array([[1, 2, 0, 0]], dtype=np.int8),
        scales=np.array([1.0], dtype=np.float32), indices=None,
    )
    wire.decode_contribution(
        wire.encode_contribution(
            _one_key_contribution(dense_zero_padded, numel=3, block_size=4)
        )
    )


def _result(
    *, numels=(1000, 700), union_fracs=(0.1, 1.0), result_dtype=wire.RESULT_F32,
    block_size=128, seed=1, debt=True,
):
    rng = np.random.default_rng(seed)
    keys = []
    for numel, frac in zip(numels, union_fracs):
        touched = rng.random(numel) < frac
        values = np.where(
            touched, rng.standard_normal(numel).astype(np.float32) * 0.01, 0.0
        ).astype(np.float32)
        debt_tensor = None
        if debt:
            debt_touched = rng.random(numel) < min(1.0, frac * 0.5 + 0.01)
            debt_values = np.where(
                debt_touched,
                rng.standard_normal(numel).astype(np.float32) * 0.002,
                0.0,
            ).astype(np.float32)
            debt_tensor = wire.ResultTensor(
                values=debt_values, touched=debt_touched
            )
        keys.append(
            wire.ResultKey(
                numel=numel, lane=wire.LANE_NORMAL,
                fresh=wire.ResultTensor(values=values, touched=touched),
                debt=debt_tensor,
            )
        )
    return wire.MergedResult(
        fragment_id=5, boundary_index=7,
        semantic_hash=11, geometry_hash=13, topology_digest=17,
        n_contrib=3, n_nz=2,
        box_ids=np.array([1, 4, 9], dtype=np.uint32),
        raw_norms=np.array([0.5, 0.25, 0.75], dtype=np.float32),
        ref_hashes=np.array([10, 20, 30], dtype=np.uint64),
        sum_raw_norms=1.5,
        cos_stats=np.tile(
            np.array([0.3, -0.1, 0.9], dtype=np.float64), (6, 1)
        ),
        block_size=block_size, result_dtype=result_dtype, keys=keys,
    )


# Per-dtype relative round-trip error ceilings. hq4 is the validated 4-bit
# uplink quantizer applied to the merged sums (scale = absmax/7, [-7, 7]):
# ~16 levels per block, measured rel ~0.07-0.12 at these shapes — coarse by
# design; its acceptability is a RECIPE fact (the uplink is the same class),
# gated by the §9 qualification arm, not by this ceiling.
_ROUND_TRIP_REL = {
    wire.RESULT_F16: 1e-3,
    wire.RESULT_INT8: 1e-2,
    wire.RESULT_HQ4: 0.15,
}


@pytest.mark.parametrize(
    "result_dtype",
    [wire.RESULT_F32, wire.RESULT_F16, wire.RESULT_INT8, wire.RESULT_HQ4],
)
def test_result_round_trip(result_dtype):
    result = _result(result_dtype=result_dtype)
    blob = wire.encode_result(result)
    decoded = wire.decode_result(blob)
    assert decoded.n_contrib == 3 and decoded.n_nz == 2
    assert np.array_equal(decoded.box_ids, result.box_ids)
    assert np.array_equal(decoded.raw_norms, result.raw_norms)
    assert np.array_equal(decoded.ref_hashes, result.ref_hashes)
    assert decoded.semantic_hash == result.semantic_hash
    assert decoded.topology_digest == result.topology_digest
    assert decoded.sum_raw_norms == pytest.approx(1.5)
    for got, sent in zip(decoded.keys, result.keys):
        if result_dtype == wire.RESULT_F32:
            assert np.array_equal(got.fresh.values, sent.fresh.values)
        else:
            ref_norm = float(np.linalg.norm(sent.fresh.values)) or 1.0
            err = float(
                np.linalg.norm(got.fresh.values - sent.fresh.values)
            ) / ref_norm
            assert err < _ROUND_TRIP_REL[result_dtype]
        # union zeros are preserved EXACTLY through every encoding
        assert np.all(got.fresh.values[~sent.fresh.touched] == 0.0)
        if sent.debt is not None:
            assert got.debt is not None
            assert np.all(got.debt.values[~sent.debt.touched] == 0.0)


def test_result_layout_choice_tracks_union_density():
    sparse_heavy = _result(union_fracs=(0.05, 0.05), debt=False)
    dense_heavy = _result(union_fracs=(1.0, 1.0), debt=False)
    assert len(wire.encode_result(sparse_heavy)) < len(
        wire.encode_result(dense_heavy)
    )
    # both decode to the same tensors regardless of layout
    for result in (sparse_heavy, dense_heavy):
        decoded = wire.decode_result(wire.encode_result(result))
        for got, sent in zip(decoded.keys, result.keys):
            assert np.array_equal(got.fresh.values, sent.fresh.values)
            assert np.array_equal(got.fresh.touched, sent.fresh.touched)


def test_result_rejections():
    result = _result()
    blob = wire.encode_result(result)
    with pytest.raises(wire.CsrdaWireError):
        wire.decode_result(blob[:-1])
    with pytest.raises(wire.CsrdaWireError):
        wire.decode_result(blob + b"\x00")
    bad = bytearray(blob)
    bad[0] = 0
    with pytest.raises(wire.CsrdaWireError):
        wire.decode_result(bytes(bad))
    nonfinite = _result()
    nonfinite.keys[0].fresh.values[0] = np.inf
    nonfinite.keys[0].fresh.touched[0] = True
    with pytest.raises(wire.CsrdaWireError, match="finite"):
        wire.encode_result(nonfinite)


def test_hash_helpers_are_stable_and_sensitive():
    keys = [("a", 10, 0), ("b", 20, 1)]
    base = wire.geometry_hash(keys, block_size=128, value_bits=4)
    assert base == wire.geometry_hash(keys, block_size=128, value_bits=4)
    assert base != wire.geometry_hash(keys, block_size=256, value_bits=4)
    assert base != wire.geometry_hash(
        [("a", 10, 0), ("b", 20, 0)], block_size=128, value_bits=4
    )
    sem = wire.semantic_hash({"outer_lr": 0.7, "abi": 1})
    assert sem == wire.semantic_hash({"abi": 1, "outer_lr": 0.7})
    assert sem != wire.semantic_hash({"abi": 2, "outer_lr": 0.7})
    topo = wire.topology_digest(["b:1", "a:1"])
    assert topo == wire.topology_digest(["a:1", "b:1"])
    assert topo != wire.topology_digest(["a:1"])


def test_golden_bytes_pin_wire_format():
    """Golden-byte pin: the encoded frames' digests must never drift without
    a version bump — self-roundtrips alone cannot catch a format change.
    RE-PINNED at WIRE_VERSION=2 (composition-tagged contributions: CSRC
    +applied_seq u64, CSRR/CSRP +applied_seqs u64[n_contrib])."""
    import hashlib
    contrib, _, _ = _contribution(seed=0)
    blob = wire.encode_contribution(contrib)
    digest = hashlib.blake2b(blob, digest_size=8).hexdigest()
    assert (digest, len(blob)) == ("eb6e8224c074c582", 1839)
    result = _result(result_dtype=wire.RESULT_F32, seed=1)
    rblob = wire.encode_result(result)
    rdigest = hashlib.blake2b(rblob, digest_size=8).hexdigest()
    assert (rdigest, len(rblob)) == ("6194b9adb4156e35", 6061)
    # The quantized CSRR encodings are NORMATIVE v1 alongside f32
    # (WSC_CSRDA_MERGE.md §3.2) and int8 is the post-qualification
    # production default -- their bytes are pinned with equal force. A
    # drifted scale rule, layout crossover or packing change here would
    # silently change what every box applies.
    f16_blob = wire.encode_result(_result(result_dtype=wire.RESULT_F16, seed=1))
    f16_digest = hashlib.blake2b(f16_blob, digest_size=8).hexdigest()
    assert (f16_digest, len(f16_blob)) == ("b248ea8fb10d3745", 3691)
    int8_blob = wire.encode_result(
        _result(result_dtype=wire.RESULT_INT8, seed=1)
    )
    int8_digest = hashlib.blake2b(int8_blob, digest_size=8).hexdigest()
    assert (int8_digest, len(int8_blob)) == ("06709bc3944a3fd4", 2298)
    # hq4 is the CANONICAL production result encoding (WSC §12): the
    # validated uplink quantizer applied to the merged sums.
    hq4_blob = wire.encode_result(_result(result_dtype=wire.RESULT_HQ4, seed=1))
    hq4_digest = hashlib.blake2b(hq4_blob, digest_size=8).hexdigest()
    assert (hq4_digest, len(hq4_blob)) == ("2bfd9f78c3231c31", 1516)


def _partial(
    *, numels=(1000, 700), lanes=(0, 1), debt=True, seed=2,
    relay="relay-a:9500", composer_ids=(3, 5), box_ids=(1, 4),
    raw_norms=(0.5, 0.25), block_size=128,
):
    """Deterministic CSRP builder for golden/rejection pins."""
    rng = np.random.default_rng(seed)
    keys = []
    for numel, lane in zip(numels, lanes):
        fresh_mask = rng.random(numel) < 0.3
        fresh = np.where(
            fresh_mask, rng.standard_normal(numel) * 0.01, 0.0
        ).astype(np.float32)
        debt_sum = None
        debt_mask = None
        if debt:
            debt_mask = rng.random(numel) < 0.1
            debt_sum = np.where(
                debt_mask, rng.standard_normal(numel) * 0.002, 0.0
            ).astype(np.float32)
        keys.append(
            wire.PartialKey(
                numel=numel, lane=lane, fresh_sum=fresh,
                fresh_mask=fresh_mask, debt_sum=debt_sum,
                debt_mask=debt_mask,
            )
        )
    n = len(composer_ids)
    return wire.Partial(
        fragment_id=5, boundary_index=7, semantic_hash=11, geometry_hash=13,
        block_size=block_size, source_relay=relay, topology_digest=17,
        content_hash=0,  # filled by encode_partial
        composer_ids=np.asarray(composer_ids, dtype=np.uint32),
        box_ids=np.asarray(box_ids, dtype=np.uint32),
        raw_norms=np.asarray(raw_norms, dtype=np.float32),
        ref_hashes=np.asarray([10 * (i + 1) for i in range(n)],
                              dtype=np.uint64),
        n_nz=n, sum_raw_norms=float(np.sum(raw_norms)),
        cos_stats=np.tile(
            np.array([0.3, -0.1, 0.9], dtype=np.float64), (6, 1)
        ),
        keys=keys,
    )


def test_partial_round_trip():
    partial = _partial()
    decoded = wire.decode_partial(wire.encode_partial(partial))
    assert decoded.source_relay == "relay-a:9500"
    assert decoded.fragment_id == 5 and decoded.boundary_index == 7
    assert decoded.block_size == 128 and decoded.topology_digest == 17
    assert np.array_equal(decoded.composer_ids, partial.composer_ids)
    assert np.array_equal(decoded.box_ids, partial.box_ids)
    assert np.array_equal(decoded.raw_norms, partial.raw_norms)
    assert np.array_equal(decoded.ref_hashes, partial.ref_hashes)
    for got, sent in zip(decoded.keys, partial.keys):
        assert np.array_equal(got.fresh_sum, sent.fresh_sum)
        assert np.array_equal(got.fresh_mask, sent.fresh_mask)
        assert np.array_equal(got.debt_sum, sent.debt_sum)
        assert np.array_equal(got.debt_mask, sent.debt_mask)


def test_partial_golden_bytes():
    """CSRP golden pin, same discipline as the CSRC/CSRR goldens: relay-to-
    relay frames cross versions too (a rolling relay upgrade), so a silent
    format drift here would poison rounds fleet-wide."""
    import hashlib
    blob = wire.encode_partial(_partial(seed=2))
    digest = hashlib.blake2b(blob, digest_size=8).hexdigest()
    assert (digest, len(blob)) == ("5b3e6b20de193047", 14290)


def _csrp_body_start(relay: str) -> int:
    return wire._CSRP_HEAD.size + len(relay.encode()) + 8


def _rehash_csrp(blob: bytes, relay: str, body: bytes) -> bytes:
    """Splice a mutated body back under a RECOMPUTED content hash, so the
    validation under test — not the hash tripwire — is what fires."""
    import struct
    start = _csrp_body_start(relay)
    return (
        blob[: start - 8] + struct.pack("<Q", wire._blake8(body)) + body
    )


def test_partial_rejections():
    import struct
    relay = "relay-a:9500"
    blob = wire.encode_partial(_partial())

    # truncation / trailing garbage trip the content hash before anything
    # can fold
    with pytest.raises(wire.CsrdaWireError):
        wire.decode_partial(blob[:-1])
    with pytest.raises(wire.CsrdaWireError):
        wire.decode_partial(blob + b"\x00")

    # duplicate composer id (arrays fold twice, identity set collapses once)
    dup = wire.encode_partial(_partial(composer_ids=(3, 3), box_ids=(1, 4)))
    with pytest.raises(wire.CsrdaWireError, match="composer"):
        wire.decode_partial(dup)

    # non-finite per-contributor scalars
    bad_norm = wire.encode_partial(_partial(raw_norms=(np.inf, 0.25)))
    with pytest.raises(wire.CsrdaWireError, match="finite"):
        wire.decode_partial(bad_norm)

    # has_debt outside {0, 1} (body mutation, hash recomputed so the field
    # check itself is exercised)
    start = _csrp_body_start(relay)
    body = bytearray(blob[start:])
    n_contrib = 2
    # counts(8) + composers/boxes/norms(4B each)+hashes(8B) per contributor
    # + sum_raw(8) + cos(96) + n_keys(4) + key0 numel(8) + lane(1)
    # wire v2: + applied_seqs u64 per contributor -> 28B each
    key0_has_debt = 8 + 28 * n_contrib + 8 + 96 + 4 + 8 + 1
    assert body[key0_has_debt] == 1
    body[key0_has_debt] = 7
    with pytest.raises(wire.CsrdaWireError, match="has_debt"):
        wire.decode_partial(_rehash_csrp(blob, relay, bytes(body)))

    # header mutations: block_size 0 and an empty relay id
    head = wire._CSRP_HEAD
    fields = list(head.unpack_from(blob, 0))
    zero_block = list(fields)
    zero_block[7] = 0  # block_size
    with pytest.raises(wire.CsrdaWireError, match="block_size"):
        wire.decode_partial(head.pack(*zero_block) + blob[head.size:])
    no_relay = list(fields)
    no_relay[9] = 0  # relay_len
    with pytest.raises(wire.CsrdaWireError, match="source_relay"):
        wire.decode_partial(
            head.pack(*no_relay) + blob[head.size + len(relay.encode()):]
        )


# ---------------------------------------------------------------------------
# hq4 forged-bytes rejection (Review r2 #4): the decoder must enforce the
# NORMATIVE codec bounds, not just round-trip what the honest encoder emits.
# ---------------------------------------------------------------------------


def _tiny_hq4_result(*, sparse=False):
    """One-key CSRR. Dense arm: numel=5, block=4 (odd count -> pad nibble).
    Sparse arm: numel=64, block=32 with 2 touched entries -- the size
    crossover must actually pick LAYOUT_SPARSE (at numel=5 dense always
    wins and the test would corrupt the wrong bytes)."""
    if sparse:
        values = np.zeros(64, dtype=np.float32)
        touched = np.zeros(64, dtype=bool)
        values[0], values[63] = 0.7, -0.7
        touched[0] = touched[63] = True
        numel = 64
    else:
        values = np.array([0.7, -0.7, 0.35, 0.35, 0.7], dtype=np.float32)
        touched = np.ones(5, dtype=bool)
        numel = 5
    key = wire.ResultKey(
        numel=numel, lane=wire.LANE_NORMAL,
        fresh=wire.ResultTensor(values=values, touched=touched), debt=None,
    )
    result = wire.MergedResult(
        fragment_id=1, boundary_index=2, semantic_hash=3, geometry_hash=4,
        topology_digest=5, n_contrib=1, n_nz=1,
        box_ids=np.array([1], dtype=np.uint32),
        raw_norms=np.array([1.0], dtype=np.float32),
        ref_hashes=np.array([9], dtype=np.uint64),
        sum_raw_norms=1.0,
        cos_stats=np.tile(np.array([0.1, 0.0, 0.2]), (6, 1)),
        block_size=32 if sparse else 4,
        result_dtype=wire.RESULT_HQ4, keys=[key],
    )
    blob = bytearray(wire.encode_result(result))
    # Offset of this key's tensor section: fixed-size prefix + key head.
    prefix = (
        # head + box_ids(4) + raw_norms(4) + ref_hashes(8) +
        # applied_seqs(8, wire v2) + sum_raw(8) + cos + key head
        wire._CSRR_HEAD.size + 4 + 4 + 8 + 8 + 8 + 6 * 16
        + wire._CSRR_KEY.size
    )
    # The fixture is only valid if the encoder chose the intended layout.
    assert blob[prefix] == (wire.LAYOUT_SPARSE if sparse else wire.LAYOUT_DENSE)
    return blob, prefix


def _scale_offset(blob, prefix, *, sparse, block=0):
    # layout byte, then (sparse: counts u16[2] + indices u16[nnz]) scales
    offset = prefix + 1
    if sparse:
        counts = np.frombuffer(bytes(blob[offset:offset + 4]), dtype=np.uint16)
        offset += 4 + 2 * int(counts.sum())
    return offset + 4 * block


def test_hq4_forged_scale_rejected():
    for sparse in (False, True):
        for bad in (0.0, -1.0, np.inf, np.nan):
            blob, prefix = _tiny_hq4_result(sparse=sparse)
            off = _scale_offset(blob, prefix, sparse=sparse)
            blob[off:off + 4] = np.float32(bad).tobytes()
            with pytest.raises(wire.CsrdaWireError, match="hq4 scales"):
                wire.decode_result(bytes(blob))


def test_hq4_forged_scale_on_empty_sparse_block_rejected():
    """The evasion case: a non-finite scale on a block with ZERO selected
    entries never multiplies a value, so the final finite-values check
    cannot see it — the scales check must."""
    values = np.zeros(64, dtype=np.float32)
    touched = np.zeros(64, dtype=bool)
    values[0] = 0.7
    touched[0] = True  # block 1 (elements 32..63) is EMPTY
    key = wire.ResultKey(
        numel=64, lane=wire.LANE_NORMAL,
        fresh=wire.ResultTensor(values=values, touched=touched), debt=None,
    )
    result = wire.MergedResult(
        fragment_id=1, boundary_index=2, semantic_hash=3, geometry_hash=4,
        topology_digest=5, n_contrib=1, n_nz=1,
        box_ids=np.array([1], dtype=np.uint32),
        raw_norms=np.array([1.0], dtype=np.float32),
        ref_hashes=np.array([9], dtype=np.uint64),
        sum_raw_norms=1.0,
        cos_stats=np.tile(np.array([0.1, 0.0, 0.2]), (6, 1)),
        block_size=32, result_dtype=wire.RESULT_HQ4, keys=[key],
    )
    blob = bytearray(wire.encode_result(result))
    prefix = (
        # head + box_ids(4) + raw_norms(4) + ref_hashes(8) +
        # applied_seqs(8, wire v2) + sum_raw(8) + cos + key head
        wire._CSRR_HEAD.size + 4 + 4 + 8 + 8 + 8 + 6 * 16
        + wire._CSRR_KEY.size
    )
    assert blob[prefix] == wire.LAYOUT_SPARSE
    off = _scale_offset(blob, prefix, sparse=True, block=1)  # EMPTY block
    blob[off:off + 4] = np.float32(np.inf).tobytes()
    with pytest.raises(wire.CsrdaWireError, match="hq4 scales"):
        wire.decode_result(bytes(blob))


@pytest.mark.parametrize("sparse", [False, True])
def test_hq4_forged_minus_eight_value_rejected(sparse):
    blob, prefix = _tiny_hq4_result(sparse=sparse)
    values_off = _scale_offset(blob, prefix, sparse=sparse) + 2 * 4
    blob[values_off] = (blob[values_off] & 0xF0) | 0x08  # low nibble = -8
    with pytest.raises(wire.CsrdaWireError, match="below -7"):
        wire.decode_result(bytes(blob))


@pytest.mark.parametrize("sparse", [False, True])
def test_hq4_forged_pad_nibble_rejected(sparse):
    # dense arm: numel=5 -> 3 packed bytes; sparse arm: nnz=2 -> 1 packed
    # byte, so force an ODD selected count by dropping one entry first? No:
    # nnz=2 is even -- rebuild the sparse arm with nnz=1 (odd) instead.
    if sparse:
        values = np.zeros(64, dtype=np.float32)
        touched = np.zeros(64, dtype=bool)
        values[0] = 0.7
        touched[0] = True
        key = wire.ResultKey(
            numel=64, lane=wire.LANE_NORMAL,
            fresh=wire.ResultTensor(values=values, touched=touched),
            debt=None,
        )
        result = wire.MergedResult(
            fragment_id=1, boundary_index=2, semantic_hash=3,
            geometry_hash=4, topology_digest=5, n_contrib=1, n_nz=1,
            box_ids=np.array([1], dtype=np.uint32),
            raw_norms=np.array([1.0], dtype=np.float32),
            ref_hashes=np.array([9], dtype=np.uint64),
            sum_raw_norms=1.0,
            cos_stats=np.tile(np.array([0.1, 0.0, 0.2]), (6, 1)),
            block_size=32, result_dtype=wire.RESULT_HQ4, keys=[key],
        )
        blob = bytearray(wire.encode_result(result))
        prefix = (
            wire._CSRR_HEAD.size + 4 + 4 + 8 + 8 + 8 + 6 * 16
            + wire._CSRR_KEY.size
        )
        assert blob[prefix] == wire.LAYOUT_SPARSE
        values_off = _scale_offset(blob, prefix, sparse=True) + 2 * 4
        last = values_off  # nnz=1 -> 1 packed byte, pad nibble is high
    else:
        blob, prefix = _tiny_hq4_result(sparse=False)
        values_off = _scale_offset(blob, prefix, sparse=False) + 2 * 4
        last = values_off + (5 + 1) // 2 - 1  # numel=5 -> 3 packed bytes
    blob[last] = blob[last] | 0x70  # nonzero pad nibble (odd count)
    with pytest.raises(wire.CsrdaWireError, match="pad nibble"):
        wire.decode_result(bytes(blob))


def test_buffered_encoder_is_byte_identical():
    """175k package (MESH_PX_CSRDA_ENCODE_OFFGIL): the single-buffer
    encoder must produce IDENTICAL bytes to encode_contribution — the flip
    is a pure perf decision, never a wire change."""
    import hashlib

    for seed in (0, 3, 7):
        contrib, _, _ = _contribution(seed=seed)
        default = wire.encode_contribution(contrib)
        buffered = wire.encode_contribution_buffered(contrib)
        assert buffered == default
        assert (
            hashlib.blake2b(buffered, digest_size=8).hexdigest()
            == hashlib.blake2b(default, digest_size=8).hexdigest()
        )
