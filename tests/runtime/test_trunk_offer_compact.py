"""Sealed ``offer_coding`` ("compact1"): the upload coding of offer lane frames
(``csrc_compact.py``).

1. For every kind of frame the wire codec writes (value widths, dense and
   sparse packets, a debt packet, short last blocks, several keys) the coding
   expands to the frame byte for byte, and the frame decodes to the same
   tensors as the frame in the order the learner would have written without
   the key.
2. A frame that is not canonical is never coded (``compact`` returns None), so
   the coding can never change an offer.
3. ``expand`` runs on a trusted relay on public bytes: a declared length over
   the bound, sections that do not add up, a zstd frame that lies, positions
   that repeat, leave their block or are not canonical, bytes left over: all
   refused with CompactError and nothing else; refusing allocates nothing of
   the declared size; random damage never yields another exception type.
4. The relay's step on an offer: the sum of all expansions is bounded by the
   envelope limit before allocation.
5. The transport uploads the compact coding only under the key; the relay
   expands only for a run that seals it; the key is absent by default.
"""
from __future__ import annotations

import struct
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mesh.control import trunk_authority as TA
from mesh.runtime.backbone import csrc_compact as CC
from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.trunk_syncer import zblob as ZB


def _contribution(rng, *, value_bits=4, block_size=64, keys=((1000, 8, True), (64, 64, False), (130, 16, True)),
                  debt_on=(0,), sort=False) -> wire.Contribution:
    """keys: (numel, k, sparse). Positions in the order a top-k selection leaves them (unsorted)."""
    out = []
    for i, (numel, k, sparse) in enumerate(keys):
        n_blocks = -(-numel // block_size)

        def packet(kk, sp):
            if value_bits in (4, 8):
                hi = 8 if value_bits == 4 else 128
                vals = rng.integers(-hi + 1, hi, size=(n_blocks, kk)).astype(np.int8)
                scales = rng.uniform(0.01, 2.0, size=n_blocks).astype(np.float32)
            else:
                vals = rng.standard_normal((n_blocks, kk)).astype(np.float16 if value_bits == 16 else np.float32)
                scales = None
            if not sp:
                tail = numel - (n_blocks - 1) * block_size
                vals[-1, tail:] = 0
                return wire.Packet(sparse=False, k=block_size, values=vals, scales=scales, indices=None)
            idx = np.stack([rng.permutation(block_size)[:kk] for _ in range(n_blocks)]).astype(np.uint16)
            tail = numel - (n_blocks - 1) * block_size
            vals[-1][idx[-1] >= tail] = 0                      # padding positions carry exact zeros
            pkt = wire.Packet(sparse=True, k=kk, values=vals, scales=scales, indices=idx)
            return wire.sorted_packet(pkt) if sort else pkt

        fresh = packet(k if sparse else block_size, sparse)
        debt = packet(max(1, k // 4), True) if i in debt_on else None
        out.append(wire.ContributionKey(numel=numel, n_blocks=n_blocks, lane=wire.LANE_NORMAL, fresh=fresh, debt=debt))
    return wire.Contribution(
        fragment_id=3, boundary_index=7, box_id=11, geometry_hash=1, semantic_hash=2, topology_digest=0, ref_hash=5,
        summary=np.arange(8, dtype=np.float32), block_size=block_size, value_bits=value_bits, keys=out, applied_seq=6)


def _sorted(contrib: wire.Contribution) -> wire.Contribution:
    return replace(contrib, keys=[
        replace(k, fresh=wire.sorted_packet(k.fresh), debt=(wire.sorted_packet(k.debt) if k.debt is not None else None))
        for k in contrib.keys])


def _scatter(frame: bytes) -> list:
    """Every packet of a frame as (dense per-block value matrix, scales): what a consumer sees."""
    c = wire.decode_contribution(frame)
    out = []
    for key in c.keys:
        for pkt in (key.fresh, key.debt):
            if pkt is None:
                out.append(None)
                continue
            if not pkt.sparse:
                out.append((np.asarray(pkt.values).copy(), None if pkt.scales is None else np.asarray(pkt.scales).copy()))
                continue
            dense = np.zeros((key.n_blocks, c.block_size), dtype=np.asarray(pkt.values).dtype)
            mark = np.zeros((key.n_blocks, c.block_size), dtype=bool)
            np.put_along_axis(dense, pkt.indices.astype(np.int64), np.asarray(pkt.values), axis=1)
            np.put_along_axis(mark, pkt.indices.astype(np.int64), True, axis=1)
            out.append((dense, mark, None if pkt.scales is None else np.asarray(pkt.scales).copy()))
    return out


def _same(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if (x is None) != (y is None):
            return False
        if x is None:
            continue
        if len(x) != len(y) or not all((p is None and q is None) or np.array_equal(p, q) for p, q in zip(x, y)):
            return False
    return True


@pytest.mark.parametrize("value_bits", [4, 8, 16, 32])
@pytest.mark.parametrize("block_size", [64, 4096, 37])
def test_every_kind_of_frame_expands_byte_for_byte_and_decodes_to_the_same_tensors(value_bits, block_size):
    rng = np.random.default_rng(100 * value_bits + block_size)
    for trial in range(6):
        k = int(rng.integers(1, max(2, block_size // 2)))
        keys = ((int(rng.integers(block_size + 1, 9 * block_size)), k, True),
                (block_size, block_size, False),
                (int(rng.integers(1, 3 * block_size)), max(1, k // 3), True),
                (5 * block_size, block_size, True))                       # a sparse packet carrying every position
        as_built = _contribution(rng, value_bits=value_bits, block_size=block_size, keys=keys, debt_on=(0, 2))
        f_plain = wire.encode_contribution(as_built)                      # the frame without the key
        f_canon = wire.encode_contribution(_sorted(as_built))             # the frame under the key
        assert len(f_canon) == len(f_plain)
        assert CC.compact(f_plain) is None or f_plain == f_canon          # an unsorted frame is never coded
        coded = CC.compact(f_canon, level=1, verify=False)
        if coded is None:                                                 # only when it would not be smaller
            continue
        assert CC.is_compact(coded) and len(coded) < len(f_canon)
        back = CC.expand(coded, max_bytes=len(f_canon))
        assert back == f_canon
        # the differential: the standard decoder, on the expanded frame, gives the tensors of the frame as built
        assert _same(_scatter(back), _scatter(f_plain))
        # and the standard decoder accepts it under its own rules (it raised nothing above)
        assert wire.encode_contribution(wire.decode_contribution(back)) == f_canon


def test_escaped_gaps_and_block_edges():
    """Positions 0 and block_size-1, gaps of exactly 254, 255, 256 and the largest possible."""
    bs = 65535
    idx = np.array([[0, 254, 509, 765, 65534], [10, 11, 266, 267, 65000], [65530, 65531, 65532, 65533, 65534]], dtype=np.uint16)
    vals = np.array([[1, -2, 3, -4, 5]] * 3, dtype=np.int8)
    pkt = wire.Packet(sparse=True, k=5, values=vals, scales=np.ones(3, dtype=np.float32), indices=idx)
    c = wire.Contribution(fragment_id=0, boundary_index=1, box_id=1, geometry_hash=0, semantic_hash=0, topology_digest=0,
                          ref_hash=0, summary=np.zeros(8, dtype=np.float32), block_size=bs, value_bits=8,
                          keys=[wire.ContributionKey(numel=3 * bs, n_blocks=3, lane=0, fresh=pkt, debt=None)])
    frame = wire.encode_contribution(c)
    coded = CC.compact(frame, level=1)
    if coded is None:                                                      # too small to shrink: build the coding anyway
        coded = _force_compact(frame)
    assert CC.expand(coded, max_bytes=len(frame)) == frame
    assert _head(coded)[6] >= 4                                            # the long gaps went through the escape list


def _force_compact(frame: bytes) -> bytes:
    """compact() without its "only when smaller" rule (tiny frames in tests)."""
    import mesh.runtime.backbone.csrc_compact as mod

    src = Path(mod.__file__).read_text()
    assert "if len(out) >= len(frame):" in src
    ns: dict = {}
    exec(compile(src.replace("    if len(out) >= len(frame):\n        return None\n", ""), mod.__file__, "exec"), ns)
    out = ns["compact"](frame, level=1)
    assert out is not None
    return out


def test_a_frame_that_is_not_canonical_or_not_a_frame_is_never_coded():
    rng = np.random.default_rng(3)
    c = _contribution(rng, value_bits=4, block_size=4096, keys=((40000, 512, True),), debt_on=())
    unsorted = wire.encode_contribution(c)
    canon = wire.encode_contribution(_sorted(c))
    assert CC.compact(unsorted) is None
    assert CC.compact(canon) is not None
    for junk in (b"", b"CSRC", canon[:-1], canon + b"\x00", canon[:40], bytes(200), unsorted[:1000],
                 b"MTZB" + canon, CC.compact(canon)):
        coded = CC.compact(junk)
        assert coded is None or CC.expand(coded, max_bytes=len(junk)) == junk
    # the bitmap form of the wire codec is not the canonical form either
    frame2 = bytearray(canon)
    frame2[wire._CSRC_HEAD.size + 32 + wire._CSRC_KEY.size] = 2            # the packet's form byte
    assert CC.compact(bytes(frame2)) is None


def _good(seed=5, bs=4096):
    rng = np.random.default_rng(seed)
    c = _sorted(_contribution(rng, value_bits=4, block_size=bs, keys=((9 * bs + 100, bs // 8, True), (3 * bs, bs // 32, True)),
                              debt_on=(0,)))
    frame = wire.encode_contribution(c)
    coded = CC.compact(frame, level=1)
    assert coded is not None
    return frame, coded


def _head(coded: bytes) -> list:
    return list(CC._HEAD.unpack_from(coded, 0))


def _with_head(coded: bytes, **changes) -> bytes:
    names = ["magic", "version", "expanded_len", "meta_len", "values_len", "n_pos", "n_esc", "z_meta", "z_values", "z_gaps"]
    h = dict(zip(names, _head(coded)))
    h.update(changes)
    return CC._HEAD.pack(*[h[n] for n in names]) + coded[CC._HEAD.size:]


def test_expand_is_bounded_before_anything_is_allocated(monkeypatch):
    from mesh.data import canon_zstd

    frame, coded = _good()
    bomb = canon_zstd.compress(bytes(32 << 20), level=3)                   # 32 MiB of zeros in a kilobyte
    calls = []
    real = ZB._decompress_bounded
    monkeypatch.setattr(ZB, "_decompress_bounded", lambda fr, n: (calls.append(int(n)), real(fr, n))[1])
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        with pytest.raises(CC.CompactError, match="exceeds the bound"):
            CC.expand(coded, max_bytes=len(frame) - 1)
        # a header that declares a terabyte
        with pytest.raises(CC.CompactError, match="exceeds the bound"):
            CC.expand(_with_head(coded, expanded_len=1 << 40, values_len=(1 << 40) - _head(coded)[3] - 2 * _head(coded)[5]),
                      max_bytes=64 << 20)
        # lengths that do not add up to the declared length
        with pytest.raises(CC.CompactError, match="add up"):
            CC.expand(_with_head(coded, values_len=_head(coded)[4] + 1), max_bytes=len(frame))
        with pytest.raises(CC.CompactError, match="add up"):
            CC.expand(_with_head(coded, n_pos=_head(coded)[5] + 1), max_bytes=len(frame) + 2)
        with pytest.raises(CC.CompactError):
            CC.expand(_with_head(coded, z_gaps=_head(coded)[9] + 1), max_bytes=len(frame))
        with pytest.raises(CC.CompactError, match="escapes"):
            CC.expand(_with_head(coded, n_esc=_head(coded)[5] + 1), max_bytes=len(frame))
        assert calls == []                                                  # none of these reached the decompressor
        # a zstd section that declares more than its section's length (a bomb behind an honest header)
        h = _head(coded)
        off = CC._HEAD.size
        evil = _with_head(coded, z_meta=len(bomb))[:off] + bomb + coded[off + h[7]:]
        with pytest.raises(CC.CompactError, match="does not declare"):
            CC.expand(evil, max_bytes=len(frame))
        assert calls == []
        # a zstd section whose header lies and whose body expands further: the output buffer is the declared length
        lying = bytearray(bomb)
        assert lying[4] >> 6 == 2 and not (lying[4] >> 5) & 1
        lying[6:10] = struct.pack("<I", h[3])
        evil2 = _with_head(coded, z_meta=len(lying))[:off] + bytes(lying) + coded[off + h[7]:]
        with pytest.raises(CC.CompactError):
            CC.expand(evil2, max_bytes=len(frame))
        assert calls == [h[3]]
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert peak < 2 * len(frame) + (1 << 20), f"refusing malformed input allocated {peak} bytes for a frame of {len(frame)}"
    assert CC.expand(coded, max_bytes=len(frame)) == frame


def _rebuild(coded: bytes, *, meta=None, values=None, gaps=None, escapes=None) -> bytes:
    """A compact frame with one decoded section replaced (lengths and zstd frames made consistent)."""
    from mesh.data import canon_zstd

    h = _head(coded)
    off = CC._HEAD.size
    parts = []
    for z_len, raw_len in ((h[7], h[3]), (h[8], h[4]), (h[9], h[5])):
        parts.append(canon_zstd.decompress(coded[off:off + z_len], expected_size=raw_len))
        off += z_len
    esc = coded[off:]
    m = parts[0] if meta is None else meta
    v = parts[1] if values is None else values
    g = parts[2] if gaps is None else gaps
    e = esc if escapes is None else escapes
    z = [canon_zstd.compress(x, level=1) for x in (m, v, g)]
    return CC._HEAD.pack(CC.MAGIC, 1, len(m) + len(v) + 2 * len(g), len(m), len(v), len(g), len(e) // 2,
                         len(z[0]), len(z[1]), len(z[2])) + b"".join(z) + e


def _sections(coded: bytes):
    from mesh.data import canon_zstd

    h = _head(coded)
    off = CC._HEAD.size
    out = []
    for z_len, raw_len in ((h[7], h[3]), (h[8], h[4]), (h[9], h[5])):
        out.append(bytearray(canon_zstd.decompress(coded[off:off + z_len], expected_size=raw_len)))
        off += z_len
    return out[0], out[1], out[2], bytearray(coded[off:])


def test_the_position_rules_of_the_standard_decoder_are_enforced():
    frame, coded = _good()
    big = 4 * len(frame)
    assert CC.expand(_rebuild(coded), max_bytes=big) == frame              # the helper itself is faithful
    meta, values, gaps, esc = _sections(coded)
    # a gap of zero is a repeated position
    g = bytearray(gaps)
    g[5] = 0
    with pytest.raises(CC.CompactError, match="strictly ascending"):
        CC.expand(_rebuild(coded, gaps=bytes(g)), max_bytes=big)
    # gaps that walk out of the block (every gap 200 with 512 positions in a block of 4,096)
    with pytest.raises(CC.CompactError, match="outside its block"):
        CC.expand(_rebuild(coded, gaps=bytes([200]) * len(gaps)), max_bytes=big)
    # an escape marker with a small value behind it is not canonical; one without a value is malformed
    g = bytearray(gaps)
    g[0] = 255
    with pytest.raises(CC.CompactError, match="canonical"):
        CC.expand(_rebuild(coded, gaps=bytes(g), escapes=struct.pack("<H", 3) + bytes(esc)), max_bytes=big)
    with pytest.raises(CC.CompactError):
        CC.expand(_rebuild(coded, gaps=bytes(g), escapes=b""), max_bytes=big)
    # an escape value nothing points at
    with pytest.raises(CC.CompactError, match="does not use"):
        CC.expand(_rebuild(coded, escapes=bytes(esc) + struct.pack("<H", 300)), max_bytes=big)
    # bytes left over in a section, a section too short
    with pytest.raises(CC.CompactError, match="does not use"):
        CC.expand(_rebuild(coded, values=bytes(values) + b"\x00"), max_bytes=big)
    with pytest.raises(CC.CompactError, match="shorter"):
        CC.expand(_rebuild(coded, values=bytes(values[:-1])), max_bytes=big)
    with pytest.raises(CC.CompactError):
        CC.expand(_rebuild(coded, gaps=bytes(gaps[:-1])), max_bytes=big)
    with pytest.raises(CC.CompactError, match="does not use"):
        CC.expand(_rebuild(coded, meta=bytes(meta) + b"\x00"), max_bytes=big)
    # the frame's own structural fields: magic, version, key count, block size, value width, block count, k, flags
    hs = wire._CSRC_HEAD
    fields = list(hs.unpack_from(bytes(meta), 0))
    for index, bad in ((0, 0x12345678), (1, 9), (13, 0), (13, 5000), (11, 0), (11, 70000), (12, 5)):
        f2 = list(fields)
        f2[index] = bad
        try:
            m2 = hs.pack(*f2) + bytes(meta[hs.size:])
        except struct.error:
            continue
        with pytest.raises(CC.CompactError):
            CC.expand(_rebuild(coded, meta=m2), max_bytes=big)
    koff = hs.size + 32
    numel, n_blocks, lane = wire._CSRC_KEY.unpack_from(bytes(meta), koff)
    for numel2, blocks2 in ((numel, n_blocks + 1), (0, 0), (numel + 4096, n_blocks)):
        m2 = bytearray(meta)
        m2[koff:koff + wire._CSRC_KEY.size] = wire._CSRC_KEY.pack(numel2, blocks2, lane)
        with pytest.raises(CC.CompactError):
            CC.expand(_rebuild(coded, meta=bytes(m2)), max_bytes=big)
    poff = koff + wire._CSRC_KEY.size
    for sparse2, k2 in ((2, 512), (3, 512), (1, 0), (1, 4097), (0, 512)):
        m2 = bytearray(meta)
        m2[poff:poff + wire._CSRC_PKT.size] = wire._CSRC_PKT.pack(sparse2, k2)
        with pytest.raises(CC.CompactError):
            CC.expand(_rebuild(coded, meta=bytes(m2)), max_bytes=big)


def test_random_damage_is_refused_with_one_error_type_or_caught_by_the_content_id():
    import hashlib

    frame, coded = _good(seed=8, bs=256)
    want = hashlib.blake2b(frame, digest_size=32).digest()
    rng = np.random.default_rng(21)
    cases = [coded[:k] for k in range(0, len(coded), max(1, len(coded) // 150))]
    for _ in range(1500):
        b = bytearray(coded)
        for _k in range(int(rng.integers(1, 4))):
            b[int(rng.integers(0, len(b)))] ^= 1 << int(rng.integers(0, 8))
        cases.append(bytes(b))
    for _ in range(300):
        cases.append(coded[:CC._HEAD.size] + rng.integers(0, 256, int(rng.integers(0, 600)), dtype=np.uint8).tobytes())
        cases.append(b"CSRZ" + rng.integers(0, 256, int(rng.integers(0, 200)), dtype=np.uint8).tobytes())
    meta, values, gaps, esc = _sections(coded)
    for _ in range(400):                                                   # damage INSIDE the sections, lengths consistent
        which = int(rng.integers(0, 3))
        sec = [bytearray(meta), bytearray(values), bytearray(gaps)]
        for _k in range(int(rng.integers(1, 4))):
            sec[which][int(rng.integers(0, len(sec[which])))] = int(rng.integers(0, 256))
        cases.append(_rebuild(coded, meta=bytes(sec[0]), values=bytes(sec[1]), gaps=bytes(sec[2])))
    refused = wrong = same = refused_by_decoder = 0
    for blob in cases:
        try:
            out = CC.expand(blob, max_bytes=len(frame))
        except CC.CompactError:
            refused += 1
            continue
        assert len(out) <= len(frame)
        if out == frame:
            same += 1
        else:
            wrong += 1
            # the relay compares the content id of what it expanded with the one in the signed envelope
            assert hashlib.blake2b(out, digest_size=32).digest() != want
            # and whatever was expanded is, to the standard decoder, a frame it accepts or one it refuses
            # with its own error: nothing else
            try:
                wire.decode_contribution(out)
            except wire.CsrdaWireError:
                refused_by_decoder += 1
    assert refused > 1500 and len(cases) == refused + wrong + same
    assert wrong > 50 and 0 < refused_by_decoder <= wrong          # damage inside the sections does get through expand


def test_the_relays_step_bounds_the_sum_of_all_frames_of_an_offer():
    frame, coded = _good(seed=12, bs=256)
    pkts = [("avg", "fresh", coded), ("avg", "debt", frame), ("rda", "fresh", coded)]
    out, n, wire_bytes = CC.expand_offer_packets(pkts, max_total=3 * len(frame))
    assert [d for _c, _k, d in out] == [frame, frame, frame] and n == 2 and wire_bytes == 2 * len(coded) + len(frame)
    assert [(c, k) for c, k, _d in out] == [("avg", "fresh"), ("avg", "debt"), ("rda", "fresh")]
    with pytest.raises(CC.CompactError):                                   # the third frame no longer fits
        CC.expand_offer_packets(pkts, max_total=3 * len(frame) - 1)
    with pytest.raises(CC.CompactError):                                   # frames as built count against the limit too
        CC.expand_offer_packets([("a", "fresh", frame), ("a", "debt", frame)], max_total=2 * len(frame) - 1)
    with pytest.raises(CC.CompactError):
        CC.expand_offer_packets([("a", "fresh", coded[:-3])], max_total=10 * len(frame))
    plain = [("a", "fresh", frame)]
    assert CC.expand_offer_packets(plain, max_total=len(frame)) == (plain, 0, len(frame))


def test_the_transport_uploads_the_coding_only_under_the_key():
    from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport

    rng = np.random.default_rng(31)
    c = _contribution(rng, value_bits=4, block_size=4096, keys=((40000, 512, True),), debt_on=())
    unsorted, canon = wire.encode_contribution(c), wire.encode_contribution(_sorted(c))
    t = RelayLearnerTransport.__new__(RelayLearnerTransport)
    t.metrics, t.offer_bytes_as_built, t.offer_bytes_on_wire = {}, 0, 0
    import threading
    t._metrics_lock = threading.Lock()
    pkts = [("rda", "fresh", canon), ("rda", "debt", unsorted)]
    t.offer_coding = ""
    assert t._wire_packets(pkts) is pkts and t.metrics == {} and t.offer_bytes_on_wire == 0     # default: untouched
    t.offer_coding = "compact1"
    out = t._wire_packets(pkts)
    assert CC.is_compact(out[0][2]) and CC.expand(out[0][2], max_bytes=len(canon)) == canon
    assert out[1][2] is unsorted                                             # not canonical: uploaded as built
    assert t.offer_bytes_as_built == len(canon) + len(unsorted)
    assert t.offer_bytes_on_wire == len(out[0][2]) + len(unsorted) < t.offer_bytes_as_built
    assert t.metrics["send_frames_compact"] == 1 and t.metrics["send_frames_as_built"] == 1


def test_a_relay_expands_only_when_the_run_seals_the_key(tmp_path: Path, monkeypatch):
    import socket
    from types import SimpleNamespace

    from mesh.runtime.backbone.server import BackboneConfig, serve

    run = "run-offer-coding"
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))
    try:
        def attach(lth):
            ro = {"run_id": run, "trunk_authority": "legacy_home", "legacy_trunk_home": {"expert_lane": True, **lth}}
            svc.dyn_dispatcher = SimpleNamespace(
                context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
                close_store_when_idle=lambda store: store.close(),
            )

        assert svc._trunk_offer_coding_sealed(run) is False                 # no run object attached
        attach({})
        assert svc._trunk_offer_coding_sealed(run) is False                 # default: an upload is never touched
        attach({"offer_coding": "something-else"})
        assert svc._trunk_offer_coding_sealed(run) is False
        attach({"offer_coding": "compact1"})
        assert svc._trunk_offer_coding_sealed(run) is True
        assert svc._trunk_offer_coding_sealed("another-run") is False
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)


def test_key_is_absent_by_default_validated_and_derives_no_environment():
    from mesh.runtime.trunk_syncer import successor
    from mesh.runtime.trunk_syncer.learner import LearnerConfig

    assert "offer_coding" in TA._OPTIONAL_CONFIG_KEYS and "offer_coding" in TA.SEALED_SCALE_NAME_KEYS
    assert TA.offer_coding_of({"legacy_trunk_home": {}}) == "" and TA.offer_coding_of(None) == ""
    assert TA.offer_coding_of({"legacy_trunk_home": {"offer_coding": "compact1"}}) == "compact1"
    assert TA.offer_coding_of({"offer_coding": "nonsense"}) == ""
    assert TA.sealed_scale_env({"legacy_trunk_home": {"offer_coding": "compact1"}}) == {}
    assert not any("OFFER_CODING" in k for k in successor.pins("home", profile="eight-bee-successor-v4"))
    assert not any("OFFER_CODING" in k for k in successor.pins("box", profile="eight-bee-successor-v4"))
    assert LearnerConfig().offer_canonical is False
    src = Path(TA.__file__).read_text()
    assert 'cfg["offer_coding"] not in VALID_OFFER_CODINGS' in src


def test_the_real_learner_writes_canonical_frames_only_under_the_key():
    from mesh.runtime import legacy_trunk_binding as LTB
    from mesh.runtime.trunk_syncer import learner as L

    src = Path(L.__file__).read_text()
    assert "wire.sorted_packet(_block_packet_to_wire(packet)) if cfg.offer_canonical" in src
    bsrc = Path(LTB.__file__).read_text()
    assert 'offer_canonical=(str(policy.get("offer_coding", "") or "") == "compact1")' in bsrc
    assert 'transport.offer_coding = str(policy.get("offer_coding", "") or "")' in bsrc


def test_the_simulators_offers_are_the_same_offer_in_canonical_order_and_the_checker_can_rebuild_them():
    from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis  # noqa: F401
    from mesh.participant.backends.synthetic import payloads as P

    rng_a = np.random.default_rng(77)
    rng_b = np.random.default_rng(77)
    a, na = P._deterministic_block_packet(rng_a, numel=9000, density=0.125, block_size=4096, value_bits=4, scale_mag=1e-3)
    b, nb = P._deterministic_block_packet(rng_b, numel=9000, density=0.125, block_size=4096, value_bits=4, scale_mag=1e-3,
                                          canonical=True)
    assert not np.all(np.diff(a.indices.astype(np.int64), axis=1) > 0)       # as before: not ascending
    assert np.all(np.diff(b.indices.astype(np.int64), axis=1) > 0)
    assert np.array_equal(np.sort(a.indices, axis=1), b.indices) and np.array_equal(a.scales, b.scales)
    assert na == nb
    # the same content: every position carries the same value
    order = np.argsort(a.indices, axis=1, kind="stable")
    assert np.array_equal(np.take_along_axis(a.values, order, axis=1), b.values)
    # and the kit's checker rebuilds an offer with the flag its sender recorded
    src = Path(__file__).resolve().parents[2].joinpath("scripts", "trunk_independent_oracle.py").read_text()
    assert src.count('canonical=bool(sub.get("canonical", False)),') == 2
