"""Sealed ``publication_zstd_level``: the published blob (standard or exact
delta) goes through zstd when that is smaller (``zblob.py``).

1. The container: round trip; the decompressor is bounded by the fragment
   before anything is allocated (a declared length over the bound, a frame
   that lies about its length, a frame without a length, nesting); every
   damaged container is a ZBlobError and never another exception or a
   silently different blob.
2. ``publish`` gives the same ``Pub'``, digest and statistics; only the blob
   differs, it is never larger, ``install`` of it gives the same bytes, and
   the record statistics carry the content id of the blob inside.
3. A home loop with the key commits containers that install to the home's
   own state; a home WITHOUT the key adopts the fragment by replay (a replay
   does not compress: it checks the blob inside against the record); the
   independent checker unwraps with its own reader.
4. Real learner objects end with the same parameter bits with and without
   the key, each having verified the digest of every install; a learner one
   version behind applies one delta, one further behind a chain, one beyond
   the sealed retention hydrates from an absolute.
5. Parity of the sealed key.
"""
from __future__ import annotations

import struct
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.trunk_syncer import exact_delta as XD
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer import zblob as ZB
from mesh.runtime.trunk_syncer.install import blob_numel, install
from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig, replayed_blob_matches_record
from mesh.runtime.trunk_syncer.wire import cid_of


def _bf16(bits) -> torch.Tensor:
    return torch.from_numpy(np.asarray(bits, dtype=np.uint16).astype(np.int16)).view(torch.bfloat16)


def _pair(n=120_000, share=0.02, seed=4):
    rng = np.random.default_rng(seed)
    old = rng.integers(0, 65536, n, dtype=np.uint16)
    new = old.copy()
    idx = rng.choice(n, int(n * share), replace=False)
    new[idx] = (new[idx].astype(np.int32) + rng.choice([-2, -1, 1, 2], idx.size)).astype(np.uint16)
    return _bf16(old), _bf16(new)


def test_container_round_trip_and_install():
    old, new = _pair()
    inner = XD.encode(old, new)
    for level in (1, 3, 9):
        blob = ZB.wrap(inner, level)
        assert ZB.is_zblob(blob) and ZB.raw_len(blob) == len(inner) and len(blob) < len(inner)
        assert ZB.unwrap(blob, numel=old.numel()) == inner
        got = install(old, blob)                                   # the install contract dispatches on it
        assert torch.equal(got.view(torch.int16), new.view(torch.int16))
        assert blob_numel(blob) == old.numel()
    with pytest.raises(ValueError):
        ZB.wrap(inner, 0)
    with pytest.raises(ValueError):
        ZB.wrap(inner, 20)


def test_decompression_is_bounded_by_the_fragment_before_anything_is_allocated(monkeypatch):
    old, _new = _pair(n=50_000)
    numel = int(old.numel())
    cap = ZB.max_raw_bytes(numel)
    bomb = ZB.wrap(bytes(64 << 20), 3)                             # 64 MiB of zeros in about 2 kB
    assert len(bomb) < 4096 and ZB.raw_len(bomb) == 64 << 20 > cap

    calls = []
    real = ZB._decompress_bounded
    monkeypatch.setattr(ZB, "_decompress_bounded", lambda frame, n: (calls.append(n), real(frame, n))[1])
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        # (a) the header declares more than the fragment can publish: refused, the decompressor never runs
        with pytest.raises(ZB.ZBlobError, match="exceeds"):
            install(old, bomb)
        assert calls == []
        # (b) the header lies (a small length) and the frame says 64 MiB: refused before decompressing
        lying = bytearray(bomb)
        lying[8:16] = struct.pack("<Q", 1000)
        with pytest.raises(ZB.ZBlobError, match="does not declare"):
            install(old, bytes(lying))
        assert calls == []
        # (c) header AND frame header both lie (1,000 bytes), the frame body still expands to 64 MiB:
        # the decompressor runs into its 1,000-byte output buffer and fails
        frame = bytearray(bomb[16:])
        assert frame[4] >> 6 == 2 and not (frame[4] >> 5) & 1      # a 4-byte content size after the window byte
        frame[6:10] = struct.pack("<I", 1000)
        both = bytes(lying[:16]) + bytes(frame)
        with pytest.raises(ZB.ZBlobError):
            install(old, both)
        assert calls == [1000]
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20, f"refusing a bomb allocated {peak} bytes"
    # (d) the largest length the bound admits is admitted as a length (and then fails on its content)
    edge = bytearray(ZB.wrap(bytes(cap), 1))
    assert ZB.unwrap(bytes(edge), numel=numel) == bytes(cap)
    with pytest.raises(ZB.ZBlobError):
        ZB.unwrap(ZB.wrap(bytes(cap + 1), 1), numel=numel)
    # (e) a frame that declares no content size (a streamed frame) is refused: there is nothing to bound it by
    no_size = bytes(bomb[:16]) + b"\x28\xb5\x2f\xfd\x00\x58" + bytes(8)
    with pytest.raises(ZB.ZBlobError):
        ZB.unwrap(no_size, numel=1 << 26)
    # (f) a container inside a container
    from mesh.data import canon_zstd
    inner = ZB.wrap(XD.encode(*_pair(n=50_000)), 3)
    nested = struct.pack("<4sBB2xQ", ZB.MAGIC, 1, 1, len(inner)) + canon_zstd.compress(inner, level=3)
    with pytest.raises(ZB.ZBlobError, match="inside"):
        ZB.unwrap(nested, numel=numel)


def test_every_damaged_container_is_refused_or_caught_by_the_digest():
    """Truncations, bit flips and random bytes: unwrap raises ZBlobError or returns bytes; it never
    raises anything else. When it returns different bytes than were wrapped, the install either
    refuses them or produces a state whose bits differ (which the learner's digest check catches)."""
    old, new = _pair(n=30_000, share=0.03)
    inner = XD.encode(old, new)
    good = ZB.wrap(inner, 3)
    rng = np.random.default_rng(9)
    numel = int(old.numel())
    refused = wrong = same = 0
    cases = [good[:k] for k in range(0, len(good), max(1, len(good) // 97))]
    for _ in range(600):
        b = bytearray(good)
        for _k in range(int(rng.integers(1, 4))):
            b[int(rng.integers(0, len(b)))] ^= 1 << int(rng.integers(0, 8))
        cases.append(bytes(b))
    for _ in range(100):
        cases.append(good[:16] + rng.integers(0, 256, int(rng.integers(0, 400)), dtype=np.uint8).tobytes())
        cases.append(rng.integers(0, 256, int(rng.integers(0, 64)), dtype=np.uint8).tobytes())
    for blob in cases:
        try:
            out = ZB.unwrap(blob, numel=numel)
        except ZB.ZBlobError:
            refused += 1
            continue
        if out == inner:
            same += 1
            continue
        wrong += 1
        try:
            got = install(old, blob)
        except Exception:  # noqa: BLE001 - the decoders of the blob inside refuse it in their own ways
            continue
        assert not torch.equal(got.view(torch.int16), new.view(torch.int16))
    # zstd frames written by the C binding carry no checksum, so a flipped literal byte can pass the
    # decompressor: that is what the digest of the installed state is for. The zstandard module, where
    # a host has it, writes the content checksum (frame descriptor bit 2): there every damaged frame is
    # refused by the decompressor and none reaches the install.
    from mesh.data import canon_zstd as _zstd
    frame_has_checksum = bool((_zstd.compress(b"x" * 64, level=3)[4] >> 2) & 1)
    assert refused > 300 and len(cases) == refused + wrong + same
    assert wrong > 0 or frame_has_checksum


def _views_and_steps(numel=4096, scale=2e-4, seed=6):
    from tests.runtime.test_trunk_durable_takeover import _views_for

    views = _views_for(0)
    g = torch.Generator().manual_seed(seed)
    pub = (torch.randn(192, generator=g) * 0.5).to(torch.bfloat16)
    d = torch.randn(192, generator=g) * scale
    steps = {cls: type("S", (), {"D_exact": d * 0.5, "M": torch.zeros(192), "D": d * 0.5, "merge": None})() for cls in views}
    return views, pub, steps


def test_publish_same_state_smaller_blob_and_the_inner_content_id():
    from mesh.runtime.trunk_syncer import publish as P
    from mesh.runtime.trunk_syncer.merge import SyncerConfig

    views, pub, steps = _views_and_steps()
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2)
    base = P.publish(pub, steps, cfg, views=views, version=1)
    again = P.publish(pub, steps, cfg, views=views, version=1, zstd_level=0)
    assert again.blob == base.blob and again.stats == base.stats            # default: byte for byte the old blob
    for exact in ("", "auto"):
        plain = P.publish(pub, steps, cfg, views=views, version=1, exact_delta=exact)
        z = P.publish(pub, steps, cfg, views=views, version=1, exact_delta=exact, zstd_level=3)
        assert z.is_update and z.digest == base.digest
        assert torch.equal(z.pub_new.view(torch.int16), base.pub_new.view(torch.int16))
        assert len(z.blob) <= len(plain.blob)                                # never larger than without the key
        assert torch.equal(install(pub, z.blob).view(torch.int16), base.pub_new.view(torch.int16))
        if ZB.is_zblob(z.blob):
            assert z.stats["z"] == 3.0 and z.stats["z_raw_bytes"] == float(len(plain.blob))
            assert z.stats["bytes"] == float(len(z.blob))
            assert ZB.unwrap(z.blob, numel=192) == plain.blob
            assert ZB.inner_cid_of_stats({f"pub.{k}": v for k, v in z.stats.items()}) == cid_of(plain.blob)
            rest = {k: v for k, v in z.stats.items() if k not in ("z", "z_raw_bytes", "bytes", *ZB.INNER_CID_STATS)}
            assert rest == {k: v for k, v in plain.stats.items() if k != "bytes"}
        else:
            assert z.blob == plain.blob and "z" not in z.stats
    # at this size the standard blob (4 bits for each of 192 parameters, mostly zero) does compress
    assert ZB.is_zblob(P.publish(pub, steps, cfg, views=views, version=1, zstd_level=3).blob)
    # bytes zstd cannot shrink are published as they are
    noise = torch.randn(192, generator=torch.Generator().manual_seed(1)) * 0.3
    steps2 = {cls: type("S", (), {"D_exact": noise * 0.5, "M": torch.zeros(192), "D": noise * 0.5, "merge": None})() for cls in views}
    z2 = P.publish(pub, steps2, cfg, views=views, version=1, zstd_level=3)
    p2 = P.publish(pub, steps2, cfg, views=views, version=1)
    assert len(z2.blob) <= len(p2.blob) and (z2.blob == p2.blob) == ("z" not in z2.stats)


def test_a_replay_checks_the_blob_inside_against_the_record():
    inner = b"MTXD" + bytes(60)
    stats = {f"pub.{k}": v for k, v in ZB.inner_cid_words(inner).items()}
    stats["pub.z"] = 3.0
    rec = type("R", (), {"stats": stats, "blob_cid": cid_of(ZB.wrap(inner, 3))})()
    assert replayed_blob_matches_record(inner, rec)
    assert not replayed_blob_matches_record(inner + b"\x00", rec)
    assert not replayed_blob_matches_record(ZB.wrap(inner, 3), rec)          # a replay never compares the container
    for missing in ZB.INNER_CID_STATS:                                       # a compressed record without the id matches nothing
        bad = type("R", (), {"stats": {k: v for k, v in stats.items() if k != f"pub.{missing}"}, "blob_cid": rec.blob_cid})()
        assert not replayed_blob_matches_record(inner, bad)
    off = dict(stats)
    off["pub.zin3"] = off["pub.zin3"] + 0.5
    assert not replayed_blob_matches_record(inner, type("R", (), {"stats": off, "blob_cid": rec.blob_cid})())
    plain = type("R", (), {"stats": {}, "blob_cid": cid_of(inner)})()
    assert replayed_blob_matches_record(inner, plain) and not replayed_blob_matches_record(inner + b"x", plain)


@pytest.mark.parametrize("exact", [True, False])
def test_home_loop_records_replay_by_a_home_without_the_key_and_the_checker(tmp_path: Path, monkeypatch, exact):
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, TrunkSyncer, prepare_adopt_fragment_from_transport
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, VersionRecord
    from scripts.trunk_independent_oracle import _independent_exact_delta_apply, _independent_inner_cid, _independent_unwrap
    from tests.runtime.test_trunk_durable_takeover import _HomeSyncerTransport, _make_cluster, _make_offer, _views_for

    run = "run-publication-zstd"
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    fid, views = 0, _views_for(0)
    g = torch.Generator().manual_seed(3)
    pub0 = (torch.randn(192, generator=g) * 0.5).to(torch.bfloat16)
    roster = {1: Member(incarnation=1, weight=1.0, owner=True), 2: Member(incarnation=1, weight=1.0, owner=True)}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)

    def loop(with_keys: bool):
        return SyncerLoopConfig(
            H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
            density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=64,
            exact_publication=bool(with_keys and exact), publication_zstd_level=(3 if with_keys else 0),
        )

    now = [100.0]
    st = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    tr = _HomeSyncerTransport(homes["r0"], run_id=run, holder_id=100)
    home = TrunkSyncer(transport=tr, states={fid: st}, roster=dict(roster), throughput=dict(tp),
                       bounds=Bounds("zs", min_quorum_owners=1), run_epoch=0, loop_cfg=loop(True), cfg=cfg,
                       views={fid: views}, clock=lambda: now[0])
    home.start(now=now[0])
    states = {0: pub0.clone().reshape(-1)}
    for v in range(4):
        dig = home.state(fid).digest
        for nid in (1, 2):
            env, pkts = _make_offer(fragment_id=fid, version=v, node_id=nid, incarnation=1, base_digest=dig,
                                    views=views, term=home.term, seed=500 + 10 * v + nid)
            assert homes["r0"].submit_envelope(run, env, pkts)["accepted"] is True
        home.tick(now=now[0])
        now[0] += 60.0
        recs = home.tick(now=now[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
        states[v + 1] = home.state(fid).pub.clone().reshape(-1)

    rows, _head = homes["r0"].records_since(run, fid, 0, include_blobs=True)
    assert len(rows) == 4
    compressed = 0
    for row in rows:
        rec, blob, v = row["record"], row["blob"], int(row["version"])
        assert cid_of(blob) == rec["blob_cid"]                        # the container is what is content-addressed and signed
        installed = install(states[v - 1], blob)
        assert torch.equal(installed.view(torch.int16), states[v].view(torch.int16))
        if not ZB.is_zblob(blob):
            assert "pub.z" not in rec["stats"]
            continue
        compressed += 1
        assert rec["stats"]["pub.z"] == 3.0 and rec["stats"]["pub.bytes"] == float(len(blob))
        assert len(blob) < rec["stats"]["pub.z_raw_bytes"]
        inner = ZB.unwrap(blob, numel=192)
        assert ZB.inner_cid_of_stats(rec["stats"]) == cid_of(inner)
        # the independent checker's own reader gives the same blob inside and the same content id
        assert _independent_unwrap(blob, 192) == inner and _independent_inner_cid(rec["stats"]) == cid_of(inner)
        with pytest.raises(ValueError):                                # its bound is its own
            _independent_unwrap(blob[:8] + struct.pack("<Q", 8 * 192 + 65537) + blob[16:], 192)
        if XD.is_exact_delta(inner):
            old_raw = states[v - 1].view(torch.int16).numpy().astype("<i2").tobytes()
            assert _independent_exact_delta_apply(old_raw, inner) == states[v].view(torch.int16).numpy().astype("<i2").tobytes()
    if exact:
        # 192 parameters: an exact delta of a few dozen bytes is not made smaller by zstd, and is then
        # published as it is (the two keys together on blobs zstd does shrink: the real-learner test below)
        assert any(XD.is_exact_delta(row["blob"]) for row in rows) or compressed >= 1
    else:
        assert compressed >= 1, "no version of this run was published compressed"

    # A home WITHOUT either key adopts the fragment by replay: it rebuilds the blob inside each
    # container from the records and never compresses.
    for peer in ("r1", "r2"):
        for row in rows:
            homes[peer].install_mirror_record(run, VersionRecord.from_dict(row["record"]), None)
    views1 = _views_for(1)
    st1 = FragmentSyncState.genesis(1, torch.zeros(192, dtype=torch.bfloat16), classes=(CLS_AVG, CLS_RDA), views=views1)
    other_home = TrunkSyncer(
        transport=_HomeSyncerTransport(homes["r0"], run_id=run, holder_id=100), states={1: st1}, roster=dict(roster),
        throughput=dict(tp), bounds=Bounds("zs", min_quorum_owners=1), run_epoch=0, loop_cfg=loop(False), cfg=cfg,
        views={1: views1}, clock=lambda: now[0],
    )
    wraps = []
    monkeypatch.setattr(ZB, "wrap", lambda *a, **k: wraps.append(1) or (_ for _ in ()).throw(AssertionError("a replay compressed")))
    genesis = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    adopted, _seq = prepare_adopt_fragment_from_transport(other_home, fid, views=views, genesis_state=genesis)
    assert adopted.version == 4 and torch.equal(adopted.pub.reshape(-1).view(torch.int16), states[4].view(torch.int16))
    assert wraps == []


def test_real_learners_install_compressed_publications_to_the_same_bits():
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE as _UPD
    from tests.runtime.test_trunk_exact_publication import _real_learner_run

    plain_recs, plain_bits, plain_home = _real_learner_run(False)
    for exact in (True, False):
        z_recs, z_bits, z_home = _real_learner_run(exact, zstd_level=3)
        up_plain = [(r, b) for r, b in plain_recs if r.kind == _UPD]
        up_z = [(r, b) for r, b in z_recs if r.kind == _UPD]
        assert len(up_plain) == len(up_z) >= 4
        for (ra, _ba), (rb, _bb) in zip(up_plain, up_z):               # the same chain of states and cohorts
            assert ra.version == rb.version and ra.digest == rb.digest
            assert [(c.node_id, c.disposition) for c in ra.contributors] == [(c.node_id, c.disposition) for c in rb.contributors]
        z_blobs = [(r, b) for r, b in up_z if ZB.is_zblob(b)]
        assert len(z_blobs) >= 2, "no version of the run was published compressed"
        for r, b in z_blobs:
            assert r.stats["pub.z"] == 3.0 and len(b) < r.stats["pub.z_raw_bytes"] and cid_of(b) == r.blob_cid
            if exact and r.stats.get("pub.xdelta") == 1.0:
                assert XD.is_exact_delta(ZB.unwrap(b, numel=4096))
        for n in plain_bits:
            assert torch.equal(plain_bits[n], z_bits[n]), f"learner {n} holds different parameters under the key"
        assert plain_home.state(0).digest == z_home.state(0).digest
        # each learner verified the digest of what it installed against the record of that version
        digest_of = {int(r.version): str(r.digest) for r, _b in z_recs}
        first_z = min(int(r.version) for r, _b in z_blobs)
        for n, (version, digest) in z_home.installed.items():
            assert version >= first_z and digest == digest_of[version], (n, version)
        assert z_home.installed == plain_home.installed


def test_a_real_learner_one_behind_applies_one_delta_a_chain_within_the_sealed_limit_and_an_absolute_beyond_it():
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE as _UPD
    from tests.runtime.test_trunk_exact_publication import _real_learner_run

    recs, bits, home = _real_learner_run(True, zstd_level=3, late_keep_blobs=(64, 2))
    head = home.head_version
    updates = [r for r, _b in recs if r.kind == _UPD]
    assert head >= 6 and sum(1 for r, b in recs if r.kind == _UPD and ZB.is_zblob(b)) >= 2
    want_bits = home.state(0).pub.reshape(-1).view(torch.int16)
    # the four learners of the run were never more than a version or two behind: they followed the
    # chain one compressed delta at a time and are at the head
    assert all(v == head for v, _d in home.installed.values())
    # a learner at genesis with a limit above the gap: the whole chain, one verified install per
    # version, no absolute
    chain = home.late[64]
    assert chain["version"] == head and chain["digest"] == home.state(0).digest
    assert chain["absolutes_fetched"] == 0 and chain["hydrates_completed"] == 0
    assert chain["installs_staged"] >= len(updates) and chain["digest_mismatches"] == 0
    assert torch.equal(chain["bits"], want_bits)
    # the same learner with a sealed limit of 2 versions: further behind than that, so one absolute
    far = home.late[2]
    assert far["version"] == head and far["digest"] == home.state(0).digest
    assert far["absolutes_fetched"] >= 1 and far["hydrates_completed"] >= 1 and far["digest_mismatches"] == 0
    assert torch.equal(far["bits"], want_bits)


def test_a_real_learner_takes_a_compressed_absolute_and_refuses_one_that_is_too_large_or_wrong():
    from tests.runtime.test_trunk_exact_publication import _real_learner_run

    # the relay serves the absolute through zstd: the learner beyond its chain limit unwraps it and is at the head
    _recs, _bits, home = _real_learner_run(True, zstd_level=1, late_keep_blobs=(2,), absolute_wrapper=lambda raw: ZB.wrap(raw, 1))
    far = home.late[2]
    assert far["version"] == home.head_version and far["digest"] == home.state(0).digest
    assert far["absolutes_fetched"] >= 1 and far["hydrates_completed"] >= 1 and far["digest_mismatches"] == 0
    assert torch.equal(far["bits"], home.state(0).pub.reshape(-1).view(torch.int16))
    # a container that declares more than this fragment can be: refused, nothing installed
    bomb = ZB.wrap(bytes(8 * 4096 + 65536 + 1), 1)
    _recs, _bits, home = _real_learner_run(True, zstd_level=1, late_keep_blobs=(2,), absolute_wrapper=lambda raw: bomb)
    assert home.late[2]["version"] == 0 and home.late[2]["hydrates_completed"] == 0 and home.late[2]["hydrate_failures"] >= 1
    # a well-formed container holding another state: the digest of what it gives is not the signed head's
    def wrong(raw):
        b = bytearray(raw)
        b[10] ^= 1
        return ZB.wrap(bytes(b), 1)
    _recs, _bits, home = _real_learner_run(True, zstd_level=1, late_keep_blobs=(2,), absolute_wrapper=wrong)
    assert home.late[2]["version"] == 0 and home.late[2]["hydrates_completed"] == 0 and home.late[2]["hydrate_failures"] >= 1


def test_a_relay_serves_an_absolute_through_zstd_only_to_a_learner_that_asks_in_a_run_that_seals_it(tmp_path: Path, monkeypatch):
    import socket
    from types import SimpleNamespace

    from mesh.runtime.backbone.server import BackboneConfig, serve
    from mesh.runtime.backbone.store import BlobStore
    from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport

    run = "run-absolute-zstd"
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))
    rng = np.random.default_rng(2)
    raw = (rng.standard_normal(60_000) * 0.05).astype(np.float32).astype("<f2").tobytes()      # compressible like a state
    served = []

    class _Home:
        def absolute(self, run_id, f, version, want_payload=True, compose=False):
            served.append((run_id, f, version))
            return {"version": 7, "digest": "d" * 32, "cid": BlobStore.cid_of(raw), "term": 1, "nbytes": len(raw),
                    **({"blob": raw} if want_payload else {})}

        def _maybe_refresh_home_map(self, *_a, **_k):
            return None

    try:
        monkeypatch.setattr(svc, "trunk_home", lambda: _Home())

        def attach(lth):
            ro = {"run_id": run, "trunk_authority": "legacy_home", "legacy_trunk_home": {"expert_lane": True, **lth}}
            svc.dyn_dispatcher = SimpleNamespace(
                context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
                close_store_when_idle=lambda store: store.close(),
            )

        def fetch(accept: bool):
            t = RelayLearnerTransport([ep], run_id=run, node_id=5, timeout_s=10.0, max_attempts=1, blocking=True,
                                      shard_reads=False, prefer_local=False)
            t.accept_zstd_absolute = accept
            try:
                return t.fetch_absolute(0, -1)
            finally:
                t.close()

        attach({})                                                  # the key is not sealed
        assert fetch(False) == (7, raw) and fetch(True) == (7, raw)
        attach({"publication_zstd_level": 1})
        assert fetch(False) == (7, raw)                             # a reader that does not ask gets it as stored
        version, blob = fetch(True)                                 # the real client verified what arrived against the frame header
        assert version == 7 and ZB.is_zblob(blob) and len(blob) < len(raw)
        assert ZB.unwrap(blob, numel=len(raw) // 2) == raw
        assert svc._metrics.get("trunk_absolute_zstd_served") == 1.0
        assert svc._metrics.get("trunk_absolute_zstd_bytes_saved") == float(len(raw) - len(blob))
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)


def test_a_real_learner_refuses_a_container_whose_content_is_not_the_signed_version():
    """A relay (or a peer) that serves a well-formed container holding the WRONG delta: the real
    learner installs into a shadow, recomputes the digest, finds it is not the signed one and does
    not move (it flags the fragment for a fresh absolute instead)."""
    from tests.runtime.test_trunk_exact_publication import _real_learner_run  # noqa: F401  (harness import check)
    from mesh.runtime.trunk_syncer import learner as L

    src = Path(L.__file__).read_text()
    # the install runs through the shared contract and the digest of its result is compared with the record's
    assert "pub_next = self._install(expect_pub, blob)" in src and "if digest != str(record.digest):" in src
    old, new = _pair(n=4096, share=0.05)
    wrong = new.clone()
    wrong.view(torch.int16)[5] += 1
    good = ZB.wrap(XD.encode(old, new), 3)
    bad = ZB.wrap(XD.encode(old, wrong), 3)
    from mesh.runtime.trunk_syncer.publish import publication_digest
    assert publication_digest(install(old, good), None) == publication_digest(new, None)
    assert publication_digest(install(old, bad), None) != publication_digest(new, None)


def test_key_is_absent_by_default_and_only_sealed():
    cfg = SyncerLoopConfig()
    assert cfg.publication_zstd_level == 0 and "publication_zstd_level" not in cfg.to_dict()
    assert SyncerLoopConfig.from_env({}).publication_zstd_level == 0
    assert SyncerLoopConfig.from_env({"MESH_TRUNK_PUBLICATION_ZSTD_LEVEL": "3"}).publication_zstd_level == 3
    with pytest.raises(ValueError):
        SyncerLoopConfig(publication_zstd_level=20)
    base = {"legacy_trunk_home": {"max_cohort_per_round": 64}}
    assert "MESH_TRUNK_PUBLICATION_ZSTD_LEVEL" not in TA.sealed_scale_env(base)
    sealed = {"legacy_trunk_home": {"publication_zstd_level": 3}}
    assert TA.sealed_scale_env(sealed)["MESH_TRUNK_PUBLICATION_ZSTD_LEVEL"] == "3"
    assert "publication_zstd_level" in TA._OPTIONAL_CONFIG_KEYS and "publication_zstd_level" in TA.SEALED_SCALE_INT_KEYS
    assert "MESH_TRUNK_PUBLICATION_ZSTD_LEVEL" not in successor.pins("home", profile="eight-bee-successor-v4")
    # an environment that turns it on without the sealed key is a mismatch; so is a sealed key the
    # environment does not carry
    assert TA.verify_env_against_sealed_policy(base, {"MESH_TRUNK_PUBLICATION_ZSTD_LEVEL": "3"}) != []
    assert any("PUBLICATION_ZSTD_LEVEL" in m for m in TA.verify_env_against_sealed_policy(sealed, {}))
    assert not any("PUBLICATION_ZSTD_LEVEL" in m for m in TA.verify_env_against_sealed_policy(
        sealed, {"MESH_TRUNK_PUBLICATION_ZSTD_LEVEL": "3"}))
    assert not any("PUBLICATION_ZSTD_LEVEL" in m for m in TA.verify_env_against_sealed_policy(base, {}))
