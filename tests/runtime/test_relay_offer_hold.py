"""A relay keeps a covered offer long enough for the independent trunk checker's copy (an internal work item, item B).

Found on the first production run (a hardware run, read on the ended run's check directory, read-only): the
independent trunk check replays every fragment from its genesis and needs every accepted offer since. It
copied the relays' offers every 12 minutes and stopped being able to replay at versions 14 to 16 of every
fragment: ``version 16 accepted offer 474551de...: no relay holds its envelope any more and it is not in the
offer store``. A relay deletes an offer the moment a replicated checkpoint of its fragment covers it; an
offer accepted in the round before a checkpoint lives for that one round. No copy loop of any period is safe
against that.

The fix, behind the sealed ``legacy_trunk_home.relay_offer_hold_s`` (absent: nothing changes): a covered
offer leaves the relay's offer table exactly as before (the home's pulls, the pending caps and the
standing-offer lookups do not see it) and is kept, with its packet bytes, in a table of its own for the
sealed seconds, bounded by ``relay_offer_hold_max_mib``; the check's collection reads that table too.

A real relay servicer object and its real store (sqlite and blob files); the clock is the relay's own
injectable clock. No process is started.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path

import pytest

from mesh.control import production_policy as PP
from mesh.control import trunk_authority as TA
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
from ops.launch.fine3 import check_run_trunk as CRT

RUN = "run-growth-hold"
SELF = "127.0.0.1:19921"
OTHER = "127.0.0.1:19922"
PACKET = 64 * 1024


def _relay(tmp_path: Path, monkeypatch, **lth):
    monkeypatch.delenv("MESH_TRUNK_KEEP_BLOBS", raising=False)
    monkeypatch.setenv("MESH_TRUNK_HOME_MAP", ",".join(f"{p}={SELF}" for p in range(24)))
    monkeypatch.setenv("MESH_TRUNK_RELAYS", f"{SELF},{OTHER}")
    vol = tmp_path / "relay-0"
    vol.mkdir()
    servicer = BackboneServicer(BackboneConfig(
        region="r0", self_endpoint=SELF, peers=(OTHER,), port=19921,
        region_endpoints={"r0": SELF, "r1": OTHER}, store_path=str(vol / "backbone.sqlite"), workers=2,
    ), dyn_enable=False)
    servicer.dyn_run_object = {
        "v": 2, "trunk_authority": "legacy_home",
        "legacy_trunk_home": {"v": 1, "relay_keep_blobs": 4, **lth},
        "relay_tier_policy": {"v": 1, "relay_count": 3},
    }
    home = servicer.trunk_home()
    assert home is not None
    clock = [1_000_000.0]
    home._clock = lambda: clock[0]
    return servicer, home, clock, vol


def _offer(servicer, fragment: int, version: int, clock, *, nbytes: int = PACKET) -> tuple[str, str]:
    """One accepted offer as the relay stores it: its packet bytes under their content id, then the row."""
    store = servicer.store
    cid = store.blobs.put(os.urandom(nbytes), durable=True)
    oid = f"offer-{fragment}-{version}"
    seq, verdict = store.trunk_env_append(
        RUN, fragment_id=fragment, version=version, node_id=7, incarnation=1, offer_id=oid, term=1,
        envelope_json=json.dumps({"offer_id": oid, "fragment_id": fragment, "version": version}),
        packets=[{"cid": cid, "name": "fresh", "nbytes": nbytes}], nbytes=nbytes, now=clock[0])
    assert verdict == "accepted", verdict
    return oid, cid


def _blob_on_disk(servicer, cid: str) -> bool:
    servicer.store.drain_blob_collection()
    digest = cid.split(":", 1)[1]
    return any(p.name.endswith(digest) or p.name == digest for p in Path(servicer.store.blobs.root).rglob("*") if p.is_file())


def _tables(vol: Path) -> set[str]:
    db = sqlite3.connect(f"file:{vol}/backbone.sqlite?mode=ro", uri=True)
    try:
        return {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    finally:
        db.close()


def _checker_sees(vol: Path, tmp_path: Path) -> dict:
    """What the independent check's own collection finds on this relay (it works on a copy of the store)."""
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    return CRT.collect_relays([vol], RUN, scratch, None)["envelopes"]


def test_absent_the_covered_offer_is_gone_at_once_and_the_checker_cannot_copy_it(tmp_path, monkeypatch):
    """Today's behaviour, and the defect as the production run met it."""
    servicer, home, clock, vol = _relay(tmp_path, monkeypatch)
    try:
        assert getattr(home, "offer_hold_s", 0) == 0
        old, old_cid = _offer(servicer, 0, 15, clock)      # accepted in the round before the checkpoint at 16
        new, _ = _offer(servicer, 0, 16, clock)
        assert home._collect_offers(RUN, 0, 16) == 1
        assert servicer.store.trunk_env_count(RUN, 0) == 1
        assert "trunk_env_held" not in _tables(vol)        # a run without the key never has the table
        assert not _blob_on_disk(servicer, old_cid)
        assert set(_checker_sees(vol, tmp_path)) == {new}
    finally:
        servicer.shutdown()


def test_sealed_a_covered_offer_is_held_for_the_checker_and_hidden_from_the_home(tmp_path, monkeypatch):
    servicer, home, clock, vol = _relay(tmp_path, monkeypatch, relay_offer_hold_s=600)
    try:
        assert home.offer_hold_s == 600 and home.offer_hold_max_bytes == 4096 * 1024 * 1024
        store = servicer.store
        a, a_cid = _offer(servicer, 0, 14, clock)
        b, b_cid = _offer(servicer, 0, 15, clock)
        c, c_cid = _offer(servicer, 0, 16, clock)
        d, d_cid = _offer(servicer, 1, 3, clock)
        assert home._collect_offers(RUN, 0, 16) == 2       # the same count the home is told today
        # the home, the pending caps and the standing-offer lookups see what they saw before the fix
        assert store.trunk_env_count(RUN, 0) == 1
        assert [r["offer_id"] for r in store.trunk_env_since_cursors(RUN, {0: 0, 1: 0})] == [c, d]
        assert store.trunk_env_lookup(RUN, offer_id=a) is None and store.trunk_env_lookup(RUN, offer_id=b) is None
        # the bytes stay, and the independent check's collection finds every offer with its packets
        assert _blob_on_disk(servicer, a_cid) and _blob_on_disk(servicer, b_cid)
        seen = _checker_sees(vol, tmp_path)
        assert set(seen) == {a, b, c, d}
        assert json.loads(seen[a]["packets_json"])[0]["cid"] == a_cid and seen[a]["version"] == 14
        assert home.metrics["offer_hold_held"] == 2.0

        # 599 s later a collection on ANOTHER fragment releases nothing; at 600 s it releases both
        clock[0] += 599
        assert home._collect_offers(RUN, 1, 0) == 0
        assert set(_checker_sees(vol, tmp_path)) == {a, b, c, d} and _blob_on_disk(servicer, a_cid)
        clock[0] += 1
        assert home._collect_offers(RUN, 1, 0) == 0
        assert set(_checker_sees(vol, tmp_path)) == {c, d}
        assert not _blob_on_disk(servicer, a_cid) and not _blob_on_disk(servicer, b_cid)
        assert _blob_on_disk(servicer, c_cid) and _blob_on_disk(servicer, d_cid)
        assert home.metrics["offer_hold_held"] == 0.0 and home.metrics["offer_hold_held_bytes"] == 0.0
        db = sqlite3.connect(f"file:{vol}/backbone.sqlite?mode=ro", uri=True)
        try:
            # no packet root is left behind for a released offer
            assert db.execute("select count(*) from trunk_packets").fetchone()[0] == 2
            assert db.execute("select count(*) from trunk_env_held").fetchone()[0] == 0
        finally:
            db.close()
    finally:
        servicer.shutdown()


def test_sealed_many_checkpoints_the_held_offers_reach_a_plateau(tmp_path, monkeypatch):
    """Twelve offers an hour on each of eight fragments, a checkpoint every eight versions, for five days:
    what the relay holds after the first hold period never exceeds the offers of one hold period plus one
    checkpoint interval."""
    servicer, home, clock, vol = _relay(tmp_path, monkeypatch, relay_offer_hold_s=1800)
    try:
        samples = []
        for version in range(1, 5 * 24 * 12 + 1):
            for f in range(8):
                _offer(servicer, f, version, clock, nbytes=2048)
            clock[0] += 300.0
            if version % 8 == 0:
                for f in range(8):
                    home._collect_offers(RUN, f, version)
                samples.append((int(home.metrics["offer_hold_held"]), servicer.store.trunk_env_count(RUN, 0)))
        held = [h for h, _ in samples]
        # one checkpoint interval is 8 versions of 300 s = 2400 s > the hold: only the newest collection is held
        assert max(held) <= 8 * 8 and held[-1] == held[2], held[:6]
        assert all(pending <= 1 for _, pending in samples)
        servicer.store.drain_blob_collection()
        files = sum(1 for p in Path(servicer.store.blobs.root).rglob("*") if p.is_file())
        assert files <= 8 * 8 + 8, files
    finally:
        servicer.shutdown()


def test_sealed_the_byte_cap_releases_the_oldest_and_says_so(tmp_path, monkeypatch, caplog):
    servicer, home, clock, vol = _relay(tmp_path, monkeypatch, relay_offer_hold_s=3600, relay_offer_hold_max_mib=1)
    try:
        assert home.offer_hold_max_bytes == 1024 * 1024
        offers = []
        for v in range(1, 5):
            offers.append(_offer(servicer, 0, v, clock, nbytes=400 * 1024))
            clock[0] += 10
        with caplog.at_level(logging.WARNING):
            assert home._collect_offers(RUN, 0, 5) == 4
        assert "TRUNK_OFFER_HOLD_OVER_CAP" in caplog.text and "released=2" in caplog.text
        assert home.metrics["offer_hold_released_over_cap"] == 2.0
        seen = set(_checker_sees(vol, tmp_path))
        assert seen == {offers[2][0], offers[3][0]}                      # the two newest fit under 1 MiB
        assert not _blob_on_disk(servicer, offers[0][1]) and _blob_on_disk(servicer, offers[3][1])
    finally:
        servicer.shutdown()


def test_every_collection_of_the_relay_goes_through_the_hold():
    src = (Path(__file__).resolve().parents[2] / "mesh/runtime/backbone/trunk_home.py").read_text()
    body = src.split("def _collect_offers", 1)[1].split("\n    def ", 1)[0]
    assert src.count("self.store.trunk_env_collect(") == 1 and "self.store.trunk_env_collect(" in body
    assert src.count("self._collect_offers(") == 3      # the home's retention and the two checkpoint-from-a-peer paths


def _run(**lth):
    return {"trunk_authority": "legacy_home",
            "legacy_trunk_home": {"v": 1, "run_id": "r-growth", "relays": ["127.0.0.1:10001"], **lth}}


def test_the_keys_are_sealed_integers_proof_only_and_carried_by_the_launch_tool():
    from mesh.wire.status import DynError
    from ops.launch.fine3 import launch_common as LC
    assert {"relay_offer_hold_s", "relay_offer_hold_max_mib"} <= TA._OPTIONAL_CONFIG_KEYS
    TA.validate(_run())
    TA.validate(_run(relay_offer_hold_s=1800))
    TA.validate(_run(relay_offer_hold_s=1800, relay_offer_hold_max_mib=8192))
    for bad in (dict(relay_offer_hold_s=0), dict(relay_offer_hold_s=True), dict(relay_offer_hold_s="600"),
                dict(relay_offer_hold_s=86401), dict(relay_offer_hold_max_mib=512),
                dict(relay_offer_hold_s=600, relay_offer_hold_max_mib=0)):
        with pytest.raises(DynError):
            TA.validate(_run(**bad))
    assert TA.sealed_relay_offer_hold(_run()) == (0, 0)
    assert TA.sealed_relay_offer_hold(_run(relay_offer_hold_s=600)) == (600, 4096 << 20)
    assert TA.sealed_relay_offer_hold(_run(relay_offer_hold_s=600, relay_offer_hold_max_mib=16)) == (600, 16 << 20)
    assert LC._parse_trunk_home_flag("relay_offer_hold_s=1800") == {"relay_offer_hold_s": 1800}
    assert LC._parse_trunk_home_flag("relay_offer_hold_max_mib=2048") == {"relay_offer_hold_max_mib": 2048}
    with pytest.raises(SystemExit, match="REFUSED_TRUNK_TRANSPORT_FLAG"):
        LC._parse_trunk_home_flag("relay_offer_hold_s")
    tmpl = {"relay_offer_hold_s": 1800, "relay_offer_hold_max_mib": 2048}
    assert LC._apply_sealed_trunk_scale_policy({}, tmpl, explicit_trunk_homes=None, n_homes=3) == tmpl
    assert LC._apply_sealed_trunk_scale_policy({}, {}, explicit_trunk_homes=None, n_homes=3) == {}
    for key in ("relay_offer_hold_s", "relay_offer_hold_max_mib"):
        assert PP.classify_key(f"legacy_trunk_home.{key}").policy_class is PP.PolicyClass.ALLOWED
        assert key not in LC._PROOF_ONLY_TRANSPORT_FLAG_KEYS
    # no environment variable is derived from them for any process
    assert TA.sealed_relay_storage_env({"relay_offer_hold_s": 600}) == {}
    assert TA.sealed_scale_env(_run(relay_offer_hold_s=600)) == TA.sealed_scale_env(_run())


# ---------------------------------------------------------------- a mirror's eviction and its newest absolute
def _mirror(tmp_path: Path, monkeypatch):
    """A relay that mirrors every fragment (the other relay is the home), sealed relay_mirror_evict, keep 4."""
    from tests.runtime.test_mirror_blob_retention import _relay as _mirror_relay
    return _mirror_relay(tmp_path, monkeypatch, relay_mirror_evict=True)


def test_sealed_a_mirror_keeps_every_blob_above_its_newest_absolute(tmp_path, monkeypatch):
    """What a learner that joins late or restarts far behind needs from ONE relay: an absolute and every
    published blob from it to the head. A mirror's absolutes arrive by replication, after the versions; a
    mirror that released everything below head - keep while its newest absolute was older than that had a
    hole no learner could cross. Here the absolute of version 8 is the newest this mirror holds while the
    home publishes on to version 30 (keep 4)."""
    from tests.runtime.test_mirror_blob_retention import RUN as MRUN, BLOB, KEEP, _record, _row
    servicer, home = _mirror(tmp_path, monkeypatch)
    try:
        store = servicer.store
        prev = "genesis"

        def publish(v_from: int, v_to: int):
            nonlocal prev
            for v in range(v_from, v_to + 1):
                rec, blob = _record(0, v, prev_digest=prev, blob=os.urandom(BLOB), contributors=_row(0, v))
                assert home.install_mirror_record(MRUN, rec, blob)["accepted"]
                prev = rec.digest

        def held() -> list[int]:
            return [v for v in range(1, 40) if (store.trunk_version_row(MRUN, 0, v) or {}).get("blob_retained")]

        store.trunk_absolute_put(MRUN, 0, 0, digest="genesis", cid="b2:" + "0" * 64, term=1, nbytes=1, now=1.0)
        publish(1, 8)
        store.trunk_absolute_put(MRUN, 0, 8, digest="d8", cid="b2:" + "8" * 64, term=1, nbytes=1, now=2.0)
        publish(9, 30)
        # the absolute of 16 and of 24 have not arrived: everything above 8 is still here (22 blobs, not 4)
        assert held() == list(range(9, 31)), held()
        assert store.metrics.get("trunk_version_evict_held_for_absolute", 0) > 0
        # the absolute of 24 arrives; the next version releases everything it covers
        store.trunk_absolute_put(MRUN, 0, 24, digest="d24", cid="b2:" + "4" * 64, term=1, nbytes=1, now=3.0)
        publish(31, 31)
        assert held() == list(range(25, 32)), held()
        # with an absolute every 8 versions arriving on time the store holds at most the blobs since the
        # newest absolute (under 8) or keep, whichever is more: a level, for as long as the run goes
        for v in range(32, 400):
            publish(v, v)
            if v % 8 == 0:
                store.trunk_absolute_put(MRUN, 0, v, digest=f"d{v}", cid="b2:" + f"{v:064d}", term=1, nbytes=1, now=float(v))
            now_held = [u for u in range(max(1, v - 40), v + 1) if store.trunk_version_row(MRUN, 0, u)["blob_retained"]]
            assert len(now_held) <= max(KEEP, 8) and now_held[-1] == v, (v, now_held)
    finally:
        servicer.shutdown()
