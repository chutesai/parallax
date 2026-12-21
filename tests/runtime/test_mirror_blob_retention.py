"""A relay that MIRRORS a fragment must not keep every published blob of it for ever.

Found on real hardware (run a hardware run, 2026-12-18, read from the relays' own record stores): the relay
that is the HOME of a fragment releases the blobs of versions older than head - keep_blobs when it
commits a version (``TrunkHome.commit_record`` -> ``BackboneStore.trunk_version_evict_blobs``). The two
other relays receive the same version through ``TrunkHome.install_mirror_record`` and never release
anything: after three hours every relay still held every published blob of the sixteen fragments it
mirrors (versions 4 to 16 of 16), and a relay's store grew by two thirds of everything ever published.

Sealed ``legacy_trunk_home.relay_mirror_evict`` (a yes; absent by default; proof-only): a mirror
releases a fragment's blobs older than its own head - keep_blobs after it installs a version, with the
home's own rule and the home's own function. Absent: nothing changes.

The actors are real: a relay servicer with its durable record store and blob store on disk, its
``TrunkHome`` built by the servicer from the sealed run object, records of the wire's own shape.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from mesh.control import trunk_authority as TA
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
from types import SimpleNamespace

from tests.runtime.test_trunk_syncer_s3 import _contributor, _record

RUN = "run-real9-mirror"
SELF = "127.0.0.1:19911"
OTHER = "127.0.0.1:19912"
BLOB = 64 * 1024
KEEP = 4


def _row(fragment: int, version: int):
    """One accepted contributor row (an UPDATE names at least one)."""
    return [_contributor(SimpleNamespace(node_id=7, incarnation=1, offer_id=f"o-{fragment}-{version}", c_tokens=1024, c_steps=1))]


def _relay(tmp_path: Path, monkeypatch, **lth):
    """A relay whose home map names the OTHER relay as the home of every fragment: this one mirrors."""
    monkeypatch.delenv("MESH_TRUNK_KEEP_BLOBS", raising=False)
    monkeypatch.setenv("MESH_TRUNK_HOME_MAP", ",".join(f"{p}={OTHER}" for p in range(24)))
    monkeypatch.setenv("MESH_TRUNK_RELAYS", f"{OTHER},{SELF}")
    servicer = BackboneServicer(BackboneConfig(
        region="r1", self_endpoint=SELF, peers=(OTHER,), port=19911,
        region_endpoints={"r0": OTHER, "r1": SELF}, store_path=str(tmp_path / "bb.sqlite"), workers=2,
    ), dyn_enable=False)
    servicer.dyn_run_object = {
        "v": 2, "trunk_authority": "legacy_home",
        # the relay's retention is the sealed legacy_trunk_home.relay_keep_blobs since the security lane's
        # merge (it no longer reads policy.keep_blobs: integration branch, twelfth shift, fixture only)
        "legacy_trunk_home": {"v": 1, "policy": {"keep_blobs": KEEP}, "relay_keep_blobs": KEEP, **lth},
        "relay_tier_policy": {"v": 1, "relay_count": 3},
    }
    home = servicer.trunk_home()
    assert home is not None and home.keep_blobs == KEEP and not home.is_home(0)
    return servicer, home


def _on_disk(servicer) -> int:
    servicer.store.drain_blob_collection()
    return sum(p.stat().st_size for p in Path(servicer.store.blobs.root).rglob("*") if p.is_file())


def _absolute(home, fragment: int, rec) -> None:
    """The home relay's other leg: the absolute of a version just published (16 bytes here). A mirror
    releases nothing above the newest absolute it holds (the security lane's sixth shift: a joiner needs
    every blob after an absolute), so a fixture that sends versions alone releases nothing."""
    if int(rec.version) % KEEP == 0:      # the cadence of these scenes: within keep_blobs, so keep decides
        assert home.put_absolute(RUN, fragment, int(rec.version), rec.digest, b"a" * 16, term=int(rec.term), from_peer=True)["accepted"]


def _mirror_versions(servicer, home, count: int, *, fragment: int = 0, sample_every: int = 10) -> list[int]:
    """The home relay's push leg, ``count`` times: one UPDATE version with a new blob each. Returns the
    bytes of the blob files on disk after every ``sample_every`` versions."""
    prev = "genesis"
    sizes = []
    for v in range(1, count + 1):
        rec, blob = _record(fragment, v, prev_digest=prev, blob=os.urandom(BLOB), contributors=_row(fragment, v))
        ack = home.install_mirror_record(RUN, rec, blob)
        assert ack["accepted"], ack
        _absolute(home, fragment, rec)
        prev = rec.digest
        if v % sample_every == 0:
            sizes.append(_on_disk(servicer))
    return sizes


def test_default_a_mirror_keeps_every_blob_as_before(tmp_path, monkeypatch):
    """The key absent: the behaviour of the base commit is pinned (every blob stays)."""
    servicer, home = _relay(tmp_path, monkeypatch)
    try:
        sizes = _mirror_versions(servicer, home, 40)
        assert sizes[-1] >= 40 * BLOB, sizes
        assert servicer.store.trunk_version_row(RUN, 0, 1)["blob_retained"]
    finally:
        servicer.shutdown()


def test_sealed_a_mirror_releases_blobs_older_than_head_minus_keep(tmp_path, monkeypatch):
    servicer, home = _relay(tmp_path, monkeypatch, relay_mirror_evict=True)
    try:
        sizes = _mirror_versions(servicer, home, 40)
        # after the first KEEP versions the store holds KEEP blobs, at every sample
        assert all(KEEP * BLOB <= s <= (KEEP + 1) * BLOB for s in sizes), sizes
        store = servicer.store
        assert not store.trunk_version_row(RUN, 0, 40 - KEEP)["blob_retained"]
        assert store.trunk_version_row(RUN, 0, 40 - KEEP + 1)["blob_retained"]
        assert store.trunk_version_row(RUN, 0, 40)["blob_retained"]
        # the rows stay: the record history is what a reader replays; only the bytes go
        assert store.trunk_version_row(RUN, 0, 1)["digest"] == "digest-0-1"
    finally:
        servicer.shutdown()


def test_sealed_many_days_of_versions_reach_a_plateau_on_every_mirrored_fragment(tmp_path, monkeypatch):
    """Four versions per fragment per hour for five days on 16 mirrored fragments (the count one relay of
    three mirrors): 480 versions each. The store's blob bytes after the warm-up never exceed
    (keep + 1) blobs per fragment, and the last day equals the first."""
    servicer, home = _relay(tmp_path, monkeypatch, relay_mirror_evict=True)
    try:
        frags = list(range(16))
        prev = {f: "genesis" for f in frags}
        samples = []
        for v in range(1, 481):
            for f in frags:
                rec, blob = _record(f, v, prev_digest=prev[f], blob=os.urandom(4096), contributors=_row(f, v))
                assert home.install_mirror_record(RUN, rec, blob)["accepted"]
                _absolute(home, f, rec)
                prev[f] = rec.digest
            if v % 96 == 0:                       # once a simulated day
                samples.append(_on_disk(servicer))
        bound = len(frags) * (KEEP + 1) * 4096
        assert all(s <= bound for s in samples), (samples, bound)
        assert samples[-1] == samples[0], samples
    finally:
        servicer.shutdown()


def test_default_many_versions_grow_without_bound(tmp_path, monkeypatch):
    servicer, home = _relay(tmp_path, monkeypatch)
    try:
        sizes = _mirror_versions(servicer, home, 200, sample_every=50)
        assert [s // BLOB for s in sizes] == [50, 100, 150, 200], sizes
    finally:
        servicer.shutdown()


def _run(**lth):
    return {"trunk_authority": "legacy_home",
            "legacy_trunk_home": {"v": 1, "run_id": "r-real9", "relays": ["127.0.0.1:10001"], **lth}}


def test_the_key_is_a_yes_or_no_and_proof_only():
    from mesh.control import production_policy as PP
    assert "relay_mirror_evict" in TA._OPTIONAL_CONFIG_KEYS
    from mesh.wire.status import DynError
    from ops.launch.fine3 import launch_common as LC
    TA.validate(_run())
    TA.validate(_run(relay_mirror_evict=True))
    for bad in ("yes", 1):
        with pytest.raises(DynError):
            TA.validate(_run(relay_mirror_evict=bad))
    # the launch tool seals it with --trunk-home-flag and refuses a value
    assert LC._parse_trunk_home_flag("relay_mirror_evict") == {"relay_mirror_evict": True}
    with pytest.raises(SystemExit, match="REFUSED_TRUNK_TRANSPORT_FLAG"):
        LC._parse_trunk_home_flag("relay_mirror_evict=3")
    assert "relay_mirror_evict" not in LC._PROOF_ONLY_TRANSPORT_FLAG_KEYS  # ALLOWED since the ruling on an internal lane
    # ... and the launch tool carries it from the template into the sealed map (a CPU kit run of this task
    # sealed the flag and found the run object without the key: the copy was missing)
    assert LC._apply_sealed_trunk_scale_policy({}, {"relay_mirror_evict": True}, explicit_trunk_homes=None, n_homes=3) == {"relay_mirror_evict": True}
    assert LC._apply_sealed_trunk_scale_policy({}, {}, explicit_trunk_homes=None, n_homes=3) == {}
    assert PP.classify_key("legacy_trunk_home.relay_mirror_evict").policy_class is PP.PolicyClass.ALLOWED
    # no environment variable is derived from it for any process
    assert TA.sealed_relay_storage_env({"relay_mirror_evict": True}) == {}
    assert TA.sealed_scale_env(_run(relay_mirror_evict=True)) == TA.sealed_scale_env(_run())
