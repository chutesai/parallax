"""A mirroring relay's release of old blobs (sealed `legacy_trunk_home.relay_mirror_evict`) must never go
past the newest absolute the relay holds: a joiner builds the head from an absolute and EVERY blob after
it. With `keep_blobs` below the absolute cadence (the hardware lane's kit run: 3 and 8), or with the home's
absolutes not reaching the mirrors, every mirror released blobs that no absolute covered yet: the join
could not complete until the next absolute, and never once the fragment was sealed.

The relay is real (the servicer, its record store and blob store on disk, its TrunkHome built from the
sealed run object); the home relay's two legs (a version, an absolute) arrive as they do on the wire.
"""
from __future__ import annotations

import hashlib
import os

from mesh.runtime.backbone.store import BackboneStore
from tests.runtime.test_mirror_blob_retention import RUN, _relay, _row
from tests.runtime.test_trunk_syncer_s3 import _record

KEEP = 4          # the fixture's sealed relay_keep_blobs
EVERY = 8         # the home's absolute cadence in these scenes: above KEEP, as in the kit run


def _publish(home, upto: int, *, start: int = 1, prev: str = "genesis", absolutes=(), final_at: int | None = None) -> str:
    for v in range(start, upto + 1):
        rec, blob = _record(0, v, prev_digest=prev, blob=os.urandom(2048), contributors=_row(0, v))
        assert home.install_mirror_record(RUN, rec, blob)["accepted"]
        prev = rec.digest
        if v in absolutes:
            ack = home.put_absolute(RUN, 0, v, rec.digest, os.urandom(4096), term=int(rec.term), from_peer=True)
            assert ack["accepted"], ack
    return prev


def _joinable(servicer, home) -> tuple[int, list[int]]:
    """What a joiner reads: the newest absolute the relay serves and the versions after it; returns the
    absolute's version and the versions whose blob the relay no longer holds."""
    store = servicer.store
    head = store.trunk_head(RUN, 0)["version"] if hasattr(store, "trunk_head") else None
    row = store.trunk_absolute_newest(RUN, 0)
    base = int(row["version"]) if row else 0
    items, head_v = home.records_since(RUN, 0, base, limit=1000, include_blobs=True)
    missing = [int(it["version"]) for it in items if str(it["blob_cid"] or "") and it["blob"] is None]
    assert [int(it["version"]) for it in items] == list(range(base + 1, base + 1 + len(items)))
    del head, head_v
    return base, missing


def test_no_absolute_yet_nothing_a_joiner_needs_is_released(tmp_path, monkeypatch):
    servicer, home = _relay(tmp_path, monkeypatch, relay_mirror_evict=True)
    try:
        _publish(home, 7)                               # head 7, keep 4: versions 1 to 3 were released
        base, missing = _joinable(servicer, home)
        assert base == 0 and missing == [], (base, missing)
    finally:
        servicer.shutdown()


def test_the_home_s_absolutes_withheld_the_mirror_holds_every_blob_after_its_newest(tmp_path, monkeypatch):
    """Case 2 of the review: records up to 20 arrive, the absolute of version 8 arrives, the one of 16 does not."""
    servicer, home = _relay(tmp_path, monkeypatch, relay_mirror_evict=True)
    try:
        _publish(home, 20, absolutes=(EVERY,))
        base, missing = _joinable(servicer, home)
        assert base == 8 and missing == [], (base, missing)
        store = servicer.store
        # and what the absolute covers IS released: the key still bounds the store
        assert [v for v in range(1, 9) if store.trunk_version_row(RUN, 0, v)["blob_retained"]] == []
    finally:
        servicer.shutdown()


def test_with_absolutes_arriving_the_store_stays_bounded(tmp_path, monkeypatch):
    servicer, home = _relay(tmp_path, monkeypatch, relay_mirror_evict=True)
    try:
        held = []
        prev = "genesis"
        for upto in range(8, 97, 8):
            prev = _publish(home, upto, start=upto - 7, prev=prev, absolutes=(upto,))
            # one more version after the absolute lets the release run
            store = servicer.store
            held.append(sum(1 for v in range(1, upto + 1) if store.trunk_version_row(RUN, 0, v)["blob_retained"]))
            base, missing = _joinable(servicer, home)
            assert missing == [], (upto, base, missing)
        assert max(held) <= EVERY + KEEP, held          # never more than one cadence plus keep
    finally:
        servicer.shutdown()


def test_a_sealed_fragment_can_still_be_joined(tmp_path, monkeypatch):
    """Case 1 of the review, on the store alone as the reviewer wrote it, through the mirror's release: an
    absolute at 0, versions 1 to 6, the fragment sealed at 6, keep 3."""
    store = BackboneStore(str(tmp_path / "relay.db"))
    try:
        run_id = "r" * 32
        store.trunk_absolute_put(run_id, 0, version=0, digest="d0", cid=store.blobs.put(b"\x00" * 32), term=1, nbytes=32, now=1.0)
        prev = "d0"
        for v in range(1, 7):
            blob = f"delta-v{v}".encode()
            cid = store.blobs.put(blob)
            assert store.trunk_version_install(
                run_id, 0, v, term=1, kind="UPDATE", digest=f"d{v}", prev_digest=prev, blob_cid=cid, blob_bytes=len(blob),
                record_json=f'{{"version":{v},"digest":"d{v}","prev_digest":"{prev}","kind":"UPDATE","blob_cid":"{cid}"}}',
                record_hash=hashlib.sha256(f"d{v}".encode()).hexdigest(), now=float(v), seal=(v == 6)) == "installed"
            prev = f"d{v}"
        assert store.trunk_version_evict_blobs(run_id, 0, keep=3, not_past_absolute=True) == 0
        assert all(r["blob_retained"] for r in store.trunk_versions_since(run_id, 0, 0, limit=10))
        # the home relay's own release (not a mirror's) is the base commit's and is not changed here
        assert store.trunk_version_evict_blobs(run_id, 0, keep=3) == 3
    finally:
        store.close()


# ---------------------------------------------------------------------------------------------------
# the HOME relay's own release, with the same sealed key (a real home relay, a real syncer transport)
# ---------------------------------------------------------------------------------------------------
from tests.runtime.test_trunk_syncer_s3 import RUN as S3_RUN, _publish_chain, solo  # noqa: E402,F401


def _home_blobs(store, upto):
    return [v for v in range(1, upto + 1) if store.trunk_version_row(S3_RUN, 0, v)["blob_retained"]]


def test_sealed_the_home_relay_too_releases_nothing_above_its_newest_absolute(solo):  # noqa: F811
    home = solo.home("a")
    home.keep_blobs = 3
    home.mirror_evict = True                      # what the relay sets from sealed relay_mirror_evict
    store = solo.servicers["a"].store
    learner, syncer = solo.learner("a", node_id=0), solo.syncer("a", holder_id=7)
    term = syncer.lease([0])
    chain, prev = _publish_chain(syncer, learner, 0, range(1, 8), term=term)
    assert _home_blobs(store, 7) == [1, 2, 3, 4, 5, 6, 7]                 # no absolute yet: a joiner needs them all
    assert syncer.put_absolute(0, 4, chain[4][0].digest, b"\x01" * 64, term=term)["accepted"]
    _publish_chain(syncer, learner, 0, [8], prev=prev, term=term, start_version=8)
    assert _home_blobs(store, 8) == [5, 6, 7, 8]                          # up to the absolute, not up to head - keep


def test_not_sealed_the_home_relay_releases_by_keep_blobs_alone_as_before(solo):  # noqa: F811
    home = solo.home("a")
    home.keep_blobs = 3
    store = solo.servicers["a"].store
    learner, syncer = solo.learner("a", node_id=0), solo.syncer("a", holder_id=7)
    term = syncer.lease([0])
    _publish_chain(syncer, learner, 0, range(1, 8), term=term)
    assert _home_blobs(store, 7) == [5, 6, 7]
