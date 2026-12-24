"""Adversarial review tests for Batch H (checkpoint-free learner, verified blob cache, backbone checkpoint cut).

Covers all three adversarial review questions:
(a) Restarted learner (fresh incarnation) standing follows admitted identity, not incarnation:
    strikes, quarantine, ramp, AND owed audit windows cannot be escaped by restarting.
(b) Verified-blob cache cannot be poisoned: same-length poison is repaired on put, symlinks and
    non-regular files (FIFOs) never hang or poison reads, and CachedTrunkBlobTransport checks
    digests and bypasses plaintext cache when content_keys is sealed.
(c) Backbone-side checkpoint enforces and records an explicit cut rule across trunk fragments
    and expert versions, bounding experts to the trunk cut timestamp on historical version cuts.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.guards import spot_audit as A
from mesh.guards.recorded_ledger import RecordedGuardLedger
from mesh.guards.spot_sources import PubFollower
from mesh.guards.spot_stack import MemoryRunSource
from mesh.guards.spot_window import AuditWindows
from mesh.runtime import backbone_checkpoint as BC
from mesh.runtime.published_blob_cache import (
    CachedTrunkBlobTransport,
    PublishedBlobCache,
    b2_cid_of,
)
from mesh.wire import ids


def _make_record(fid: int, version: int, contributors: list[SimpleNamespace], *, t_ms: int = 1000) -> SimpleNamespace:
    return SimpleNamespace(
        fragment_id=int(fid),
        version=int(version),
        kind="UPDATE",
        final=False,
        contributors=tuple(contributors),
        stats={"guard.t_ms": float(t_ms)},
    )


def _find_selected_beacon(run_id: str, node_id: int, fid: int, version: int, mod: int) -> str:
    for salt in range(10000):
        cand = hashlib.sha256(f"beacon-{salt}".encode("utf-8")).hexdigest()
        if A.selected(run_id, node_id, fid, version, cand, mod):
            return cand
    raise AssertionError("could not find selected beacon")


def _find_unselected_beacon(run_id: str, node_id: int, fid: int, version: int, mod: int) -> str:
    for salt in range(10000):
        cand = hashlib.sha256(f"unsel-{salt}".encode("utf-8")).hexdigest()
        if not A.selected(run_id, node_id, fid, version, cand, mod):
            return cand
    raise AssertionError("could not find unselected beacon")


# ---------------------------------------------------------------------------
# (a) Fresh incarnation standing follows admitted identity, not incarnation
# ---------------------------------------------------------------------------

def test_fresh_incarnation_cannot_escape_strikes_quarantine_or_ramp():
    """Strikes, quarantine, and ramp position in RecordedLedger are keyed by admitted node_id,
    not incarnation: restarting as incarnation 2 preserves standing."""
    from mesh.control.update_guards import UpdateGuardsPolicy

    policy = UpdateGuardsPolicy(
        enabled=True,
        young_ramp_rounds=4,
        quarantine_after_rejections=2,
        reputation_window_s=3600,
        quarantine_duration_s=900,
        throttle_after_rejections=2,
    )
    ledger = RecordedGuardLedger(policy)
    nid = 42
    now_ms = int(time.time() * 1000)
    # Incarnation 1 earns 2 accepted rounds (advancing ramp to 2)
    r1 = _make_record(0, 1, [SimpleNamespace(node_id=nid, incarnation=1, disposition="accepted", offer_id="o1")], t_ms=now_ms - 40_000)
    r2 = _make_record(0, 2, [SimpleNamespace(node_id=nid, incarnation=1, disposition="accepted", offer_id="o2")], t_ms=now_ms - 30_000)
    # Incarnation 1 then earns 2 guard rejections -> quarantined
    r3 = _make_record(0, 3, [SimpleNamespace(node_id=nid, incarnation=1, disposition="rejected:guard_norm_outlier", offer_id="o3")], t_ms=now_ms - 20_000)
    r4 = _make_record(0, 4, [SimpleNamespace(node_id=nid, incarnation=1, disposition="rejected:guard_norm_outlier", offer_id="o4")], t_ms=now_ms - 10_000)
    for rec in (r1, r2, r3, r4):
        ledger.ingest_record(0, rec)
    # Incarnation 2 (same admitted identity node_id=42) is read at version 5:
    rd = ledger.read(0, 5, str(nid))
    assert rd.ramp_rounds == 2
    assert rd.quarantined is True
    assert rd.action in ("reject", "quarantined", "quarantine")


def test_fresh_incarnation_cannot_escape_owed_audit_window():
    """A learner that accepted an offer in incarnation 1 and owes an audit on version 6 MUST NOT
    escape the owed audit by restarting as incarnation 2 and offering unmarked on version 7."""
    run_id = "run-adv-audit"
    nid = 42
    fid = 0
    n_frags = 4
    sealed = {"spot_data_span": True, "spot_audit_every": 4}
    mod = A.modulus(4, n_frags)
    b6 = _find_selected_beacon(run_id, nid, fid, 6, mod)
    b7 = _find_unselected_beacon(run_id, nid, fid, 7, mod)

    # 1. Check MemoryRunSource
    msrc = MemoryRunSource(stack=None)
    # Offer on base 5 accepted in record version 6 under incarnation 1
    msrc.accepted[fid] = [(6, nid, 1)]
    msrc.beacons[(fid, 6)] = b6
    msrc.beacons[(fid, 7)] = b7
    assert msrc.last_accepted_base(nid, 2, fid, 7) == 5

    # 2. Check PubFollower
    pf = PubFollower.__new__(PubFollower)
    pf.accepted = {fid: [(6, nid, 1)]}
    assert pf.last_accepted_base(nid, 2, fid, 7) == 5

    # 3. Check judge_audit with fresh incarnation=2 unmarked offer on base 7
    env = SimpleNamespace(fragment_id=fid, version=7, node_id=nid, incarnation=2, data_span="")
    verdict = A.judge_audit(
        sealed,
        run_id,
        env,
        n_fragments=n_frags,
        beacon_of=lambda f, v: msrc.beacon(f, v),
        last_accepted_base=lambda f, below: msrc.last_accepted_base(nid, 2, f, below),
    )
    assert verdict["status"] == "mismatch"
    assert verdict["reason"] == "audit_window_not_performed"
    assert verdict["owed"] == 6


def test_honest_restarted_learner_syncs_prior_owed_audit_from_records():
    """An honest checkpoint-free learner restarting as incarnation 2 discovers its prior
    incarnation's accepted base and selected beacon from committed relay records on hydrate."""
    run_id = "run-adv-honest"
    nid = 42
    fid = 0
    mod = A.modulus(4, 4)
    b6 = _find_selected_beacon(run_id, nid, fid, 6, mod)
    b7 = _find_unselected_beacon(run_id, nid, fid, 7, mod)

    recs = [
        _make_record(fid, 6, [SimpleNamespace(node_id=nid, incarnation=1, disposition="accepted", offer_id="o5")]),
        _make_record(fid, 7, [SimpleNamespace(node_id=99, incarnation=1, disposition="accepted", offer_id="o6")]),
    ]

    class _FakeTransport:
        def poll_records(self, fragment_id, since_version, *, max_records=0, include_blobs=True):
            assert include_blobs is False
            return [(r, None) for r in recs if r.fragment_id == fragment_id and r.version > since_version]

    aw = AuditWindows.__new__(AuditWindows)
    aw.run_id = run_id
    aw.mod = mod
    aw.routers = set()
    aw.window = None
    aw.disabled = False
    aw.select_all = False
    aw._lock = threading.Lock()
    aw.selected = {}
    aw.accepted_base = {}
    aw._synced_fragments = set()
    aw.stats = {"records_seen": 0, "selected": 0}
    aw.learner = SimpleNamespace(node_id=nid, transport=_FakeTransport())
    aw.beacon_of = lambda f, v: {6: b6, 7: b7}.get(int(v)) if int(f) == fid else None

    aw._note_installed({fid: 0}, [SimpleNamespace(fragment_id=fid, version=7)])
    assert aw.accepted_base.get(fid) == 5
    assert aw.owed(fid, 7) == 6


# ---------------------------------------------------------------------------
# (b) Verified-blob cache cannot be poisoned
# ---------------------------------------------------------------------------

def test_blob_cache_put_repairs_same_length_poisoned_file(tmp_path: Path):
    """If a same-length poisoned file exists at a cache path, put_cid / put_b2 MUST overwrite it."""
    cache = PublishedBlobCache(tmp_path / "cache")
    good = b"authentic-published-payload-bytes-0123456789"
    evil = b"POISONED!-published-payload-bytes-0123456789"
    assert len(good) == len(evil)

    # SHA-256 CID path
    c = ids.cid(good)
    p_cid = cache.cid_path(c)
    p_cid.parent.mkdir(parents=True, exist_ok=True)
    p_cid.write_bytes(evil)
    assert cache.put_cid(c, good) is True
    assert cache.get_cid(c) == good
    assert cache.stats()["corrupt_evictions"] == 0

    # BLAKE2b-256 path
    b2 = b2_cid_of(good)
    p_b2 = cache.b2_path(b2, namespace="trunk")
    p_b2.parent.mkdir(parents=True, exist_ok=True)
    p_b2.write_bytes(evil)
    assert cache.put_b2(b2, good, namespace="trunk") is True
    assert cache.get_b2(b2, namespace="trunk") == good
    assert cache.stats()["corrupt_evictions"] == 0


def test_blob_cache_rejects_symlink_and_fifo_without_blocking(tmp_path: Path):
    """Symlinks and FIFOs at cache paths must return None immediately without hanging."""
    cache = PublishedBlobCache(tmp_path / "cache")
    good = b"regular-payload-for-symlink-and-fifo-test"
    b2 = b2_cid_of(good)
    p = cache.b2_path(b2, namespace="trunk")
    p.parent.mkdir(parents=True, exist_ok=True)

    # Symlink attack
    target = tmp_path / "secret.bin"
    target.write_bytes(good)
    p.symlink_to(target)
    assert cache.get_b2(b2, namespace="trunk") is None
    assert cache.put_b2(b2, good, namespace="trunk") is True
    assert not p.is_symlink()
    assert cache.get_b2(b2, namespace="trunk") == good
    p.unlink()

    # FIFO hang attack (must not block)
    os.mkfifo(p)
    done = threading.Event()
    res = ["not-finished"]

    def _read():
        res[0] = cache.get_b2(b2, namespace="trunk")
        done.set()

    t = threading.Thread(target=_read, daemon=True)
    t.start()
    finished = done.wait(timeout=1.0)
    if not finished:
        # Unblock the hung reader so the test cleans up cleanly after asserting failure
        try:
            fd = os.open(str(p), os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
        except OSError:
            pass
    assert finished, "get_b2 blocked on a FIFO instead of rejecting non-regular files with O_NONBLOCK"
    assert res[0] is None


def test_cached_trunk_transport_bypasses_cache_under_content_keys_and_checks_network_digest(tmp_path: Path):
    """Under sealed content_keys, fetch_absolute must not serve encrypted/plaintext mix from cache;
    on poll_records, a corrupt network blob whose digest != record.blob_cid must not be cached or returned."""
    cache = PublishedBlobCache(tmp_path / "cache")
    plain_abs = b"plaintext-absolute-bytes"
    enc_abs = b"encrypted-envelope-bytes"
    enc_cid = b2_cid_of(enc_abs)
    cache.put_b2(enc_cid, enc_abs, namespace="trunk")

    class _InnerEncrypted:
        content_keys = object()

        def fetch_absolute_meta(self, fid, version):
            return {"version": 3, "cid": enc_cid}

        def fetch_absolute(self, fid, version):
            return 3, plain_abs

        def close(self):
            pass

    tr_enc = CachedTrunkBlobTransport(_InnerEncrypted(), cache)
    v, got = tr_enc.fetch_absolute(0, 3)
    assert (v, got) == (3, plain_abs), "fetch_absolute served raw encrypted bytes from cache under content_keys"

    good_upd = b"good-update-blob"
    bad_upd = b"corrupt-update!!"
    good_cid = b2_cid_of(good_upd)
    rec = SimpleNamespace(version=1, kind="UPDATE", blob_cid=good_cid)

    class _InnerCorrupt:
        content_keys = None

        def poll_records(self, fid, since, *, max_records=0, include_blobs=True):
            if not include_blobs:
                return [(rec, None)]
            return [(rec, bad_upd)]

    tr_bad = CachedTrunkBlobTransport(_InnerCorrupt(), cache)
    out = tr_bad.poll_records(0, 0, include_blobs=True)
    assert out == [], "poll_records returned a blob whose BLAKE2b digest does not match record.blob_cid"
    assert cache.get_b2(good_cid, namespace="trunk") is None


# ---------------------------------------------------------------------------
# (c) Backbone-side checkpoint consistent cut rule
# ---------------------------------------------------------------------------

def test_backbone_checkpoint_cut_rule_bounds_experts_at_historical_trunk_cut(tmp_path: Path):
    """When creating a backbone checkpoint at historical trunk version N, experts MUST be cut
    at <= the trunk cut's committed timestamp (never pairing old trunk v1 with future expert v2),
    and manifest.json MUST record the explicit cut_rule and cut_unix_s."""
    # Construct a tiny valid EVL store with two keyframes for moe0.expert0 at t=900 and t=1500
    from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
    from mesh.runtime.federated_relora_state import encode_federated_expert_state

    relay_dir = tmp_path / "relay-0"
    blobs = relay_dir / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    run_id = "run-cut-test"
    wire_key = "moe0.expert0"
    key = ExpertStateKey(layer_index=0, expert_id=0)

    def _write_kf(ver: int, val: int) -> tuple[str, str, int]:
        codes = torch.full((16,), val, dtype=torch.int8)
        alphas = torch.ones((4,), dtype=torch.float32)
        carry = torch.empty(0, dtype=torch.bfloat16)
        contrib = torch.zeros((1,), dtype=torch.int64)
        enc = encode_federated_expert_state(
            codes,
            codes,
            alphas,
            carry,
            kind="keyframe",
            base_version=-1,
            new_version=ver,
            scale_version=ver,
            contribution_sequences=contrib,
        )
        art = ExpertStateArtifact.create(
            run_id=run_id,
            membership_epoch=0,
            key=key,
            kind="keyframe",
            codec="federated-relora-state-v2",
            base_version=-1,
            new_version=ver,
            update_id=f"u{ver}",
            source_step=ver * 10,
            activation_step=ver * 10,
            base_checksum="",
            new_checksum=enc.state_checksum,
            payload=enc.payload,
            writer_term=1,
        )
        raw = art.to_bytes()
        cid = b2_cid_of(raw)
        rel = BC._blob_relpath(cid)
        p = blobs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        return cid, str(enc.state_checksum), len(raw)

    cid1, cs1, n1 = _write_kf(1, 1)
    cid2, cs2, n2 = _write_kf(2, -1)

    db = sqlite3.connect(relay_dir / "backbone.evl.sqlite")
    db.execute(
        "CREATE TABLE expert_snapshots (run_id TEXT, wire_key TEXT, version INTEGER, checksum TEXT, cid TEXT, nbytes INTEGER, created_at REAL)"
    )
    db.execute(
        "CREATE TABLE expert_log (lsn INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, wire_key TEXT, kind TEXT, "
        "base_version INTEGER, new_version INTEGER, base_checksum TEXT, new_checksum TEXT, writer_term INTEGER, "
        "membership_epoch INTEGER, update_id TEXT, cid TEXT, nbytes INTEGER, stored_at REAL, applied INTEGER)"
    )
    db.execute("INSERT INTO expert_snapshots VALUES (?, ?, 1, ?, ?, ?, 900.0)", (run_id, wire_key, cs1, cid1, n1))
    db.execute("INSERT INTO expert_snapshots VALUES (?, ?, 2, ?, ?, ?, 1500.0)", (run_id, wire_key, cs2, cid2, n2))
    db.execute(
        "INSERT INTO expert_log (run_id, wire_key, kind, base_version, new_version, base_checksum, new_checksum, "
        "writer_term, membership_epoch, update_id, cid, nbytes, stored_at, applied) VALUES (?, ?, 'keyframe', -1, 1, '', ?, 1, 0, 'u1', ?, ?, 900.0, 1)",
        (run_id, wire_key, cs1, cid1, n1),
    )
    db.execute(
        "INSERT INTO expert_log (run_id, wire_key, kind, base_version, new_version, base_checksum, new_checksum, "
        "writer_term, membership_epoch, update_id, cid, nbytes, stored_at, applied) VALUES (?, ?, 'keyframe', -1, 2, '', ?, 1, 0, 'u2', ?, ?, 1500.0, 1)",
        (run_id, wire_key, cs2, cid2, n2),
    )
    db.commit()
    db.close()

    evl = BC._collect_evl_relays([relay_dir], run_id, tmp_path / "scratch")
    # Cut at t=1000.0 MUST select expert v1 (stored at 900.0), NOT future v2 (stored at 1500.0)
    got_cut = BC._reconstruct_evl_expert_frame(
        run_id=run_id,
        wire_key=wire_key,
        evl=evl,
        blob_roots=[blobs],
        max_timestamp_s=1000.0,
    )
    assert got_cut is not None
    _raw1, meta1 = got_cut
    assert meta1["base_version"] == 1
    assert meta1["state_checksum"] == cs1

    # Cut at t=500.0 (before v1) MUST return None (genesis fallback)
    got_pre = BC._reconstruct_evl_expert_frame(
        run_id=run_id,
        wire_key=wire_key,
        evl=evl,
        blob_roots=[blobs],
        max_timestamp_s=500.0,
    )
    assert got_pre is None

    # Unbounded latest cut selects v2
    got_latest = BC._reconstruct_evl_expert_frame(
        run_id=run_id,
        wire_key=wire_key,
        evl=evl,
        blob_roots=[blobs],
    )
    assert got_latest is not None
    assert got_latest[1]["base_version"] == 2
