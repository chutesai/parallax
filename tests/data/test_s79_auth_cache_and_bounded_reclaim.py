"""Failing-first tests for Commit 2A: watch-invalidated two-tier proof cache & bounded reclaim.

Verifies:
1. Repeated verification of a valid two-tier learner_proof hits DataAuthority's
   watch-invalidated cache (1 call to learner_verifier.verify, 0 extra etcd reads).
2. Instant revocation, fencing, session-pointer supersession, or proof expiry
   immediately invalidates the cached proof (fail-closed).
3. Unhealthy watch stream falls back to full learner_verifier.verify (fail-closed).
4. Kill switch MESH_GRANT_AUTH_CACHE=0 disables the cache cleanly.
5. reclaim_departed_learners(max_per_tick=...) uses watch-cached state when healthy
   (0 session/revoke/fence/vouch range_prefix scans) and bounds reclaims per tick.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import threading
import time
from types import SimpleNamespace

import pytest

from mesh.control import learner_tier as LT
from mesh.data import grants as G
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D


class _FakeWatchCache:
    def __init__(self, *, healthy: bool = True):
        self._lock = threading.Lock()
        self._healthy = healthy
        self._revoked: dict[str, int] = {}
        self._fenced: set[tuple[str, int]] = set()
        self._sessions: dict[str, dict] = {}
        self._vouches: dict[bytes, tuple[bytes, int, int]] = {}
        self._revision = 10

    def ensure_fresh(self):
        """The real watch cache bounds its own age here (review H9); this stand-in is always fresh."""

    def _all_watches_healthy(self) -> bool:
        return self._healthy

    def is_revoked(self, pid: str, inc: int) -> bool:
        m = self._revoked.get(pid)
        return m is not None and inc >= m

    def is_fenced(self, pid: str, inc: int) -> bool:
        return (pid, inc) in self._fenced

    def get_session_pointer(self, pid: str):
        return self._sessions.get(pid)

    def get_vouch(self, relay_peer_id: bytes):
        return self._vouches.get(relay_peer_id)


def _make_fake_proof(pid: str, inc: int, relay_peer: bytes, *, epoch: int = 1, exp_ms: int = 9_999_999_999_000):
    nonce = b"\x11" * 16
    token = b"\x22" * 16
    leaf = {
        "participant_id": pid,
        "incarnation": inc,
        "relay_peer_id": relay_peer,
        "session_epoch": epoch,
        "session_nonce": nonce,
        "session_token": token,
        "session_expires_ms": exp_ms,
        "node_pubkey": b"\x33" * 32,
        "admission_record_digest": b"\x44" * 32,
    }
    vouch_body = {
        "v": 1,
        "relay_peer_id": relay_peer,
        "relay_lease_id": "12345",
        "vouch_seq": 1,
        "expires_unix_ms": exp_ms,
        "session_set_root": b"\x55" * 32,
    }
    vouch_bytes = cbor.encode({"body": cbor.encode(vouch_body), "sig": b"\x00" * 64})
    proof_bytes = cbor.encode({
        "v": 1,
        "leaf": leaf,
        "vouch_bytes": vouch_bytes,
        "merkle_path": [],
    })
    return proof_bytes, leaf, vouch_bytes


def test_two_tier_auth_cache_hits_and_fail_closes_on_revoke_supersede_expiry(monkeypatch):
    monkeypatch.delenv("MESH_GRANT_AUTH_CACHE", raising=False)
    pid = "a" * 64
    inc = 1
    relay_peer = b"\xaa" * 16
    now_box = [1_700_000_000_000]
    exp_ms = now_box[0] + 60_000
    proof_bytes, leaf, vouch_bytes = _make_fake_proof(pid, inc, relay_peer, epoch=1, exp_ms=exp_ms)

    cache = _FakeWatchCache(healthy=True)
    cache._sessions[pid] = {
        "incarnation": inc,
        "relay_peer_id": relay_peer,
        "session_epoch": 1,
        "session_nonce": leaf["session_nonce"],
        "session_token": leaf["session_token"],
        "opened_unix_ms": now_box[0],
        "relay_lease_id": 12345,
    }
    cache._vouches[relay_peer] = (vouch_bytes, 12345, 1)

    verify_calls = [0]

    class _FakeVerifier:
        _cache_started = True
        _cache = cache

        def active_relays(self):
            # the real verifier names the run's relays: a cached proof is trusted only while its
            # vouching relay is still one of them (review H9)
            return {relay_peer: b""}

        def verify(self, pb, *, participant_id, incarnation, now_ms=None, local_fence_check=None):
            verify_calls[0] += 1
            return LT.VerifiedLearnerSession(
                participant_id=participant_id,
                incarnation=incarnation,
                node_pubkey=leaf["node_pubkey"],
                relay_peer_id=relay_peer,
                vouch_seq=1,
                session_expires_ms=exp_ms,
                capacity_class="spark-gb10-128",
                admitted_at_ms=now_box[0] - 5000,
                session_epoch=1,
                session_token=leaf["session_token"],
            )

    auth = object.__new__(G.DataAuthority)
    auth.ro = {"learner_tier": LT.default_policy(enabled=True)}
    auth.learner_verifier = _FakeVerifier()
    auth.clock = lambda: now_box[0]
    auth._cache_lock = threading.RLock()

    assert hasattr(auth, "pre_verify_learner_proof"), "DataAuthority must expose pre_verify_learner_proof"

    # First call populates cache (1 verify call)
    v1 = auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert verify_calls[0] == 1
    assert v1.participant_id == pid

    # Repeated calls hit the watch-invalidated cache (0 additional verify calls!)
    for _ in range(5):
        v2 = auth.pre_verify_learner_proof(pid, inc, proof_bytes)
        assert v2.session_epoch == 1
    assert verify_calls[0] == 1

    # Immediate revocation via watch cache -> raises D.REVOKED without stale acceptance
    cache._revoked[pid] = 1
    with pytest.raises(DynError) as ei:
        auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert ei.value.status == D.REVOKED
    cache._revoked.pop(pid)

    # Immediate fence via watch cache -> raises D.REFUSED_AUTH
    cache._fenced.add((pid, inc))
    with pytest.raises(DynError) as ei:
        auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert ei.value.status == D.REFUSED_AUTH
    cache._fenced.clear()

    # Immediate session supersession via watch cache -> raises D.REFUSED_TERM
    cache._sessions[pid] = dict(cache._sessions[pid], session_epoch=2)
    with pytest.raises(DynError) as ei:
        auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert ei.value.status == D.REFUSED_TERM
    cache._sessions[pid] = dict(cache._sessions[pid], session_epoch=1)

    # Unhealthy watch stream -> fails closed by falling back to full verify()
    cache._healthy = False
    auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert verify_calls[0] == 2
    cache._healthy = True

    # Re-populate cache while healthy, then test expiry & kill switch
    auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert verify_calls[0] == 3
    auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert verify_calls[0] == 3  # cache hit

    # Sealed grant_runtime.auth_cache=False disables cache (env var MESH_GRANT_AUTH_CACHE is ignored).
    monkeypatch.setenv("MESH_GRANT_AUTH_CACHE", "0")
    auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert verify_calls[0] == 3  # env ignored
    auth.ro = {**auth.ro, "canon_corpus": {"grant_runtime": {"auth_cache": False}}}
    auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert verify_calls[0] == 4
    auth.ro = {k: v for k, v in auth.ro.items() if k != "canon_corpus"}
    monkeypatch.delenv("MESH_GRANT_AUTH_CACHE", raising=False)

    # Proof expiry -> raises D.REFUSED_AUTH immediately from cache
    now_box[0] = exp_ms + 1
    with pytest.raises(DynError) as ei:
        auth.pre_verify_learner_proof(pid, inc, proof_bytes)
    assert ei.value.status == D.REFUSED_AUTH


def test_reclaim_departed_learners_uses_watch_cache_and_bounds_per_tick():
    now_ms = 1_700_000_000_000
    cache = _FakeWatchCache(healthy=True)
    # 10 learners with active ranges, all 10 revoked in watch cache
    subjects = {(f"{i:064x}", 1): {f"{i:032x}"} for i in range(10)}
    for pid, inc in subjects:
        cache._revoked[pid] = 1

    range_prefix_calls: list[str] = []

    class _FakeStore:
        def range_prefix(self, prefix, **kwargs):
            range_prefix_calls.append(prefix)
            return ([], 10)

    class _FakeAdm:
        store = _FakeStore()
        ro = {"learner_tier": LT.default_policy(enabled=True)}

        def session_prefix(self): return "/p/sess/"
        def revoke_prefix(self): return "/p/rev/"
        def fence_prefix(self): return "/p/fence/"
        def departed_prefix(self): return "/p/dep/"
        def vouch_prefix(self): return "/p/vouch/"

    class _FakeVerifier:
        _cache_started = True
        _cache = cache
        admission_store = _FakeAdm()

    reclaimed_calls: list[tuple[str, int]] = []

    auth = object.__new__(G.DataAuthority)
    auth.ro = {"learner_tier": LT.default_policy(enabled=True)}
    auth.learner_verifier = _FakeVerifier()
    auth.clock = lambda: now_ms
    auth._learner_ranges_seeded = True
    auth._learner_ranges_by_subject = dict(subjects)
    auth._relay_lease_first_seen_ms = {}
    auth._cache_lock = threading.RLock()

    def _fake_reclaim(pid, inc, *, reason="", session_epoch=None):
        reclaimed_calls.append((pid, inc))
        auth._learner_ranges_by_subject.pop((pid, inc), None)
        return SimpleNamespace(ok=True)

    auth.reclaim_departed_learner = _fake_reclaim

    # Bound to max_per_tick=3 -> reclaims exactly 3 per tick, and scans ONLY departed/ (not 5 prefixes!)
    got1 = auth.reclaim_departed_learners(max_per_tick=3)
    assert len(got1) == 3
    assert len(reclaimed_calls) == 3
    assert not any(p in ("/p/sess/", "/p/rev/", "/p/fence/", "/p/vouch/") for p in range_prefix_calls), (
        f"watch-cached reclaim should not scan session/revoke/fence/vouch prefixes: {range_prefix_calls}"
    )

    # Subsequent ticks drain the remaining 7 without starving anyone
    got2 = auth.reclaim_departed_learners(max_per_tick=4)
    got3 = auth.reclaim_departed_learners(max_per_tick=4)
    assert len(got2) == 4
    assert len(got3) == 3
    assert len(auth._learner_ranges_by_subject) == 0
