"""Failing-first tests for Item 2: checkpoint-free learner, verified published blob cache,
grant-citation hold on fresh incarnation, and 'checkpoint-free' health reporting.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.control import production_policy as PP
from mesh.control import trunk_authority as TA
from mesh.guards.grant_citation import GrantCitationLedger
from mesh.runtime.trunk_syncer.dist import cid_of_bytes
from mesh.runtime.trunk_syncer.learner import FragmentLayout, LearnerConfig, TensorFragmentView, TrunkLearner
from mesh.runtime.trunk_syncer.wire import VersionRecord
from mesh.wire import ids


def _minimal_lth(**extra) -> dict:
    from mesh.runtime.legacy_expert_profile import signed_expert_lane_config
    base = {
        "v": 1,
        "run_id": "run-checkpoint-free-test",
        "relays": ["127.0.0.1:9500"],
        "auth_mode": "fleet_ed25519",
        "home_pubkeys": {"0": "00" * 32},
        "genesis_sha256": "11" * 32,
        "expert_lane_config": signed_expert_lane_config(),
    }
    base.update(extra)
    return base


def test_checkpoint_free_sealed_validation_and_policy_row():
    # Default-safe: absent means False
    assert TA.is_checkpoint_free({}) is False
    assert TA.is_checkpoint_free({"legacy_trunk_home": _minimal_lth()}) is False

    # Valid checkpoint_free=True with zero capture/floor keys
    cfg = _minimal_lth(checkpoint_free=True)
    TA.validate({"trunk_authority": "legacy_home", "legacy_trunk_home": cfg})
    assert TA.is_checkpoint_free({"legacy_trunk_home": cfg}) is True

    # Contradictory nonzero checkpoint cadence or disk floor must be refused
    for bad_key, bad_val in (
        ("checkpoint_every_steps", 10),
        ("checkpoint_every_tokens", 100000),
        ("checkpoint_every_seconds", 600),
        ("checkpoint_min_free_gib", 80),
        ("checkpoint_keep_count", 2),
    ):
        with pytest.raises(Exception):
            TA.validate({"trunk_authority": "legacy_home", "legacy_trunk_home": _minimal_lth(checkpoint_free=True, **{bad_key: bad_val})})

    # Production policy row is REQUIRED (design ruling of 2026-12-20)
    row = PP.classify_key("legacy_trunk_home.checkpoint_free")
    assert row.policy_class == PP.PolicyClass.REQUIRED
    assert row.owner_decision is True


def test_published_blob_cache_verifies_digest_and_evicts_corrupt(tmp_path: Path):
    from mesh.runtime.published_blob_cache import CachedTrunkBlobTransport, PublishedBlobCache

    cache_dir = tmp_path / "published_blob_cache"
    cache = PublishedBlobCache(cache_dir)

    # 1. BLAKE2b trunk blob put/get + corrupt detection
    b1 = b"published-trunk-update-v1" * 100
    cid1 = cid_of_bytes(b1)
    assert cache.get_b2(cid1) is None
    assert cache.put_b2(cid1, b1) is True
    assert cache.get_b2(cid1) == b1

    # Corrupt file on disk -> must detect digest mismatch, unlink, and miss (never return corrupt bytes)
    p1 = cache.b2_path(cid1)
    assert p1.is_file()
    p1.write_bytes(b"corrupted" + b1[9:])
    assert cache.get_b2(cid1) is None
    assert not p1.exists()
    assert cache.stats()["corrupt_evictions"] >= 1

    # 2. SHA-256 CID blob put/get + corrupt detection
    raw2 = b"published-export-chunk-payload" * 50
    scid2 = ids.cid(raw2)
    assert cache.put_cid(scid2, raw2) is True
    assert cache.get_cid(scid2) == raw2
    cache.cid_path(scid2).write_bytes(b"X" * len(raw2))
    assert cache.get_cid(scid2) is None
    assert not cache.cid_path(scid2).exists()

    # 3. CachedTrunkBlobTransport: warm restart downloads only what was published since
    b_v1 = b"update-blob-version-1" * 200
    b_v2 = b"update-blob-version-2" * 200
    b_abs = b"absolute-snapshot-v2" * 500
    cid_v1, cid_v2, cid_abs = cid_of_bytes(b_v1), cid_of_bytes(b_v2), cid_of_bytes(b_abs)

    class _FakeInner:
        def __init__(self):
            self.records = [
                SimpleNamespace(kind="UPDATE", version=1, blob_cid=cid_v1, stats={}),
            ]
            self.blobs = {1: b_v1, 2: b_v2}
            self.abs_ver = 2
            self.abs_blob = b_abs
            self.abs_cid = cid_abs
            self.net_blob_calls = 0
            self.net_abs_calls = 0

        def poll_records(self, fragment_id, since_version, *, max_records=0, include_blobs=True):
            rows = [r for r in self.records if r.version > since_version]
            if max_records > 0:
                rows = rows[:max_records]
            if not include_blobs:
                return [(r, None) for r in rows]
            self.net_blob_calls += len(rows)
            return [(r, self.blobs[r.version]) for r in rows]

        def fetch_absolute_meta(self, fragment_id, version):
            return {"fragment_id": fragment_id, "version": self.abs_ver, "cid": self.abs_cid, "nbytes": len(self.abs_blob)}

        def fetch_absolute(self, fragment_id, version):
            self.net_abs_calls += 1
            return self.abs_ver, self.abs_blob

    inner1 = _FakeInner()
    t1 = CachedTrunkBlobTransport(inner1, PublishedBlobCache(cache_dir))
    got1 = t1.poll_records(0, 0, include_blobs=True)
    assert len(got1) == 1 and got1[0][1] == b_v1
    assert inner1.net_blob_calls == 1
    ver, ab = t1.fetch_absolute(0, -1)
    assert ver == 2 and ab == b_abs
    assert inner1.net_abs_calls == 1

    # Simulated restart: brand new transport pointing at same cache_dir; v2 published since stop
    inner2 = _FakeInner()
    inner2.records.append(SimpleNamespace(kind="UPDATE", version=2, blob_cid=cid_v2, stats={}))
    t2 = CachedTrunkBlobTransport(inner2, PublishedBlobCache(cache_dir))
    got2 = t2.poll_records(0, 0, include_blobs=True)
    assert [r.version for r, _ in got2] == [1, 2]
    assert got2[0][1] == b_v1 and got2[1][1] == b_v2
    # Only v2 fetched over network; v1 came from verified cache
    assert inner2.net_blob_calls == 1
    assert t2.cache_stats()["trunk_cache_hits"] == 1
    assert t2.cache_stats()["trunk_network_fetches"] == 1

    # Absolute v2 is already cached -> 0 network fetches on warm restart
    ver2, ab2 = t2.fetch_absolute(0, -1)
    assert ver2 == 2 and ab2 == b_abs
    assert inner2.net_abs_calls == 0
    assert t2.cache_stats()["absolute_cache_hits"] == 1


def test_checkpoint_free_trunk_learner_waits_for_grant_citation_and_reports_health():
    p0 = torch.zeros(64, dtype=torch.float32)
    p1 = torch.zeros(64, dtype=torch.float32)
    params = {"w0": p0, "w1": p1}
    fragments = [
        [TensorFragmentView(name="w0")],
        [TensorFragmentView(name="w1")],
    ]
    sent_envelopes = []

    class _DummyTransport:
        run_id = "run-checkpoint-free"

        def submit_offer(self, env, packets, **kwargs):
            sent_envelopes.append(env)
            return SimpleNamespace(accepted=True, reason="ok")

        def poll_records(self, *a, **kw):
            return []

        def head_version(self, *a, **kw):
            return 0

        def close(self):
            pass

    cfg = LearnerConfig(H=2, anchor_windows=False, checkpoint_free=True, require_adapter=False)
    learner = TrunkLearner(
        params=params,
        fragments=fragments,
        transport=_DummyTransport(),
        node_id=101,
        incarnation=2,
        is_owner=False,
        device="cpu",
        cfg=cfg,
    )
    ledger = GrantCitationLedger(tokens_per_step=4096, grants_per_offer=4)
    learner.grant_citations = ledger

    # Health explicitly reports checkpoint-free
    assert learner.health().get("checkpoint_mode") == "checkpoint-free"

    # Train 4 steps with 0 completed grants -> must NOT queue/send any grantless offer
    for step in range(1, 5):
        p0.add_(0.01)
        p1.add_(0.01)
        learner.on_step_completed(step, 4096)
    assert learner._slots[0].pending is None
    assert learner._slots[1].pending is None
    assert learner.metrics().get("grant_citation_wait_skips", 0) >= 2

    # Once a grant completes, next step captures offers for both overdue fragments
    ledger.note_completed("grant-abc", 16384)
    p0.add_(0.01)
    p1.add_(0.01)
    learner.on_step_completed(5, 4096)
    assert learner._slots[0].pending is not None
    assert learner._slots[1].pending is not None


def test_supervisor_note_learner_health_preserves_checkpoint_mode():
    from mesh.node_supervisor.supervisor import _State, _note_learner_health

    st = _State()
    _note_learner_health(st, 0, {"checkpoint_mode": "checkpoint-free"})
    _note_learner_health(st, 0, {"control": {"state": "ok"}})
    lh = st.snapshot().get("learner_health", {}).get("0", {})
    assert lh.get("checkpoint_mode") == "checkpoint-free"
    assert lh.get("control") == {"state": "ok"}
