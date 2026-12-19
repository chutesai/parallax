"""start023 ledger row 101 (v10 restart): three defects found on the v9 run.

1. Operator resync at the SAME version with different content: stage() admits
   it as a forced re-root, but under MESH_STATE_RECV_SPLIT the activation
   bookkeeping pops the accepted identity BEFORE the deferred commit runs, and
   the bridge's commit-time same-version check then refused it (n0
   moe24.expert2 v4 stayed poisoned). The activated identity now stays visible
   to reroot_identity_matches().
2. Boot fence-TTL resets: the fence TTL (32 steps) expired for the last of an
   owner's 32 boot keyframes on boxes that upload at 12-18 s per keyframe and
   reset healthy lineages at step 35. The audit now only expires a fence when
   the publisher itself made no hand-off for a whole TTL.
3. Dead generations' hand-off / spool trees were never purged (3.4 GB on n8):
   the purges only looked at sibling epochs of the SAME run.
"""
from __future__ import annotations

import inspect
import os
import pathlib
import time
import types

from mesh.model import federated_relora_controller as ctl
from mesh.runtime import async_expert_state as aes
from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    DoubleBufferedExpertState,
    ExpertStateArtifact,
    ExpertStateKey,
)
from mesh.runtime.backbone import client as client_mod
from mesh.runtime.federated_relora_prereduce import spool_cleanup_siblings


def _keyframe(key, version, checksum, payload=b"x"):
    return ExpertStateArtifact.create(
        run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
        base_version=-1, new_version=version, update_id=f"kf-{version}-{checksum}", source_step=1,
        activation_step=1, base_checksum="", new_checksum=checksum, payload=payload,
    )


def _drain(receiver, step, tries=200):
    out = ()
    for _ in range(tries):
        out = receiver.poll(completed_step=step)
        if out:
            return out
        time.sleep(0.001)
    return out


def test_forced_reroot_at_equal_version_stays_admitted_through_activation():
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"held"}, versions={key: 4}, checksums={key: "sum-held"})
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=lambda artifact: artifact.payload, apply=bank.apply,
    )
    try:
        offered = _keyframe(key, 4, "sum-offered", b"offered")
        # Without the operator resync the equal-version different-content
        # keyframe is a conflict (51f2) and is refused.
        assert not receiver.stage(offered)
        assert receiver.force_reroot([key]) == 1
        offered2 = _keyframe(key, 4, "sum-offered2", b"offered2")
        assert receiver.stage(offered2), "a forced re-root admits the equal-version head"
        ident = offered2.manifest.idempotency_key
        assert receiver.reroot_identity_matches(key, ident)
        activated = _drain(receiver, 5)
        assert activated == (offered2.manifest,)
        assert bank.read(key) == b"offered2" and bank.versions[key] == 4
        # The commit-time fence (bridge._assert_commit_fresh -> reroot_check)
        # runs AFTER this bookkeeping under the split flag: it must still be
        # answered yes for the artifact that was just activated.
        assert receiver.reroot_identity_matches(key, ident)
        assert not receiver.reroot_identity_matches(key, "someone-else")
    finally:
        receiver.close()


def _fence_stub(*, since_step, last_handoff):
    key = ExpertStateKey(0, 7)
    resets = []
    stub = types.SimpleNamespace(
        _resume_keyframe_blocked={key},
        _resume_keyframe_fence_since={key: since_step},
        _metrics={},
        _fence_warned=set(),
        _repair_barrier_since={},
        _refence_after={},
        _poll_step_highwater=0,
        bridge=types.SimpleNamespace(coordinator=types.SimpleNamespace(unrepaired_offnode_keys=set())),
        trigger_lineage_reset=lambda k, reason, completed_step: resets.append((k, reason, completed_step)),
    )
    if last_handoff is not None:
        stub._last_fence_handoff_step = last_handoff
    return stub, key, resets


def test_fence_ttl_waits_while_the_publisher_is_still_handing_off(monkeypatch):
    monkeypatch.setenv("MESH_FEDERATED_RELORA_KEYFRAME_FENCE_TTL_STEPS", "32")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_KEYFRAME_FENCE_WARN_STEPS", "64")
    stub, key, resets = _fence_stub(since_step=0, last_handoff=30)  # a hand-off 10 steps ago
    ctl.FederatedReLoRAAsyncController._audit_repair_liveness(stub, 40)
    assert key in stub._resume_keyframe_blocked and resets == []
    assert stub._metrics["keyframe_fence_ttl_deferred_live_publisher"] == 1.0


def test_fence_ttl_still_expires_when_the_publisher_is_stalled(monkeypatch):
    monkeypatch.setenv("MESH_FEDERATED_RELORA_KEYFRAME_FENCE_TTL_STEPS", "32")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_KEYFRAME_FENCE_WARN_STEPS", "64")
    stub, key, resets = _fence_stub(since_step=0, last_handoff=2)  # nothing handed off for 38 steps
    ctl.FederatedReLoRAAsyncController._audit_repair_liveness(stub, 40)
    assert key not in stub._resume_keyframe_blocked
    assert resets == [(key, "fence_ttl", 40)]
    stub2, key2, resets2 = _fence_stub(since_step=0, last_handoff=None)  # never handed off at all
    ctl.FederatedReLoRAAsyncController._audit_repair_liveness(stub2, 40)
    assert resets2 == [(key2, "fence_ttl", 40)]


def test_handoff_records_the_publisher_liveness_step():
    key = ExpertStateKey(0, 7)
    stub = types.SimpleNamespace(_resume_keyframe_blocked={key}, _metrics={}, _resume_keyframe_fence_since={key: 3}, _poll_step_highwater=77)
    ctl._lift_repair_fence_for(stub, key, "handoff")
    assert stub._last_fence_handoff_step == 77
    assert stub._metrics["repair_fence_lifted_handoff"] == 1.0


def _old(path: pathlib.Path, age_s=3600.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    t = time.time() - age_s
    os.utime(path, (t, t))


def test_foreign_generation_purge_removes_other_runs_too(tmp_path):
    root = tmp_path / "mesh_state_fanout"
    mine = root / "p8b-run-b116" / "e1375412262"
    mine.mkdir(parents=True)
    _old(root / "p8b-run-b116" / "e999" / "a.bin")  # sibling epoch
    _old(root / "p8b-run-b113" / "e1375346726" / "b.bin")  # dead generation
    _old(root / "p8b-run-b115" / "e1375412262" / "c.bin")  # dead generation, same epoch number
    assert client_mod._purge_foreign_generation_dirs(mine) == 3
    assert sorted(p.name for p in root.iterdir()) == ["p8b-run-b116"]
    assert sorted(p.name for p in (root / "p8b-run-b116").iterdir()) == ["e1375412262"]


def test_spool_sibling_cleanup_prunes_other_runs_too(tmp_path):
    root = tmp_path / "mesh_evidence_prereduce"
    mine = root / "p8b-run-b116" / "e1375412262"
    mine.mkdir(parents=True)
    _old(mine / "keep.bin", age_s=10.0)
    _old(root / "p8b-run-b116" / "e999" / "a.bin")
    _old(root / "p8b-run-b105" / "e1375084582" / "b.bin")
    removed = spool_cleanup_siblings(mine, max_age_s=900.0)
    assert removed == 2
    assert (mine / "keep.bin").exists()
    assert not (root / "p8b-run-b105").exists()
    assert not (root / "p8b-run-b116" / "e999").exists()
