"""Failing-first tests for Commit 4 (cf4b928bf fixed): EVL probe view & key recovery sweep with FROZEN/HANDOFF/ORPHANED blocks."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mesh.control import schema as S
from mesh.model.federated_relora_resilience import KeyRecovery, KeyResilience
from mesh.runtime.active_assignment import clear_active_assignment, install_active_assignment
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.backbone.client import BackboneExpertMesh
from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry, OWN_ROW


def _make_mixed_block_assignment() -> BlockAssignment:
    binding_bytes = S.LINEAGE_BINDING.encode({
        "v": 1,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
    })
    pid0 = "p" + "0" * 31
    pid1 = "p" + "1" * 31
    geom = BlockGeometry(
        ((0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 0, 3), (4, 0, 4)),
        1,
        2,
    )
    own_rows = (
        OWN_ROW.encode(dict(v=1, block=0, holder_pid=pid0, holder_inc=1, term=1, state="ACTIVE", replicas=[])),
        OWN_ROW.encode(dict(v=1, block=1, holder_pid=pid1, holder_inc=1, term=1, state="ACTIVE", replicas=[])),
        OWN_ROW.encode(dict(v=1, block=2, holder_pid="", holder_inc=0, term=1, state="FROZEN", reason="no-capacity", replicas=[])),
        OWN_ROW.encode(dict(v=1, block=3, holder_pid=pid1, holder_inc=1, term=1, state="HANDOFF", replicas=[])),
        OWN_ROW.encode(dict(v=1, block=4, holder_pid=pid1, holder_inc=1, term=1, state="ORPHANED", replicas=[])),
    )
    return BlockAssignment(
        binding_bytes,
        1,
        geom,
        own_rows,
        ((pid0, 1, (0,)), (pid1, 1, (1,))),
    )


def test_evl_probe_view_handles_frozen_handoff_orphaned_blocks_without_crashing(monkeypatch):
    monkeypatch.delenv("MESH_DYN_ENABLE", raising=False)
    clear_active_assignment()
    install_active_assignment(_make_mixed_block_assignment())
    try:
        mesh = object.__new__(BackboneExpertMesh)
        mesh.world_size = 2
        mesh.conn = SimpleNamespace(composer_id=0, record=lambda *a, **k: None)
        mesh._dyn_publication_enabled = False
        mesh._evl_published_heads = {
            "moe0.expert0": (1, "a" * 32),
            "moe0.expert2": (1, "b" * 32),
            "moe0.expert3": (1, "f" * 32),
            "moe0.expert4": (1, "9" * 32),
        }

        have = [
            ("moe0.expert0", 2, "c" * 32),  # ACTIVE owned by composer 0 -> should substitute
            ("moe0.expert1", 2, "d" * 32),  # ACTIVE owned by composer 1
            ("moe0.expert2", 2, "e" * 32),  # FROZEN -> not owned
            ("moe0.expert3", 2, "1" * 32),  # HANDOFF -> not owned
            ("moe0.expert4", 2, "2" * 32),  # ORPHANED -> not owned
        ]
        receiver = SimpleNamespace(sync_view=lambda: ("root0", have, 1))

        local_root, probe_root, out_have, rev = mesh._evl_probe_view(receiver)
        assert local_root == "root0"
        assert probe_root != "root0"  # expert0 substituted
        assert out_have == have
        assert rev == 1
        assert "moe0.expert0" in mesh._evl_published_heads
        for non_active_k in ("moe0.expert2", "moe0.expert3", "moe0.expert4"):
            assert non_active_k not in mesh._evl_published_heads
    finally:
        clear_active_assignment()


def test_sweep_key_recovery_skips_only_frozen_and_keeps_stale_alarm_for_handoff_and_orphaned():
    clear_active_assignment()
    install_active_assignment(_make_mixed_block_assignment())
    try:
        resync_calls: list[ExpertStateKey] = []
        unfrozen_calls: list[tuple[int, list[int]]] = []
        records = {
            ExpertStateKey(0, 3): KeyRecovery(state="QUARANTINED", last_step=0, last_at=0.0),
            ExpertStateKey(0, 4): KeyRecovery(state="QUARANTINED", last_step=0, last_at=0.0),
        }

        class _DummyCtrl(KeyResilience):
            def __init__(self):
                self._activation_frozen = False
                self.world_size = 2
                self.composer_id = 0
                self.config = SimpleNamespace(max_owner_folds_per_poll=2)
                self._metrics = {}
                # Every key last activated at step 0; sweep at step 60 with cadence=10 -> age=60 >= 5*cadence (alarm)
                self._last_activation_step = {ExpertStateKey(0, eid): 0 for eid in range(5)}
                self._pending_owner_folds = {}
                self._resume_keyframe_blocked = set()
                self.evidence_inbox = SimpleNamespace(pending_for_key=lambda k: False)
                self.state_receiver = SimpleNamespace(
                    drain_reroot_already_equal=lambda: [],
                    held_keys=lambda: (),
                )
                rt = SimpleNamespace(
                    layer_ordinal=0,
                    n_experts=5,
                    fold_cadence=lambda step: 10,
                    base_versions=[0] * 5,
                    last_fold_steps=[0] * 5,
                    config=SimpleNamespace(fold_every_tokens=0),
                    quarantined_experts=torch.tensor([False, False, False, True, True]),
                )
                self.bridge = SimpleNamespace(
                    coordinator=SimpleNamespace(
                        runtimes=[rt],
                        unfreeze_orphaned_experts=lambda ri, eids, completed_step=0: unfrozen_calls.append((ri, list(eids))),
                    ),
                    base_version=lambda key: 0,
                    issued_floor=lambda key: 0,
                    _restart_epoch_pins={},
                    _quarantine_floors={ExpertStateKey(0, 3): (1, 1), ExpertStateKey(0, 4): (1, 1)},
                )

            def _key_recovery(self):
                return records

            def _heal_consumer_quarantines(self, step):
                return 0

            def fold_policy_ready(self, step):
                return True

            def _request_consumer_resync(self, key, step, *, force=False):
                resync_calls.append(key)
                return True

        ctrl = _DummyCtrl()
        ctrl._sweep_key_recovery(step=60, now=100.0)

        # FROZEN block (expert 2) MUST be skipped quietly (no stale tracking, no alarm, no resync)
        assert ExpertStateKey(0, 2) not in ctrl._consumer_stale
        assert ExpertStateKey(0, 2) not in resync_calls

        # ACTIVE non-owned (expert 1), HANDOFF (expert 3), and ORPHANED (expert 4) MUST keep stale-alarm tracking
        for eid in (1, 3, 4):
            key = ExpertStateKey(0, eid)
            assert key in ctrl._consumer_stale, f"expected {key} to remain tracked in _consumer_stale"
            assert key in resync_calls, f"expected consumer resync for {key}"

        # Stale count and alarm count must include experts 1, 3, 4 (3 keys), NOT expert 2 (FROZEN)
        assert ctrl._metrics["relora_consumer_stale_count"] == 3.0
        assert ctrl._metrics["relora_consumer_stale_alarm_count"] == 3.0

        # HANDOFF (3) and ORPHANED (4) QUARANTINED records must be released on the non-owned path
        assert ExpertStateKey(0, 3) not in records
        assert ExpertStateKey(0, 4) not in records
        assert ctrl._metrics["key_recovery_consumer_quarantines_healed"] == 2.0
    finally:
        clear_active_assignment()
