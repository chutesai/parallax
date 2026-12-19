"""Failing-first tests for ownership handoff bundles, adoption/demotion, and relay epoch fencing."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch
from nacl.signing import SigningKey

from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    GENESIS_PREV_EPOCH_DIGEST,
    ZERO_STATE_DIGEST,
    epoch_to_block_assignment,
    publish_ownership_epoch,
    sign_ownership_epoch,
    verify_ownership_epoch,
)
from mesh.runtime.active_assignment import (
    active_assignment,
    clear_active_assignment,
    install_active_assignment,
)
from mesh.runtime.owner_assignment import BlockGeometry
from mesh.runtime.ownership_handoff import (
    apply_ownership_epoch_transition,
    evl_block_snapshot_digest,
    export_block_state_bundle,
    resident_block_snapshot_digest,
    verify_block_state_bundle,
)
from mesh.wire.status import DynError, DynStatus


def _mk_key(seed_byte: int) -> tuple[bytes, bytes]:
    seed = bytes([seed_byte]) * 32
    return seed, bytes(SigningKey(seed).verify_key)


def _pid(tag: int) -> str:
    return hashlib.sha256(f"node-{tag}".encode()).hexdigest()


def _make_run_and_geom(validator_pubs: list[tuple[str, bytes]], *, B: int = 2):
    run = {
        "v": 2,
        "run_genesis_id": "c" * 32,
        "run_id": "b" * 32,
        "lineage_id": "a" * 32,
        "rank_count": 1,
        "geometry": {"layers": 2, "experts": 4, "B": B, "slots": 8},
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {"expert_lane": True},
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": [
                {"validator_id": vid, "pubkey": pub}
                for vid, pub in sorted(validator_pubs, key=lambda x: x[0])
            ],
        },
    }
    slots = tuple(((l * 4 + e) % B, l, e) for l in range(2) for e in range(4))
    geom = BlockGeometry(slots, rank_count=1, record_version=2)
    return run, geom


class _MiniState:
    def __init__(self, n_experts: int, owned: set[int], d_in: int = 8, inter: int = 16, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.d_in = d_in
        self.inter = inter
        self.lid_of = {e: e for e in range(n_experts)}
        self.t_up = torch.randint(-1, 2, (n_experts, inter, d_in), dtype=torch.int8, generator=g)
        self.t_dn = torch.randint(-1, 2, (n_experts, d_in, inter), dtype=torch.int8, generator=g)
        self.t_gate = None
        self.a_up = torch.full((n_experts,), 0.25, dtype=torch.float32)
        self.a_dn = torch.full((n_experts,), 0.25, dtype=torch.float32)
        self.a_gate = None
        self.owned_lids = set(owned)
        self.masters_up: dict[int, torch.Tensor] = {}
        self.masters_dn: dict[int, torch.Tensor] = {}
        self._adoption_staged = None
        for e in owned:
            self.masters_up[e] = self.t_up[e].float() * self.a_up[e] + 0.01 * (e + 1)
            self.masters_dn[e] = self.t_dn[e].float() * self.a_dn[e] - 0.01 * (e + 1)


class _MiniRuntime:
    def __init__(self, layer_ordinal: int, n_experts: int, owned: set[int], seed: int = 0):
        self.layer_ordinal = layer_ordinal
        self.n_experts = n_experts
        self.has_gate = False
        self.canonical_carry_enabled = False
        self.projection_names = ("up", "down")
        self.state = _MiniState(n_experts, owned, seed=seed + layer_ordinal)
        self.owner_expert_ids = sorted(owned)
        self.owner_local_ids = list(self.owner_expert_ids)
        self.owner_grad_touched = torch.zeros(max(1, n_experts), dtype=torch.bool)
        self.base_versions = torch.zeros(n_experts, dtype=torch.int64)
        self.scale_versions = torch.zeros(n_experts, dtype=torch.int64)
        self.epochs = torch.zeros(n_experts, dtype=torch.int64)

    def rebind_owner_block(self, adopted: list[int]) -> list[int]:
        self.owner_expert_ids = sorted(set(self.owner_expert_ids) | set(adopted))
        self.owner_local_ids = list(self.owner_expert_ids)
        return sorted(adopted)

    def unbind_owner_block(self, released: list[int]) -> list[int]:
        self.owner_expert_ids = sorted(set(self.owner_expert_ids) - set(released))
        self.owner_local_ids = list(self.owner_expert_ids)
        return sorted(released)


class _MiniOptimizer:
    def drain_owner_lane(self, timeout_s=None):
        return None

    def discard_owner_window_layer(self, runtime):
        return None

    def remap_owner_rows(self, runtime, old_ids, new_ids):
        return None


class _MiniCoordinator:
    def __init__(self, owned_by_layer: dict[int, set[int]], *, seed: int = 0):
        self.runtimes = [
            _MiniRuntime(0, 4, owned_by_layer.get(0, set()), seed=seed),
            _MiniRuntime(1, 4, owned_by_layer.get(1, set()), seed=seed + 100),
        ]
        self.optimizer = _MiniOptimizer()
        self.owner_master_anchors: dict = {}
        self.pending_owner_full_targets: dict = {}
        self.owner_outer_momentum: dict = {}
        self.owner_factor_anchors: dict = {}
        self.fleet_muon_state: dict = {}
        self._fold_balance_pending: dict = {}
        self._fold_term_norms: dict = {}
        self._fold_muon_meta: dict = {}
        self._fold_anchor_reset_keys: set = set()
        self._owner_master_anchor_device = "cpu"
        self._adoption_prepared = None

    def _fence_owner_masters(self):
        return None

    def prepare_owner_adoption(self, adopted, *, committed_masters=None):
        assert committed_masters is not None
        self._adoption_prepared = {}
        for r_idx, eid in adopted:
            rt = self.runtimes[r_idx]
            assert eid not in rt.owner_expert_ids
            if rt.state._adoption_staged is None:
                rt.state._adoption_staged = {}
            rt.state._adoption_staged[eid] = {
                k: v.detach().float().cpu().clone() for k, v in committed_masters[(r_idx, eid)].items()
            }
            self._adoption_prepared.setdefault(r_idx, []).append(eid)
        return {"experts": len(adopted), "bytes": 0}

    def commit_owner_adoption(self):
        committed = {}
        for r_idx, eids in self._adoption_prepared.items():
            rt = self.runtimes[r_idx]
            for eid, row in rt.state._adoption_staged.items():
                rt.state.masters_up[eid] = row["up"]
                rt.state.masters_dn[eid] = row["down"]
                rt.state.owned_lids.add(eid)
            rt.state._adoption_staged = None
            rt.rebind_owner_block(eids)
            committed[r_idx] = sorted(eids)
        self._adoption_prepared = None
        return committed

    def abort_owner_adoption(self):
        for rt in self.runtimes:
            rt.state._adoption_staged = None
        self._adoption_prepared = None

    def demote_owner_block(self, released):
        by_rt: dict[int, list[int]] = {}
        for r_idx, eid in released:
            by_rt.setdefault(r_idx, []).append(eid)
        for r_idx, eids in by_rt.items():
            rt = self.runtimes[r_idx]
            rt.unbind_owner_block(eids)
            for eid in eids:
                rt.state.masters_up.pop(eid, None)
                rt.state.masters_dn.pop(eid, None)
                rt.state.owned_lids.discard(eid)
                self.fleet_muon_state.pop((r_idx, eid), None)
                self._fold_muon_meta.pop((r_idx, eid), None)
        return by_rt


class _MiniController:
    def __init__(self, composer_id: int):
        self.composer_id = composer_id
        self.installed = None
        self.reset_calls = []
        self.repaired = []

    def set_owner_assignment(self, record):
        install_active_assignment(record)
        self.installed = record

    def reset_promotion_key_state(self, keys, *, watermark: int):
        self.reset_calls.append((list(keys), watermark))
        return frozenset({"snapshots"})

    def schedule_repair_keyframe(self, key):
        self.repaired.append(key)


def test_planned_handoff_preserves_exact_masters_and_refuses_bad_digest():
    clear_active_assignment()
    s0, pub0 = _mk_key(1)
    s1, pub1 = _mk_key(2)
    run, geom = _make_run_and_geom([("val-0", pub0), ("val-1", pub1)], B=2)
    p0, p1, p2 = _pid(0), _pid(1), _pid(2)

    # Block 1 slots: (0,1), (0,3), (1,1), (1,3)
    donor = _MiniCoordinator({0: {1, 3}, 1: {1, 3}}, seed=7)
    adopter = _MiniCoordinator({0: set(), 1: set()}, seed=7)
    # Give donor trained fp32 masters, base_versions=3, and Muon momentum.
    for r_idx, eid in [(0, 1), (0, 3), (1, 1), (1, 3)]:
        donor.runtimes[r_idx].base_versions[eid] = 3
        donor.runtimes[r_idx].scale_versions[eid] = 2
        donor.fleet_muon_state[(r_idx, eid)] = {"up": torch.full((16, 8), 0.125), "down": torch.full((8, 16), -0.25)}
        donor._fold_muon_meta[(r_idx, eid)] = {"folds": 4}

    bundle_bytes, digest = export_block_state_bundle(donor, geom, 1, run_id=run["run_id"], epoch=1)
    verified_bundle = verify_block_state_bundle(bundle_bytes, digest, geom, 1, run_id=run["run_id"], epoch=1)
    assert verified_bundle["block"] == 1

    # Tampered digest must fail closed.
    with pytest.raises(DynError) as exc:
        verify_block_state_bundle(bundle_bytes, b"\xff" * 32, geom, 1, run_id=run["run_id"], epoch=1)
    assert exc.value.status == DynStatus.REFUSED_DIGEST

    # Build verified epochs 0 -> 1.
    cmap0 = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body0 = {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 0,
        "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST,
        "effective_head_seq": 0,
        "created_unix_ms": 1_700_000_000_000,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [{"participant_id": p1, "incarnation": 1, "composer_id": 1}], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [{"participant_id": p0, "incarnation": 1, "composer_id": 0}], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": cmap0,
    }
    ep0 = verify_ownership_epoch(sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s1)]), run)
    ba0 = epoch_to_block_assignment(ep0, geom, revision=1)

    cmap1 = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
        {"participant_id": p2, "incarnation": 1, "composers": [2]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body1 = {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 1,
        "prev_epoch_digest": ep0.body_digest,
        "effective_head_seq": 10,
        "created_unix_ms": 1_700_000_010_000,
        "blocks": [
            dict(body0["blocks"][0], handoff_mode="retain"),
            {"block": 1, "writer_pid": p2, "writer_inc": 1, "writer_composer_id": 2, "term": 2, "state": "ACTIVE",
             "standbys": [{"participant_id": p1, "incarnation": 1, "composer_id": 1}], "handoff_mode": "planned", "handoff_state_digest": digest},
        ],
        "composer_map": cmap1,
    }
    ep1 = verify_ownership_epoch(sign_ownership_epoch(body1, [("val-0", s0), ("val-1", s1)]), run, previous=ep0)
    ba1 = epoch_to_block_assignment(ep1, geom, revision=2)

    # Adopter applies epoch 1 -> gains exact masters & Muon state for block 1.
    install_active_assignment(ba0)
    adopter_ctrl = _MiniController(composer_id=2)
    res_adopt = apply_ownership_epoch_transition(
        adopter,
        adopter_ctrl,
        old_assignment=ba0,
        new_epoch=ep1,
        new_assignment=ba1,
        my_pid=p2,
        my_inc=1,
        my_composer_id=2,
        bundle_fetcher=lambda blk, ep, expected_dig: bundle_bytes,
    )
    assert res_adopt["adopted_blocks"] == [1]
    assert res_adopt["demoted_blocks"] == []
    for r_idx, eid in [(0, 1), (0, 3), (1, 1), (1, 3)]:
        assert eid in adopter.runtimes[r_idx].owner_expert_ids
        assert torch.equal(adopter.runtimes[r_idx].state.masters_up[eid], donor.runtimes[r_idx].state.masters_up[eid])
        assert torch.equal(adopter.runtimes[r_idx].state.masters_dn[eid], donor.runtimes[r_idx].state.masters_dn[eid])
        assert int(adopter.runtimes[r_idx].base_versions[eid]) == 3
        assert adopter._fold_muon_meta[(r_idx, eid)] == {"folds": 4}

    # Donor applies epoch 1 -> demotes block 1 cleanly.
    clear_active_assignment()
    install_active_assignment(ba0)
    donor_ctrl = _MiniController(composer_id=1)
    res_demote = apply_ownership_epoch_transition(
        donor,
        donor_ctrl,
        old_assignment=ba0,
        new_epoch=ep1,
        new_assignment=ba1,
        my_pid=p1,
        my_inc=1,
        my_composer_id=1,
    )
    assert res_demote["adopted_blocks"] == []
    assert res_demote["demoted_blocks"] == [1]
    assert donor.runtimes[0].owner_expert_ids == []
    assert donor.runtimes[1].owner_expert_ids == []
    clear_active_assignment()


def test_failover_adoption_from_last_published_fold_and_digest_guard():
    clear_active_assignment()
    s0, pub0 = _mk_key(21)
    s1, pub1 = _mk_key(22)
    run, geom = _make_run_and_geom([("val-0", pub0), ("val-1", pub1)], B=2)
    p0, p1 = _pid(20), _pid(21)

    survivor = _MiniCoordinator({0: {1, 3}, 1: {1, 3}}, seed=99)
    # Simulate published EVL state installed on survivor for dead owner's block 0: (0,0),(0,2),(1,0),(1,2)
    for r_idx, eid in [(0, 0), (0, 2), (1, 0), (1, 2)]:
        survivor.runtimes[r_idx].base_versions[eid] = 5
        survivor.runtimes[r_idx].scale_versions[eid] = 1

    snap_digest = resident_block_snapshot_digest(survivor, geom, 0)
    assert snap_digest != ZERO_STATE_DIGEST

    cmap = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body0 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 0, "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST, "effective_head_seq": 0, "created_unix_ms": 1_700_000_000_000,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [{"participant_id": p1, "incarnation": 1, "composer_id": 1}], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [{"participant_id": p0, "incarnation": 1, "composer_id": 0}], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": cmap,
    }
    ep0 = verify_ownership_epoch(sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s1)]), run)
    ba0 = epoch_to_block_assignment(ep0, geom, revision=1)

    body1_bad = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 1, "prev_epoch_digest": ep0.body_digest, "effective_head_seq": 20, "created_unix_ms": 1_700_000_020_000,
        "blocks": [
            {"block": 0, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 2, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "failover", "handoff_state_digest": b"\xaa" * 32},
            dict(body0["blocks"][1], handoff_mode="retain", standbys=[]),
        ],
        "composer_map": cmap,
    }
    ep1_bad = verify_ownership_epoch(sign_ownership_epoch(body1_bad, [("val-0", s0), ("val-1", s1)]), run, previous=ep0)
    ba1_bad = epoch_to_block_assignment(ep1_bad, geom, revision=2)

    install_active_assignment(ba0)
    ctrl = _MiniController(composer_id=1)
    with pytest.raises(DynError) as exc:
        apply_ownership_epoch_transition(
            survivor, ctrl, old_assignment=ba0, new_epoch=ep1_bad, new_assignment=ba1_bad,
            my_pid=p1, my_inc=1, my_composer_id=1,
        )
    assert exc.value.status == DynStatus.REFUSED_DIGEST

    # Now with the verified EVL snapshot digest: cold masters reconstructed M = diag(alpha)*T!
    body1 = dict(body1_bad, blocks=[dict(body1_bad["blocks"][0], handoff_state_digest=snap_digest), body1_bad["blocks"][1]])
    ep1 = verify_ownership_epoch(sign_ownership_epoch(body1, [("val-0", s0), ("val-1", s1)]), run, previous=ep0)
    ba1 = epoch_to_block_assignment(ep1, geom, revision=2)
    res = apply_ownership_epoch_transition(
        survivor, ctrl, old_assignment=ba0, new_epoch=ep1, new_assignment=ba1,
        my_pid=p1, my_inc=1, my_composer_id=1,
    )
    assert res["adopted_blocks"] == [0]
    for r_idx, eid in [(0, 0), (0, 2), (1, 0), (1, 2)]:
        rt = survivor.runtimes[r_idx]
        assert eid in rt.owner_expert_ids
        expected_up = rt.state.t_up[eid].float() * rt.state.a_up[eid]
        assert torch.allclose(rt.state.masters_up[eid], expected_up)
    clear_active_assignment()


def test_planned_handoff_quiesce_and_stale_bundle_refusal():
    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController

    # 1. Verify quiesce_handoff_keys / clear_quiesced_handoff_keys on real controller class.
    ctrl_obj = object.__new__(FederatedReLoRAAsyncController)
    k0 = ExpertStateKey(0, 0)
    k1 = ExpertStateKey(1, 2)
    ctrl_obj.quiesce_handoff_keys([k0, k1])
    assert k0 in ctrl_obj._quiesced_handoff_keys and k1 in ctrl_obj._quiesced_handoff_keys
    ctrl_obj.clear_quiesced_handoff_keys([k0])
    assert k0 not in ctrl_obj._quiesced_handoff_keys and k1 in ctrl_obj._quiesced_handoff_keys
    ctrl_obj.clear_quiesced_handoff_keys()
    assert not ctrl_obj._quiesced_handoff_keys

    # 2. Verify a late old-term EVL version (resident v=3 > bundle v=2) NEVER
    #    wedges the adopter forever and NEVER regresses resident EVL back to v=2!
    s0, pub0 = _mk_key(7)
    s1, pub1 = _mk_key(8)
    run, geom = _make_run_and_geom([("val-0", pub0), ("val-1", pub1)], B=2)
    p0, p1, p2 = _pid(21), _pid(22), _pid(23)

    donor = _MiniCoordinator({0: {1, 3}, 1: {1, 3}}, seed=9)
    adopter = _MiniCoordinator({0: set(), 1: set()}, seed=9)
    for rt in donor.runtimes:
        for eid in (1, 3):
            rt.base_versions[eid] = 2
    # Simulate late old-term EVL version: adopter already synced EVL v=3 for (1, 3)!
    adopter.runtimes[1].base_versions[3] = 3

    bundle_bytes, digest = export_block_state_bundle(donor, geom, 1, run_id=run["run_id"], epoch=1)
    cmap0 = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    cmap1 = sorted([
        *cmap0,
        {"participant_id": p2, "incarnation": 1, "composers": [2]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body0 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 0, "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST, "effective_head_seq": 0, "created_unix_ms": 1_700_000_000_000,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": cmap0,
    }
    ep0 = verify_ownership_epoch(sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s1)]), run)
    ba0 = epoch_to_block_assignment(ep0, geom, revision=1)
    body1 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 1, "prev_epoch_digest": ep0.body_digest, "effective_head_seq": 10, "created_unix_ms": 1_700_000_010_000,
        "blocks": [
            dict(body0["blocks"][0], handoff_mode="retain"),
            {"block": 1, "writer_pid": p2, "writer_inc": 1, "writer_composer_id": 2, "term": 2, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "planned", "handoff_state_digest": digest},
        ],
        "composer_map": cmap1,
    }
    ep1 = verify_ownership_epoch(sign_ownership_epoch(body1, [("val-0", s0), ("val-1", s1)]), run, previous=ep0)
    ba1 = epoch_to_block_assignment(ep1, geom, revision=2)
    ctrl_adopter = _MiniController(composer_id=2)
    install_active_assignment(ba0)
    try:
        res = apply_ownership_epoch_transition(
            adopter, ctrl_adopter,
            old_assignment=ba0, new_epoch=ep1, new_assignment=ba1,
            my_pid=p2, my_inc=1, my_composer_id=2,
            bundle_fetcher=lambda blk, ep, expected_dig: bundle_bytes,
        )
        assert res["adopted_blocks"] == [1]
        assert res["adopted_modes"][1] == "planned_beyond_snapshot"
        assert res["adopted_beyond_snapshot_blocks"] == [1]
        # Resident v=3 for (1, 3) MUST NOT regress back to bundle v=2!
        assert int(adopter.runtimes[1].base_versions[3]) == 3
        # Other slots from the bundle advanced cleanly to bundle v=2.
        assert int(adopter.runtimes[0].base_versions[1]) == 2
        assert ExpertStateKey(1, 3) in ctrl_adopter.repaired
    finally:
        clear_active_assignment()


def test_planned_evidence_transfer_repair_keyframes_restart_resume_and_beyond_snapshot():
    """Verify Findings 4 & 6 fixes:
    1. evl_block_snapshot_digest is non-zero even at version 0.
    2. Planned handoff transfers pending evidence instead of purging it and schedules repair keyframes.
    3. Failover accepts resident EVL caught up beyond snapshot via evl_tail_fn (no infinite defer).
    4. Adopter restart (`retain` on a newly-adopted local block) resumes cleanly without raising.
    """
    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.runtime.ownership_handoff import evl_block_snapshot_digest

    clear_active_assignment()
    s0, pub0 = _mk_key(91)
    s1, pub1 = _mk_key(92)
    run, geom = _make_run_and_geom([("val-0", pub0), ("val-1", pub1)], B=2)
    p0, p1, p2 = _pid(91), _pid(92), _pid(93)

    # 1. Version-0 EVL snapshot digest is strictly non-zero.
    v0_dig = evl_block_snapshot_digest({}, geom, 0)
    assert len(v0_dig) == 32 and v0_dig != ZERO_STATE_DIGEST

    # 2. Planned handoff moves pending evidence and schedules repair keyframes.
    class _FakeInbox:
        def __init__(self, initial=None):
            self.items = dict(initial or {})
            self.imported = []

        def export_key_evidence(self, key):
            return list(self.items.get(key, ()))

        def import_key_evidence(self, raw_items):
            self.imported.extend(raw_items)
            return len(raw_items)

    donor = _MiniCoordinator({0: {1, 3}, 1: {1, 3}}, seed=11)
    adopter = _MiniCoordinator({0: set(), 1: set()}, seed=11)
    donor_ctrl = _MiniController(composer_id=1)
    donor_ctrl.evidence_inbox = _FakeInbox({ExpertStateKey(0, 1): [b"ev-1", b"ev-2"]})
    bundle_bytes, digest = export_block_state_bundle(
        donor, geom, 1, run_id=run["run_id"], epoch=1, controller=donor_ctrl
    )
    cmap0 = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    cmap1 = sorted([*cmap0, {"participant_id": p2, "incarnation": 1, "composers": [2]}], key=lambda r: (r["participant_id"], r["incarnation"]))
    body0 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 0, "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST, "effective_head_seq": 0, "created_unix_ms": 1,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": cmap0,
    }
    ep0 = verify_ownership_epoch(sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s1)]), run)
    ba0 = epoch_to_block_assignment(ep0, geom, revision=1)
    body1 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 1, "prev_epoch_digest": ep0.body_digest, "effective_head_seq": 5, "created_unix_ms": 5,
        "blocks": [
            dict(body0["blocks"][0], handoff_mode="retain"),
            {"block": 1, "writer_pid": p2, "writer_inc": 1, "writer_composer_id": 2, "term": 2, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "planned", "handoff_state_digest": digest},
        ],
        "composer_map": cmap1,
    }
    ep1 = verify_ownership_epoch(sign_ownership_epoch(body1, [("val-0", s0), ("val-1", s1)]), run, previous=ep0)
    ba1 = epoch_to_block_assignment(ep1, geom, revision=2)

    adopter_ctrl = _MiniController(composer_id=2)
    adopter_ctrl.evidence_inbox = _FakeInbox()
    install_active_assignment(ba0)
    try:
        res = apply_ownership_epoch_transition(
            adopter, adopter_ctrl, old_assignment=ba0, new_epoch=ep1, new_assignment=ba1,
            my_pid=p2, my_inc=1, my_composer_id=2,
            bundle_fetcher=lambda blk, ep, dig: bundle_bytes,
        )
        assert res["transferred_evidence_count"] == 2
        assert adopter_ctrl.evidence_inbox.imported == [b"ev-1", b"ev-2"]
        # Repair keyframes MUST be scheduled on planned handoff too so EVL advances term!
        assert len(adopter_ctrl.repaired) == 4

        # 3. Adopter restart: comes back with genesis ba0 (holding 0 blocks), sees epoch 2 where
        # block 1 has handoff_mode="retain" for p2 -> MUST resume cleanly (never raise forever!).
        snap_b0 = resident_block_snapshot_digest(adopter, geom, 0)
        body2 = {
            "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
            "epoch": 2, "prev_epoch_digest": ep1.body_digest, "effective_head_seq": 10, "created_unix_ms": 10,
            "blocks": [
                {"block": 0, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 2, "state": "ACTIVE",
                 "standbys": [], "handoff_mode": "failover", "handoff_state_digest": snap_b0},
                dict(body1["blocks"][1], handoff_mode="retain", handoff_state_digest=ZERO_STATE_DIGEST),
            ],
            "composer_map": cmap1,
        }
        ep2 = verify_ownership_epoch(sign_ownership_epoch(body2, [("val-0", s0), ("val-1", s1)]), run, previous=ep1)
        ba2 = epoch_to_block_assignment(ep2, geom, revision=3)
        restarted_adopter = _MiniCoordinator({0: set(), 1: set()}, seed=11)
        restarted_ctrl = _MiniController(composer_id=2)
        clear_active_assignment()
        install_active_assignment(ba0)
        res_restart = apply_ownership_epoch_transition(
            restarted_adopter, restarted_ctrl, old_assignment=ba0, new_epoch=ep2, new_assignment=ba2,
            my_pid=p2, my_inc=1, my_composer_id=2,
        )
        assert res_restart["adopted_blocks"] == [1]
        assert res_restart["adopted_modes"][1] == "restart_resume"
        assert set(restarted_adopter.runtimes[0].owner_expert_ids) == {1, 3}

        # 4. Failover where a late version advanced resident state beyond signed snap_b0:
        # evl_tail_fn confirms resident matches relay EVL tail -> adopts instead of deferring forever!
        p1_coord = _MiniCoordinator({0: set(), 1: set()}, seed=11)
        p1_coord.runtimes[0].base_versions[0] = 7
        from mesh.runtime.ownership_handoff import _slot_ternary_checksum
        relay_tail = {}
        for r_idx, eid in [(0, 0), (0, 2), (1, 0), (1, 2)]:
            bv = int(p1_coord.runtimes[r_idx].base_versions[eid])
            csum = _slot_ternary_checksum(p1_coord.runtimes[r_idx], eid) if bv > 0 else ""
            relay_tail[(r_idx, eid)] = (bv, csum)
        assert resident_block_snapshot_digest(p1_coord, geom, 0) != snap_b0
        clear_active_assignment()
        install_active_assignment(ba1)
        res_beyond = apply_ownership_epoch_transition(
            p1_coord, _MiniController(composer_id=1),
            old_assignment=ba1, new_epoch=ep2, new_assignment=ba2,
            my_pid=p1, my_inc=1, my_composer_id=1,
            evl_tail_fn=lambda blk: relay_tail,
        )
        assert res_beyond["adopted_blocks"] == [0]
        assert res_beyond["adopted_beyond_snapshot_blocks"] == [0]
    finally:
        clear_active_assignment()


def test_cold_restarted_node_hydrates_prior_term_evl_and_still_drops_after_expected_term():
    import types
    from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController
    from mesh.runtime.async_expert_state import ExpertStateKey

    s0, pub0 = _mk_key(31)
    s1, pub1 = _mk_key(32)
    run, geom = _make_run_and_geom([("val-0", pub0), ("val-1", pub1)], B=2)
    p0, p1 = _pid(41), _pid(42)
    cmap = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body0 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 0, "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST, "effective_head_seq": 0, "created_unix_ms": 1_700_000_000_000,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 2, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": cmap,
    }
    ep0 = verify_ownership_epoch(sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s1)]), run)
    ba0 = epoch_to_block_assignment(ep0, geom, revision=1)

    ctrl = object.__new__(FederatedReLoRAAsyncController)
    rt = types.SimpleNamespace(base_versions={1: 0})
    ctrl.bridge = types.SimpleNamespace(
        run_id=run["run_id"],
        membership_epoch=0,
        coordinator=types.SimpleNamespace(unrepaired_offnode_keys=set()),
        _runtime_for=lambda k: (0, k.expert_id, rt),
    )
    ctrl.world_size = 2
    ctrl._bank_writer_terms = {}
    ctrl._metrics = {}
    ctrl._checkpoint_draining = False
    ctrl.dynamic_ownership_epochs_active = True
    received = []
    ctrl.state_receiver = types.SimpleNamespace(
        stage=lambda art: (received.append(art), True)[1],
        receive=lambda art: (received.append(art), True)[1],
        active_versions={},
        active_checksums={},
    )
    ctrl.config = types.SimpleNamespace(fold_cadence=None)

    k = ExpertStateKey(0, 1)  # block 1, expected_term = 2
    art_t1_v3 = types.SimpleNamespace(
        manifest=types.SimpleNamespace(
            run_id=run["run_id"], membership_epoch=0, key=k, kind="keyframe",
            writer_term=1, new_version=3, new_checksum="c3",
            fold_cadence=None, fleet_fold_clock=None,
        )
    )
    art_t1_v99 = types.SimpleNamespace(
        manifest=types.SimpleNamespace(
            run_id=run["run_id"], membership_epoch=0, key=k, kind="keyframe",
            writer_term=1, new_version=99, new_checksum="c99",
            fold_cadence=None, fleet_fold_clock=None,
        )
    )
    install_active_assignment(ba0)
    try:
        # 1. Cold restarted node (local_v=0, local_t=0) MUST accept prior-term EVL state (term=1, v=3) to hydrate!
        assert ctrl.receive_state(art_t1_v3) is True
        assert ctrl.bank_writer_term(k) == 1
        assert len(received) == 1

        # 2. Once local bank reaches expected_term=2, any stale term=1 frame (even v=99) MUST be dropped!
        ctrl._bank_writer_terms[k] = 2
        rt.base_versions[1] = 3
        assert ctrl.receive_state(art_t1_v99) is False
        assert ctrl._metrics.get("state_stale_term_drops", 0.0) == 1.0
    finally:
        clear_active_assignment()

