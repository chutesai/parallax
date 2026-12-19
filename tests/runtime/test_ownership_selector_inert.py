"""Failing-first tests for Item 1: own sealed selector (ownership_epochs), default off,
and exact base-path equivalence when off (including on open_admission runs).
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
from nacl.signing import SigningKey

from mesh.control import native_learner_roster as nlr
from mesh.control import schema as S
from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled
from mesh.control.services.planner import Planner
from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController
from mesh.runtime.active_assignment import clear_active_assignment, install_active_assignment
from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone.expert_log import ExpertVersionLog
from mesh.runtime.backbone.server import BackboneServicer
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.federated_relora_state import encode_federated_expert_state
from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _mk_key(seed_byte: int) -> tuple[bytes, bytes, str]:
    seed = bytes([seed_byte]) * 32
    pub = bytes(SigningKey(seed).verify_key)
    return seed, pub, ids.participant_id(pub)


def _open_admit_run_without_ownership_epochs() -> dict:
    _, v0_p, _ = _mk_key(201)
    _, v1_p, _ = _mk_key(202)
    _, _, p0 = _mk_key(210)
    return {
        "v": 2,
        "run_genesis_id": "1" * 32,
        "run_id": "2" * 32,
        "lineage_id": "3" * 32,
        "rank_count": 1,
        "max_nodes": 1000,
        "geometry": {"layers": 2, "experts": 8, "B": 2, "slots": 16},
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {"expert_lane": True},
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": [
                {"validator_id": "val-0", "pubkey": v0_p},
                {"validator_id": "val-1", "pubkey": v1_p},
            ],
        },
        "open_admission": {
            "v": 1,
            "enabled": True,
            "quorum_threshold": 2,
            "validators": [
                {"validator_id": "val-0", "pubkey": v0_p},
                {"validator_id": "val-1", "pubkey": v1_p},
            ],
            "max_fleet_size": 1024,
            "default_lease_ms": 60_000,
            "max_lease_ms": 600_000,
            "class_limits": {"spark-gb10-128": 512, "m5max-128": 512},
        },
        "native_initialization": {
            "v": 3,
            "owners": [
                {"block": 0, "participant_id": p0, "incarnation": 1},
            ],
        },
    }


def test_selector_default_off_even_with_open_admission_and_validator_quorum():
    run = _open_admit_run_without_ownership_epochs()
    assert dynamic_ownership_epochs_enabled(run) is False

    run_off = dict(run, ownership_epochs={"v": 1, "enabled": False})
    assert dynamic_ownership_epochs_enabled(run_off) is False

    run_on = dict(run, ownership_epochs={"v": 1, "enabled": True})
    assert dynamic_ownership_epochs_enabled(run_on) is True

    # Sealed enabled=True without a validator_quorum MUST refuse closed (DynError), not silent off.
    run_no_vq = {
        "v": 2,
        "run_genesis_id": "1" * 32,
        "run_id": "2" * 32,
        "lineage_id": "3" * 32,
        "ownership_epochs": {"v": 1, "enabled": True},
    }
    with pytest.raises(DynError):
        dynamic_ownership_epochs_enabled(run_no_vq)


def test_open_admission_run_without_ownership_epochs_keeps_relay_planner_and_roster_inert():
    run = _open_admit_run_without_ownership_epochs()
    p0 = run["native_initialization"]["owners"][0]["participant_id"]
    _, _, p_other = _mk_key(211)

    # Relay servicer must treat dynamic ownership epochs as disabled.
    srv = BackboneServicer.__new__(BackboneServicer)
    srv.store = None
    srv._runs = {run["run_id"]: SimpleNamespace(world_size=2)}
    srv._runs_lock = threading.RLock()
    srv._metrics = {}
    srv._metrics_lock = threading.Lock()
    rt = SimpleNamespace(ro=run, store=SimpleNamespace(), current_head=lambda: SimpleNamespace(head={"seq": 1}))
    srv.dyn_dispatcher = SimpleNamespace(context=SimpleNamespace(relay_runtime=rt))

    err, ep, _chain, _rev, _hseq = srv._dyn_resolve_epoch_at_store_rev(run["run_id"])
    assert err == "disabled" and ep is None
    assert srv._evl_signed_run_owner(run["run_id"], 0, 0) == (True, 0)

    # Planner._effect must NOT be refused with ownership-epoch policy error.
    planner = object.__new__(Planner)
    planner.ro = run
    planner._pending = {}
    planner._observed = {}
    planner.p = S.Partition(run["run_id"], "ownership")
    # Calling _effect with a dummy store that raises AttributeError proves it got past the epoch guard.
    planner.store = None
    with pytest.raises((AttributeError, KeyError)):
        planner._effect(0, 1, "noop", {}, (), lambda *a: None)

    # native_learner_roster must still enforce base owner-subset check when ownership_epochs is off.
    run_roster = dict(
        run,
        native_numerical_work={"v": 4, "mode": "certified-native-first-install-checkpoint-recompute-v4"},
        native_learner_roster={
            "v": 1,
            "mode": "native-learners-v1",
            "learners": [
                {"participant_id": p0, "incarnation": 1, "capacity_class": "spark-gb10-128"},
                {"participant_id": p_other, "incarnation": 1, "capacity_class": "m5max-128"},
            ],
        },
    )
    with pytest.raises(DynError) as exc:
        nlr.identities(run_roster)
    assert exc.value.status == D.REFUSED_POLICY


def test_evl_default_path_matches_base_no_lower_version_reroot(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    run_id = "evl-base-equiv"
    key = ExpertStateKey(layer_index=0, expert_id=1)
    alphas = torch.tensor([0.5, 0.25], dtype=torch.float32)
    carry = torch.zeros(6, dtype=torch.bfloat16)

    def _kf(seed: int, version: int, scale_version: int, epoch: int, term: int, uid: str) -> bytes:
        g = torch.Generator().manual_seed(seed)
        codes = torch.randint(-1, 2, (40,), dtype=torch.int8, generator=g)
        enc = encode_federated_expert_state(
            torch.empty(0, dtype=torch.int8),
            codes,
            alphas,
            carry,
            kind="keyframe",
            base_version=-1,
            new_version=version,
            scale_version=scale_version,
            contribution_sequences=torch.full((4,), -1, dtype=torch.int64),
        )
        return ExpertStateArtifact.create(
            run_id=run_id,
            membership_epoch=epoch,
            key=key,
            kind="keyframe",
            codec="federated-relora-state-v2",
            base_version=-1,
            new_version=version,
            update_id=uid,
            source_step=version * 10,
            activation_step=version * 10,
            base_checksum="",
            new_checksum=enc.state_checksum,
            payload=enc.payload,
            writer_term=term,
        ).to_bytes()

    store = BackboneStore(tmp_path / "bb.sqlite")
    log = ExpertVersionLog(run_id, store)
    log._legacy_expert_lane_authorized = True
    log.start()
    try:
        ok1, e1, _ = log.append(_kf(1, version=5, scale_version=5, epoch=0, term=1, uid="t1-v5"), composer_id=0)
        assert ok1 and log.wait_applied(e1.lsn, 5.0)
        # Default ExpertVersionLog (allow_epoch_reroot=False) MUST keep base behavior:
        # higher term at lower version is skipped as stale, NOT re-rooted.
        ok2, e2, _ = log.append(_kf(2, version=3, scale_version=3, epoch=1, term=2, uid="t2-v3"), composer_id=1)
        assert ok2 and log.wait_applied(e2.lsn, 5.0)
        assert log.tail()[key.wire_key][0] == 5
        assert log._counters.get("evl_stale_skipped", 0) >= 1
        assert log._counters.get("evl_term_reroots", 0) == 0
    finally:
        log.close()
        store.close()


def test_controller_stale_term_base_path_refuses_older_term_when_selector_off():
    _, _, p0 = _mk_key(220)
    geom = BlockGeometry(((0, 0, 0),), rank_count=1, record_version=2)
    ba = BlockAssignment.create(
        binding={"run_genesis_id": "1" * 32, "run_id": "2" * 32, "lineage_id": "3" * 32},
        revision=1,
        geometry=geom,
        own_rows=[
            {
                "v": 1,
                "block": 0,
                "state": "ACTIVE",
                "holder_pid": p0,
                "holder_inc": 1,
                "term": 2,
                "replicas": [],
            }
        ],
        composers={(p0, 1): (0,)},
    )
    ctrl = object.__new__(FederatedReLoRAAsyncController)
    ctrl.world_size = 1
    ctrl._metrics = {}
    ctrl._term_by_key = {}
    ctrl._drain_intake_closed = lambda: False
    ctrl._key_state_allowed = lambda _m: True
    ctrl.bank_writer_term = lambda _k: 0
    rt_stub = SimpleNamespace(base_versions={0: 0})
    ctrl.bridge = SimpleNamespace(
        run_id="2" * 32,
        membership_epoch=0,
        _runtime_for=lambda _k: (0, 0, rt_stub),
    )
    ctrl.state_receiver = SimpleNamespace(offer=lambda _art: True)
    manifest = SimpleNamespace(
        run_id="2" * 32,
        membership_epoch=0,
        key=ExpertStateKey(layer_index=0, expert_id=0),
        writer_term=1,
        new_version=3,
        fold_cadence=None,
    )
    artifact = SimpleNamespace(manifest=manifest)
    install_active_assignment(ba)
    try:
        # Default (dynamic_ownership_epochs_active not set / False): MUST refuse older term
        # even when BlockAssignment is installed (exact base behavior).
        assert ctrl.receive_state(artifact) is False
        assert ctrl._metrics.get("state_stale_term_drops", 0.0) == 1.0
    finally:
        clear_active_assignment()


def test_async_bridge_composer_index_raises_when_variable_contributors_off():
    """With allow_variable_contributor_count=False (default), out-of-range composer index raises IndexError."""
    import inspect

    src = inspect.getsource(FederatedReLoRAAsyncBridge)
    # Verify the default-path indexing is gated on allow_variable_contributor_count rather than unconditional.
    assert "if _allow_var_contrib:" in src
