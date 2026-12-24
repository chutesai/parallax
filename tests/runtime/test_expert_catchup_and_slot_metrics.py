"""Failing-first tests for Queue 1:
- Sealed expert catch-up bound (max_prepare_pending) in expert_lane_config, policy, binding, and template.
- Hardened idle-health checks (never masking policy_uncommitted or open fold transactions).
- Explicit slot status metrics (quarantine_evidence_fenced, evidence_admitted, unchanged_digest_versions).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.control import production_policy as PP
from mesh.model.federated_relora_controller import FederatedReLoRAControllerConfig
from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_hosts as OH
from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    ExpertStateArtifact,
    ExpertStateKey,
)
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import (
    scale_1k_expert_lane_config,
    validate_expert_lane_config,
)
from mesh.wire.status import DynError
from ops.launch.fine3 import prodshape_ctl as PC


def _dummy_artifact(layer: int, expert: int, version: int = 1) -> ExpertStateArtifact:
    key = ExpertStateKey(layer, expert)
    return ExpertStateArtifact.create(
        run_id="b1" * 16,
        membership_epoch=0,
        key=key,
        kind="keyframe",
        codec="federated-relora-state-v2",
        base_version=-1,
        new_version=version,
        update_id=f"catchup-{layer}-{expert}-v{version}",
        source_step=0,
        activation_step=0,
        base_checksum="",
        new_checksum=f"sum-{layer}-{expert}-v{version}",
        payload=b"\x01" * 16,
    )


def _run_catchup(num_experts: int, max_prepare_pending: int, *, max_steps: int = 100) -> tuple[int, int]:
    """Return (steps_to_install_all, max_installed_in_one_step)."""
    keys = [ExpertStateKey(i // 16, i % 16) for i in range(num_experts)]
    active_v = {k: 0 for k in keys}
    active_cs = {k: "sum-v0" for k in keys}
    cfg = FederatedReLoRAControllerConfig(
        evidence_bytes_per_step=16 << 20,
        state_bytes_per_step=32 << 20,
        activation_delay_steps=1,
        max_prepare_pending=max_prepare_pending,
    )
    recv = AsyncExpertStateReceiver(
        active_versions=active_v,
        active_checksums=active_cs,
        prepare=lambda art: art.manifest.new_checksum,
        apply=lambda _prep: None,
        is_ready=lambda _v: True,
        max_pending=cfg.max_prepare_pending,
        max_apply_per_poll=256,
    )
    try:
        for k in keys:
            assert recv.stage(_dummy_artifact(k.layer_index, k.expert_id, version=1))
        installed_total = 0
        max_per_step = 0
        steps = 0
        for step in range(1, max_steps + 1):
            # Give the background prepare thread a brief moment to complete queued work
            # (mirroring one training step running concurrently with prepare).
            if step > 1:
                deadline = time.monotonic() + 2.0
                while recv.transport.pending_count > 0 and time.monotonic() < deadline:
                    if all(t.future.done() for t in recv.transport._pending.values()):
                        break
                    time.sleep(0.002)
            done = recv.poll(completed_step=step, training_step=step)
            installed_total += len(done)
            max_per_step = max(max_per_step, len(done))
            steps = step
            if installed_total >= num_experts:
                break
        assert installed_total == num_experts, f"only installed {installed_total}/{num_experts}"
        return steps, max_per_step
    finally:
        recv.close()


def test_sealed_max_prepare_pending_validation_policy_and_template():
    """max_prepare_pending must be a validated ALLOWED key in expert_lane_config, default-safe
    when absent, and sealed to 32 in the production template."""
    # Default-safe: absent by default on scale_1k_expert_lane_config()
    base_cfg = scale_1k_expert_lane_config()
    assert "max_prepare_pending" not in base_cfg
    assert FederatedReLoRAControllerConfig(
        evidence_bytes_per_step=16 << 20, state_bytes_per_step=32 << 20
    ).max_prepare_pending == 2

    # Valid sealed value accepted
    cfg32 = scale_1k_expert_lane_config(max_prepare_pending=32)
    assert cfg32["max_prepare_pending"] == 32
    assert validate_expert_lane_config(cfg32)["max_prepare_pending"] == 32

    # Out-of-range values refused fail-closed
    for bad in (0, -1, 257, True, "32"):
        bad_cfg = dict(cfg32, max_prepare_pending=bad)
        with pytest.raises(DynError):
            validate_expert_lane_config(bad_cfg)

    # Policy row is ALLOWED
    row = PP.classify_key("expert_lane_config.max_prepare_pending")
    assert row.policy_class == PP.PolicyClass.ALLOWED, row

    # Production template seals max_prepare_pending = 32
    tmpl = PC.build_template(
        "fine3_p2_e8_k2_d128_cpu",
        tokens_per_step=16384,
        physical_inner_lr_ppm=None,
        checkpoint_min_free_gib=None,
        checkpoint_free=True,
    )
    elc = tmpl["legacy_trunk_home"]["expert_lane_config"]
    assert elc.get("max_prepare_pending") == 32, elc


def test_late_learner_catchup_bounded_steps_without_starving_training():
    """Raising max_prepare_pending from 2 to 32 cuts catch-up steps for 64 experts by ~16x
    while strictly bounding per-step installs to <= max_prepare_pending."""
    steps_2, peak_2 = _run_catchup(64, max_prepare_pending=2, max_steps=64)
    steps_32, peak_32 = _run_catchup(64, max_prepare_pending=32, max_steps=16)

    assert peak_2 <= 2
    assert steps_2 >= 32, f"expected >=32 steps at max_prepare_pending=2, got {steps_2}"
    assert peak_32 <= 32, f"exceeded per-step bound: {peak_32}"
    assert peak_32 >= 16, f"expected parallel catch-up batching, got peak {peak_32}"
    assert steps_32 <= 4, f"expected <=4 steps at max_prepare_pending=32, got {steps_32}"


def _prod_worker(tmp_path: Path, monkeypatch) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(
        open_fleet_sparse_fold=True,
        poll_auth=True,
        owner_host_slots=2,
        owner_host_fold_lean=True,
        sample_k=0,
    )
    ro = {
        "run_id": "c7" * 16,
        "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
        "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg},
    }
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=0, term=1, state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / "work"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
        folds_per_pass=1,
    ))
    w.build()
    w.replay_journal()
    w.journal.open_for_append()
    return w


def test_idle_health_does_not_mask_policy_uncommitted_or_open_fold_txn(tmp_path: Path, monkeypatch):
    """Review check: _keep_idle_experts_healthy must not mask policy_uncommitted or open fold transactions."""
    w = _prod_worker(tmp_path, monkeypatch)
    try:
        k0 = ExpertStateKey(0, 0)
        k1 = ExpertStateKey(0, 1)
        w.step = 10
        w._keep_idle_experts_healthy()
        assert w.controller._key_recovery()[k0].last_step == 10
        assert w.controller._key_recovery()[k1].last_step == 10

        # 1. Open fold transaction on k0 must not be refreshed, while idle k1 still is.
        monkeypatch.setattr(w.controller, "_open_fold_transactions", lambda: (k0,))
        w.step = 50
        w._keep_idle_experts_healthy()
        assert w.controller._key_recovery()[k0].last_step == 10, "open fold txn was masked as healthy"
        assert w.controller._key_recovery()[k1].last_step == 50

        # 2. Uncommitted fold policy must pause idle refresh for every key.
        monkeypatch.setattr(w.controller, "_open_fold_transactions", lambda: ())
        monkeypatch.setattr(w.controller, "fold_policy_ready", lambda _step: False)
        w.step = 90
        w._keep_idle_experts_healthy()
        assert w.controller._key_recovery()[k1].last_step == 50, "policy_uncommitted was masked as healthy"
    finally:
        w.controller.close()
        w.journal.close()


def test_slot_status_always_exposes_quarantine_fenced_admitted_and_unchanged_digest(tmp_path: Path, monkeypatch):
    """slot_NNNN.status.json must explicitly expose quarantine_evidence_fenced (even at 0),
    evidence_admitted, and unchanged_digest_versions."""
    w = _prod_worker(tmp_path, monkeypatch)
    try:
        # Initial status (before any evidence or rekeys): keys must exist and be 0.
        w._write_status()
        st0 = json.loads(w.status_path.read_text(encoding="utf-8"))
        assert "quarantine_evidence_fenced" in st0, f"missing top-level quarantine_evidence_fenced: {sorted(st0)}"
        assert st0["quarantine_evidence_fenced"] == 0.0
        assert st0["evidence_admitted"] == 0
        assert st0["unchanged_digest_versions"] == 0

        # Mint a rekey (unchanged digest) and verify unchanged_digest_versions increments.
        w.bridge.encode_keyframe(ExpertStateKey(0, 0).wire_key, reason="test-unchanged-digest")
        w._write_status()
        st1 = json.loads(w.status_path.read_text(encoding="utf-8"))
        assert st1["unchanged_digest_versions"] == 1
        assert st1["keyframe_version_steps"] == 1

        # Admit one valid evidence row on expert 2 (local j=1) and verify evidence_admitted increments.
        st_e2 = w._state(0, w.owned[1])
        width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
        vec = torch.full((width,), 0.25, dtype=torch.bfloat16)
        art = encode_federated_head_evidence(
            vec, run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(0, w.owned[1]),
            composer_id=16384, base_version=0, base_checksum=st_e2.checksum,
            snapshot_sequence=1, source_step=1, assignment_count=100, total_assignment_count=100,
            codec=w.policy.evidence_codec, semantics=w.policy.evidence_semantics,
            adapter_scaling=w.adapter_scaling,
        ).artifact
        disp = str(EOH._ControllerView(w).receive_evidence(16384, art)).lower()
        assert "admitted" in disp
        w._write_status()
        st2 = json.loads(w.status_path.read_text(encoding="utf-8"))
        assert st2["evidence_admitted"] == 1
    finally:
        w.controller.close()
        w.journal.close()
