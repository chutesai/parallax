"""Regression tests for dedicated owner slot idle quarantine (a hardware run zero-fold defect).

When trusted owner hosting is sealed without a fold window (the production profile), a slot
worker advances its own synthetic step clock while idle. Without idle-expert health refresh,
the kit's recovery ladder quarantines every idle expert (reason=no_evidence_window) and mints
fence keyframes (v1, v2, ...), after which receive_evidence() hard-fences learners' v0 evidence
as EvidenceDisposition.DUPLICATE (quarantine_evidence_fenced -> owner_evidence_refused_replay /
evidence_batch_zero_admit), leaving folds_total == 0.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_hosts as OH
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.expert_fold_oracle import KitFoldSpec
from mesh.runtime.expert_owner_host_check import check_folds_from_journal_rows, codes_hash, genesis_state
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config

SLOTS = 2
SLOT = 0
WIRE_EXPERT = 0


def _prod_worker(tmp_path: Path, monkeypatch, *, quorum: int = 1, lean: bool = True) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(
        open_fleet_sparse_fold=True,
        poll_auth=True,
        owner_host_slots=SLOTS,
        owner_host_fold_lean=lean,
        sample_k=0,
    )
    if quorum != 1:
        cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = str(int(quorum))
    ro = {
        "run_id": "a5" * 16,
        "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
        "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg},
    }
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=1, state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / "work"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
        folds_per_pass=1,
    ))
    w.build()
    w.replay_journal()
    w.journal.open_for_append()
    return w


def _evidence(w: EOH.SlotWorker, *, cid: int, version: int, seq: int, expert: int = WIRE_EXPERT, assignments: int = 100):
    key = ExpertStateKey(0, expert)
    st = w._state(0, expert)
    width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
    gen = torch.Generator().manual_seed(cid * 31 + version * 13 + seq * 7)
    vec = (torch.randn(width, generator=gen) * 0.5).to(torch.bfloat16)
    return encode_federated_head_evidence(
        vec, run_id=w.run_id, membership_epoch=0, key=key, composer_id=cid, base_version=version,
        base_checksum=st.checksum, snapshot_sequence=seq, source_step=seq, assignment_count=assignments,
        total_assignment_count=assignments, codec=w.policy.evidence_codec, semantics=w.policy.evidence_semantics,
        adapter_scaling=w.adapter_scaling,
    ).artifact


def _offer(w: EOH.SlotWorker, art) -> str:
    return str(EOH._ControllerView(w).receive_evidence(int(art.manifest.composer_id), art)).lower()


def _idle_for_many_steps(w: EOH.SlotWorker, *, rounds: int = 12) -> None:
    """Advance the slot worker's synthetic step clock past the quarantine threshold while idle."""
    t0 = time.time()
    for i in range(1, rounds + 1):
        w.step += 60
        w._drive()
        w.controller._sweep_key_recovery(w.step, now=t0 + 61.0 * i)
        w._drive()


def _drive_until_fold(w: EOH.SlotWorker, target_folds: int, timeout_s: float = 20.0) -> None:
    dl = time.monotonic() + timeout_s
    bumped = time.monotonic()
    while time.monotonic() < dl and len(w.folds) < target_folds:
        w._drive()
        if time.monotonic() - bumped >= 0.2:
            w.step += 1
            bumped = time.monotonic()
        time.sleep(0.01)


def test_idle_owner_slot_without_fold_window_does_not_quarantine_and_folds_v0_evidence(tmp_path: Path, monkeypatch):
    """Production profile (no fold_window): an idle owner slot must stay healthy at v0 with zero
    fence keyframes so a learner joining later can fold v0 evidence and pass check-folds."""
    w = _prod_worker(tmp_path, monkeypatch, quorum=1, lean=True)
    try:
        assert w.window is None
        _idle_for_many_steps(w)
        states = {str(k.wire_key): r.state for k, r in w.controller._key_recovery().items()}
        assert w.rekeys == [], f"spurious idle rekeys minted: {w.rekeys[:5]}"
        assert all(s == "HEALTHY" for s in states.values()), states
        assert all(int(w._state(0, e, checksum=False).base_version) == 0 for e in w.owned)

        # Learner finishes cold join holding genesis v0 and sends signed v0 evidence.
        art = _evidence(w, cid=16384, version=0, seq=1, expert=WIRE_EXPERT)
        disp = _offer(w, art)
        assert "admitted" in disp, f"expected admitted, got {disp!r}"
        assert float(w.controller._metrics.get("quarantine_evidence_fenced", 0.0)) == 0.0

        _drive_until_fold(w, 1)
        assert len(w.folds) == 1
        assert w.folds[0]["wire_key"] == f"moe0.expert{WIRE_EXPERT}"
        assert w.folds[0]["new_version"] == 1
        assert w.folds[0]["contributors"] == [16384]
        w.settle(max_wait_s=5.0)
        assert int(w._state(0, WIRE_EXPERT).base_version) == 1

        # Exact independent fold check on the recorded journal entry.
        entries = w.journal.read_all()
        assert len(entries) == 1 and not entries[0].get("rekey")
        wk = f"moe0.expert{WIRE_EXPERT}"
        env = w.elc.get("env") or {}
        spec = KitFoldSpec(
            d_in=w.shape["d_in"], inter=w.shape["inter"], rank=w.shape["rank"], has_gate=False,
            adapter_alpha=float(w.adapter_alpha), adapter_scaling=str(w.adapter_scaling),
            merge_weighting=str(env.get("MESH_FEDERATED_RELORA_MERGE_WEIGHTING", "sqrt_assignment")),
            stale_lag_alpha=float(w.policy.stale_lag_alpha),
            robust_merge_mode=str(env.get("MESH_FEDERATED_RELORA_ROBUST_MERGE", "none")),
            robust_merge_multiplier=float(env.get("MESH_FEDERATED_RELORA_ROBUST_MERGE_MULTIPLIER", "3") or 3),
            robust_merge_min_clients=int(env.get("MESH_FEDERATED_RELORA_ROBUST_MERGE_MIN_CLIENTS", "4") or 4),
            outer_learning_rate=1.0, scale_policy="macro_ema", scale_update_every=8, scale_ema=0.9,
            ternary_24=str(env.get("MESH_TERNARY_24", "0")) == "1",
            hysteresis=float(env.get("MESH_TERNARY_24_HYSTERESIS", "0") or 0.0), persistent_heads=True,
        )
        final: dict = {}
        states, rep = check_folds_from_journal_rows(
            spec=spec, keys=[(0, WIRE_EXPERT)], journal_by_key={wk: entries},
            first_version=lambda layer, expert: genesis_state(layer, expert, w.shape["inter"], w.shape["d_in"]),
            reanchor_lag=int(w.policy.reanchor_lag), final=final,
        )
        assert rep["folds_recomputed"] == 1 and rep["divergences"] == [], rep
        assert rep["parameters_changed"] > 0, rep
        owner_codes = [w.runtimes[0].state.t_up[0].detach().cpu().numpy(),
                       w.runtimes[0].state.t_dn[0].detach().cpu().numpy()]
        assert codes_hash(states[wk][1][0]) == codes_hash(owner_codes)
    finally:
        w.controller.close()
        w.journal.close()


def test_idle_health_preserves_quarantine_for_genuinely_stuck_expert_without_fold_window(tmp_path: Path, monkeypatch):
    """Fixing idle experts must NOT mask a key that actually has stuck pending rows or local failures."""
    w = _prod_worker(tmp_path, monkeypatch, quorum=1, lean=True)
    try:
        assert w.window is None
        # Force moe0.expert0 to hold a row that cannot fold (assignment_minimum unmet).
        rt0 = w.runtimes[0]
        rt0.config = replace(rt0.config, fold_min_global_assignments=1000, fold_max_staleness_steps=0)
        art = _evidence(w, cid=16384, version=0, seq=1, expert=WIRE_EXPERT, assignments=10)
        assert "admitted" in _offer(w, art)
        stuck_local = ExpertStateKey(0, 0)
        idle_local = ExpertStateKey(0, 1)

        _idle_for_many_steps(w)
        rec_stuck = w.controller._key_recovery().get(stuck_local)
        rec_idle = w.controller._key_recovery().get(idle_local)
        assert rec_stuck is not None and rec_stuck.state == "QUARANTINED", rec_stuck
        assert rec_idle is not None and rec_idle.state == "HEALTHY", rec_idle
        assert int(w._state(0, w.owned[1], checksum=False).base_version) == 0

        # A stale v0 row offered to the genuinely quarantined key is fenced and reported in status.
        stale = _evidence(w, cid=16385, version=0, seq=1, expert=WIRE_EXPERT, assignments=100)
        assert "duplicate" in _offer(w, stale)
        assert float(w.controller._metrics.get("quarantine_evidence_fenced", 0.0)) >= 1.0
        w._write_status()
        status = json.loads(w.status_path.read_text(encoding="utf-8"))
        assert float(status["refusals"].get("quarantine_evidence_fenced", 0.0)) >= 1.0, status["refusals"]
    finally:
        w.controller.close()
        w.journal.close()
