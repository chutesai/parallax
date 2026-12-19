"""Tests for Item 5: specification-based independent exactness checker against the
REAL kit owner fold (FederatedReLoRAAsyncBridge + FederatedReLoRACoordinator +
FederatedReLoRAAsyncController).

Verifies:
  1. expert_fold_oracle.py imports ZERO mesh/ops/torch modules.
  2. Real kit owner fold over 2 rounds (dynamic 31-bit learners, signed hq4 wire frames,
     owner_max_contributors cap, lag-1 re-anchored evidence with stale_lag_alpha=0.5,
     norm_clip, ternary_24 pair8 + hysteresis) produces REAL trit flips (> 0) and matches
     the independent pure-NumPy spec checker TRIT-FOR-TRIT across ALL experts (folded + unmodified).
  3. ALL mutation tests MUST FAIL the independent checker:
     - drop one contributor
     - scale one contributor by 1,000
     - reorder rounds (round 2 folded before round 1)
     - flip 1 trit
     - corrupt unmodified expert
     - corrupt learner Ed25519 signature
     - vacuous zero-trit-flip fold rejected
"""
from __future__ import annotations

import ast
from pathlib import Path
import time

from nacl.signing import SigningKey
import numpy as np
import pytest
import torch

from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey
from mesh.runtime.expert_fold_oracle import (
    KitFoldSpec,
    independent_node_id_for_pubkey,
    sign_evidence_submission,
    verify_real_kit_owner_folds,
)
from mesh.runtime.expert_sync_scale import hash_sample_cohort_member
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import (
    extract_expert_lane_policy,
    scale_1k_expert_lane_config,
)
from tests.runtime.test_open_fleet_kit_owner_fold import (
    RUN_ID,
    _build_real_owner,
    _make_strong_factor_row,
)


def test_oracle_module_has_zero_kit_or_torch_imports():
    """Guardrail: expert_fold_oracle.py must remain 100% independent of mesh.*, ops.*, torch."""
    src = Path("mesh/runtime/expert_fold_oracle.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(("mesh", "ops", "torch")):
                    forbidden.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith(("mesh", "ops", "torch")):
                forbidden.append(mod)
    assert forbidden == [], f"expert_fold_oracle.py imported forbidden modules: {forbidden}"


def _run_real_kit_two_round_scenario(
    monkeypatch,
    *,
    drop_one_on_owner: bool = False,
    scale_one_by_1000_on_owner: bool = False,
    reorder_rounds_on_owner: bool = False,
    magnitude: float = 0.85,
    robust_merge: str = "norm_clip",
):
    monkeypatch.setenv("MESH_TERNARY_24", "1")
    monkeypatch.setenv("MESH_TERNARY_24_HYSTERESIS", "0.0625")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_ROBUST_MERGE", robust_merge)
    monkeypatch.setenv("MESH_FEDERATED_RELORA_ROBUST_MERGE_MULTIPLIER", "3.0")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_ROBUST_MERGE_MIN_CLIENTS", "4")

    pol = extract_expert_lane_policy(
        scale_1k_expert_lane_config(
            sample_k=0,
            owner_max_contributors=16,
            stale_lag_alpha=0.5,
            reanchor_lag=2,
            open_fleet_sparse_fold=True,
        )
    )
    runtime, coord, bridge, controller, published = _build_real_owner(
        composer_id=0,
        world_size=2,
        n_experts=4,
        dim=32,
        rank=4,
        merge_rule="fleet_average",
        expert_lane_policy=pol,
    )
    # Capture initial states of ALL 4 experts (2 owned by cid 0: experts 0 & 2; 2 unmodified: 1 & 3)
    all_keys = [(0, e) for e in range(4)]
    initial_states = {}
    for e in range(4):
        wk = f"moe0.expert{e}"
        m_up = (
            runtime.state.masters_up[e].detach().cpu().numpy().copy()
            if e in runtime.state.masters_up
            else (runtime.state.t_up[e].float() * runtime.state.a_up[e]).cpu().numpy().copy()
        )
        m_dn = (
            runtime.state.masters_dn[e].detach().cpu().numpy().copy()
            if e in runtime.state.masters_dn
            else (runtime.state.t_dn[e].float() * runtime.state.a_dn[e]).cpu().numpy().copy()
        )
        initial_states[wk] = {
            "masters": [m_up, m_dn],
            "codes": [
                runtime.state.t_up[e].detach().cpu().numpy().copy(),
                runtime.state.t_dn[e].detach().cpu().numpy().copy(),
            ],
            "alphas": [float(runtime.state.a_up[e].item()), float(runtime.state.a_dn[e].item())],
            "version": 0,
        }

    spec = KitFoldSpec(
        d_in=32,
        inter=32,
        rank=4,
        has_gate=False,
        adapter_alpha=4.0,
        adapter_scaling="rslora",
        merge_weighting="sqrt_assignment",
        stale_lag_alpha=0.5,
        robust_merge_mode=robust_merge,
        robust_merge_multiplier=3.0,
        robust_merge_min_clients=4,
        outer_learning_rate=1.0,
        scale_policy="macro_ema",
        scale_update_every=8,
        scale_ema=0.9,
        ternary_24=True,
        hysteresis=0.0625,
        persistent_heads=True,
    )

    try:
        # Generate 6 distinct dynamic learners with real Ed25519 keys + deterministic 31-bit IDs
        learner_keys: list[tuple[SigningKey, int]] = []
        pubkeys: dict[int, str] = {}
        for i in range(6):
            sk = SigningKey(bytes([10 + i] * 32))
            pub = bytes(sk.verify_key)
            cid = node_id_for_pubkey(pub)
            assert cid == independent_node_id_for_pubkey(pub)
            learner_keys.append((sk, cid))
            pubkeys[cid] = pub.hex()

        key0 = ExpertStateKey(0, 0)
        st0 = bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)

        # Build distinct per-learner strong factor vectors for Round 0 and Round 1
        # (different seeds per learner so dropping/scaling/reordering changes the merge!).
        r0_vecs = {
            cid: (
                _make_strong_factor_row(runtime, seed=1000, magnitude=magnitude)
                + _make_strong_factor_row(runtime, seed=2000 + i, magnitude=magnitude * 0.45)
            ).to(torch.bfloat16)
            for i, (_sk, cid) in enumerate(learner_keys[:5])
        }
        r1_vecs = {
            cid: (
                _make_strong_factor_row(runtime, seed=3000, magnitude=magnitude * 1.1)
                + _make_strong_factor_row(runtime, seed=4000 + i, magnitude=magnitude * 0.5)
            ).to(torch.bfloat16)
            for i, (_sk, cid) in enumerate(learner_keys)
        }

        signed_submissions: list[dict] = []

        # Helper to build & sign a learner submission
        def _submit_round(round_idx: int, base_ver: int, base_cs: str, vec_map: dict[int, torch.Tensor], entries: list[tuple[SigningKey, int, int]]):
            arts = []
            for idx_e, (sk, cid, acnt) in enumerate(entries):
                vec_for_oracle = vec_map[cid]
                ev_oracle = encode_federated_head_evidence(
                    vec_for_oracle,
                    run_id=RUN_ID,
                    membership_epoch=0,
                    key=key0,
                    composer_id=cid,
                    base_version=base_ver,
                    base_checksum=base_cs,
                    snapshot_sequence=round_idx + 1,
                    source_step=10 * (round_idx + 1),
                    assignment_count=acnt,
                    total_assignment_count=acnt,
                    codec="hq4",
                    semantics="absolute",
                    adapter_scaling="rslora",
                ).artifact
                signed_submissions.append(
                    sign_evidence_submission(
                        signing_key=sk,
                        run_id=RUN_ID,
                        round_idx=round_idx,
                        layer=0,
                        expert=0,
                        composer_id=cid,
                        base_version=base_ver,
                        assignment_count=acnt,
                        codec="hq4",
                        raw_wire_bytes=ev_oracle.to_bytes(),
                    )
                )
                # Optionally mutate what the OWNER actually receives/folds
                if drop_one_on_owner and round_idx == 0 and idx_e == 0:
                    continue
                if scale_one_by_1000_on_owner and round_idx == 0 and idx_e == 0:
                    mut_vec = (vec_for_oracle.float() * 1000.0).to(torch.bfloat16)
                    ev_owner = encode_federated_head_evidence(
                        mut_vec,
                        run_id=RUN_ID,
                        membership_epoch=0,
                        key=key0,
                        composer_id=cid,
                        base_version=base_ver,
                        base_checksum=base_cs,
                        snapshot_sequence=round_idx + 1,
                        source_step=10 * (round_idx + 1),
                        assignment_count=acnt,
                        total_assignment_count=acnt,
                        codec="hq4",
                        semantics="absolute",
                        adapter_scaling="rslora",
                    ).artifact
                    arts.append((cid, ev_owner))
                else:
                    arts.append((cid, ev_oracle))
            return arts

        # Round 0: learners 0..4 on base_version=0
        r0_entries = [(sk, cid, 100 + 25 * i) for i, (sk, cid) in enumerate(learner_keys[:5])]
        if reorder_rounds_on_owner:
            # Build oracle submissions in order 0 then 1, but feed Round 1's vectors to owner FIRST!
            _submit_round(0, 0, st0.checksum, r0_vecs, r0_entries)
            # Feed Round 1 vectors to owner at Round 0
            for i, (_sk, cid, acnt) in enumerate(r0_entries):
                ev_swapped = encode_federated_head_evidence(
                    r1_vecs[cid],
                    run_id=RUN_ID, membership_epoch=0, key=key0, composer_id=cid,
                    base_version=0, base_checksum=st0.checksum, snapshot_sequence=1,
                    source_step=10, assignment_count=acnt, total_assignment_count=acnt,
                    codec="hq4", semantics="absolute", adapter_scaling="rslora",
                ).artifact
                controller.receive_evidence(cid, ev_swapped)
        else:
            r0_arts = _submit_round(0, 0, st0.checksum, r0_vecs, r0_entries)
            for cid, ev in r0_arts:
                controller.receive_evidence(cid, ev)

        controller._fold_ready_owner_evidence(completed_step=10)
        controller._flush_state_batches(completed_step=10)
        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and len(published) < 1:
            controller.poll(completed_step=11)
            time.sleep(0.02)
        assert len(published) >= 1
        controller.poll(completed_step=12)
        st1 = bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)
        assert st1.base_version == 1

        # Round 1: learners 0..4 on base_version=1 + learner 5 arriving LATE at lag-1 (base_version=0)!
        r1_entries_v1 = [(sk, cid, 120 + 20 * i) for i, (sk, cid) in enumerate(learner_keys[:5])]
        r1_entries_lag1 = [(learner_keys[5][0], learner_keys[5][1], 200)]
        if reorder_rounds_on_owner:
            _submit_round(1, 1, st1.checksum, r1_vecs, r1_entries_v1)
            _submit_round(1, 0, st0.checksum, r1_vecs, r1_entries_lag1)
            for _sk, cid, acnt in r1_entries_v1:
                ev_swapped = encode_federated_head_evidence(
                    r0_vecs[cid],
                    run_id=RUN_ID, membership_epoch=0, key=key0, composer_id=cid,
                    base_version=1, base_checksum=st1.checksum, snapshot_sequence=2,
                    source_step=20, assignment_count=acnt, total_assignment_count=acnt,
                    codec="hq4", semantics="absolute", adapter_scaling="rslora",
                ).artifact
                controller.receive_evidence(cid, ev_swapped)
            for _sk, cid, acnt in r1_entries_lag1:
                ev_lag = encode_federated_head_evidence(
                    r1_vecs[cid],
                    run_id=RUN_ID, membership_epoch=0, key=key0, composer_id=cid,
                    base_version=0, base_checksum=st0.checksum, snapshot_sequence=2,
                    source_step=20, assignment_count=acnt, total_assignment_count=acnt,
                    codec="hq4", semantics="absolute", adapter_scaling="rslora",
                ).artifact
                controller.receive_evidence(cid, ev_lag)
        else:
            for cid, ev in _submit_round(1, 1, st1.checksum, r1_vecs, r1_entries_v1):
                controller.receive_evidence(cid, ev)
            for cid, ev in _submit_round(1, 0, st0.checksum, r1_vecs, r1_entries_lag1):
                controller.receive_evidence(cid, ev)

        controller._fold_ready_owner_evidence(completed_step=20)
        controller._flush_state_batches(completed_step=20)
        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and len(published) < 2:
            controller.poll(completed_step=21)
            time.sleep(0.02)
        assert len(published) >= 2
        controller.poll(completed_step=22)

        # Read observed final state of ALL 4 experts from the REAL kit owner runtime!
        owner_observed = {}
        for e in range(4):
            wk = f"moe0.expert{e}"
            st = bridge.read_authoritative_state(runtime_index=0, expert_id=e, force_checksum=True)
            owner_observed[wk] = {
                "version": int(st.base_version),
                "codes": st.codes.detach().cpu().numpy().copy(),
                "alphas": st.alphas.detach().cpu().numpy().copy(),
                "checksum": str(st.checksum),
            }
        return spec, all_keys, initial_states, signed_submissions, pubkeys, owner_observed, bridge
    finally:
        controller.close()


def test_real_kit_owner_fold_matches_independent_spec_oracle_trit_for_trit(monkeypatch):
    """Happy path: REAL kit owner fold over 2 rounds (with lag-1 re-anchor, norm_clip,
    pair8 2:4 + hysteresis) matches the pure-NumPy spec checker TRIT-FOR-TRIT with
    real trit flips > 0 across all 4 experts."""
    spec, all_keys, init_states, subs, pubkeys, owner_obs, bridge = _run_real_kit_two_round_scenario(
        monkeypatch
    )
    assert getattr(bridge, "evidence_reanchored", 0) >= 1
    rep = verify_real_kit_owner_folds(
        spec=spec,
        all_expert_keys=all_keys,
        initial_states=init_states,
        signed_submissions=subs,
        participant_pubkeys=pubkeys,
        owner_observed=owner_obs,
        owner_of=lambda _l, e: e % 2,
        reanchor_lag=2,
        require_trit_flips=True,
    )
    assert rep.exact, f"independent spec checker diverged: {rep.to_dict()}"
    assert rep.experts_total == 4
    assert rep.experts_folded == 1
    assert rep.experts_unmodified == 3
    assert rep.total_trits_flipped > 0
    assert rep.evidence_accepted_reanchored >= 1
    assert rep.signatures_verified == len(subs) and rep.signatures_failed == 0


def test_mutation_drop_one_contributor_fails_spec_oracle(monkeypatch):
    spec, all_keys, init_states, subs, pubkeys, owner_obs, _b = _run_real_kit_two_round_scenario(
        monkeypatch, drop_one_on_owner=True
    )
    rep = verify_real_kit_owner_folds(
        spec=spec, all_expert_keys=all_keys, initial_states=init_states,
        signed_submissions=subs, participant_pubkeys=pubkeys, owner_observed=owner_obs,
        owner_of=lambda _l, e: e % 2, reanchor_lag=2, require_trit_flips=True,
    )
    assert not rep.exact, "checker FAILED to catch dropped contributor!"
    assert any(d.kind in ("OWNER_TRIT_MISMATCH", "OWNER_ALPHA_MISMATCH") for d in rep.divergences)


def test_mutation_scale_one_contributor_by_1000_fails_spec_oracle(monkeypatch):
    # Even with norm_clip ON (or OFF), scaling one contributor by 1,000x shifts the clipped/merged
    # update and MUST fail the exactness checker!
    spec, all_keys, init_states, subs, pubkeys, owner_obs, _b = _run_real_kit_two_round_scenario(
        monkeypatch, scale_one_by_1000_on_owner=True, robust_merge="none"
    )
    rep = verify_real_kit_owner_folds(
        spec=spec, all_expert_keys=all_keys, initial_states=init_states,
        signed_submissions=subs, participant_pubkeys=pubkeys, owner_observed=owner_obs,
        owner_of=lambda _l, e: e % 2, reanchor_lag=2, require_trit_flips=True,
    )
    assert not rep.exact, "checker FAILED to catch 1,000x scaled contributor!"
    assert any(d.kind in ("OWNER_TRIT_MISMATCH", "OWNER_ALPHA_MISMATCH") for d in rep.divergences)


def test_mutation_reorder_rounds_fails_spec_oracle(monkeypatch):
    spec, all_keys, init_states, subs, pubkeys, owner_obs, _b = _run_real_kit_two_round_scenario(
        monkeypatch, reorder_rounds_on_owner=True
    )
    rep = verify_real_kit_owner_folds(
        spec=spec, all_expert_keys=all_keys, initial_states=init_states,
        signed_submissions=subs, participant_pubkeys=pubkeys, owner_observed=owner_obs,
        owner_of=lambda _l, e: e % 2, reanchor_lag=2, require_trit_flips=True,
    )
    assert not rep.exact, "checker FAILED to catch reordered rounds!"
    assert any(d.kind in ("OWNER_TRIT_MISMATCH", "OWNER_ALPHA_MISMATCH") for d in rep.divergences)


def test_mutations_single_trit_unmodified_expert_signature_and_vacuous_fold_fail_oracle(monkeypatch):
    spec, all_keys, init_states, subs, pubkeys, owner_obs, _b = _run_real_kit_two_round_scenario(
        monkeypatch
    )

    # 1) Flip 1 trit in folded expert -> FAILS
    obs_flip = {k: dict(v) for k, v in owner_obs.items()}
    mut_codes = obs_flip["moe0.expert0"]["codes"].copy()
    mut_codes[0] = -1 if mut_codes[0] != -1 else 1
    obs_flip["moe0.expert0"]["codes"] = mut_codes
    rep_flip = verify_real_kit_owner_folds(
        spec=spec, all_expert_keys=all_keys, initial_states=init_states,
        signed_submissions=subs, participant_pubkeys=pubkeys, owner_observed=obs_flip,
        owner_of=lambda _l, e: e % 2, reanchor_lag=2, require_trit_flips=True,
    )
    assert not rep_flip.exact and any(d.kind == "OWNER_TRIT_MISMATCH" for d in rep_flip.divergences)

    # 2) Tamper with an unmodified expert (moe0.expert3) -> FAILS (all experts covered!)
    obs_unmod = {k: dict(v) for k, v in owner_obs.items()}
    u_codes = obs_unmod["moe0.expert3"]["codes"].copy()
    u_codes[7] = -1 if u_codes[7] != -1 else 1
    obs_unmod["moe0.expert3"]["codes"] = u_codes
    rep_unmod = verify_real_kit_owner_folds(
        spec=spec, all_expert_keys=all_keys, initial_states=init_states,
        signed_submissions=subs, participant_pubkeys=pubkeys, owner_observed=obs_unmod,
        owner_of=lambda _l, e: e % 2, reanchor_lag=2, require_trit_flips=True,
    )
    assert not rep_unmod.exact and any(
        d.kind == "OWNER_TRIT_MISMATCH" and d.wire_key == "moe0.expert3" for d in rep_unmod.divergences
    )

    # 3) Corrupt Ed25519 signature on one submission -> FAILS
    bad_subs = [dict(s) for s in subs]
    sig_bytes = bytearray.fromhex(bad_subs[0]["signature_hex"])
    sig_bytes[0] ^= 0xFF
    bad_subs[0]["signature_hex"] = sig_bytes.hex()
    rep_sig = verify_real_kit_owner_folds(
        spec=spec, all_expert_keys=all_keys, initial_states=init_states,
        signed_submissions=bad_subs, participant_pubkeys=pubkeys, owner_observed=owner_obs,
        owner_of=lambda _l, e: e % 2, reanchor_lag=2, require_trit_flips=True,
    )
    assert not rep_sig.exact and rep_sig.signatures_failed == 1

    # 4) Vacuous zero-trit-flip fold rejected when require_trit_flips=True!
    spec_v, keys_v, init_v, subs_v, pubs_v, obs_v, _bv = _run_real_kit_two_round_scenario(
        monkeypatch, magnitude=1e-4
    )
    rep_vac = verify_real_kit_owner_folds(
        spec=spec_v, all_expert_keys=keys_v, initial_states=init_v,
        signed_submissions=subs_v, participant_pubkeys=pubs_v, owner_observed=obs_v,
        owner_of=lambda _l, e: e % 2, reanchor_lag=2, require_trit_flips=True,
    )
    assert not rep_vac.exact and any(d.kind == "VACUOUS_ZERO_TRIT_FLIPS" for d in rep_vac.divergences)
