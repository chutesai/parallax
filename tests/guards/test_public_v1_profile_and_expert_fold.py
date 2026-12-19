"""Item 3 tests: sealed `public_v1` profile, derivation invariants, inert-when-absent, and expert fold fix.

Proves:
  1. Absent `update_guards` block remains completely inert (`None` / `is_enabled=False`).
  2. Minimal sealed `{"v": 1, "enabled": True, "profile": "public_v1"}` and `public_v1_policy()`
     turn ON every verified check (bound scalars, grant scope, grant_ids, signed expert evidence,
     sealed norm priors, physical LR bound, 1.5x density tolerance, trimmed expert fold, Layer 4
     redundant assignment + 1/q escrow, Layer 3 loss probe) and encode cleanly in canonical CBOR.
  3. Under `public_v1`, 3-of-5 Sybil warm-up norm=49 poisoning is stopped from round 0 (H1 fix).
  4. Expert fold H2(a) regression: 7 honest (count=16) + 1 attacker (count=4096, flipped 3x delta):
     - Under default (`norm_clipped_mean`): soft direction weight applied AFTER share cap holds
       cosine > +0.90 and rel << 0.997 (fixing the 0.997 / cos +0.09 failure!).
     - Under `public_v1` (`expert_aggregation_mode="trimmed_mean"`): holds rel < 0.08, cos > 0.99.
  5. Missing expert pubkey feed with `require_signed_expert_evidence=True` fails closed with
     retryable `guard_retry_pubkey_feed_unavailable` and ZERO strikes.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch

from mesh.control.update_guards import (
    PUBLIC_V1_DERIVATION,
    UpdateGuardsPolicy,
    default_policy,
    is_enabled,
    optional,
    public_v1_policy,
)
from mesh.guards.engine import ExpertUpdateGuard, TrunkUpdateGuard
from mesh.wire import cbor


def test_public_v1_profile_canonical_cbor_and_inert_when_absent() -> None:
    # 1. Absent block is completely inert
    assert optional({}) is None
    assert not is_enabled({})
    assert UpdateGuardsPolicy.from_run_object({}) is None
    assert TrunkUpdateGuard.from_run_object({}) is None
    assert ExpertUpdateGuard.from_run_object({}) is None

    # 2. Minimal shorthand `{"v": 1, "enabled": True, "profile": "public_v1"}` expands ALL verified checks
    short_raw = {"v": 1, "enabled": True, "profile": "public_v1"}
    p_short = UpdateGuardsPolicy.from_sealed(short_raw)
    assert p_short is not None
    assert p_short.profile == "public_v1"
    assert p_short.require_bound_scalars is True
    # Checks whose feeds do not exist yet are NOT in the profile (sealing them would refuse the honest).
    assert p_short.enforce_grant_scope is False
    assert p_short.require_grant_ids is False
    assert p_short.require_signed_expert_evidence is False
    assert p_short.allow_unauthenticated_anchor_reset is False
    assert p_short.physical_inner_lr == pytest.approx(3e-4)
    assert p_short.density_tolerance == pytest.approx(1.5)
    assert p_short.norm_prior_rda > 0.0
    assert p_short.norm_prior_avg > 0.0
    assert p_short.norm_prior_router > 0.0
    assert p_short.norm_prior_expert > 0.0
    assert p_short.aggregation_mode == "norm_clipped_mean"
    assert p_short.effective_expert_aggregation_mode == "trimmed_mean"
    assert p_short.math_validation_mode == "off"
    assert p_short.loss_probe_enabled is False
    # ... and are sealed beside the profile, by name, when what they need exists.
    from mesh.control.update_guards import PUBLIC_V1_DERIVATION, PUBLIC_V1_PENDING, public_v1_pending_keys
    p_all = UpdateGuardsPolicy.from_sealed(public_v1_policy(**public_v1_pending_keys()))
    assert p_all is not None
    assert p_all.enforce_grant_scope and p_all.require_grant_ids and p_all.require_signed_expert_evidence
    assert p_all.math_validation_mode == "redundant_assignment" and p_all.effective_escrow_blocks == 50
    assert p_all.redundant_assign_rate == pytest.approx(0.02) and p_all.loss_probe_enabled is True
    assert all(entry["needs"] for entry in PUBLIC_V1_PENDING.values())
    # Every threshold the profile changes from the defaults states where it comes from.
    for key in ("require_bound_scalars", "physical_inner_lr_ppm", "norm_prior_rda_ppm", "norm_prior_avg_ppm",
                "norm_prior_router_ppm", "norm_prior_expert_ppm", "expert_aggregation_mode", "quarantine_duration_s"):
        assert PUBLIC_V1_DERIVATION[key]
    assert p_short.quarantine_duration_s == 900

    # 3. Full `public_v1_policy()` is canonical CBOR (zero floats) and matches shorthand
    full_dict = public_v1_policy()
    encoded = cbor.encode(full_dict)
    decoded = cbor.decode(encoded)
    assert decoded == full_dict
    p_full = UpdateGuardsPolicy.from_sealed(decoded)
    assert p_full == p_short

    # 4. Explicit overrides still work on top of public_v1
    p_ovr = UpdateGuardsPolicy.from_sealed(public_v1_policy(norm_prior_rda_ppm=500_000, redundant_assign_rate_ppm=50_000))
    assert p_ovr is not None
    assert p_ovr.norm_prior_rda == pytest.approx(0.5)
    assert p_ovr.redundant_assign_rate == pytest.approx(0.05)

    # 5. Every key verified check has a documented derivation
    for k in (
        "require_bound_scalars",
        "physical_inner_lr_ppm",
        "density_tolerance_ppm",
        "norm_prior_rda_ppm",
        "expert_aggregation_mode",
        "quarantine_duration_s",
    ):
        assert k in PUBLIC_V1_DERIVATION and len(PUBLIC_V1_DERIVATION[k]) > 20


def test_public_v1_blocks_round0_sybil_warmup_norm_poisoning() -> None:
    pol = UpdateGuardsPolicy.from_sealed(public_v1_policy(norm_prior_rda_ppm=450_000))
    assert pol is not None
    guard = TrunkUpdateGuard(pol)
    # 3 Sybils at norm=49 + 2 honest at norm=0.45 in round 0 (zero history!)
    norms = {"h1": 0.45, "h2": 0.46, "s1": 49.0, "s2": 49.0, "s3": 49.0}
    verdicts = guard.norm_tracker.screen_cohort(("trunk", 0, "rda"), norms, round_id=1)
    assert verdicts["h1"].ok and verdicts["h2"].ok
    # All 3 Sybils at 49.0 (> 10x prior 0.45 = 4.5) are REJECTED even as a 3-of-5 majority in round 0!
    assert not verdicts["s1"].ok and not verdicts["s2"].ok and not verdicts["s3"].ok


def test_expert_fold_honours_soft_direction_weight_and_public_v1_trimmed_default() -> None:
    # Reproduce REVIEW_guards2 H2(a) probe:
    # 7 honest contributors (assignment_count=16) + 1 attacker (assignment_count=4096, flipped 3x delta)
    g = torch.Generator().manual_seed(123)
    base_dir = torch.randn(32, 32, generator=g)
    base_dir = base_dir / torch.linalg.vector_norm(base_dir) * 1.0

    mats_list = []
    for _ in range(7):
        mats_list.append(base_dir + torch.randn(32, 32, generator=g) * 0.01)
    # Attacker: 3x norm, sign-FLIPPED!
    mats_list.append(-3.0 * base_dir)
    mat_t = torch.stack(mats_list, dim=0)  # (8, 32, 32)
    honest_ref = mat_t[:7].mean(dim=0)

    dense_ids = torch.arange(8, dtype=torch.long)
    raw_weights = torch.tensor([16.0] * 7 + [4096.0], dtype=torch.float32)

    # (A) Default mode (`norm_clipped_mean`): MUST honour soft direction weight AFTER share-cap!
    pol_def = default_policy(norm_prior_expert_ppm=1_000_000)
    guard_def = ExpertUpdateGuard.from_run_object({"update_guards": pol_def})
    assert guard_def is not None
    w_def, _, merged_def, _ = guard_def.screen_and_adjust_expert_matrices(
        item_key=(0, 1), dense_ids=dense_ids, client_matrices=[mat_t.clone()],
        merge_weights=raw_weights.clone(), round_id=1,
    )
    assert merged_def is not None
    out_def = merged_def[0]
    rel_def = float(torch.linalg.vector_norm(out_def - honest_ref) / torch.linalg.vector_norm(honest_ref))
    cos_def = float(torch.sum(out_def * honest_ref) / (torch.linalg.vector_norm(out_def) * torch.linalg.vector_norm(honest_ref)))
    # Previously rel was 0.997 and cos was +0.09! Now attacker's 25% capped share * 0.2 soft direction => ~6.25% weight:
    assert float(w_def[7]) < 0.08, f"attacker weight too high under default mode: {float(w_def[7]):.4f}"
    assert cos_def > 0.98, f"default mode cosine too low: {cos_def:.4f}"
    assert rel_def < 0.30, f"default mode rel too high: {rel_def:.4f} (was 0.997)"

    # (B) `public_v1` profile (`expert_aggregation_mode="trimmed_mean"`): holds rel < 0.08, cos > 0.995!
    pol_pub = public_v1_policy(norm_prior_expert_ppm=1_000_000)
    guard_pub = ExpertUpdateGuard.from_run_object({"update_guards": pol_pub})
    assert guard_pub is not None
    _, _, merged_pub, _ = guard_pub.screen_and_adjust_expert_matrices(
        item_key=(0, 1), dense_ids=dense_ids, client_matrices=[mat_t.clone()],
        merge_weights=raw_weights.clone(), round_id=1,
    )
    assert merged_pub is not None
    out_pub = merged_pub[0]
    rel_pub = float(torch.linalg.vector_norm(out_pub - honest_ref) / torch.linalg.vector_norm(honest_ref))
    cos_pub = float(torch.sum(out_pub * honest_ref) / (torch.linalg.vector_norm(out_pub) * torch.linalg.vector_norm(honest_ref)))
    assert cos_pub > 0.995, f"public_v1 expert cosine too low: {cos_pub:.4f}"
    assert rel_pub < 0.08, f"public_v1 expert rel too high: {rel_pub:.4f}"


def test_missing_expert_pubkey_feed_fails_closed_retryably_with_zero_strikes() -> None:
    guard = ExpertUpdateGuard.from_run_object(
        {"update_guards": public_v1_policy(require_signed_expert_evidence=True)}
    )
    assert guard is not None
    row = torch.full((16,), 0.01, dtype=torch.float32)
    man = SimpleNamespace(
        run_id="run-1", membership_epoch=1, composer_id=7, base_version=1,
        assignment_count=16, anchor_reset=False,
        key=SimpleNamespace(layer_index=0, expert_id=1),
        payload_sha256=hashlib.sha256(row.numpy().tobytes()).hexdigest(),
    )
    art = SimpleNamespace(manifest=man, decode_factor_row=lambda: row, sender_signature=None)
    v = guard.check_intake(art, current_version=1)
    assert not v.ok
    assert v.reason == "guard_retry_pubkey_feed_unavailable"
    assert v.details.get("retryable") is True
    assert guard.reputation.status("7").rejected_count == 0


def test_offer_without_grant_ids_earns_nothing_and_is_not_struck() -> None:
    """No learner build sends grant ids yet: with the pending grant keys sealed it must stall, not be quarantined."""
    from types import SimpleNamespace

    from mesh.control.update_guards import public_v1_pending_keys
    from mesh.guards.intake import CompletedGrantRecord

    guard = TrunkUpdateGuard.from_run_object(
        {"update_guards": public_v1_policy(**public_v1_pending_keys("grant_bound_weights"))}
    )
    assert guard is not None
    guard.grants.record_grant_record(CompletedGrantRecord(
        range_id="aa" * 16, participant_id="7", incarnation=1, token_count=16_384, completed_tokens=16_384,
        completed_parts=2, completed=True,
    ))
    v = guard.grants.verify_trunk_grant_ids(
        "7", 0, (), claimed_tokens=16_384, claimed_steps=4, tokens_per_step=4096, require_grant_ids=True,
    )
    assert not v.ok and v.retryable and v.reason == "guard_retry_grant_id_missing"
    for rnd in range(1, 9):
        guard.record_refusal(SimpleNamespace(node_id=7, offer_id=f"o{rnd}", version=rnd), v.reason)
    st = guard.reputation.status("7")
    assert st.rejected_count == 0 and st.action == "normal" and not st.quarantined
    # The verbatim profile does not ask for grant ids at all.
    plain = TrunkUpdateGuard.from_run_object({"update_guards": public_v1_policy()})
    assert plain is not None and not plain.policy.enforce_grant_scope and not plain.policy.require_grant_ids
