"""Sealed `update_guards` run-object parameter block (torch-free, canonical CBOR).

All guard thresholds, robust aggregation knobs, reputation consequences, and
cheap mathematical validation controls live behind this single optional sealed
block in `RunObject v2` and `PolicyCopy v2`.

Default-absent guarantee:
  - When `"update_guards"` is absent from `RunObject` (or `enabled=False`),
    `is_enabled(ro)` returns `False` and every syncer/owner guard hook is a
    zero-overhead no-op, preserving bit-exact `the main lane` behavior.

Canonical CBOR compliance:
  - No Python floats: every ratio/multiplier is an unsigned integer in parts
    per million (`_ppm`, where `1_000_000 == 1.0`).
  - Strictly torch-free and numpy-free so `pxp2p --schema-worker` stays fast.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from mesh.wire.status import DynError, DynStatus

PPM = 1_000_000

AGGREGATION_MODES = ("weighted_mean", "norm_clipped_mean", "trimmed_mean", "coord_median")
EXPERT_AGGREGATION_MODES = ("inherit", "weighted_mean", "norm_clipped_mean", "trimmed_mean", "coord_median")
# Trunk modes that cannot be sealed. A home must always be movable: a successor home (and a restarted one)
# rebuilds every guarded trunk round from the numbers pinned in the round's record (clip scales, weights).
# The coordinate-wise trimmed mean and the coordinate-wise median are not a weighted sum of the offers and
# pin nothing, so a version they produced cannot be rebuilt ("blob cid mismatch" in replay and adoption).
# `validate_policy` refuses them for the TRUNK key `aggregation_mode` of any run. The engine keeps the two
# modes (benchmarks and engine tests build the policy object directly), and the EXPERT key
# `expert_aggregation_mode` is not concerned: the expert lane has its own evidence and replay.
UNREPLAYABLE_TRUNK_AGGREGATION_MODES = ("trimmed_mean", "coord_median")
PROFILES = ("custom", "public_v1", "public_v2")
NEAR_DUP_ACTIONS = ("reject_cluster", "downweight_cluster", "flag_only")
EXACT_DUP_ACTIONS = ("flag_and_downweight", "reject_later")
MATH_VALIDATION_MODES = ("off", "redundant_assignment", "commitment_audit", "redundant_and_commit")
# Spot validation of the math by the operator's own trusted machines (mesh/guards/spot_*.py). "record": the
# sampled work is replayed and the signed verdicts are kept on the trusted side, nothing follows from them
# (calibration); "enforce": a mismatch verdict is a strike named in the signed record chain.
SPOT_VALIDATION_MODES = ("record", "enforce")

DOMAIN_GUARD_REPUTATION_RECORD = b"mesh.update_guards.reputation.v1\x00"
DOMAIN_GUARD_REVOKE_REC = b"mesh.update_guards.revoke_rec.v1\x00"

# Full default values for every optional field when `enabled=True`.
_DEFAULTS: dict[str, Any] = {
    "v": 1,
    "enabled": True,
    "profile": "custom",                       # "custom" | "public_v1" (verified defaults for public fleets)
    # 2a. Finiteness, dtype, range & envelope scalar integrity
    "enforce_strict_codec_range": True,
    "require_bound_scalars": False,            # True => Ed25519 submit preimage binds c_tokens/c_steps/g_norm/e_norm
    "physical_inner_lr_ppm": 0,                # >0 => physical norm bound S * H * eta_inner * sqrt(P_frag)
    "physical_norm_safety_ppm": 5_000_000,     # 5.0x safety multiplier on physical norm bound
    "max_elem_abs_ppm": 100_000_000,           # 100.0 max abs element
    "max_g_norm_ppm": 50_000_000,              # 50.0 hard ceiling on rda g_norm
    "g_norm_consistency_ppm": 5_000_000,       # 5.0x max discrepancy vs decoded norm
    "max_e_norm_ratio_ppm": 20_000_000,        # 20.0x cap on e_norm / max(g_norm, 1e-6)
    "max_expert_factor_abs_ppm": 20_000_000,   # 20.0 max abs factor entry (stops B@A overflow)
    # 2b. Sparsity pattern, index validity & grant/work authorization
    "enforce_sparsity_bounds": True,
    "density_tolerance_ppm": 1_500_000,        # 1.5x tolerance on k vs scheduled density (admits honest 0.25 vs 0.125 CSRC codecs)
    "enforce_grant_scope": False,
    "require_grant_ids": False,                # True => offers must carry completed grant_ids in signed preimage
    "tokens_per_step": 4096,                   # sealed nominal tokens per step for grant->step verification
    "grant_record_retention_tokens": 0,        # >0 => completed-grant records older than this many fleet-clock tokens are pruned; offers citing grants older than half of it are refused retryably
    "max_tokens_per_round_cap": 0,             # 0 = use throughput class; >0 hard cap
    "max_assignment_count_cap": 4096,          # caps expert assignment_count
    "allow_unauthenticated_anchor_reset": True,  # H6: allow honest anchor_reset by default unless signed-only/explicitly disabled
    "require_signed_expert_evidence": False,   # True => verify Ed25519 signature bound to composer_id; never strike victim on forgery
    # 2c. Per-fragment / per-expert running robust norm bounds (sealed prior + slow robust update) + clipping
    "norm_guard_enabled": True,
    "norm_warmup_rounds": 3,
    "norm_mad_window": 32,
    "norm_floor_ppm": 1_000,                   # 1e-3 floor on median & MAD
    "norm_prior_rda_ppm": 0,                   # >0 => sealed initial norm prior for rda (defeats warm-up Sybil poisoning)
    "norm_prior_avg_ppm": 0,                   # >0 => sealed initial norm prior for avg
    "norm_prior_router_ppm": 0,                # >0 => sealed initial displacement norm prior for router_avg
    "norm_prior_expert_ppm": 0,                # >0 => sealed initial delta norm prior for experts
    "norm_prior_max_drift_ppm": 4_000_000,     # 4.0x max drift from sealed prior
    "norm_max_step_ratio_ppm": 1_150_000,      # 1.15x max per-round baseline movement (stops ratcheting)
    "norm_all_reject_recovery_rounds": 3,      # consecutive all-reject rounds before organic regime recovery
    "norm_stage_boundaries": (),               # sealed round/version LR stage boundaries (reset norm baseline cleanly)
    "norm_reject_mad_mult_ppm": 8_000_000,     # reject if > median + 8 * max(mad, floor)
    "norm_hard_mult_ppm": 10_000_000,          # reject if > 10 * max(median, floor)
    "norm_clip_mult_ppm": 3_000_000,           # clip accepted offers at 3 * max(median, floor)
    # 2d. Cosine / sign agreement against cohort robust centre (soft bounded weight signal by default)
    "direction_guard_enabled": True,
    "direction_hard_reject": False,            # False (default): soft downweight only, never hard-reject honest learners
    "direction_min_weight_scale_ppm": 200_000, # 0.20 floor on soft direction weight multiplier
    "direction_min_coherence_ppm": 80_000,     # 0.08 centre coherence floor (majority-protection invariant blocks C3 inversion)
    "direction_min_cohort": 4,
    "direction_min_cosine_ppm": 0,             # effective min cos = (min_cos - mac_tol) / 1e6
    "direction_min_sign_agree_ppm": 450_000,   # 0.45 sign agreement floor on overlap
    "direction_mac_numeric_tol_ppm": 50_000,   # 0.05 slack for Mac vs CUDA numerics
    # 2e. Duplicate & near-duplicate detection across identities (first-seen by grant time wins; no framing)
    "duplicate_guard_enabled": True,
    "duplicate_window_rounds": 4,
    "near_dup_cosine_ppm": 995_000,            # 0.995 cosine across distinct identities
    "near_dup_max_cluster_size": 2,
    "near_dup_action": "downweight_cluster",
    "exact_dup_action": "flag_and_downweight",
    # 2f. Staleness bounds & per-identity contribution caps (per round and per hour)
    "max_version_lag": 2,
    "max_clock_skew_ms": 300_000,
    "max_weight_share_ppm": 250_000,           # <= 25% of cohort weight per identity (when K >= 4)
    "max_submissions_per_round": 2,
    "max_submissions_per_hour": 600,
    # 3. Robust aggregation option
    "aggregation_mode": "norm_clipped_mean",
    "expert_aggregation_mode": "inherit",      # "inherit" | "trimmed_mean" | ... (public_v1 uses "trimmed_mean")
    "trim_fraction_ppm": 200_000,              # 0.20 (must be < 0.50)
    "robust_min_cohort": 5,
    # 4. Reputation & consequences (never auto-revoke or throttle on 1 event)
    "reputation_enabled": True,
    "throttle_after_rejections": 3,
    "quarantine_after_rejections": 4,
    "revoke_after_rejections": 6,
    "revoke_min_distinct_rounds": 3,
    "reputation_decay_per_accept_ppm": 500_000,
    "reputation_window_s": 3600,               # rolling window for independent rejection events
    "quarantine_duration_s": 900,              # temporary quarantine duration before probation recovery
    "reputation_max_record_age_s": 3600,       # max age of signed reputation records accepted by validators
    # 5. Cheap mathematical validation
    "math_validation_mode": "off",
    "redundant_assign_rate_ppm": 20_000,       # 2% random redundant assignment rate
    "redundant_escrow_blocks": 0,              # 0 => auto ceil(1 / redundant_assign_rate)
    "redundant_pair_hold_ms": 30_000,          # a window drawn for a second learner is dropped if nobody eligible asks within this time
    "redundant_wrong_quarantines": False,      # True => an identity the reference recomputation finds wrong goes straight to temporary quarantine (False: one strike)
    "redundant_min_cosine_ppm": 850_000,       # 0.85 min cosine across Mac vs CUDA
    "redundant_max_rel_l2_ppm": 500_000,       # 0.50 max rel-L2 across Mac vs CUDA
    # Layer 3/5 extensions (COORDINATOR_DIRECTION.md)
    "young_ramp_rounds": 10,                   # rounds of accepted updates before full weight
    "young_initial_weight_ppm": 100_000,       # 0.10 initial weight scale for brand-new identities
    "young_cohort_max_share_ppm": 200_000,     # <= 20% total cohort weight for all young identities combined
    "loss_probe_enabled": False,               # True => Layer 3 held-out loss probe on trusted reference host
    "loss_probe_max_regression_ppm": 20_000,   # 0.02 loss increase triggers bisect & rollback
    "loss_probe_every_rounds": 1,              # probe every Nth round of a fragment
    "loss_probe_expected_gain_ppm": 0,         # calibrated honest gain per round on the held-out batch; 0 = calibration mode: record, never flag
    "loss_probe_blame_shortfall_ppm": 500_000, # a single contributor is blamed when its own gain falls short of the expected gain by this fraction
}

# Named sealed profile `public_v1`: every check that works END TO END in a running system today.
# Checks that still need something outside this lane are NOT in the profile, because sealing them
# now would refuse every honest learner; they are listed in PUBLIC_V1_PENDING with what each needs
# and are sealed as extra keys beside the profile once that exists.
_PUBLIC_V1_OVERRIDES: dict[str, Any] = {
    "profile": "public_v1",
    # Scalars inside the signed submit preimage (learner signer and relay verifier both follow this key)
    "require_bound_scalars": True,
    "allow_unauthenticated_anchor_reset": False,
    # Physical norm bound and sealed priors (the priors are UPPER bounds on the baseline)
    "physical_inner_lr_ppm": 300,
    "physical_norm_safety_ppm": 5_000_000,
    "density_tolerance_ppm": 1_500_000,
    "norm_prior_rda_ppm": 1_800_000,
    "norm_prior_avg_ppm": 250_000,
    "norm_prior_router_ppm": 10_000_000,
    "norm_prior_expert_ppm": 1_000_000,
    # Aggregation
    "aggregation_mode": "norm_clipped_mean",
    "expert_aggregation_mode": "trimmed_mean",
    "trim_fraction_ppm": 200_000,
    "robust_min_cohort": 5,
    # Reputation with temporary quarantine
    "reputation_enabled": True,
    "throttle_after_rejections": 3,
    "quarantine_after_rejections": 4,
    "revoke_after_rejections": 6,
    "revoke_min_distinct_rounds": 3,
    "quarantine_duration_s": 900,
    "reputation_window_s": 3600,
    "reputation_max_record_age_s": 3600,
}

PUBLIC_V1_DERIVATION: dict[str, str] = {
    "require_bound_scalars": "c_tokens, c_steps, g_norm, e_norm and grant ids are inside the signed submit preimage; a relay cannot alter them. Signing a claim does not verify it.",
    "physical_inner_lr_ppm": "Bound = safety x steps x learning rate x sqrt(parameters), with 3e-4 the peak inner learning rate. At the 56M-parameter fragment of the launch shape it exceeds the static ceiling of 50, so the ceiling binds there; it binds only on small shapes.",
    "density_tolerance_ppm": "1.5x: honest learners encode at 0.25 where the schedule assumes 0.125.",
    "norm_prior_rda_ppm": "1.80, from a 197,120-parameter toy (1.75 to 1.88), NOT measured at the launch shape. An upper bound only: the baseline may rise to 4x the prior and falls freely to what honest cohorts send (at most a halving per round). On a shape whose honest norms are far lower the screen is loose until the baseline has come down (about a dozen rounds for a factor of 36).",
    "norm_prior_avg_ppm": "0.25, same origin and same caveat as the rda prior.",
    "norm_prior_router_ppm": "10.0, chosen after looking at 12 router snapshots from two machines; an upper bound only.",
    "norm_prior_expert_ppm": "1.0, not measured; an upper bound only.",
    "expert_aggregation_mode": "Trimmed mean (trim 0.20, cohort >= 5): the earlier review measured rel 0.040 against a flipped 3x row at the count cap, where the weighted mean gave 0.997.",
    "quarantine_duration_s": "900 s, then probation at reduced weight; refusals while quarantined add no strikes; strikes count once per identity per round and expire against wall time.",
}

# Keys to seal BESIDE `"profile": "public_v1"` once what each needs exists. Sealing one before
# that refuses honest work (retryably, without strikes) and merges nothing from it.
PUBLIC_V1_PENDING: dict[str, dict[str, Any]] = {
    "grant_bound_weights": {
        "keys": {"enforce_grant_scope": True, "require_grant_ids": True},
        "needs": "The learner must put the range ids of the grants it trained into its offer's `grant_ids` (no learner code does today), and the trunk home must be started with access to the control store.",
    },
    "signed_expert_evidence": {
        "keys": {"require_signed_expert_evidence": True},
        "needs": "Expert owners must be fed each admitted participant's public key (`ExpertUpdateGuard.register_participant_pubkey` has no caller), and learners must sign evidence with the guards preimage.",
    },
    "layer4_duplicate_assignment": {
        "keys": {"math_validation_mode": "redundant_assignment", "redundant_assign_rate_ppm": 20_000, "redundant_escrow_blocks": 50},
        "needs": "grant_bound_weights, plus the data authority issuing a sealed fraction of trunk windows to a second learner with the same block intervals, plus a reference machine that recomputes a disputed window.",
    },
    "layer3_loss_probe": {
        "keys": {"loss_probe_enabled": True, "loss_probe_max_regression_ppm": 20_000},
        "needs": "A reference machine service that evaluates the held-out batch and re-merges subsets of a round, attached to the home with `attach_loss_probe_stub`; the threshold must be calibrated on real rounds.",
    },
}


# Named sealed profile `public_v2` = `public_v1` plus the four checks that were pending, now that
# what each needed outside the guards lane exists (unpublished engineering notes says what is still missing).
_PUBLIC_V2_OVERRIDES: dict[str, Any] = {
    **_PUBLIC_V1_OVERRIDES,
    "profile": "public_v2",
    # 1. Grant-bound weights: offers cite completed grants inside the signed preimage; tokens and
    #    steps come from the data authority's durable record.
    "enforce_grant_scope": True,
    "require_grant_ids": True,
    "grant_record_retention_tokens": 1 << 36,
    # 2. Expert owners verify the sender's signature, live admitted session and sequence number.
    "require_signed_expert_evidence": True,
    # 3. Layer 4: duplicate assignment, comparison, reference recomputation, escrow.
    "math_validation_mode": "redundant_assignment",
    "redundant_assign_rate_ppm": 50_000,
    "redundant_escrow_blocks": 0,
    "redundant_pair_hold_ms": 30_000,
    "redundant_wrong_quarantines": True,
    # 4. Layer 3: held-out loss probe on the reference machine. The three thresholds are properties
    #    of the model and its held-out batch: seal them beside the profile from a calibration
    #    (`scripts/calibrate_loss_probe.py`). Left at 0 the probe records and flags nothing.
    "loss_probe_enabled": True,
    "loss_probe_every_rounds": 1,
    "loss_probe_expected_gain_ppm": 0,
}

PUBLIC_V2_DERIVATION: dict[str, str] = {
    "grant_record_retention_tokens": "2^36 fleet-clock tokens (68.7e9). A citation older than half of it is refused retryably. Not measured at the launch shape: the number of records kept is this divided by the tokens per grant, and the prune reads the whole record prefix every 30 s.",
    "redundant_assign_rate_ppm": "5 percent of a learner's grants are checked by a duplicate (2.5 percent extra tokens on the clock). Detection of a learner fabricating a fraction f of k grants: 1 - (1 - 0.05 f)^k.",
    "redundant_escrow_blocks": "0 = ceil(1 / rate) = 20 rounds.",
    "redundant_wrong_quarantines": "An identity the reference recomputation finds wrong is quarantined at once and its escrow forfeited. Safe only while honest duplicates agree within the sealed tolerance: between different numeric backends that tolerance is NOT measured (harness: mesh/guards/cross_backend_harness.py); until it is, a mixed-backend fleet should seal this False.",
    "loss_probe_expected_gain_ppm": "0 = calibration mode. The simulator's calibrated values are in an unpublished measurement; a real model needs its own.",
    "homes_need": "Every trunk home must be started with --reference-spool and a reference worker must serve it, or layers 3 and 4 only keep books.",
}

_PROFILE_OVERRIDES: dict[str, dict[str, Any]] = {"public_v1": _PUBLIC_V1_OVERRIDES, "public_v2": _PUBLIC_V2_OVERRIDES}


def public_v2_policy(**overrides: Any) -> dict[str, Any]:
    """Return the validated `public_v2` policy: `public_v1` plus grant-bound weights, signed expert
    evidence, layer 4 and layer 3. Loss probe thresholds are sealed beside it from a calibration."""
    raw = dict(_DEFAULTS)
    raw.update(_PUBLIC_V2_OVERRIDES)
    raw.update(overrides)
    return validate_policy(raw)


# The calibration of the guards to a real learner (an internal lane, ruling 2 of design ruling): the rule
# keys described at OPTIONAL_KEYS. The first production run on hardware (a hardware run) had its one honest
# learner refused, quarantined and recommended for revocation by the profile without them
# (unpublished engineering notes). Design ruling of 2026-12-19: REQUIRED in production. Every boolean key of
# this map is pinned True by the production profile below. physical_window_steps is a per-shape
# calibration key (the learner's fragment period; 24 at the launch shape): production requires it in
# 1..4096 and a launch seals the value of its shape's calibration record
# (ops/launch/fine3/guard_calibration/<shape>.json) beside the record's priors and physical rate; it is
# NOT part of the production profile, which is the same for every shape.
GUARD_CALIBRATION_RULE_KEYS: dict[str, Any] = {
    "norm_step_from_latest": True,
    "norm_small_cohort_prior": True,
    "e_norm_ratio_floor_prior": True,
    "physical_window_steps": 24,
    # not a calibration: the standing and weight rules reach an offer whose fresh packet is all zero (see
    # OPTIONAL_KEYS). Here so that every run that seals this lane's rules seals it, production included.
    "zero_fresh_guarded": True,
}
GUARD_PRODUCTION_PINNED_RULE_KEYS: dict[str, Any] = {k: True for k, v in GUARD_CALIBRATION_RULE_KEYS.items() if v is True}

# The PRODUCTION profile: what a production run seals as its `update_guards` block, and what the production
# policy (mesh/control/production_policy.py) holds every key of that block to. It is the named profile
# `public_v2` plus the keys below. They are NOT part of `_PUBLIC_V2_OVERRIDES`: a sealed block that names
# `profile: public_v2` and leaves them out (every proof run sealed before them) reads exactly as it did.
#   recorded_ledger (design ruling, design ruling): REQUIRED True in production. Only with it does an
#   independent checker derive every ramp position, reputation factor and quarantine from the record chain;
#   without it a ramp position claimed early from rounds of another fragment and the gain of an identity
#   spared both reputation factors cannot be decided from the records.
#   the boolean calibration rule keys (design ruling of 2026-12-19, an internal lane): REQUIRED True in
#   production. A production run sealed without them repeats a hardware run: it refuses honest learners.
# The profile alone is not a complete production block: the per-shape calibration keys
# (physical_window_steps, the priors, the physical rate) come from the shape's calibration record
# (production_policy.production_update_guards_for_shape).
PUBLIC_V2_PRODUCTION_KEYS: dict[str, Any] = {"recorded_ledger": True, **GUARD_PRODUCTION_PINNED_RULE_KEYS}


def public_v2_production_calibrated_policy(**overrides: Any) -> dict[str, Any]:
    """The production profile plus `physical_window_steps` of the launch shape (and the per-model keys
    given). A launch takes the per-shape keys from the shape's calibration record instead
    (production_policy.production_update_guards_for_shape)."""
    raw = dict(_DEFAULTS)
    raw.update(_PUBLIC_V2_OVERRIDES)
    raw.update(PUBLIC_V2_PRODUCTION_KEYS)
    raw.update(GUARD_CALIBRATION_RULE_KEYS)
    raw.update(overrides)
    return validate_policy(raw)


def public_v2_production_policy(**overrides: Any) -> dict[str, Any]:
    """Return the validated production profile: `public_v2_policy()` plus `PUBLIC_V2_PRODUCTION_KEYS`
    (the ledger key and the boolean calibration rule keys)."""
    raw = dict(_DEFAULTS)
    raw.update(_PUBLIC_V2_OVERRIDES)
    raw.update(PUBLIC_V2_PRODUCTION_KEYS)
    raw.update(overrides)
    return validate_policy(raw)


def public_v1_pending_keys(*names: str) -> dict[str, Any]:
    """The extra sealed keys for the named pending features (all of them when none is named)."""
    out: dict[str, Any] = {}
    for name in (names or tuple(PUBLIC_V1_PENDING)):
        out.update(PUBLIC_V1_PENDING[name]["keys"])
    return out


_BOOL_FIELDS = frozenset({
    "enabled",
    "enforce_strict_codec_range",
    "require_bound_scalars",
    "enforce_sparsity_bounds",
    "enforce_grant_scope",
    "require_grant_ids",
    "allow_unauthenticated_anchor_reset",
    "require_signed_expert_evidence",
    "norm_guard_enabled",
    "direction_guard_enabled",
    "direction_hard_reject",
    "duplicate_guard_enabled",
    "reputation_enabled",
    "loss_probe_enabled",
    "redundant_wrong_quarantines",
    "recorded_ledger",
    "spot_exact",
    "spot_state_commitment",
    "norm_step_from_latest",
    "norm_small_cohort_prior",
    "e_norm_ratio_floor_prior",
    "zero_fresh_guarded",
    "spot_data_span",
    "spot_continuation",
})

# (min_val, max_val) inclusive bounds for every unsigned integer field
_UINT_BOUNDS: dict[str, tuple[int, int]] = {
    "v": (1, 1),
    "physical_inner_lr_ppm": (0, 10_000_000),
    "physical_norm_safety_ppm": (1_000_000, 100_000_000),
    "physical_window_steps": (0, 4096),
    "max_elem_abs_ppm": (1, 10**12),
    "max_g_norm_ppm": (1, 10**12),
    "g_norm_consistency_ppm": (1_000_000, 10**9),
    "max_e_norm_ratio_ppm": (1_000_000, 10**9),
    "max_expert_factor_abs_ppm": (1, 10**12),
    "density_tolerance_ppm": (0, 5_000_000),
    "tokens_per_step": (1, 10**9),
    "grant_record_retention_tokens": (0, 10**15),
    "max_tokens_per_round_cap": (0, 10**12),
    "max_assignment_count_cap": (1, 10**9),
    "norm_warmup_rounds": (0, 1000),
    "norm_mad_window": (4, 1024),
    "norm_floor_ppm": (1, 10**9),
    "norm_prior_rda_ppm": (0, 10**12),
    "norm_prior_avg_ppm": (0, 10**12),
    "norm_prior_router_ppm": (0, 10**12),
    "norm_prior_expert_ppm": (0, 10**12),
    "norm_prior_max_drift_ppm": (1_000_000, 10**9),
    "norm_max_step_ratio_ppm": (1_000_000, 10_000_000),
    "norm_all_reject_recovery_rounds": (1, 100),
    "norm_reject_mad_mult_ppm": (1_000_000, 10**9),
    "norm_hard_mult_ppm": (1_000_000, 10**9),
    "norm_clip_mult_ppm": (1_000_000, 10**9),
    "direction_min_weight_scale_ppm": (10_000, PPM),
    "direction_min_coherence_ppm": (0, PPM),
    "direction_min_cohort": (3, 4096),
    "direction_min_cosine_ppm": (0, PPM),
    "direction_min_sign_agree_ppm": (0, PPM),
    "direction_mac_numeric_tol_ppm": (0, 500_000),
    "duplicate_window_rounds": (1, 256),
    "near_dup_cosine_ppm": (500_000, PPM),
    "near_dup_max_cluster_size": (1, 1024),
    "max_version_lag": (0, 256),
    "max_clock_skew_ms": (1_000, 86_400_000),
    "max_weight_share_ppm": (10_000, PPM),
    "max_submissions_per_round": (1, 64),
    "max_submissions_per_hour": (1, 1_000_000),
    "trim_fraction_ppm": (0, 490_000),
    "robust_min_cohort": (3, 4096),
    "throttle_after_rejections": (2, 1000),
    "quarantine_after_rejections": (2, 1000),
    "revoke_after_rejections": (2, 1000),
    "revoke_min_distinct_rounds": (2, 1000),
    "reputation_decay_per_accept_ppm": (0, PPM),
    "reputation_window_s": (0, 604_800),
    "quarantine_duration_s": (1, 604_800),
    "reputation_max_record_age_s": (60, 604_800),
    "redundant_assign_rate_ppm": (0, 500_000),
    "redundant_escrow_blocks": (0, 10_000),
    "redundant_pair_hold_ms": (1_000, 3_600_000),
    "redundant_min_cosine_ppm": (0, PPM),
    "redundant_max_rel_l2_ppm": (1_000, 10_000_000),
    "young_ramp_rounds": (0, 1000),
    "young_initial_weight_ppm": (10_000, PPM),
    "young_cohort_max_share_ppm": (10_000, PPM),
    "loss_probe_max_regression_ppm": (1_000, 10_000_000),
    "loss_probe_every_rounds": (1, 10_000),
    "loss_probe_expected_gain_ppm": (0, 10**9),
    "loss_probe_blame_shortfall_ppm": (1_000, 10_000_000),
    "spot_sample_rate_ppm": (1, PPM),
    "spot_weight_young_ppm": (PPM, 1_000 * PPM),
    "spot_weight_unattested_ppm": (PPM, 1_000 * PPM),
    "spot_weight_distrusted_ppm": (PPM, 1_000 * PPM),
    "debt_weight_unattested_ppm": (0, PPM),
    "spot_min_cosine_ppm": (0, PPM),
    "spot_min_jaccard_ppm": (0, PPM),
    "spot_max_norm_ratio_ppm": (PPM, 1_000 * PPM),
    "spot_min_sign_ppm": (0, PPM),
    "spot_min_paired_cosine_ppm": (0, PPM),
    "spot_min_probe_gain_ppm": (-PPM, PPM),
    "spot_audit_every": (2, 4096),
    "spot_audit_steps": (1, 4096),
    "spot_strikes_per_mismatch": (1, 64),
    "small_cohort_reference_max_cohort": (0, 64),
    "small_cohort_reference_min_cosine_ppm": (-PPM, PPM),
    "small_cohort_reference_timeout_ms": (500, 120_000),
}

_CHOICE_FIELDS: dict[str, tuple[str, ...]] = {
    "profile": PROFILES,
    "aggregation_mode": AGGREGATION_MODES,
    "expert_aggregation_mode": EXPERT_AGGREGATION_MODES,
    "near_dup_action": NEAR_DUP_ACTIONS,
    "exact_dup_action": EXACT_DUP_ACTIONS,
    "math_validation_mode": MATH_VALIDATION_MODES,
    "spot_validation": SPOT_VALIDATION_MODES,
}

# Keys that are NOT in `_DEFAULTS`: a sealed block that does not name one is byte for byte what it was
# before the key existed, and the behaviour is the one before the key.
#   recorded_ledger: True => the reputation ledger and the new-identity ramp are a function of the signed
#   record chain alone (mesh/guards/recorded_ledger.py): every record carries the ledger time of its round
#   and the frontier of records its merge read, refusals count when their row is committed, expiry is by
#   the recorded time, the reputation factor acts once (in the merge), and an independent checker derives
#   every ramp position, factor and quarantine refusal exactly.
#   ledger_clock_bound_ms (design ruling 5 of design ruling; PROOF-ONLY in production_policy): only
#   with recorded_ledger. The independent checkers then hold the ledger time of every record against the
#   times the learners signed in the offers of its round (`ledger_time_anchor`): a home that moves its
#   ledger clock further than this many ms from them is reported. It changes nothing a home, a relay or a
#   learner does. Not below the sealed max_clock_skew_ms (a learner's signed time may be that far off).
#   reference_verdicts (design ruling 1 of design ruling, second half; PROOF-ONLY): true, only with
#   recorded_ledger => the independent checkers verify every reference machine strike and refusal by a
#   verdict signed with a sealed spot validator key (mesh/guards/reference_verdict.py), and report every one
#   that has none. It changes nothing a home does: the signer and the home's naming of the verdicts are not
#   built, so a run that seals it today has every reference strike reported.
#   spot_*: spot validation of the math (mesh/guards/spot_validator.py). `spot_validation` absent: nothing
#   is sampled, replayed or recorded, and no other spot key may be sealed. Sealed, it needs
#   `spot_validator_pubkeys` (whose verdicts count) and `spot_sample_rate_ppm` (the base probability that
#   an accepted contribution is replayed); "enforce" also needs `recorded_ledger` (a strike nobody can
#   recompute from records is not introduced) and a test: `spot_exact` (the decoded offer must equal the
#   replay: only where the learner's backend is deterministic) or at least one tolerance
#   (`spot_min_cosine_ppm`, `spot_min_jaccard_ppm`, `spot_max_norm_ratio_ppm`).
#   `spot_weight_*_ppm` multiply the base probability for identities still on the new-identity ramp, of a
#   class without attestation, and with refusals in the recorded ledger; `spot_strikes_per_mismatch` is
#   how many strikes of the reputation rule one mismatch verdict is. `spot_min_sign_ppm` (sign agreement
#   on the common support) and `spot_min_paired_cosine_ppm` (cosine with a replay of the GRANTED tokens
#   minus cosine with a replay of tokens that were not granted: needs a second replay) are two more
#   tolerances. `spot_state_commitment: true`: every trunk offer of a learner carries, inside what it
#   signs, a 32-byte commitment to its local state at the start of the window (`Envelope.state_root`); a
#   home refuses (retryably, no strike) an offer without one. Nothing checks the state behind it yet: the
#   commitment exists so that a later audit can demand that state and the learner cannot make one up
#   afterwards.
SPOT_KEYS = frozenset({
    "spot_validation", "spot_validator_pubkeys", "spot_sample_rate_ppm", "spot_weight_young_ppm",
    "spot_weight_unattested_ppm", "spot_weight_distrusted_ppm", "spot_exact", "spot_min_cosine_ppm",
    "spot_min_jaccard_ppm", "spot_max_norm_ratio_ppm", "spot_strikes_per_mismatch",
    "spot_min_sign_ppm", "spot_min_paired_cosine_ppm", "spot_state_commitment",
    "spot_min_probe_gain_ppm", "spot_audit_every", "spot_data_span", "spot_audit_steps", "spot_continuation",
})
# Keys of this family that are rules for LEARNERS and may be sealed without a spot validator: the state
# commitment (a field of the signed offer) and the audit cadence (`spot_audit_every: N`: every learner
# starts one window in N of each fragment from the published version with zero optimizer moments and a zero
# residual, so that an offer of that window is a function of public data; mesh/guards/spot_audit.py).
# `spot_data_span: true`: every trunk offer names, inside what the learner signs, the exact batches its
# window trained on (grant range ids of the data authority, cursors inside them, steps, a digest of the
# batch bytes: `Envelope.data_span`, mesh/guards/spot_span.py); a home refuses an offer without one
# (retryably), with one that names a grant not issued to the author, leaves the grant, overlaps a span the
# author already had merged on that fragment, or holds fewer batches than the steps claimed.
# `spot_audit_steps: L` (only with the span and the cadence): an audit window ends L steps after its reset instead
# of after a whole fragment window (H), and every fragment that can still offer is captured at that step
# (mesh/guards/spot_window.py). Absent: H.
# `spot_continuation: true` (only with the span and the cadence): every offer of a learner is either an audit
# offer or CHAINED to its last audit reset: it signs, in its span, the journal of what happened since an
# offer of the chain it knows was accepted (the installs it took and the step after which it took each, its
# captures, the rate of each step, the batches of the steps its own span does not cover) and a running
# digest of that journal, so that a validator can replay ON from the reset through as many ordinary windows
# as it privately chooses and judge each of their offers exactly. A learner may anchor itself (a reset
# nobody selected) and does so when its journal breaks (mesh/guards/spot_chain.py).
SPOT_LEARNER_RULE_KEYS = frozenset({"spot_state_commitment", "spot_audit_every", "spot_data_span", "spot_audit_steps", "spot_continuation"})
SPOT_MAX_VALIDATOR_KEYS = 8
#   debt_weight_unattested_ppm (0..1000000; absent = 1000000 = the behaviour before the key): at the merge of
#   a trunk round, for every accepted contributor whose attestation class (the lookup the class ceilings
#   use) is not rooted in hardware, the values of its DEBT lane are multiplied by ppm / 1e6 before they are
#   summed, in every class (0: its debt lane is not merged at all). Its fresh lane and its weight are
#   untouched. The record carries `<cls>.merge.guard.debtw.<node>` = ppm for each capped contributor; a
#   successor home and the independent checkers fold with it. Below 1000000 it needs the guards enabled
#   (checked here) and sealed attestation in the same run (`check_run`): without classes nobody is attested.
DEBT_CAP_KEY = "debt_weight_unattested_ppm"
DEBT_CAP_KEYS = frozenset({DEBT_CAP_KEY})
# the statistic of a capped contributor inside one class's merge statistics, and as a record carries it
DEBT_CAP_STAT_PREFIX = "guard.debtw."
DEBT_CAP_RECORD_INFIX = ".merge." + DEBT_CAP_STAT_PREFIX
#   The four keys below are the calibration of the guards to a real learner (run a hardware run, the first
#   production run on hardware: unpublished engineering notes, an unpublished measurement/). Absent: the rule before them.
#   norm_step_from_latest: True => the per-round UPWARD step of a norm baseline is taken from the newest
#   entry of its history, as the downward step already is. The baseline is the median of a window of
#   rounds; a step taken from that median moves it about one percent a round whatever the sealed step
#   ratio says, and a learning-rate warm-up raises every honest norm faster than that.
#   norm_small_cohort_prior: True => a round with fewer than three screened offers is screened against the
#   sealed prior of its class where the history's baseline is below that prior: one or two offers have no
#   median to be an outlier of, and they cannot move the history either. It never tightens a screen.
#   Such a round also leaves the history as it is (without the key it appends a copy of the baseline,
#   which holds the baseline back in a fleet whose rounds are often that small).
#   physical_window_steps: N > 0 => the physical norm bound counts at least N steps. An offer under
#   grant-bound weights claims the steps of the one grant it cites, while the update it carries is the
#   learner's whole window since the fragment's last install (the learner's period H).
#   e_norm_ratio_floor_prior: True => the error-memory ratio is measured against max(g_norm, the sealed
#   rda prior). The error memory does not shrink with the learning rate (it holds the rounding of the
#   published state and the unsent work of earlier windows); g_norm does, so e_norm / g_norm has no
#   bound at the start of a warm-up or of a re-warm.
#   zero_fresh_guarded: True => an offer whose fresh packet in a class is all zero (nothing to screen, but
#   its debt lane is folded at the offer's weight) meets the standing and weight rules of the merge like
#   any other offer of the class: refused there when its identity is quarantined, its weight multiplied by
#   the reputation factor and by the new-identity ramp, counted in the cap on all new identities and in
#   the per-identity share cap together with the other kept offers, dropped with guard_zero_weight when
#   its weight ends at zero, and its row carries the pins of an accepted row. It still meets no norm,
#   duplicate or direction screen and enters no norm history. Absent: such an offer skips all of that and
#   is folded at the weight it was admitted with (a quarantined, held back, new or over-share identity
#   then has its debt lane folded as an established one's).
GUARD_CALIBRATION_KEYS = frozenset({
    "norm_step_from_latest", "norm_small_cohort_prior", "physical_window_steps",
    "e_norm_ratio_floor_prior", "zero_fresh_guarded",
})
#   calibration_record_sha256 (64 lowercase hex; absent = no record named = the behaviour before the key): the
#   sha256 of the guard calibration record (ops/launch/fine3/guard_calibration/<shape>.json) the priors, the
#   window and the physical rate of this block were sealed from. It is a NAME: no rule of a home, a relay or
#   a learner reads it (`UpdateGuardsPolicy` is the same with and without it). The production policy
#   (mesh/control/production_policy.py) requires it and holds a production run object to the record of that
#   digest and to the record's scope, so that a sealed run object alone shows which record it was sealed from.
CALIBRATION_RECORD_KEY = "calibration_record_sha256"
#   small_cohort_reference_*: synchronous pre-merge reference screening for small cohorts (1..N offers).
#   Absent / max_cohort = 0: off, identical to base commit. When > 0 and the home has a reference spool,
#   every offer in a cohort of 1..max_cohort surviving non-zero offers is screened by the trusted reference
#   worker before merging: same-window recomputation (direction cosine + norm scale) when the offer cites a
#   granted block window, or held-out loss probe + reference window scale when no window interval is present.
SMALL_COHORT_REF_KEYS = frozenset({
    "small_cohort_reference_max_cohort",
    "small_cohort_reference_min_cosine_ppm",
    "small_cohort_reference_timeout_ms",
})
OPTIONAL_KEYS = (frozenset({"recorded_ledger", "ledger_clock_bound_ms", "reference_verdicts"}) | SPOT_KEYS | DEBT_CAP_KEYS
                 | GUARD_CALIBRATION_KEYS | SMALL_COHORT_REF_KEYS | frozenset({CALIBRATION_RECORD_KEY}))
LEDGER_CLOCK_BOUND_MS_RANGE = (1_000, 7 * 86_400_000)
ALLOWED_KEYS = frozenset(_DEFAULTS.keys()) | OPTIONAL_KEYS


def _reject(msg: str) -> DynError:
    return DynError(DynStatus.RECORD_REJECTED, msg)


def default_policy(**overrides: Any) -> dict[str, Any]:
    """Return a validated canonical `update_guards` policy dict."""
    raw = dict(_DEFAULTS)
    raw.update(overrides)
    return validate_policy(raw)


def public_v1_policy(**overrides: Any) -> dict[str, Any]:
    """Return the validated `public_v1` policy: the checks that work end to end today.

    Grant-bound weights, signed expert evidence, layer 4 and layer 3 are not in it; see
    `PUBLIC_V1_PENDING` and `public_v1_pending_keys`.
    """
    raw = dict(_DEFAULTS)
    raw.update(_PUBLIC_V1_OVERRIDES)
    raw.update(overrides)
    return validate_policy(raw)


def validate_policy(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an `update_guards` map fail-closed and return a canonical dict."""
    if not isinstance(raw, Mapping):
        raise _reject("update_guards must be a map")
    if "v" not in raw or "enabled" not in raw:
        raise _reject("update_guards requires 'v' and 'enabled'")
    unknown = set(raw.keys()) - ALLOWED_KEYS
    if unknown:
        raise DynError(DynStatus.UNKNOWN_FIELD, f"update_guards has unknown fields: {sorted(unknown)}")

    out: dict[str, Any] = {}
    if "ledger_clock_bound_ms" in raw:
        _b = raw["ledger_clock_bound_ms"]
        _lo, _hi = LEDGER_CLOCK_BOUND_MS_RANGE
        if type(_b) is not int or not (_lo <= _b <= _hi):
            raise _reject(f"update_guards.ledger_clock_bound_ms must be an int in {_lo}..{_hi} (got {_b!r})")
        if raw.get("recorded_ledger") is not True:
            raise _reject("update_guards.ledger_clock_bound_ms needs recorded_ledger: True (it bounds the recorded ledger's time)")
        _skew = raw.get("max_clock_skew_ms", _DEFAULTS["max_clock_skew_ms"])
        if type(_skew) is int and _b < _skew:
            raise _reject(f"update_guards.ledger_clock_bound_ms ({_b}) must not be below max_clock_skew_ms ({_skew})")
    if "reference_verdicts" in raw:
        if type(raw["reference_verdicts"]) is not bool:
            raise _reject("update_guards.reference_verdicts must be bool")
        if raw["reference_verdicts"] and raw.get("recorded_ledger") is not True:
            raise _reject("update_guards.reference_verdicts needs recorded_ledger: True (a record names the verdicts it counts)")
    for k, v in raw.items():
        if k in ("ledger_clock_bound_ms", "reference_verdicts"):
            out[k] = v
        elif k == CALIBRATION_RECORD_KEY:
            if type(v) is not str or len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
                raise _reject(f"update_guards.{CALIBRATION_RECORD_KEY} must be 64 lowercase hex characters "
                              "(the sha256 of the guard calibration record the block was sealed from)")
            out[k] = v
        elif k in _BOOL_FIELDS:
            if type(v) is not bool:
                raise _reject(f"update_guards.{k} must be bool")
            out[k] = v
        elif k in _UINT_BOUNDS:
            if type(v) is not int:
                raise _reject(f"update_guards.{k} must be int (got {type(v).__name__})")
            lo, hi = _UINT_BOUNDS[k]
            if not (lo <= v <= hi):
                raise _reject(f"update_guards.{k} must be in {lo}..{hi} (got {v})")
            out[k] = v
        elif k in _CHOICE_FIELDS:
            choices = _CHOICE_FIELDS[k]
            if type(v) is not str or v not in choices:
                raise _reject(f"update_guards.{k} must be one of {choices} (got {v!r})")
            out[k] = v
        elif k == "spot_validator_pubkeys":
            if not isinstance(v, (list, tuple)) or not (1 <= len(v) <= SPOT_MAX_VALIDATOR_KEYS):
                raise _reject(f"update_guards.spot_validator_pubkeys must be a list of 1..{SPOT_MAX_VALIDATOR_KEYS} keys")
            keys_hex: list[str] = []
            for item in v:
                if type(item) is not str or len(item) != 64 or item != item.lower():
                    raise _reject("update_guards.spot_validator_pubkeys entries must be 64 lowercase hex characters (an Ed25519 public key)")
                try:
                    bytes.fromhex(item)
                except ValueError as exc:
                    raise _reject("update_guards.spot_validator_pubkeys entries must be hex") from exc
                keys_hex.append(item)
            if len(set(keys_hex)) != len(keys_hex):
                raise _reject("update_guards.spot_validator_pubkeys must not repeat a key")
            out[k] = sorted(keys_hex)
        elif k == "norm_stage_boundaries":
            if not isinstance(v, (list, tuple)):
                raise _reject("update_guards.norm_stage_boundaries must be a list of positive ints")
            if len(v) > 64:
                raise _reject("update_guards.norm_stage_boundaries max length is 64")
            b_list: list[int] = []
            prev = 0
            for item in v:
                if type(item) is not int or item <= prev:
                    raise _reject("update_guards.norm_stage_boundaries must be strictly increasing positive ints")
                b_list.append(item)
                prev = item
            out[k] = b_list
        else:
            raise DynError(DynStatus.UNKNOWN_FIELD, f"update_guards unexpected field {k}")

    # A home must always be movable (see UNREPLAYABLE_TRUNK_AGGREGATION_MODES).
    if out.get("aggregation_mode") in UNREPLAYABLE_TRUNK_AGGREGATION_MODES:
        raise _reject(
            f"update_guards.aggregation_mode={out['aggregation_mode']!r} cannot be sealed: a home must always be "
            "movable, and a successor home rebuilds a guarded trunk round from the numbers pinned in its record; "
            "this mode pins nothing, so its versions cannot be replayed "
            "(use 'norm_clipped_mean' or 'weighted_mean'; the expert key expert_aggregation_mode is not concerned)"
        )

    # Cross-field invariants
    base = dict(_DEFAULTS)
    base.update(_PROFILE_OVERRIDES.get(str(out.get("profile")), {}))
    clip_m = out.get("norm_clip_mult_ppm", base["norm_clip_mult_ppm"])
    hard_m = out.get("norm_hard_mult_ppm", base["norm_hard_mult_ppm"])
    if clip_m > hard_m:
        raise _reject("update_guards.norm_clip_mult_ppm must be <= norm_hard_mult_ppm")

    thr = out.get("throttle_after_rejections", base["throttle_after_rejections"])
    quar = out.get("quarantine_after_rejections", base["quarantine_after_rejections"])
    rev = out.get("revoke_after_rejections", base["revoke_after_rejections"])
    if not (thr <= quar <= rev):
        raise _reject("update_guards requires throttle <= quarantine <= revoke rejection thresholds")

    # Spot validation: all of it or none of it, and nothing that cannot be decided from signed records.
    spot_named = sorted(k for k in out if k in SPOT_KEYS and k not in SPOT_LEARNER_RULE_KEYS)
    if spot_named:
        mode = out.get("spot_validation")
        if mode is None:
            raise _reject(f"update_guards.{spot_named[0]} is sealed without update_guards.spot_validation")
        for need in ("spot_validator_pubkeys", "spot_sample_rate_ppm"):
            if need not in out:
                raise _reject(f"update_guards.spot_validation={mode!r} requires update_guards.{need}")
        if mode == "enforce":
            if out.get("recorded_ledger") is not True:
                raise _reject(
                    "update_guards.spot_validation='enforce' requires update_guards.recorded_ledger=True: a mismatch "
                    "verdict is a strike named in a signed record, and only the recorded ledger makes a strike "
                    "something an independent checker can count")
            if not out.get("reputation_enabled", base["reputation_enabled"]):
                raise _reject("update_guards.spot_validation='enforce' requires reputation_enabled (a strike with no rule that reads it decides nothing)")
            if not (out.get("spot_exact") is True or any(
                    t in out for t in ("spot_min_cosine_ppm", "spot_min_jaccard_ppm", "spot_max_norm_ratio_ppm",
                                       "spot_min_sign_ppm", "spot_min_paired_cosine_ppm", "spot_min_probe_gain_ppm"))):
                raise _reject(
                    "update_guards.spot_validation='enforce' requires a test: spot_exact=True or at least one of "
                    "spot_min_cosine_ppm, spot_min_jaccard_ppm, spot_max_norm_ratio_ppm, spot_min_sign_ppm, spot_min_probe_gain_ppm, "
                    "spot_min_paired_cosine_ppm")

    if int(out.get(DEBT_CAP_KEY, PPM)) < PPM and out.get("enabled") is not True:
        raise _reject(
            f"update_guards.{DEBT_CAP_KEY} below {PPM} requires update_guards.enabled=True: the cap is applied "
            "by the guards' merge plan, and a sealed cap that nothing applies is not sealed")

    if out.get("spot_state_commitment") is True and out.get("require_bound_scalars", base["require_bound_scalars"]) is not True:
        raise _reject(
            "update_guards.spot_state_commitment requires require_bound_scalars=True: a commitment outside what the "
            "learner signs binds nothing (a relay could replace it)")

    if out.get("spot_data_span") is True:
        if out.get("require_bound_scalars", base["require_bound_scalars"]) is not True:
            raise _reject(
                "update_guards.spot_data_span requires require_bound_scalars=True: a span outside what the learner "
                "signs binds nothing (a relay could replace it)")
        if out.get("enforce_grant_scope", base["enforce_grant_scope"]) is not True:
            raise _reject(
                "update_guards.spot_data_span requires enforce_grant_scope=True: a home checks a span against the "
                "data authority's grant records, which only grant scope reads")

    if out.get("spot_continuation") is True and not (out.get("spot_data_span") is True and int(out.get("spot_audit_every", 0) or 0) >= 2):
        raise _reject(
            "update_guards.spot_continuation requires spot_data_span=True and spot_audit_every: a continuation "
            "starts at an audit reset and is replayed from signed spans")

    return out


def check_run(run_object: Mapping[str, Any] | None) -> None:
    """What a sealed `update_guards` block needs from the REST of its run object (the block by itself is
    judged by `validate_policy`). `debt_weight_unattested_ppm` below 1000000 needs sealed, enabled
    attestation: the cap falls on every contributor whose class is not a hardware class, and a run without
    attestation classes has no contributor of any class."""
    pol = optional(run_object)
    if pol is None or int(pol.get(DEBT_CAP_KEY, PPM)) >= PPM:
        return
    att = run_object.get("attestation") if isinstance(run_object, Mapping) else None
    if not (isinstance(att, Mapping) and att.get("enabled") is True and att.get("classes")):
        raise _reject(
            f"update_guards.{DEBT_CAP_KEY}={int(pol[DEBT_CAP_KEY])} requires sealed attestation with its classes "
            "in the same run (attestation.enabled=True and attestation.classes): the debt-lane cap falls on the "
            "contributors whose attestation class is not a hardware class, and without sealed classes nobody is attested")


def debt_cap_stamps_of_stats(stats: Mapping[str, Any] | None) -> dict[tuple[str, int], int]:
    """The debt-lane factors a record's statistics carry: (class, node id) -> parts per million. Raises
    ValueError for a statistic of this name that is not `<cls>.merge.guard.debtw.<node>` with a whole number
    of parts per million in 0..1000000 (a record is read strictly: 250000.5 is not 250000)."""
    out: dict[tuple[str, int], int] = {}
    for key, value in (stats or {}).items():
        cls_name, sep, node = str(key).partition(DEBT_CAP_RECORD_INFIX)
        if not sep:
            continue
        val = float(value)
        if not (cls_name and node.isdigit() and str(int(node)) == node):
            raise ValueError(f"malformed debt-lane factor statistic {key!r}")
        if not (val.is_integer() and 0 <= int(val) <= PPM):
            raise ValueError(f"debt-lane factor {key!r} must be a whole number 0..{PPM}, the record says {val!r}")
        out[(cls_name, int(node))] = int(val)
    return out


def optional(run_or_policy: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return validated `update_guards` dict if present in `run_or_policy`, else `None`."""
    if not isinstance(run_or_policy, Mapping):
        return None
    raw = run_or_policy.get("update_guards")
    if raw is None:
        return None
    return validate_policy(raw)


def is_enabled(run_or_policy: Mapping[str, Any] | None) -> bool:
    """Return `True` iff `run_or_policy` contains an `update_guards` block with `enabled=True`."""
    pol = optional(run_or_policy)
    return bool(pol is not None and pol.get("enabled") is True)


@dataclass(frozen=True)
class UpdateGuardsPolicy:
    """Typed, float-resolved view of a validated `update_guards` policy."""

    enabled: bool = True
    profile: str = "custom"
    enforce_strict_codec_range: bool = True
    require_bound_scalars: bool = False
    physical_inner_lr: float = 0.0
    physical_norm_safety: float = 5.0
    max_elem_abs: float = 100.0
    max_g_norm: float = 50.0
    g_norm_consistency: float = 5.0
    max_e_norm_ratio: float = 20.0
    max_expert_factor_abs: float = 20.0
    enforce_sparsity_bounds: bool = True
    density_tolerance: float = 1.50
    enforce_grant_scope: bool = False
    require_grant_ids: bool = False
    tokens_per_step: int = 4096
    grant_record_retention_tokens: int = 0
    redundant_pair_hold_ms: int = 30_000
    redundant_wrong_quarantines: bool = False
    max_tokens_per_round_cap: int = 0
    max_assignment_count_cap: int = 4096
    allow_unauthenticated_anchor_reset: bool = True
    require_signed_expert_evidence: bool = False
    norm_guard_enabled: bool = True
    norm_warmup_rounds: int = 3
    norm_mad_window: int = 32
    norm_floor: float = 1e-3
    norm_prior_rda: float = 0.0
    norm_prior_avg: float = 0.0
    norm_prior_router: float = 0.0
    norm_prior_expert: float = 0.0
    norm_prior_max_drift: float = 4.0
    norm_max_step_ratio: float = 1.15
    norm_all_reject_recovery_rounds: int = 3
    norm_stage_boundaries: tuple[int, ...] = ()
    norm_reject_mad_mult: float = 8.0
    norm_hard_mult: float = 10.0
    norm_clip_mult: float = 3.0
    direction_guard_enabled: bool = True
    direction_hard_reject: bool = False
    direction_min_weight_scale: float = 0.20
    direction_min_coherence: float = 0.08
    direction_min_cohort: int = 4
    direction_min_cosine: float = 0.0
    direction_min_sign_agree: float = 0.45
    direction_mac_numeric_tol: float = 0.05
    duplicate_guard_enabled: bool = True
    duplicate_window_rounds: int = 4
    near_dup_cosine: float = 0.995
    near_dup_max_cluster_size: int = 2
    near_dup_action: str = "downweight_cluster"
    exact_dup_action: str = "flag_and_downweight"
    max_version_lag: int = 2
    max_clock_skew_ms: int = 300_000
    max_weight_share: float = 0.25
    max_submissions_per_round: int = 2
    max_submissions_per_hour: int = 600
    aggregation_mode: str = "norm_clipped_mean"
    expert_aggregation_mode: str = "inherit"
    trim_fraction: float = 0.20
    robust_min_cohort: int = 5
    reputation_enabled: bool = True
    throttle_after_rejections: int = 3
    quarantine_after_rejections: int = 4
    revoke_after_rejections: int = 6
    revoke_min_distinct_rounds: int = 3
    reputation_decay_per_accept: float = 0.5
    reputation_window_s: int = 3600
    quarantine_duration_s: int = 900
    reputation_max_record_age_s: int = 3600
    math_validation_mode: str = "off"
    redundant_assign_rate: float = 0.02
    redundant_escrow_blocks: int = 0
    redundant_min_cosine: float = 0.85
    redundant_max_rel_l2: float = 0.50
    young_ramp_rounds: int = 10
    young_initial_weight: float = 0.10
    young_cohort_max_share: float = 0.20
    loss_probe_enabled: bool = False
    loss_probe_max_regression: float = 0.02
    loss_probe_every_rounds: int = 1
    loss_probe_expected_gain: float = 0.0
    loss_probe_blame_shortfall: float = 0.5
    recorded_ledger: bool = False
    # parts per million kept of the debt lane of a contributor whose class is not a hardware class
    debt_weight_unattested_ppm: int = PPM

    # Spot validation (absent = "off": nothing is sampled). Probabilities and tolerances as fractions.
    spot_validation: str = "off"
    spot_validator_pubkeys: tuple[str, ...] = ()
    spot_sample_rate: float = 0.0
    spot_weight_young: float = 1.0
    spot_weight_unattested: float = 1.0
    spot_weight_distrusted: float = 1.0
    spot_exact: bool = False
    spot_min_cosine: float | None = None
    spot_min_jaccard: float | None = None
    spot_max_norm_ratio: float | None = None
    spot_strikes_per_mismatch: int = 1
    spot_min_sign: float | None = None
    spot_min_paired_cosine: float | None = None
    spot_state_commitment: bool = False
    spot_data_span: bool = False
    spot_min_probe_gain: float | None = None
    spot_audit_every: int = 0
    norm_step_from_latest: bool = False
    norm_small_cohort_prior: bool = False
    physical_window_steps: int = 0
    e_norm_ratio_floor_prior: bool = False
    zero_fresh_guarded: bool = False
    spot_audit_steps: int = 0
    spot_continuation: bool = False
    small_cohort_reference_max_cohort: int = 0
    small_cohort_reference_min_cosine: float = 0.25
    small_cohort_reference_timeout_ms: int = 15_000

    @property
    def effective_expert_aggregation_mode(self) -> str:
        if self.expert_aggregation_mode == "inherit":
            return self.aggregation_mode
        return self.expert_aggregation_mode

    @property
    def effective_escrow_blocks(self) -> int:
        if self.redundant_escrow_blocks > 0:
            return int(self.redundant_escrow_blocks)
        if self.redundant_assign_rate <= 0.0:
            return 0
        import math
        return max(1, int(math.ceil(1.0 / self.redundant_assign_rate)))

    @property
    def effective_min_cosine(self) -> float:
        return self.direction_min_cosine - self.direction_mac_numeric_tol

    @classmethod
    def from_sealed(cls, raw: Mapping[str, Any] | None) -> "UpdateGuardsPolicy | None":
        if raw is None:
            return None
        v = validate_policy(raw)
        if not v["enabled"]:
            return None
        merged = dict(_DEFAULTS)
        merged.update(_PROFILE_OVERRIDES.get(str(v.get("profile")), {}))
        merged.update(v)
        return cls(
            enabled=bool(merged["enabled"]),
            profile=str(merged["profile"]),
            enforce_strict_codec_range=bool(merged["enforce_strict_codec_range"]),
            require_bound_scalars=bool(merged["require_bound_scalars"]),
            physical_inner_lr=merged["physical_inner_lr_ppm"] / PPM,
            physical_norm_safety=merged["physical_norm_safety_ppm"] / PPM,
            max_elem_abs=merged["max_elem_abs_ppm"] / PPM,
            max_g_norm=merged["max_g_norm_ppm"] / PPM,
            g_norm_consistency=merged["g_norm_consistency_ppm"] / PPM,
            max_e_norm_ratio=merged["max_e_norm_ratio_ppm"] / PPM,
            max_expert_factor_abs=merged["max_expert_factor_abs_ppm"] / PPM,
            enforce_sparsity_bounds=bool(merged["enforce_sparsity_bounds"]),
            density_tolerance=merged["density_tolerance_ppm"] / PPM,
            enforce_grant_scope=bool(merged["enforce_grant_scope"]),
            require_grant_ids=bool(merged["require_grant_ids"]),
            tokens_per_step=int(merged["tokens_per_step"]),
            grant_record_retention_tokens=int(merged["grant_record_retention_tokens"]),
            redundant_pair_hold_ms=int(merged["redundant_pair_hold_ms"]),
            redundant_wrong_quarantines=bool(merged["redundant_wrong_quarantines"]),
            max_tokens_per_round_cap=int(merged["max_tokens_per_round_cap"]),
            max_assignment_count_cap=int(merged["max_assignment_count_cap"]),
            allow_unauthenticated_anchor_reset=bool(merged["allow_unauthenticated_anchor_reset"]),
            require_signed_expert_evidence=bool(merged["require_signed_expert_evidence"]),
            norm_guard_enabled=bool(merged["norm_guard_enabled"]),
            norm_warmup_rounds=int(merged["norm_warmup_rounds"]),
            norm_mad_window=int(merged["norm_mad_window"]),
            norm_floor=merged["norm_floor_ppm"] / PPM,
            norm_prior_rda=merged["norm_prior_rda_ppm"] / PPM,
            norm_prior_avg=merged["norm_prior_avg_ppm"] / PPM,
            norm_prior_router=merged["norm_prior_router_ppm"] / PPM,
            norm_prior_expert=merged["norm_prior_expert_ppm"] / PPM,
            norm_prior_max_drift=merged["norm_prior_max_drift_ppm"] / PPM,
            norm_max_step_ratio=merged["norm_max_step_ratio_ppm"] / PPM,
            norm_all_reject_recovery_rounds=int(merged["norm_all_reject_recovery_rounds"]),
            norm_stage_boundaries=tuple(int(x) for x in (merged.get("norm_stage_boundaries") or ())),
            norm_reject_mad_mult=merged["norm_reject_mad_mult_ppm"] / PPM,
            norm_hard_mult=merged["norm_hard_mult_ppm"] / PPM,
            norm_clip_mult=merged["norm_clip_mult_ppm"] / PPM,
            direction_guard_enabled=bool(merged["direction_guard_enabled"]),
            direction_hard_reject=bool(merged["direction_hard_reject"]),
            direction_min_weight_scale=merged["direction_min_weight_scale_ppm"] / PPM,
            direction_min_coherence=merged["direction_min_coherence_ppm"] / PPM,
            direction_min_cohort=int(merged["direction_min_cohort"]),
            direction_min_cosine=merged["direction_min_cosine_ppm"] / PPM,
            direction_min_sign_agree=merged["direction_min_sign_agree_ppm"] / PPM,
            direction_mac_numeric_tol=merged["direction_mac_numeric_tol_ppm"] / PPM,
            duplicate_guard_enabled=bool(merged["duplicate_guard_enabled"]),
            duplicate_window_rounds=int(merged["duplicate_window_rounds"]),
            near_dup_cosine=merged["near_dup_cosine_ppm"] / PPM,
            near_dup_max_cluster_size=int(merged["near_dup_max_cluster_size"]),
            near_dup_action=str(merged["near_dup_action"]),
            exact_dup_action=str(merged["exact_dup_action"]),
            max_version_lag=int(merged["max_version_lag"]),
            max_clock_skew_ms=int(merged["max_clock_skew_ms"]),
            max_weight_share=merged["max_weight_share_ppm"] / PPM,
            max_submissions_per_round=int(merged["max_submissions_per_round"]),
            max_submissions_per_hour=int(merged["max_submissions_per_hour"]),
            aggregation_mode=str(merged["aggregation_mode"]),
            expert_aggregation_mode=str(merged["expert_aggregation_mode"]),
            trim_fraction=merged["trim_fraction_ppm"] / PPM,
            robust_min_cohort=int(merged["robust_min_cohort"]),
            reputation_enabled=bool(merged["reputation_enabled"]),
            throttle_after_rejections=int(merged["throttle_after_rejections"]),
            quarantine_after_rejections=int(merged["quarantine_after_rejections"]),
            revoke_after_rejections=int(merged["revoke_after_rejections"]),
            revoke_min_distinct_rounds=int(merged["revoke_min_distinct_rounds"]),
            reputation_decay_per_accept=merged["reputation_decay_per_accept_ppm"] / PPM,
            reputation_window_s=int(merged["reputation_window_s"]),
            quarantine_duration_s=int(merged["quarantine_duration_s"]),
            reputation_max_record_age_s=int(merged["reputation_max_record_age_s"]),
            math_validation_mode=str(merged["math_validation_mode"]),
            redundant_assign_rate=merged["redundant_assign_rate_ppm"] / PPM,
            redundant_escrow_blocks=int(merged["redundant_escrow_blocks"]),
            redundant_min_cosine=merged["redundant_min_cosine_ppm"] / PPM,
            redundant_max_rel_l2=merged["redundant_max_rel_l2_ppm"] / PPM,
            young_ramp_rounds=int(merged["young_ramp_rounds"]),
            young_initial_weight=merged["young_initial_weight_ppm"] / PPM,
            young_cohort_max_share=merged["young_cohort_max_share_ppm"] / PPM,
            loss_probe_enabled=bool(merged["loss_probe_enabled"]),
            loss_probe_max_regression=merged["loss_probe_max_regression_ppm"] / PPM,
            loss_probe_every_rounds=int(merged["loss_probe_every_rounds"]),
            loss_probe_expected_gain=merged["loss_probe_expected_gain_ppm"] / PPM,
            loss_probe_blame_shortfall=merged["loss_probe_blame_shortfall_ppm"] / PPM,
            recorded_ledger=bool(merged.get("recorded_ledger", False)),
            debt_weight_unattested_ppm=int(merged.get(DEBT_CAP_KEY, PPM)),
            spot_validation=str(merged.get("spot_validation", "off")),
            spot_validator_pubkeys=tuple(str(x) for x in (merged.get("spot_validator_pubkeys") or ())),
            spot_sample_rate=int(merged.get("spot_sample_rate_ppm", 0)) / PPM,
            spot_weight_young=int(merged.get("spot_weight_young_ppm", PPM)) / PPM,
            spot_weight_unattested=int(merged.get("spot_weight_unattested_ppm", PPM)) / PPM,
            spot_weight_distrusted=int(merged.get("spot_weight_distrusted_ppm", PPM)) / PPM,
            spot_exact=bool(merged.get("spot_exact", False)),
            spot_min_cosine=(None if "spot_min_cosine_ppm" not in merged else int(merged["spot_min_cosine_ppm"]) / PPM),
            spot_min_jaccard=(None if "spot_min_jaccard_ppm" not in merged else int(merged["spot_min_jaccard_ppm"]) / PPM),
            spot_max_norm_ratio=(None if "spot_max_norm_ratio_ppm" not in merged else int(merged["spot_max_norm_ratio_ppm"]) / PPM),
            spot_strikes_per_mismatch=int(merged.get("spot_strikes_per_mismatch", 1)),
            spot_min_sign=(None if "spot_min_sign_ppm" not in merged else int(merged["spot_min_sign_ppm"]) / PPM),
            spot_min_paired_cosine=(None if "spot_min_paired_cosine_ppm" not in merged else int(merged["spot_min_paired_cosine_ppm"]) / PPM),
            spot_state_commitment=bool(merged.get("spot_state_commitment", False)),
            spot_data_span=bool(merged.get("spot_data_span", False)),
            spot_min_probe_gain=(None if "spot_min_probe_gain_ppm" not in merged else int(merged["spot_min_probe_gain_ppm"]) / PPM),
            spot_audit_every=int(merged.get("spot_audit_every", 0)),
            norm_step_from_latest=bool(merged.get("norm_step_from_latest", False)),
            norm_small_cohort_prior=bool(merged.get("norm_small_cohort_prior", False)),
            physical_window_steps=int(merged.get("physical_window_steps", 0)),
            e_norm_ratio_floor_prior=bool(merged.get("e_norm_ratio_floor_prior", False)),
            zero_fresh_guarded=bool(merged.get("zero_fresh_guarded", False)),
            spot_audit_steps=int(merged.get("spot_audit_steps", 0)),
            spot_continuation=bool(merged.get("spot_continuation", False)),
            small_cohort_reference_max_cohort=int(merged.get("small_cohort_reference_max_cohort", 0)),
            small_cohort_reference_min_cosine=int(merged.get("small_cohort_reference_min_cosine_ppm", 250_000)) / PPM,
            small_cohort_reference_timeout_ms=int(merged.get("small_cohort_reference_timeout_ms", 15_000)),
        )

    @classmethod
    def from_run_object(cls, run_or_policy: Mapping[str, Any] | None) -> "UpdateGuardsPolicy | None":
        if not isinstance(run_or_policy, Mapping):
            return None
        return cls.from_sealed(run_or_policy.get("update_guards"))
