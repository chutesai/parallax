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


# The PRODUCTION profile: what a production run seals as its `update_guards` block, and what the production
# policy (mesh/control/production_policy.py) holds every key of that block to. It is the named profile
# `public_v2` plus the keys below. They are NOT part of `_PUBLIC_V2_OVERRIDES`: a sealed block that names
# `profile: public_v2` and leaves them out (every proof run sealed before them) reads exactly as it did.
#   recorded_ledger (design ruling, design ruling): REQUIRED True in production. Only with it does an
#   independent checker derive every ramp position, reputation factor and quarantine from the record chain;
#   without it a ramp position claimed early from rounds of another fragment and the gain of an identity
#   spared both reputation factors cannot be decided from the records.
PUBLIC_V2_PRODUCTION_KEYS: dict[str, Any] = {"recorded_ledger": True}


def public_v2_production_policy(**overrides: Any) -> dict[str, Any]:
    """Return the validated production profile: `public_v2_policy()` plus `PUBLIC_V2_PRODUCTION_KEYS`."""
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
})

# (min_val, max_val) inclusive bounds for every unsigned integer field
_UINT_BOUNDS: dict[str, tuple[int, int]] = {
    "v": (1, 1),
    "physical_inner_lr_ppm": (0, 10_000_000),
    "physical_norm_safety_ppm": (1_000_000, 100_000_000),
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
}

_CHOICE_FIELDS: dict[str, tuple[str, ...]] = {
    "profile": PROFILES,
    "aggregation_mode": AGGREGATION_MODES,
    "expert_aggregation_mode": EXPERT_AGGREGATION_MODES,
    "near_dup_action": NEAR_DUP_ACTIONS,
    "exact_dup_action": EXACT_DUP_ACTIONS,
    "math_validation_mode": MATH_VALIDATION_MODES,
}

# Keys that are NOT in `_DEFAULTS`: a sealed block that does not name one is byte for byte what it was
# before the key existed, and the behaviour is the one before the key.
#   recorded_ledger: True => the reputation ledger and the new-identity ramp are a function of the signed
#   record chain alone (mesh/guards/recorded_ledger.py): every record carries the ledger time of its round
#   and the frontier of records its merge read, refusals count when their row is committed, expiry is by
#   the recorded time, the reputation factor acts once (in the merge), and an independent checker derives
#   every ramp position, factor and quarantine refusal exactly.
OPTIONAL_KEYS = frozenset({"recorded_ledger"})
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
    for k, v in raw.items():
        if k in _BOOL_FIELDS:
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
        )

    @classmethod
    def from_run_object(cls, run_or_policy: Mapping[str, Any] | None) -> "UpdateGuardsPolicy | None":
        if not isinstance(run_or_policy, Mapping):
            return None
        return cls.from_sealed(run_or_policy.get("update_guards"))
