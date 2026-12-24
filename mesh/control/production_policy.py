"""Single explicit launch and sealing policy table for public production runs.

Every sealed key in RunObject v2, canon_corpus, and legacy_trunk_home, every
template directive, and every prepare/finalize launch flag has exactly one row
in ``POLICY_TABLE`` assigning its class:

- ``REQUIRED``:   must be sealed/present (and enabled where applicable) on a
                  public ``--production`` run.
- ``ALLOWED``:    permitted (optional) on a ``--production`` run.
- ``PROOF_ONLY``: refused with ``--production``; permitted on non-production
                  proof/simulator runs.
- ``FORBIDDEN``:  refused always (enabling/using is never permitted).

``--production`` launch checks and runtime production run-object checks enforce
this table in one place. Adding a new sealed key or launch flag without a row
in ``POLICY_TABLE`` fails ``check_table_completeness()``.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
import hashlib
import inspect
import json
import logging
import math
import os
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from mesh.control import (
    canon_corpus_policy as CCP,
    schema as S,
    trunk_authority as TA,
    trunk_outage as TO,
    update_guards as UG,
    wide_area as _WA,
)
from mesh.runtime.backbone import trunk_egress as TE
from mesh.runtime.trunk_syncer import compact as _trunk_compact, dist as _trunk_dist, zblob

_LOG = logging.getLogger(__name__)


class PolicyClass(str, Enum):
    REQUIRED = "REQUIRED"
    ALLOWED = "ALLOWED"
    PROOF_ONLY = "PROOF-ONLY"
    FORBIDDEN = "FORBIDDEN"


@dataclass(frozen=True)
class PolicyRow:
    key: str
    policy_class: PolicyClass
    reason: str
    owner_decision: bool = False
    # True for schema-required boolean fields whose value must stay False (enabling is FORBIDDEN).
    boolean_off_only: bool = False
    # Cross-key production requirements: when this key is active in production,
    # every key listed here MUST also be sealed/active.
    requires_keys: tuple[str, ...] = ()


class ProductionPolicyError(ValueError):
    """Raised when a RunObject or launch input violates POLICY_TABLE."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


# What each canon_corpus.grant_runtime subkey is, and what production accepts for it (the floor and why).
GRANT_RUNTIME_ROW_REASONS: dict[str, str] = {
    "group_commit": "grant commits through the group committer; production: must be true (false routes Issue to a batcher "
                    "with no per-identity backlog cap, no duplicate-waiter cap and no Issue flood limit: one learner fills the queue)",
    "issue_batch": "batch Issue requests; either value keeps the group committer's per-identity limits",
    "forward_cache": "relay cache of the forward channel to the grant authority; either value (a cache of connections, no admission decision)",
    "auth_cache": "cache of verified learner authorization per request; either value (entries are bounded and expire with the admission record)",
    "batch_retire": "retire replay scopes in batches; either value (the same rows are retired)",
    "collect_ms": "time a commit batch collects requests, 1..100 ms (schema); any value in range",
    "max_issue_batch": "Issue requests per commit, 1..32 (schema); any value in range",
    "max_complete_batch": "Complete requests per commit, 1..32 (schema); any value in range",
    "issue_backlog_cap": "waiting Issue requests, 1..512 (schema); production: at least 4 times max_per_identity_issues",
    "complete_backlog_cap": "waiting Complete requests, 1..512 (schema); production: at least 4 times max_per_identity_completes",
    "max_per_identity_issues": "waiting Issue requests of ONE identity, 1..16 (schema); production: at most a quarter of "
                               "issue_backlog_cap, so no identity (or its retries) holds more than a quarter of the queue",
    "max_per_identity_completes": "waiting Complete requests of ONE identity, 1..32 (schema); production: at most a quarter of complete_backlog_cap",
    "max_issues_per_identity_window": "Issue requests one identity may send per issue_flood_window_ms; production: at least 1 "
                                      "(0 means NO limit in the handler) and at most 16 a second over the window",
    "max_age_ms": "age after which a waiting request is refused, 10 s..1 day (schema); any value in range",
    "max_two_tier_issue_batch": "Issue requests per commit with the learner tier, 1..32 (schema); any value in range",
    "issue_batch_collect_ms": "time the Issue batcher collects, 1..100 ms (schema); any value in range",
    "issue_flood_window_ms": "window of the per-identity Issue limit, 100 ms..10 min (schema); judged with max_issues_per_identity_window",
    "reclaim_max_per_tick": "expired ranges reclaimed per tick, 1..256 (schema); any value in range",
    "reclaim_budget_ms": "time a reclaim tick may take, 10 ms..10 s (schema); any value in range",
}
GRANT_RUNTIME_MAX_ISSUES_PER_SECOND = 16     # four times the default (40 per 10 s)
GRANT_RUNTIME_MIN_QUEUE_SHARES = 4           # one identity: at most a quarter of a queue


def _rows(
    prefix: str,
    keys: Iterable[str],
    policy_class: PolicyClass,
    reason: str,
    *,
    owner_decision: bool = False,
    boolean_off_only: bool = False,
) -> list[PolicyRow]:
    return [
        PolicyRow(
            key=f"{prefix}.{k}",
            policy_class=policy_class,
            reason=reason,
            owner_decision=owner_decision,
            boolean_off_only=boolean_off_only,
        )
        for k in keys
    ]


# ---------------------------------------------------------------------------
# ONE explicit policy table for every sealed key and launch flag
# ---------------------------------------------------------------------------

_RUN_SCHEMA_CORE_REQUIRED = (
    "v",
    "run_id",
    "run_genesis_id",
    "lineage_id",
    "protocol_version_min",
    "protocol_version_max",
    "domain_version",
    "geometry",
    "packages",
    "norm_max",
    "admission_policy",
    "allowed_capacity_classes",
    "token_issuer_kids",
    "rank_count",
    "weight_mode",
    "quorum_f_num",
    "quorum_f_den",
    "w_min",
    "max_outstanding_ranges",
    "young_outstanding_ranges",
    "probation_windows",
    "abandon_budget_ppm",
    "max_range_tokens",
    "max_part_tokens",
    "replay_window_keys",
    "max_parts_per_range",
    "archive_reserve_keys",
    "retained_head_window",
    "route_generation",
    "route_map_cid",
    "route_map_digest",
    "owner_policy",
    "capability_policy",
    "durability_mode",
    "diversity_mode",
    "timing",
    "limits",
    "selection",
    "m_min",
    "genesis_seed",
    "execution_profile",
    "model",
    "capability_limits",
    "rate_limits",
    "cluster_map_cid",
    "cluster_map_digest",
    "aggregation_policy",
    "async_policy",
    "sybil_policy",
    "rollout",
)

_RUN_ALLOWED_KEYS = (
    "corpus_manifest_cid",
    "cluster_geneses_cid",
    "genesis_digest",
    "join_cert_max_lifetime_ms",
    "lead_fleet_tokens",
    "lead_young_tokens",
    "lead_young_inc_tokens",
    "reserve",
    "residency_caps",
    "ownership_ranges",
    "native_owner_layout",
    "native_exports_cid",
    "native_initialization",
    "native_learner_roster",
    "native_ready_groups",
    "native_input_completion",
    "native_checkpoints",
    "native_departure",
    "native_training",
    "native_member_history",
    "native_fold_replay",
    "native_fold_round",
    "native_faa_paging",
    "native_faa_mount",
    "native_faa_seed",
    "native_faa_backward",
    "native_trunk_model",
    "standby_policy",
    "verification_policy",
    "recompute_policy",
)

_CANON_REQUIRED_KEYS = (
    "v",
    "manifest_cid",
    "manifest_digest",
    "manifest_merkle_root",
    "tokenizer_sha256",
    "stage",
    "stage_tokens",
    "val_digests",
    "block_server_urls",
    "server_tls_sha256",
    # security lane row B5: at least two reports before a block is quarantined (prepare always seals it)
    "corrupt_quarantine_threshold",
)

_CANON_ALLOWED_KEYS = (
    "manifest_revision",
    "blocks_per_grant",
    "eval_every_steps",
    "eval_windows_per_node",
    "grant_shards",
    "grant_runtime",
    "mix_weights_cid",
    "mix_weights_sha256",
)

_LTH_REQUIRED_KEYS = (
    "v",
    "run_id",
    "relays",
    "auth_mode",
    "home_pubkeys",
    "genesis_sha256",
    "expert_lane_config",
)

_LTH_ALLOWED_KEYS = (
    "H",
    "accum_rows",
    "admission_poll_s",
    "anchor_windows",
    "anchored_due",
    "ckpt_min_replicas",
    "client_mode",
    "close_budget",
    "close_gap_factor",
    "close_workers",
    "commit_dedicated_channel",
    "compact_record_stats",
    "debt_density_ratio",
    "debt_lane",
    "debt_leak_after",
    "debt_leak_decay",
    "debt_leak_threshold",
    "debt_max_age",
    "debt_offer_scale",
    "declare_nominal",
    "density_policy",
    "density_schedule",
    "dynamic_roster",
    "ef_beta",
    "exact_publication",
    "expert_lane",
    "fixed_round_clock_s",
    "fold_at_intake",
    "fold_on_install",
    "fold_threads",
    "fragment_hydrate",
    "gdn2_scalar_sync",
    "handoff_timeout_s",
    "home_map",
    "hydrate_mbps",
    "hydrate_workers",
    "initial_round_window_s",
    "install_foreach",
    "install_mode",
    "keep_blobs",
    "learner_session_lease_s",
    "live_digest_compare",
    "live_roster_rounds",
    "max_tokens_per_step",
    "memory",
    "microbatch_rows",
    "min_cohort",
    "multi_fragment_poll",
    "n_fragments",
    "n_homes",
    "offer_coding",
    "outage",
    "outer_lr",
    "outer_momentum_rule",
    "p1_partial",
    "paged_ingest",
    "parallel_fragment_close",
    "poll_interval_ms",
    "poll_workers",
    "publication_residual",
    "r0_track_alpha",
    "radial_target",
    "rda_amp",
    "rda_cap_ref",
    "relay_ids",
    "relay_keep_absolutes",
    "relay_keep_blobs",
    "relay_keep_checkpoints",
    "relay_offer_copies",
    "respawn_delay_s",
    "rewarm_steps",
    "router_family",
    "run_epoch",
    "schedule_by_version",
    "sensitive_density",
    "signed_terms",
    "slack_steps",
    "small_fleet_cohort",
    "state_device",
    "streaming_intake_decode",
    "successor_profile",
    "tau",
    "tick_s",
    "view_handoff_budget_s",
    "weight_quality_exp",
)

_PREPARE_ALLOWED_FLAGS = (
    "work_dir",
    "shape",
    "template",
    "production",
    "canon_manifest",
    "val_dir",
    "cidx_cache_dir",
    "block_server_urls",
    "tls_san_ips",
    "per_host_certs_json",
    "mix_weights_json",
    "signed_mix_weights",
    "stage_tokens",
    "blocks_per_grant",
    "eval_every_steps",
    "eval_windows_per_node",
    "relay_count",
    "relay_hosts",
    "inventory",
    "enable_tls",
    "open_admission_quorum",
    "open_admission_require_attestation",
    "open_admission_max_nodes",
    "open_admission_class_limits",
    "open_admission_class_min_available_gib",
    "class_template_classes",
    "shard_tokens",
    "lr_warmup_tokens",
    "measured_tok_s",
    "run_days",
    "warmup_hours",
    "lr_peak",
    "lr_schedule_json",
    "journal_verify",
    "pxp2p",
    "stage_only",
)

_FINALIZE_ALLOWED_FLAGS = (
    "work_dir",
    "shape",
    "template",
    "production",
    "rate_mib_s",
    "timing_margin",
    "relay_ip",
    "relay_specs_json",
    "trunk_home_specs_json",
    "export_json",
    "class_template_classes",
    "owner_host_genesis_bank",
    "trunk_homes",
    "trunk_roster",
    "trunk_genesis_json",
    "home_status_port_base",
    "checkpoint_free",
    "from_backbone_checkpoint",
    "trunk_outage",
    "view_handoff_budget_s",
    "accum_rows",
    "microbatch_rows",
    "journal_verify",
    "trunk_publication_zstd_level",
    "trunk_publication_zstd_library",
    "trunk_offer_coding",
    "lead_fleet_tokens",
    "grant_target_s",
    "validator_quorum_json",
    "pxp2p",
)

# ---------------------------------------------------------------------------
# Nested requirements for REQUIRED blocks on public --production runs
# ---------------------------------------------------------------------------

# Reviewed public production profile: every update_guards key MUST equal
# UG.public_v2_production_policy() except the short named calibration table below. That profile is the named
# profile public_v2 plus UG.PUBLIC_V2_PRODUCTION_KEYS (recorded_ledger: True; design ruling, design ruling).
_UG_REVIEWED_PROFILE: dict[str, Any] = UG.validate_policy(UG.public_v2_production_policy())
# Design ruling: REQUIRED True on every production run, refused by its own name.
_UG_RECORDED_LEDGER_REASON = (
    "design ruling: REQUIRED True in production; the reputation ledger and the "
    "new-identity ramp are then a function of the signed record chain and an independent checker derives every "
    "ramp position, reputation factor and quarantine (without it a ramp position claimed early from rounds of "
    "another fragment and the gain of an identity spared both reputation factors stay open); a proof run is "
    "not asked for it and, without the key, runs the path before the key"
)
# Design ruling: the four aggregate bound keys are REQUIRED whenever
# legacy_trunk_home.publication_additive is sealed in production (cross-key rule). Proof runs are not
# asked: other lanes' proof runs seal the additive key without bounds.
PUBLICATION_ADDITIVE_REQUIRED_BOUND_KEYS: tuple[str, ...] = tuple(TA.AGGREGATE_BOUND_KEYS)
_AGGREGATE_BOUND_REQUIRED_WITH_ADDITIVE = (
    "; design ruling: REQUIRED with publication_additive in production (a production "
    "template or run object that seals legacy_trunk_home.publication_additive without all four aggregate bound "
    "keys is refused naming each missing key: without them the remainder shift a record states is trusted); "
    "without the additive key it is optional; a proof run that seals the additive key without the bounds is "
    "not refused"
)

# Short named list of per-model / per-scale calibration keys allowed to vary
# from public_v2_policy() within tight inclusive (min, max) production bounds.
UG_PRODUCTION_CALIBRATION_RANGES: dict[str, tuple[int, int]] = {
    "tokens_per_step": (1024, 131_072),
    "physical_inner_lr_ppm": (1, 50_000),
    "norm_prior_avg_ppm": (1_000, 10_000_000),
    "norm_prior_rda_ppm": (1_000, 20_000_000),
    "norm_prior_router_ppm": (1_000, 50_000_000),
    "norm_prior_expert_ppm": (1_000, 20_000_000),
    "max_g_norm_ppm": (100_000, 200_000_000),
    "max_elem_abs_ppm": (1_000_000, 250_000_000),
    "max_expert_factor_abs_ppm": (100_000, 50_000_000),
    "grant_record_retention_tokens": (1_000_000, 10**14),
    "physical_window_steps": (1, 4096),
}

# The calibration rule keys of an internal lane (design ruling of 2026-12-19): REQUIRED in production.
# The boolean keys (UG.GUARD_PRODUCTION_PINNED_RULE_KEYS) are part of the production profile and pinned True,
# each refused by its own name when left out or sealed off. physical_window_steps is a per-shape calibration
# key in UG_PRODUCTION_CALIBRATION_RANGES above (REQUIRED in 1..4096; 0 = "no window" is refused).
UG_PRODUCTION_REQUIRED_RULE_KEYS: tuple[str, ...] = tuple(UG.GUARD_PRODUCTION_PINNED_RULE_KEYS)
_UG_REQUIRED_RULE_KEY_REASON = (
    "design ruling of 2026-12-19 (an internal lane): REQUIRED True in production; the calibration of the "
    "update guards to a real learner. The first production run on hardware (a hardware run) was sealed without it "
    "and its one honest learner was refused, quarantined and recommended for revocation; a proof run is not "
    "asked for it and, without the key, runs the rule before the key"
)
_UG_PHYSICAL_WINDOW_REASON = (
    "design ruling of 2026-12-19 (an internal lane): REQUIRED per-shape calibration key within 1..4096 "
    "(the learner's fragment period: an offer cites one grant and carries the learner's whole window, so the "
    "physical norm bound counts at least this many steps); a launch seals the value of its shape's "
    "calibration record (ops/launch/fine3/guard_calibration/<shape>.json)"
)

# The calibration record of a SHAPE (a product file, one per shape): the per-shape update_guards keys a
# production launch seals, measured on recorded honest offers at that shape (RUN_PRODUCTION_SHAPE.md, "How a
# calibration record is made"). A production prepare and finalize hold the template to the record of the
# shape it names: no record, no production launch of that shape.
GUARD_CALIBRATION_DIR: Path = Path(__file__).resolve().parents[2] / "ops" / "launch" / "fine3" / "guard_calibration"
# sealed key -> "equal": the template seals exactly the record's value; "at_least": never below it
GUARD_CALIBRATION_RECORD_KEYS: dict[str, str] = {
    "norm_prior_avg_ppm": "equal",
    "norm_prior_rda_ppm": "equal",
    "physical_window_steps": "equal",
    "physical_inner_lr_ppm": "at_least",
}
# The scope of a record (design ruling of 2026-12-19). "reviewed": any production run. "provisional": only
# a run whose template names the record's digest (template key guard_calibration_record_sha256: the sha256 of
# the record file) and that does not admit learners beyond the operator's own: the run whose purpose is to
# extend the record. NOTHING a run seals can say "only these participant keys": production requires open
# admission and forbids pre-sealed identities. The strictest sealed thing that exists is asked instead:
# open_admission.require_attestation true (the admission signers admit only what their attestation check
# passes) and open_admission.max_nodes at most GUARD_PROVISIONAL_MAX_NODES. Who is admitted inside that
# bound is still decided by the operator's validators at run time, not by the seal.
GUARD_CALIBRATION_SCOPES: tuple[str, ...] = ("provisional", "reviewed")
GUARD_CALIBRATION_DIGEST_KEY = "guard_calibration_record_sha256"
GUARD_PROVISIONAL_MAX_NODES = 16
# The same digest as a SEALED FIELD of the run object (design ruling 3 with design ruling, the
# integration lane's item): update_guards.calibration_record_sha256, sealed by the template command beside the
# values it vouches for. REQUIRED in production together with the calibration keys. Every process that judges a
# sealed production run object (`enforce_run_object_policy`) reads it and holds the block to the record of that
# digest and to the record's scope; no file path and no environment variable names the record.
UG_CALIBRATION_RECORD_KEY = UG.CALIBRATION_RECORD_KEY
_UG_CALIBRATION_RECORD_REASON = (
    "design rulings 1 and 3 with design ruling: REQUIRED in production together with the calibration "
    "keys: the sha256 of the guard calibration record (ops/launch/fine3/guard_calibration/<shape>.json) the "
    "block's priors, window and physical rate were sealed from, 64 lowercase hex; a production run object is "
    "held to the record of that digest (its values, and its scope: a provisional record at most 16 nodes) and a "
    "digest no record has is refused; absent on a run that is not production: no record is named and nothing "
    "changes"
)

# Trunk aggregation modes no run may seal (update_guards.validate_policy refuses them for every run): a home
# must always be movable, a guarded trunk round is replayed from the numbers pinned in its record, and these
# two modes pin nothing. Production checks this by name below; it does not rely on the pin of
# update_guards.aggregation_mode to the reviewed profile's value.
UG_UNREPLAYABLE_TRUNK_AGGREGATION_MODES: tuple[str, ...] = tuple(UG.UNREPLAYABLE_TRUNK_AGGREGATION_MODES)
_UG_AGGREGATION_MODE_REASON = (
    "a home must always be movable: the trunk aggregation mode must be one a successor home can replay from "
    "the record's pins (trimmed_mean and coord_median pin nothing and are refused for every run); "
    "public production pins it to the reviewed public_v2_policy() value"
)

_UG_FORBIDDEN_KEYS = ("allow_unauthenticated_anchor_reset",)
_UG_PROFILE_META_KEYS = ("profile",)
# Sealed only on a proof run (design ruling 5 of design ruling).
_UG_PROOF_ONLY_KEYS = ("ledger_clock_bound_ms", "reference_verdicts")
_UG_REFERENCE_VERDICTS_REASON = (
    "design ruling 1 (design ruling): PROOF-ONLY until the reference machine signs its verdicts and the "
    "home names them in its records (only the checkers' side exists); REQUIRED before a public run that seals "
    "a reference machine, so that no reference strike is taken on a home's word"
)
_UG_LEDGER_CLOCK_BOUND_REASON = (
    "design ruling 5 (design ruling): PROOF-ONLY. With it the independent checkers hold the recorded "
    "ledger's time against the times the learners signed, so a home cannot erase or prolong a quarantine by "
    "moving its own clock unseen. It has sealed no real run: no bound has been measured against the clocks "
    "of real learners, and a bound too tight reports an honest home"
)

# Spot validation of the math (update_guards.spot_*; mesh/guards/spot_validator.py): PROOF-ONLY except
# `spot_data_span`, which is ALLOWED (signed batch spans used by both spot audit and the live CPU
# small-cohort reference screen). Every other spot_* key stays PROOF-ONLY and is refused by name.
_UG_SPOT_ALLOWED_KEYS: tuple[str, ...] = ("spot_data_span",)
_UG_SPOT_ALLOWED_REASON = (
    "an internal lane: signed data span (Envelope.data_span, mesh/guards/spot_span.py) naming the exact granted "
    "batches trained in a window; verified by trunk homes against grant records and rechecked by both "
    "independent checkers (test_home, test_checker_spans, prove_small_cohort_native_cpu). "
    "ALLOWED in production so the live CPU small-cohort reference worker can replay exact granted windows"
)
_UG_SPOT_PROOF_ONLY_KEYS: tuple[str, ...] = tuple(sorted(UG.SPOT_KEYS - set(_UG_SPOT_ALLOWED_KEYS)))
_UG_SPOT_PROOF_ONLY_REASON = (
    "an internal lane: spot validation of the math by the operator's trusted machines; proof-only: proven with real "
    "processes for the simulator's deterministic learner only (spot_exact). REQUIRED once (1) a replay backend "
    "for the native learner exists that reproduces a real offer from recorded inputs (the learner's optimizer "
    "state, installed fragment and expert versions and batch timeline are in no record today), (2) the honest "
    "spread of the statistic is measured on real GB10 kernels and between a Mac learner and a Spark replay and "
    "the tolerances are sealed from it, and (3) the relays' retained offers are readable by the spot validator "
    "for as long as a sampled unit waits (TRUST_SPOT.md)"
)

# The debt-lane cap for contributors whose attestation class is not a hardware class
# (update_guards.debt_weight_unattested_ppm): PROOF-ONLY. A production run that seals it is refused by the
# key's own name, at any value. What would make it sealable in production is in the reason.
_UG_DEBT_CAP_PROOF_ONLY_KEYS: tuple[str, ...] = tuple(sorted(UG.DEBT_CAP_KEYS))
_UG_DEBT_CAP_PROOF_ONLY_REASON = (
    "an internal lane: parts per million kept of the DEBT lane of an accepted trunk contributor whose attestation "
    "class is not a hardware class (absent = 1000000 = no cap); the record names every capped contributor "
    "and both independent checkers recompute who must be capped. Proof-only: it needs run.attestation, which "
    "is itself proof-only; it is proven on a real home with a class table, not with admission records of a "
    "real fleet; and a capped learner still drops the share of its debt the record says was applied "
    "(s_debt), although the home merged only ppm / 1e6 of it. REQUIRED once attestation is production, the "
    "learner carries what was not credited, and the value is sealed from a measured run"
)

_UG_SMALL_COHORT_REF_ALLOWED_KEYS: tuple[str, ...] = tuple(sorted(UG.SMALL_COHORT_REF_KEYS))
_UG_SMALL_COHORT_REF_ALLOWED_REASON = (
    "an internal lane: synchronous pre-merge reference-worker screen for small cohorts (1..N offers), checking "
    "direction and scale against the live native_cpu reference worker (RunStack + PubFollower + CorpusBlocks) "
    "on the home's CPU host before merging. ALLOWED in production: refuses sign-flip and 20x-scale lies at "
    "cohorts 1..10 with 0 honest refusals, hostile matrix and kept bundles identical (test_native_cpu_reference_worker, "
    "prove_small_cohort_native_cpu, pilot_four_hosts.json)"
)

_UG_PROFILE_PINNED_KEYS = tuple(
    sorted(
        set(UG.ALLOWED_KEYS)
        - set(UG_PRODUCTION_CALIBRATION_RANGES)
        - set(_UG_FORBIDDEN_KEYS)
        - set(_UG_PROFILE_META_KEYS)
        - set(_UG_PROOF_ONLY_KEYS)
        - set(_UG_SPOT_ALLOWED_KEYS)
        - set(_UG_SPOT_PROOF_ONLY_KEYS)
        - set(_UG_DEBT_CAP_PROOF_ONLY_KEYS)
        - set(_UG_SMALL_COHORT_REF_ALLOWED_KEYS)
        - {UG.CALIBRATION_RECORD_KEY}      # a name, not a rule of the profile: its own REQUIRED row
    )
)

_TRANSPORT_SECURITY_REQUIRED_KEYS = ("v", "tls_required", "run_ca_sha256", "mtls_control")
# What the sealed mtls_control=True is enforced to mean (TRUST_PQ.md, "mtls_control: what it covers").
_TRANSPORT_SECURITY_MTLS_CONTROL_REASON = (
    "public production requires mtls_control=True: mutual TLS on the links between trusted nodes. Enforced: "
    "(1) control store: a voter is not started without client certificate authentication on its client and peer "
    "ports, and a client without a run CA certificate is refused before it dials; (2) validator signers accept "
    "only a caller whose run CA certificate has the admission coordinator's role, and the coordinator must "
    "present it; (3) relay methods only homes and relays call need a run CA certificate of a trusted role, "
    "checked before the signed statement, ONLY where transport_security.control_port_offset is sealed (gRPC "
    "cannot ask for a certificate on the port learners use). Learners hold no certificate: their calls are "
    "authenticated per request by signatures and an admission record"
)
# The second gRPC port that requires a run CA client certificate (distance from the public port).
_TRANSPORT_SECURITY_CONTROL_PORT_KEYS = ("control_port_offset",)
_TRANSPORT_SECURITY_CONTROL_PORT_REASON = (
    "second gRPC port per server that requires a run CA client certificate, and certificate roles on the "
    "trusted-only relay methods: proven with real processes on a relay-shaped server, not yet in a whole "
    "production-shape run (relay worker processes do not open the port; firewall rules and the run document do "
    "not name it); becomes ALLOWED when such a run passes with it sealed, REQUIRED when the relay's trusted-only "
    "methods must not rest on signed statements alone"
)
# Hybrid post-quantum key exchange on every TLS link: off | preferred | required.
_TRANSPORT_SECURITY_PROOF_ONLY_KEYS = ("pq_kex",)
# Epoch content keys (mesh/control/content_keys.py): blobs sealed once, key released by k of n validators.
_TRANSPORT_SECURITY_CONTENT_KEYS = (
    "content_keys", "content_key_threshold", "content_key_dealers", "content_key_publishers", "content_key_auditors",
    "content_key_gateways",
)
_TRANSPORT_SECURITY_CONTENT_KEYS_REASON = (
    "epoch content keys with k-of-n release, sealed at the relay's serving edge: relays serve readers that are "
    "not a proven relay or home sealed envelopes on the trunk reads (version blobs, absolutes, blobs by id); the "
    "validators' share holders live in the admission signers and the coordinator is the gateway. The ALLOWED "
    "condition is NOT met: the expert lane (SyncExperts, FetchBundle, keyframes) still serves learners "
    "plaintext, the genesis export and a learner's own checkpoints are plaintext, the release pins "
    "(cryptography >= 48, PyCryptodome) are not in the release, relay worker processes and the synthetic "
    "learner backend are not wired, and the only whole-fleet run is a one-machine proof run. Becomes ALLOWED "
    "when the expert lane serves envelopes too and a production-shape run on the release's own pins publishes, "
    "installs and checks with the key sealed; REQUIRED when content confidentiality against non-admitted "
    "parties is a launch requirement"
)
_TRANSPORT_SECURITY_PQ_KEX_REASON = (
    "hybrid post-quantum key exchange (TLS 1.3 X25519MLKEM768) on every link: proven with real processes but the "
    "production runtime pins (CPython >= 3.15 on OpenSSL >= 3.5, a gRPC that negotiates the group, control store "
    "built with Go >= 1.24) are not in the release yet; becomes ALLOWED when the release ships those pins and a "
    "production-shape run passes with it sealed, REQUIRED when harvest-now-decrypt-later is in the threat model "
    "of a public launch and no supported peer is classical-only"
)

_RELAY_TIER_POLICY_REQUIRED_KEYS = ("v", "relay_count", "classed_admission")
_RELAY_TIER_POLICY_ALLOWED_KEYS = (
    "class_slots",
    "class_deadlines_ms",
    "join_prep_slots",
    "consistent_hash",
    "sidecar_max_connections",
    "follow_store_members",
    "voter_url_records",
    "runtime_relay_no_head_wait",
    "signed_bootstrap",
    "genesis_relays_ordinary",
    "relay_cert_renewal",
    "control_member_cert_renewal",
    "head_signer_replacement",
    "store_role_auth",
    "services_archive_prune_retain_revs",
    "grants_archive_prune_retain_revs",
    "grants_terminal_prune_retain_revs",
)
# Design ruling: REQUIRED on every production run. relay_session_recovery: a running
# relay whose session lapsed takes a new one (it was PROOF-ONLY: on the hardware its absence left two of three
# relays refusing every learner for 18 minutes). authority_loss_exit_s: a relay that is alive without its
# authority says so and ends itself after the sealed seconds, so that its launcher starts it again; the range
# is the schema's (mesh/control/schema.py, _relay_tier_policy_check).
_RELAY_TIER_POLICY_RECOVERY_REQUIRED_ROWS: dict[str, str] = {
    "relay_session_recovery": (
        "design ruling: REQUIRED True in production; a running relay whose session "
        "lapsed takes a new one (without it two of three relays on the hardware refused every learner for 18 "
        "minutes after a 30 s network interruption)"
    ),
    "authority_loss_exit_s": (
        "design ruling: REQUIRED in production, an integer number of seconds in 30..86400; "
        "a relay that is alive without its authority reports it and ends itself after the sealed seconds "
        "(without it such a relay stays up and refuses every learner while its process looks healthy)"
    ),
}
RELAY_AUTHORITY_LOSS_EXIT_PRODUCTION_BOUNDS: tuple[int, int] = (30, 86400)
_SIGNED_BOOTSTRAP_ALLOWED_KEYS = ("v", "period_s", "lifetime_s")
# relay_tier_policy.blackout_reentry (mesh/control/blackout_quorum.py): re-entry after a control store stall
# without the root key: the operator's record for the manual one, the validators' quorum for an outage up
# to max_outage_s. ALLOWED now; to be REQUIRED once one production run on hardware has re-entered by the
# validators with the proof-only --auto-resume off (unpublished engineering notes): until it is sealed a production run
# stands still after ANY store stall longer than timing.T_stale until a person uses the root key.
_BLACKOUT_REENTRY_ALLOWED_KEYS = ("v", "max_outage_s", "max_per_day")
# relay_tier_policy.store_recovery (mesh/control/store_recovery.py): the control store after the loss of the
# host that carried all its voters: one non-voting standby member the heads leader sets aside, and the
# operator's signed statement for a store restored from it. PROOF-ONLY until the coordinator rules.
_STORE_RECOVERY_ALLOWED_KEYS = ("v", "standby_peer_urls", "max_lost_heads")
_STORE_RECOVERY_ALLOWED_REASON = (
    "store lane: the control store's non-voting standby and the operator's statement for a store restored after "
    "the loss of the voters' host (mesh/control/store_recovery.py). design ruling 1: proof-only at merge, "
    "ALLOWED when the integration lane has repeated the 256 recovery run and the 256 attack run on its own tree. "
    "Proven on the shared host with emulated regions, on no real host or link. The ruling also says REQUIRED "
    "when the voters share a host: no sealed key says where a run's voters are, so this table does not require "
    "the block and the launch checklist asks it of the run (go_no_go.py invited.10). A sealed block must pass "
    "its own validator and name a standby member"
)
_RELAY_TIER_POLICY_OWNER_ALLOWED_KEYS = ("unverified_per_address",)
_RELAY_TIER_POLICY_PROOF_ONLY_KEYS = (
    "head_sections",
    "pure_memo",
    "worker_processes",
    "grant_shard_balance",
    "head_publication",
    "request_line",
)
# A relay's discovery sidecar serves peers outside the relay set by the admitted set its relay pushes.
_RELAY_TIER_POLICY_SIDECAR_ADMISSION_GATE_REASON = (
    "the relay's discovery sidecar serves a peer that is neither in the relay set nor in the admitted set its "
    "relay pushes only the first-contact documents, inside a per-connection budget, and refuses the rest by name "
    "(REFUSED_NOT_ADMITTED); proven with real processes against a separate unadmitted client, but no relay "
    "passes its verified sessions as the admitted source yet; becomes ALLOWED when the relay runtime supplies "
    "that source and a production-shape run passes with the key sealed, REQUIRED before anyone outside the "
    "operator is invited to join"
)
_HEAD_SECTIONS_PROOF_ONLY_KEYS = ("v", "full_every", "batched_inventory")
_PURE_MEMO_PROOF_ONLY_KEYS = ("v", "signatures")
_GRANT_SHARD_BALANCE_PROOF_ONLY_KEYS = ("v", "settle_s", "lease_ttl_s")
_HEAD_PUBLICATION_PROOF_ONLY_KEYS = ("v", "store_priority", "fresh_first_s")
_REQUEST_LINE_PROOF_ONLY_KEYS = ("v", "trunk_reads_outside_the_line")
_RELAY_CAPACITY_ALLOWED_KEYS = ("v", "native_encoder", "native_encoder_sha256", "shard_follower_poll_ms", "shard_leader_tick_ms", "mirror_pull_min_ms", "switch_interval_us",
                                "store_deadline_watch", "worker_health_probe_ms",
                                "forward_close_grace_ms")
_RELAY_CAPACITY_ALLOWED_REASON = (
    "relay capacity lane (design ruling + REVIEW_relaycap.md fixes): 10/10 seeds passed at 1,024 learners on "
    "the sealed layout at 8cbd3b2c5 (an unpublished measurement; 1,536 learners on 12 relays "
    "failed twice: n1536_s101 and n1536_s101_r2); store_deadline_watch liveness monitor and native_encoder SHA-256 "
    "release pin fixed and required in production"
)
# relay_tier_policy.wide_area (mesh/control/wide_area.py) and its sub-rows: PROOF-ONLY at merge, ALLOWED since both
# rungs of design ruling 2 passed on the merged tree. Not REQUIRED by this table: the ruling requires
# the block only of a run that admits learners outside the trusted hosts' own regions, which no sealed key
# states; the launch checklist asks it at the invited stage (ops/launch/fine3/go_no_go.py, invited.9).
# The store lane's two later fields of the block (the grant queue bound and the admission readers' reads, for
# a layout with control store voters in three regions) were sealed by neither rung: PROOF-ONLY rows of their
# own (the lane's request 4; not ruled). A production run object that seals either is refused by its name.
_WIDE_AREA_PROOF_ONLY_KEYS = ("grant_queue_ms", "anchor_reads_together")
_WIDE_AREA_PROOF_ONLY_REASON = (
    "store lane: fields of relay_tier_policy.wide_area for control store voters in three regions "
    "(mesh/control/wide_area.py); sealed by neither rung of design ruling 2 and proven at 256 learners "
    "on the shared host with emulated regions only: proof-only until the coordinator rules"
)
_WIDE_AREA_ALLOWED_KEYS = tuple(k for k in _WA.KEYS if k not in _WIDE_AREA_PROOF_ONLY_KEYS)
_WIDE_AREA_ALLOWED_REASON = (
    "latency lane: time limits for links that cross regions and home internet (mesh/control/wide_area.py). "
    "design ruling 2: proof-only at merge, ALLOWED when the bar rung (n256_wa_b) and the nearest-relay "
    "rung (n256_near) pass on the merged tree; both passed on the merged tree 69b3613d7 on 2026-12-19, all seven "
    "checks each (an unpublished measurement; runs 69b3613d7_n256_wa_b and 69b3613d7_n256_near). "
    "Measured in the simulator behind a delay proxy on every link, not on real wide area links. A production "
    "run may seal the block or leave it out; a sealed block must pass the block's own validator. The checklist "
    "asks for it of any run that admits learners outside the trusted hosts' own regions (go_no_go.py invited.9)"
)

QUORUM_HOLD_MAX_PRODUCTION_S = 300.0

# Relay trunk intake caps a production run must seal (security lane rows B4, B7, C8), inclusive bounds. Zero
# switches a cap off, so the lower bound is 1; the upper bounds only keep an accidental huge value from
# meaning "no cap" (the relay's memory is what the operator sizes them to).
INTAKE_CAP_PRODUCTION_BOUNDS: dict[str, tuple[int, int]] = {
    "max_inc_per_learner_round": (1, 4),
    "max_bytes_per_learner_round": (1, 1 << 32),
    "max_pending_envelopes": (1, 1 << 20),
    "max_pending_bytes": (1, 1 << 38),
}
# Learner outage keys of the stall fix: ALLOWED, and inside these bounds when a production run seals them.
# refused_completion_abandon_s: a refusal that is given up at once (0) throws away trained work on a transient
# answer, one waited out for more than 15 minutes is the stall the key exists to end. no_progress_exit_s:
# under 5 minutes ends a process during an ordinary checkpoint write or first step; over 6 hours it is no
# bound. It must also exceed relay_loss_wait_s (a learner that waits for its relays makes no progress).
OUTAGE_PRODUCTION_BOUNDS: dict[str, tuple[int, int]] = {
    "refused_completion_abandon_s": (10, 900),
    "no_progress_exit_s": (300, 21600),
}
# Relay egress budget: a huge value makes the meter count and never refuse (security lane row A6).
RELAY_EGRESS_MAX_MIB_PER_LEARNER_HOUR = 16384
# Open file limit of the admission coordinator and of every validator signer (security lane row G6).
ADMISSION_MIN_OPEN_FILES = 8192

_OUTAGE_ALLOWED_KEYS = (
    "fetch_budget_pct",
    "fetch_cooldown_s",
    "stall_alarm_s",
    "unmerged_alarm_s",
    "rebuild_stale_offers_s",
    "max_local_steps",
    "relay_loss_wait_s",
    "relay_reuse_staged_exports",
    # an internal work item (unpublished engineering notes): learner side only (mesh/data/trainer.py, canon_stream.py): a learner that
    # gives up a completion the grant authority refuses for good, and a training process that ends itself
    # when it stalls. design ruling: ALLOWED now (the lane had them proof-only), to become REQUIRED in
    # production with sane bounds once they have run on the hardware.
    "refused_completion_abandon_s",
    "no_progress_exit_s",
    # Scale lane, sixth shift (unpublished engineering notes question 2): relay side only: a heads leader that cannot
    # publish releases its lease. Allowed, not required.
    "heads_leader_give_up_s",
    # the same shift: a stop does not cut the leader's publication between its two commits. Allowed.
    "heads_finish_publication_on_stop",
    # Twelfth integration shift, design ruling of 2026-12-18: a learner's start survives a minority of
    # relays that do not answer (the start clock by a majority of min(5, relays) signed samples when the
    # outside time query gave no measurement; the trunk client's protocol check by a strict majority of
    # its endpoints). Learner side only. Allowed: a run that does not seal it starts as before.
    "start_relay_majority",
    # The killed heads leader (fifteenth integration shift, helper "heads"). Relay side only; meant to be sealed
    # TOGETHER (the proof sealed both in every run; neither was proved alone).
    # heads_orphan_import changes which predecessor a snapshot import is checked against in one state (a row no
    # head cites, whose bytes the leader does not hold).
    # heads_journal_resume: a head resumed from the publisher's journal reads the policy objects of its inputs
    # from the journal's closure; a journaled head that was never committed and is past the staleness bound is
    # built again; a journal whose head is below the committed head is removed before anything of it is signed;
    # a heads leader whose own session rows are gone or replaced releases its lease at once.
    # ALLOWED on the proof of an unpublished measurement/ (the fourteenth shift's ten assertions with real
    # processes, both keys sealed: PROOF.md there has the counts). Were proof-only until then.
    "heads_orphan_import",
    "heads_journal_resume",
)
_OUTAGE_PROOF_ONLY_KEYS: tuple[str, ...] = ()
# an internal work item (unpublished engineering notes): learner side only (trunk_syncer/learner.py): the offer generation of a
# fragment is taken from the homes' signed records, and refused offers show in the learner's health.
# Design ruling: REQUIRED True on every production run.
_OUTAGE_REQUIRED_KEYS: tuple[str, ...] = ("generation_from_records",)
_OUTAGE_GENERATION_FROM_RECORDS_REASON = (
    "design ruling: REQUIRED True in production; a learner takes its offer generation "
    "from the homes' signed records (without it a learner restored from a checkpoint older than a change of "
    "its homes' term has every offer refused for good while its health says ok)"
)
_DIST_MIRRORS_PROOF_ONLY_KEYS = tuple(sorted(set(_trunk_dist._INT_KEYS) | {"keys"}))
_SYNC_COMPACT_PROOF_ONLY_KEYS = tuple(sorted(_trunk_compact._INT_KEYS))

_EXPERT_LANE_ENV_REQUIRED_KEYS = (
    "MESH_EVL_POLL_AUTH",
    "MESH_FEDERATED_RELORA_OPEN_FLEET_SPARSE_FOLD",
    "MESH_EVL_OWNER_HOSTING",
    "MESH_EVL_OWNER_HOST_SLOTS",
)
# Design ruling: a production launch that seals trusted owner hosts MUST seal the owner
# slots' genesis bank. Without it an owner slot starts every expert from a placeholder bank (zero adapter, its
# own rank and scale): no learner row matches what the slot holds and every row is dropped, so the run trains
# no expert while every role reports healthy. Trusted owner hosts are themselves REQUIRED in production (A4/C6),
# so the bank is REQUIRED on every production run.
_EXPERT_LANE_ENV_OWNER_HOST_GENESIS_KEY = "MESH_EVL_OWNER_HOST_GENESIS"
_EXPERT_LANE_ENV_OWNER_HOST_GENESIS_REASON = (
    "design ruling: a production launch that seals trusted owner hosts must seal the "
    "SHA-256 of the owner slots' genesis bank (finalize --owner-host-genesis-bank writes and seals it); without "
    "it every owner slot starts from a placeholder bank and every learner row is dropped"
)
_EXPERT_LANE_ENV_ALLOWED_KEYS = (
    # Read from the sealed expert profile by the trusted owner host (mesh/runtime/expert_owner_host.py):
    # the adapter product scale every fold of a slot is made under, and the chunk that fixes the order
    # of a fold's additions (every holder of a slot must fold alike). Production values: see
    # _check_expert_lane_env.
    "MESH_FEDERATED_RELORA_ALPHA",
    "MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK",
    "MESH_EVL_OWNER_HOST_FOLD_LEAN",
    "MESH_EVL_OWNER_HOST_WINDOW_S",
    "MESH_EVL_OWNER_HOST_WINDOW_ROWS",
    "MESH_EVL_OWNER_HOST_WINDOW_MIN_INTERVAL_S",
    "MESH_EVL_OWNER_HOST_WINDOW_MAX_ROWS",
    "MESH_EVL_OWNER_HOST_WINDOW_STAGGER_S",
    "MESH_EVL_OWNER_HOST_FOLD_THREADS",
    "MESH_EVL_OWNER_HOST_QUORUM",
    "MESH_EVL_LEARNER_EXPERT_PACE_S",
    "MESH_TERNARY_24_HYSTERESIS",
    "MESH_FEDERATED_RELORA_FACTOR_WIRE_SEMANTICS",
)
# Every other variable the reviewed expert profiles seal (mesh/runtime/legacy_expert_profile.py:
# signed_expert_lane_config and scale_1k_expert_lane_config). Until this list the table had no row for them
# and a production run could seal ANY variable with one of the profile's four prefixes unseen. They are
# ALLOWED; a variable with no row is refused on a production run. Their VALUES are not judged here: whether
# production must pin them to the reviewed profile is not ruled (see the status file of branch the prodshape lane).
_EXPERT_LANE_ENV_PROFILE_KEYS = (
    "MESH_EVL_BOUNDED_SLOTS",
    "MESH_EVL_CAPACITY_HEADROOM",
    "MESH_EVL_CAPACITY_WINDOW_S",
    "MESH_EVL_DEFER_EVIDENCE_ACK",
    "MESH_EVL_DOWNLOAD_BYTES_PER_HOUR",
    "MESH_EVL_FRAME_CACHE_BYTES",
    "MESH_EVL_HTTP_IDLE_S",
    "MESH_EVL_MAX_MBPS",
    "MESH_EVL_MAX_STALENESS_SECONDS",
    "MESH_EVL_MAX_STALENESS_VERSIONS",
    "MESH_EVL_MIGRATE_EVIDENCE_ON_TAKEOVER",
    "MESH_EVL_OWNER_HOST_LEASE_S",
    "MESH_EVL_PAGE_TARGET_S",
    "MESH_EVL_PREFER_CONSOLIDATED_DELTA",
    "MESH_EVL_ROUTED_SYNC",
    "MESH_EVL_ROUTED_TOP_FRACTION",
    "MESH_EVL_SLOT_TENSOR_BUDGET_BYTES",
    "MESH_EVL_SYNC_MAX_BYTES",
    "MESH_EVL_SYNC_TIMEOUT_MAX_S",
    "MESH_EVL_SYNC_TIMEOUT_S",
    "MESH_FEDERATED_RELORA_ADAPTER_GRAD_CORRECTION",
    "MESH_FEDERATED_RELORA_ADAPTER_LR_RATIO",
    "MESH_FEDERATED_RELORA_ADAPTER_RESEED",
    "MESH_FEDERATED_RELORA_ADAPTER_SCALING",
    "MESH_FEDERATED_RELORA_AUTH_READ_SEED",
    "MESH_FEDERATED_RELORA_AUTH_READ_SEED_REVERIFY",
    "MESH_FEDERATED_RELORA_CAPTURE_FAST_SCAN",
    "MESH_FEDERATED_RELORA_CAPTURE_PINNED_BUFFERS",
    "MESH_FEDERATED_RELORA_CAPTURE_PINNED_POOL",
    "MESH_FEDERATED_RELORA_CONSUMER_RESYNC_PER_SWEEP",
    "MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE",
    "MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_MODE",
    "MESH_FEDERATED_RELORA_FACTOR_WIRE_FORMAT",
    "MESH_FEDERATED_RELORA_FLEET_CORRECTION_SCALE",
    "MESH_FEDERATED_RELORA_FLEET_MUON_BALANCE",
    "MESH_FEDERATED_RELORA_FLEET_OPTIMIZER",
    "MESH_FEDERATED_RELORA_FOLD_ADMIT_SPLIT",
    "MESH_FEDERATED_RELORA_FOLD_BATCH_FINITE",
    "MESH_FEDERATED_RELORA_FOLD_COUNTS_HOST",
    "MESH_FEDERATED_RELORA_FOLD_DRIFT_TOL",
    "MESH_FEDERATED_RELORA_FOLD_ECONOMICS_EVERY",
    "MESH_FEDERATED_RELORA_FOLD_MIN_STEPS",
    "MESH_FEDERATED_RELORA_FOLD_PHASE_MODE",
    "MESH_FEDERATED_RELORA_FOLD_SIDECAR",
    "MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT",
    "MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT_MAX_DEFER_STEPS",
    "MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT_MIN_MS",
    "MESH_FEDERATED_RELORA_FUSED_BWD_HIDDEN",
    "MESH_FEDERATED_RELORA_MAX_BASE_AGE_STEPS",
    "MESH_FEDERATED_RELORA_MERGE_WEIGHTING",
    "MESH_FEDERATED_RELORA_OWNER_ACCUM_DTYPE",
    "MESH_FEDERATED_RELORA_OWNER_FULL_STEP",
    "MESH_FEDERATED_RELORA_OWNER_MAX_CONTRIBUTORS",
    "MESH_FEDERATED_RELORA_OWNER_OPTIMIZER",
    "MESH_FEDERATED_RELORA_OWNER_STEP_EVERY",
    "MESH_FEDERATED_RELORA_OWNER_SUBTRACTION_COEF",
    "MESH_FEDERATED_RELORA_OWNER_TOKEN_SCALED_STEP",
    "MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT",
    "MESH_FEDERATED_RELORA_PUBLISH_DEADLINE_STEPS",
    "MESH_FEDERATED_RELORA_REANCHOR_LAG",
    "MESH_FEDERATED_RELORA_REPAIR_WINDOW_CADENCES",
    "MESH_FEDERATED_RELORA_RESTART_DRAIN",
    "MESH_FEDERATED_RELORA_ROBUST_MERGE",
    "MESH_FEDERATED_RELORA_ROBUST_MERGE_MIN_CLIENTS",
    "MESH_FEDERATED_RELORA_ROBUST_MERGE_MULTIPLIER",
    "MESH_FEDERATED_RELORA_STALE_LAG_ALPHA",
    "MESH_FEDERATED_RELORA_STEP_SYNC_HOIST",
    "MESH_STATE_MAX_APPLY_PER_POLL",
    "MESH_STATE_READY_HARD_CAP",
    "MESH_TERNARY_24",
    "MESH_TERNARY_24_WIRE",
    "MESH_TERNARY_LS_BOUND",
    "MESH_TERNARY_LS_REFRESH",
    "MESH_TERNARY_SUPPORT_DECAY",
)
# An owner slot's state copied to a standby owner host (mesh/runtime/expert_owner_host_replica.py).
# Design ruling (design ruling, item G): ALLOWED in production as the design of record and no
# other: ONE standby a slot and journal records only on the wire (checkpoint cadence 0, sealed in so many
# words). Values: _check_owner_state_replica_env.
_EXPERT_LANE_ENV_OWNER_STATE_KEY = "MESH_EVL_OWNER_HOST_REPLICA"
_EXPERT_LANE_ENV_OWNER_STATE_ACK_KEY = "MESH_EVL_OWNER_HOST_REPLICA_ACK_S"
_EXPERT_LANE_ENV_OWNER_STATE_CADENCE_KEY = "MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY"
_EXPERT_LANE_ENV_OWNER_STATE_KEYS = (
    _EXPERT_LANE_ENV_OWNER_STATE_KEY,
    _EXPERT_LANE_ENV_OWNER_STATE_ACK_KEY,
    _EXPERT_LANE_ENV_OWNER_STATE_CADENCE_KEY,
)
_EXPERT_LANE_ENV_OWNER_STATE_REASON = (
    "design ruling (design ruling, item G): owner slot state on a standby owner host; a production "
    "run seals MESH_EVL_OWNER_HOST_REPLICA=1 (one standby) with MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY=0 "
    "(journal records only on the wire) or none of the three keys"
)
_EXPERT_LANE_ENV_PROOF_ONLY_KEYS = (
    "MESH_EVL_OWNER_HOST_FOLD_ARITH",      # design ruling: the fold's fixed-order arithmetic, not ready
    "MESH_EVL_OWNER_HOST_WINDOW_TOKENS",
    "MESH_FEDERATED_RELORA_FACTOR_WIRE_EF",
    "MESH_EVL_SWARM",
    "MESH_EVL_SWARM_SEED_KEYS_",
    "MESH_EVL_SWARM_SEED_ADDRS_",
    "MESH_EVL_MIRRORS_",
    "MESH_EVL_AGG_GROUP_SIZE",
    "MESH_EVL_AGG_WINDOW_S",
    "MESH_EVL_AGG_FLUSH_S",
    "MESH_EVL_AGG_AUDIT_FRACTION",
    "MESH_EVL_AGG_LEAF_DEADLINE_S",
    "MESH_EVL_AGG_COMPLAINT_AFTER_S",
    "MESH_EVL_AGG_BAN_COMPLAINTS",
    "MESH_EVL_AGG_COMPLAINT_PERIOD_S",
    "MESH_EVL_AGG_COMPLAINT_SETTLE_S",
    "MESH_EVL_AGG_COMPLAINTS_PER_LEARNER",
    "MESH_EVL_AGG_COMPLAINT_BAN_S",
)
# The evidence cohort drawn from the validators' signed census of live learners
# (mesh/runtime/expert_census.py; unpublished engineering notes). Proof-only until it has run at 1,024 simulated
# learners with a relay death and on the hardware; then MESH_EVL_CENSUS is the candidate to become REQUIRED
# (a run that seals evidence sampling and neither a census nor a fleet size has every learner send for
# every expert).
_EXPERT_LANE_ENV_CENSUS_PROOF_ONLY_KEYS = (
    "MESH_EVL_CENSUS",
    "MESH_EVL_CENSUS_EPOCH_S",
    "MESH_EVL_CENSUS_OVERSAMPLE",
    "MESH_EVL_CENSUS_REDRAW_EPOCHS",
)
_EXPERT_LANE_ENV_PROOF_ONLY_PREFIXES = (
    "MESH_EVL_SWARM_SEED_KEYS_",
    "MESH_EVL_SWARM_SEED_ADDRS_",
    "MESH_EVL_MIRRORS_",
    "MESH_EVL_AGG_",
)

_RELAY_EGRESS_BUDGET_REQUIRED_KEYS = ("v", "mib_per_learner_hour", "refuse")
_RELAY_EGRESS_BUDGET_ALLOWED_KEYS = ("mib_per_address_hour",)
_OWNERSHIP_EPOCHS_REQUIRED_KEYS = ("v", "enabled")
_OWNERSHIP_EPOCHS_ALLOWED_KEYS = (
    "max_blocks_per_node",
    "failover_heartbeat_timeout_ms",
    "quiesce_timeout_ms",
    "opening_block_quorum",
)

_OPEN_ADMISSION_REQUIRED_KEYS = (
    "v",
    "enabled",
    "allow_zero_learners",
    "validators",
    "quorum_threshold",
    "revocation_operator_pubkeys",
    "coordinator_pubkeys",
)
_OPEN_ADMISSION_ALLOWED_KEYS = (
    "default_record_ttl_ms",
    "max_record_ttl_ms",
    "require_attestation",
    "attestation_allowlist_mode",
    "max_nodes",
    "class_limits",
    "class_min_available_gib",
    "light_heads",
    "direct_open_join",
)
_VALIDATOR_QUORUM_REQUIRED_KEYS = ("v", "threshold", "validators")
# design ruling of 2026-12-18 (design ruling, item 1): the two-tier learner control plane is
# REQUIRED on a production run (it was PROOF-ONLY). The schema asks for every key of the block
# (mesh/control/schema.py, _learner_tier_policy_check; mesh/control/learner_tier.py, validate_policy), so each
# is REQUIRED; production also asks for enabled=True. The ruling changes the class: the notes on the tier's
# security that kept it proof-only are not closed by it and stay open in the status file of the shift.
_LEARNER_TIER_REQUIRED_KEYS = (
    "v",
    "enabled",
    "mode",
    "session_lease_ms",
    "vouch_period_ms",
    "max_learners_per_relay",
    "allow_zero_learners",
)
_LEARNER_TIER_REQUIRED_REASON = (
    "design ruling of 2026-12-18 (design ruling, item 1): REQUIRED and enabled in production; "
    "learners hold a session at one relay instead of being direct members of the control store (without it "
    "every join, heartbeat and session renewal of every learner is a write to the control store, which works "
    "for tens of learners and not for a thousand). The row was held proof-only with the words 'until "
    "learner-tier security defects are fixed and approved': the ruling changes the class and closes none of "
    "those notes, which stay open"
)
_VALIDATOR_QUORUM_ALLOWED_KEYS = ("rotation",)

# Keys of the security and mobility lanes that an approval holds PROOF-ONLY (see _build_policy_table).
_SEC_PILOT_PROOF_ONLY_ROWS: dict[str, str] = {
    "validator_quorum.rotation": "design ruling / design ruling: validator rotation exists for the simulator signer and gateway only; proof-only",
    "relay_tier_policy.signed_bootstrap": "design ruling: the quorum-signed bootstrap record stays proof-only for the pilot",
    "signed_bootstrap.v": "design ruling: sub-key of relay_tier_policy.signed_bootstrap, which stays proof-only",
    "signed_bootstrap.period_s": "design ruling: sub-key of relay_tier_policy.signed_bootstrap, which stays proof-only",
    "signed_bootstrap.lifetime_s": "design ruling: sub-key of relay_tier_policy.signed_bootstrap, which stays proof-only",
    "relay_tier_policy.genesis_relays_ordinary": "design ruling: genesis relays as ordinary members stays proof-only for the pilot",
    "relay_tier_policy.grants_archive_prune_retain_revs": "an internal lane: the data authority's own housekeeping prunes the grants replay archive pages its own list names housekeeping-only, older than the sealed revisions (the existing pruning could only be switched on by an environment variable; on a hardware run the archive held 4.9 pages for every completed grant and nothing deleted them); proof-only, no real-hardware run (design ruling 2: PROOF-ONLY until a run with a non-empty grants archive shows it pruning, then ALLOWED; the production template does not seal it)",
    "relay_tier_policy.grants_terminal_prune_retain_revs": "an internal lane: the data authority's housekeeping deletes, older than the sealed revisions, what a grant retired through the replay archive leaves for the replay of old client requests (archive pages with client receipts, grant-results rows), after appending every row to an off-store archive on the relay's disk and syncing it; a client request that old is then answered REFUSED_REPLAY instead of with the saved reply (the grants a learner tier run retires in batches already leave neither); changes no published state and no grant; proof-only, no real-hardware run",
    "legacy_trunk_home.relay_ids": "design ruling: trunk seats by relay key stay proof-only for the pilot",
}

# Promoted from PROOF-ONLY to ALLOWED in shift 18 (an internal lane) on the strength of an internal lane's real-process
# 4-host rehearsal proofs (an unpublished measurement{1_r7,2_r10,3_r3,4_r7}) and real-etcd tests (tests/dyn/r0/test_item*).
_RENEW_ALLOWED_ROWS: dict[str, str] = {
    "relay_tier_policy.relay_cert_renewal": (
        "an internal lane promoted to ALLOWED (an unpublished measurement 14/14 rc=0 on 4-host rehearsal, checker exact 57/57; "
        "tests/dyn/r0/test_item1_relay_cert_renewal_eligibility.py 4/4): registry leader issues a fresh "
        "relay-eligibility source and dependency vector at same-key re-admission, source projectors propagate it "
        "across all partitions, and expired non-voter relays are fenced by cryptographic expiry proof"
    ),
    "relay_tier_policy.control_member_cert_renewal": (
        "an internal lane promoted to ALLOWED (an unpublished measurement 16/16 rc=0 on 4-host rehearsal, zero-restart voter TLS "
        "renewal, per-host relay-renew timers, checker exact 20/20; "
        "tests/dyn/r0/test_item2_control_member_and_voter_renewal.py 5/5): in-place renewal of control-relay "
        "and voter role certificates committed atomically by the registry leader and overlaid without restarting"
    ),
    "relay_tier_policy.head_signer_replacement": (
        "an internal lane promoted to ALLOWED (an unpublished measurement 14/14 rc=0 on 4-host rehearsal, 2 control-relay hosts "
        "lost and replaced sequentially, checker exact 18/18 & 25/25; "
        "tests/dyn/r0/test_item3_head_signer_order.py 6/6): authorizes ordering a new head signer signed by the "
        "dedicated operator key together with the validators' quorum (never by root)"
    ),
    "relay_tier_policy.store_role_auth": (
        "an internal lane promoted to ALLOWED (an unpublished measurement 13/13 rc=0 on 4-host rehearsal, 43 RBAC users / 7 "
        "least-privilege roles, 15/15 cross-role probes denied, live zero-restart CRL+user host revocation; "
        "tests/dyn/r0/test_item4_store_role_auth_and_revocation.py 4/4; closes internal.14): enables role-based "
        "control-store (etcd) RBAC authorization keyed on per-host role certificate CNs with live revocation"
    ),
}

# design ruling, ruling 3 (the owner's ruling 3 of 2026-12-18): validator-granted trunk terms were
# held PROOF-ONLY with the keys above since the security lane's merge and are ALLOWED now.
_SIGNED_TERMS_ALLOWED_REASON = (
    "design ruling 3: validator-granted trunk terms are ALLOWED in production (held "
    "proof-only since design ruling). design ruling 1 (design ruling 2026-12-18: signed terms before "
    "outsiders): the row stays ALLOWED and the key is REQUIRED before any outside learner is invited, which the "
    "table reads as: on a production run whose admission cap (open_admission.max_nodes) is above "
    "SIGNED_TERMS_REQUIRED_ABOVE_MAX_NODES"
)

# design ruling 1. The owner's stages are sizes: 4 to 10 internal nodes, then 20 to 100 invited. A
# production run that may admit more than this many identities must seal legacy_trunk_home.signed_terms.
SIGNED_TERMS_REQUIRED_ABOVE_MAX_NODES = 16


def signed_terms_required_for(run_or_policy: Any) -> tuple[bool, int]:
    """(whether a production run with this admission cap must seal ``legacy_trunk_home.signed_terms``, the
    cap). The cap is the one the coordinator and the validators enforce (``open_admission.max_nodes``, bounded
    by ``run.max_nodes``); a run that states none can admit up to the code's ceiling, so the key is required."""
    from mesh.control import open_admission as _OA

    cap = int(_OA.effective_max_nodes(run_or_policy))
    return cap > SIGNED_TERMS_REQUIRED_ABOVE_MAX_NODES, cap


def _require_signed_terms_above_the_cap(run_or_policy: Any, lth: Any, *, where: str, as_system_exit: bool) -> None:
    required, cap = signed_terms_required_for(run_or_policy)
    if required and not (isinstance(lth, Mapping) and lth.get("signed_terms") is True):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: legacy_trunk_home.signed_terms is REQUIRED when open_admission.max_nodes > "
            f"{SIGNED_TERMS_REQUIRED_ABOVE_MAX_NODES} (this run's admission cap is {cap}; anyone outside can only "
            "be invited on a run that seals it: a trunk home then leads a fragment only under a term a quorum of "
            "the validators granted to its key)",
            as_system_exit=as_system_exit,
        )

MIN_PRODUCTION_VALIDATORS = 3
MIN_PRODUCTION_QUORUM_THRESHOLD = 2

# Other launch_common.py subcommand CLI flags (all 23 commands beyond prepare/finalize)
_OTHER_LC_SUBCOMMAND_FLAGS: dict[str, tuple[str, ...]] = {
    # the term authority (sealed legacy_trunk_home.signed_terms): one term signer per validator
    "term-floor": ("root_pub", "seed_file", "state_file", "term", "trust_root_sha256", "validator_dir", "validator_id", "work_dir"),
    "term-signer": ("advertise_url", "bind", "port", "root_pub", "seed_file", "state_file", "trust_root_sha256",
                    "validator_dir", "validator_id", "work_dir"),
    "term-status": ("json_out", "require_all_fragments", "root_pub", "trust_root_sha256", "work_dir"),
    # a run that seals validator rotation (proof-only key): the operator's step and a read of the set
    "validator-rotate": ("add_pubkey_json", "dry_run", "operator_seed_file", "remove", "root_pub", "trust_root_sha256",
                         "validator_url", "work_dir"),
    "validator-set": ("json_out", "root_pub", "trust_root_sha256", "work_dir"),
    # an internal lane: the dealer of epoch content keys (it acts only in a run that seals the proof-only content_keys)
    "content-key-deal": ("admission_url", "dealer_seed_file", "epoch", "root_pub", "run_object", "tls_ca", "work_dir"),
    "admission-coordinator": (
        "admit_burst", "admit_rate", "allow_legacy_unmarked_run_object", "bind",
        "capability_table", "coordinator_seed_file", "etcd_cluster_id", "etcd_endpoints",
        "max_batch_size", "no_bootstrap_head", "pending_join_ttl_ms", "port", "production",
        "revoke_burst", "revoke_rate", "root_pub", "rpc_timeout_s", "run_object", "state_dir",
        "tls_ca", "tls_cert", "tls_client_cert", "tls_client_key", "tls_key",
        "trust_root_sha256", "validator_url", "work_dir",
    ),
    "admission-signer": (
        "admit_burst", "admit_rate", "allow_legacy_unmarked_run_object", "bind",
        "etcd_cluster_id", "etcd_endpoints", "joiner_burst", "joiner_rate",
        "pending_join_ttl_ms", "port", "production", "revoke_burst", "revoke_rate",
        "root_pub", "run_object", "seed_file", "state_file", "tls_ca", "tls_cert", "tls_key",
        "trust_root_sha256", "validator_dir", "validator_id", "work_dir",
    ),
    "auto-reset-canon-quarantine-halt": ("quarantine_window_ms", "timeout_s", "urls", "work_dir"),
    "canon-quarantine-status": ("work_dir",),
    "canon-replica": (
        "auth_cache_ttl_s", "auth_stale_grace_s", "cache_dir", "cache_max_bytes", "canon_root",
        "etcd_endpoints", "fill_batch_blocks", "fill_poll_s", "fill_rate_bps", "host",
        "hot_window_blocks", "io_workers", "manifest", "max_inflight", "origin_replica",
        "peer_urls", "port", "replica_count", "replica_index", "root_pub", "tls_cert",
        "tls_key", "trust_root_sha256", "upstream_url", "work_dir",
    ),
    "canon-server": (
        "allow_legacy_unmarked_run_object", "cidx_max_bytes", "etcd_endpoints", "host",
        "io_workers", "port", "production", "root_pub", "tls_cert", "tls_key",
        "trust_root_sha256", "work_dir",
    ),
    "etcd": (
        "auto_compaction_mode", "auto_compaction_retention", "duration_s", "election_timeout",
        "etcd", "heartbeat_interval", "max_snapshots", "max_wals", "quota_backend_bytes",
        "resume", "snapshot_count", "voter_hosts", "work_dir",
    ),
    "etcd-voter": (
        "auto_compaction_mode", "auto_compaction_retention", "client_url", "data_dir",
        "duration_s", "election_timeout", "etcd", "heartbeat_interval", "initial_cluster",
        "initial_cluster_state", "initial_cluster_token", "max_snapshots", "max_wals",
        "metrics_url", "peer_url", "quota_backend_bytes", "resume", "snapshot_count",
        "tls_ca", "tls_cert", "tls_key", "voter_name", "work_dir",
    ),
    "gen-genesis": ("export_json", "gdn2_scalar_sync", "info_out", "n_fragments", "no_router_family", "out_dir", "work_dir"),
    "gen-roster": ("auth_out", "max_tokens_per_step", "n_homes", "roster_out", "work_dir"),
    "handout-reserved": ("name", "out_dir", "work_dir"),
    "init-validator": ("validator_dir", "validator_id"),
    "mint-token": ("capacity_class", "name", "out", "pubkey_file", "work_dir"),
    "ownership-validator": (
        "etcd_endpoints", "heartbeat_timeout_ms", "lease_grace_ms", "no_admit_requests",
        "no_auto_adopt", "once", "poll_s", "relay_endpoints", "root_pub", "run_object",
        "seed_file", "state_file", "trust_root_sha256", "validator_dir", "validator_id",
        "work_dir",
    ),
    "refresh-peers": ("root_pub", "trust_root_sha256", "work_dir"),
    "authorize-reentry": ("etcd_endpoints", "operator_key", "root_pub", "trust_root_sha256", "work_dir"),
    "relay-validator": (
        "admission_http_bind", "admission_http_port", "allow_legacy_unmarked_run_object",
        "binding_file", "etcd_endpoints", "listen", "max_window_ms", "min_capacity_slots",
        "production", "revoke_authority_pub", "root_pub", "run_dir", "seed_file", "testing",
        "tls_ca", "tls_cert", "tls_key", "trust_root_sha256", "validator_dir", "validator_id",
        "work_dir",
    ),
    "relays": (
        "allow_legacy_unmarked_run_object", "auto_resume", "duration_s", "enable_blob_gc",
        "local_host", "nas_only", "production", "relay_index", "relay_work_dir",
        "restart_backoff_max_s", "restart_backoff_s", "root_pub", "supervise",
        "trust_root_sha256", "work_dir",
    ),
    "reset-canon-quarantine-halt": ("clear_quarantined", "operator", "reason", "work_dir"),
    "source-reissue": ("once", "out_dir", "root_pub", "run_dir", "seed_file", "trust_root_sha256", "validator_dir", "validator_id"),
    "supervisor": (
        "allow_legacy_canon_cursor", "backend", "bootstrap", "bootstrap_fallback",
        "capacity_class", "image_class_file", "name", "package_digest", "pxp2p",
        "status_port", "summary_out", "token_file", "trust_dir", "trust_root_sha256",
        "volume",
    ),
    "trunk-home": (
        "allow_legacy_unmarked_run_object", "capture_offers_dir", "capture_offers_max_mb",
        "duration_s", "home_index", "home_work_dir", "production", "reference_spool",
        "resume", "root_pub", "status_port_max_s", "status_port_progress_extend_s",
        "status_port_timeout_s", "supervise", "threads", "trust_root_sha256", "work_dir",
    ),
    "trunk-rebalance": ("active_homes", "allow_failover_skip_dead", "epoch", "handoff_timeout_s", "home_map", "root_pub", "trust_root_sha256", "validator_urls", "work_dir"),
    "verify-canon-servers": ("root_pub", "timeout_s", "trust_root_sha256", "urls", "work_dir"),
}

_OTHER_LC_PROOF_ONLY_FLAGS: dict[str, str] = {
    "flag.relays.allow_legacy_unmarked_run_object": "explicit operator switch to restart relays from an older unmarked RunObject; logged loudly and refused with --production",
    "flag.trunk-home.allow_legacy_unmarked_run_object": "explicit operator switch to restart trunk homes from an older unmarked RunObject; logged loudly and refused with --production",
    "flag.canon-server.allow_legacy_unmarked_run_object": "explicit operator switch to restart canon server from an older unmarked RunObject; logged loudly and refused with --production",
    "flag.admission-signer.allow_legacy_unmarked_run_object": "explicit operator switch to restart admission signer from an older unmarked RunObject; logged loudly and refused with --production",
    "flag.admission-coordinator.allow_legacy_unmarked_run_object": "explicit operator switch to restart admission coordinator from an older unmarked RunObject; logged loudly and refused with --production",
    "flag.relay-validator.allow_legacy_unmarked_run_object": "explicit operator switch to restart relay validator from an older unmarked RunObject; logged loudly and refused with --production",
    "flag.relays.auto_resume": "automatic blackout resume uses local root.seed; in production use explicit offline root-signed authorize-blackout-resume",
    "flag.relay-validator.testing": "testing mode disables production relay-validator checks; proof/test only",
    "flag.trunk-rebalance.allow_failover_skip_dead": "skips dead-home quiesce/handoff verification; proof/drill only",
    "flag.supervisor.allow_legacy_canon_cursor": "legacy unverified canon cursor fallback; proof-only",
    "flag.admission-coordinator.no_bootstrap_head": "skips bootstrap head verification; proof/test only",
    "flag.ownership-validator.no_auto_adopt": "disables automatic dead-owner block adoption; proof/test only",
    "flag.ownership-validator.no_admit_requests": "disables admission request handling; proof/test only",
    "flag.handout-reserved.work_dir": "reserved pre-sealed participant handout is proof-only (zero pre-sealed identities in production)",
    "flag.handout-reserved.name": "reserved pre-sealed participant handout is proof-only (zero pre-sealed identities in production)",
    "flag.handout-reserved.out_dir": "reserved pre-sealed participant handout is proof-only (zero pre-sealed identities in production)",
    "flag.gen-genesis.no_router_family": "disabling router_family is non-production only",
}

# production_launch.py CLI subcommand flags
_PRODUCTION_LAUNCH_SUBCOMMAND_FLAGS: dict[str, tuple[str, ...]] = {
    "authorize-blackout-resume": ("etcd_endpoints", "root_pub", "root_seed", "skip_peer_refresh", "ttl_s", "work_dir"),
    "backup-keys": ("key_backup_dir", "lr_schedule_json", "nas_mount_point", "rehearsal_allow_same_device_backup", "rehearsal_allow_tmp_path", "work_dir"),
    "namespace-nas-path": ("base_dir", "run_id", "work_dir"),
    "preflight": (
        "acceptance_evidence_json", "accum_rows", "adopt_acceptance_run", "allow_default_planner_mix",
        "allow_looped_slice_rehearsal", "allow_unverified_trunk_installs", "canon_manifest", "canon_mix",
        "canon_root", "check_extra_arg", "checkpoints_dir", "cidx_cache_dir", "confirm_schedule_digest",
        "corpus", "expected_lr_digest", "file_roots_from", "handshake_out", "incarnations",
        "journal_verify", "key_backup_dir", "keys_dir", "lr_schedule_json", "measured_tok_s",
        "microbatch_rows", "min_nas_free_gib", "min_ram_avail_gib", "min_work_free_gib", "mode",
        "nas_dir", "nas_mount_point", "rehearsal_allow_incarnations", "rehearsal_allow_same_device_backup",
        "rehearsal_allow_shape", "rehearsal_allow_tmp_path", "rehearsal_skip_linux_host_checks",
        "remote_host", "shape", "trunk_homes_host", "use_blob_cache", "val_dir", "work_dir",
    ),
    "verify-handshake": ("action", "expected_accum_rows", "expected_journal_verify", "expected_lr_digest", "handshake_file", "max_age_s", "shape", "token", "work_dir"),
    "verify-keys": ("key_backup_dir", "lr_schedule_json", "nas_mount_point", "rehearsal_allow_same_device_backup", "rehearsal_allow_tmp_path", "work_dir"),
    "verify-run-object": ("adopt_acceptance_run", "expected_accum_rows", "expected_journal_verify", "expected_lr_digest", "rehearsal_allow_shape", "work_dir"),
    "write-lr-schedule": (
        "acceptance_evidence_json", "accum_rows", "canon_manifest", "canon_mix", "canon_root",
        "cidx_cache_dir", "lr_peak", "measured_tok_s", "microbatch_rows", "min_ratio", "out",
        "run_days", "s3b_step_factor", "shape", "val_dir", "warmup_hours",
    ),
    "write-manifest": (
        "acceptance_evidence_json", "accum_rows", "action", "canon_manifest", "canon_mix",
        "canon_root", "cidx_cache_dir", "corpus", "dataset", "extra_pid", "incarnations",
        "journal_verify", "key_backup_dir", "lr_schedule_json", "measured_tok_s", "microbatch_rows",
        "nas_dir", "out", "rehearsal_mode", "remote_host", "shape", "trunk_homes_host",
        "use_blob_cache", "val_dir", "verified_evidence_json", "work_dir",
    ),
}

_PRODUCTION_LAUNCH_PROOF_ONLY_FLAGS: dict[str, str] = {
    "pl_flag.preflight.allow_unverified_trunk_installs": "bypasses verified trunk installs; proof/rehearsal only",
    "pl_flag.preflight.rehearsal_allow_shape": "allows non-production rehearsal shape; proof/rehearsal only",
    "pl_flag.preflight.rehearsal_allow_incarnations": "allows rehearsal incarnation range; proof/rehearsal only",
    "pl_flag.preflight.rehearsal_allow_tmp_path": "allows /tmp work dir; proof/rehearsal only",
    "pl_flag.preflight.rehearsal_allow_same_device_backup": "allows key backup on same device; proof/rehearsal only",
    "pl_flag.preflight.rehearsal_skip_linux_host_checks": "skips Linux host safety checks; proof/rehearsal only",
    "pl_flag.preflight.adopt_acceptance_run": "adopts unscheduled acceptance run with relaxed policy subset; proof/rehearsal only",
    "pl_flag.preflight.allow_looped_slice_rehearsal": "allows looped slice rehearsal corpus; proof/rehearsal only",
    "pl_flag.preflight.allow_default_planner_mix": "allows default planner mix; proof/rehearsal only",
    "pl_flag.backup-keys.rehearsal_allow_same_device_backup": "allows key backup on same device; proof/rehearsal only",
    "pl_flag.backup-keys.rehearsal_allow_tmp_path": "allows /tmp key backup path; proof/rehearsal only",
    "pl_flag.verify-keys.rehearsal_allow_same_device_backup": "allows key backup on same device; proof/rehearsal only",
    "pl_flag.verify-keys.rehearsal_allow_tmp_path": "allows /tmp key backup path; proof/rehearsal only",
    "pl_flag.verify-run-object.rehearsal_allow_shape": "downgrades verify_signed_run_object from full production policy to proof-only subset; proof/rehearsal only",
    "pl_flag.verify-run-object.adopt_acceptance_run": "downgrades verify_signed_run_object from full production policy to proof-only subset; proof/rehearsal only",
    "pl_flag.write-manifest.rehearsal_mode": "marks manifest as rehearsal; proof/rehearsal only",
    "pl_flag.authorize-blackout-resume.skip_peer_refresh": "skips peer record refresh during blackout resume; proof/drill only",
}

_TEMPLATE_DIRECTIVE_KEYS = (
    "template.bootstrap_locations",
    "template.expert_lane_profile",
    "template.legacy_trunk_home.expert_profile",
    "template.production_eligible",
    "template.optimized_recipe",
    "template.ordered_reductions",
    "template.join_transport",
    "template.corpus",
    "template.relay_count",
    "template.shape",
    "template.guard_calibration_record_sha256",
    "template.learner_peer_key",
)


_ATTESTATION_REASON = (
    "attestation of learners (classes measured-tpm, enclave-key, software, none; per-class ceilings in the "
    "merges; renewal; revocation) is proof-only until its approval: the request and its evidence are in "
    "unpublished engineering notes; which classes a public run admits is the owner's decision"
)


def _build_policy_table() -> dict[str, PolicyRow]:
    rows: list[PolicyRow] = []

    # ---- RunObject v2 top-level sealed keys ----
    rows.extend(_rows("run", _RUN_SCHEMA_CORE_REQUIRED, PolicyClass.REQUIRED, "core RunObject v2 schema seal"))
    rows.extend([
        PolicyRow("run.open_admission", PolicyClass.REQUIRED, "public fleet requires validator-quorum open admission with zero pre-sealed learners"),
        PolicyRow("run.validator_quorum", PolicyClass.REQUIRED, "public fleet requires sealed validator quorum public keys"),
        PolicyRow("run.transport_security", PolicyClass.REQUIRED, "public fleet requires sealed TLS/mTLS with pinned run CA (no plaintext)"),
        PolicyRow("run.update_guards", PolicyClass.REQUIRED, "public fleet requires update_guards enabled against hostile updates"),
        PolicyRow("run.relay_tier_policy", PolicyClass.REQUIRED, "public fleet requires relay_tier_policy for relay caller auth, re-issue, and scaling"),
        PolicyRow("run.data_source", PolicyClass.REQUIRED, "public production run requires sealed data_source == 'canon_server'"),
        PolicyRow("run.canon_corpus", PolicyClass.REQUIRED, "public production run requires sealed canonical corpus manifest and digests"),
        PolicyRow("run.trunk_authority", PolicyClass.REQUIRED, "public production run requires sealed trunk_authority == 'legacy_home'"),
        PolicyRow("run.legacy_trunk_home", PolicyClass.REQUIRED, "public production run requires sealed legacy_trunk_home policy"),
        PolicyRow("run.native_lr_schedule", PolicyClass.REQUIRED, "public production run requires sealed non-placeholder LR schedule"),
        PolicyRow("run.credential_validity", PolicyClass.REQUIRED, "public production run requires explicit sealed credential lifetimes"),
        PolicyRow("run.state_paging", PolicyClass.REQUIRED, "native production run requires sealed state_paging"),
        PolicyRow("run.max_nodes", PolicyClass.REQUIRED, "public production run requires explicit sealed max_nodes bound"),
        PolicyRow("run.production_launch", PolicyClass.REQUIRED, "sealed marker stamped by finalize --production; runtime production checks key on this rather than execution_profile"),
        PolicyRow("run.proof_run", PolicyClass.PROOF_ONLY, "signed proof-run marker allowing PROOF-ONLY keys on non-production proof/rehearsal runs; refused on production runs"),
        PolicyRow("run.ownership_epochs", PolicyClass.REQUIRED, "B9: public fleet requires dynamic ownership epochs enabled and backed by validator_quorum so Deliver accepts evidence only for active block owners"),
        PolicyRow("run.scale_profile", PolicyClass.PROOF_ONLY, "scale profiles (scale_1k_v1, scale_1k_v2) have unpassed ladders and stay proof-only"),
        PolicyRow("run.native_kernels", PolicyClass.PROOF_ONLY, "native_kernels had an unexplained oracle divergence and stays proof-only"),
        PolicyRow("run.attestation", PolicyClass.PROOF_ONLY, _ATTESTATION_REASON, owner_decision=True),
        PolicyRow("run.learner_protection", PolicyClass.PROOF_ONLY, "sealed learner protection mode, the protection classes whose proofs count and the attestation classes that may receive the per-release library secret; proof-only until a virtualized build of the protection library ships on every learner platform, the per-release secret comes from the release key ceremony, and the production learner (join and training in two processes) is admitted by the process that holds the library session"),
        PolicyRow("run.release_pins", PolicyClass.PROOF_ONLY, "sealed release public-key pins (k-of-n) and accepted release-manifest digests for consumer artifact verification; proof-only until real release keys exist on n holder machines and attestation binds the manifest digest (RELEASE_LAYOUT.md 3.5)"),
        PolicyRow("run.learner_tier", PolicyClass.REQUIRED, _LEARNER_TIER_REQUIRED_REASON, owner_decision=True),
        PolicyRow("run.cpu_execution", PolicyClass.PROOF_ONLY, "CPU execution profile is non-production only"),
        PolicyRow("run.cpu_ownership", PolicyClass.PROOF_ONLY, "CPU ownership profile is non-production only"),
        PolicyRow("run.cpu_lifecycle", PolicyClass.PROOF_ONLY, "CPU lifecycle profile is non-production only"),
        PolicyRow("run.bootstrap_contributors_cid", PolicyClass.PROOF_ONLY, "pre-sealed qualification cohort forbidden on open public fleet"),
        PolicyRow("run.native_replay_inputs", PolicyClass.PROOF_ONLY, "incompatible with legacy_home trunk authority; proof/harness only"),
        PolicyRow("run.native_replay_workers", PolicyClass.PROOF_ONLY, "incompatible with legacy_home trunk authority; proof/harness only"),
        PolicyRow("run.native_numerical_work", PolicyClass.PROOF_ONLY, "incompatible with legacy_home trunk authority; proof/harness only"),
        PolicyRow("run.failpoints", PolicyClass.FORBIDDEN, "fault injection is forbidden in all launched runs", boolean_off_only=True),
        PolicyRow("run.rendezvous_enabled", PolicyClass.FORBIDDEN, "D8 rendezvous discovery is disabled and forbidden always", boolean_off_only=True),
    ])
    rows.extend(_rows("run", _RUN_ALLOWED_KEYS, PolicyClass.ALLOWED, "optional sealed RunObject v2 parameter"))

    # ---- canon_corpus sealed sub-keys ----
    rows.extend(_rows("canon_corpus", _CANON_REQUIRED_KEYS, PolicyClass.REQUIRED, "required canonical corpus binding and TLS pin in production"))
    rows.extend(_rows("canon_corpus", _CANON_ALLOWED_KEYS, PolicyClass.ALLOWED, "optional canonical corpus / grant scaling policy (including grant_shards > 1 and grant_runtime)"))
    # canon_corpus.grant_runtime: every subkey the grant authority and the relays read (dyn_handlers/g.py,
    # mesh/data/grants.py through canon_corpus_policy.grant_runtime_config), one row each. Production
    # values: _check_grant_runtime_production.
    for _gk in sorted(CCP._GRANT_RUNTIME_ALLOWED):
        rows.append(PolicyRow(f"canon_corpus.grant_runtime.{_gk}", PolicyClass.ALLOWED, GRANT_RUNTIME_ROW_REASONS[_gk]))
    # run.limits: every key the schema names (trusted handlers read them directly, for example the query
    # deadline in dyn_handlers/g.py). Production: no limit may be 0 (_check_limits_production).
    rows.extend(_rows("limits", S.LIMIT_KEYS, PolicyClass.ALLOWED,
                      "sealed run limit (B3.4.5); in production a whole number of at least 1: a limit of 0 disables or breaks the bound it names"))

    # ---- legacy_trunk_home sealed sub-keys ----
    rows.extend(_rows("legacy_trunk_home", _LTH_REQUIRED_KEYS, PolicyClass.REQUIRED, "required trunk home authentication and genesis in production"))
    rows.append(
        PolicyRow(
            "legacy_trunk_home.checkpoint_free",
            PolicyClass.REQUIRED,
            "design ruling of 2026-12-20: production learners write no local training checkpoints "
            "(checkpoint-free; restart re-joins from published state with a verified published blob cache)",
            owner_decision=True,
        )
    )
    rows.append(
        PolicyRow(
            "legacy_trunk_home.relay_egress_budget",
            PolicyClass.REQUIRED,
            "public fleet requires per-caller relay egress budget cap against bandwidth exhaustion",
            owner_decision=True,
        )
    )
    rows.extend(_rows("legacy_trunk_home", _LTH_ALLOWED_KEYS, PolicyClass.ALLOWED, "reviewed trunk home and expert lane policy parameter"))
    rows.extend([
        PolicyRow(
            "legacy_trunk_home.publication_zstd_level",
            PolicyClass.ALLOWED,
            "compressed trunk publication allowed in production ONLY with pinned legacy_trunk_home.publication_zstd_library (ran on a hardware run)",
            requires_keys=("legacy_trunk_home.publication_zstd_library",),
        ),
        PolicyRow(
            "legacy_trunk_home.publication_zstd_library",
            PolicyClass.ALLOWED,
            "pinned zstd binding+version paired with legacy_trunk_home.publication_zstd_level (ran on a hardware run)",
            requires_keys=("legacy_trunk_home.publication_zstd_level",),
        ),
        PolicyRow(
            "legacy_trunk_home.quorum_hold_s",
            PolicyClass.ALLOWED,
            f"bounded trunk round hold when owner offer is late; allowed in production up to {int(QUORUM_HOLD_MAX_PRODUCTION_S)} s",
        ),
        PolicyRow(
            "legacy_trunk_home.history_across_terms",
            PolicyClass.ALLOWED,
            "C3: allowed in production ONLY when legacy_trunk_home.signed_terms=True is also sealed",
            requires_keys=("legacy_trunk_home.signed_terms",),
        ),
        PolicyRow("legacy_trunk_home.outer_arithmetic", PolicyClass.REQUIRED, "determinism: fixed-order arithmetic of the trunk outer step (the same published bytes on every processor type and thread count); a production run must seal value 1 (its homes, checkers and successor homes may be different processor types); the launch tool seals it at finalize"),
        PolicyRow("legacy_trunk_home.checkpoint_every_steps", PolicyClass.PROOF_ONLY, "design ruling of 2026-12-20: production runs are checkpoint-free; local learner checkpoint cadence is proof-only", owner_decision=True),
        PolicyRow("legacy_trunk_home.checkpoint_every_tokens", PolicyClass.PROOF_ONLY, "design ruling of 2026-12-20: production runs are checkpoint-free; local learner checkpoint cadence is proof-only", owner_decision=True),
        PolicyRow("legacy_trunk_home.checkpoint_every_seconds", PolicyClass.PROOF_ONLY, "design ruling of 2026-12-20: production runs are checkpoint-free; local learner checkpoint cadence is proof-only", owner_decision=True),
        PolicyRow("legacy_trunk_home.checkpoint_min_free_gib", PolicyClass.PROOF_ONLY, "design ruling of 2026-12-20: production runs are checkpoint-free; local learner checkpoint disk floor is proof-only", owner_decision=True),
        PolicyRow("legacy_trunk_home.checkpoint_keep_count", PolicyClass.PROOF_ONLY, "design ruling of 2026-12-20: production runs are checkpoint-free; local learner checkpoint keep count is proof-only", owner_decision=True),
        PolicyRow("legacy_trunk_home.trunk_swarm", PolicyClass.PROOF_ONLY, "owner push-only rule: learners never listen or dial other learners"),
        PolicyRow("legacy_trunk_home.dist_mirrors", PolicyClass.PROOF_ONLY, "unproven trunk distribution mirror tier; proof-only until hardware proven"),
        PolicyRow("legacy_trunk_home.router_delta", PolicyClass.PROOF_ONLY, "unproven router delta bandwidth lever; proof-only until hardware proven"),
        PolicyRow("legacy_trunk_home.publication_direct", PolicyClass.PROOF_ONLY, "unproven direct publication bandwidth lever; proof-only until hardware proven"),
        PolicyRow("legacy_trunk_home.publication_grid", PolicyClass.PROOF_ONLY, "design ruling: coarse publication grid (changes every published state); proof-only, no real-hardware run"),
        PolicyRow("legacy_trunk_home.publication_direct_fallback", PolicyClass.PROOF_ONLY, "an internal lane: under publication_direct the smaller of the exact delta and the standard blob is published (the published state of a fallback version is the standard one); proof-only, no real-hardware run"),
        PolicyRow("legacy_trunk_home.router_gate_bf16", PolicyClass.PROOF_ONLY, "an internal lane: published router gate weights of an fp32 router family are bf16 values (changes every published router state); proof-only, no real-hardware run"),
        PolicyRow("legacy_trunk_home.relay_mirror_evict", PolicyClass.ALLOWED, "design ruling on an internal lane: ALLOWED. A relay that mirrors a fragment releases the blobs older than its head - keep_blobs and never above the newest absolute it holds (a mirror kept every published blob for ever: a hardware run, a hardware run); relay side only, changes no published state"),
        PolicyRow("legacy_trunk_home.offers_stay_compact", PolicyClass.PROOF_ONLY, "an internal lane: relays store, copy to other relays and hand to the home an offer frame in the compact coding it was uploaded in (every relay still expands it in memory and makes every check it makes today); the home expands it when it reads it; changes relay storage and relay-to-relay bytes, no published state; proof-only, no real-hardware run"),
        PolicyRow("legacy_trunk_home.relay_offer_hold_s", PolicyClass.ALLOWED, "an internal lane: a relay keeps an accepted offer that a replicated checkpoint has covered for this many seconds more, out of the home's and the learners' sight, for the independent trunk checker's copy (on a hardware run an offer accepted in the round before a fragment checkpoint was deleted within that round and the check stopped at versions 14 to 16); relay side only, changes no published state; design ruling on an internal lane: ALLOWED"),
        PolicyRow("legacy_trunk_home.relay_offer_hold_max_mib", PolicyClass.ALLOWED, "an internal lane: the bytes one relay keeps under relay_offer_hold_s at most (the oldest held offers go first when it is passed, with a counter and a log line); sub-key of relay_offer_hold_s; design ruling on an internal lane: ALLOWED",
                  requires_keys=("legacy_trunk_home.relay_offer_hold_s",)),
        PolicyRow("legacy_trunk_home.max_retained_records", PolicyClass.ALLOWED, "an internal lane: the version records, checkpoint descriptions and alarm lines a trunk home keeps in memory for each fragment, at most (the home's loop had the cap; only a variable of its environment could set it and unset it is unlimited: a home kept every record of its process's life); at least 64; design ruling on an internal lane: ALLOWED"),
        PolicyRow("legacy_trunk_home.max_seen_offers", PolicyClass.ALLOWED, "an internal lane: the offer ids a trunk home remembers for deduplication, at most, oldest first out (unset the ledger is unlimited unless fold_at_intake is sealed); at least 4096; design ruling on an internal lane: ALLOWED"),
        PolicyRow("legacy_trunk_home.guard_windows_live_only", PolicyClass.ALLOWED, "design ruling on an internal lane (design ruling 2): ALLOWED and sealed true by the production template. an internal lane: a fragment's checkpoint carries, of the redundant-assignment validator's pending and disputed windows, only that fragment's own, of the pending ones only those its version has not passed (a window key names its fragment and version: a passed one can never be compared), each sketch as float32 bytes; the home forgets the passed windows (without the key every fragment checkpoint carries the home's whole list as decimal text: 2.0 MB a fragment on a hardware run, 7.4 MB at its cap); changes the checkpoint description a successor home reads, no published state"),
        PolicyRow("legacy_trunk_home.offer_send_min_kbps", PolicyClass.ALLOWED, "design ruling: ALLOWED. an internal lane: the learner's offer send deadline grows with the offer's size (bytes * 8 / this rate, never under the fixed deadline); learner side only, changes no published state"),
        PolicyRow("legacy_trunk_home.publication_additive", PolicyClass.ALLOWED, "bw2/bw3: sparse low-bit bounded-remainder additive publication (MTAU); promoted to ALLOWED after cross-host arithmetic vector parity (25/25 + 52/52) and real GB10 launch-shape hardware proof (real1k_28_additive C1-C7 PASS, 2.353 MB median regular update, 4.59x reduction vs exact, 0 guard refusals, 0 bounded-remainder violations, 0 egress refusals, exact independent check); design ruling: in production it requires all four aggregate bound keys (a proof run is not asked for them)",
                  requires_keys=tuple(f"legacy_trunk_home.{_k}" for _k in PUBLICATION_ADDITIVE_REQUIRED_BOUND_KEYS)),
        PolicyRow("legacy_trunk_home.max_aggregate_rms_ppb", PolicyClass.ALLOWED, "an internal lane: the home's bound on the root mean square of what one published version displaces, sealed (parts per billion); sealed with the other three aggregate bound keys or not at all; the home then takes it from the verified run object, never from a bounds file or a runtime change, and a checker derives the remainder release of an additive version from it" + _AGGREGATE_BOUND_REQUIRED_WITH_ADDITIVE),
        PolicyRow("legacy_trunk_home.max_aggregate_abs_ppb", PolicyClass.ALLOWED, "an internal lane: the home's bound on the largest change of one value in a published version, sealed (parts per billion); see max_aggregate_rms_ppb" + _AGGREGATE_BOUND_REQUIRED_WITH_ADDITIVE),
        PolicyRow("legacy_trunk_home.max_cumulative_rms_ppb", PolicyClass.ALLOWED, "an internal lane: the home's bound on the sum of the root mean squares of the last cumulative_window versions, sealed (parts per billion); see max_aggregate_rms_ppb" + _AGGREGATE_BOUND_REQUIRED_WITH_ADDITIVE),
        PolicyRow("legacy_trunk_home.cumulative_window", PolicyClass.ALLOWED, "an internal lane: the number of versions the cumulative bound sums over, sealed; see max_aggregate_rms_ppb" + _AGGREGATE_BOUND_REQUIRED_WITH_ADDITIVE),
        PolicyRow("legacy_trunk_home.halt_resume_pubkey", PolicyClass.REQUIRED, "design ruling 6 (a halted fragment is resumed by a person with a dedicated operator key, never automatically): REQUIRED on a production run; the operator's Ed25519 public key; with it sealed the halt that trips a home's circuit breaker is written into the fragment's record, every home that restarts or takes the fragment over holds it stopped, and only a resume record carrying this key's signature for exactly that halt reopens it (both independent checkers refuse a chain that publishes after such a halt without one); never a home key (refused here) nor the root key (refused by finalize and by a home that was handed the root key); absent (a proof run only): a halted fragment is reopened by a restart or a takeover, as before", owner_decision=True),
        PolicyRow("legacy_trunk_home.operator_pause", PolicyClass.ALLOWED, "operations lane (the audit's 2.13: nobody could pause a running fleet): true lets the holder of the operator key (halt_resume_pubkey, which must be sealed with it; no new key role) pause the trunk of the whole run by a signed statement in one control-store row and resume it; every home writes the pause into each fragment's chain as a stop record carrying the operator's signature and opens no round until the operator's signed resume of that record; a learner that installs a verified pause record holds its training step; both independent checkers accept the gap and refuse an unsigned, foreign or replayed pause; ALLOWED: it changes nothing until the operator signs a statement, and it is not REQUIRED because the matrix run does not seal it yet; absent: no pause exists, as before"),
        PolicyRow("legacy_trunk_home.router_additive", PolicyClass.PROOF_ONLY, "an internal lane: the router fragment's gate weights as a sparse low-bit additive update with a home remainder (changes every published router state and the blob kind learners install); proof-only, no real-hardware run; design ruling: stays proof-only"),
        PolicyRow("legacy_trunk_home.sync_compact", PolicyClass.PROOF_ONLY, "unproven chain compaction bandwidth lever; proof-only until hardware proven"),
        PolicyRow("legacy_trunk_home.dynamic_homes", PolicyClass.PROOF_ONLY, "dynamic home failover/rebalance unreviewed for production", owner_decision=True),
        PolicyRow("legacy_trunk_home.skip_stale_pull", PolicyClass.PROOF_ONLY, "unreviewed for production; bypasses offer_auth_guard on empty payload envelopes"),
        PolicyRow("legacy_trunk_home.clock_judge_offset", PolicyClass.PROOF_ONLY, "unreviewed for production; uses external unauthenticated UDP/123 SNTP"),
        PolicyRow("legacy_trunk_home.install_on_turn", PolicyClass.PROOF_ONLY, "unreviewed trunk install mode; proof-only until reviewed", owner_decision=True),
        PolicyRow("legacy_trunk_home.coverage_spread", PolicyClass.PROOF_ONLY, "unreviewed trunk cohort spread mode; proof-only until reviewed", owner_decision=True),
        PolicyRow("legacy_trunk_home.coverage_min_strata", PolicyClass.PROOF_ONLY, "depends on unreviewed coverage_spread; proof-only until reviewed", owner_decision=True),
        PolicyRow("legacy_trunk_home.allow_ownerless_dynamic_roster", PolicyClass.PROOF_ONLY, "ownerless dynamic roster is proof-only until reviewed", owner_decision=True),
        PolicyRow("legacy_trunk_home.max_cohort_per_round", PolicyClass.ALLOWED, "design ruling: ALLOWED (publication cadence; the security lane's C5 fix is merged and its file says the key may be promoted)"),
        PolicyRow("legacy_trunk_home.max_inc_per_learner_round", PolicyClass.REQUIRED, "security lane rows B7 and C8: slots one learner may park on a relay for one round of one fragment; REQUIRED 1..4 (0 switches the cap off)"),
        PolicyRow("legacy_trunk_home.max_bytes_per_learner_round", PolicyClass.REQUIRED, "security lane rows B7 and C8: bytes one learner may park on a relay for one round of one fragment; REQUIRED > 0 (with both per-learner caps at 0 the bound on offers for fragments without a head is gone too)"),
        PolicyRow("legacy_trunk_home.max_pending_envelopes", PolicyClass.REQUIRED, "security lane row B4: envelopes parked on one relay for one home; REQUIRED > 0 (unbounded when absent: 100 learners can park 25.6 GiB on one relay under the per-learner caps alone)"),
        PolicyRow("legacy_trunk_home.max_pending_bytes", PolicyClass.REQUIRED, "security lane row B4: bytes parked on one relay for one home; REQUIRED > 0, sized to the relay's memory"),
    ])

    # ---- values of update_guards.aggregation_mode that are never sealed (design ruling: the seal-time
    # refusal stands over the security lane's replay of them) ----
    for _mode in UG_UNREPLAYABLE_TRUNK_AGGREGATION_MODES:
        rows.append(PolicyRow(
            f"update_guards.aggregation_mode.{_mode}", PolicyClass.FORBIDDEN,
            f"trunk aggregation mode {_mode!r} cannot be replayed by another home from the record alone: "
            "FORBIDDEN on every run, proof runs included (a home must be movable)"))

    # ---- nested legacy_trunk_home.outage keys (all 9 fields) ----
    rows.extend(_rows("outage", _OUTAGE_ALLOWED_KEYS, PolicyClass.ALLOWED, "trunk outage handling parameter"))
    rows.extend(_rows("outage", _OUTAGE_PROOF_ONLY_KEYS, PolicyClass.PROOF_ONLY,
                      "learner stall handling (an internal work item); proof-only until hardware proven"))
    rows.extend(_rows("outage", _OUTAGE_REQUIRED_KEYS, PolicyClass.REQUIRED, _OUTAGE_GENERATION_FROM_RECORDS_REASON))
    rows.append(
        PolicyRow(
            "outage.replay_earlier_terms",
            PolicyClass.ALLOWED,
            "C3: allowed in production ONLY when legacy_trunk_home.signed_terms=True is also sealed",
            requires_keys=("legacy_trunk_home.signed_terms",),
        )
    )

    # ---- nested legacy_trunk_home.dist_mirrors and sync_compact keys ----
    rows.extend(
        _rows(
            "dist_mirrors",
            _DIST_MIRRORS_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "trunk distribution mirror parameter (including volunteer mirrors); proof-only until hardware proven",
        )
    )
    rows.extend(
        _rows(
            "sync_compact",
            _SYNC_COMPACT_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "trunk chain compaction parameter; proof-only until hardware proven",
        )
    )

    # ---- nested expert_lane_config.env keys (A2, A3, A4/C6 + design ruling) ----
    rows.extend(_rows("expert_lane_config", ("v", "profile", "env"), PolicyClass.REQUIRED,
                      "the sealed expert lane block: its version, the profile's name and the variables it seals"))
    rows.extend(_rows("expert_lane_config", ("evidence_bytes_per_step", "state_bytes_per_step", "activation_delay_steps",
                                             "publish_deadline_steps", "max_publish_workers", "max_prepare_pending"), PolicyClass.ALLOWED,
                      "bounded sizing value of the expert lane block (legacy_expert_profile validates the range)"))
    rows.extend(_rows("expert_lane_env", _EXPERT_LANE_ENV_PROFILE_KEYS, PolicyClass.ALLOWED,
                      "sealed by a reviewed expert profile (legacy_expert_profile); the value is not judged by this table"))
    rows.extend(
        _rows(
            "expert_lane_env",
            _EXPERT_LANE_ENV_REQUIRED_KEYS,
            PolicyClass.REQUIRED,
            "A2/A3/A4/C6: public production requires poll auth, sparse fold rate/size limits, and trusted owner hosting (>= 1 slot)",
        )
    )
    rows.append(
        PolicyRow(
            f"expert_lane_env.{_EXPERT_LANE_ENV_OWNER_HOST_GENESIS_KEY}",
            PolicyClass.REQUIRED,
            _EXPERT_LANE_ENV_OWNER_HOST_GENESIS_REASON,
        )
    )
    rows.extend(
        _rows(
            "expert_lane_env",
            _EXPERT_LANE_ENV_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            "design ruling: reviewed expert lane parameter (lean fold, window stagger, real learner lane, margin)",
        )
    )
    rows.extend(
        _rows(
            "expert_lane_env",
            _EXPERT_LANE_ENV_OWNER_STATE_KEYS,
            PolicyClass.ALLOWED,
            _EXPERT_LANE_ENV_OWNER_STATE_REASON,
        )
    )
    rows.extend(
        _rows(
            "expert_lane_env",
            _EXPERT_LANE_ENV_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "design ruling / push-only rule: learner aggregators, learner peers, seed-only expert sharing (pending 2x exact 256 check), mirrors, token-clocked windows, and delta EF stay proof-only",
        )
    )
    rows.extend(
        _rows(
            "expert_lane_env",
            _EXPERT_LANE_ENV_CENSUS_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "the evidence cohort drawn from the validators' signed learner census (expert_census): proof-only "
            "until it has run at 1,024 learners with a relay death and on the hardware",
        )
    )

    # ---- nested update_guards keys ----
    rows.extend(
        _rows(
            "update_guards",
            tuple(k for k in _UG_PROFILE_PINNED_KEYS
                  if k not in ("aggregation_mode", "recorded_ledger") + UG_PRODUCTION_REQUIRED_RULE_KEYS),
            PolicyClass.REQUIRED,
            "public production pins update_guards key to the reviewed public_v2_policy() value",
        )
    )
    rows.append(PolicyRow("update_guards.recorded_ledger", PolicyClass.REQUIRED, _UG_RECORDED_LEDGER_REASON))
    rows.append(PolicyRow("update_guards.ledger_clock_bound_ms", PolicyClass.PROOF_ONLY, _UG_LEDGER_CLOCK_BOUND_REASON))
    rows.append(PolicyRow("update_guards.reference_verdicts", PolicyClass.PROOF_ONLY, _UG_REFERENCE_VERDICTS_REASON))
    rows.extend(_rows("update_guards", _UG_SPOT_ALLOWED_KEYS, PolicyClass.ALLOWED, _UG_SPOT_ALLOWED_REASON))
    rows.extend(_rows("update_guards", _UG_SPOT_PROOF_ONLY_KEYS, PolicyClass.PROOF_ONLY, _UG_SPOT_PROOF_ONLY_REASON))
    rows.extend(_rows("update_guards", _UG_DEBT_CAP_PROOF_ONLY_KEYS, PolicyClass.PROOF_ONLY, _UG_DEBT_CAP_PROOF_ONLY_REASON))
    rows.extend(_rows("update_guards", _UG_SMALL_COHORT_REF_ALLOWED_KEYS, PolicyClass.ALLOWED, _UG_SMALL_COHORT_REF_ALLOWED_REASON))
    rows.extend(_rows("update_guards", UG_PRODUCTION_REQUIRED_RULE_KEYS, PolicyClass.REQUIRED, _UG_REQUIRED_RULE_KEY_REASON))
    rows.append(PolicyRow(f"update_guards.{UG_CALIBRATION_RECORD_KEY}", PolicyClass.REQUIRED, _UG_CALIBRATION_RECORD_REASON))
    rows.append(PolicyRow("update_guards.aggregation_mode", PolicyClass.REQUIRED, _UG_AGGREGATION_MODE_REASON))
    rows.extend(
        _rows(
            "update_guards",
            tuple(k for k in UG_PRODUCTION_CALIBRATION_RANGES if k != "physical_window_steps"),
            PolicyClass.REQUIRED,
            "public production requires per-model update_guards calibration key within reviewed bounds",
        )
    )
    rows.append(
        PolicyRow(
            "update_guards.allow_unauthenticated_anchor_reset",
            PolicyClass.FORBIDDEN,
            "public production forbids unauthenticated anchor resets (must be False)",
            boolean_off_only=True,
        )
    )
    rows.append(PolicyRow("update_guards.physical_window_steps", PolicyClass.REQUIRED, _UG_PHYSICAL_WINDOW_REASON))
    rows.extend(
        _rows(
            "update_guards",
            _UG_PROFILE_META_KEYS,
            PolicyClass.ALLOWED,
            "optional profile label ('public_v2' or omitted when all fields match public_v2_policy())",
        )
    )

    # ---- nested transport_security keys ----
    rows.extend(
        _rows(
            "transport_security",
            tuple(k for k in _TRANSPORT_SECURITY_REQUIRED_KEYS if k != "mtls_control"),
            PolicyClass.REQUIRED,
            "public production requires v=1, tls_required=True, 32-byte run_ca_sha256, and mtls_control=True",
        )
    )
    rows.extend(
        _rows("transport_security", ("mtls_control",), PolicyClass.REQUIRED, _TRANSPORT_SECURITY_MTLS_CONTROL_REASON)
    )
    rows.extend(
        _rows(
            "transport_security",
            _TRANSPORT_SECURITY_CONTROL_PORT_KEYS,
            PolicyClass.PROOF_ONLY,
            _TRANSPORT_SECURITY_CONTROL_PORT_REASON,
        )
    )
    rows.extend(
        _rows(
            "transport_security",
            _TRANSPORT_SECURITY_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            _TRANSPORT_SECURITY_PQ_KEX_REASON,
        )
    )
    rows.extend(
        _rows(
            "transport_security",
            _TRANSPORT_SECURITY_CONTENT_KEYS,
            PolicyClass.PROOF_ONLY,
            _TRANSPORT_SECURITY_CONTENT_KEYS_REASON,
        )
    )

    # ---- nested relay_tier_policy keys ----
    rows.extend(
        _rows(
            "relay_tier_policy",
            _RELAY_TIER_POLICY_REQUIRED_KEYS,
            PolicyClass.REQUIRED,
            "public production requires v=1, relay_count>=3, and classed_admission=True",
        )
    )
    rows.extend(
        _rows(
            "relay_tier_policy",
            _RELAY_TIER_POLICY_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            "optional relay tier tuning or host-mobility parameter",
        )
    )
    for _rt_key, _rt_reason in _RELAY_TIER_POLICY_RECOVERY_REQUIRED_ROWS.items():
        rows.append(PolicyRow(f"relay_tier_policy.{_rt_key}", PolicyClass.REQUIRED, _rt_reason))
    rows.append(
        PolicyRow(
            "relay_tier_policy.unverified_per_address",
            PolicyClass.ALLOWED,
            "per-address bound on unverified relay callers (ALLOWED now; promote to REQUIRED once proven on a live relay)",
            owner_decision=True,
        )
    )
    rows.extend(
        _rows(
            "relay_tier_policy",
            _RELAY_TIER_POLICY_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "design ruling: relay worker processes and sectioned head delivery stay proof-only",
        )
    )
    rows.extend(
        _rows(
            "relay_tier_policy",
            ("sidecar_admission_gate",),
            PolicyClass.PROOF_ONLY,
            _RELAY_TIER_POLICY_SIDECAR_ADMISSION_GATE_REASON,
        )
    )
    rows.extend(
        _rows(
            "head_sections",
            _HEAD_SECTIONS_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "design ruling: sectioned head delivery sub-keys stay proof-only",
        )
    )
    rows.extend(
        _rows(
            "pure_memo",
            _PURE_MEMO_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "design ruling: relay pure_memo sub-keys stay proof-only",
        )
    )
    rows.extend(
        _rows(
            "grant_shard_balance",
            _GRANT_SHARD_BALANCE_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "scale lane, seventh shift: grant shard leadership balance sub-keys stay proof-only until reviewed",
        )
    )
    rows.extend(
        _rows(
            "head_publication",
            _HEAD_PUBLICATION_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "scale lane, seventh shift: head publication store priority sub-keys stay proof-only until reviewed",
        )
    )
    rows.extend(
        _rows(
            "request_line",
            _REQUEST_LINE_PROOF_ONLY_KEYS,
            PolicyClass.PROOF_ONLY,
            "scale lane, seventh shift: relay request line sub-keys stay proof-only until reviewed",
        )
    )
    rows.append(PolicyRow("relay_tier_policy.relay_capacity", PolicyClass.ALLOWED, _RELAY_CAPACITY_ALLOWED_REASON))
    rows.extend(
        _rows(
            "relay_capacity",
            _RELAY_CAPACITY_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            _RELAY_CAPACITY_ALLOWED_REASON,
        )
    )
    rows.append(PolicyRow("relay_tier_policy.wide_area", PolicyClass.ALLOWED, _WIDE_AREA_ALLOWED_REASON))
    rows.extend(_rows("wide_area", _WIDE_AREA_ALLOWED_KEYS, PolicyClass.ALLOWED, _WIDE_AREA_ALLOWED_REASON))
    rows.extend(_rows("wide_area", _WIDE_AREA_PROOF_ONLY_KEYS, PolicyClass.PROOF_ONLY, _WIDE_AREA_PROOF_ONLY_REASON))
    rows.append(PolicyRow("relay_tier_policy.store_recovery", PolicyClass.ALLOWED, _STORE_RECOVERY_ALLOWED_REASON))
    rows.extend(_rows("store_recovery", _STORE_RECOVERY_ALLOWED_KEYS, PolicyClass.ALLOWED, _STORE_RECOVERY_ALLOWED_REASON))
    rows.extend(
        _rows(
            "signed_bootstrap",
            _SIGNED_BOOTSTRAP_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            "host-mobility validator-signed bootstrap record policy (harmless before the sec lane merges)",
        )
    )
    rows.append(
        PolicyRow(
            "relay_tier_policy.blackout_reentry",
            PolicyClass.ALLOWED,
            "re-entry after a control store stall without the root key: the operator key for the manual one, "
            "the validators' quorum for a plain outage (ALLOWED now; promote to REQUIRED once a production run "
            "on hardware has re-entered by the validators: without it any store stall longer than T_stale "
            "stops the fleet until a person uses the root key)",
            owner_decision=True,
        )
    )
    rows.extend(
        _rows(
            "blackout_reentry",
            _BLACKOUT_REENTRY_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            "sub-key of relay_tier_policy.blackout_reentry: v; max_outage_s = the longest outage the validators "
            "authorize by themselves (beyond it the operator decides); max_per_day = re-entries one validator signs in 24 h",
        )
    )

    # ---- nested legacy_trunk_home.relay_egress_budget keys ----
    rows.extend(
        _rows(
            "relay_egress_budget",
            _RELAY_EGRESS_BUDGET_REQUIRED_KEYS,
            PolicyClass.REQUIRED,
            "A6: public production requires v=1, bounded mib_per_learner_hour, and refuse=True in relay_egress_budget",
        )
    )
    rows.extend(
        _rows(
            "relay_egress_budget",
            _RELAY_EGRESS_BUDGET_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            "optional per-address cap for relay_egress_budget",
        )
    )

    # ---- nested ownership_epochs keys ----
    rows.extend(
        _rows(
            "ownership_epochs",
            _OWNERSHIP_EPOCHS_REQUIRED_KEYS,
            PolicyClass.REQUIRED,
            "B9: public production requires ownership_epochs v=1 and enabled=True backed by validator_quorum",
        )
    )
    rows.extend(
        _rows(
            "ownership_epochs",
            _OWNERSHIP_EPOCHS_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            "optional ownership_epochs tuning bound",
        )
    )

    # ---- nested attestation keys (mesh.control.attestation: classes, ceilings, renewal, release keys) ----
    from mesh.control import attestation as _ATT
    rows.extend(_rows("attestation", _ATT.POLICY_KEYS, PolicyClass.PROOF_ONLY, _ATTESTATION_REASON))
    # ---- nested learner_tier keys ----
    rows.extend(
        _rows(
            "learner_tier",
            _LEARNER_TIER_REQUIRED_KEYS,
            PolicyClass.REQUIRED,
            "design ruling of 2026-12-18 (design ruling, item 1): the schema asks for every key "
            "of the learner_tier block; production also asks for enabled=True",
        )
    )

    # ---- nested open_admission keys ----
    rows.extend(
        _rows(
            "open_admission",
            _OPEN_ADMISSION_REQUIRED_KEYS,
            PolicyClass.REQUIRED,
            "public production requires enabled open_admission with zero pre-sealed learners, >=2-of-3 distinct validators, and explicit operator/coordinator pubkeys",
        )
    )
    rows.extend(
        _rows(
            "open_admission",
            _OPEN_ADMISSION_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            "optional open_admission TTL, scaling, or attestation parameter",
        )
    )

    # ---- nested validator_quorum keys ----
    rows.extend(
        _rows(
            "validator_quorum",
            _VALIDATOR_QUORUM_REQUIRED_KEYS,
            PolicyClass.REQUIRED,
            "public production requires v=1 and >=2-of-3 distinct validator pubkeys with strict majority threshold",
        )
    )
    rows.extend(
        _rows(
            "validator_quorum",
            _VALIDATOR_QUORUM_ALLOWED_KEYS,
            PolicyClass.ALLOWED,
            "sealed validator set rotation policy (harmless before the sec lane merges)",
        )
    )

    # ---- template directives (not direct RunObject keys) ----
    rows.extend([
        PolicyRow("template.bootstrap_locations", PolicyClass.ALLOWED, "well-known signed bootstrap record locations copied to cluster_public.json"),
        PolicyRow("template.expert_lane_profile", PolicyClass.ALLOWED, "expert profile (including scale_1k) allowed in production when push-only"),
        PolicyRow("template.legacy_trunk_home.expert_profile", PolicyClass.ALLOWED, "expert profile (including scale_1k) allowed in production when push-only"),
        PolicyRow("template.production_eligible", PolicyClass.ALLOWED, "template production eligibility declaration"),
        PolicyRow("template.optimized_recipe", PolicyClass.ALLOWED, "template optimized recipe selector"),
        PolicyRow("template.ordered_reductions", PolicyClass.ALLOWED, "template ordered reductions selector"),
        PolicyRow("template.join_transport", PolicyClass.ALLOWED,
                  "join export transport (sealed as model.join_transport: derived tensors not stored, bank chunks in "
                  "the mixed coding) passed launch-shape cold join on DGX Spark (an internal lane a hardware run: 15.73 GB rx < 20 GB "
                  "rule, complete manifest read-back; an unpublished measurement); sealed in the "
                  "production template", owner_decision=True),
        PolicyRow("template.corpus", PolicyClass.ALLOWED, "template corpus layout block"),
        PolicyRow("template.relay_count", PolicyClass.ALLOWED, "template default relay count directive"),
        PolicyRow("template.shape", PolicyClass.ALLOWED, "template model shape identifier"),
        PolicyRow("template.guard_calibration_record_sha256", PolicyClass.ALLOWED,
                  "sha256 of the guard calibration record of the template's shape, named by a run that seals a "
                  "PROVISIONAL record (design ruling of 2026-12-19); checked equal to the record file at "
                  "prepare and finalize; the template key itself is not carried into the run object: the same "
                  "digest is sealed in the run object as update_guards.calibration_record_sha256 (REQUIRED)"),
        PolicyRow("template.learner_peer_key", PolicyClass.PROOF_ONLY, "owner push-only rule: MESH_EVL_SWARM* and MESH_EVL_AGG_* keys are proof-only"),
    ])

    # ---- prepare CLI flags ----
    rows.extend([
        PolicyRow("flag.prepare.canon_root", PolicyClass.REQUIRED, "production run requires canonical corpus root (--canon-root)"),
        PolicyRow("flag.prepare.validator_pubkey_json", PolicyClass.REQUIRED, "production run requires independent validator public keys (--validator-pubkey-json)"),
        PolicyRow("flag.prepare.revocation_operator_pubkey", PolicyClass.REQUIRED, "production run refuses silent single-host revocation operator seed generation"),
        PolicyRow("flag.prepare.coordinator_pubkey", PolicyClass.REQUIRED, "production run refuses silent single-host admission coordinator seed generation"),
        PolicyRow("flag.prepare.run_pki", PolicyClass.REQUIRED, "production run requires run-bound TLS PKI (--run-pki)"),
        PolicyRow("flag.prepare.open_admission_validators", PolicyClass.FORBIDDEN, "single-host validator key generation is always forbidden; use init-validator + --validator-pubkey-json"),
        PolicyRow("flag.prepare.dataset", PolicyClass.PROOF_ONLY, "flat tile_exporter dataset is non-production only"),
        PolicyRow("flag.prepare.single_node", PolicyClass.PROOF_ONLY, "single-node template is non-production only"),
        PolicyRow("flag.prepare.participants", PolicyClass.PROOF_ONLY, "owner rule: zero pre-sealed participants on a public production fleet"),
        PolicyRow("flag.prepare.reserve_participants", PolicyClass.PROOF_ONLY, "owner rule: zero reserved spare identities on a public production fleet"),
        PolicyRow("flag.prepare.participant_classes", PolicyClass.PROOF_ONLY, "only applies to pre-sealed participants; proof-only"),
        PolicyRow("flag.prepare.profile", PolicyClass.PROOF_ONLY, "scale profile ladders have not passed; proof-only"),
        PolicyRow("flag.prepare.proof_run", PolicyClass.PROOF_ONLY, "proof-run flag cannot be combined with --production"),
        PolicyRow("flag.prepare.expected_learners", PolicyClass.PROOF_ONLY, "scale profile sizing flag; proof-only"),
        PolicyRow("flag.prepare.placement", PolicyClass.PROOF_ONLY, "scale profile placement flag (non-default); proof-only"),
        PolicyRow("flag.prepare.native_kernels", PolicyClass.PROOF_ONLY, "native_kernels is proof-only"),
    ])
    rows.extend(_rows("flag.prepare", _PREPARE_ALLOWED_FLAGS, PolicyClass.ALLOWED, "standard prepare launch flag"))

    # ---- finalize CLI flags ----
    rows.extend([
        PolicyRow("flag.finalize.experimental_learner_tier", PolicyClass.ALLOWED, "design ruling of 2026-12-18 (design ruling, item 1): run.learner_tier is REQUIRED in production, so the flag that permits sealing it keeps its name and is accepted with --production (it was refused there); it seals nothing by itself, and a run that is not production still needs it to seal the tier"),
        PolicyRow("flag.finalize.checkpoint_every_steps", PolicyClass.PROOF_ONLY, "design ruling of 2026-12-20: production runs are checkpoint-free; local learner checkpoint cadence flag is proof-only", owner_decision=True),
        PolicyRow("flag.finalize.checkpoint_every_minutes", PolicyClass.PROOF_ONLY, "design ruling of 2026-12-20: production runs are checkpoint-free; local learner checkpoint cadence flag is proof-only", owner_decision=True),
        PolicyRow("flag.finalize.trunk_outer_arithmetic", PolicyClass.PROOF_ONLY, "determinism: only the value 0 counts as set (it leaves legacy_trunk_home.outer_arithmetic out: the library arithmetic of runs made before the key, one processor family only) and is refused with --production; 1 and the default seal the REQUIRED key and are accepted"),
        PolicyRow("flag.finalize.trunk_publication_grid", PolicyClass.PROOF_ONLY, "design ruling: seals legacy_trunk_home.publication_grid, a proof-only key; refused with --production"),
        PolicyRow("flag.finalize.trunk_halt_resume_pubkey", PolicyClass.ALLOWED, "seals legacy_trunk_home.halt_resume_pubkey: the operator public key (hex or a file) that alone resumes a halted fragment, or 'generate' for a new key pair; refused when it equals the root key, the control service key, the ceremony operator key or a home key"),
        PolicyRow("flag.finalize.trunk_max_cohort_per_round", PolicyClass.ALLOWED, "design ruling: the cadence flags are ALLOWED; seals legacy_trunk_home.max_cohort_per_round"),
        PolicyRow("flag.finalize.trunk_fixed_round_clock_s", PolicyClass.ALLOWED, "design ruling: the cadence flags are ALLOWED; seals legacy_trunk_home.fixed_round_clock_s together with the cohort cap (the publication cadence)"),
        PolicyRow("flag.finalize.trunk_home_flag", PolicyClass.ALLOWED, "the flag itself is ALLOWED: each key it names is judged by its own row (offer_send_min_kbps ALLOWED; publication_direct_fallback and router_gate_bf16 PROOF-ONLY, refused with --production)"),
        PolicyRow("flag.finalize.trunk_publication_additive", PolicyClass.ALLOWED, "bw2/bw3: seals legacy_trunk_home.publication_additive (ALLOWED after cross-host vector parity and real1k_28_additive GB10 launch-shape hardware proof; requires all four aggregate bound keys in production per design ruling)"),
        PolicyRow("flag.finalize.trunk_router_additive", PolicyClass.PROOF_ONLY, "an internal lane: seals legacy_trunk_home.router_additive, a proof-only key; refused with --production; design ruling: stays proof-only"),
        PolicyRow("flag.finalize.pq_kex", PolicyClass.PROOF_ONLY, "an internal lane: seals transport_security.pq_kex, a proof-only key; refused with --production"),
        PolicyRow("flag.finalize.content_keys", PolicyClass.PROOF_ONLY, "an internal lane: seals transport_security.content_keys (relays serve learners sealed envelopes), a proof-only key; refused with --production"),
        PolicyRow("flag.finalize.content_key_threshold", PolicyClass.PROOF_ONLY, "an internal lane: seals transport_security.content_key_threshold (k of the k-of-n key release), a proof-only key; refused with --production"),
        PolicyRow("flag.finalize.content_key_dealer", PolicyClass.PROOF_ONLY, "an internal lane: seals transport_security.content_key_dealers, a proof-only key; refused with --production"),
        PolicyRow("flag.finalize.content_key_auditor", PolicyClass.PROOF_ONLY, "an internal lane: seals transport_security.content_key_auditors, a proof-only key; refused with --production"),
        PolicyRow("flag.finalize.content_key_gateway", PolicyClass.PROOF_ONLY, "an internal lane: seals transport_security.content_key_gateways, a proof-only key; refused with --production"),
        PolicyRow("flag.finalize.control_port_offset", PolicyClass.PROOF_ONLY, "an internal lane: seals transport_security.control_port_offset, a proof-only key; refused with --production"),
        PolicyRow("flag.finalize.profile", PolicyClass.PROOF_ONLY, "scale profile ladders have not passed; proof-only"),
        PolicyRow("flag.finalize.proof_run", PolicyClass.PROOF_ONLY, "proof-run flag cannot be combined with --production"),
        PolicyRow("flag.finalize.expected_learners", PolicyClass.PROOF_ONLY, "scale profile sizing flag; proof-only"),
        PolicyRow("flag.finalize.placement", PolicyClass.PROOF_ONLY, "scale profile placement flag (non-default); proof-only"),
        PolicyRow("flag.finalize.native_kernels", PolicyClass.PROOF_ONLY, "native_kernels is proof-only"),
        PolicyRow("flag.finalize.validator_rotation", PolicyClass.PROOF_ONLY, "seals validator_quorum.rotation, a proof-only key (design ruling / design ruling); refused with --production"),
        PolicyRow("flag.finalize.single_node", PolicyClass.PROOF_ONLY, "single-node template is non-production only"),
        PolicyRow("flag.finalize.clock_judge_offset", PolicyClass.PROOF_ONLY, "clock_judge_offset uses external unauthenticated SNTP; proof-only"),
        PolicyRow("flag.finalize.qual_dir", PolicyClass.PROOF_ONLY, "pre-sealed participant qualification evidence is proof-only on an open fleet"),
        PolicyRow("flag.finalize.qual_mac", PolicyClass.PROOF_ONLY, "pre-sealed Mac participant qualification evidence is proof-only on an open fleet"),
    ])
    rows.extend(_rows("flag.finalize", _FINALIZE_ALLOWED_FLAGS, PolicyClass.ALLOWED, "standard finalize launch flag"))

    # ---- other launch_common.py subcommand flags ----
    for cmd, dests in sorted(_OTHER_LC_SUBCOMMAND_FLAGS.items()):
        for dest in dests:
            fkey = f"flag.{cmd}.{dest}"
            if fkey in _OTHER_LC_PROOF_ONLY_FLAGS:
                rows.append(PolicyRow(fkey, PolicyClass.PROOF_ONLY, _OTHER_LC_PROOF_ONLY_FLAGS[fkey]))
            else:
                rows.append(PolicyRow(fkey, PolicyClass.ALLOWED, f"standard {cmd} operational flag"))

    # ---- production_launch.py subcommand flags ----
    for cmd, dests in sorted(_PRODUCTION_LAUNCH_SUBCOMMAND_FLAGS.items()):
        for dest in dests:
            fkey = f"pl_flag.{cmd}.{dest}"
            if fkey in _PRODUCTION_LAUNCH_PROOF_ONLY_FLAGS:
                rows.append(PolicyRow(fkey, PolicyClass.PROOF_ONLY, _PRODUCTION_LAUNCH_PROOF_ONLY_FLAGS[fkey]))
            else:
                rows.append(PolicyRow(fkey, PolicyClass.ALLOWED, f"standard production_launch {cmd} flag"))

    table: dict[str, PolicyRow] = {}
    for row in rows:
        if row.key in table:
            raise ValueError(f"duplicate POLICY_TABLE row: {row.key}")
        table[row.key] = row
    # design ruling (a pilot of about 20 invited machines) and design ruling: these sealed keys came in
    # with the security and mobility lanes as ALLOWED and stay PROOF-ONLY until a later approval.
    for key, reason in _SEC_PILOT_PROOF_ONLY_ROWS.items():
        if key not in table:
            raise ValueError(f"POLICY_TABLE has no row to hold proof-only: {key}")
        table[key] = PolicyRow(key, PolicyClass.PROOF_ONLY, reason)
    for key, reason in _RENEW_ALLOWED_ROWS.items():
        if key not in table:
            raise ValueError(f"POLICY_TABLE has no row to promote allowed: {key}")
        table[key] = PolicyRow(key, PolicyClass.ALLOWED, reason)
    if "legacy_trunk_home.signed_terms" not in table:
        raise ValueError("POLICY_TABLE has no row for legacy_trunk_home.signed_terms")
    table["legacy_trunk_home.signed_terms"] = PolicyRow(
        "legacy_trunk_home.signed_terms", PolicyClass.ALLOWED, _SIGNED_TERMS_ALLOWED_REASON)
    return table


POLICY_TABLE: dict[str, PolicyRow] = _build_policy_table()


def schema_relay_tier_policy_keys() -> set[str]:
    """Enumerate every nested ``relay_tier_policy`` key declared in ``mesh.control.schema._relay_tier_policy_check``."""
    src = inspect.getsource(S._relay_tier_policy_check)
    tree = ast.parse(src)
    found: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "F"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            found.add(node.args[0].value)
    return found


# Modules of the trusted processes that read sealed keys directly: the relay, the owner host, the grant
# authority's handler and the data authority.
TRUSTED_PROCESS_MODULES = (
    "mesh.runtime.backbone.server",
    "mesh.runtime.expert_owner_host",
    "mesh.runtime.backbone.dyn_handlers.g",
    "mesh.data.grants",
)
# Names under which those modules hold the sealed maps: receiver name -> row prefix.
_TRUSTED_SEALED_RECEIVERS = {"lth": "legacy_trunk_home"}
_TRUSTED_SEALED_ENV_RECEIVERS = ("env", "sealed_env", "elc_env")


def trusted_process_sealed_reads(modules: Iterable[str] | None = None) -> set[str]:
    """Row keys for what the trusted processes' source reads from the sealed run object, found by reading
    the source (so a new read without a row fails ``check_table_completeness``):

      * ``<x>['limits']['<key>']``                      -> ``limits.<key>``
      * ``lth.get("<key>")`` and ``lth["<key>"]``         -> ``legacy_trunk_home.<key>``
      * ``<map>.get("<key>")`` / ``<map>["<key>"]`` where ``<map>`` is the result of ``lth.get("<key0>")``
        held in a local name                              -> ``legacy_trunk_home.<key0>`` (already above)
      * in the owner host, ``env.get("MESH_...")`` and a ``"MESH_..." in/not in <sealed env>`` test
                                                          -> ``expert_lane_env.MESH_...``
      * the grant runtime map ``cfg['<key>']`` of ``grant_runtime_config`` is covered by the schema's list.
    """
    import importlib

    out: set[str] = set()
    for name in (TRUSTED_PROCESS_MODULES if modules is None else tuple(modules)):
        mod = importlib.import_module(name)
        tree = ast.parse(inspect.getsource(mod))
        owner_host = name.endswith("expert_owner_host")
        for node in ast.walk(tree):
            # x['limits']['key']
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                inner = node.value
                if isinstance(inner, ast.Subscript) and isinstance(inner.slice, ast.Constant) and inner.slice.value == "limits":
                    out.add(f"limits.{node.slice.value}")
                if isinstance(inner, ast.Name) and inner.id in _TRUSTED_SEALED_RECEIVERS:
                    out.add(f"{_TRUSTED_SEALED_RECEIVERS[inner.id]}.{node.slice.value}")
            # lth.get("key") / env.get("MESH_...")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args \
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                recv, lit = node.func.value, node.args[0].value
                if isinstance(recv, ast.Name) and recv.id in _TRUSTED_SEALED_RECEIVERS:
                    out.add(f"{_TRUSTED_SEALED_RECEIVERS[recv.id]}.{lit}")
                if owner_host and isinstance(recv, ast.Name) and recv.id in _TRUSTED_SEALED_ENV_RECEIVERS and lit.startswith("MESH_"):
                    out.add(f"expert_lane_env.{lit}")
            # "MESH_..." in / not in <the sealed env map>
            if owner_host and isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str) \
                    and node.left.value.startswith("MESH_") and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops) \
                    and "env" in ast.unparse(node.comparators[0]):
                out.add(f"expert_lane_env.{node.left.value}")
    return out


def expert_profile_env_keys() -> set[str]:
    """Every variable the expert profile builders can seal, asked of the builders themselves (the gate's
    source for ``expert_lane_env`` rows: a variable added to a profile without a row fails the gate)."""
    from mesh.runtime import legacy_expert_profile as _LEP

    out: set[str] = set(_LEP.signed_expert_lane_config()["env"])
    for kw in (
        {},
        dict(open_fleet_sparse_fold=True, poll_auth=True, owner_host_slots=4, migrate_evidence_on_takeover=True,
             ternary_hysteresis=0.1, owner_host_fold_lean=True),
    ):
        out |= set(_LEP.scale_1k_expert_lane_config(**kw)["env"])
    return out


def expected_registry_keys(
    *,
    prepare_flags: Iterable[str] | None = None,
    finalize_flags: Iterable[str] | None = None,
    launch_subcommand_flags: Mapping[str, Iterable[str]] | None = None,
    production_launch_flags: Mapping[str, Iterable[str]] | None = None,
    extra_sealed_keys: Iterable[str] = (),
) -> set[str]:
    """Return every sealed key and launch flag that MUST have a row in POLICY_TABLE."""
    keys: set[str] = set()
    for f in S.RUN_OBJECT_V2.fields:
        keys.add(f"run.{f.name}")
    for f in CCP.CANON_CORPUS_POLICY.fields:
        keys.add(f"canon_corpus.{f.name}")
    # nested maps the trusted processes read key by key: the schema's own list of what may be sealed ...
    for k in CCP._GRANT_RUNTIME_ALLOWED:
        keys.add(f"canon_corpus.grant_runtime.{k}")
    for k in S.LIMIT_KEYS:
        keys.add(f"limits.{k}")
    # ... and what the trusted processes' SOURCE reads from the sealed run object (a key read there
    # without a row fails the gate, whatever the lists above say)
    keys.update(trusted_process_sealed_reads())
    for k in TA._ALL_CONFIG_KEYS:
        keys.add(f"legacy_trunk_home.{k}")
    # Forward-declared security-lane keys used in cross-key requirements (harmless before the sec lane merges)
    keys.add("legacy_trunk_home.signed_terms")
    keys.add("legacy_trunk_home.relay_ids")
    for k in UG.ALLOWED_KEYS:
        keys.add(f"update_guards.{k}")
    for m in UG.UNREPLAYABLE_TRUNK_AGGREGATION_MODES:
        keys.add(f"update_guards.aggregation_mode.{m}")
    for k in (_TRANSPORT_SECURITY_REQUIRED_KEYS + _TRANSPORT_SECURITY_PROOF_ONLY_KEYS + _TRANSPORT_SECURITY_CONTENT_KEYS
              + _TRANSPORT_SECURITY_CONTROL_PORT_KEYS):
        keys.add(f"transport_security.{k}")
    for k in schema_relay_tier_policy_keys():
        keys.add(f"relay_tier_policy.{k}")
    # Forward-declared security-lane relay_tier_policy keys (harmless before the sec lane merges)
    for k in (
        "runtime_relay_no_head_wait",
        "signed_bootstrap",
        "genesis_relays_ordinary",
    "relay_cert_renewal",
        "relay_session_recovery",
    ):
        keys.add(f"relay_tier_policy.{k}")
    for k in _HEAD_SECTIONS_PROOF_ONLY_KEYS:
        keys.add(f"head_sections.{k}")
    for k in _PURE_MEMO_PROOF_ONLY_KEYS:
        keys.add(f"pure_memo.{k}")
    for k in _GRANT_SHARD_BALANCE_PROOF_ONLY_KEYS:
        keys.add(f"grant_shard_balance.{k}")
    for k in _HEAD_PUBLICATION_PROOF_ONLY_KEYS:
        keys.add(f"head_publication.{k}")
    for k in _REQUEST_LINE_PROOF_ONLY_KEYS:
        keys.add(f"request_line.{k}")
    for k in _RELAY_CAPACITY_ALLOWED_KEYS:
        keys.add(f"relay_capacity.{k}")
    for k in (*_WIDE_AREA_ALLOWED_KEYS, *_WIDE_AREA_PROOF_ONLY_KEYS):
        keys.add(f"wide_area.{k}")
    for k in _STORE_RECOVERY_ALLOWED_KEYS:
        keys.add(f"store_recovery.{k}")
    for k in _SIGNED_BOOTSTRAP_ALLOWED_KEYS:
        keys.add(f"signed_bootstrap.{k}")
    for k in _BLACKOUT_REENTRY_ALLOWED_KEYS:
        keys.add(f"blackout_reentry.{k}")
    for k in TO.FIELDS:
        keys.add(f"outage.{k}")
    for k in _DIST_MIRRORS_PROOF_ONLY_KEYS:
        keys.add(f"dist_mirrors.{k}")
    for k in _SYNC_COMPACT_PROOF_ONLY_KEYS:
        keys.add(f"sync_compact.{k}")
    for k in (*_EXPERT_LANE_ENV_REQUIRED_KEYS, _EXPERT_LANE_ENV_OWNER_HOST_GENESIS_KEY, *_EXPERT_LANE_ENV_ALLOWED_KEYS,
              *_EXPERT_LANE_ENV_OWNER_STATE_KEYS,
              *_EXPERT_LANE_ENV_PROOF_ONLY_KEYS, *_EXPERT_LANE_ENV_CENSUS_PROOF_ONLY_KEYS):
        keys.add(f"expert_lane_env.{k}")
    for k in expert_profile_env_keys():
        keys.add(f"expert_lane_env.{k}")
    from mesh.runtime import legacy_expert_profile as _LEP
    for k in _LEP._ALL_KEYS:
        keys.add(f"expert_lane_config.{k}")
    for k in TE._KEYS:
        keys.add(f"relay_egress_budget.{k}")
    for k in (*_OWNERSHIP_EPOCHS_REQUIRED_KEYS, *_OWNERSHIP_EPOCHS_ALLOWED_KEYS):
        keys.add(f"ownership_epochs.{k}")
    for k in (*_OPEN_ADMISSION_REQUIRED_KEYS, *_OPEN_ADMISSION_ALLOWED_KEYS):
        keys.add(f"open_admission.{k}")
    from mesh.control import attestation as _ATT
    for k in _ATT.POLICY_KEYS:
        keys.add(f"attestation.{k}")
    for k in _LEARNER_TIER_REQUIRED_KEYS:
        keys.add(f"learner_tier.{k}")
    for k in (*_VALIDATOR_QUORUM_REQUIRED_KEYS, *_VALIDATOR_QUORUM_ALLOWED_KEYS):
        keys.add(f"validator_quorum.{k}")
    keys.update(_TEMPLATE_DIRECTIVE_KEYS)
    if prepare_flags is not None:
        for dest in prepare_flags:
            keys.add(f"flag.prepare.{dest}")
    if finalize_flags is not None:
        for dest in finalize_flags:
            keys.add(f"flag.finalize.{dest}")
    if launch_subcommand_flags is not None:
        for cmd, dests in launch_subcommand_flags.items():
            for dest in dests:
                keys.add(f"flag.{cmd}.{dest}")
    else:
        for cmd, dests in _OTHER_LC_SUBCOMMAND_FLAGS.items():
            for dest in dests:
                keys.add(f"flag.{cmd}.{dest}")
    if production_launch_flags is not None:
        for cmd, dests in production_launch_flags.items():
            for dest in dests:
                keys.add(f"pl_flag.{cmd}.{dest}")
    else:
        for cmd, dests in _PRODUCTION_LAUNCH_SUBCOMMAND_FLAGS.items():
            for dest in dests:
                keys.add(f"pl_flag.{cmd}.{dest}")
    for k in extra_sealed_keys:
        keys.add(str(k))
    return keys


def check_table_completeness(
    *,
    prepare_flags: Iterable[str] | None = None,
    finalize_flags: Iterable[str] | None = None,
    launch_subcommand_flags: Mapping[str, Iterable[str]] | None = None,
    production_launch_flags: Mapping[str, Iterable[str]] | None = None,
    extra_sealed_keys: Iterable[str] = (),
) -> list[str]:
    """Return sorted list of sealed keys or launch flags missing from POLICY_TABLE."""
    expected = expected_registry_keys(
        prepare_flags=prepare_flags,
        finalize_flags=finalize_flags,
        launch_subcommand_flags=launch_subcommand_flags,
        production_launch_flags=production_launch_flags,
        extra_sealed_keys=extra_sealed_keys,
    )
    missing = sorted(expected - set(POLICY_TABLE))
    return missing


# Where the rows of each REQUIRED namespace live in a run object (the matrix gate reads this; a
# namespace with a REQUIRED row and no entry here fails the gate).  ``run`` is the object itself and
# ``flag`` is a launch command line, both handled by name below.
_SEALED_NAMESPACE_PATHS: dict[str, tuple[str, ...]] = {
    "canon_corpus": ("canon_corpus",),
    "transport_security": ("transport_security",),
    "relay_tier_policy": ("relay_tier_policy",),
    "blackout_reentry": ("relay_tier_policy", "blackout_reentry"),
    "ownership_epochs": ("ownership_epochs",),
    "open_admission": ("open_admission",),
    "learner_tier": ("learner_tier",),
    "validator_quorum": ("validator_quorum",),
    "update_guards": ("update_guards",),
    "limits": ("limits",),
    "legacy_trunk_home": ("legacy_trunk_home",),
    "outage": ("legacy_trunk_home", "outage"),
    "relay_egress_budget": ("legacy_trunk_home", "relay_egress_budget"),
    "expert_lane_config": ("legacy_trunk_home", "expert_lane_config"),
    "expert_lane_env": ("legacy_trunk_home", "expert_lane_config", "env"),
}


def sealed_policy_keys(
    run_object: Mapping[str, Any],
    *,
    prepare_flags: Iterable[str] = (),
    finalize_flags: Iterable[str] = (),
) -> set[str]:
    """The POLICY_TABLE row names a run seals: every key of the run object that holds a value, by the
    row name of its namespace, and the launch flags given to ``prepare`` and ``finalize`` (their
    argparse destinations).  Read by the matrix gate: every REQUIRED row must be in this set for the
    run of the production-shape document (``required_rows_not_sealed``)."""
    keys: set[str] = set()
    if isinstance(run_object, Mapping):
        keys.update(f"run.{k}" for k, v in run_object.items() if v is not None)
        for ns, path in _SEALED_NAMESPACE_PATHS.items():
            node: Any = run_object
            for part in path:
                node = node.get(part) if isinstance(node, Mapping) else None
            if isinstance(node, Mapping):
                keys.update(f"{ns}.{k}" for k, v in node.items() if v is not None)
    keys.update(f"flag.prepare.{str(d).lstrip('-').replace('-', '_')}" for d in prepare_flags)
    keys.update(f"flag.finalize.{str(d).lstrip('-').replace('-', '_')}" for d in finalize_flags)
    return keys


def required_rows() -> list[str]:
    """Every row classed REQUIRED for production, sorted."""
    return sorted(k for k, r in POLICY_TABLE.items() if r.policy_class == PolicyClass.REQUIRED)


def required_rows_not_sealed(sealed: Iterable[str]) -> list[str]:
    """The REQUIRED rows that are not in ``sealed`` (``sealed_policy_keys`` of a run), sorted; a
    REQUIRED row of a namespace this module cannot find in a run object is named too
    (``<row> (namespace unknown to sealed_policy_keys)``)."""
    have = set(sealed)
    out = []
    for key in required_rows():
        ns = key.split(".", 1)[0]
        if ns not in _SEALED_NAMESPACE_PATHS and ns not in ("run", "flag"):
            out.append(f"{key} (namespace unknown to sealed_policy_keys)")
        elif key not in have:
            out.append(key)
    return out


def classify_key(key: str) -> PolicyRow:
    """Look up a key in POLICY_TABLE, failing closed if unclassified."""
    row = POLICY_TABLE.get(key)
    if row is None:
        raise ProductionPolicyError(
            "REFUSED_UNCLASSIFIED_KEY",
            f"{key!r} has no row in mesh.control.production_policy.POLICY_TABLE",
        )
    return row


def _emit_refusal(code: str, msg: str, *, as_system_exit: bool) -> None:
    if as_system_exit:
        raise SystemExit(f"{code}: {msg}")
    raise ProductionPolicyError(code, msg)


def enforce_relay_capacity_production_rules(obj: Mapping[str, Any], *, where: str, as_system_exit: bool = False) -> None:
    """Enforce production rules for ``relay_tier_policy.relay_capacity`` (REVIEW_relaycap.md):
    1. The block must pass ``mesh.control.relay_capacity.validate``.
    2. Whenever ``native_encoder: true`` is sealed in production, ``native_encoder_sha256`` (64 lower-case
       hex characters) is REQUIRED so a trusted relay never loads an unpinned native shared library.
    """
    rtp = obj.get("relay_tier_policy") if isinstance(obj, Mapping) else None
    rc_block = rtp.get("relay_capacity") if isinstance(rtp, Mapping) else None
    if rc_block is None:
        return
    from mesh.control import relay_capacity as _rc

    try:
        validated = _rc.validate(rc_block)
    except Exception as exc:  # noqa: BLE001
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: relay_tier_policy.relay_capacity: it is refused by its validator ({exc})",
            as_system_exit=as_system_exit,
        )
        return
    if validated.get("native_encoder") is True and not validated.get("native_encoder_sha256"):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: relay_tier_policy.relay_capacity.native_encoder_sha256 is REQUIRED in production "
            "when native_encoder is true (REVIEW_relaycap.md)",
            as_system_exit=as_system_exit,
        )


def _refuse_join_transport_in_production(value: Any, *, where: str, as_system_exit: bool) -> None:
    """template.join_transport / model.join_transport on a production run (the row is PROOF-ONLY)."""
    if value is None or value == "":
        return
    row = classify_key("template.join_transport")
    if row.policy_class in (PolicyClass.PROOF_ONLY, PolicyClass.FORBIDDEN):
        _emit_refusal(
            "REFUSED_PROOF_ONLY_KEY" if row.policy_class == PolicyClass.PROOF_ONLY else "REFUSED_FORBIDDEN_KEY",
            f"{where}: join_transport is refused with --production ({row.reason})",
            as_system_exit=as_system_exit,
        )


def _flag_is_set(args: Any, dest: str, *, default_placement: str = "spec_hosts") -> bool:
    val = getattr(args, dest, None)
    if dest == "placement":
        return val is not None and str(val) != default_placement
    if dest == "trunk_outer_arithmetic":
        # Only a value other than the default counts: 1 (or no flag) seals the REQUIRED key, 0 leaves it out.
        return val is not None and not (type(val) is int and val == 1)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, (list, tuple, set, dict)):
        return len(val) > 0
    if isinstance(val, str):
        return bool(val.strip())
    return val is not None


def _validate_zstd_pin_value(val: Any) -> str:
    if type(val) is not str or not val.strip():
        raise ValueError("publication_zstd_library must be a non-empty '<binding>:<X.Y.Z>' string")
    return zblob.validate_library(val)


def _check_template_learner_peers(template: Mapping[str, Any], *, production: bool, as_system_exit: bool) -> None:
    if not production:
        return
    found = TA.learner_peer_keys(dict(template))
    if found:
        row = classify_key("template.learner_peer_key")
        _emit_refusal(
            "REFUSED_LEARNER_PEER_PATH",
            f"{found[0]} cannot be sealed on --production runs ({row.reason})",
            as_system_exit=as_system_exit,
        )


def _check_cross_key_requirements(
    row: PolicyRow,
    lth: Mapping[str, Any],
    *,
    cli_zstd_level: int | None = None,
    cli_zstd_library: str | None = None,
    where: str = "legacy_trunk_home",
    as_system_exit: bool = True,
) -> None:
    """Enforce ``row.requires_keys`` cross-key requirements in production."""
    for req_key in row.requires_keys:
        if req_key == "legacy_trunk_home.signed_terms":
            if lth.get("signed_terms") is not True:
                _emit_refusal(
                    "REFUSED_MISSING_CROSS_KEY_REQUIREMENT",
                    f"{where}: {row.key} requires {req_key}=True in production ({row.reason})",
                    as_system_exit=as_system_exit,
                )
        elif req_key == "legacy_trunk_home.publication_zstd_library":
            eff_lib = cli_zstd_library if cli_zstd_library is not None else lth.get("publication_zstd_library")
            try:
                _validate_zstd_pin_value(eff_lib)
            except ValueError as exc:
                _emit_refusal(
                    "REFUSED_UNPINNED_ZSTD_LIBRARY",
                    f"{where}: {row.key} requires a valid non-empty {req_key} in production ({exc})",
                    as_system_exit=as_system_exit,
                )
        elif req_key == "legacy_trunk_home.publication_zstd_level":
            eff_level = cli_zstd_level if cli_zstd_level is not None else lth.get("publication_zstd_level")
            if type(eff_level) is not int or not (1 <= eff_level <= 19):
                _emit_refusal(
                    "REFUSED_MISSING_CROSS_KEY_REQUIREMENT",
                    f"{where}: {row.key} requires {req_key} (1..19) in production",
                    as_system_exit=as_system_exit,
                )
        elif req_key.startswith("legacy_trunk_home."):
            sub = req_key.split(".", 1)[1]
            val = lth.get(sub)
            ok = (val is True) if isinstance(val, bool) else (val is not None)
            if not ok:
                _emit_refusal(
                    "REFUSED_MISSING_CROSS_KEY_REQUIREMENT",
                    f"{where}: {row.key} requires {req_key} in production ({row.reason})",
                    as_system_exit=as_system_exit,
                )


def _check_additive_requires_aggregate_bounds(
    lth: Any,
    *,
    additive_sealed: bool,
    where: str,
    as_system_exit: bool,
) -> None:
    """Production only (design ruling, design ruling): a run that seals
    ``legacy_trunk_home.publication_additive`` seals all four aggregate bound keys, or it is refused with the
    name of each missing one. Called BEFORE the proof-only refusal of the additive key and of its launch flag,
    so that the missing bounds are named although the key itself is refused in production as well."""
    if not additive_sealed:
        return
    sealed = lth if isinstance(lth, Mapping) else {}
    missing = [k for k in PUBLICATION_ADDITIVE_REQUIRED_BOUND_KEYS if sealed.get(k) is None]
    if missing:
        _emit_refusal(
            "REFUSED_MISSING_CROSS_KEY_REQUIREMENT",
            f"{where}: legacy_trunk_home.publication_additive requires "
            + ", ".join(f"legacy_trunk_home.{k}" for k in missing)
            + " in production (design ruling, design ruling: the four aggregate bound keys are REQUIRED "
            "with publication_additive; without them the remainder shift a record states is trusted)",
            as_system_exit=as_system_exit,
        )


def _check_outage_mapping(
    outage: Any,
    lth: Mapping[str, Any],
    *,
    production: bool,
    where: str = "legacy_trunk_home",
    as_system_exit: bool = True,
) -> None:
    if not isinstance(outage, Mapping):
        return
    for key in sorted(outage):
        row = classify_key(f"outage.{key}")
        val = outage.get(key)
        is_active = bool(val) if isinstance(val, bool) else (val is not None)
        if not is_active:
            continue
        if row.policy_class == PolicyClass.FORBIDDEN:
            _emit_refusal(
                "REFUSED_FORBIDDEN_KEY",
                f"{where}: outage.{key} is forbidden ({row.reason})",
                as_system_exit=as_system_exit,
            )
        if production and row.policy_class == PolicyClass.PROOF_ONLY:
            _emit_refusal(
                "REFUSED_PROOF_ONLY_KEY",
                f"{where}: outage.{key} is proof-only ({row.reason})",
                as_system_exit=as_system_exit,
            )
        if production and row.requires_keys:
            _check_cross_key_requirements(row, lth, where=where, as_system_exit=as_system_exit)
        if production and key in OUTAGE_PRODUCTION_BOUNDS:
            lo, hi = OUTAGE_PRODUCTION_BOUNDS[key]
            if type(val) is not int or not (lo <= val <= hi):
                _emit_refusal(
                    "REFUSED_POLICY",
                    f"{where}: outage.{key}={val!r} must be within [{lo}, {hi}] s in production ({row.reason})",
                    as_system_exit=as_system_exit,
                )
    if production and outage.get("no_progress_exit_s") is not None and outage.get("relay_loss_wait_s") is not None:
        npx, rlw = outage.get("no_progress_exit_s"), outage.get("relay_loss_wait_s")
        if type(npx) is int and type(rlw) is int and npx <= rlw:
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: outage.no_progress_exit_s={npx} must be above outage.relay_loss_wait_s={rlw} in production "
                "(a learner that waits for its relays makes no progress: it would be ended while it waits)",
                as_system_exit=as_system_exit,
            )


def _check_grant_runtime_production(raw: Any, *, where: str, as_system_exit: bool) -> None:
    """Production floors of ``canon_corpus.grant_runtime`` (judged on the EFFECTIVE values: a subkey left
    out has the default of canon_corpus_policy.grant_runtime_config for a run with open admission)."""
    if raw is None:
        return
    if not isinstance(raw, Mapping):
        _emit_refusal("REFUSED_POLICY", f"{where}: canon_corpus.grant_runtime must be a map", as_system_exit=as_system_exit)
    for gk in sorted(raw):
        classify_key(f"canon_corpus.grant_runtime.{gk}")
    try:
        eff = CCP.grant_runtime_config({"open_admission": {"enabled": True}, "canon_corpus": {"grant_runtime": dict(raw)}})
    except Exception as exc:  # noqa: BLE001 - the schema's own refusal
        _emit_refusal("REFUSED_POLICY", f"{where}: canon_corpus.grant_runtime is not valid: {exc}", as_system_exit=as_system_exit)
    bad: list[str] = []
    if eff["group_commit"] is not True:
        bad.append("group_commit must be true")
    window = int(eff["max_issues_per_identity_window"])
    if window < 1:
        bad.append("max_issues_per_identity_window must be at least 1 (0 is no limit)")
    elif window * 1000 > GRANT_RUNTIME_MAX_ISSUES_PER_SECOND * int(eff["issue_flood_window_ms"]):
        bad.append(f"max_issues_per_identity_window over issue_flood_window_ms must be at most {GRANT_RUNTIME_MAX_ISSUES_PER_SECOND} a second "
                   f"(got {window} per {int(eff['issue_flood_window_ms'])} ms)")
    for one, queue in (("max_per_identity_issues", "issue_backlog_cap"), ("max_per_identity_completes", "complete_backlog_cap")):
        if int(eff[one]) * GRANT_RUNTIME_MIN_QUEUE_SHARES > int(eff[queue]):
            bad.append(f"{one} ({int(eff[one])}) must be at most a quarter of {queue} ({int(eff[queue])})")
    if bad:
        _emit_refusal("REFUSED_POLICY", f"{where}: canon_corpus.grant_runtime in production: " + "; ".join(bad),
                      as_system_exit=as_system_exit)


def _check_limits_production(raw: Any, *, where: str, as_system_exit: bool) -> None:
    """Every sealed run limit has a row, and none is 0 in production."""
    if not isinstance(raw, Mapping):
        return
    for lk in sorted(raw):
        classify_key(f"limits.{lk}")
        lv = raw[lk]
        if isinstance(lv, bool) or not isinstance(lv, int) or lv < 1:
            _emit_refusal("REFUSED_POLICY", f"{where}: limits.{lk} must be a whole number of at least 1 in production (got {lv!r})",
                          as_system_exit=as_system_exit)


def _check_owner_state_replica_env(env_map: Mapping[Any, Any], *, where: str, as_system_exit: bool) -> None:
    """The production rule of the three owner state replication keys (design ruling, item G).

    A key that is PRESENT is judged, whatever its value: the owner host reads ``0`` or an empty string of the
    main key as "not 1 or 2" or as a dependent key without it, and refuses to start.
    """
    main, ack, cadence = (_EXPERT_LANE_ENV_OWNER_STATE_KEY, _EXPERT_LANE_ENV_OWNER_STATE_ACK_KEY,
                          _EXPERT_LANE_ENV_OWNER_STATE_CADENCE_KEY)
    sealed = {str(k): str(v if v is not None else "") for k, v in env_map.items() if str(k) in (main, ack, cadence)}
    if not sealed:
        return
    if main not in sealed:
        dep = sorted(sealed)[0]
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: {dep} needs {main} (owner state replication is sealed as {main}=1 with {cadence}=0, or not at all)",
            as_system_exit=as_system_exit,
        )
    if sealed[main] != "1":
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: {main} must be 1 in production (got {sealed[main]!r}): one standby a slot is the design of "
            "record (design ruling 1); leave the three keys out for no replication",
            as_system_exit=as_system_exit,
        )
    if sealed.get(cadence) != "0":
        got = repr(sealed[cadence]) if cadence in sealed else "not sealed, which the owner host reads as 1"
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: {cadence} must be sealed as 0 in production with {main} (got {got}): journal records only "
            "on the wire; a checkpoint file with every fold is 229 MB a fold to a standby at the launch shape",
            as_system_exit=as_system_exit,
        )
    if ack in sealed:
        raw = sealed[ack]
        ok = re.fullmatch(r"[0-9]{1,3}(\.[0-9]{1,3})?", raw) is not None and 0.2 <= float(raw) <= 120.0
        if not ok:
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: {ack} must be a plain number of seconds from 0.2 to 120 in production (got {raw!r}): "
                "how long a publication waits for a standby before the standby leaves the in-sync set",
                as_system_exit=as_system_exit,
            )


def _check_expert_lane_env(
    env_map: Any,
    *,
    production: bool,
    where: str = "expert_lane_config.env",
    as_system_exit: bool = True,
) -> None:
    if not production or not isinstance(env_map, Mapping):
        return
    _check_owner_state_replica_env(env_map, where=where, as_system_exit=as_system_exit)
    for raw_key in sorted(env_map):
        key = str(raw_key)
        val = env_map.get(raw_key)
        sval = str(val if val is not None else "").strip()
        row: PolicyRow | None = POLICY_TABLE.get(f"expert_lane_env.{key}")
        if row is None:
            for pref in _EXPERT_LANE_ENV_PROOF_ONLY_PREFIXES:
                if key.upper().startswith(pref):
                    row = POLICY_TABLE.get(f"expert_lane_env.{pref}") or POLICY_TABLE.get("template.learner_peer_key")
                    break
        if row is None:
            # whatever its value: "0" on a variable nobody classed can switch something off
            _emit_refusal(
                "REFUSED_UNCLASSIFIED_KEY",
                f"{where}: {key} has no row in the launch policy table and is refused with --production "
                "(a variable sealed into the expert lane must be classed first)",
                as_system_exit=as_system_exit,
            )
        # values judged BEFORE the skip of switched-off variables: for these two an empty string or 0 is a value
        if key == "MESH_FEDERATED_RELORA_ALPHA":
            # float(...) of this string scales every fold of every slot: a positive finite decimal
            try:
                _alpha = float(sval)
            except ValueError:
                _alpha = float("nan")
            if not (_alpha == _alpha and 0.0 < _alpha < float("inf")) or not re.fullmatch(r"[0-9]+(\.[0-9]+)?", sval):
                _emit_refusal(
                    "REFUSED_POLICY",
                    f"{where}: {key} must be a positive finite decimal in production (got {sval!r}): it scales every fold of an owner slot",
                    as_system_exit=as_system_exit,
                )
        if key == "MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK":
            # the number of contributions added per chunk of a fold: a whole number of at least 1
            if not re.fullmatch(r"[1-9][0-9]{0,5}", sval):
                _emit_refusal(
                    "REFUSED_POLICY",
                    f"{where}: {key} must be a whole number 1..999999 in production (got {sval!r}): it fixes the order of a fold's additions",
                    as_system_exit=as_system_exit,
                )
        if not sval or sval in ("0", "false", "False"):
            continue
        if row is not None and row.policy_class == PolicyClass.PROOF_ONLY:
            code = (
                "REFUSED_LEARNER_PEER_PATH"
                if key.upper().startswith(TA.LEARNER_PEER_KEY_PREFIXES)
                else "REFUSED_PROOF_ONLY_KEY"
            )
            _emit_refusal(
                code,
                f"{where}: {key} is proof-only and refused with --production ({row.reason})",
                as_system_exit=as_system_exit,
            )
        if key == "MESH_FEDERATED_RELORA_FACTOR_WIRE_SEMANTICS" and sval.lower() == "delta":
            _emit_refusal(
                "REFUSED_PROOF_ONLY_KEY",
                f"{where}: {key}=delta is proof-only (not yet verified in oracle/simulator; use absolute in production)",
                as_system_exit=as_system_exit,
            )


def _enforce_expert_lane_required_production(
    lth: Mapping[str, Any],
    *,
    template: Mapping[str, Any] | None = None,
    require_sealed_block: bool = False,
    require_owner_host_genesis: bool | None = None,
    where: str = "legacy_trunk_home",
    as_system_exit: bool = True,
) -> None:
    """Enforce A2, A3, and A4/C6 required expert_lane_config.env minimums in production."""
    from mesh.runtime import legacy_expert_profile as _LEP

    elc = lth.get("expert_lane_config")
    if require_sealed_block:
        if not isinstance(elc, Mapping) or not isinstance(elc.get("env"), Mapping):
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_KEY",
                f"{where}: legacy_trunk_home.expert_lane_config (with env) is REQUIRED in production (A2/A3/A4/C6)",
                as_system_exit=as_system_exit,
            )
        try:
            validated = _LEP.validate_expert_lane_config(dict(elc))
        except Exception as exc:
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: legacy_trunk_home.expert_lane_config invalid: {exc}",
                as_system_exit=as_system_exit,
            )
        eff_env: dict[str, str] = {str(k): str(v) for k, v in validated["env"].items()}
    else:
        eff_env = {}
        if isinstance(elc, Mapping) and isinstance(elc.get("env"), Mapping):
            for k, v in elc["env"].items():
                eff_env[str(k)] = str(v)
        else:
            req_prof = lth.get("expert_profile") or (template.get("expert_lane_profile") if isinstance(template, Mapping) else None)
            if req_prof is not None:
                p = str(req_prof).strip().lower()
                if p in ("scale_1k", "scale-1k-expert-v1", "1k"):
                    eff_env.update(_LEP.scale_1k_expert_lane_config()["env"])
                elif p in ("default", "prior-run-expert-v1"):
                    eff_env.update(_LEP.signed_expert_lane_config()["env"])
        if isinstance(lth.get("env"), Mapping):
            for k, v in lth["env"].items():
                eff_env[str(k)] = str(v)

    if "MESH_EVL_POLL_AUTH" not in eff_env:
        # Row A2 is REQUIRED: a profile that leaves the key out is refused as any other missing
        # required key (a profile that carries it with another value: a policy violation, below).
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: expert_lane_config.env.MESH_EVL_POLL_AUTH is REQUIRED in production (A2: Poll caller check; "
            "its only production value is '1')",
            as_system_exit=as_system_exit,
        )
    if str(eff_env.get("MESH_EVL_POLL_AUTH", "")).strip() != "1":
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: expert_lane_config.env.MESH_EVL_POLL_AUTH must be '1' in production (A2: Poll caller check)",
            as_system_exit=as_system_exit,
        )
    if str(eff_env.get("MESH_FEDERATED_RELORA_OPEN_FLEET_SPARSE_FOLD", "")).strip() != "1":
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: expert_lane_config.env.MESH_FEDERATED_RELORA_OPEN_FLEET_SPARSE_FOLD must be '1' in production (A3: expert-lane size/rate limits)",
            as_system_exit=as_system_exit,
        )
    if str(eff_env.get("MESH_EVL_OWNER_HOSTING", "")).strip().lower() != _LEP.OWNER_HOSTING_TRUSTED_HOSTS:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: expert_lane_config.env.MESH_EVL_OWNER_HOSTING must be 'trusted_hosts' in production (A4/C6: trusted owner hosts)",
            as_system_exit=as_system_exit,
        )
    raw_slots = str(eff_env.get("MESH_EVL_OWNER_HOST_SLOTS", "")).strip()
    try:
        slots = int(raw_slots)
    except ValueError:
        slots = 0
    if slots < 1:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: expert_lane_config.env.MESH_EVL_OWNER_HOST_SLOTS must be an integer >= 1 in production (A4/C6; got {raw_slots!r})",
            as_system_exit=as_system_exit,
        )
    # The owner slots' genesis bank (design ruling, design ruling). Judged on a sealed run object always;
    # on the template of finalize unless finalize is about to write and seal the bank itself
    # (--owner-host-genesis-bank); a template may also carry the digest of a bank already written.
    if require_owner_host_genesis is None:
        require_owner_host_genesis = require_sealed_block
    raw_genesis = str(eff_env.get(_EXPERT_LANE_ENV_OWNER_HOST_GENESIS_KEY, "") or "").strip().lower()
    if raw_genesis:
        if len(raw_genesis) != 64 or any(c not in "0123456789abcdef" for c in raw_genesis):
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: expert_lane_config.env.{_EXPERT_LANE_ENV_OWNER_HOST_GENESIS_KEY} must be the SHA-256 "
                "(64 hex characters) of the owner slots' genesis bank manifest in production",
                as_system_exit=as_system_exit,
            )
    elif require_owner_host_genesis:
        _emit_refusal(
            "REFUSED_MISSING_OWNER_HOST_GENESIS_BANK",
            f"{where}: expert_lane_config.env.{_EXPERT_LANE_ENV_OWNER_HOST_GENESIS_KEY} is REQUIRED in production: "
            "a launch that seals trusted owner hosts must seal the owner slots' genesis bank "
            "(finalize --owner-host-genesis-bank <dir> writes the bank and seals its digest); without it every "
            "owner slot starts from a placeholder bank and every learner row is dropped",
            as_system_exit=as_system_exit,
        )


def _check_lth_mapping(
    lth: Mapping[str, Any],
    *,
    production: bool,
    template: Mapping[str, Any] | None = None,
    cli_zstd_level: int | None = None,
    cli_zstd_library: str | None = None,
    cli_outage: Mapping[str, Any] | None = None,
    require_complete: bool = False,
    as_system_exit: bool = True,
    finalize_seals_outer_arithmetic: bool = False,
    finalize_seals_owner_host_genesis: bool = False,
    finalize_seals_halt_resume: bool = False,
    finalize_seals_checkpoint_free: bool = False,
) -> None:
    if production:
        # before the loop below refuses the additive key as proof-only: name the bounds it lacks
        _check_additive_requires_aggregate_bounds(
            lth,
            additive_sealed=lth.get("publication_additive") is not None,
            where="legacy_trunk_home",
            as_system_exit=as_system_exit,
        )
    # Check unclassified keys fail-closed
    for key in sorted(lth):
        if key in ("expert_profile", "env"):
            # Template-only legacy_trunk_home directives handled below.
            continue
        row = classify_key(f"legacy_trunk_home.{key}")
        val = lth.get(key)
        is_active = bool(val) if isinstance(val, bool) else (val is not None)
        if row.policy_class == PolicyClass.FORBIDDEN and is_active:
            _emit_refusal(
                "REFUSED_FORBIDDEN_KEY",
                f"legacy_trunk_home.{key} is forbidden ({row.reason})",
                as_system_exit=as_system_exit,
            )
        if production and row.policy_class == PolicyClass.PROOF_ONLY and is_active:
            code = (
                "REFUSED_EXPERIMENTAL_TRUNK_SWARM"
                if key == "trunk_swarm"
                else "REFUSED_PROOF_ONLY_KEY"
            )
            _emit_refusal(
                code,
                f"legacy_trunk_home.{key} is proof-only and refused with --production ({row.reason})",
                as_system_exit=as_system_exit,
            )
        if production and is_active and row.requires_keys:
            _check_cross_key_requirements(
                row,
                lth,
                cli_zstd_level=cli_zstd_level,
                cli_zstd_library=cli_zstd_library,
                where="legacy_trunk_home",
                as_system_exit=as_system_exit,
            )

    if not production:
        return

    # Nested outage map (merged with CLI --trunk-outage if provided)
    merged_outage: dict[str, Any] = {}
    if isinstance(lth.get("outage"), Mapping):
        merged_outage.update(lth["outage"])
    if isinstance(cli_outage, Mapping):
        merged_outage.update(cli_outage)
    if merged_outage:
        _check_outage_mapping(
            merged_outage,
            lth,
            production=True,
            where="legacy_trunk_home",
            as_system_exit=as_system_exit,
        )
    # REQUIRED outage keys (design ruling, design ruling), judged on the map the run seals: on a run
    # object its own map; at finalize the map of --trunk-outage when the flag is given and the template's map
    # otherwise (finalize seals the flag's map in place of the template's, it does not join them).
    sealed_outage = cli_outage if isinstance(cli_outage, Mapping) else lth.get("outage")
    for req_key in _OUTAGE_REQUIRED_KEYS:
        if not isinstance(sealed_outage, Mapping) or sealed_outage.get(req_key) is not True:
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_KEY",
                f"legacy_trunk_home.outage.{req_key} is REQUIRED and must be True in production "
                f"({classify_key('outage.' + req_key).reason}; finalize seals it from --trunk-outage "
                f"{req_key}=on, or from the template's legacy_trunk_home.outage when the flag is not given)",
                as_system_exit=as_system_exit,
            )

    # Nested expert_lane_config.env and template legacy_trunk_home.env
    elc = lth.get("expert_lane_config")
    if isinstance(elc, Mapping):
        for elc_key in sorted(elc):
            classify_key(f"expert_lane_config.{elc_key}")
        for elc_key in ("v", "profile", "env"):
            if elc.get(elc_key) is None:
                _emit_refusal(
                    "REFUSED_MISSING_REQUIRED_KEY",
                    f"legacy_trunk_home.expert_lane_config.{elc_key} is REQUIRED on --production runs "
                    f"({classify_key('expert_lane_config.' + elc_key).reason})",
                    as_system_exit=as_system_exit,
                )
        _check_expert_lane_env(
            elc.get("env"),
            production=True,
            where="legacy_trunk_home.expert_lane_config.env",
            as_system_exit=as_system_exit,
        )
    if isinstance(lth.get("env"), Mapping):
        _check_expert_lane_env(
            lth.get("env"),
            production=True,
            where="legacy_trunk_home.env",
            as_system_exit=as_system_exit,
        )
    _enforce_expert_lane_required_production(
        lth,
        template=template,
        require_sealed_block=require_complete,
        # the template check of finalize has no sealed block yet: the bank is asked for there too, unless
        # finalize is about to write and seal it
        require_owner_host_genesis=(not finalize_seals_owner_host_genesis),
        where="legacy_trunk_home",
        as_system_exit=as_system_exit,
    )

    # Auth mode check
    auth_mode = lth.get("auth_mode")
    if auth_mode is not None and auth_mode != "fleet_ed25519":
        _emit_refusal(
            "REFUSED_POLICY",
            f"legacy_trunk_home.auth_mode={auth_mode!r} refused on --production (must be 'fleet_ed25519')",
            as_system_exit=as_system_exit,
        )

    # Pinned compression cross-key check: ALLOWED when both level & valid library pin are sealed (or both omitted);
    # refused if level is sealed without a valid library pin (closes H8 None/"" bypass) or pin without level.
    eff_level = cli_zstd_level if cli_zstd_level is not None else lth.get("publication_zstd_level")
    eff_lib = cli_zstd_library if cli_zstd_library is not None else lth.get("publication_zstd_library")
    if eff_level is not None:
        if type(eff_level) is not int or not (1 <= eff_level <= 19):
            _emit_refusal(
                "REFUSED_POLICY",
                f"legacy_trunk_home.publication_zstd_level must be an integer 1..19, got {eff_level!r}",
                as_system_exit=as_system_exit,
            )
        _check_cross_key_requirements(
            classify_key("legacy_trunk_home.publication_zstd_level"),
            lth,
            cli_zstd_level=cli_zstd_level,
            cli_zstd_library=cli_zstd_library,
            where="legacy_trunk_home",
            as_system_exit=as_system_exit,
        )
    elif eff_lib is not None:
        _check_cross_key_requirements(
            classify_key("legacy_trunk_home.publication_zstd_library"),
            lth,
            cli_zstd_level=cli_zstd_level,
            cli_zstd_library=cli_zstd_library,
            where="legacy_trunk_home",
            as_system_exit=as_system_exit,
        )

    # Relay trunk intake caps: REQUIRED, each inside its bounds (0 switches a cap off).
    for cap_key, (cap_lo, cap_hi) in INTAKE_CAP_PRODUCTION_BOUNDS.items():
        cap_row = classify_key(f"legacy_trunk_home.{cap_key}")
        cap_val = lth.get(cap_key)
        if cap_val is None:
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_KEY",
                f"legacy_trunk_home.{cap_key} is REQUIRED on --production runs ({cap_row.reason})",
                as_system_exit=as_system_exit,
            )
        if type(cap_val) is not int or not (cap_lo <= cap_val <= cap_hi):
            _emit_refusal(
                "REFUSED_POLICY",
                f"legacy_trunk_home.{cap_key}={cap_val!r} must be within [{cap_lo}, {cap_hi}] in production ({cap_row.reason})",
                as_system_exit=as_system_exit,
            )

    # Bounded quorum_hold_s in production (<= QUORUM_HOLD_MAX_PRODUCTION_S = 300.0 s)
    if "quorum_hold_s" in lth and lth["quorum_hold_s"] is not None:
        raw_qh = lth["quorum_hold_s"]
        qh_val: float | None = None
        if not isinstance(raw_qh, bool):
            try:
                qh_val = float(raw_qh)
            except (TypeError, ValueError):
                qh_val = None
        if qh_val is None or not math.isfinite(qh_val) or not (0.0 <= qh_val <= QUORUM_HOLD_MAX_PRODUCTION_S):
            _emit_refusal(
                "REFUSED_POLICY",
                f"legacy_trunk_home.quorum_hold_s={raw_qh!r} must be in [0, {QUORUM_HOLD_MAX_PRODUCTION_S}] s in production",
                as_system_exit=as_system_exit,
            )

    # Fixed-order arithmetic of the trunk outer step: REQUIRED with value 1 on --production. A present key
    # must be the integer 1 (also in a finalize template); a complete (sealed) object must have it.
    _oa_row = classify_key("legacy_trunk_home.outer_arithmetic")
    if "outer_arithmetic" in lth:
        _oa_val = lth["outer_arithmetic"]
        if type(_oa_val) is not int or _oa_val != 1:
            _emit_refusal(
                "REFUSED_POLICY",
                f"legacy_trunk_home.outer_arithmetic={_oa_val!r} must be 1 on --production runs ({_oa_row.reason})",
                as_system_exit=as_system_exit,
            )
    elif require_complete:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"legacy_trunk_home.outer_arithmetic is REQUIRED (value 1) on --production runs ({_oa_row.reason})",
            as_system_exit=as_system_exit,
        )

    # Relay egress budget is REQUIRED on --production and must not be hollow
    _enforce_relay_egress_budget_production(
        lth.get("relay_egress_budget"),
        where="legacy_trunk_home",
        as_system_exit=as_system_exit,
    )

    # design ruling: the fixed-order arithmetic of the outer step is REQUIRED in production and its only sealed
    # value is the integer 1 (trusted homes of one run will not all be one processor family, library build and
    # thread count; without it two such homes publish different bytes and a takeover between them is refused).
    _oa = lth.get("outer_arithmetic")
    if _oa is None and finalize_seals_outer_arithmetic:
        _oa = 1      # the template check of finalize: the key is sealed right after it (no opt-out flag given)
    if _oa is None:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            "legacy_trunk_home.outer_arithmetic is REQUIRED on --production runs (finalize seals it by default; "
            "--trunk-outer-arithmetic 0 is for proof runs only)",
            as_system_exit=as_system_exit,
        )
    elif isinstance(_oa, bool) or _oa != 1:
        _emit_refusal(
            "REFUSED_POLICY",
            f"legacy_trunk_home.outer_arithmetic={_oa!r} must be the integer 1 in production",
            as_system_exit=as_system_exit,
        )

    # design ruling 6: the operator key that alone resumes a halted fragment is REQUIRED in production. A key
    # that is present must be an Ed25519 public key that is no home key; a finalize template may leave it to
    # --trunk-halt-resume-pubkey (finalize seals it right after this check).
    _hr_row = classify_key("legacy_trunk_home.halt_resume_pubkey")
    if lth.get("halt_resume_pubkey") is not None or "halt_resume_pubkey" in lth:
        from mesh.runtime.trunk_syncer import halt_resume as _halt_resume
        try:
            _hr_pub = _halt_resume.sealed_pubkey(lth)
            _hr_homes = lth.get("home_pubkeys")
            _halt_resume.check_distinct(_hr_pub, home_pubkeys=(_hr_homes if isinstance(_hr_homes, Mapping) else None))
        except (ValueError, TypeError) as exc:
            _emit_refusal(
                "REFUSED_POLICY",
                f"legacy_trunk_home.halt_resume_pubkey is not a usable operator key in production: {exc}",
                as_system_exit=as_system_exit,
            )
    elif not finalize_seals_halt_resume:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            "legacy_trunk_home.halt_resume_pubkey is REQUIRED on --production runs (give finalize "
            f"--trunk-halt-resume-pubkey: the operator's public key, a file holding it, or 'generate'; {_hr_row.reason})",
            as_system_exit=as_system_exit,
        )

    # design ruling of 2026-12-20: production learners are checkpoint-free (no local training checkpoints,
    # no capture stall, no checkpoint disk floor; restart re-joins from published state with a verified
    # published blob cache).
    _cf_row = classify_key("legacy_trunk_home.checkpoint_free")
    _cf_val = lth.get("checkpoint_free")
    if _cf_val is None and finalize_seals_checkpoint_free:
        _cf_val = True
    if _cf_val is not True:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY" if _cf_val is None else "REFUSED_POLICY",
            f"legacy_trunk_home.checkpoint_free=True is REQUIRED on --production runs ({_cf_row.reason})",
            as_system_exit=as_system_exit,
        )
    for _ck_key in (
        "checkpoint_every_steps",
        "checkpoint_every_tokens",
        "checkpoint_every_seconds",
        "checkpoint_min_free_gib",
        "checkpoint_keep_count",
    ):
        if int(lth.get(_ck_key, 0) or 0) != 0:
            _emit_refusal(
                "REFUSED_POLICY",
                f"legacy_trunk_home.{_ck_key}={lth.get(_ck_key)!r} is forbidden when legacy_trunk_home.checkpoint_free=True",
                as_system_exit=as_system_exit,
            )

    if require_complete:
        for req_key in _LTH_REQUIRED_KEYS:
            if req_key not in lth or lth[req_key] is None:
                _emit_refusal(
                    "REFUSED_MISSING_REQUIRED_KEY",
                    f"legacy_trunk_home.{req_key} is REQUIRED on --production runs",
                    as_system_exit=as_system_exit,
                )


def _refuse_forbidden_aggregation_mode(ug: Any, *, where: str, as_system_exit: bool) -> None:
    """A trunk aggregation mode with a FORBIDDEN value row is refused on every run, proof runs included."""
    if not isinstance(ug, Mapping):
        return
    mode = ug.get("aggregation_mode")
    row = POLICY_TABLE.get(f"update_guards.aggregation_mode.{mode}") if isinstance(mode, str) else None
    if row is not None and row.policy_class == PolicyClass.FORBIDDEN:
        _emit_refusal(
            "REFUSED_UNREPLAYABLE_AGGREGATION_MODE",
            f"{where}: update_guards.aggregation_mode={mode!r} is forbidden ({row.reason})",
            as_system_exit=as_system_exit,
        )


def schedule_top_lr_ppm(holder: Any) -> int | None:
    """The highest learning rate of the schedule a template or run object seals, in parts per million
    (rung_lrs and group_peak_lrs of native_lr_schedule / production_lr_schedule); None when none is sealed
    or it cannot be read (its own validation says why)."""
    if not isinstance(holder, Mapping):
        return None
    raw = holder.get("native_lr_schedule")
    if raw is None:
        raw = holder.get("production_lr_schedule")
    if not isinstance(raw, Mapping):
        return None
    vals: list[float] = []
    try:
        for x in raw.get("rung_lrs") or ():
            vals.append(float(x))
        peaks = raw.get("group_peak_lrs")
        if isinstance(peaks, Mapping):
            for x in peaks.values():
                vals.append(float(x))
    except (TypeError, ValueError):
        return None
    vals = [v for v in vals if v > 0.0]
    return int(round(max(vals) * 1_000_000)) if vals else None


def _enforce_guard_physical_lr_covers_schedule(holder: Any, *, where: str, as_system_exit: bool) -> None:
    """A cross-key rule of production (an internal lane; design ruling of 2026-12-19), for EVERY
    production template and run object that seals a schedule: the learning rate the physical norm bound is
    sealed with (update_guards.physical_inner_lr_ppm) is never below the highest learning rate of the sealed
    schedule. The first production run on hardware sealed 300 ppm beside a schedule whose first rung is
    600 ppm: a bound that refuses honest updates once the warm-up passes half of its top. The rule does not
    depend on any calibration key being sealed."""
    if not isinstance(holder, Mapping):
        return
    ug = holder.get("update_guards")
    top = schedule_top_lr_ppm(holder)
    if not isinstance(ug, Mapping) or top is None:
        return
    phys = ug.get("physical_inner_lr_ppm")
    if type(phys) is int and phys < top:
        _emit_refusal(
            "REFUSED_HOLLOW_UPDATE_GUARDS",
            f"{where}: update_guards.physical_inner_lr_ppm={phys} is below the highest learning rate of the "
            f"sealed schedule ({top} ppm): the physical norm bound would refuse honest updates at the "
            f"schedule's top; seal physical_inner_lr_ppm >= {top}",
            as_system_exit=as_system_exit,
        )


def guard_calibration_record_path(shape: str) -> Path:
    return GUARD_CALIBRATION_DIR / f"{shape}.json"


def _is_count(x: Any) -> bool:
    return type(x) is int and x >= 1


def _text(x: Any) -> bool:
    return isinstance(x, str) and bool(x.strip())


def load_guard_calibration_record(shape: Any, *, where: str = "launch", as_system_exit: bool = True) -> dict[str, Any]:
    """The calibration record of ``shape`` (ops/launch/fine3/guard_calibration/<shape>.json), validated.

    Refused by the shape's name when there is no record. Refused when the record lacks what makes it one:
    its shape (the file's own), the four update_guards keys inside the reviewed production ranges, the
    source run, the number of recorded offers it was derived from, and who derived and who reviewed it.
    """
    if not _text(shape) or "/" in str(shape) or str(shape).startswith("."):
        _emit_refusal(
            "REFUSED_NO_GUARD_CALIBRATION_RECORD",
            f"{where}: the template names no shape (shape={shape!r}): a production launch is held to the guard "
            f"calibration record of its shape ({GUARD_CALIBRATION_DIR}/<shape>.json)",
            as_system_exit=as_system_exit,
        )
    path = guard_calibration_record_path(str(shape))
    if not path.is_file():
        _emit_refusal(
            "REFUSED_NO_GUARD_CALIBRATION_RECORD",
            f"{where}: shape {shape!r} has no guard calibration record ({path} does not exist): a production "
            f"launch seals update_guards.{', update_guards.'.join(GUARD_CALIBRATION_RECORD_KEYS)} from the record "
            f"of its shape, and a record is made only from the recorded offers of honest learners of a real "
            f"run at that shape (RUN_PRODUCTION_SHAPE.md, 'How a calibration record is made'); the numbers of "
            f"another shape are not this shape's",
            as_system_exit=as_system_exit,
        )

    def bad(field: str, why: str) -> None:
        _emit_refusal(
            "REFUSED_INVALID_GUARD_CALIBRATION_RECORD",
            f"{where}: the guard calibration record of shape {shape!r} ({path}) is refused: {field} {why}",
            as_system_exit=as_system_exit,
        )

    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        bad("file", f"cannot be read as JSON ({exc})")
    if not isinstance(rec, dict):
        bad("file", "is not a JSON object")
    if rec.get("shape") != str(shape):
        bad("shape", f"is {rec.get('shape')!r}, not the shape the file is named for")
    keys = rec.get("update_guards")
    if not isinstance(keys, dict):
        bad("update_guards", "is missing")
    for key in GUARD_CALIBRATION_RECORD_KEYS:
        lo, hi = UG_PRODUCTION_CALIBRATION_RANGES[key]
        val = keys.get(key)
        if type(val) is not int or not (lo <= val <= hi):
            bad(f"update_guards.{key}", f"is {val!r}, not an integer within [{lo}, {hi}]")
    extra = sorted(set(keys) - set(GUARD_CALIBRATION_RECORD_KEYS))
    if extra:
        bad("update_guards", f"names keys a record does not calibrate: {extra}")
    source = rec.get("source")
    if not isinstance(source, dict):
        bad("source", "is missing (the run the offers were recorded on)")
    if not _text(source.get("run")):
        bad("source.run", "is missing (the run the offers were recorded on)")
    if not _is_count(source.get("offers_recorded")):
        bad("source.offers_recorded", f"is {source.get('offers_recorded')!r}, not a positive number of recorded offers")
    if rec.get("scope") not in GUARD_CALIBRATION_SCOPES:
        bad("scope", f"is {rec.get('scope')!r}, not one of {GUARD_CALIBRATION_SCOPES}")
    sign = rec.get("sign_off")
    if not isinstance(sign, dict):
        bad("sign_off", "is missing (who derived the record and who reviewed it)")
    for who in ("derived_by", "reviewed_by"):
        if not _text(sign.get(who)):
            bad(f"sign_off.{who}", "is missing")
    return rec


def guard_calibration_record_sha256(shape: str) -> str:
    """The digest a run names to seal a provisional record: sha256 of the record file's bytes."""
    return hashlib.sha256(guard_calibration_record_path(str(shape)).read_bytes()).hexdigest()


def production_update_guards_for_shape(shape: str, **overrides: Any) -> dict[str, Any]:
    """The update_guards block a production launch of ``shape`` seals: the production profile
    (UG.public_v2_production_policy()) plus the per-shape keys of the shape's calibration record. Refuses,
    by the shape's name, a shape without a record."""
    rec = load_guard_calibration_record(shape, where="update_guards", as_system_exit=True)
    return UG.public_v2_production_policy(**{**rec["update_guards"],
                                             UG_CALIBRATION_RECORD_KEY: guard_calibration_record_sha256(str(shape)),
                                             **overrides})


def _enforce_guard_calibration_scope(template: Mapping[str, Any], rec: Mapping[str, Any], open_admission: Any, *,
                                     where: str, as_system_exit: bool, run_object_only: bool = False) -> None:
    """A provisional record (coordinator's ruling of 2026-12-19, 11:50Z): the template names its digest and
    open_admission.max_nodes is within the internal stage's size. A reviewed record: nothing more is asked.
    No attestation condition: attestation is live in no launch path."""
    scope = rec.get("scope")
    if scope == "reviewed":
        return
    shape = template.get("shape")

    def refuse(missing: str) -> None:
        _emit_refusal(
            "REFUSED_PROVISIONAL_GUARD_CALIBRATION",
            f"{where}: the guard calibration record of shape {shape!r} has scope {scope!r} "
            f"(reviewed_by: {rec['sign_off']['reviewed_by']}): it may be sealed only by the run that extends it; "
            f"missing: {missing}",
            as_system_exit=as_system_exit,
        )

    if not run_object_only:
        want = guard_calibration_record_sha256(str(shape))
        named = template.get(GUARD_CALIBRATION_DIGEST_KEY)
        if named != want:
            refuse(f"the template key {GUARD_CALIBRATION_DIGEST_KEY} must name the record's digest {want} (it names {named!r})")
    oa = open_admission if isinstance(open_admission, Mapping) else {}
    nodes = oa.get("max_nodes")
    if type(nodes) is not int or not (1 <= nodes <= GUARD_PROVISIONAL_MAX_NODES):
        refuse(f"open_admission.max_nodes must be sealed within 1..{GUARD_PROVISIONAL_MAX_NODES} (it is {nodes!r}): "
               f"{GUARD_PROVISIONAL_MAX_NODES} is the size of the internal stage, the same bound above which signed "
               "terms are REQUIRED (design ruling); a run that admits more needs a record of scope 'reviewed'")


def _enforce_guard_calibration_of_shape(template: Any, *, where: str, as_system_exit: bool,
                                        open_admission: Any = None) -> None:
    """Production prepare and finalize (where the template's shape is known): the template's update_guards
    block seals what the calibration record of its shape gives. A run object alone carries no template; it
    is held to the required keys and to the schedule rule by ``enforce_run_object_policy``."""
    if not isinstance(template, Mapping):
        return
    ug = template.get("update_guards")
    if not isinstance(ug, Mapping):
        return
    shape = template.get("shape")
    rec = load_guard_calibration_record(shape, where=where, as_system_exit=as_system_exit)
    _enforce_guard_block_holds_record_values(ug, rec, where=where, as_system_exit=as_system_exit)
    # the sealed field of the run object names this record (the template command writes it)
    want_digest = guard_calibration_record_sha256(str(shape))
    have_digest = ug.get(UG_CALIBRATION_RECORD_KEY)
    if have_digest != want_digest:
        _emit_refusal(
            "REFUSED_GUARD_CALIBRATION_MISMATCH",
            f"{where}: update_guards.{UG_CALIBRATION_RECORD_KEY}={have_digest!r} differs from {want_digest}, the "
            f"sha256 of the guard calibration record of shape {shape!r} "
            f"({guard_calibration_record_path(str(shape))}): the run object names the record it is sealed from; "
            "the template command (prodshape_ctl.py template) writes it",
            as_system_exit=as_system_exit,
        )
    _enforce_guard_calibration_scope(template, rec, open_admission, where=where, as_system_exit=as_system_exit)


def _enforce_guard_block_holds_record_values(ug: Mapping[str, Any], rec: Mapping[str, Any], *, where: str,
                                             as_system_exit: bool) -> None:
    shape = rec.get("shape")
    for key, rule in GUARD_CALIBRATION_RECORD_KEYS.items():
        want = rec["update_guards"][key]
        have = ug.get(key)
        ok = type(have) is int and (have >= want if rule == "at_least" else have == want)
        if not ok:
            _emit_refusal(
                "REFUSED_GUARD_CALIBRATION_MISMATCH",
                f"{where}: update_guards.{key}={have!r} {'is below' if rule == 'at_least' else 'differs from'} "
                f"{want} of the guard calibration record of shape {shape!r} "
                f"({guard_calibration_record_path(str(shape))}; source: {rec['source']['run']}): seal the record's "
                f"value{' or more' if rule == 'at_least' else ''}",
                as_system_exit=as_system_exit,
            )


def guard_calibration_record_of_digest(digest: Any) -> dict[str, Any] | None:
    """The validated record of this tree whose file has the sha256 ``digest``, or None when no record has it."""
    if not isinstance(digest, str):
        return None
    for path in sorted(GUARD_CALIBRATION_DIR.glob("*.json")):
        try:
            if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                return load_guard_calibration_record(path.stem, where="run object", as_system_exit=False)
        except OSError:
            continue
    return None


def _enforce_guard_calibration_of_run_object(run_object: Mapping[str, Any], *, where: str, as_system_exit: bool) -> None:
    """A sealed production run object, alone (no template, no shape name): the record is the one its SEALED
    field update_guards.calibration_record_sha256 names. The block holds that record's values, and the run
    is inside the record's scope (a provisional record: open_admission.max_nodes at most 16). A digest that
    no record of this tree has is refused: such a run was sealed from no record this code can read."""
    ug = run_object.get("update_guards")
    if not isinstance(ug, Mapping):
        return
    digest = ug.get(UG_CALIBRATION_RECORD_KEY)
    rec = guard_calibration_record_of_digest(digest)
    if rec is None:
        _emit_refusal(
            "REFUSED_NO_GUARD_CALIBRATION_RECORD",
            f"{where}: update_guards.{UG_CALIBRATION_RECORD_KEY}={digest} is the sha256 of no guard calibration "
            f"record under {GUARD_CALIBRATION_DIR}: a production run is held to the record its run object names "
            "(a record that was changed after the run was sealed has another digest: the run is judged by the "
            "code of its own commit)",
            as_system_exit=as_system_exit,
        )
    _enforce_guard_block_holds_record_values(ug, rec, where=where, as_system_exit=as_system_exit)
    # the cap the coordinator and the validators enforce (open_admission.max_nodes bounded by run.max_nodes; a
    # run that states none can admit up to the code's ceiling): the one the signed-terms rule reads
    from mesh.control import open_admission as _OA
    _enforce_guard_calibration_scope({"shape": rec["shape"]}, rec, {"max_nodes": int(_OA.effective_max_nodes(run_object))},
                                     where=where, as_system_exit=as_system_exit, run_object_only=True)


def _enforce_update_guards_production(
    ug: Any,
    *,
    where: str,
    as_system_exit: bool,
) -> None:
    if not isinstance(ug, Mapping):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: update_guards is REQUIRED on --production runs",
            as_system_exit=as_system_exit,
        )
    # Explicit, before anything else: a mode that cannot be replayed is never sealed (a home must be movable).
    _refuse_forbidden_aggregation_mode(ug, where=where, as_system_exit=as_system_exit)
    try:
        norm = UG.validate_policy(dict(ug))
    except Exception as exc:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: update_guards failed schema validation: {exc}",
            as_system_exit=as_system_exit,
        )
    for key in sorted(norm):
        row = classify_key(f"update_guards.{key}")
        if row.policy_class == PolicyClass.PROOF_ONLY:
            _emit_refusal(
                "REFUSED_PROOF_ONLY_KEY",
                f"{where}: update_guards.{key} is PROOF-ONLY and cannot be sealed in production ({row.reason})",
                as_system_exit=as_system_exit,
            )

    # Spot validation keys are PROOF-ONLY: refused by name, before the comparison with the reviewed profile.
    for key in sorted(k for k in norm if k in _UG_SPOT_PROOF_ONLY_KEYS):
        _emit_refusal(
            "REFUSED_PROOF_ONLY_KEY",
            f"{where}: update_guards.{key} is PROOF-ONLY and is refused in production ({_UG_SPOT_PROOF_ONLY_REASON})",
            as_system_exit=as_system_exit,
        )

    # The debt-lane cap is PROOF-ONLY: refused by name, at any value.
    for key in sorted(k for k in norm if k in _UG_DEBT_CAP_PROOF_ONLY_KEYS):
        _emit_refusal(
            "REFUSED_PROOF_ONLY_KEY",
            f"{where}: update_guards.{key} is PROOF-ONLY and is refused in production ({_UG_DEBT_CAP_PROOF_ONLY_REASON})",
            as_system_exit=as_system_exit,
        )

    # The key of the design ruling, refused with its own name: left out or sealed off.
    if norm.get("recorded_ledger") is not True:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: update_guards.recorded_ledger is REQUIRED and must be True in production "
            f"({_UG_RECORDED_LEDGER_REASON}; the production profile is update_guards.public_v2_production_policy())",
            as_system_exit=as_system_exit,
        )

    # The keys of the design ruling of 2026-12-19 (an internal lane), each refused with its own name.
    for key in UG_PRODUCTION_REQUIRED_RULE_KEYS:
        if norm.get(key) is not True:
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_KEY",
                f"{where}: update_guards.{key} is REQUIRED and must be True in production "
                f"({_UG_REQUIRED_RULE_KEY_REASON}; the production profile is update_guards.public_v2_production_policy())",
                as_system_exit=as_system_exit,
            )

    # The name of the calibration record (rulings 1 and 3 with design ruling): refused by its own name.
    if UG_CALIBRATION_RECORD_KEY not in norm:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: update_guards.{UG_CALIBRATION_RECORD_KEY} is REQUIRED in production "
            f"({_UG_CALIBRATION_RECORD_REASON})",
            as_system_exit=as_system_exit,
        )

    prof = norm.get("profile")
    if prof not in ("public_v2", None):
        _emit_refusal(
            "REFUSED_HOLLOW_UPDATE_GUARDS",
            f"{where}: update_guards.profile={prof!r} must be 'public_v2' or omitted in production",
            as_system_exit=as_system_exit,
        )

    if norm.get("allow_unauthenticated_anchor_reset") is not False:
        row = classify_key("update_guards.allow_unauthenticated_anchor_reset")
        _emit_refusal(
            "REFUSED_HOLLOW_UPDATE_GUARDS",
            f"{where}: update_guards.allow_unauthenticated_anchor_reset must be False in production ({row.reason})",
            as_system_exit=as_system_exit,
        )

    for key, (lo, hi) in UG_PRODUCTION_CALIBRATION_RANGES.items():
        val = norm.get(key)
        if type(val) is not int or not (lo <= val <= hi):
            row = classify_key(f"update_guards.{key}")
            _emit_refusal(
                "REFUSED_HOLLOW_UPDATE_GUARDS",
                f"{where}: update_guards.{key}={val!r} must be within [{lo}, {hi}] in production ({row.reason})",
                as_system_exit=as_system_exit,
            )

    skip = (
        set(UG_PRODUCTION_CALIBRATION_RANGES)
        | set(_UG_FORBIDDEN_KEYS)
        | set(_UG_PROFILE_META_KEYS)
        | {UG_CALIBRATION_RECORD_KEY}
        | set(_UG_SPOT_ALLOWED_KEYS)
        | set(_UG_SMALL_COHORT_REF_ALLOWED_KEYS)
    )
    for key in sorted(set(_UG_REVIEWED_PROFILE) | set(norm)):
        if key in skip:
            continue
        expected = _UG_REVIEWED_PROFILE.get(key)
        actual = norm.get(key)
        if actual != expected:
            row = classify_key(f"update_guards.{key}")
            _emit_refusal(
                "REFUSED_HOLLOW_UPDATE_GUARDS",
                f"{where}: update_guards.{key}={actual!r} must equal reviewed public_v2_production_policy() "
                f"value {expected!r} in production ({row.reason})",
                as_system_exit=as_system_exit,
            )


def _enforce_transport_security_production(
    ts: Any,
    *,
    where: str,
    as_system_exit: bool,
) -> None:
    if not isinstance(ts, Mapping):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: run.transport_security is REQUIRED in production",
            as_system_exit=as_system_exit,
        )
    for key in sorted(ts):
        ts_row = classify_key(f"transport_security.{key}")
        if ts_row.policy_class == PolicyClass.PROOF_ONLY and ts.get(key) not in (None, "off", [], ()):
            _emit_refusal(
                "REFUSED_PROOF_ONLY_KEY",
                f"{where}: transport_security.{key}={ts.get(key)!r} is PROOF-ONLY: {ts_row.reason}",
                as_system_exit=as_system_exit,
            )
    if ts.get("v") != 1:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: transport_security.v must be 1 in production",
            as_system_exit=as_system_exit,
        )
    if ts.get("tls_required") is not True:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: transport_security.tls_required must be True in production",
            as_system_exit=as_system_exit,
        )
    ca_hash = ts.get("run_ca_sha256")
    valid_hash = (
        (isinstance(ca_hash, (bytes, bytearray)) and len(ca_hash) == 32)
        or (isinstance(ca_hash, str) and len(ca_hash.strip()) == 64)
    )
    if not valid_hash:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: transport_security.run_ca_sha256 must be a 32-byte digest in production",
            as_system_exit=as_system_exit,
        )
    if ts.get("mtls_control") is not True:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: transport_security.mtls_control must be True in production",
            as_system_exit=as_system_exit,
        )


def _enforce_relay_tier_policy_production(
    rtp: Any,
    *,
    where: str,
    as_system_exit: bool,
) -> None:
    if not isinstance(rtp, Mapping) or not rtp:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: relay_tier_policy is REQUIRED and must be non-empty in production",
            as_system_exit=as_system_exit,
        )
    for key in sorted(rtp):
        row = classify_key(f"relay_tier_policy.{key}")
        val = rtp.get(key)
        is_active = bool(val) if isinstance(val, bool) else (val is not None)
        if row.policy_class == PolicyClass.FORBIDDEN and is_active:
            _emit_refusal(
                "REFUSED_FORBIDDEN_KEY",
                f"{where}: relay_tier_policy.{key} is forbidden ({row.reason})",
                as_system_exit=as_system_exit,
            )
        if row.policy_class == PolicyClass.PROOF_ONLY and is_active:
            _emit_refusal(
                "REFUSED_PROOF_ONLY_KEY",
                f"{where}: relay_tier_policy.{key} is proof-only and refused with --production ({row.reason})",
                as_system_exit=as_system_exit,
            )
    if rtp.get("store_recovery") is not None:
        # ALLOWED: the production gate asks the block's own validator, and a standby member (without one the
        # block seals the operator's statement for a store that has no copy to be restored from)
        from mesh.control import store_recovery as _store_recovery
        _sr_block = rtp.get("store_recovery")
        try:
            _store_recovery.validate(_sr_block)
            _sr_why = "" if _sr_block.get("standby_peer_urls") else "it names no standby member (standby_peer_urls)"
        except Exception as exc:  # noqa: BLE001
            _sr_why = f"it is refused by its validator ({exc})"
        if _sr_why:
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: relay_tier_policy.store_recovery: {_sr_why}",
                as_system_exit=as_system_exit,
            )
    enforce_relay_capacity_production_rules({"relay_tier_policy": rtp}, where=where, as_system_exit=as_system_exit)
    if isinstance(rtp.get(_WA.KEY), Mapping):
        for field in _WIDE_AREA_PROOF_ONLY_KEYS:
            if rtp[_WA.KEY].get(field) is not None:
                _emit_refusal(
                    "REFUSED_PROOF_ONLY_KEY",
                    f"{where}: relay_tier_policy.wide_area.{field} is proof-only and refused with --production "
                    f"({_WIDE_AREA_PROOF_ONLY_REASON})",
                    as_system_exit=as_system_exit,
                )
    if rtp.get(_WA.KEY) is not None:
        # ALLOWED: the production gate no longer refuses the block as a whole, so it asks the block's own validator
        try:
            _WA.validate(rtp.get(_WA.KEY))
        except Exception as exc:  # noqa: BLE001
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: relay_tier_policy.wide_area is refused by its validator ({exc})",
                as_system_exit=as_system_exit,
            )
    if rtp.get("v") != 1:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: relay_tier_policy.v must be 1 in production",
            as_system_exit=as_system_exit,
        )
    rc = rtp.get("relay_count")
    if type(rc) is not int or not (3 <= rc <= 256):
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: relay_tier_policy.relay_count must be an integer in 3..256 in production (got {rc!r})",
            as_system_exit=as_system_exit,
        )
    if rtp.get("classed_admission") is not True:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: relay_tier_policy.classed_admission must be True in production",
            as_system_exit=as_system_exit,
        )
    # The two keys of the design ruling, each refused with its own name.
    if rtp.get("relay_session_recovery") is not True:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: relay_tier_policy.relay_session_recovery is REQUIRED and must be True in production "
            f"({_RELAY_TIER_POLICY_RECOVERY_REQUIRED_ROWS['relay_session_recovery']})",
            as_system_exit=as_system_exit,
        )
    exit_s = rtp.get("authority_loss_exit_s")
    if exit_s is None:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: relay_tier_policy.authority_loss_exit_s is REQUIRED in production "
            f"({_RELAY_TIER_POLICY_RECOVERY_REQUIRED_ROWS['authority_loss_exit_s']})",
            as_system_exit=as_system_exit,
        )
    exit_lo, exit_hi = RELAY_AUTHORITY_LOSS_EXIT_PRODUCTION_BOUNDS
    if type(exit_s) is not int or not (exit_lo <= exit_s <= exit_hi):
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: relay_tier_policy.authority_loss_exit_s={exit_s!r} must be an integer within "
            f"[{exit_lo}, {exit_hi}] s in production",
            as_system_exit=as_system_exit,
        )


def _enforce_relay_egress_budget_production(
    reb: Any,
    *,
    where: str,
    as_system_exit: bool,
) -> None:
    if not isinstance(reb, Mapping) or not reb:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: legacy_trunk_home.relay_egress_budget is REQUIRED and must be non-empty in production",
            as_system_exit=as_system_exit,
        )
    for key in sorted(reb):
        classify_key(f"relay_egress_budget.{key}")
    try:
        TE.validate_sealed(dict(reb))
    except ValueError as exc:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: {exc}",
            as_system_exit=as_system_exit,
        )
    _mib = reb.get("mib_per_learner_hour")
    if type(_mib) is not int or not (1 <= _mib <= RELAY_EGRESS_MAX_MIB_PER_LEARNER_HOUR):
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: legacy_trunk_home.relay_egress_budget.mib_per_learner_hour={_mib!r} must be within "
            f"[1, {RELAY_EGRESS_MAX_MIB_PER_LEARNER_HOUR}] in production (A6: a huge value makes the meter count and never refuse)",
            as_system_exit=as_system_exit,
        )
    if reb.get("refuse") is not True:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: legacy_trunk_home.relay_egress_budget.refuse must be True in production (A6: without refuse=True the meter only counts and serves; H5)",
            as_system_exit=as_system_exit,
        )


def _enforce_ownership_epochs_production(
    oe: Any,
    *,
    where: str,
    as_system_exit: bool,
) -> None:
    if not isinstance(oe, Mapping) or not oe:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: run.ownership_epochs is REQUIRED and must be enabled in production (B9)",
            as_system_exit=as_system_exit,
        )
    for key in sorted(oe):
        classify_key(f"ownership_epochs.{key}")
    if oe.get("v") != 1:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: ownership_epochs.v must be 1 in production (B9)",
            as_system_exit=as_system_exit,
        )
    if oe.get("enabled") is not True:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: ownership_epochs.enabled must be True in production (B9)",
            as_system_exit=as_system_exit,
        )


def _enforce_learner_tier_production(
    lt: Any,
    *,
    where: str,
    as_system_exit: bool,
) -> None:
    """design ruling of 2026-12-18: a production run seals the learner tier, valid and enabled."""
    if lt is None:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: run.learner_tier is REQUIRED in production ({_LEARNER_TIER_REQUIRED_REASON})",
            as_system_exit=as_system_exit,
        )
    if not isinstance(lt, Mapping):
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: run.learner_tier must be a map in production (got {type(lt).__name__})",
            as_system_exit=as_system_exit,
        )
    for key in sorted(lt):
        if f"learner_tier.{key}" not in POLICY_TABLE:
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: learner_tier.{key} is not a key of the run.learner_tier block",
                as_system_exit=as_system_exit,
            )
    from mesh.control import learner_tier as _LT
    from mesh.wire.status import DynError as _DynError

    try:
        _LT.validate_policy(dict(lt))
    except _DynError as exc:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: run.learner_tier is not a valid learner_tier policy in production ({exc})",
            as_system_exit=as_system_exit,
        )
    if lt.get("enabled") is not True:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: run.learner_tier is REQUIRED and learner_tier.enabled must be True in production "
            f"({_LEARNER_TIER_REQUIRED_REASON})",
            as_system_exit=as_system_exit,
        )


def _enforce_no_presealed_identities(
    run_object: Mapping[str, Any],
    *,
    where: str,
    as_system_exit: bool,
) -> None:
    ni = run_object.get("native_initialization")
    if isinstance(ni, Mapping):
        if ni.get("owners") or ni.get("reserved"):
            _emit_refusal(
                "REFUSED_PRESEALED_PARTICIPANTS",
                f"{where}: run.native_initialization must not carry pre-sealed owners or reserved participants in production",
                as_system_exit=as_system_exit,
            )
    nlr = run_object.get("native_learner_roster")
    if isinstance(nlr, Mapping):
        if nlr.get("learners") or nlr.get("participants"):
            _emit_refusal(
                "REFUSED_PRESEALED_PARTICIPANTS",
                f"{where}: run.native_learner_roster must not carry pre-sealed learners in production",
                as_system_exit=as_system_exit,
            )


def _normalize_pubkey_bytes(raw: Any) -> bytes | None:
    if isinstance(raw, (bytes, bytearray)):
        b = bytes(raw)
        return b if len(b) == 32 else None
    if isinstance(raw, str):
        s = raw.strip()
        if len(s) == 64:
            try:
                return bytes.fromhex(s)
            except ValueError:
                return None
    return None


def _enforce_validator_quorum_entries(
    validators: Any,
    threshold: Any,
    *,
    label: str,
    where: str,
    as_system_exit: bool,
) -> tuple[list[tuple[str, bytes]], int]:
    if not isinstance(validators, (list, tuple)) or len(validators) < MIN_PRODUCTION_VALIDATORS:
        _emit_refusal(
            "REFUSED_WEAK_VALIDATOR_QUORUM",
            f"{where}: {label}.validators must have at least {MIN_PRODUCTION_VALIDATORS} distinct validators in production "
            f"(got {len(validators) if isinstance(validators, (list, tuple)) else 0})",
            as_system_exit=as_system_exit,
        )
    seen_ids: set[str] = set()
    seen_pubs: set[bytes] = set()
    norm_entries: list[tuple[str, bytes]] = []
    for entry in validators:
        if not isinstance(entry, Mapping):
            _emit_refusal(
                "REFUSED_WEAK_VALIDATOR_QUORUM",
                f"{where}: {label}.validators entry must be a mapping",
                as_system_exit=as_system_exit,
            )
        vid = entry.get("validator_id")
        pub = _normalize_pubkey_bytes(entry.get("pubkey"))
        if not isinstance(vid, str) or not vid.strip() or pub is None:
            _emit_refusal(
                "REFUSED_WEAK_VALIDATOR_QUORUM",
                f"{where}: {label}.validators entries require valid validator_id and 32-byte pubkey",
                as_system_exit=as_system_exit,
            )
        if vid in seen_ids:
            _emit_refusal(
                "REFUSED_WEAK_VALIDATOR_QUORUM",
                f"{where}: {label}.validators has duplicate validator_id {vid!r}",
                as_system_exit=as_system_exit,
            )
        if pub in seen_pubs:
            _emit_refusal(
                "REFUSED_WEAK_VALIDATOR_QUORUM",
                f"{where}: {label}.validators must use distinct public keys (duplicate pubkey for {vid!r})",
                as_system_exit=as_system_exit,
            )
        seen_ids.add(vid)
        seen_pubs.add(pub)
        norm_entries.append((vid, pub))
    n_vals = len(norm_entries)
    if (
        type(threshold) is not int
        or threshold < MIN_PRODUCTION_QUORUM_THRESHOLD
        or threshold * 2 <= n_vals
        or threshold > n_vals
    ):
        _emit_refusal(
            "REFUSED_WEAK_VALIDATOR_QUORUM",
            f"{where}: {label} quorum threshold must be >= {MIN_PRODUCTION_QUORUM_THRESHOLD}, > {n_vals}/2, "
            f"and <= {n_vals} in production (got threshold={threshold!r} for {n_vals} validators)",
            as_system_exit=as_system_exit,
        )
    return sorted(norm_entries), threshold


def _enforce_open_admission_production(
    oa: Any,
    vq: Any,
    *,
    where: str,
    as_system_exit: bool,
    allow_prep_only_keys: bool = False,
    require_validator_quorum: bool = True,
) -> None:
    if not isinstance(oa, Mapping):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: open_admission with sealed validator quorum is REQUIRED on --production runs",
            as_system_exit=as_system_exit,
        )
    for key in sorted(oa):
        if allow_prep_only_keys and key == "class_template_classes":
            continue
        classify_key(f"open_admission.{key}")
    if oa.get("v") != 1:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: open_admission.v must be 1 in production",
            as_system_exit=as_system_exit,
        )
    if oa.get("enabled") is not True:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: open_admission.enabled must be True in production",
            as_system_exit=as_system_exit,
        )
    if oa.get("allow_zero_learners") is not True:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: open_admission.allow_zero_learners=True is REQUIRED on --production runs",
            as_system_exit=as_system_exit,
        )
    for op_field in ("revocation_operator_pubkeys", "coordinator_pubkeys"):
        pubs = oa.get(op_field)
        if not isinstance(pubs, (list, tuple)) or not pubs or any(_normalize_pubkey_bytes(p) is None for p in pubs):
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_KEY",
                f"{where}: explicit non-empty open_admission.{op_field} is REQUIRED on --production runs",
                as_system_exit=as_system_exit,
            )

    oa_pair: tuple[list[tuple[str, bytes]], int] | None = None
    if "validators" in oa or "quorum_threshold" in oa or not require_validator_quorum:
        oa_pair = _enforce_validator_quorum_entries(
            oa.get("validators"),
            oa.get("quorum_threshold"),
            label="open_admission",
            where=where,
            as_system_exit=as_system_exit,
        )
    if require_validator_quorum:
        if not isinstance(vq, Mapping):
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_KEY",
                f"{where}: run.validator_quorum is REQUIRED in production",
                as_system_exit=as_system_exit,
            )
        for key in sorted(vq):
            _vq_row = classify_key(f"validator_quorum.{key}")
            if _vq_row.policy_class == PolicyClass.PROOF_ONLY and vq.get(key) is not None:
                _emit_refusal(
                    "REFUSED_PROOF_ONLY_KEY",
                    f"{where}: validator_quorum.{key} is proof-only and refused with --production ({_vq_row.reason})",
                    as_system_exit=as_system_exit,
                )
        if vq.get("v") != 1:
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: validator_quorum.v must be 1 in production",
                as_system_exit=as_system_exit,
            )
        vq_pair = _enforce_validator_quorum_entries(
            vq.get("validators"),
            vq.get("threshold"),
            label="validator_quorum",
            where=where,
            as_system_exit=as_system_exit,
        )
        if oa_pair is not None and oa_pair != vq_pair:
            _emit_refusal(
                "REFUSED_POLICY",
                f"{where}: open_admission validators/quorum_threshold must match validator_quorum",
                as_system_exit=as_system_exit,
            )


def _enforce_no_local_operator_or_validator_seeds(
    work_dir: Path | str | None,
    *,
    where: str,
    as_system_exit: bool,
) -> None:
    if work_dir is None:
        return
    key_dir = Path(work_dir) / "keys"
    if not key_dir.is_dir():
        return
    for seed_name in ("revocation-operator.seed", "admission-coordinator.seed"):
        if (key_dir / seed_name).exists():
            _emit_refusal(
                "REFUSED_ONE_HOST_OPERATOR_SEEDS",
                f"{where}: local {seed_name} exists in {key_dir}; public --production runs forbid "
                f"single-host generated operator seeds (re-run prepare --production with --revocation-operator-pubkey "
                f"and --coordinator-pubkey)",
                as_system_exit=as_system_exit,
            )
    for seed_path in sorted(key_dir.glob("validator*.seed")):
        _emit_refusal(
            "REFUSED_ONE_HOST_VALIDATOR_KEYS",
            f"{where}: local validator seed {seed_path.name} exists in {key_dir}; public --production runs "
            f"forbid single-host validator seeds",
            as_system_exit=as_system_exit,
        )


def enforce_prepare_policy(
    args: Any,
    template: Mapping[str, Any] | None = None,
    *,
    production: bool,
    as_system_exit: bool = True,
) -> None:
    """Enforce POLICY_TABLE for ``prepare`` in one place."""
    # Always-forbidden prepare flags (even without --production or alongside --validator-pubkey-json)
    if _flag_is_set(args, "open_admission_validators"):
        row = classify_key("flag.prepare.open_admission_validators")
        _emit_refusal(
            "REFUSED_ONE_HOST_VALIDATOR_KEYS",
            f"--open-admission-validators is forbidden ({row.reason})",
            as_system_exit=as_system_exit,
        )

    if not production:
        return

    # Enforce every flag.prepare.* row
    for row_key, row in POLICY_TABLE.items():
        if not row_key.startswith("flag.prepare."):
            continue
        dest = row_key.split(".", 2)[2]
        is_set = _flag_is_set(args, dest)
        if row.policy_class == PolicyClass.FORBIDDEN and is_set:
            _emit_refusal(
                "REFUSED_FORBIDDEN_FLAG",
                f"--{dest.replace('_', '-')} is forbidden ({row.reason})",
                as_system_exit=as_system_exit,
            )
        elif row.policy_class == PolicyClass.PROOF_ONLY and is_set:
            code = "REFUSED_PROOF_RUN_PROFILE" if dest in ("profile", "proof_run", "expected_learners", "placement") else "REFUSED_PROOF_ONLY_FLAG"
            _emit_refusal(
                code,
                f"--{dest.replace('_', '-')} is proof-only and refused with --production ({row.reason})",
                as_system_exit=as_system_exit,
            )
        elif row.policy_class == PolicyClass.REQUIRED and not is_set:
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_FLAG",
                f"--{dest.replace('_', '-')} is REQUIRED on --production prepare ({row.reason})",
                as_system_exit=as_system_exit,
            )

    # Enforce >= 2-of-3 validator quorum on --production prepare
    val_jsons = list(getattr(args, "validator_pubkey_json", None) or [])
    if len(val_jsons) < MIN_PRODUCTION_VALIDATORS:
        _emit_refusal(
            "REFUSED_WEAK_VALIDATOR_QUORUM",
            f"--production prepare requires at least {MIN_PRODUCTION_VALIDATORS} independent "
            f"--validator-pubkey-json files (got {len(val_jsons)})",
            as_system_exit=as_system_exit,
        )
    raw_q = getattr(args, "open_admission_quorum", None)
    if raw_q is not None and int(raw_q) > 0:
        q = int(raw_q)
        if q < MIN_PRODUCTION_QUORUM_THRESHOLD or q * 2 <= len(val_jsons) or q > len(val_jsons):
            _emit_refusal(
                "REFUSED_WEAK_VALIDATOR_QUORUM",
                f"--production prepare requires --open-admission-quorum >= {MIN_PRODUCTION_QUORUM_THRESHOLD} "
                f"and > {len(val_jsons)}/2 (got {q} for {len(val_jsons)} validators)",
                as_system_exit=as_system_exit,
            )

    if isinstance(template, Mapping):
        _refuse_join_transport_in_production(template.get("join_transport"), where="prepare", as_system_exit=as_system_exit)
        _check_template_learner_peers(template, production=True, as_system_exit=as_system_exit)
        if template.get("update_guards") is not None:
            _enforce_update_guards_production(
                template.get("update_guards"),
                where="prepare",
                as_system_exit=as_system_exit,
            )
            _enforce_guard_physical_lr_covers_schedule(template, where="prepare", as_system_exit=as_system_exit)
            # what prepare will seal as open_admission, from its flags (launch_common._cmd_prepare)
            _oa_nodes = int(getattr(args, "open_admission_max_nodes", 0) or 0)
            _enforce_guard_calibration_of_shape(
                template, where="prepare", as_system_exit=as_system_exit,
                open_admission={
                    "require_attestation": bool(getattr(args, "open_admission_require_attestation", False)),
                    "max_nodes": _oa_nodes if _oa_nodes > 0 else template.get("max_nodes"),
                })


def enforce_finalize_policy(
    args: Any,
    template: Mapping[str, Any] | None,
    prep_info: Mapping[str, Any] | None,
    canon_info: Mapping[str, Any] | None,
    *,
    production: bool,
    work_dir: Path | str | None = None,
    as_system_exit: bool = True,
) -> None:
    """Enforce POLICY_TABLE for ``finalize`` in one place (replaces all scattered _refuse_* checks)."""
    tmpl = template if isinstance(template, Mapping) else {}
    prep = prep_info if isinstance(prep_info, Mapping) else {}

    # Always-forbidden booleans in template
    for bkey in ("failpoints", "rendezvous_enabled"):
        if tmpl.get(bkey) is True:
            row = classify_key(f"run.{bkey}")
            _emit_refusal(
                "REFUSED_FORBIDDEN_KEY",
                f"{bkey}=True is forbidden always ({row.reason})",
                as_system_exit=as_system_exit,
            )

    _refuse_forbidden_aggregation_mode(tmpl.get("update_guards"), where="finalize", as_system_exit=as_system_exit)

    if not production:
        return

    for _jt_source in (tmpl, prep):
        _refuse_join_transport_in_production(_jt_source.get("join_transport"), where="finalize", as_system_exit=as_system_exit)

    # The additive publication, sealed by the template or by --trunk-publication-additive, requires the four
    # aggregate bound keys (which finalize seals from the template alone). Judged here, before the flag and
    # the key are refused as proof-only, so that the refusal names the missing bounds.
    _tmpl_lth = tmpl.get("legacy_trunk_home")
    _check_additive_requires_aggregate_bounds(
        _tmpl_lth,
        additive_sealed=_flag_is_set(args, "trunk_publication_additive")
        or (isinstance(_tmpl_lth, Mapping) and _tmpl_lth.get("publication_additive") is not None),
        where="finalize",
        as_system_exit=as_system_exit,
    )

    # The keys --trunk-home-flag names: each is judged by its own row (the flag itself is ALLOWED).
    for _item in (getattr(args, "trunk_home_flag", None) or ()):
        _thf_key = str(_item).split("=", 1)[0].strip()
        _thf_row = classify_key(f"legacy_trunk_home.{_thf_key}")
        if _thf_row.policy_class in (PolicyClass.PROOF_ONLY, PolicyClass.FORBIDDEN):
            _emit_refusal(
                "REFUSED_PROOF_ONLY_KEY" if _thf_row.policy_class == PolicyClass.PROOF_ONLY else "REFUSED_FORBIDDEN_KEY",
                f"finalize: --trunk-home-flag {_thf_key} seals legacy_trunk_home.{_thf_key}, refused with --production "
                f"({_thf_row.reason})",
                as_system_exit=as_system_exit,
            )

    # 1. Enforce finalize CLI flags against POLICY_TABLE
    for row_key, row in POLICY_TABLE.items():
        if not row_key.startswith("flag.finalize."):
            continue
        dest = row_key.split(".", 2)[2]
        is_set = _flag_is_set(args, dest)
        if row.policy_class == PolicyClass.FORBIDDEN and is_set:
            _emit_refusal(
                "REFUSED_FORBIDDEN_FLAG",
                f"--{dest.replace('_', '-')} is forbidden ({row.reason})",
                as_system_exit=as_system_exit,
            )
        elif row.policy_class == PolicyClass.PROOF_ONLY and is_set:
            code = "REFUSED_PROOF_RUN_PROFILE" if dest in ("profile", "proof_run", "expected_learners", "placement") else "REFUSED_PROOF_ONLY_FLAG"
            _emit_refusal(
                code,
                f"--{dest.replace('_', '-')} is proof-only and refused with --production ({row.reason})",
                as_system_exit=as_system_exit,
            )

    # 2. Enforce prepare provenance, zero local operator/validator seeds, and zero pre-sealed participants
    if prep.get("production") is not True:
        _emit_refusal(
            "REFUSED_NONPRODUCTION_PREPARE",
            "finalize --production requires a work directory prepared with prepare --production "
            "(prep_info.json must carry production=true)",
            as_system_exit=as_system_exit,
        )
    _enforce_no_local_operator_or_validator_seeds(work_dir, where="finalize", as_system_exit=as_system_exit)
    if prep.get("participants") or prep.get("reserved_participants"):
        _emit_refusal(
            "REFUSED_PRESEALED_PARTICIPANTS",
            "pre-sealed or reserved participants are forbidden on --production runs; "
            "prepare with --validator-pubkey-json and omit --participants/--reserve-participants",
            as_system_exit=as_system_exit,
        )

    # 3. Enforce learner-peer path refusal across template
    _check_template_learner_peers(tmpl, production=True, as_system_exit=as_system_exit)

    # 4. Enforce top-level PROOF_ONLY keys in template / prep_info
    for row_key, row in POLICY_TABLE.items():
        if not row_key.startswith("run."):
            continue
        field = row_key.split(".", 1)[1]
        if row.policy_class == PolicyClass.PROOF_ONLY:
            if tmpl.get(field) is not None or prep.get(field) is not None:
                code = "REFUSED_PROOF_RUN_PROFILE" if field == "scale_profile" else "REFUSED_PROOF_ONLY_KEY"
                _emit_refusal(
                    code,
                    f"{field} is proof-only and refused with --production ({row.reason})",
                    as_system_exit=as_system_exit,
                )

    # 5. Enforce REQUIRED public production defenses & bindings
    _enforce_open_admission_production(
        prep.get("open_admission"),
        None,
        where="finalize",
        as_system_exit=as_system_exit,
        allow_prep_only_keys=True,
        require_validator_quorum=False,
    )

    pki = prep.get("pki")
    ts = tmpl.get("transport_security")
    has_tls = (isinstance(pki, Mapping) and bool(pki.get("ca_sha256_hex"))) or (
        isinstance(ts, Mapping) and bool(ts.get("tls_required")) and bool(ts.get("run_ca_sha256"))
    )
    if not has_tls:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            "transport_security (sealed TLS CA via --run-pki) is REQUIRED on --production runs (no plaintext transport)",
            as_system_exit=as_system_exit,
        )

    _enforce_update_guards_production(
        tmpl.get("update_guards"),
        where="finalize",
        as_system_exit=as_system_exit,
    )
    _enforce_guard_physical_lr_covers_schedule(tmpl, where="finalize", as_system_exit=as_system_exit)
    _enforce_guard_calibration_of_shape(tmpl, where="finalize", as_system_exit=as_system_exit,
                                        open_admission=prep.get("open_admission"))

    _enforce_relay_tier_policy_production(
        tmpl.get("relay_tier_policy"),
        where="finalize",
        as_system_exit=as_system_exit,
    )

    _enforce_ownership_epochs_production(
        tmpl.get("ownership_epochs"),
        where="finalize",
        as_system_exit=as_system_exit,
    )

    # The learner tier (design ruling of 2026-12-18), judged on the map finalize would seal: the prepared
    # directory's when it has one, the template's otherwise (launch_common, the learner_tier block of finalize).
    _enforce_learner_tier_production(
        prep.get("learner_tier") if prep.get("learner_tier") is not None else tmpl.get("learner_tier"),
        where="finalize",
        as_system_exit=as_system_exit,
    )

    # Canonical corpus required (grant_shards > 1 and grant_runtime are ALLOWED!)
    cpol = canon_info.get("policy") if isinstance(canon_info, Mapping) else None
    if not isinstance(cpol, Mapping):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            "canon_corpus (via --canon-root) is REQUIRED on --production runs",
            as_system_exit=as_system_exit,
        )
    if not cpol.get("server_tls_sha256"):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            "canon_corpus.server_tls_sha256 is REQUIRED on --production runs",
            as_system_exit=as_system_exit,
        )
    urls = cpol.get("block_server_urls")
    if not isinstance(urls, (list, tuple)) or not urls or any(not str(u).startswith("https://") for u in urls):
        _emit_refusal(
            "REFUSED_POLICY",
            "canon_corpus.block_server_urls must be non-empty https:// URLs on --production runs",
            as_system_exit=as_system_exit,
        )
    tmpl_canon = tmpl.get("canon") if isinstance(tmpl.get("canon"), Mapping) else {}
    _check_grant_runtime_production(
        cpol.get("grant_runtime") if cpol.get("grant_runtime") is not None else tmpl_canon.get("grant_runtime"),
        where="finalize", as_system_exit=as_system_exit)
    # The limits a template names, by the rule the sealed run object is held to (enforce_run_object_policy):
    # every key has a row and none is 0. (Finalize seals the larger of a template limit and its own value.)
    _check_limits_production(tmpl.get("limits"), where="finalize", as_system_exit=as_system_exit)
    raw_cqt = cpol.get("corrupt_quarantine_threshold")
    if raw_cqt is None:
        raw_cqt = tmpl_canon.get("corrupt_quarantine_threshold")
    if raw_cqt is not None and (isinstance(raw_cqt, bool) or not isinstance(raw_cqt, int) or int(raw_cqt) < 2):
        _emit_refusal(
            "REFUSED_POLICY",
            f"canon_corpus.corrupt_quarantine_threshold must be >= 2 on --production runs (got {raw_cqt!r})",
            as_system_exit=as_system_exit,
        )

    # Trunk authority and legacy_trunk_home required
    if tmpl.get("trunk_authority") != S.TRUNK_AUTHORITY_LEGACY_HOME:
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            "trunk_authority == 'legacy_home' is REQUIRED on --production runs",
            as_system_exit=as_system_exit,
        )
    lth = tmpl.get("legacy_trunk_home")
    if not isinstance(lth, Mapping):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            "legacy_trunk_home is REQUIRED on --production runs",
            as_system_exit=as_system_exit,
        )
    cli_outage: dict[str, Any] | None = None
    raw_cli_outage = getattr(args, "trunk_outage", None)
    if raw_cli_outage:
        try:
            cli_outage = TO.parse_flag(raw_cli_outage)
        except ValueError as exc:
            _emit_refusal(
                "REFUSED_POLICY",
                f"finalize: invalid --trunk-outage: {exc}",
                as_system_exit=as_system_exit,
            )
    _check_lth_mapping(
        lth,
        production=True,
        template=tmpl,
        cli_zstd_level=getattr(args, "trunk_publication_zstd_level", None),
        cli_zstd_library=getattr(args, "trunk_publication_zstd_library", None),
        cli_outage=cli_outage,
        require_complete=False,
        as_system_exit=as_system_exit,
        finalize_seals_outer_arithmetic=getattr(args, "trunk_outer_arithmetic", None) in (None, 1),
        finalize_seals_owner_host_genesis=_flag_is_set(args, "owner_host_genesis_bank"),
        finalize_seals_halt_resume=_flag_is_set(args, "trunk_halt_resume_pubkey"),
        finalize_seals_checkpoint_free=bool(getattr(args, "checkpoint_free", False)),
    )
    # design ruling 1: before the model export, from what prepare sealed and the template names
    _require_signed_terms_above_the_cap(
        {"open_admission": prep.get("open_admission"), "max_nodes": tmpl.get("max_nodes")}, lth,
        where="finalize", as_system_exit=as_system_exit)


def enforce_no_proof_only_keys(
    run_object: Mapping[str, Any] | None,
    *,
    where: str = "launch",
    as_system_exit: bool = False,
) -> None:
    """Refuse any PROOF_ONLY or FORBIDDEN key on a decoded RunObject (used by adopt/rehearsal checks)."""
    if not isinstance(run_object, Mapping):
        return
    _unmarked_model = run_object.get("model")
    if isinstance(_unmarked_model, Mapping):
        _refuse_join_transport_in_production(_unmarked_model.get("join_transport"), where=where, as_system_exit=as_system_exit)
    if run_object.get("scale_profile") is not None:
        row = classify_key("run.scale_profile")
        _emit_refusal(
            "REFUSED_PROOF_RUN_PROFILE",
            f"{where}: run.scale_profile is proof-only and cannot be used in production ({row.reason})",
            as_system_exit=as_system_exit,
        )
    for key in sorted(run_object):
        row = classify_key(f"run.{key}")
        val = run_object.get(key)
        if row.policy_class == PolicyClass.FORBIDDEN:
            if row.boolean_off_only:
                if val is not False:
                    _emit_refusal(
                        "REFUSED_FORBIDDEN_KEY",
                        f"{where}: run.{key}={val!r} is forbidden ({row.reason})",
                        as_system_exit=as_system_exit,
                    )
            elif val is not None:
                _emit_refusal(
                    "REFUSED_FORBIDDEN_KEY",
                    f"{where}: run.{key} is forbidden ({row.reason})",
                    as_system_exit=as_system_exit,
                )
        elif row.policy_class == PolicyClass.PROOF_ONLY and val is not None:
            code = "REFUSED_PROOF_RUN_PROFILE" if key == "scale_profile" else "REFUSED_PROOF_ONLY_KEY"
            _emit_refusal(
                code,
                f"{where}: run.{key} is proof-only and cannot be used in production ({row.reason})",
                as_system_exit=as_system_exit,
            )
    rtp = run_object.get("relay_tier_policy")
    if isinstance(rtp, Mapping):
        for key in sorted(rtp):
            row = classify_key(f"relay_tier_policy.{key}")
            val = rtp.get(key)
            is_active = bool(val) if isinstance(val, bool) else (val is not None)
            if row.policy_class == PolicyClass.PROOF_ONLY and is_active:
                _emit_refusal(
                    "REFUSED_PROOF_ONLY_KEY",
                    f"{where}: relay_tier_policy.{key} is proof-only ({row.reason})",
                    as_system_exit=as_system_exit,
                )
    vq = run_object.get("validator_quorum")
    if isinstance(vq, Mapping):
        for key in sorted(vq):
            row = POLICY_TABLE.get(f"validator_quorum.{key}")
            if row is not None and row.policy_class == PolicyClass.PROOF_ONLY and vq.get(key) is not None:
                _emit_refusal(
                    "REFUSED_PROOF_ONLY_KEY",
                    f"{where}: validator_quorum.{key} is proof-only ({row.reason})",
                    as_system_exit=as_system_exit,
                )
    lth = run_object.get("legacy_trunk_home")
    if isinstance(lth, Mapping):
        _check_template_learner_peers(lth, production=True, as_system_exit=as_system_exit)
        elc = lth.get("expert_lane_config")
        if isinstance(elc, Mapping):
            _check_expert_lane_env(
                elc.get("env"),
                production=True,
                where=f"{where}: legacy_trunk_home.expert_lane_config.env",
                as_system_exit=as_system_exit,
            )
        for key in sorted(lth):
            if key in ("expert_profile", "env"):
                continue
            row = classify_key(f"legacy_trunk_home.{key}")
            val = lth.get(key)
            is_active = bool(val) if isinstance(val, bool) else (val is not None)
            if row.policy_class == PolicyClass.PROOF_ONLY and is_active:
                code = "REFUSED_EXPERIMENTAL_TRUNK_SWARM" if key == "trunk_swarm" else "REFUSED_PROOF_ONLY_KEY"
                _emit_refusal(
                    code,
                    f"{where}: legacy_trunk_home.{key} is proof-only ({row.reason})",
                    as_system_exit=as_system_exit,
                )


def enforce_run_object_policy(
    run_object: Mapping[str, Any] | None,
    *,
    production: bool,
    where: str = "launch",
    as_system_exit: bool = False,
) -> None:
    """Enforce POLICY_TABLE directly against a decoded/sealed RunObject.

    Replaces the dead ``scale_profile.refuse_if_production`` and scattered checks in
    ``production_launch.py`` and service entrypoints.
    """
    if not isinstance(run_object, Mapping):
        if production:
            _emit_refusal(
                "REFUSED_MISSING_RUN_OBJECT",
                f"{where}: missing RunObject for production policy enforcement",
                as_system_exit=as_system_exit,
            )
        return

    # Always-forbidden keys (even if production=False)
    for field in ("failpoints", "rendezvous_enabled"):
        if run_object.get(field) is True:
            row = classify_key(f"run.{field}")
            _emit_refusal(
                "REFUSED_FORBIDDEN_KEY",
                f"{where}: run.{field}=True is forbidden ({row.reason})",
                as_system_exit=as_system_exit,
            )

    _refuse_forbidden_aggregation_mode(run_object.get("update_guards"), where=where, as_system_exit=as_system_exit)

    if not production:
        return

    _run_model = run_object.get("model")
    if isinstance(_run_model, Mapping):
        _refuse_join_transport_in_production(_run_model.get("join_transport"), where=where, as_system_exit=as_system_exit)

    # 1. Every present top-level key must be classified in POLICY_TABLE and not PROOF_ONLY / FORBIDDEN
    if run_object.get("scale_profile") is not None:
        row = classify_key("run.scale_profile")
        _emit_refusal(
            "REFUSED_PROOF_RUN_PROFILE",
            f"{where}: run.scale_profile is proof-only and cannot be used in production ({row.reason})",
            as_system_exit=as_system_exit,
        )
    for key in sorted(run_object):
        row = classify_key(f"run.{key}")
        val = run_object.get(key)
        if row.policy_class == PolicyClass.FORBIDDEN:
            if row.boolean_off_only:
                if val is not False:
                    _emit_refusal(
                        "REFUSED_FORBIDDEN_KEY",
                        f"{where}: run.{key}={val!r} is forbidden ({row.reason})",
                        as_system_exit=as_system_exit,
                    )
            elif val is not None:
                _emit_refusal(
                    "REFUSED_FORBIDDEN_KEY",
                    f"{where}: run.{key} is forbidden ({row.reason})",
                    as_system_exit=as_system_exit,
                )
        elif row.policy_class == PolicyClass.PROOF_ONLY and val is not None:
            code = "REFUSED_PROOF_RUN_PROFILE" if key == "scale_profile" else "REFUSED_PROOF_ONLY_KEY"
            _emit_refusal(
                code,
                f"{where}: run.{key} is proof-only and cannot be used in production ({row.reason})",
                as_system_exit=as_system_exit,
            )

    # 2. Every REQUIRED top-level key must be present (and enabled where applicable)
    for row_key, row in POLICY_TABLE.items():
        if not row_key.startswith("run.") or row.policy_class != PolicyClass.REQUIRED:
            continue
        field = row_key.split(".", 1)[1]
        if field not in run_object or run_object[field] is None:
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_KEY",
                f"{where}: run.{field} is REQUIRED in production ({row.reason})",
                as_system_exit=as_system_exit,
            )

    # Semantic checks on REQUIRED production blocks
    if run_object.get("production_launch") is not True:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: run.production_launch must be True on a production RunObject",
            as_system_exit=as_system_exit,
        )
    _enforce_open_admission_production(
        run_object.get("open_admission"),
        run_object.get("validator_quorum"),
        where=where,
        as_system_exit=as_system_exit,
        require_validator_quorum=True,
    )
    _enforce_no_presealed_identities(run_object, where=where, as_system_exit=as_system_exit)
    _enforce_transport_security_production(
        run_object.get("transport_security"),
        where=where,
        as_system_exit=as_system_exit,
    )
    _enforce_update_guards_production(
        run_object.get("update_guards"),
        where=where,
        as_system_exit=as_system_exit,
    )
    _enforce_guard_physical_lr_covers_schedule(run_object, where=where, as_system_exit=as_system_exit)
    _enforce_guard_calibration_of_run_object(run_object, where=where, as_system_exit=as_system_exit)
    _enforce_relay_tier_policy_production(
        run_object.get("relay_tier_policy"),
        where=where,
        as_system_exit=as_system_exit,
    )
    _enforce_ownership_epochs_production(
        run_object.get("ownership_epochs"),
        where=where,
        as_system_exit=as_system_exit,
    )
    _enforce_learner_tier_production(
        run_object.get("learner_tier"),
        where=where,
        as_system_exit=as_system_exit,
    )
    if run_object.get("data_source") != S.DATA_SOURCE_CANON_SERVER:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: run.data_source must be 'canon_server' in production",
            as_system_exit=as_system_exit,
        )
    if run_object.get("trunk_authority") != S.TRUNK_AUTHORITY_LEGACY_HOME:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: run.trunk_authority must be 'legacy_home' in production",
            as_system_exit=as_system_exit,
        )

    # 3. canon_corpus sub-keys
    cc = run_object.get("canon_corpus")
    if not isinstance(cc, Mapping):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: run.canon_corpus is REQUIRED in production",
            as_system_exit=as_system_exit,
        )
    for ck in sorted(cc):
        classify_key(f"canon_corpus.{ck}")
    for req_ck in _CANON_REQUIRED_KEYS:
        if req_ck not in cc or cc[req_ck] is None:
            _emit_refusal(
                "REFUSED_MISSING_REQUIRED_KEY",
                f"{where}: canon_corpus.{req_ck} is REQUIRED in production",
                as_system_exit=as_system_exit,
            )
    urls = cc.get("block_server_urls")
    if not isinstance(urls, (list, tuple)) or not urls or any(not str(u).startswith("https://") for u in urls):
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: canon_corpus.block_server_urls must be non-empty https:// URLs in production",
            as_system_exit=as_system_exit,
        )
    cqt = cc.get("corrupt_quarantine_threshold")
    if isinstance(cqt, bool) or not isinstance(cqt, int) or int(cqt) < 2:
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: canon_corpus.corrupt_quarantine_threshold must be >= 2 in production (got {cqt!r})",
            as_system_exit=as_system_exit,
        )

    _check_grant_runtime_production(cc.get("grant_runtime"), where=where, as_system_exit=as_system_exit)
    _check_limits_production(run_object.get("limits"), where=where, as_system_exit=as_system_exit)

    # 4. legacy_trunk_home sub-keys and learner-peer check
    lth = run_object.get("legacy_trunk_home")
    if not isinstance(lth, Mapping):
        _emit_refusal(
            "REFUSED_MISSING_REQUIRED_KEY",
            f"{where}: run.legacy_trunk_home is REQUIRED in production",
            as_system_exit=as_system_exit,
        )
    _check_template_learner_peers(lth, production=True, as_system_exit=as_system_exit)
    _check_lth_mapping(
        lth,
        production=True,
        require_complete=True,
        as_system_exit=as_system_exit,
    )
    # design ruling 1: signed terms before outsiders
    _require_signed_terms_above_the_cap(run_object, lth, where=where, as_system_exit=as_system_exit)


def mark_proof_run(run_object: dict[str, Any]) -> dict[str, Any]:
    """Stamp the signed ``proof_run: True`` marker onto a non-production RunObject/spec dict.

    A production RunObject (``production_launch=True``) can NEVER carry ``proof_run=True``.
    Used by every in-tree non-production builder (simulator, kits, test fixtures, proof drivers).
    """
    if not isinstance(run_object, dict):
        raise ProductionPolicyError("REFUSED_POLICY", "mark_proof_run requires a mutable dict")
    if run_object.get("production_launch") is True:
        raise ProductionPolicyError(
            "REFUSED_PROOF_MARKER_ON_PRODUCTION",
            "cannot stamp proof_run=True onto a production RunObject (production_launch=True)",
        )
    run_object["proof_run"] = True
    return run_object


def _active_proof_only_keys(run_object: Mapping[str, Any]) -> list[str]:
    found: list[str] = []
    _model = run_object.get("model")
    if (isinstance(_model, Mapping) and _model.get("join_transport") is not None and _model.get("join_transport") != ""
            and POLICY_TABLE["template.join_transport"].policy_class == PolicyClass.PROOF_ONLY):
        found.append("model.join_transport")
    for key in sorted(run_object):
        row = POLICY_TABLE.get(f"run.{key}")
        if row is not None and row.policy_class == PolicyClass.PROOF_ONLY and run_object.get(key) is not None:
            found.append(f"run.{key}")
    rtp = run_object.get("relay_tier_policy")
    if isinstance(rtp, Mapping):
        for key in sorted(rtp):
            row = POLICY_TABLE.get(f"relay_tier_policy.{key}")
            val = rtp.get(key)
            if row is not None and row.policy_class == PolicyClass.PROOF_ONLY and (bool(val) if isinstance(val, bool) else val is not None):
                found.append(f"relay_tier_policy.{key}")
        if isinstance(rtp.get(_WA.KEY), Mapping):
            found.extend(f"wide_area.{f}" for f in _WIDE_AREA_PROOF_ONLY_KEYS if rtp[_WA.KEY].get(f) is not None)
    vq = run_object.get("validator_quorum")
    if isinstance(vq, Mapping):
        for key in sorted(vq):
            row = POLICY_TABLE.get(f"validator_quorum.{key}")
            if row is not None and row.policy_class == PolicyClass.PROOF_ONLY and vq.get(key) is not None:
                found.append(f"validator_quorum.{key}")
    lth = run_object.get("legacy_trunk_home")
    if isinstance(lth, Mapping):
        for key in sorted(lth):
            row = POLICY_TABLE.get(f"legacy_trunk_home.{key}")
            val = lth.get(key)
            if row is not None and row.policy_class == PolicyClass.PROOF_ONLY and (bool(val) if isinstance(val, bool) else val is not None):
                found.append(f"legacy_trunk_home.{key}")
    return found


def has_signed_proof_run_marker(run_object: Mapping[str, Any] | None) -> bool:
    """Return True iff ``run_object`` carries a signed proof-run marker (and NOT ``production_launch=True``)."""
    if not isinstance(run_object, Mapping) or run_object.get("production_launch") is True:
        return False
    if run_object.get("proof_run") is True:
        return True
    sp = run_object.get("scale_profile")
    return isinstance(sp, Mapping) and sp.get("proof_run") is True


def genesis_run_mode(cluster_genesis: Mapping[str, Any] | None) -> str | None:
    """Return the offline-root-sealed run mode ('production' or 'proof') from ClusterGenesis v3, or None for v1/v2."""
    if not isinstance(cluster_genesis, Mapping):
        return None
    ver = cluster_genesis.get("v")
    if ver != 3:
        return None
    mode = cluster_genesis.get("run_mode")
    nonce = cluster_genesis.get("genesis_nonce")
    run_id = cluster_genesis.get("run_id")
    lineage_id = cluster_genesis.get("lineage_id")
    rgid = cluster_genesis.get("run_genesis_id")
    if mode not in S.GENESIS_RUN_MODES:
        raise ProductionPolicyError(
            "REFUSED_UNTRUSTED_GENESIS",
            f"cluster-genesis v3 has invalid run_mode={mode!r}",
        )
    try:
        expected = S.compute_bound_run_genesis_id(
            run_mode=str(mode),
            genesis_nonce=str(nonce),
            run_id=str(run_id),
            lineage_id=str(lineage_id),
        )
    except Exception as exc:
        raise ProductionPolicyError(
            "REFUSED_UNTRUSTED_GENESIS",
            f"cluster-genesis v3 binding fields invalid: {exc}",
        ) from None
    if str(rgid) != expected:
        raise ProductionPolicyError(
            "REFUSED_UNTRUSTED_GENESIS",
            f"cluster-genesis v3 run_genesis_id {rgid!r} does not match run_mode={mode!r} binding",
        )
    return str(mode)


def enforce_genesis_run_mode_binding(
    cluster_genesis: Mapping[str, Any] | None,
    run_object: Mapping[str, Any],
    *,
    where: str = "genesis",
    as_system_exit: bool = False,
) -> str | None:
    """Enforce that ``run_object`` agrees with the offline-root-sealed genesis run mode.

    When ``cluster_genesis`` is v3 (bound into ``run_genesis_id`` under the offline root):
    - ``run_mode == 'production'``: refuses any RunObject lacking ``production_launch=True``,
      carrying ``proof_run=True``, or failing full production POLICY_TABLE enforcement.
      An online control-service key holder cannot swap a production object for a proof object.
    - ``run_mode == 'proof'``: refuses any RunObject claiming ``production_launch=True``.
    """
    if not isinstance(cluster_genesis, Mapping):
        return None
    try:
        mode = genesis_run_mode(cluster_genesis)
    except ProductionPolicyError as exc:
        _emit_refusal(exc.code, f"{where}: {exc}", as_system_exit=as_system_exit)
    if (
        isinstance(run_object, Mapping)
        and cluster_genesis.get("run_genesis_id") is not None
        and run_object.get("run_genesis_id") is not None
        and (
            str(run_object.get("run_genesis_id")) != str(cluster_genesis.get("run_genesis_id"))
            or str(run_object.get("run_id")) != str(cluster_genesis.get("run_id"))
        )
    ):
        _emit_refusal(
            "REFUSED_BINDING",
            f"{where}: RunObject run_genesis_id/run_id disagrees with authenticated ClusterGenesis",
            as_system_exit=as_system_exit,
        )
    if mode == "production":
        if run_object.get("production_launch") is not True or run_object.get("proof_run") is True:
            _emit_refusal(
                "REFUSED_GENESIS_MODE_MISMATCH",
                f"{where}: pinned genesis (v=3, run_genesis_id={cluster_genesis.get('run_genesis_id')}) "
                "is sealed for production under offline root; refusing non-production or proof-marked RunObject",
                as_system_exit=as_system_exit,
            )
        enforce_run_object_policy(
            run_object,
            production=True,
            where=where,
            as_system_exit=as_system_exit,
        )
    elif mode == "proof":
        if run_object.get("production_launch") is True:
            _emit_refusal(
                "REFUSED_GENESIS_MODE_MISMATCH",
                f"{where}: pinned genesis (v=3, run_genesis_id={cluster_genesis.get('run_genesis_id')}) "
                "is sealed for proof under offline root; refusing production_launch=True RunObject",
                as_system_exit=as_system_exit,
            )
    return mode


def enforce_trusted_process_run_object_policy(
    run_object: Mapping[str, Any],
    *,
    cluster_genesis: Mapping[str, Any] | None = None,
    require_production: bool = False,
    allow_legacy_unmarked: bool = False,
    where: str = "startup",
    as_system_exit: bool = False,
) -> None:
    """Apply POLICY_TABLE to a verified RunObject at trusted-process start.

    Independent of which tool built the RunObject:
    - FORBIDDEN keys are always refused.
    - When a root-verified ``cluster_genesis`` (v=3) is supplied, production vs proof mode is
      learned directly from the pinned genesis (bound into ``run_genesis_id`` under the offline root),
      overriding any missing ``--production`` flag or environment variable.
    - ``allow_legacy_unmarked`` is ALWAYS refused together with ``require_production=True``,
      a ``production`` genesis, or any RunObject carrying ``production_launch=True``.
    - When genesis is ``production`` OR ``require_production`` is True OR ``run_object`` carries
      ``production_launch=True``, full production policy is enforced (including requiring
      ``production_launch=True`` and refusing ``proof_run=True``).
    - Otherwise, PROOF-ONLY keys are refused UNLESS either:
      (a) the signed RunObject carries an explicit proof-run marker (``proof_run=True`` or
          ``scale_profile.proof_run=True``), OR
      (b) the explicit operator switch ``allow_legacy_unmarked=True`` was passed (logged
          loudly to stderr and logger on every start).
    """
    if not isinstance(run_object, Mapping):
        _emit_refusal(
            "REFUSED_POLICY",
            f"{where}: run object must be a mapping",
            as_system_exit=as_system_exit,
        )
    genesis_mode = enforce_genesis_run_mode_binding(
        cluster_genesis,
        run_object,
        where=where,
        as_system_exit=as_system_exit,
    )
    if genesis_mode == "production":
        if allow_legacy_unmarked:
            _emit_refusal(
                "REFUSED_CONFLICTING_FLAGS",
                f"{where}: --allow-legacy-unmarked-run-object cannot be combined with a production genesis",
                as_system_exit=as_system_exit,
            )
        require_production = True
    elif genesis_mode == "proof" and require_production:
        _emit_refusal(
            "REFUSED_GENESIS_MODE_MISMATCH",
            f"{where}: --production requested but pinned genesis is sealed for proof",
            as_system_exit=as_system_exit,
        )
    if allow_legacy_unmarked and (require_production or run_object.get("production_launch") is True):
        _emit_refusal(
            "REFUSED_CONFLICTING_FLAGS",
            f"{where}: --allow-legacy-unmarked-run-object cannot be combined with --production "
            "or a production_launch=True RunObject",
            as_system_exit=as_system_exit,
        )
    if require_production or run_object.get("production_launch") is True:
        enforce_run_object_policy(
            run_object,
            production=True,
            where=where,
            as_system_exit=as_system_exit,
        )
        return
    enforce_run_object_policy(
        run_object,
        production=False,
        where=where,
        as_system_exit=as_system_exit,
    )
    if not has_signed_proof_run_marker(run_object):
        if allow_legacy_unmarked:
            po_keys = _active_proof_only_keys(run_object)
            run_id = str(run_object.get("run_id", "") or "<unknown>")
            msg = (
                f"LEGACY_UNMARKED_RUN_OBJECT_ACCEPTED: {where}: starting from an older unmarked "
                f"RunObject (run_id={run_id}) via explicit operator switch "
                f"--allow-legacy-unmarked-run-object (proof_only_keys={po_keys})"
            )
            _LOG.warning("%s", msg)
            print(msg, file=sys.stderr, flush=True)
            return
        enforce_no_proof_only_keys(
            run_object,
            where=where,
            as_system_exit=as_system_exit,
        )


def _read_key32_bytes(path: Path) -> bytes | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) == 32:
        return raw
    try:
        txt = raw.decode("ascii").strip()
        if len(txt) == 64:
            return bytes.fromhex(txt)
    except (UnicodeDecodeError, ValueError):
        pass
    return None


def _control_pubkey_from_root_and_cert(root_pubkey: bytes, run_dir: Path) -> bytes:
    """Verify ``control-service-cert.cbor`` under ``run_dir`` against ``root_pubkey`` and return the 32B subject key."""
    from mesh.control import genesis as _G
    from mesh.wire import envelope as _env

    cert_path = run_dir / "control-service-cert.cbor"
    if not cert_path.is_file():
        raise ValueError(f"missing control-service-cert.cbor under {run_dir}")
    verified = _env.verify("control-service-cert", cert_path.read_bytes(), root_pubkey)
    cert = _G.CONTROL_SERVICE_CERT.decode(verified.body_bytes)
    sub = bytes(cert["subject_pubkey"])
    if len(sub) != 32:
        raise ValueError("control-service-cert subject_pubkey must be 32 bytes")
    return sub


def _is_inside_dir(path: Path, directory: Path) -> bool:
    """Return True if resolved ``path`` equals or lies within resolved ``directory``."""
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def peek_cluster_genesis_version(run_dir: Path | str) -> int | None:
    """Inspect unverified ``cluster-genesis.cbor`` version in ``run_dir`` solely to detect v3+ genesis.

    Returns ``None`` if no ``cluster-genesis.cbor`` exists, an integer ``v`` if readable,
    or ``-1`` if the file exists but cannot be parsed (fail-closed).
    """
    from mesh.wire import cbor as _cbor, envelope as _env

    cg_path = Path(run_dir).resolve() / "cluster-genesis.cbor"
    if not cg_path.is_file():
        return None
    try:
        opened = _env.open_envelope(cg_path.read_bytes())
        body = opened.get("_body")
        if not isinstance(body, Mapping):
            body = _cbor.decode(opened["body"])
        if isinstance(body, Mapping) and isinstance(body.get("v"), int):
            return int(body["v"])
    except Exception:
        return -1
    return -1


def probe_pxp2p_capabilities(binary: Path | str, *, timeout_s: float = 5.0) -> dict[str, Any] | None:
    """Ask ``pxp2p`` for its JSON capabilities via ``--parallax-role participant --print-capabilities``.

    Passing ``--parallax-role participant`` guarantees a pre-capability binary exits immediately
    with an unknown-argument error instead of starting the legacy daemon loop.
    Returns the parsed JSON dict on exit 0, or ``None`` if the binary does not support the flag.
    """
    import json as _json
    import subprocess as _subprocess

    bin_path = Path(binary)
    if not bin_path.is_file():
        return None
    try:
        res = _subprocess.run(
            [str(bin_path), "--parallax-role", "participant", "--print-capabilities"],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
        )
    except Exception:
        return None
    if res.returncode != 0:
        return None
    raw = (res.stdout or "").strip()
    if not raw:
        return None
    try:
        doc = _json.loads(raw.splitlines()[-1])
    except Exception:
        return None
    return doc if isinstance(doc, dict) else None


def check_pxp2p_genesis_compatibility(
    binary: Path | str,
    *,
    required_genesis_version: int | None = None,
    trust_or_run_dir: Path | str | None = None,
    timeout_s: float = 5.0,
) -> str | None:
    """Return a clear error message if ``binary`` cannot handle the run's ClusterGenesis version, else ``None``."""
    req_ver = required_genesis_version
    if req_ver is None and trust_or_run_dir is not None:
        req_ver = peek_cluster_genesis_version(trust_or_run_dir)
    if req_ver is None or req_ver < 3:
        return None
    caps = probe_pxp2p_capabilities(binary, timeout_s=timeout_s)
    supported: list[int] = []
    if isinstance(caps, dict) and isinstance(caps.get("genesis_versions"), list):
        supported = [int(v) for v in caps["genesis_versions"] if isinstance(v, int)]
    if int(req_ver) in supported:
        return None
    max_sup = max(supported) if supported else 2
    return (
        f"this pxp2p binary is too old for this run's genesis version {int(req_ver)} "
        f"(binary supports up to {max_sup}): update and rebuild pxp2p from the run's code ({binary})"
    )


NEWEST_CLUSTER_GENESIS_VERSION = 3


def refuse_pxp2p_too_old_for_run(binary: Path | str, *trust_or_run_dirs: Path | str | None, where: str = "") -> None:
    """For a driver that starts a sidecar itself (the simulator's synthetic learner, proof drivers).

    The first of ``trust_or_run_dirs`` that holds a ``cluster-genesis.cbor`` names the version the binary must
    read; when none does, the version this code writes is required (such a driver starts runs of its own tree
    only). A binary that is too old raises ``RuntimeError`` with ``REFUSED_BINARY_TOO_OLD`` and the same line
    the learner supervisor prints, before any process is started.
    """
    required: int | None = None
    for cand in trust_or_run_dirs:
        if cand is None or not str(cand):
            continue
        ver = peek_cluster_genesis_version(cand)
        if ver is not None:
            required = NEWEST_CLUSTER_GENESIS_VERSION if ver < 0 else ver
            break
    if required is None:
        required = NEWEST_CLUSTER_GENESIS_VERSION
    err = check_pxp2p_genesis_compatibility(binary, required_genesis_version=required)
    if err:
        raise RuntimeError(f"REFUSED_BINARY_TOO_OLD: {where + ': ' if where else ''}{err}")


def _work_dir_for_run_dir(run_dir: Path | str, work_dir: Path | str | None = None) -> Path:
    """Return the resolved work directory containing ``run_dir`` (or ``run_dir`` itself if standalone)."""
    if work_dir is not None and str(work_dir).strip():
        return Path(work_dir).resolve()
    rdir = Path(run_dir).resolve()
    parent = rdir.parent
    if rdir.name == "run" or any(
        (parent / marker).exists()
        for marker in (
            "prep_info.json",
            "cluster_info.json",
            "etcd_info.json",
            "trunk_home_config.json",
            "keys",
            "trust",
            "volumes",
        )
    ):
        return parent
    return rdir


def _normalize_root_sha256_pin(raw: str | None, *, label: str) -> str:
    pin = str(raw or "").strip().lower()
    if not pin:
        return ""
    if len(pin) != 64:
        raise ProductionPolicyError(
            "REFUSED_UNTRUSTED_ROOT_KEY_PIN",
            f"{label} must be 64 hex characters (SHA-256 of 32-byte root.pub, got {len(pin)})",
        )
    try:
        bytes.fromhex(pin)
    except ValueError:
        raise ProductionPolicyError(
            "REFUSED_UNTRUSTED_ROOT_KEY_PIN",
            f"{label} must be 64 hex characters (SHA-256 of 32-byte root.pub)",
        ) from None
    return pin


def resolve_pinned_root_pubkey(
    run_dir: Path | str,
    *,
    root_pubkey: bytes | None = None,
    root_pub_path: Path | str | None = None,
    trust_root_sha256: str | None = None,
    work_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    reject_work_dir_path: bool = True,
) -> bytes | None:
    """Resolve a pinned 32-byte root public key strictly from an operator-provisioned source OUTSIDE the work tree.

    Accepted operator-provisioned sources (in order):
      1. Explicit ``root_pubkey`` (32 bytes)
      2. ``MESH_ROOT_PUBKEY_HEX`` (64 hex chars)
      3. Explicit ``root_pub_path`` or ``MESH_ROOT_PUBKEY_PATH`` / ``MESH_ROOT_PUBKEY_FILE`` pointing to a file
         strictly outside ``run_dir`` and ``work_dir`` (optionally cross-checked against a SHA-256 pin)
      4. Explicit ``trust_root_sha256`` or ``MESH_TRUST_ROOT_SHA256`` / ``PARALLAX_TRUST_ROOT_SHA256`` (64-hex
         SHA-256 fingerprint pinning the 32-byte ``root.pub`` bytes, as learners use via ``--trust-root-sha256``)

    NEVER implicitly reads ``<work>/trust/root.pub`` or ``<work>/keys/root.pub`` without an external pin.
    Raises ``ProductionPolicyError('REFUSED_UNTRUSTED_ROOT_KEY_PATH', ...)`` if an explicit path
    resolves inside ``run_dir`` or ``work_dir`` or is unreadable.
    Raises ``ProductionPolicyError('REFUSED_UNTRUSTED_ROOT_KEY_PIN', ...)`` if a SHA-256 pin is malformed
    or does not match ``root.pub``.
    """
    eff_env = os.environ if env is None else env
    rdir = Path(run_dir).resolve()
    wdir = _work_dir_for_run_dir(rdir, work_dir=work_dir)

    pin_label = "trust_root_sha256"
    pin_raw = trust_root_sha256
    if not str(pin_raw or "").strip():
        for env_pk in ("MESH_TRUST_ROOT_SHA256", "PARALLAX_TRUST_ROOT_SHA256"):
            v = str(eff_env.get(env_pk, "") or "").strip()
            if v:
                pin_raw = v
                pin_label = env_pk
                break
    pin_sha = _normalize_root_sha256_pin(pin_raw, label=pin_label)

    def _check_pin(key_bytes: bytes, source_desc: str) -> bytes:
        if pin_sha and hashlib.sha256(key_bytes).hexdigest() != pin_sha:
            raise ProductionPolicyError(
                "REFUSED_UNTRUSTED_ROOT_KEY_PIN",
                f"{source_desc} does not match pinned {pin_label}={pin_sha}",
            )
        return key_bytes

    if root_pubkey is not None:
        b = bytes(root_pubkey)
        if len(b) != 32:
            raise ProductionPolicyError(
                "REFUSED_UNTRUSTED_ROOT_KEY_PATH",
                f"pinned root_pubkey must be 32 bytes (got {len(b)})",
            )
        return _check_pin(b, "root_pubkey")

    raw_root_hex = str(eff_env.get("MESH_ROOT_PUBKEY_HEX", "") or "").strip()
    if raw_root_hex:
        try:
            b = bytes.fromhex(raw_root_hex)
            if len(b) == 32:
                return _check_pin(b, "MESH_ROOT_PUBKEY_HEX")
        except ValueError:
            pass
        raise ProductionPolicyError(
            "REFUSED_UNTRUSTED_ROOT_KEY_PATH",
            "MESH_ROOT_PUBKEY_HEX must be 64 hex characters (32 bytes)",
        )

    explicit_path_label = "root_pub_path"
    explicit_path_val = str(root_pub_path or "").strip()
    if not explicit_path_val:
        for env_k in ("MESH_ROOT_PUBKEY_PATH", "MESH_ROOT_PUBKEY_FILE"):
            v = str(eff_env.get(env_k, "") or "").strip()
            if v:
                explicit_path_label = env_k
                explicit_path_val = v
                break

    if explicit_path_val:
        rp = Path(explicit_path_val).resolve()
        if _is_inside_dir(rp, rdir):
            raise ProductionPolicyError(
                "REFUSED_UNTRUSTED_ROOT_KEY_PATH",
                f"{explicit_path_label}={rp} must live outside run directory {rdir}",
            )
        if reject_work_dir_path and _is_inside_dir(rp, wdir):
            raise ProductionPolicyError(
                "REFUSED_UNTRUSTED_ROOT_KEY_PATH",
                f"{explicit_path_label}={rp} must live outside work directory {wdir} "
                "(provision root.pub outside the work tree, or pin MESH_ROOT_PUBKEY_HEX / --trust-root-sha256)",
            )
        b = _read_key32_bytes(rp)
        if b is None:
            raise ProductionPolicyError(
                "REFUSED_UNTRUSTED_ROOT_KEY_PATH",
                f"{explicit_path_label}={rp} is missing or invalid (expected 32 raw bytes or 64 hex)",
            )
        return _check_pin(b, f"{explicit_path_label}={rp}")

    if pin_sha:
        cands = [wdir / "trust" / "root.pub", wdir / "keys" / "root.pub", rdir / "root.pub"]
        for cand in cands:
            if cand.is_file():
                b = _read_key32_bytes(cand)
                if b is None:
                    raise ProductionPolicyError(
                        "REFUSED_UNTRUSTED_ROOT_KEY_PIN",
                        f"{cand} is unreadable or not a 32-byte key (pinned by {pin_label})",
                    )
                return _check_pin(b, str(cand))
        raise ProductionPolicyError(
            "REFUSED_MISSING_PINNED_ROOT_KEY",
            f"{pin_label} was set, but no root.pub file was found under {wdir}/trust, {wdir}/keys, or {rdir}",
        )

    return None


def _resolve_trusted_verify_keys(
    ro_path: Path,
    *,
    control_pubkey: bytes | None = None,
    root_pubkey: bytes | None = None,
    root_pub_path: Path | str | None = None,
    trust_root_sha256: str | None = None,
    work_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[bytes | None, bytes | None]:
    """Resolve pinned (control_pubkey, root_pubkey) without trusting keys inside run_dir or unpinned work_dir.

    Always resolves BOTH ``control_pubkey`` and ``root_pubkey`` independently so that whenever a
    pinned root public key is available, ``cluster-genesis.cbor`` is verified under the offline root.
    """
    eff_env = os.environ if env is None else env
    run_dir = ro_path.resolve().parent
    wdir = _work_dir_for_run_dir(run_dir, work_dir=work_dir)

    # 1. Resolve pinned root_pubkey independently (strictly from an out-of-work-tree pin)
    resolved_root = resolve_pinned_root_pubkey(
        run_dir,
        root_pubkey=root_pubkey,
        root_pub_path=root_pub_path,
        trust_root_sha256=trust_root_sha256,
        work_dir=wdir,
        env=eff_env,
        reject_work_dir_path=True,
    )

    # 2. Resolve pinned control_pubkey independently (never from inside run_dir)
    resolved_ctrl: bytes | None = bytes(control_pubkey) if control_pubkey is not None else None
    if resolved_ctrl is None:
        for env_k in ("MESH_CONTROL_SERVICE_PUBKEY_HEX", "MESH_TRUNK_CONTROL_PUBKEY_HEX"):
            raw_hex = str(eff_env.get(env_k, "") or "").strip()
            if raw_hex:
                try:
                    b = bytes.fromhex(raw_hex)
                    if len(b) == 32:
                        resolved_ctrl = b
                        break
                except ValueError:
                    pass
    if resolved_ctrl is None:
        for env_k in ("MESH_TRUNK_CONTROL_PUBKEY_PATH", "MESH_CONTROL_PUBKEY_FILE"):
            key_path = str(eff_env.get(env_k, "") or "").strip()
            if key_path:
                kp = Path(key_path).resolve()
                if not _is_inside_dir(kp, run_dir):
                    b = _read_key32_bytes(kp)
                    if b is not None:
                        resolved_ctrl = b
                        break
    if resolved_ctrl is None:
        for cand in (
            wdir / "keys" / "control_service.pub",
            wdir / "keys" / "control-service.pub",
        ):
            if cand.is_file() and not _is_inside_dir(cand, run_dir):
                b = _read_key32_bytes(cand)
                if b is not None:
                    resolved_ctrl = b
                    break
    if resolved_ctrl is None:
        for cand in (
            wdir / "keys" / "control-service.seed",
            wdir / "keys" / "control_service.seed",
        ):
            if cand.is_file() and not _is_inside_dir(cand, run_dir):
                seed_b = _read_key32_bytes(cand)
                if seed_b is not None:
                    from mesh.wire import envelope as _env
                    resolved_ctrl = _env.pubkey_of_seed(seed_b)
                    break
    return resolved_ctrl, resolved_root


def _verify_cluster_genesis_under_root(root_pubkey: bytes, run_dir: Path) -> dict[str, Any]:
    """Verify ``cluster-genesis.cbor`` under ``run_dir`` against pinned ``root_pubkey`` (fail-closed)."""
    from mesh.wire import envelope as _env

    cg_path = run_dir / "cluster-genesis.cbor"
    if not cg_path.is_file():
        raise ValueError(f"missing cluster-genesis.cbor under {run_dir}")
    verified = _env.verify("cluster-genesis", cg_path.read_bytes(), root_pubkey)
    cg = S.CLUSTER_GENESIS.decode(verified.body_bytes)
    if not isinstance(cg, dict):
        raise ValueError("cluster-genesis did not decode to a mapping")
    return cg


def verify_and_enforce_run_object_file(
    ro_path: Path | str,
    *,
    control_pubkey: bytes | None = None,
    root_pubkey: bytes | None = None,
    root_pub_path: Path | str | None = None,
    trust_root_sha256: str | None = None,
    work_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    require_production: bool = False,
    allow_legacy_unmarked: bool = False,
    where: str = "startup",
    as_system_exit: bool = False,
) -> dict[str, Any]:
    """Verify a signed ``run-object.cbor`` fail-closed against pinned root/genesis/control keys and apply POLICY_TABLE."""
    from mesh.wire import envelope as _env, ids as _ids

    p = Path(ro_path).resolve()
    if not p.is_file():
        _emit_refusal(
            "REFUSED_UNTRUSTED_RUN_OBJECT",
            f"{where}: run object file not found: {p}",
            as_system_exit=as_system_exit,
        )
    try:
        ctrl_pub, root_pub = _resolve_trusted_verify_keys(
            p,
            control_pubkey=control_pubkey,
            root_pubkey=root_pubkey,
            root_pub_path=root_pub_path,
            trust_root_sha256=trust_root_sha256,
            work_dir=work_dir,
            env=env,
        )
    except ProductionPolicyError as exc:
        _emit_refusal(exc.code, f"{where}: {exc}", as_system_exit=as_system_exit)

    cg_ver = peek_cluster_genesis_version(p.parent)
    if root_pub is None and cg_ver is not None and (cg_ver >= 3 or cg_ver < 0):
        _emit_refusal(
            "REFUSED_MISSING_PINNED_ROOT_KEY",
            f"{where}: run directory {p.parent} contains a version 3 (or invalid) cluster-genesis.cbor; "
            "refusing to start without an operator-provisioned root public key pin outside the work tree "
            "(pass --root-pub <path-outside-work-dir>, --trust-root-sha256 <64-hex>, "
            "MESH_ROOT_PUBKEY_HEX, MESH_ROOT_PUBKEY_PATH, or MESH_TRUST_ROOT_SHA256)",
            as_system_exit=as_system_exit,
        )

    cg: dict[str, Any] | None = None
    if root_pub is not None:
        try:
            cg = _verify_cluster_genesis_under_root(root_pub, p.parent)
        except Exception as exc:
            _emit_refusal(
                "REFUSED_UNTRUSTED_GENESIS",
                f"{where}: failed to verify cluster-genesis.cbor against pinned root for {p}: {exc}",
                as_system_exit=as_system_exit,
            )
        cert_path = p.parent / "control-service-cert.cbor"
        if cert_path.is_file():
            try:
                cert_raw = cert_path.read_bytes()
                cert_ctrl_pub = _control_pubkey_from_root_and_cert(root_pub, p.parent)
                if _ids.cid(cert_raw) != cg["control_service_cert_cid"]:
                    raise ValueError("control-service-cert CID does not match ClusterGenesis")
                if ctrl_pub is None:
                    ctrl_pub = cert_ctrl_pub
                elif ctrl_pub != cert_ctrl_pub:
                    raise ValueError("pinned control_pubkey disagrees with root-verified control-service-cert")
            except Exception as exc:
                _emit_refusal(
                    "REFUSED_UNTRUSTED_RUN_OBJECT",
                    f"{where}: failed to verify control-service-cert against pinned root/genesis for {p}: {exc}",
                    as_system_exit=as_system_exit,
                )
        elif ctrl_pub is None:
            _emit_refusal(
                "REFUSED_UNTRUSTED_RUN_OBJECT",
                f"{where}: missing control-service-cert.cbor under {p.parent}",
                as_system_exit=as_system_exit,
            )
    if ctrl_pub is None or len(ctrl_pub) != 32:
        _emit_refusal(
            "REFUSED_UNTRUSTED_RUN_OBJECT",
            f"{where}: no pinned control-service or root public key available to verify {p} "
            "(set MESH_CONTROL_SERVICE_PUBKEY_HEX, MESH_TRUNK_CONTROL_PUBKEY_PATH, MESH_ROOT_PUBKEY_HEX, "
            "or place keys/control_service.pub / trust/root.pub in the parent work directory)",
            as_system_exit=as_system_exit,
        )
    try:
        verified = _env.verify("run-object", p.read_bytes(), ctrl_pub)
        ro = S.RUN_OBJECTS.decode(verified.body_bytes)
    except Exception as exc:
        _emit_refusal(
            "REFUSED_UNTRUSTED_RUN_OBJECT",
            f"{where}: Ed25519 signature or schema verification failed for {p}: {exc}",
            as_system_exit=as_system_exit,
        )
    if not isinstance(ro, dict):
        _emit_refusal(
            "REFUSED_UNTRUSTED_RUN_OBJECT",
            f"{where}: verified run object did not decode to a mapping: {p}",
            as_system_exit=as_system_exit,
        )
    if root_pub is None and (
        require_production
        or ro.get("production_launch") is True
        or has_signed_proof_run_marker(ro)
    ):
        _emit_refusal(
            "REFUSED_MISSING_PINNED_ROOT_KEY",
            f"{where}: RunObject carries a production/proof marker (or --production was set) "
            f"without a pinned root public key outside {p.parent} to authenticate cluster-genesis.cbor "
            "(no fall-back to control key alone)",
            as_system_exit=as_system_exit,
        )
    enforce_trusted_process_run_object_policy(
        ro,
        cluster_genesis=cg,
        require_production=require_production,
        allow_legacy_unmarked=allow_legacy_unmarked,
        where=where,
        as_system_exit=as_system_exit,
    )
    enforce_production_env(
        ro,
        env if env is not None else os.environ,
        work_dir=_work_dir_for_run_dir(p.parent, work_dir),
        where=where,
        as_system_exit=as_system_exit,
    )
    # Every process that loads the run object through this function speaks TLS under its sealed
    # key exchange mode from here on (absent or off: nothing changes).
    from mesh.runtime.backbone import tls as _tls_mode
    _tls_mode.adopt_sealed_pq_kex(ro)
    return ro


# Variables that switch a defence off (security lane rows B6, B7, C7, G7, G9). On a PRODUCTION run a trusted
# process refuses to start with one of them set as described; proof runs and runs without the marker are
# untouched. name -> (predicate on the value, what it would switch off)
def _env_truthy(v: str) -> bool:
    return str(v).strip().lower() not in ("", "0", "false", "no", "off")


_PRODUCTION_REFUSED_ENV: tuple[tuple[str, Any, str], ...] = (
    ("MESH_TRUNK_HOME_VERIFY_CSRC", lambda v: str(v).strip() not in ("", "1"), "the relay's check of offer frames (H11)"),
    ("MESH_EVL_OPEN_ADMISSION_IDENTITY_FALLBACK", _env_truthy, "the admitted-identity check of the expert lane (C1)"),
    ("MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND", lambda v: str(v).strip() == "0", "the per-learner slot cap (H1)"),
    ("MESH_TRUNK_HOME_MAX_BYTES_PER_LEARNER_ROUND", lambda v: str(v).strip() == "0", "the per-learner byte cap (H1)"),
    ("MESH_TRUNK_HOME_MAX_PENDING_ENVELOPES", lambda v: str(v).strip() == "0", "the relay's pending envelope cap (B4)"),
    ("MESH_TRUNK_HOME_MAX_PENDING_BYTES", lambda v: str(v).strip() == "0", "the relay's pending byte cap (B4)"),
    ("MESH_SCALE_LIGHT_HEADS", _env_truthy, "full signed heads (a proof-only scale switch)"),
    ("MESH_SCALE_DIRECT_OPEN_JOIN", _env_truthy, "the admission path (a proof-only scale switch)"),
    ("MESH_TRUNK_AUTH_REQUIRED", lambda v: str(v).strip() == "0", "trunk signatures (H4, F1)"),
    ("MESH_RAP_ENABLED", _env_truthy, "nothing: it switches a relay-side plane ON that no sealed key covers (C7)"),
    ("MESH_ADMISSION_STUB", _env_truthy, "validator-signed admission (G7)"),
)


def production_env_refusals(env: Mapping[str, str] | None, *, work_dir: Path | str | None = None) -> list[str]:
    """What a production run's trusted process must not find in its environment, as readable lines."""
    out: list[str] = []
    env = env if env is not None else {}
    for name, bad, what in _PRODUCTION_REFUSED_ENV:
        if name in env and bad(env[name]):
            out.append(f"{name}={str(env[name])[:40]!r} switches off {what}")
    auth_file = str(env.get("MESH_TRUNK_AUTH_FILE", "") or "").strip()
    if auth_file and work_dir is not None:
        try:
            inside = _is_inside_dir(Path(auth_file).resolve(), Path(work_dir).resolve())
        except OSError:
            inside = False
        if not inside:
            out.append(f"MESH_TRUNK_AUTH_FILE={auth_file[:120]!r} points outside the run's work directory "
                       "(the file can replace the registered home keys: B7, G9)")
    return out


def enforce_production_env(run_object: Mapping[str, Any] | None, env: Mapping[str, str] | None, *,
                           work_dir: Path | str | None = None, where: str = "startup",
                           as_system_exit: bool = False) -> None:
    if not isinstance(run_object, Mapping) or run_object.get("production_launch") is not True:
        return
    bad = production_env_refusals(env, work_dir=work_dir)
    if bad:
        _emit_refusal(
            "REFUSED_FORBIDDEN_ENV",
            f"{where}: a production run's trusted process may not start with: " + "; ".join(bad),
            as_system_exit=as_system_exit,
        )


def enforce_admission_open_file_limit(run_object: Mapping[str, Any] | None, *, where: str = "admission",
                                      as_system_exit: bool = True) -> int | None:
    """Security lane row G6: on a PRODUCTION run the admission coordinator and every validator signer need at
    least ADMISSION_MIN_OPEN_FILES descriptors. The soft limit is raised as far as the hard limit allows; a
    process that still has fewer refuses to start (with fewer the service shrinks its connection table without
    failing, and a flood of unsigned requests then crowds out signed revocations). Returns the soft limit."""
    if not isinstance(run_object, Mapping) or run_object.get("production_launch") is not True:
        return None
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    unlimited = resource.RLIM_INFINITY
    if soft != unlimited and soft < ADMISSION_MIN_OPEN_FILES:
        target = ADMISSION_MIN_OPEN_FILES if hard == unlimited else min(ADMISSION_MIN_OPEN_FILES, hard)
        if target > soft:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            except (ValueError, OSError):
                pass
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != unlimited and soft < ADMISSION_MIN_OPEN_FILES:
        _emit_refusal(
            "REFUSED_LOW_NOFILE",
            f"{where}: open file limit {soft} (hard {hard}) is below {ADMISSION_MIN_OPEN_FILES}, required for the "
            "admission services of a production run (set LimitNOFILE in the service unit, or `ulimit -n`)",
            as_system_exit=as_system_exit,
        )
    return int(soft) if soft != unlimited else -1


def refuse_testing_switch_in_production(run_object: Mapping[str, Any] | None, testing: bool, *,
                                        where: str = "relay-validator", as_system_exit: bool = True) -> None:
    """Security lane row G7: the validator service's --testing switch is refused on a production run."""
    if testing and isinstance(run_object, Mapping) and run_object.get("production_launch") is True:
        _emit_refusal(
            "REFUSED_FORBIDDEN_FLAG",
            f"{where}: --testing is refused on a production run",
            as_system_exit=as_system_exit,
        )


def enforce_command_flags(
    cmd: str,
    args: Any,
    run_object: Mapping[str, Any] | None = None,
    *,
    prefix: str = "flag",
    production: bool | None = None,
    allow_legacy_unmarked: bool = False,
    as_system_exit: bool = True,
) -> None:
    """Enforce POLICY_TABLE FORBIDDEN and PROOF-ONLY flag rows for any CLI subcommand.

    - FORBIDDEN flags are always refused.
    - PROOF-ONLY flags are refused whenever ``production`` is True, OR ``run_object`` has
      ``production_launch=True``, OR ``run_object`` is present and lacks a signed proof-run marker
      (except ``allow_legacy_unmarked_run_object`` itself, which is accepted on unmarked legacy
      non-production RunObjects when ``production`` is not True and ``production_launch`` is not True).
    """
    is_explicit_prod = (
        production is True
        or (run_object is not None and run_object.get("production_launch") is True)
    )
    is_prod_or_non_proof = False
    if production is True:
        is_prod_or_non_proof = True
    elif production is False:
        is_prod_or_non_proof = False
    elif run_object is not None:
        is_prod_or_non_proof = (
            run_object.get("production_launch") is True
            or not has_signed_proof_run_marker(run_object)
        )

    row_prefix = f"{prefix}.{cmd}."
    for row_key, row in POLICY_TABLE.items():
        if not row_key.startswith(row_prefix):
            continue
        dest = row_key[len(row_prefix):]
        is_set = _flag_is_set(args, dest)
        if not is_set:
            continue
        if row.policy_class == PolicyClass.FORBIDDEN:
            _emit_refusal(
                "REFUSED_FORBIDDEN_FLAG",
                f"{cmd}: --{dest.replace('_', '-')} is forbidden ({row.reason})",
                as_system_exit=as_system_exit,
            )
        elif row.policy_class == PolicyClass.PROOF_ONLY:
            if dest == "allow_legacy_unmarked_run_object":
                if is_explicit_prod:
                    _emit_refusal(
                        "REFUSED_CONFLICTING_FLAGS",
                        f"{cmd}: --allow-legacy-unmarked-run-object cannot be combined with --production "
                        "or a production RunObject",
                        as_system_exit=as_system_exit,
                    )
                continue
            if is_prod_or_non_proof and not (allow_legacy_unmarked and not is_explicit_prod):
                _emit_refusal(
                    "REFUSED_PROOF_ONLY_FLAG",
                    f"{cmd}: --{dest.replace('_', '-')} is PROOF-ONLY and refused on non-proof/production runs ({row.reason})",
                    as_system_exit=as_system_exit,
                )
