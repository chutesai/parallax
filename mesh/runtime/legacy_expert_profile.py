"""Signed expert-lane profile derived from the prior launch contract (P1-4).

Every setting carried here is traced to its exact source in
``ops/a1/contracts/lambda_env_contract.json`` (and ``ops/a0/PHASE_C_RUNBOOK.md``).
Intra-box 8-rank NCCL/SHM settings and 32-box token-scale cadence constants
that do not apply to single-rank-per-Spark native learners are omitted here
and documented in ``evidence/s17/expert_settings_audit.md``.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mesh.wire.status import DynError, DynStatus as D

PROFILE_NAME = "prior-run-expert-v1"

# Scale-1k expert profile keys that MUST be read strictly from the sealed
# RunObject / SealedExpertLanePolicy and NEVER copied into or read from
# process environment variables (eliminates cross-rung env leakage).
SEALED_ONLY_EXPERT_PROFILE_KEYS: frozenset[str] = frozenset({
    "MESH_FEDERATED_RELORA_FACTOR_WIRE_FORMAT",
    "MESH_FEDERATED_RELORA_FACTOR_WIRE_SEMANTICS",
    "MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE",
    "MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_MODE",
    "MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_FLEET_SIZE",
    "MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT",
    "MESH_FEDERATED_RELORA_OWNER_MAX_CONTRIBUTORS",
    "MESH_FEDERATED_RELORA_REANCHOR_LAG",
    "MESH_FEDERATED_RELORA_STALE_LAG_ALPHA",
    "MESH_FEDERATED_RELORA_OPEN_FLEET_SPARSE_FOLD",
    "MESH_EVL_ROUTED_SYNC",
    "MESH_EVL_ROUTED_TOP_FRACTION",
    "MESH_EVL_MAX_STALENESS_VERSIONS",
    "MESH_EVL_MAX_STALENESS_SECONDS",
    "MESH_EVL_DOWNLOAD_BYTES_PER_HOUR",
    "MESH_EVL_PREFER_CONSOLIDATED_DELTA",
    "MESH_EVL_FRAME_CACHE_BYTES",
    "MESH_EVL_BOUNDED_SLOTS",
    "MESH_EVL_SLOT_TENSOR_BUDGET_BYTES",
    "MESH_EVL_DEFER_EVIDENCE_ACK",
    "MESH_EVL_MIGRATE_EVIDENCE_ON_TAKEOVER",
    "MESH_EVL_POLL_AUTH",
    "MESH_EVL_OWNER_HOSTING",
    "MESH_EVL_OWNER_HOST_SLOTS",
    "MESH_EVL_OWNER_HOST_LEASE_S",
    "MESH_EVL_CENSUS",
    "MESH_EVL_CENSUS_EPOCH_S",
    "MESH_EVL_CENSUS_OVERSAMPLE",
    "MESH_EVL_CENSUS_REDRAW_EPOCHS",
})

OWNER_HOSTING_TRUSTED_HOSTS = "trusted_hosts"


@dataclass(frozen=True)
class SealedExpertLanePolicy:
    """Typed, immutable expert-lane policy resolved strictly from a sealed RunObject.

    Every scale-1k knob defaults to inert/off so default runs are unchanged.
    No field is ever populated from ``os.environ``.
    """

    profile: str = PROFILE_NAME
    evidence_codec: str = "bf16"
    evidence_semantics: str = "delta"
    evidence_error_feedback: bool = False
    sample_k: int = 0
    sample_mode: str = "hash_prob"
    sample_fleet_size: int | None = None
    owner_verify_cohort: bool = True
    owner_max_contributors: int = 0
    reanchor_lag: int = 2
    stale_lag_alpha: float = 0.0
    open_fleet_sparse_fold: bool = False
    routed_sync: bool = False
    routed_top_fraction: float = 0.25
    max_staleness_versions: int = 0
    max_staleness_seconds: float = 0.0
    download_bytes_per_hour: int = 0
    prefer_consolidated_delta: bool = False
    frame_cache_bytes: int | None = None
    bounded_slots: bool = False
    slot_tensor_budget_bytes: int | None = None
    defer_evidence_ack: bool = False
    migrate_evidence_on_takeover: bool = False
    # Mailbox Poll requires a statement signed by the mailbox owner.
    poll_auth: bool = False
    # "" (off) or "trusted_hosts": expert owner slots are held by operator-run
    # hosts named in a validator-signed owner host map
    # (mesh/runtime/expert_owner_hosts.py).  ``owner_host_slots`` is the number
    # of owner slots; expert e of any layer belongs to slot e % owner_host_slots.
    owner_hosting: str = ""
    owner_host_slots: int = 0
    owner_host_lease_s: float = 15.0
    # The evidence cohort is drawn from the validators' signed census of live learners
    # (mesh/runtime/expert_census.py) instead of a sealed fleet size.  Off unless sealed.
    census: bool = False
    census_epoch_s: int = 30
    census_oversample_milli: int = 2000
    census_redraw_epochs: int = 2


DEFAULT_EXPERT_LANE_POLICY = SealedExpertLanePolicy()

# Each entry: (env_key, value, source_file_line)
APPLICABLE_EXPERT_ENV_ITEMS: tuple[tuple[str, str, str], ...] = (
    # Core robust merge, weighting, scaling, and optimizer settings
    ("MESH_FEDERATED_RELORA_ROBUST_MERGE", "norm_clip", "ops/a1/contracts/lambda_env_contract.json:113"),
    ("MESH_FEDERATED_RELORA_ROBUST_MERGE_MULTIPLIER", "3", "ops/a1/contracts/lambda_env_contract.json:114"),
    ("MESH_FEDERATED_RELORA_ROBUST_MERGE_MIN_CLIENTS", "4", "ops/a1/contracts/lambda_env_contract.json:115"),
    ("MESH_FEDERATED_RELORA_ADAPTER_LR_RATIO", "1.0", "ops/a1/contracts/lambda_env_contract.json:116"),
    ("MESH_FEDERATED_RELORA_ADAPTER_SCALING", "rslora", "ops/a1/contracts/lambda_env_contract.json:117"),
    ("MESH_FEDERATED_RELORA_FLEET_CORRECTION_SCALE", "3.0", "ops/a1/contracts/lambda_env_contract.json:118"),
    ("MESH_FEDERATED_RELORA_MERGE_WEIGHTING", "sqrt_assignment", "ops/a1/contracts/lambda_env_contract.json:119"),
    ("MESH_FEDERATED_RELORA_ADAPTER_RESEED", "zero_b", "ops/a1/contracts/lambda_env_contract.json:121"),
    ("MESH_FEDERATED_RELORA_ADAPTER_GRAD_CORRECTION", "lorapro", "ops/a1/contracts/lambda_env_contract.json:125"),
    ("MESH_FEDERATED_RELORA_FLEET_OPTIMIZER", "muon", "ops/a1/contracts/lambda_env_contract.json:198"),
    ("MESH_FEDERATED_RELORA_FLEET_MUON_BALANCE", "6.0", "ops/a1/contracts/lambda_env_contract.json:199"),
    ("MESH_FEDERATED_RELORA_OWNER_OPTIMIZER", "scaled_muon", "ops/a1/contracts/lambda_env_contract.json:185"),
    ("MESH_FEDERATED_RELORA_OWNER_STEP_EVERY", "1", "ops/a1/contracts/lambda_env_contract.json:155"),
    ("MESH_FEDERATED_RELORA_OWNER_ACCUM_DTYPE", "bf16", "ops/a1/contracts/lambda_env_contract.json:156"),
    ("MESH_FEDERATED_RELORA_OWNER_TOKEN_SCALED_STEP", "1", "ops/a1/contracts/lambda_env_contract.json:186"),
    ("MESH_FEDERATED_RELORA_OWNER_FULL_STEP", "0", "ops/a1/contracts/lambda_env_contract.json:188"),
    ("MESH_FEDERATED_RELORA_OWNER_SUBTRACTION_COEF", "0", "ops/a1/contracts/lambda_env_contract.json:189"),
    # Fold pacing, deadlines, admission, and owner-lane mechanics
    ("MESH_FEDERATED_RELORA_FOLD_PHASE_MODE", "stride", "ops/a1/contracts/lambda_env_contract.json:99"),
    ("MESH_FEDERATED_RELORA_FOLD_DRIFT_TOL", "0.40", "ops/a1/contracts/lambda_env_contract.json:100"),
    ("MESH_FEDERATED_RELORA_FOLD_MIN_STEPS", "26", "ops/a1/contracts/lambda_env_contract.json:101"),
    ("MESH_FEDERATED_RELORA_PUBLISH_DEADLINE_STEPS", "3100", "ops/a1/contracts/lambda_env_contract.json:109"),
    ("MESH_FEDERATED_RELORA_RESTART_DRAIN", "0", "ops/a1/contracts/lambda_env_contract.json:110"),
    ("MESH_FEDERATED_RELORA_MAX_BASE_AGE_STEPS", "0", "ops/a1/contracts/lambda_env_contract.json:111"),
    ("MESH_FEDERATED_RELORA_FOLD_SIDECAR", "0", "ops/a1/contracts/lambda_env_contract.json:112"),
    ("MESH_FEDERATED_RELORA_CAPTURE_PINNED_POOL", "1", "ops/a1/contracts/lambda_env_contract.json:157"),
    ("MESH_FEDERATED_RELORA_CAPTURE_PINNED_BUFFERS", "6", "ops/a1/contracts/lambda_env_contract.json:158"),
    ("MESH_FEDERATED_RELORA_CAPTURE_FAST_SCAN", "1", "ops/a1/contracts/lambda_env_contract.json:159"),
    ("MESH_FEDERATED_RELORA_FOLD_ADMIT_SPLIT", "1", "ops/a1/contracts/lambda_env_contract.json:163"),
    ("MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT", "1", "ops/a1/contracts/lambda_env_contract.json:164"),
    ("MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT_MIN_MS", "5", "ops/a1/contracts/lambda_env_contract.json:165"),
    ("MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT_MAX_DEFER_STEPS", "4", "ops/a1/contracts/lambda_env_contract.json:166"),
    ("MESH_FEDERATED_RELORA_FOLD_BATCH_FINITE", "1", "ops/a1/contracts/lambda_env_contract.json:167"),
    ("MESH_FEDERATED_RELORA_FOLD_COUNTS_HOST", "1", "ops/a1/contracts/lambda_env_contract.json:168"),
    ("MESH_FEDERATED_RELORA_AUTH_READ_SEED", "1", "ops/a1/contracts/lambda_env_contract.json:169"),
    ("MESH_FEDERATED_RELORA_AUTH_READ_SEED_REVERIFY", "64", "ops/a1/contracts/lambda_env_contract.json:170"),
    ("MESH_FEDERATED_RELORA_STEP_SYNC_HOIST", "1", "ops/a1/contracts/lambda_env_contract.json:171"),
    ("MESH_FEDERATED_RELORA_REPAIR_WINDOW_CADENCES", "2.0", "ops/a1/contracts/lambda_env_contract.json:180"),
    ("MESH_FEDERATED_RELORA_CONSUMER_RESYNC_PER_SWEEP", "16", "ops/a1/contracts/lambda_env_contract.json:181"),
    ("MESH_FEDERATED_RELORA_FOLD_ECONOMICS_EVERY", "1", "ops/a1/contracts/lambda_env_contract.json:194"),
    ("MESH_FEDERATED_RELORA_FUSED_BWD_HIDDEN", "1", "ops/a1/contracts/lambda_env_contract.json:227"),
    # EVL transport / paging and receiver caps
    ("MESH_EVL_MAX_MBPS", "0", "ops/a1/contracts/lambda_env_contract.json:172"),
    ("MESH_EVL_SYNC_MAX_BYTES", "201326592", "ops/a1/contracts/lambda_env_contract.json:173"),
    ("MESH_EVL_SYNC_TIMEOUT_S", "120", "ops/a1/contracts/lambda_env_contract.json:174"),
    ("MESH_EVL_SYNC_TIMEOUT_MAX_S", "600", "ops/a1/contracts/lambda_env_contract.json:175"),
    ("MESH_EVL_PAGE_TARGET_S", "10", "ops/a1/contracts/lambda_env_contract.json:176"),
    ("MESH_EVL_CAPACITY_WINDOW_S", "300", "ops/a1/contracts/lambda_env_contract.json:177"),
    ("MESH_EVL_CAPACITY_HEADROOM", "2.0", "ops/a1/contracts/lambda_env_contract.json:178"),
    ("MESH_EVL_HTTP_IDLE_S", "30", "ops/a1/contracts/lambda_env_contract.json:179"),
    ("MESH_STATE_READY_HARD_CAP", "256", "ops/a1/contracts/lambda_env_contract.json:127"),
    ("MESH_STATE_MAX_APPLY_PER_POLL", "256", "ops/a1/contracts/lambda_env_contract.json:128"),
    # Ternary wire & quantizer settings (MESH_TERNARY_ROW_SCALES excluded: grouped_t2_nvfp4 requires scalar scales)
    ("MESH_TERNARY_24", "1", "ops/a1/contracts/lambda_env_contract.json:84"),
    ("MESH_TERNARY_24_WIRE", "1", "ops/a1/contracts/lambda_env_contract.json:85"),
    ("MESH_TERNARY_24_HYSTERESIS", "0.0625", "ops/a1/contracts/lambda_env_contract.json:87"),
    ("MESH_TERNARY_LS_REFRESH", "1", "ops/a1/contracts/lambda_env_contract.json:89"),
    ("MESH_TERNARY_LS_BOUND", "0.01", "ops/a1/contracts/lambda_env_contract.json:90"),
    ("MESH_TERNARY_SUPPORT_DECAY", "0", "ops/a1/contracts/lambda_env_contract.json:91"),
)

_ALLOWED_ENV_PREFIXES = (
    "MESH_FEDERATED_RELORA_",
    "MESH_EVL_",
    "MESH_STATE_",
    "MESH_TERNARY_",
)

_REQUIRED_KEYS = frozenset({"v", "profile", "env"})
_OPTIONAL_KEYS = frozenset({
    "evidence_bytes_per_step",
    "state_bytes_per_step",
    "activation_delay_steps",
    "publish_deadline_steps",
    "max_publish_workers",
    "max_prepare_pending",
})
_ALL_KEYS = _REQUIRED_KEYS | _OPTIONAL_KEYS


def signed_expert_lane_config() -> dict[str, Any]:
    """Return the signed RunObject ``legacy_trunk_home.expert_lane_config`` map."""
    return {
        "v": 1,
        "profile": PROFILE_NAME,
        "env": {k: v for k, v, _src in APPLICABLE_EXPERT_ENV_ITEMS},
        "evidence_bytes_per_step": 16 * 1024 * 1024,
        "state_bytes_per_step": 32 * 1024 * 1024,
        "activation_delay_steps": 1,
        "publish_deadline_steps": 3100,
        "max_publish_workers": 2,
    }


def scale_1k_expert_lane_config(
    *,
    sample_k: int = 16,
    sample_fleet_size: int | None = None,
    owner_max_contributors: int = 32,
    max_staleness_versions: int = 4,
    max_staleness_seconds: float = 1800.0,
    routed_top_fraction: float = 0.25,
    download_bytes_per_hour: int = 4 * 1024 * 1024 * 1024,
    routed_sync: bool = True,
    evidence_codec: str = "hq4",
    frame_cache_bytes: int = 256 * 1024 * 1024,
    slot_tensor_budget_bytes: int = 256 * 1024 * 1024,
    stale_lag_alpha: float = 0.5,
    reanchor_lag: int = 2,
    defer_evidence_ack: bool = True,
    open_fleet_sparse_fold: bool = True,
    migrate_evidence_on_takeover: bool = False,
    poll_auth: bool = False,
    owner_host_slots: int = 0,
    owner_host_lease_s: float = 15.0,
    owner_host_fold_lean: bool = False,
    evidence_semantics: str = "absolute",
    evidence_error_feedback: bool = False,
    ternary_hysteresis: float | None = None,
    max_prepare_pending: int | None = None,
) -> dict[str, Any]:
    """Return a validated 1k-fleet ``expert_lane_config`` profile (W8).

    Enables ``hq4`` delta evidence, O(1) dynamic-ID contributor sampling with
    owner cohort verification, owner-side O(k) fold cap (preserving 3x-median
    norm clipping), sparse open-fleet owner fold, hot-subset routed priority +
    epoch-aligned bounded staleness EVL sync (version + time bound),
    consolidated deltas, relay RAM caching, bounded EVL slot window, deferred
    evidence ACK, and a hard debt-carrying per-learner download cap.
    """
    cfg = signed_expert_lane_config()
    cfg["profile"] = "scale-1k-expert-v1"
    env = dict(cfg["env"])
    env["MESH_FEDERATED_RELORA_FACTOR_WIRE_FORMAT"] = str(evidence_codec)
    # The previous production run's hosts had ``delta`` rows with error feedback (its inherited
    # environment, ops/qual/docmask_bisect/kappa_env.sh lines 247 to 249 at e2ac31b07); this profile has
    # sealed ``absolute`` since 66988a915 and no error feedback.  The default stays as it is; ``delta``
    # is an option.  With ``delta`` a learner's first row and every resync row travel as a lossless
    # absolute row and the rest as 4-bit differences from the row its owner last consumed.
    semantics = str(evidence_semantics).strip().lower()
    if semantics not in ("absolute", "delta"):
        raise ValueError("evidence_semantics must be absolute or delta")
    if evidence_error_feedback and semantics != "delta":
        raise ValueError("evidence error feedback needs delta semantics (the kit refuses it on absolute 4-bit rows)")
    env["MESH_FEDERATED_RELORA_FACTOR_WIRE_SEMANTICS"] = semantics
    if evidence_error_feedback:
        env["MESH_FEDERATED_RELORA_FACTOR_WIRE_EF"] = "1"
    if ternary_hysteresis is not None:
        # The incumbent bonus of the owner's requantization (the previous run launched and, by its own
        # record, ran at 0.0625; 0.25 was a planned later push).  Same bound as the kit's own check.
        margin = float(ternary_hysteresis)
        if not (0.0 <= margin <= 0.5):
            raise ValueError("ternary_hysteresis must be in 0..0.5")
        env["MESH_TERNARY_24_HYSTERESIS"] = repr(margin)
    env["MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE"] = str(max(0, int(sample_k)))
    env["MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_MODE"] = "hash_prob"
    if sample_fleet_size is not None and int(sample_fleet_size) > 0:
        env["MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_FLEET_SIZE"] = str(int(sample_fleet_size))
    env["MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT"] = "1"
    env["MESH_FEDERATED_RELORA_OWNER_MAX_CONTRIBUTORS"] = str(max(0, int(owner_max_contributors)))
    env["MESH_FEDERATED_RELORA_REANCHOR_LAG"] = str(max(0, int(reanchor_lag)))
    env["MESH_FEDERATED_RELORA_STALE_LAG_ALPHA"] = f"{max(0.0, float(stale_lag_alpha)):.3f}"
    env["MESH_FEDERATED_RELORA_OPEN_FLEET_SPARSE_FOLD"] = "1" if open_fleet_sparse_fold else "0"
    env["MESH_EVL_ROUTED_SYNC"] = "1" if routed_sync else "0"
    env["MESH_EVL_ROUTED_TOP_FRACTION"] = f"{min(1.0, max(0.01, float(routed_top_fraction))):.3f}"
    env["MESH_EVL_MAX_STALENESS_VERSIONS"] = str(max(0, int(max_staleness_versions)))
    env["MESH_EVL_MAX_STALENESS_SECONDS"] = f"{max(0.0, float(max_staleness_seconds)):.1f}"
    env["MESH_EVL_DOWNLOAD_BYTES_PER_HOUR"] = str(max(0, int(download_bytes_per_hour)))
    env["MESH_EVL_PREFER_CONSOLIDATED_DELTA"] = "1"
    env["MESH_EVL_FRAME_CACHE_BYTES"] = str(max(0, int(frame_cache_bytes)))
    env["MESH_EVL_BOUNDED_SLOTS"] = "1"
    env["MESH_EVL_SLOT_TENSOR_BUDGET_BYTES"] = str(max(0, int(slot_tensor_budget_bytes)))
    env["MESH_EVL_DEFER_EVIDENCE_ACK"] = "1" if defer_evidence_ack else "0"
    if migrate_evidence_on_takeover:
        env["MESH_EVL_MIGRATE_EVIDENCE_ON_TAKEOVER"] = "1"
    if poll_auth:
        env["MESH_EVL_POLL_AUTH"] = "1"
    if int(owner_host_slots) > 0:
        env["MESH_EVL_OWNER_HOSTING"] = OWNER_HOSTING_TRUSTED_HOSTS
        env["MESH_EVL_OWNER_HOST_SLOTS"] = str(int(owner_host_slots))
        env["MESH_EVL_OWNER_HOST_LEASE_S"] = f"{max(2.0, float(owner_host_lease_s)):.1f}"
    if owner_host_fold_lean:
        # The owner slots' lean fold (mesh.runtime.expert_owner_host_merge.SEALED_FOLD_LEAN): the same fold
        # with every contributor's product built once and without the fold's diagnostics; the same bits
        # (the independent check is exact against a lean owner). Off here by default; the production
        # template builder (ops/launch/fine3/prodshape_ctl.py) asks for it by default.
        if int(owner_host_slots) <= 0:
            raise ValueError("owner_host_fold_lean needs owner_host_slots (the lean fold is the owner slots')")
        env["MESH_EVL_OWNER_HOST_FOLD_LEAN"] = "1"
    cfg["env"] = env
    if max_prepare_pending is not None:
        cfg["max_prepare_pending"] = int(max_prepare_pending)
    return validate_expert_lane_config(cfg)


def validate_expert_lane_config(cfg: Any) -> dict[str, Any]:
    """Validate ``legacy_trunk_home.expert_lane_config`` fail-closed."""
    if type(cfg) is not dict:
        raise DynError(D.REFUSED_POLICY, "legacy_trunk_home.expert_lane_config must be a mapping")
    unknown = set(cfg) - _ALL_KEYS
    if unknown:
        raise DynError(D.REFUSED_POLICY, f"unknown expert_lane_config fields: {sorted(unknown)}")
    missing = _REQUIRED_KEYS - set(cfg)
    if missing:
        raise DynError(D.REFUSED_POLICY, f"missing expert_lane_config fields: {sorted(missing)}")
    if type(cfg["v"]) is not int or cfg["v"] != 1:
        raise DynError(D.REFUSED_POLICY, "expert_lane_config.v must be 1")
    prof = cfg["profile"]
    if type(prof) is not str or not prof.strip() or len(prof) > 64:
        raise DynError(D.REFUSED_POLICY, "expert_lane_config.profile must be a non-empty string")
    env = cfg["env"]
    if type(env) is not dict or not env or len(env) > 128:
        raise DynError(D.REFUSED_POLICY, "expert_lane_config.env must be a non-empty map (<= 128 keys)")
    for k, v in env.items():
        if type(k) is not str or not k.startswith(_ALLOWED_ENV_PREFIXES) or len(k) > 96:
            raise DynError(D.REFUSED_POLICY, f"expert_lane_config.env key not permitted: {k!r}")
        if type(v) is not str or len(v) > 256:
            raise DynError(D.REFUSED_POLICY, f"expert_lane_config.env[{k!r}] must be a string (<= 256 chars)")
    if "MESH_EVL_OWNER_HOST_FOLD_ARITH" in env:
        # the fixed-order fold arithmetic of an owner slot: "1" only, and only with the lean fold
        if env["MESH_EVL_OWNER_HOST_FOLD_ARITH"] != "1" or env.get("MESH_EVL_OWNER_HOST_FOLD_LEAN") != "1":
            raise DynError(D.REFUSED_POLICY, "expert_lane_config.env MESH_EVL_OWNER_HOST_FOLD_ARITH must be \"1\" and "
                                             "needs MESH_EVL_OWNER_HOST_FOLD_LEAN \"1\"")
    if any(k.startswith("MESH_EVL_CENSUS") for k in env):
        # the evidence cohort drawn from the validators' signed learner census
        from mesh.runtime import expert_census as _census

        why = _census.validate_sealed_env(env)
        if why:
            raise DynError(D.REFUSED_POLICY, f"expert_lane_config.env {why}")
    for ikey, hi in (
        ("evidence_bytes_per_step", 1 << 32),
        ("state_bytes_per_step", 1 << 32),
        ("activation_delay_steps", 4096),
        ("publish_deadline_steps", 100_000),
        ("max_publish_workers", 32),
        ("max_prepare_pending", 256),
    ):
        if ikey in cfg:
            val = cfg[ikey]
            if type(val) is not int or not (1 <= val <= hi):
                raise DynError(D.REFUSED_POLICY, f"expert_lane_config.{ikey} must be int in 1..{hi}")
    return cfg


def apply_expert_lane_env(cfg: Mapping[str, Any]) -> dict[str, str]:
    """Validate and apply legacy (non-scale-1k) ``expert_lane_config['env']`` keys.

    Keys in ``SEALED_ONLY_EXPERT_PROFILE_KEYS`` are NEVER written to ``os.environ``;
    relays, owners, and learners read them directly via ``extract_expert_lane_policy``.
    """
    validated = validate_expert_lane_config(dict(cfg))
    applied: dict[str, str] = {}
    for k, v in validated["env"].items():
        ks = str(k)
        if ks in SEALED_ONLY_EXPERT_PROFILE_KEYS:
            continue
        os.environ[ks] = str(v)
        applied[ks] = str(v)
    return applied


VALID_EXPERT_LANE_PROFILES = ("default", "prior-run-expert-v1", "scale_1k", "scale-1k-expert-v1")


def extract_sealed_expert_lane_config(run_object: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Resolve the validated ``expert_lane_config`` from a sealed ``RunObject``.

    Reads ``run_object['legacy_trunk_home']['expert_lane_config']`` when present,
    or falls back to top-level sealed ``run_object['expert_lane_profile']``.
    Never reads launch-host environment variables.
    """
    if not isinstance(run_object, Mapping):
        return None
    lth = run_object.get("legacy_trunk_home")
    if isinstance(lth, Mapping) and lth.get("expert_lane_config") is not None:
        return validate_expert_lane_config(dict(lth["expert_lane_config"]))
    prof = run_object.get("expert_lane_profile")
    if prof is not None:
        p = str(prof).strip().lower()
        if p in ("scale_1k", "scale-1k-expert-v1", "1k"):
            return scale_1k_expert_lane_config()
        if p in ("default", "prior-run-expert-v1"):
            return signed_expert_lane_config()
        raise DynError(
            D.REFUSED_POLICY,
            f"unknown sealed expert_lane_profile {prof!r}; expected one of {VALID_EXPERT_LANE_PROFILES}",
        )
    return None


def extract_expert_lane_policy(
    expert_lane_config_or_run_object: Mapping[str, Any] | SealedExpertLanePolicy | None,
) -> SealedExpertLanePolicy:
    """Resolve a typed ``SealedExpertLanePolicy`` strictly from a sealed RunObject
    or validated ``expert_lane_config`` dict. Never reads ``os.environ``."""
    if isinstance(expert_lane_config_or_run_object, SealedExpertLanePolicy):
        return expert_lane_config_or_run_object
    if not isinstance(expert_lane_config_or_run_object, Mapping):
        return DEFAULT_EXPERT_LANE_POLICY
    if "v" in expert_lane_config_or_run_object and "env" in expert_lane_config_or_run_object:
        validated = validate_expert_lane_config(dict(expert_lane_config_or_run_object))
    else:
        elc = extract_sealed_expert_lane_config(expert_lane_config_or_run_object)
        if elc is None:
            return DEFAULT_EXPERT_LANE_POLICY
        validated = elc
    env = validated.get("env") or {}

    def _int(key: str, default: int) -> int:
        raw = env.get(key)
        if raw is None or str(raw).strip() == "":
            return default
        try:
            return max(0, int(str(raw).strip()))
        except ValueError:
            return default

    def _float(key: str, default: float) -> float:
        raw = env.get(key)
        if raw is None or str(raw).strip() == "":
            return default
        try:
            return max(0.0, float(str(raw).strip()))
        except ValueError:
            return default

    def _bool(key: str, default: bool) -> bool:
        raw = env.get(key)
        if raw is None or str(raw).strip() == "":
            return default
        return str(raw).strip() == "1"

    bounded = _bool("MESH_EVL_BOUNDED_SLOTS", False)
    slot_budget = _int("MESH_EVL_SLOT_TENSOR_BUDGET_BYTES", 256 * 1024 * 1024) if bounded else None
    raw_fc = env.get("MESH_EVL_FRAME_CACHE_BYTES")
    frame_cache = _int("MESH_EVL_FRAME_CACHE_BYTES", 256 * 1024 * 1024) if raw_fc is not None else None
    raw_fs = env.get("MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_FLEET_SIZE")
    fleet_sz = _int("MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_FLEET_SIZE", 0) if raw_fs else 0
    top_frac = min(1.0, max(0.01, _float("MESH_EVL_ROUTED_TOP_FRACTION", 0.25)))
    return SealedExpertLanePolicy(
        profile=str(validated.get("profile") or PROFILE_NAME),
        evidence_codec=str(env.get("MESH_FEDERATED_RELORA_FACTOR_WIRE_FORMAT", "bf16") or "bf16").strip().lower(),
        evidence_semantics=str(env.get("MESH_FEDERATED_RELORA_FACTOR_WIRE_SEMANTICS", "delta") or "delta").strip().lower(),
        evidence_error_feedback=str(env.get("MESH_FEDERATED_RELORA_FACTOR_WIRE_EF", "") or "").strip() == "1",
        sample_k=_int("MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE", 0),
        sample_mode=str(env.get("MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_MODE", "hash_prob") or "hash_prob").strip().lower(),
        sample_fleet_size=fleet_sz if fleet_sz > 0 else None,
        owner_verify_cohort=str(env.get("MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT", "1")).strip() != "0",
        owner_max_contributors=_int("MESH_FEDERATED_RELORA_OWNER_MAX_CONTRIBUTORS", 0),
        reanchor_lag=_int("MESH_FEDERATED_RELORA_REANCHOR_LAG", 2),
        stale_lag_alpha=_float("MESH_FEDERATED_RELORA_STALE_LAG_ALPHA", 0.0),
        open_fleet_sparse_fold=_bool("MESH_FEDERATED_RELORA_OPEN_FLEET_SPARSE_FOLD", False),
        routed_sync=_bool("MESH_EVL_ROUTED_SYNC", False),
        routed_top_fraction=top_frac,
        max_staleness_versions=_int("MESH_EVL_MAX_STALENESS_VERSIONS", 0),
        max_staleness_seconds=_float("MESH_EVL_MAX_STALENESS_SECONDS", 0.0),
        download_bytes_per_hour=_int("MESH_EVL_DOWNLOAD_BYTES_PER_HOUR", 0),
        prefer_consolidated_delta=_bool("MESH_EVL_PREFER_CONSOLIDATED_DELTA", False),
        frame_cache_bytes=frame_cache,
        bounded_slots=bounded,
        slot_tensor_budget_bytes=slot_budget,
        defer_evidence_ack=_bool("MESH_EVL_DEFER_EVIDENCE_ACK", False),
        migrate_evidence_on_takeover=_bool("MESH_EVL_MIGRATE_EVIDENCE_ON_TAKEOVER", False),
        poll_auth=_bool("MESH_EVL_POLL_AUTH", False),
        owner_hosting=(
            OWNER_HOSTING_TRUSTED_HOSTS
            if str(env.get("MESH_EVL_OWNER_HOSTING", "") or "").strip().lower() == OWNER_HOSTING_TRUSTED_HOSTS
            and _int("MESH_EVL_OWNER_HOST_SLOTS", 0) > 0
            else ""
        ),
        owner_host_slots=_int("MESH_EVL_OWNER_HOST_SLOTS", 0),
        owner_host_lease_s=max(2.0, _float("MESH_EVL_OWNER_HOST_LEASE_S", 15.0)),
        **_census_fields(env),
    )


def _census_fields(env: Mapping[str, Any]) -> dict[str, Any]:
    """The census keys of a validated profile map as policy fields ({} when not sealed)."""
    if str(env.get("MESH_EVL_CENSUS", "") or "").strip() != "1":
        return {}
    from mesh.runtime import expert_census as _census

    return {
        "census": True,
        "census_epoch_s": int(str(env.get(_census.SEALED_EPOCH_S, _census.DEFAULT_EPOCH_S)).strip()),
        "census_oversample_milli": (
            _census.parse_oversample_milli(env[_census.SEALED_OVERSAMPLE])
            if _census.SEALED_OVERSAMPLE in env else _census.DEFAULT_OVERSAMPLE_MILLI
        ),
        "census_redraw_epochs": int(str(env.get(_census.SEALED_REDRAW_EPOCHS, _census.DEFAULT_REDRAW_EPOCHS)).strip()),
    }


def extract_relay_evl_policy(expert_lane_config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract typed relay-side EVL settings from a sealed ``expert_lane_config``.

    Relays consume these directly from the authenticated ``RunObject`` rather than
    relying on process environment variables.
    """
    pol = extract_expert_lane_policy(expert_lane_config)
    return {
        "bounded_slots": pol.bounded_slots,
        "slot_tensor_budget_bytes": pol.slot_tensor_budget_bytes,
        "frame_cache_bytes": pol.frame_cache_bytes,
        "prefer_consolidated_delta": pol.prefer_consolidated_delta,
        "max_staleness_versions": pol.max_staleness_versions,
        "max_staleness_seconds": pol.max_staleness_seconds,
        "sample_k": pol.sample_k,
        "fleet_size": pol.sample_fleet_size,
        "migrate_evidence_on_takeover": pol.migrate_evidence_on_takeover,
    }
