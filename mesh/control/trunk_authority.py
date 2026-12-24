"""Authenticated run-policy opt-in for the legacy trunk home authority.

When ``trunk_authority`` is absent, native learners stay on the default
dynamic-fleet path. Only an authenticated RunObject carrying
``trunk_authority == "legacy_home"`` together with a valid ``legacy_trunk_home``
configuration block may attach a native Spark or MLX learner as a
``TrunkLearner`` / ``TrunkClient`` client of a legacy trunk home.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

from mesh.wire.status import DynError, DynStatus as D

LEGACY_HOME = "legacy_home"
VALID_AUTHORITIES = (LEGACY_HOME,)
VALID_CLIENT_MODES = ("trunk_learner", "trunk_client")
VALID_STATE_DEVICES = ("cpu", "device")
VALID_GDN2_SCALAR_SYNC = ("trunk_avg", "off")
VALID_RDA_CAP_REFS = ("qbar", "cons")
VALID_MEMORY_MODES = ("candidate", "control")
VALID_RADIAL_TARGETS = ("sent", "auto")
VALID_MOMENTUM_RULES = ("gated", "force_apply_0.9_capped")
VALID_AUTH_MODES = ("fleet_ed25519", "none")
VALID_INSTALL_MODES = ("safe_point_journaled", "async_unordered")
VALID_SUCCESSOR_PROFILES = (
    "eight-bee-successor-v4",
    "eight-bee-successor-v3",
    "eight-bee-successor-v2",
)

_INCOMPATIBLE_REPLAY_KEYS = (
    "verification_policy",
    "native_replay_inputs",
    "native_replay_workers",
    "native_numerical_work",
)

_REQUIRED_CONFIG_KEYS = frozenset({"v", "run_id", "relays"})
_OPTIONAL_CONFIG_KEYS = frozenset({
    "n_fragments",
    "n_homes",
    "multi_fragment_poll",
    "dynamic_roster",
    "live_roster_rounds",
    "fold_at_intake",
    "paged_ingest",
    "compact_record_stats",
    "guard_windows_live_only",
    "dynamic_homes",
    "relay_ids",            # mesh.runtime.trunk_seats: the trunk lane names relays by key
    "H",
    "tau",
    "run_epoch",
    "density_schedule",
    "sensitive_density",
    "debt_density_ratio",
    "debt_offer_scale",
    "ef_beta",
    "router_family",
    "gdn2_scalar_sync",
    "home_map",
    "successor_profile",
    "client_mode",
    "state_device",
    "keep_blobs",
    "rewarm_steps",
    "anchor_windows",
    "fold_on_install",
    "schedule_by_version",
    "p1_partial",
    "slack_steps",
    "debt_lane",
    "install_foreach",
    "fold_threads",
    "live_digest_compare",
    "poll_interval_ms",
    "expert_lane",
    "density_policy",
    "publication_residual",
    "declare_nominal",
    "fragment_hydrate",
    "poll_workers",
    "hydrate_workers",
    "hydrate_mbps",
    "debt_max_age",
    "debt_leak_threshold",
    "debt_leak_decay",
    "debt_leak_after",
    "rda_amp",
    "rda_cap_ref",
    "weight_quality_exp",
    "r0_track_alpha",
    "outer_lr",
    "memory",
    "radial_target",
    "outer_momentum_rule",
    "min_cohort",
    "small_fleet_cohort",
    "close_budget",
    "close_gap_factor",
    "ckpt_min_replicas",
    "clock_judge_offset",
    "anchored_due",
    "auth_mode",
    "home_pubkeys",
    "signed_terms",         # mesh.runtime.trunk_term_grant: lease terms are validator-signed grants
    "genesis_sha256",
    "install_mode",
    "checkpoint_every_steps",
    "checkpoint_every_tokens",
    "checkpoint_every_seconds",
    "checkpoint_min_free_gib",
    "checkpoint_keep_count",
    "checkpoint_free",
    "expert_lane_config",
    "accum_rows",
    "microbatch_rows",
    "max_tokens_per_step",
    "handoff_timeout_s",
    "view_handoff_budget_s",
    "tick_s",
    "admission_poll_s",
    "max_cohort_per_round",
    "fixed_round_clock_s",
    "streaming_intake_decode",
    "parallel_fragment_close",
    "commit_dedicated_channel",
    "close_workers",
    "allow_ownerless_dynamic_roster",
    "respawn_delay_s",
    "max_inc_per_learner_round",
    # Relay trunk intake caps (security lane rows B4, B7, C8): absent = the relay's own defaults, as before.
    "max_bytes_per_learner_round",
    "max_pending_envelopes",
    "max_pending_bytes",
    "learner_session_lease_s",
    "coverage_spread",
    "coverage_min_strata",
    "initial_round_window_s",
    "quorum_hold_s",
    "install_on_turn",
    "exact_publication",
    "router_delta",
    "publication_direct",
    "publication_grid",
    "publication_additive",
    "publication_direct_fallback",
    "router_gate_bf16",
    "router_additive",
    "offer_send_min_kbps",
    "skip_stale_pull",
    "publication_zstd_level",
    "publication_zstd_library",
    "offer_coding",
    "offers_stay_compact",
    "history_across_terms",
    "sync_compact",
    "relay_egress_budget",
    "trunk_swarm",
    "dist_mirrors",
    "relay_keep_blobs",
    "relay_keep_absolutes",
    "relay_keep_checkpoints",
    "relay_offer_copies",
    "relay_mirror_evict",
    "relay_offer_hold_s",
    "relay_offer_hold_max_mib",
    "max_retained_records",
    "max_seen_offers",
    "outage",
    "outer_arithmetic",
    # The home's aggregate publication bounds, sealed (all four or none; see sealed_aggregate_bounds).
    "max_aggregate_rms_ppb",
    "max_aggregate_abs_ppb",
    "max_cumulative_rms_ppb",
    "cumulative_window",
    # The operator key that alone resumes a fragment its home's circuit breaker stopped (halt_resume.py).
    "halt_resume_pubkey",
    # The same operator key may pause and resume the trunk of the whole run (operator_pause.py).
    "operator_pause",
})
_ALL_CONFIG_KEYS = _REQUIRED_CONFIG_KEYS | _OPTIONAL_CONFIG_KEYS

# The aggregate bounds of what one published version may displace (canonical_root.Bounds:
# max_aggregate_rms, max_aggregate_abs, max_cumulative_rms over cumulative_window versions). A run object
# holds integers only, so the three magnitudes are sealed in parts per billion: the bound is the integer
# divided by 1e9, one IEEE division, the same double on every host. Sealed, they are run parameters: the
# home takes them from the verified run object (a bounds file or a runtime change cannot alter them) and
# a checker derives from them how much of a carried remainder each additive version may release.
AGGREGATE_BOUND_KEYS: tuple[str, ...] = (
    "max_aggregate_rms_ppb", "max_aggregate_abs_ppb", "max_cumulative_rms_ppb", "cumulative_window")
AGGREGATE_BOUND_PPB = 1_000_000_000.0
AGGREGATE_BOUND_PPB_MAX = 10 ** 15            # a bound of 1,000,000: more is no bound worth sealing
AGGREGATE_BOUND_WINDOW_MAX = 4096


def sealed_aggregate_bounds(policy: Any) -> dict | None:
    """{"max_aggregate_rms", "max_aggregate_abs", "max_cumulative_rms" (floats), "cumulative_window" (int)}
    when ``legacy_trunk_home`` (or a run object holding it) seals the aggregate bounds, else None.
    Raises ValueError for a partial or malformed set: a caller never works with half of them."""
    lth = policy.get("legacy_trunk_home", policy) if isinstance(policy, Mapping) else None
    if not isinstance(lth, Mapping):
        return None
    present = [k for k in AGGREGATE_BOUND_KEYS if k in lth]
    if not present:
        return None
    if len(present) != len(AGGREGATE_BOUND_KEYS):
        raise ValueError(f"the aggregate bounds are sealed together or not at all: {sorted(present)} of "
                         f"{list(AGGREGATE_BOUND_KEYS)}")
    out: dict = {}
    for key in AGGREGATE_BOUND_KEYS[:3]:
        raw = lth[key]
        if type(raw) is not int or not 1 <= raw <= AGGREGATE_BOUND_PPB_MAX:
            raise ValueError(f"legacy_trunk_home.{key} must be an integer 1..{AGGREGATE_BOUND_PPB_MAX}")
        out[key[:-4]] = raw / AGGREGATE_BOUND_PPB
    window = lth["cumulative_window"]
    if type(window) is not int or not 1 <= window <= AGGREGATE_BOUND_WINDOW_MAX:
        raise ValueError(f"legacy_trunk_home.cumulative_window must be an integer 1..{AGGREGATE_BOUND_WINDOW_MAX}")
    out["cumulative_window"] = window
    return out


VALID_OFFER_CODINGS = ("compact1",)
LEARNER_PEER_KEY_PREFIXES: tuple[str, ...] = ("MESH_EVL_SWARM", "MESH_EVL_AGG_")


def learner_peer_keys(node, path: str = "") -> list[str]:
    """Return paths of any keys or string values that select a learner-to-learner listening or dialing path."""
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            if isinstance(key, str) and key.upper().startswith(LEARNER_PEER_KEY_PREFIXES):
                found.append(here)
            found.extend(learner_peer_keys(value, here))
    elif isinstance(node, (list, tuple)):
        for i, value in enumerate(node):
            found.extend(learner_peer_keys(value, f"{path}[{i}]"))
    elif isinstance(node, str):
        upper = node.upper()
        for prefix in LEARNER_PEER_KEY_PREFIXES:
            if prefix in upper:
                found.append(f"{path}={node}")
                break
    return found


def offer_coding_of(run_or_policy: dict | None) -> str:
    """The sealed ``legacy_trunk_home.offer_coding`` of a run object or policy; "" when absent."""
    if not isinstance(run_or_policy, dict):
        return ""
    pol = run_or_policy.get("legacy_trunk_home") if "legacy_trunk_home" in run_or_policy else run_or_policy
    value = pol.get("offer_coding") if isinstance(pol, dict) else None
    return str(value) if value in VALID_OFFER_CODINGS else ""


def sealed_max_tokens_per_step(run_or_policy: dict | None) -> int | None:
    """The sealed ``legacy_trunk_home.max_tokens_per_step`` of a run object or policy, or None when absent."""
    if not isinstance(run_or_policy, dict):
        return None
    pol = run_or_policy.get("legacy_trunk_home") if "legacy_trunk_home" in run_or_policy else run_or_policy
    if not isinstance(pol, dict):
        return None
    val = pol.get("max_tokens_per_step")
    if type(val) is int and val > 0:
        return int(val)
    return None


def _reject(msg: str) -> DynError:
    return DynError(D.REFUSED_POLICY, msg)


def _check_positive_int(value, name: str, *, max_value: int | None = None) -> int:
    if type(value) is not int or value <= 0 or (max_value is not None and value > max_value):
        raise _reject(f"legacy_trunk_home.{name} must be a positive integer")
    return value


def _check_nonneg_int(value, name: str, *, max_value: int | None = None) -> int:
    if type(value) is not int or value < 0 or (max_value is not None and value > max_value):
        raise _reject(f"legacy_trunk_home.{name} must be a non-negative integer")
    return value


def _check_bool(value, name: str) -> bool:
    if type(value) is not bool:
        raise _reject(f"legacy_trunk_home.{name} must be a boolean")
    return value


def _check_decimal_str(value, name: str, *, low: float, high: float, inclusive_low: bool = True) -> float:
    if type(value) is not str or not value or len(value) > 32:
        raise _reject(f"legacy_trunk_home.{name} must be a decimal string")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise _reject(f"legacy_trunk_home.{name} is not a valid decimal string") from exc
    ok_low = parsed >= low if inclusive_low else parsed > low
    if not (ok_low and parsed <= high):
        raise _reject(f"legacy_trunk_home.{name} out of range [{low}, {high}]")
    return parsed


def _check_density_schedule(value: str) -> None:
    if type(value) is not str or not value or len(value) > 256:
        raise _reject("legacy_trunk_home.density_schedule must be a non-empty string")
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise _reject("legacy_trunk_home.density_schedule must have at least one entry")
    for part in parts:
        if ":" not in part:
            raise _reject("legacy_trunk_home.density_schedule entry missing ':'")
        step_s, dens_s = part.split(":", 1)
        try:
            step = int(step_s.strip())
            dens = float(dens_s.strip())
        except ValueError as exc:
            raise _reject("legacy_trunk_home.density_schedule has invalid entry") from exc
        if step < 0 or not (0.0 < dens <= 1.0):
            raise _reject("legacy_trunk_home.density_schedule entry out of range")


def validate(run: dict, *, allow_legacy_unmarked: bool = False) -> dict:
    """Validate an authenticated RunObject with ``trunk_authority == 'legacy_home'``."""
    if not isinstance(run, dict):
        raise _reject("run object must be a mapping")
    authority = run.get("trunk_authority")
    if authority != LEGACY_HOME:
        raise _reject("trunk_authority must be 'legacy_home'")
    cfg = run.get("legacy_trunk_home")
    if type(cfg) is not dict:
        raise _reject("legacy_trunk_home configuration map required when trunk_authority == 'legacy_home'")
    unknown = set(cfg) - _ALL_CONFIG_KEYS
    if unknown:
        raise _reject(f"unknown legacy_trunk_home fields: {sorted(unknown)}")
    missing = _REQUIRED_CONFIG_KEYS - set(cfg)
    if missing:
        raise _reject(f"missing legacy_trunk_home fields: {sorted(missing)}")
    if type(cfg["v"]) is not int or cfg["v"] != 1:
        raise _reject("legacy_trunk_home.v must be 1")
    run_id = cfg["run_id"]
    if type(run_id) is not str or not run_id.strip() or len(run_id) > 128:
        raise _reject("legacy_trunk_home.run_id must be a non-empty string (<= 128 chars)")
    relays = cfg["relays"]
    if type(relays) is not list or not relays or len(relays) > 256:
        raise _reject("legacy_trunk_home.relays must be a non-empty list of <= 256 endpoints")
    seen_relays: set[str] = set()
    for ep in relays:
        if type(ep) is not str or not ep.strip() or len(ep) > 256 or ":" not in ep or ep in seen_relays:
            raise _reject("legacy_trunk_home.relays entries must be unique host:port strings")
        seen_relays.add(ep)
    if "relay_ids" in cfg:
        from mesh.runtime import trunk_seats as _seats
        _seats.validate_sealed(cfg)
    if "n_fragments" in cfg:
        _check_positive_int(cfg["n_fragments"], "n_fragments", max_value=256)
    if "n_homes" in cfg:
        _check_positive_int(cfg["n_homes"], "n_homes", max_value=256)
    if "multi_fragment_poll" in cfg:
        _check_bool(cfg["multi_fragment_poll"], "multi_fragment_poll")
    if "H" in cfg:
        _check_positive_int(cfg["H"], "H", max_value=4096)
    if "tau" in cfg:
        _check_nonneg_int(cfg["tau"], "tau", max_value=256)
    if "run_epoch" in cfg:
        _check_nonneg_int(cfg["run_epoch"], "run_epoch")
    if "density_schedule" in cfg:
        _check_density_schedule(cfg["density_schedule"])
    if "sensitive_density" in cfg:
        _check_decimal_str(cfg["sensitive_density"], "sensitive_density", low=0.0, high=1.0, inclusive_low=False)
    if "debt_density_ratio" in cfg:
        _check_decimal_str(cfg["debt_density_ratio"], "debt_density_ratio", low=0.0, high=1.0, inclusive_low=True)
    if "debt_offer_scale" in cfg:
        _check_decimal_str(cfg["debt_offer_scale"], "debt_offer_scale", low=0.0, high=10.0, inclusive_low=True)
    if "ef_beta" in cfg:
        _check_decimal_str(cfg["ef_beta"], "ef_beta", low=0.0, high=1.0, inclusive_low=True)
    for bkey in (
        "router_family",
        "anchor_windows",
        "fold_on_install",
        "schedule_by_version",
        "p1_partial",
        "debt_lane",
        "install_foreach",
        "live_digest_compare",
        "expert_lane",
        "density_policy",
        "publication_residual",
        "declare_nominal",
        "fragment_hydrate",
        "small_fleet_cohort",
        "anchored_due",
        "dynamic_roster",
        "live_roster_rounds",
        "fold_at_intake",
        "paged_ingest",
        "compact_record_stats",
        "guard_windows_live_only",
        "dynamic_homes",
        "streaming_intake_decode",
        "parallel_fragment_close",
        "commit_dedicated_channel",
        "allow_ownerless_dynamic_roster",
        "coverage_spread",
        "install_on_turn",
        "exact_publication",
        "router_delta",
        "publication_direct",
        "skip_stale_pull",
        "history_across_terms",
    ):
        if bkey in cfg:
            _check_bool(cfg[bkey], bkey)
    if "publication_zstd_level" in cfg:
        # The published blob through zstd at this level when that is smaller (zblob.py). Absent: no
        # blob is ever compressed. Every learner of the run must be able to read the container.
        _check_positive_int(cfg["publication_zstd_level"], "publication_zstd_level", max_value=19)
    if "outer_arithmetic" in cfg:
        # The arithmetic of the trunk outer step's scalars and of the publication statistics. 1: fixed-order
        # double precision sums only, so that homes, checkers and successors on any processor type, vector
        # width and thread count compute the same bytes. Absent: as before (library reductions; every home
        # and checker of the run must then be the same processor family, library build and thread count).
        if type(cfg["outer_arithmetic"]) is not int or cfg["outer_arithmetic"] != 1:
            raise _reject("legacy_trunk_home.outer_arithmetic must be 1 (fixed-order double precision sums) when present")
    if any(k in cfg for k in AGGREGATE_BOUND_KEYS):
        try:
            sealed_aggregate_bounds(cfg)
        except ValueError as exc:
            raise _reject(str(exc)) from None
    if "halt_resume_pubkey" in cfg:
        # The operator's Ed25519 public key (64 lower case hex characters). With it sealed a halt that trips
        # a home's circuit breaker is written into the fragment's chain, every home that replays the chain
        # holds the fragment stopped, and only a resume statement signed by this key reopens it. It is a role
        # of its own: never a home key (a run object does not hold the root key; the launch tool and every
        # home refuse an operator key that equals it).
        from mesh.runtime.trunk_syncer import halt_resume as _halt_resume

        try:
            _op_pub = _halt_resume.sealed_pubkey(cfg)
            _hp = cfg.get("home_pubkeys")
            _halt_resume.check_distinct(_op_pub, home_pubkeys=(_hp if isinstance(_hp, dict) else None))
        except ValueError as exc:
            raise _reject(str(exc)) from None
    if "operator_pause" in cfg:
        # true: the holder of the operator key (halt_resume_pubkey, which must be sealed too) may pause the
        # trunk of the whole run by a signed statement and resume it; the pause and the resume are records
        # of every fragment's chain (mesh/runtime/trunk_syncer/operator_pause.py). Absent: no pause exists.
        from mesh.runtime.trunk_syncer import operator_pause as _operator_pause

        try:
            _operator_pause.validate_sealed(cfg)
        except ValueError as exc:
            raise _reject(str(exc)) from None
    if "publication_zstd_library" in cfg:
        # The one zstd binding and library version a home of this run publishes compressed blobs with
        # (zblob.py): a home with any other refuses to start. Absent: a container's bytes are whatever
        # the publishing host's binding writes, as before.
        from mesh.runtime.trunk_syncer import zblob as _zblob
        try:
            _zblob.validate_library(cfg["publication_zstd_library"])
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.{exc}") from exc
        if "publication_zstd_level" not in cfg:
            raise _reject("legacy_trunk_home.publication_zstd_library needs publication_zstd_level")
    if "relay_egress_budget" in cfg:
        # What one learner may take from a relay's trunk reads per hour, with an alarm when it takes
        # more (trunk_egress.py). Absent: reads are not counted per caller, as before.
        from mesh.runtime.backbone import trunk_egress as _egress
        try:
            _egress.validate_sealed(cfg["relay_egress_budget"])
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.{exc}") from exc
    if "offer_coding" in cfg:
        # How a learner's offer frames travel to the relay (csrc_compact.py). Absent: as built.
        # "compact1": learners write frames with ascending positions and upload them in the compact
        # coding; the relay expands them before anything else reads them.
        if cfg["offer_coding"] not in VALID_OFFER_CODINGS:
            raise _reject(f"legacy_trunk_home.offer_coding must be one of {VALID_OFFER_CODINGS}")
    if cfg.get("publication_direct") is True and cfg.get("exact_publication") is not True:
        # direct rounding has no 4-bit blob to fall back on: every version is an exact delta
        raise _reject("legacy_trunk_home.publication_direct needs exact_publication")
    if "publication_grid" in cfg:
        # The home publishes on a coarser set of bf16 values, with hysteresis, and keeps the remainder
        # (pub_grid.py). Home side only: learners, the blob format and the digest check are unchanged.
        # Absent: the published value is chosen as before. Every version is an exact delta.
        from mesh.runtime.trunk_syncer import pub_grid as _pub_grid
        try:
            _pub_grid.validate_sealed(cfg["publication_grid"])
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.{exc}") from exc
        if cfg.get("exact_publication") is not True:
            raise _reject("legacy_trunk_home.publication_grid needs exact_publication")
    if "router_additive" in cfg:
        # The router fragment under the additive scheme (router_avg.additive_publication): the gate weights
        # as a sparse low-bit additive update with a home remainder, the family's other values exact. The
        # map is publication_additive's (per_block, value_bits and the optional bounded-remainder
        # parameters; no final_exact: the router's exact state is not exported by final_export.py). A new
        # blob kind every learner of the run installs. Absent: nothing changes.
        from mesh.runtime.trunk_syncer import pub_additive as _pub_additive_r
        try:
            if _pub_additive_r.validate_sealed(cfg["router_additive"]).final_exact:
                raise ValueError("router_additive does not take final_exact")
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.router_additive: {exc}") from exc
        if cfg.get("router_gate_bf16") is True:
            raise _reject("legacy_trunk_home.router_additive cannot be sealed with router_gate_bf16 "
                          "(it publishes bf16 gate values itself)")
        if "sync_compact" in cfg:
            raise _reject("legacy_trunk_home.router_additive cannot be sealed with sync_compact "
                          "(a chain of additive updates is not composed)")
    for bkey in ("publication_direct_fallback", "router_gate_bf16", "offers_stay_compact"):
        # yes or no; read by the home from the sealed run object (no environment variable is derived)
        if bkey in cfg:
            _check_bool(cfg[bkey], bkey)
    if cfg.get("offers_stay_compact") is True and cfg.get("offer_coding") != "compact1":
        # The relays keep, copy and hand on an offer frame in the coding it was uploaded in, and the home
        # expands it when it reads it (server.py TrunkSubmitEnvelope, trunk_transport.py). There is nothing
        # to keep unless learners upload the compact coding.
        raise _reject("legacy_trunk_home.offers_stay_compact needs offer_coding compact1")
    if "offer_send_min_kbps" in cfg:
        # The learner's send deadline grows with the size of the offer: n bytes may take n * 8 / (this many
        # kbit/s) seconds when that is longer than the fixed deadline. Read by the learner from the sealed
        # policy (no environment variable). Absent or 0: the fixed deadline.
        _check_nonneg_int(cfg["offer_send_min_kbps"], "offer_send_min_kbps", max_value=1_000_000)
    if cfg.get("publication_direct_fallback") is True and cfg.get("publication_direct") is not True:
        raise _reject("legacy_trunk_home.publication_direct_fallback needs publication_direct")
    if "publication_additive" in cfg:
        # The home publishes a low-bit additive value for at most N values of each block of 4,096 and keeps
        # the remainder (pub_additive.py). The blob is a new kind: every learner of the run installs it
        # with pub_additive.apply. Absent: nothing changes. It replaces the other choices of the published
        # value, so it is not sealed together with them.
        # the rule alone: validating a run object must not load the arithmetic (numpy and its thread pool)
        from mesh.control import publication_additive_rule as _pub_additive
        try:
            _pub_additive.validate_sealed(cfg["publication_additive"])
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.{exc}") from exc
        if cfg.get("publication_direct") is True or "publication_grid" in cfg:
            raise _reject("legacy_trunk_home.publication_additive cannot be sealed with publication_direct or publication_grid")
        if "sync_compact" in cfg:
            raise _reject("legacy_trunk_home.publication_additive cannot be sealed with sync_compact "
                          "(a chain of additive updates is not composed)")
    if cfg.get("install_on_turn") is True and cfg.get("coverage_spread") is not True:
        raise _reject("legacy_trunk_home.install_on_turn needs coverage_spread")
    # What a relay stores of the trunk lane (TRUNK_SWARM.md section 11): how many published blobs,
    # absolutes and checkpoint generations it keeps per fragment, and whether an offer is copied to the
    # other relays before it is acknowledged. Absent: the launcher's own defaults, as before.
    for _rk, _rmax in (("relay_keep_blobs", 4096), ("relay_keep_absolutes", 64), ("relay_keep_checkpoints", 64)):
        if _rk in cfg:
            _check_positive_int(cfg[_rk], _rk, max_value=_rmax)
    if "relay_offer_copies" in cfg:
        _check_bool(cfg["relay_offer_copies"], "relay_offer_copies")
    if "relay_mirror_evict" in cfg:
        # A relay that MIRRORS a fragment releases the blobs older than its head - keep_blobs after it
        # installs a version, as the fragment's home relay does when it commits one. Read by the relay
        # from the sealed run object (no environment variable). Absent: a mirror keeps every blob.
        _check_bool(cfg["relay_mirror_evict"], "relay_mirror_evict")
    if "relay_offer_hold_s" in cfg or "relay_offer_hold_max_mib" in cfg:
        # An accepted offer that a fragment's replicated checkpoint has covered is kept by the relay for
        # this many seconds more, out of the home's and the learners' sight, for the independent checker's
        # copy (without it an offer accepted in the round before a checkpoint is deleted within that round).
        # relay_offer_hold_max_mib bounds what one relay keeps this way (the oldest go first when it is
        # passed; absent: 4096). Read by the relay from the sealed run object (no environment variable).
        # Absent: an offer is deleted as soon as a replicated checkpoint covers it, as before.
        if "relay_offer_hold_s" not in cfg:
            raise _reject("legacy_trunk_home.relay_offer_hold_max_mib needs relay_offer_hold_s")
        _check_positive_int(cfg["relay_offer_hold_s"], "relay_offer_hold_s", max_value=86400)
        if "relay_offer_hold_max_mib" in cfg:
            _check_positive_int(cfg["relay_offer_hold_max_mib"], "relay_offer_hold_max_mib", max_value=4194304)
    if "trunk_swarm" in cfg:
        # Peer-assisted fetch of published blobs (TRUNK_SWARM.md): a map of limits and the public keys
        # of the seeds on the trusted relay hosts. Absent: every blob comes from the relay RPC as before.
        from mesh.runtime.trunk_syncer import swarm as _swarm
        try:
            _swarm.validate_sealed(cfg["trunk_swarm"])
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.{exc}") from exc
        if cfg.get("install_on_turn") is True:
            raise _reject("legacy_trunk_home.trunk_swarm with install_on_turn is not built")
    if "dist_mirrors" in cfg:
        # Published blobs from operator-controlled mirrors that need no trust (DIST_TIER.md): limits and
        # the public keys that sign the mirror list and the pushes. Absent: every blob comes from the
        # relay RPC as before.
        from mesh.runtime.trunk_syncer import dist as _dist
        try:
            _dist.validate_sealed(cfg["dist_mirrors"])
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.{exc}") from exc
        # (with install_on_turn only together with sync_compact: the simulator's learner then takes the
        # composed delta of its turn from the mirrors; the real learner's form of it is sync_compact.period_s)
        if (cfg.get("install_on_turn") is True and "sync_compact" not in cfg) or "trunk_swarm" in cfg:
            raise _reject("legacy_trunk_home.dist_mirrors with install_on_turn or trunk_swarm is not built")
    if "sync_compact" in cfg:
        # A learner that is behind on a fragment installs ONE delta composed by a mirror from the
        # published blobs, verified against the signed digest (compact.py). Absent: every version is
        # installed by itself, as before. Mirrors compose exact deltas only.
        from mesh.runtime.trunk_syncer import compact as _compact
        try:
            _compact.validate_sealed(cfg["sync_compact"])
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.{exc}") from exc
        if cfg.get("exact_publication") is not True or "dist_mirrors" not in cfg:
            raise _reject("legacy_trunk_home.sync_compact needs exact_publication and dist_mirrors")
    if cfg.get("coverage_spread") is True and int(cfg.get("max_cohort_per_round") or 0) <= 0:
        raise _reject("legacy_trunk_home.coverage_spread needs max_cohort_per_round > 0")
    if "coverage_min_strata" in cfg:
        _check_nonneg_int(cfg["coverage_min_strata"], "coverage_min_strata", max_value=4096)
        if int(cfg["coverage_min_strata"]) > 0 and cfg.get("coverage_spread") is not True:
            raise _reject("legacy_trunk_home.coverage_min_strata needs coverage_spread")
    if "gdn2_scalar_sync" in cfg:
        if cfg["gdn2_scalar_sync"] not in VALID_GDN2_SCALAR_SYNC:
            raise _reject(f"legacy_trunk_home.gdn2_scalar_sync must be one of {VALID_GDN2_SCALAR_SYNC}")
    if "home_map" in cfg:
        hm = cfg["home_map"]
        if type(hm) is not str or not hm.strip() or len(hm) > 4096:
            raise _reject("legacy_trunk_home.home_map must be a non-empty string")
    if "successor_profile" in cfg:
        sp = cfg["successor_profile"]
        if type(sp) is not str or not sp.strip() or len(sp) > 128:
            raise _reject("legacy_trunk_home.successor_profile must be a non-empty string")
        if sp not in VALID_SUCCESSOR_PROFILES:
            raise _reject(f"unknown legacy_trunk_home.successor_profile: {sp!r}")
    if "client_mode" in cfg:
        if cfg["client_mode"] not in VALID_CLIENT_MODES:
            raise _reject(f"legacy_trunk_home.client_mode must be one of {VALID_CLIENT_MODES}")
    if "state_device" in cfg:
        if cfg["state_device"] not in VALID_STATE_DEVICES:
            raise _reject(f"legacy_trunk_home.state_device must be one of {VALID_STATE_DEVICES}")
    if "keep_blobs" in cfg:
        _check_positive_int(cfg["keep_blobs"], "keep_blobs", max_value=1024)
    if "rewarm_steps" in cfg:
        _check_nonneg_int(cfg["rewarm_steps"], "rewarm_steps", max_value=4096)
    if "slack_steps" in cfg:
        _check_nonneg_int(cfg["slack_steps"], "slack_steps", max_value=4096)
    if "poll_interval_ms" in cfg:
        _check_positive_int(cfg["poll_interval_ms"], "poll_interval_ms", max_value=60000)
    if "poll_workers" in cfg:
        _check_positive_int(cfg["poll_workers"], "poll_workers", max_value=16)
    if "fold_threads" in cfg:
        _check_nonneg_int(cfg["fold_threads"], "fold_threads", max_value=128)
    if "hydrate_workers" in cfg:
        _check_positive_int(cfg["hydrate_workers"], "hydrate_workers", max_value=8)
    if "hydrate_mbps" in cfg:
        _check_decimal_str(cfg["hydrate_mbps"], "hydrate_mbps", low=0.0, high=10000.0, inclusive_low=True)
    if "debt_max_age" in cfg:
        _check_nonneg_int(cfg["debt_max_age"], "debt_max_age", max_value=4096)
    if "debt_leak_after" in cfg:
        _check_nonneg_int(cfg["debt_leak_after"], "debt_leak_after", max_value=4096)
    if "debt_leak_threshold" in cfg:
        _check_decimal_str(cfg["debt_leak_threshold"], "debt_leak_threshold", low=0.0, high=1000.0, inclusive_low=True)
    if "debt_leak_decay" in cfg:
        _check_decimal_str(cfg["debt_leak_decay"], "debt_leak_decay", low=0.0, high=1.0, inclusive_low=True)
    if "rda_amp" in cfg:
        ra = cfg["rda_amp"]
        if type(ra) is not str or not ra.strip() or len(ra) > 64:
            raise _reject("legacy_trunk_home.rda_amp must be a non-empty string")
    if "rda_cap_ref" in cfg:
        if cfg["rda_cap_ref"] not in VALID_RDA_CAP_REFS:
            raise _reject(f"legacy_trunk_home.rda_cap_ref must be one of {VALID_RDA_CAP_REFS}")
    if "weight_quality_exp" in cfg:
        _check_decimal_str(cfg["weight_quality_exp"], "weight_quality_exp", low=0.0, high=10.0, inclusive_low=True)
    if "r0_track_alpha" in cfg:
        _check_decimal_str(cfg["r0_track_alpha"], "r0_track_alpha", low=0.0, high=1.0, inclusive_low=True)
    if "outer_lr" in cfg:
        _check_decimal_str(cfg["outer_lr"], "outer_lr", low=0.0, high=10.0, inclusive_low=False)
    if "memory" in cfg:
        if cfg["memory"] not in VALID_MEMORY_MODES:
            raise _reject(f"legacy_trunk_home.memory must be one of {VALID_MEMORY_MODES}")
    if "radial_target" in cfg:
        if cfg["radial_target"] not in VALID_RADIAL_TARGETS:
            raise _reject(f"legacy_trunk_home.radial_target must be one of {VALID_RADIAL_TARGETS}")
    if "outer_momentum_rule" in cfg:
        if cfg["outer_momentum_rule"] not in VALID_MOMENTUM_RULES:
            raise _reject(f"legacy_trunk_home.outer_momentum_rule must be one of {VALID_MOMENTUM_RULES}")
    if "min_cohort" in cfg:
        _check_positive_int(cfg["min_cohort"], "min_cohort", max_value=1024)
    if "close_budget" in cfg:
        cb = cfg["close_budget"]
        if type(cb) is not str or not cb.strip() or len(cb) > 64:
            raise _reject("legacy_trunk_home.close_budget must be a non-empty string")
    if "close_gap_factor" in cfg:
        _check_decimal_str(cfg["close_gap_factor"], "close_gap_factor", low=0.0, high=10.0, inclusive_low=True)
    if "ckpt_min_replicas" in cfg:
        _check_nonneg_int(cfg["ckpt_min_replicas"], "ckpt_min_replicas", max_value=16)
    if "clock_judge_offset" in cfg:
        # A learner's clock self-check judges the measured offset, not the time service's spike flag.
        _check_bool(cfg["clock_judge_offset"], "clock_judge_offset")
    if "checkpoint_every_steps" in cfg:
        _check_nonneg_int(cfg["checkpoint_every_steps"], "checkpoint_every_steps", max_value=1000000)
    if "checkpoint_every_tokens" in cfg:
        _check_nonneg_int(cfg["checkpoint_every_tokens"], "checkpoint_every_tokens", max_value=10**15)
    if "checkpoint_every_seconds" in cfg:
        _check_nonneg_int(cfg["checkpoint_every_seconds"], "checkpoint_every_seconds", max_value=604800)
    if "checkpoint_min_free_gib" in cfg:
        _check_nonneg_int(cfg["checkpoint_min_free_gib"], "checkpoint_min_free_gib", max_value=4096)
    if "checkpoint_keep_count" in cfg:
        # how many completed local checkpoints a learner keeps (absent: two, as before the key existed)
        _check_positive_int(cfg["checkpoint_keep_count"], "checkpoint_keep_count", max_value=8)
    if "checkpoint_free" in cfg:
        _check_bool(cfg["checkpoint_free"], "checkpoint_free")
        if cfg["checkpoint_free"] is True:
            for ck_key in (
                "checkpoint_every_steps",
                "checkpoint_every_tokens",
                "checkpoint_every_seconds",
                "checkpoint_min_free_gib",
                "checkpoint_keep_count",
            ):
                if int(cfg.get(ck_key, 0) or 0) != 0:
                    raise _reject(
                        f"legacy_trunk_home.checkpoint_free=True forbids nonzero {ck_key} (got {cfg.get(ck_key)!r})"
                    )
    if "accum_rows" in cfg:
        _check_positive_int(cfg["accum_rows"], "accum_rows", max_value=256)
    if "microbatch_rows" in cfg:
        _check_positive_int(cfg["microbatch_rows"], "microbatch_rows", max_value=64)
    if "max_tokens_per_step" in cfg:
        _check_positive_int(cfg["max_tokens_per_step"], "max_tokens_per_step", max_value=1 << 26)
    if "handoff_timeout_s" in cfg:
        val = cfg["handoff_timeout_s"]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            val = str(float(val))
        _check_decimal_str(val, "handoff_timeout_s", low=1.0, high=600.0, inclusive_low=True)
    if "view_handoff_budget_s" in cfg:
        # Whole seconds a learner's supervisor may wait for its training process to take a fleet view.
        _check_positive_int(cfg["view_handoff_budget_s"], "view_handoff_budget_s", max_value=600)
    if "outage" in cfg:
        # How every learner of the run lives through an outage of its trunk homes (trunk_outage.py).
        from mesh.control import trunk_outage as _trunk_outage
        try:
            _trunk_outage.validate(cfg["outage"])
        except ValueError as exc:
            raise _reject(f"legacy_trunk_home.{exc}") from exc
        if "rebuild_stale_offers_s" in cfg["outage"] and cfg.get("auth_mode", "fleet_ed25519") != "fleet_ed25519":
            raise _reject("legacy_trunk_home.outage.rebuild_stale_offers_s needs auth_mode == 'fleet_ed25519' "
                          "(only a home that checks signature age is certain to refuse the old envelope)")
    if "tick_s" in cfg:
        val = cfg["tick_s"]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            val = str(float(val))
        _check_decimal_str(val, "tick_s", low=0.05, high=60.0, inclusive_low=True)
    if "admission_poll_s" in cfg:
        val = cfg["admission_poll_s"]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            val = str(float(val))
        _check_decimal_str(val, "admission_poll_s", low=0.1, high=60.0, inclusive_low=True)
    if "max_cohort_per_round" in cfg:
        _check_nonneg_int(cfg["max_cohort_per_round"], "max_cohort_per_round", max_value=4096)
    if "close_workers" in cfg:
        _check_nonneg_int(cfg["close_workers"], "close_workers", max_value=16)
    if "max_inc_per_learner_round" in cfg:
        _check_nonneg_int(cfg["max_inc_per_learner_round"], "max_inc_per_learner_round", max_value=64)
    for _cap_key, _cap_max in SEALED_INTAKE_CAP_MAX.items():
        if _cap_key in cfg:
            _check_nonneg_int(cfg[_cap_key], _cap_key, max_value=_cap_max)
    # What a trunk home keeps in memory per version and per offer for the life of its process: the version
    # records, checkpoint descriptions and alarm lines of each fragment (max_retained_records) and the ids of
    # the offers it has seen (max_seen_offers). The home's loop has had both caps; only a variable of the
    # home's environment could set them, and unset they are unlimited. Absent: unlimited, as before.
    for _cap_key, (_cap_min, _cap_max) in SEALED_HOME_MEMORY_CAP_RANGE.items():
        if _cap_key in cfg:
            _check_positive_int(cfg[_cap_key], _cap_key, max_value=_cap_max)
            if cfg[_cap_key] < _cap_min:
                raise _reject(f"legacy_trunk_home.{_cap_key} must be at least {_cap_min}")
    for dkey, hi in (
        ("fixed_round_clock_s", 600.0),
        ("respawn_delay_s", 600.0),
        ("learner_session_lease_s", 600.0),
        ("initial_round_window_s", 600.0),
        ("quorum_hold_s", 600.0),
    ):
        if dkey in cfg:
            val = cfg[dkey]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                val = str(float(val))
            _check_decimal_str(val, dkey, low=0.0, high=hi, inclusive_low=True)
    if "expert_lane_config" in cfg:
        from mesh.runtime.legacy_expert_profile import validate_expert_lane_config
        validate_expert_lane_config(cfg["expert_lane_config"])
    if "auth_mode" in cfg:
        if cfg["auth_mode"] not in VALID_AUTH_MODES:
            raise _reject(f"legacy_trunk_home.auth_mode must be one of {VALID_AUTH_MODES}")
    if "install_mode" in cfg:
        if cfg["install_mode"] not in VALID_INSTALL_MODES:
            raise _reject(f"legacy_trunk_home.install_mode must be one of {VALID_INSTALL_MODES}")
    if "genesis_sha256" in cfg:
        gs = cfg["genesis_sha256"]
        if type(gs) is not str or len(gs) != 64:
            raise _reject("legacy_trunk_home.genesis_sha256 must be a 64-char hex sha256")
        try:
            bytes.fromhex(gs)
        except ValueError as exc:
            raise _reject("legacy_trunk_home.genesis_sha256 must be valid hex") from exc
    if "home_pubkeys" in cfg:
        hp = cfg["home_pubkeys"]
        if type(hp) is not dict or not hp or len(hp) > 256:
            raise _reject("legacy_trunk_home.home_pubkeys must be a non-empty dict of holder_id -> hex pubkey")
        for relay_b, hv in hp.items():
            if type(relay_b) is not str or not relay_b.isdigit() or type(hv) is not str or len(hv) != 64:
                raise _reject("legacy_trunk_home.home_pubkeys entries must map digit-str holder_id to 64-char hex pubkey")
            try:
                bytes.fromhex(hv)
            except ValueError as exc:
                raise _reject("legacy_trunk_home.home_pubkeys value must be valid hex") from exc
    if "signed_terms" in cfg:
        from mesh.runtime import trunk_term_grant as _term_grant

        _term_grant.validate_sealed(cfg)
    if cfg.get("router_family") is True and cfg.get("n_fragments", 24) < 2:
        raise _reject("legacy_trunk_home.router_family requires n_fragments >= 2")

    # Fail closed on incompatible dynamic-fleet remote replay / numerical verification modes:
    # legacy-home trunk installs originate outside the dynamic-fleet numerical journal so
    # remote dynamic-fleet replay workers cannot reproduce them.
    bad_replay = [k for k in _INCOMPATIBLE_REPLAY_KEYS if k in run]
    if bad_replay:
        raise _reject(
            f"legacy_home trunk authority is incompatible with dynamic-fleet replay/verification modes: {bad_replay}"
        )
    model_block = run.get("model")
    ordered_on = isinstance(model_block, dict) and model_block.get("ordered_reductions") is True
    if ordered_on and cfg.get("install_mode", "async_unordered") != "safe_point_journaled":
        raise _reject(
            "ordered_reductions with legacy_home requires legacy_trunk_home.install_mode == 'safe_point_journaled'"
        )
    if run.get("execution_profile") == "production" and cfg.get("auth_mode") == "none":
        raise _reject("production legacy_home requires auth_mode == 'fleet_ed25519'")
    _sp = run.get("scale_profile")
    _has_proof_marker = (
        run.get("proof_run") is True
        or (isinstance(_sp, dict) and _sp.get("proof_run") is True)
    )
    if run.get("production_launch") is True and run.get("proof_run") is True:
        raise _reject("REFUSED_POLICY: RunObject cannot set both production_launch and proof_run")
    _is_full_ro = isinstance(run, dict) and ("v" in run or "run_genesis_id" in run or "lineage_id" in run)
    if (
        run.get("production_launch") is True
        or (_is_full_ro and run.get("execution_profile") == "production" and not _has_proof_marker and not allow_legacy_unmarked)
    ):
        if "trunk_swarm" in cfg:
            raise _reject(
                "REFUSED_LEARNER_PEER_PATH: production legacy_home forbids trunk_swarm "
                "(learners are push-only)"
            )
        peer_keys = learner_peer_keys(cfg, "legacy_trunk_home")
        if peer_keys:
            raise _reject(
                f"REFUSED_LEARNER_PEER_PATH: production legacy_home forbids learner peer key "
                f"{peer_keys[0]} (learners are push-only)"
            )
    faa_paging = run.get("native_faa_paging")
    if isinstance(faa_paging, dict) and faa_paging.get("v") in (3, 4, 5) and cfg.get("router_family", True):
        raise _reject(
            "legacy_home with router_family=True is incompatible with canonical FAA v3/v4/v5 "
            "(two authorities cannot own router parameters simultaneously)"
        )
    return cfg


# Trunk keys that EVERY new run seals with no flag and no template key. The launch tool's finalize and the
# simulator (which builds its own run object) both apply this one table, so a proof run cannot differ from a
# real run in a default (the simulator ran the library arithmetic of the outer step while real runs sealed
# the fixed-order one). The launch tool's explicit proof-only opt-outs stay its own flags.
NEW_RUN_DEFAULT_SEALED: dict = {"outer_arithmetic": 1}


def seal_new_run_defaults(lth_policy: dict) -> dict:
    """Put the keys of ``NEW_RUN_DEFAULT_SEALED`` into a ``legacy_trunk_home`` policy being built for a NEW
    run (a key already there is kept). Returns the same mapping."""
    for key, value in NEW_RUN_DEFAULT_SEALED.items():
        lth_policy.setdefault(key, value)
    return lth_policy


def lambda_profile_policy(
    *,
    run_id: str,
    relays: list[str],
    profile: str = "eight-bee-successor-v4",
    home_map: str | None = None,
    home_pubkeys: dict[str, str] | None = None,
    genesis_sha256: str | None = None,
    router_family: bool = True,
    expert_lane: bool = True,
    small_fleet_cohort: bool = True,
    p1_partial: bool | None = None,
    install_mode: str = "safe_point_journaled",
    auth_mode: str = "fleet_ed25519",
    ckpt_min_replicas: int | None = None,
    checkpoint_every_steps: int = 0,
    checkpoint_every_tokens: int = 0,
    checkpoint_every_seconds: int = 0,
    checkpoint_min_free_gib: int = 0,
    checkpoint_keep_count: int = 0,
    checkpoint_free: bool = False,
    run_epoch: int = 0,
    expert_profile: str | None = None,
    outage: dict | None = None,
) -> dict:
    """Build a complete ``legacy_trunk_home`` policy block directly from lambda's sealed successor profile."""
    from mesh.runtime.trunk_syncer import successor as _succ

    box = _succ.pins("box", profile=profile)
    home = _succ.pins("home", profile=profile)
    policy = {
        "v": 1,
        "run_id": str(run_id),
        "relays": list(relays),
        "successor_profile": str(profile),
        "n_fragments": int(box["MESH_TRUNK_FRAGMENTS"]),
        "H": int(box["MESH_TRUNK_H"]),
        "tau": int(box["MESH_TRUNK_TAU"]),
        "run_epoch": int(run_epoch),
        "density_schedule": str(box["MESH_TRUNK_DENSITY_SCHEDULE"]),
        "sensitive_density": str(box["MESH_TRUNK_SENSITIVE_DENSITY"]),
        "debt_lane": box["MESH_TRUNK_DEBT_LANE"] == "1",
        "debt_density_ratio": str(box["MESH_TRUNK_DEBT_DENSITY_RATIO"]),
        "debt_offer_scale": str(box["MESH_TRUNK_DEBT_OFFER_SCALE"]),
        "ef_beta": str(box["MESH_TRUNK_EF_BETA"]),
        "router_family": bool(router_family),
        "gdn2_scalar_sync": str(box["MESH_GDN2_SCALAR_SYNC"]),
        "density_policy": box["MESH_TRUNK_DENSITY_POLICY"] == "1",
        "publication_residual": box["MESH_TRUNK_PUBLICATION_RESIDUAL"] == "1",
        "declare_nominal": box["MESH_TRUNK_DECLARE_NOMINAL"] == "1",
        "fragment_hydrate": box["MESH_TRUNK_FRAGMENT_HYDRATE"] == "1",
        "anchor_windows": box["MESH_TRUNK_ANCHOR_WINDOWS"] == "1",
        "fold_on_install": box["MESH_TRUNK_FOLD_ON_INSTALL"] == "1",
        "schedule_by_version": box["MESH_TRUNK_SCHEDULE_BY_VERSION"] == "1",
        "anchored_due": home["MESH_TRUNK_ANCHORED_DUE"] == "1",
        "install_foreach": False,
        "poll_workers": int(box["MESH_TRUNK_POLL_WORKERS"]),
        "hydrate_workers": int(box["MESH_TRUNK_HYDRATE_WORKERS"]),
        "hydrate_mbps": str(box["MESH_TRUNK_HYDRATE_MBPS"]),
        "keep_blobs": int(box["MESH_TRUNK_KEEP_BLOBS"]),
        "rewarm_steps": int(box["MESH_TRUNK_REWARM_STEPS"]),
        "debt_max_age": int(box["MESH_TRUNK_DEBT_MAX_AGE"]),
        "debt_leak_threshold": str(box["MESH_TRUNK_DEBT_LEAK_THRESHOLD"]),
        "debt_leak_decay": str(box["MESH_TRUNK_DEBT_LEAK_DECAY"]),
        "debt_leak_after": int(box["MESH_TRUNK_DEBT_LEAK_AFTER"]),
        "memory": str(box["MESH_TRUNK_MEMORY"]),
        "radial_target": str(box["MESH_TRUNK_RADIAL_TARGET"]),
        "rda_amp": str(box["MESH_TRUNK_RDA_AMP"]),
        "rda_cap_ref": str(box["MESH_TRUNK_RDA_CAP_REF"]),
        "outer_lr": str(box["MESH_TRUNK_OUTER_LR"]),
        "weight_quality_exp": str(box["MESH_TRUNK_WEIGHT_QUALITY_EXP"]),
        "r0_track_alpha": str(box["MESH_TRUNK_R0_TRACK_ALPHA"]),
        "outer_momentum_rule": "gated",
        "min_cohort": int(home["MESH_TRUNK_MIN_COHORT"]),
        "small_fleet_cohort": bool(small_fleet_cohort),
        "close_budget": str(home["MESH_TRUNK_CLOSE_BUDGET"]),
        "close_gap_factor": str(home["MESH_TRUNK_CLOSE_GAP_FACTOR"]),
        "ckpt_min_replicas": (
            int(home["MESH_TRUNK_CKPT_MIN_REPLICAS"])
            if ckpt_min_replicas is None
            else int(ckpt_min_replicas)
        ),
        "state_device": "cpu",
        "expert_lane": bool(expert_lane),
        "auth_mode": str(auth_mode),
        "install_mode": str(install_mode),
    }
    if home_map:
        policy["home_map"] = str(home_map)
    if p1_partial is not None:
        policy["p1_partial"] = bool(p1_partial)
    if home_pubkeys:
        policy["home_pubkeys"] = {str(k): str(v) for k, v in home_pubkeys.items()}
    if genesis_sha256:
        policy["genesis_sha256"] = str(genesis_sha256)
    if checkpoint_free:
        for ck_name, ck_val in (
            ("checkpoint_every_steps", checkpoint_every_steps),
            ("checkpoint_every_tokens", checkpoint_every_tokens),
            ("checkpoint_every_seconds", checkpoint_every_seconds),
            ("checkpoint_min_free_gib", checkpoint_min_free_gib),
            ("checkpoint_keep_count", checkpoint_keep_count),
        ):
            if int(ck_val or 0) != 0:
                raise ValueError(f"checkpoint_free=True forbids nonzero {ck_name}={ck_val!r}")
        policy["checkpoint_free"] = True
    else:
        if checkpoint_every_steps:
            policy["checkpoint_every_steps"] = int(checkpoint_every_steps)
        if checkpoint_every_tokens:
            policy["checkpoint_every_tokens"] = int(checkpoint_every_tokens)
        if checkpoint_every_seconds:
            policy["checkpoint_every_seconds"] = int(checkpoint_every_seconds)
        if checkpoint_min_free_gib:
            policy["checkpoint_min_free_gib"] = int(checkpoint_min_free_gib)
        if checkpoint_keep_count:
            policy["checkpoint_keep_count"] = int(checkpoint_keep_count)
    if outage:
        policy["outage"] = dict(outage)
    if expert_lane:
        from mesh.runtime.legacy_expert_profile import (
            scale_1k_expert_lane_config,
            signed_expert_lane_config,
        )

        # Profile selection is strictly by explicit RunObject parameter (never an env var on a launch host).
        selected_profile = "default" if expert_profile is None else str(expert_profile).strip().lower()
        if selected_profile in ("scale_1k", "scale-1k-expert-v1", "1k"):
            policy["expert_lane_config"] = scale_1k_expert_lane_config()
        else:
            policy["expert_lane_config"] = signed_expert_lane_config()
    return policy


def is_checkpoint_free(run: Mapping[str, Any] | None) -> bool:
    """True when the sealed run object selects checkpoint-free learners (no local training checkpoints)."""
    if not isinstance(run, Mapping):
        return False
    lth = run.get("legacy_trunk_home")
    return isinstance(lth, Mapping) and lth.get("checkpoint_free") is True


def optional(run: dict, *, allow_legacy_unmarked: bool = False) -> dict | None:
    """Validate ``trunk_authority`` / ``legacy_trunk_home`` when present on a RunObject or PolicyCopy."""
    if not isinstance(run, dict):
        return None
    has_auth = "trunk_authority" in run
    has_cfg = "legacy_trunk_home" in run
    if not has_auth:
        if has_cfg:
            raise _reject("legacy_trunk_home requires trunk_authority == 'legacy_home'")
        return None
    return validate(run, allow_legacy_unmarked=allow_legacy_unmarked)


def trunk_authority_of(run: dict) -> str | None:
    """Return the authenticated trunk_authority string, or None when unset."""
    if not isinstance(run, dict):
        raise _reject("run object must be a mapping")
    if "trunk_authority" not in run:
        if "legacy_trunk_home" in run:
            raise _reject("legacy_trunk_home requires trunk_authority == 'legacy_home'")
        return None
    validate(run)
    return str(run["trunk_authority"])


def legacy_trunk_home_enabled(run: dict) -> bool:
    """Return True iff the authenticated RunObject explicitly selects legacy_home."""
    return trunk_authority_of(run) == LEGACY_HOME


_SEALED_SCALE_FLAG_TO_ENV: tuple[tuple[str, str], ...] = (
    ("dynamic_roster", "MESH_TRUNK_DYNAMIC_ROSTER"),
    ("live_roster_rounds", "MESH_TRUNK_LIVE_ROSTER_ROUNDS"),
    ("fold_at_intake", "MESH_TRUNK_FOLD_AT_INTAKE"),
    ("paged_ingest", "MESH_TRUNK_PAGED_INGEST"),
    ("compact_record_stats", "MESH_TRUNK_COMPACT_RECORD_STATS"),
    ("guard_windows_live_only", "MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY"),
    ("dynamic_homes", "MESH_TRUNK_DYNAMIC_HOMES"),
    ("multi_fragment_poll", "MESH_TRUNK_MULTI_FRAGMENT_POLL"),
    ("streaming_intake_decode", "MESH_TRUNK_STREAMING_INTAKE_DECODE"),
    ("parallel_fragment_close", "MESH_TRUNK_PARALLEL_FRAGMENT_CLOSE"),
    ("commit_dedicated_channel", "MESH_TRUNK_COMMIT_DEDICATED_CHANNEL"),
    ("allow_ownerless_dynamic_roster", "MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER"),
    ("coverage_spread", "MESH_TRUNK_COVERAGE_SPREAD"),
    ("install_on_turn", "MESH_TRUNK_INSTALL_ON_TURN"),
    ("exact_publication", "MESH_TRUNK_EXACT_PUBLICATION"),
    ("router_delta", "MESH_TRUNK_ROUTER_DELTA"),
    ("publication_direct", "MESH_TRUNK_PUBLICATION_DIRECT"),
    ("skip_stale_pull", "MESH_TRUNK_SKIP_STALE_PULL"),
)
_SEALED_SCALE_INT_TO_ENV: tuple[tuple[str, str], ...] = (
    ("n_homes", "MESH_TRUNK_N_HOMES"),
    ("max_cohort_per_round", "MESH_TRUNK_MAX_COHORT_PER_ROUND"),
    ("close_workers", "MESH_TRUNK_CLOSE_WORKERS"),
    ("max_inc_per_learner_round", "MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND"),
    ("coverage_min_strata", "MESH_TRUNK_COVERAGE_MIN_STRATA"),
    ("publication_zstd_level", "MESH_TRUNK_PUBLICATION_ZSTD_LEVEL"),
    ("outer_arithmetic", "MESH_TRUNK_OUTER_ARITHMETIC"),
)
# Relay trunk intake caps a run may seal (bytes one learner may park for one round of one fragment; envelopes
# and bytes parked on one relay for one home). The launcher hands a sealed value to its relays as the variable
# the relay already reads. An UNSEALED key says nothing about the variable (the relay's defaults and an
# operator's own setting act as before), so these are not part of _SEALED_SCALE_INT_TO_ENV, whose unsealed
# keys must be absent or zero in the environment.
_SEALED_INTAKE_CAP_TO_ENV: tuple[tuple[str, str], ...] = (
    ("max_bytes_per_learner_round", "MESH_TRUNK_HOME_MAX_BYTES_PER_LEARNER_ROUND"),
    ("max_pending_envelopes", "MESH_TRUNK_HOME_MAX_PENDING_ENVELOPES"),
    ("max_pending_bytes", "MESH_TRUNK_HOME_MAX_PENDING_BYTES"),
)
SEALED_INTAKE_CAP_KEYS: tuple[str, ...] = tuple(k for k, _ in _SEALED_INTAKE_CAP_TO_ENV)
# The home's two memory caps a run may seal (see validate). The launcher hands a sealed value to its homes as
# the variable the home's loop already reads; an UNSEALED key says nothing about the variable, as with the
# intake caps. The floors keep a sealed cap above what the home's own readers of its record list look back
# over (a coverage rotation, the newest update) and above one round's offers of a large cohort.
_SEALED_HOME_MEMORY_CAP_TO_ENV: tuple[tuple[str, str], ...] = (
    ("max_retained_records", "MESH_TRUNK_MAX_RETAINED_RECORDS"),
    ("max_seen_offers", "MESH_TRUNK_MAX_SEEN_OFFERS"),
)
SEALED_HOME_MEMORY_CAP_KEYS: tuple[str, ...] = tuple(k for k, _ in _SEALED_HOME_MEMORY_CAP_TO_ENV)
SEALED_HOME_MEMORY_CAP_RANGE: dict[str, tuple[int, int]] = {
    "max_retained_records": (64, 1 << 20),
    "max_seen_offers": (4096, 1 << 28),
}
SEALED_INTAKE_CAP_MAX: dict[str, int] = {
    "max_bytes_per_learner_round": 1 << 36,
    "max_pending_envelopes": 1 << 24,
    "max_pending_bytes": 1 << 40,
}
# Integer keys whose environment variable must be absent or zero unless the key is sealed.
_SEALED_SCALE_INT_OFF_UNLESS_SEALED: tuple[str, ...] = ("publication_zstd_level", "outer_arithmetic")
_SEALED_SCALE_FLOAT_TO_ENV: tuple[tuple[str, str], ...] = (
    ("handoff_timeout_s", "MESH_TRUNK_HANDOFF_TIMEOUT_S"),
    ("tick_s", "MESH_TRUNK_TICK_S"),
    ("admission_poll_s", "MESH_TRUNK_ADMISSION_POLL_S"),
    ("fixed_round_clock_s", "MESH_TRUNK_FIXED_ROUND_CLOCK_S"),
    ("respawn_delay_s", "MESH_TRUNK_RESPAWN_DELAY_S"),
    ("learner_session_lease_s", "MESH_TRUNK_LEARNER_SESSION_LEASE_S"),
    ("initial_round_window_s", "MESH_TRUNK_INITIAL_ROUND_WINDOW_S"),
    ("quorum_hold_s", "MESH_TRUNK_QUORUM_HOLD_S"),
)
SEALED_SCALE_FLAG_KEYS: tuple[str, ...] = tuple(k for k, _ in _SEALED_SCALE_FLAG_TO_ENV)
SEALED_SCALE_INT_KEYS: tuple[str, ...] = tuple(k for k, _ in _SEALED_SCALE_INT_TO_ENV)
SEALED_SCALE_FLOAT_KEYS: tuple[str, ...] = tuple(k for k, _ in _SEALED_SCALE_FLOAT_TO_ENV)
# Opt-in keys whose value is a map. They derive NO environment variable: the processes that use them
# read the sealed run object (or are handed the sealed value by the launcher).
SEALED_SCALE_MAP_KEYS: tuple[str, ...] = ("trunk_swarm", "relay_egress_budget", "dist_mirrors", "sync_compact",
                                          "publication_grid", "publication_additive", "router_additive")
# Opt-in keys whose value is a name. They derive NO environment variable either.
SEALED_SCALE_NAME_KEYS: tuple[str, ...] = ("offer_coding", "publication_zstd_library")
# Opt-in keys that are a yes or no and that the HOME reads from the sealed run object (no environment variable).
SEALED_SCALE_HOME_FLAG_KEYS: tuple[str, ...] = ("publication_direct_fallback", "router_gate_bf16", "offers_stay_compact")
# Opt-in integer keys the LEARNER reads from the sealed policy (no environment variable).
SEALED_SCALE_LEARNER_INT_KEYS: tuple[str, ...] = ("offer_send_min_kbps",)
# Opt-in keys that are a yes or no and that the LEARNER reads from the sealed policy (no environment variable).
SEALED_SCALE_LEARNER_FLAG_KEYS: tuple[str, ...] = ("history_across_terms",)
# Relay storage keys: applied to the RELAY processes only, by the launcher. They are not part of
# sealed_scale_env: MESH_TRUNK_KEEP_BLOBS on a home or a learner is a pinned profile value.
_SEALED_RELAY_STORAGE_TO_ENV: tuple[tuple[str, str], ...] = (
    ("relay_keep_blobs", "MESH_TRUNK_KEEP_BLOBS"),
    ("relay_keep_absolutes", "MESH_TRUNK_KEEP_ABSOLUTES"),
    ("relay_keep_checkpoints", "MESH_TRUNK_KEEP_CHECKPOINTS"),
)
SEALED_RELAY_STORAGE_KEYS: tuple[str, ...] = tuple(k for k, _ in _SEALED_RELAY_STORAGE_TO_ENV) + ("relay_offer_copies",)
# Opt-in keys that are a yes or no and that the RELAY reads from the sealed run object (no environment variable).
SEALED_RELAY_FLAG_KEYS: tuple[str, ...] = ("relay_mirror_evict",)
# Opt-in integer keys that the RELAY reads from the sealed run object (no environment variable).
SEALED_RELAY_INT_KEYS: tuple[str, ...] = ("relay_offer_hold_s", "relay_offer_hold_max_mib")
DEFAULT_RELAY_OFFER_HOLD_MAX_MIB = 4096


def sealed_relay_offer_hold(run_or_policy: dict | None) -> tuple[int, int]:
    """(seconds, bytes) of the sealed offer hold of a relay; (0, 0) when none is sealed."""
    if not isinstance(run_or_policy, dict):
        return 0, 0
    pol = run_or_policy.get("legacy_trunk_home") if "legacy_trunk_home" in run_or_policy else run_or_policy
    if not isinstance(pol, dict) or type(pol.get("relay_offer_hold_s")) is not int or pol["relay_offer_hold_s"] <= 0:
        return 0, 0
    cap = pol.get("relay_offer_hold_max_mib")
    cap = int(cap) if type(cap) is int and cap > 0 else DEFAULT_RELAY_OFFER_HOLD_MAX_MIB
    return int(pol["relay_offer_hold_s"]), cap * 1024 * 1024


def sealed_relay_storage_env(run_or_policy: dict | None) -> dict[str, str]:
    """The relay environment the sealed relay storage keys select; empty when none is sealed."""
    if not isinstance(run_or_policy, dict):
        return {}
    pol = run_or_policy.get("legacy_trunk_home") if "legacy_trunk_home" in run_or_policy else run_or_policy
    if not isinstance(pol, dict):
        return {}
    out: dict[str, str] = {}
    for key, env in _SEALED_RELAY_STORAGE_TO_ENV:
        if key in pol and pol[key] is not None:
            out[env] = str(int(pol[key]))
    if "relay_offer_copies" in pol and pol["relay_offer_copies"] is not None:
        out["MESH_TRUNK_ENVELOPE_REPLICATE"] = "1" if bool(pol["relay_offer_copies"]) else "0"
    return out


def sealed_scale_env(run_or_policy: dict | None) -> dict[str, str]:
    """Derive trunk-scale home/learner switches and sealed profile timings
    strictly from sealed RunObject parameters.

    Returns an empty dict when none of the new behaviors are explicitly selected
    so legacy runs remain completely unchanged.
    """
    if not isinstance(run_or_policy, dict):
        return {}
    pol = run_or_policy.get("legacy_trunk_home") if "legacy_trunk_home" in run_or_policy else run_or_policy
    if not isinstance(pol, dict):
        return {}
    out: dict[str, str] = {}
    for key, env_name in _SEALED_SCALE_FLAG_TO_ENV:
        if key in pol:
            out[env_name] = "1" if bool(pol[key]) else "0"
    for key, env_name in _SEALED_SCALE_INT_TO_ENV:
        if key in pol and pol[key] is not None:
            out[env_name] = str(int(pol[key]))
    for key, env_name in _SEALED_SCALE_FLOAT_TO_ENV:
        if key in pol and pol[key] is not None:
            out[env_name] = str(float(pol[key]))
    for key, env_name in _SEALED_INTAKE_CAP_TO_ENV:
        if key in pol and pol[key] is not None:
            out[env_name] = str(int(pol[key]))
    for key, env_name in _SEALED_HOME_MEMORY_CAP_TO_ENV:
        if key in pol and pol[key] is not None:
            out[env_name] = str(int(pol[key]))
    return out


def verify_env_against_sealed_policy(run_or_policy: dict | None, env: dict[str, str] | object) -> list[str]:
    """Compare a process's environment against the sealed RunObject's trunk scale switches.

    Returns a list of human-readable mismatch errors (empty when consistent).
    """
    if not isinstance(run_or_policy, dict):
        return []
    pol = run_or_policy.get("legacy_trunk_home") if "legacy_trunk_home" in run_or_policy else run_or_policy
    if not isinstance(pol, dict):
        return []
    mismatches: list[str] = []

    def _norm_bool(raw: str | None) -> str | None:
        if raw is None or not str(raw).strip():
            return None
        s = str(raw).strip().lower()
        if s in ("1", "true", "yes", "on"):
            return "1"
        if s in ("0", "false", "no", "off"):
            return "0"
        return s

    for key, env_name in _SEALED_SCALE_FLAG_TO_ENV:
        actual = _norm_bool(env.get(env_name))
        if key in pol:
            want = "1" if bool(pol[key]) else "0"
            if actual != want:
                mismatches.append(f"{env_name}: sealed={want} (from {key}={pol[key]!r}), env={env.get(env_name)!r}")
        else:
            # Unselected in sealed RunObject: fail closed if env attempts to enable it
            if actual == "1":
                mismatches.append(f"{env_name}: not sealed in RunObject (default 0), env={env.get(env_name)!r}")
    for key, env_name in _SEALED_SCALE_INT_TO_ENV:
        actual_i = str(env.get(env_name, "") or "").strip()
        if key in pol and pol[key] is not None:
            want_i = str(int(pol[key]))
            if not actual_i:
                mismatches.append(f"{env_name}: sealed={want_i}, env missing")
            elif actual_i != want_i:
                mismatches.append(f"{env_name}: sealed={want_i}, env={actual_i!r}")
        else:
            if actual_i and actual_i != "0":
                mismatches.append(f"{env_name}: not sealed in RunObject (default 0), env={actual_i!r}")
    for key, env_name in _SEALED_INTAKE_CAP_TO_ENV + _SEALED_HOME_MEMORY_CAP_TO_ENV:
        if key in pol and pol[key] is not None:
            want_c = str(int(pol[key]))
            actual_c = str(env.get(env_name, "") or "").strip()
            if not actual_c:
                mismatches.append(f"{env_name}: sealed={want_c}, env missing")
            elif actual_c != want_c:
                mismatches.append(f"{env_name}: sealed={want_c}, env={actual_c!r}")
    for key, env_name in _SEALED_SCALE_FLOAT_TO_ENV:
        raw_a = str(env.get(env_name, "") or "").strip()
        if key in pol and pol[key] is not None:
            want_f = float(pol[key])
            if not raw_a:
                mismatches.append(f"{env_name}: sealed={want_f}, env missing")
            else:
                try:
                    if abs(float(raw_a) - want_f) > 1e-6:
                        mismatches.append(f"{env_name}: sealed={want_f}, env={raw_a!r}")
                except ValueError:
                    mismatches.append(f"{env_name}: sealed={want_f}, env={raw_a!r}")
        else:
            if raw_a:
                mismatches.append(f"{env_name}: not sealed in RunObject, env={raw_a!r}")
    return mismatches


def _resolve_control_pubkey_for_run_object(ro_path, env: dict[str, str] | object | None = None) -> bytes | None:
    """Resolve trusted 32-byte control-service Ed25519 pubkey for verifying ``run-object.cbor``.

    Never reads a trust key from the run object's own directory (``ro_path.parent``),
    so an attacker who can replace ``run-object.cbor`` cannot also replace the key
    beside it. Keys must come from pinned env vars/args or a separate ``keys/`` or
    ``trust/`` directory outside the run-object directory.
    """
    import json as _json
    from pathlib import Path

    env_map = os.environ if env is None else env
    for hex_var in ("MESH_CONTROL_SERVICE_PUBKEY_HEX", "MESH_TRUNK_CONTROL_PUBKEY_HEX"):
        raw_hex = str(env_map.get(hex_var, "") or "").strip()
        if raw_hex:
            b = bytes.fromhex(raw_hex)
            if len(b) == 32:
                return b
    for file_var in ("MESH_CONTROL_PUBKEY_FILE", "MESH_TRUNK_CONTROL_PUBKEY_PATH"):
        pub_file = str(env_map.get(file_var, "") or "").strip()
        if pub_file:
            p = Path(pub_file)
            if p.is_file():
                raw = p.read_bytes()
                if len(raw) == 32:
                    return raw
                b = bytes.fromhex(raw.decode("utf-8").strip())
                if len(b) == 32:
                    return b

    rp = Path(ro_path).resolve()
    cert_path = rp.parent / "control-service-cert.cbor"

    # Pinned root public key from env -> verify control-service-cert.cbor against it.
    pinned_root: bytes | None = None
    root_hex = str(env_map.get("MESH_ROOT_PUBKEY_HEX", "") or "").strip()
    if root_hex:
        b = bytes.fromhex(root_hex)
        if len(b) == 32:
            pinned_root = b
    if pinned_root is None:
        root_file = str(env_map.get("MESH_ROOT_PUBKEY_FILE", "") or "").strip()
        if root_file and Path(root_file).is_file():
            raw = Path(root_file).read_bytes()
            pinned_root = raw if len(raw) == 32 else bytes.fromhex(raw.decode("utf-8").strip())
            if len(pinned_root) != 32:
                pinned_root = None
    if pinned_root is not None and cert_path.is_file():
        from mesh.wire import cbor as _cbor, envelope as _env
        verified_cert = _env.verify("control-service-cert", cert_path.read_bytes(), pinned_root)
        cert_body = _cbor.decode(verified_cert.body_bytes)
        pk = cert_body.get("subject_pubkey") or cert_body.get("control_service_pubkey")
        if isinstance(pk, (bytes, bytearray)) and len(pk) == 32:
            return bytes(pk)

    auth_file = str(env_map.get("MESH_TRUNK_AUTH_FILE", "") or "").strip()
    if auth_file:
        ap = Path(auth_file).resolve()
        # Refuse an auth file sitting inside the run-object's own directory.
        if ap.is_file() and ap.parent != rp.parent:
            try:
                doc = _json.loads(ap.read_text(encoding="utf-8"))
                c_hex = str(doc.get("control_service_pubkey_hex", "") or "").strip()
                if c_hex:
                    b = bytes.fromhex(c_hex)
                    if len(b) == 32:
                        return b
            except Exception:
                pass

    # Separate work-dir keys/ directory outside rp.parent (never rp.parent itself).
    for cand in (
        rp.parent.parent / "keys" / "control-service.pub",
        rp.parent.parent.parent / "keys" / "control-service.pub",
    ):
        if cand.is_file() and cand.resolve().parent != rp.parent:
            raw = cand.read_bytes()
            if len(raw) == 32:
                return raw
            try:
                b = bytes.fromhex(raw.decode("utf-8").strip())
                if len(b) == 32:
                    return b
            except Exception:
                pass
    if cert_path.is_file():
        for root_cand in (
            rp.parent.parent / "trust" / "root.pub",
            rp.parent.parent / "keys" / "root.pub",
        ):
            if root_cand.is_file() and root_cand.resolve().parent != rp.parent:
                root_raw = root_cand.read_bytes()
                root_pub = root_raw if len(root_raw) == 32 else bytes.fromhex(root_raw.decode("utf-8").strip())
                if len(root_pub) == 32:
                    from mesh.wire import cbor as _cbor, envelope as _env
                    verified_cert = _env.verify("control-service-cert", cert_path.read_bytes(), root_pub)
                    cert_body = _cbor.decode(verified_cert.body_bytes)
                    pk = cert_body.get("subject_pubkey") or cert_body.get("control_service_pubkey")
                    if isinstance(pk, (bytes, bytearray)) and len(pk) == 32:
                        return bytes(pk)
    return None


def verify_run_object_file(
    ro_path,
    *,
    control_pubkey: bytes | None = None,
    env: dict[str, str] | object | None = None,
) -> dict:
    """Read, signature-verify, and schema-decode a signed ``run-object.cbor`` file (fail-closed)."""
    from pathlib import Path
    from mesh.control import schema as _S
    from mesh.wire import envelope as _env

    rp = Path(ro_path)
    raw = rp.read_bytes()
    ctrl_pub = control_pubkey if control_pubkey is not None else _resolve_control_pubkey_for_run_object(rp, env=env)
    if ctrl_pub is None or len(ctrl_pub) != 32:
        raise DynError(
            D.CERT_INVALID,
            f"refusing unsigned run-object {str(rp)!r}: trusted control_service_pubkey unavailable",
        )
    verified = _env.verify("run-object", raw, ctrl_pub)
    return _S.RUN_OBJECTS.decode(verified.body_bytes)
