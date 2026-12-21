"""Explicit fresh-run contract, shared by generator, trainer and syncer homes.

This profile is opt-in. Legacy runs keep their existing configuration. Density
release is an explicit home API operation after launch, never a local schedule.
Optimizer choices are bounded engineering choices, not a learning-quality proof.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Mapping

# KAPPA (reports/kappa_plan/KAPPA_PLAN.md): v4 = v3 with a lower rda trunk density, because kappa's smaller accumulation
# syncs ~4x as often per token (~2x per hour: reports/kappa_plan/BANDWIDTH.md). PENDING (plan rule D3, applied from
# production_start044/kappa_pending.json): the two values below are the ONLY kappa-specific pins; the rest is v3 byte-for-byte.
KAPPA_TRUNK_DENSITY = '0.125'             # rda class (theta v3: 0.185 flat); owner 2026-09-28: 12.5% (not the 6.25% default)
KAPPA_TRUNK_SENSITIVE_DENSITY = '0.125'    # avg class: embed/head/scalars; = theta (design ruling 2026-09-04: 0.125)
PROFILE = 'eight-bee-successor-v4'
# Theta (gen 51fb20260927b137) runs v3 on its frozen v20 tree; v3 stays a validatable profile with ITS pins and ITS
# fingerprint (2430eee4..., the value on theta's lease wire), exactly as v2 was kept for delta.
LEGACY_PROFILE_V3 = 'eight-bee-successor-v3'
LEGACY_V3_COMMON = {'MESH_TRUNK_DENSITY_SCHEDULE': '0:0.185', 'MESH_TRUNK_SENSITIVE_DENSITY': '0.125'}
# The live delta fleet runs v2 (Review review, important 2): its homes and boxes must load this code
# without a crash or a density change, so v2 stays a validatable profile with ITS pins (density
# 0:0.125, no epsilon box flags) and ITS fingerprint (the value on the delta lease wire).
LEGACY_PROFILE_V2 = 'eight-bee-successor-v2'
LEGACY_V2_COMMON = {'MESH_TRUNK_DENSITY_SCHEDULE': '0:0.125', 'MESH_TRUNK_SENSITIVE_DENSITY': '0.125'}
EPSILON_BOX_KEYS = ('MESH_MUON_SR_WRITEBACK', 'MESH_NONFINITE_GUARD')   # v3-only box pins (NEXT.md section 11)
COMMON = {
    'MESH_SUCCESSOR_PROFILE': PROFILE,
    'MESH_CHECKPOINT_WALL_CLOCK': '1',
    'MESH_CHECKPOINT_RELAYS': 'relay_a,relay_b,relay_c,relay_d',
    'MESH_TRUNK_FRAGMENTS': '24',
    'MESH_TRUNK_H': '24',
    'MESH_TRUNK_TAU': '2',
    'MESH_TRUNK_MEMORY': 'candidate',
    'MESH_TRUNK_RADIAL_TARGET': 'sent',
    'MESH_TRUNK_RDA_CAP_REF': 'qbar',
    'MESH_TRUNK_RDA_AMP': '1.5:1.5@64',
    'MESH_TRUNK_OUTER_LR': '0.7',
    'MESH_TRUNK_WEIGHT_QUALITY_EXP': '0.0',
    'MESH_TRUNK_RDA': 'rda',
    'MESH_TRUNK_DEBT_LANE': '1',
    'MESH_TRUNK_DEBT_DENSITY_RATIO': '0.25',
    'MESH_TRUNK_DEBT_OFFER_SCALE': '1.0',
    'MESH_TRUNK_EF_BETA': '1.0',
    'MESH_TRUNK_EXCESS_DEBT_DAMPING': 'auto',
    # The genesis EF transient is not a steady-state debt baseline. Track
    # completed rounds (~6.6-round half-life) while retaining causal spike
    # damping, alignment gating, and the momentum/combined-staleness caps.
    'MESH_TRUNK_R0_TRACK_ALPHA': '0.1',
    # Flat and sealed (v3/theta: NEXT.md section 2, 18.5% / 12.5%; v4/kappa: the KAPPA_* values above); live changes go
    # through the runtime_controls `density` entry (ops/fleet/push_runtime_controls.py set --density).
    'MESH_TRUNK_DENSITY_SCHEDULE': '0:' + KAPPA_TRUNK_DENSITY,
    'MESH_TRUNK_SENSITIVE_DENSITY': KAPPA_TRUNK_SENSITIVE_DENSITY,
    'MESH_TRUNK_DENSITY_POLICY': '1',
    'MESH_TRUNK_PUBLICATION_RESIDUAL': '1',
    'MESH_TRUNK_DECLARE_NOMINAL': '1',
    'MESH_TRUNK_KEEP_BLOBS': '8',
    'MESH_TRUNK_REWARM_STEPS': '24',
    'MESH_TRUNK_HYDRATE_MBPS': '24',
    'MESH_TRUNK_DEBT_MAX_AGE': '16',
    'MESH_TRUNK_DEBT_LEAK_THRESHOLD': '3.0',
    'MESH_TRUNK_DEBT_LEAK_DECAY': '0.9',
    'MESH_TRUNK_DEBT_LEAK_AFTER': '10',
}
BOX = {
    'MESH_SAVE_EVERY': '0',
    'MESH_MODEL_EXPORT_CENSUS': '1',
    'MESH_FINAL_MODEL_EXPORT': '1',
    'MESH_FINAL_EXPORT_TIMEOUT_S': '0',
    'MESH_TRUNK_SYNCER': '1',
    'MESH_TRUNK_NODE_GRAD_SYNC': '1',
    # NEXT.md section 11 (T4): stochastic-rounded Muon writeback with fused decay; one box-wide
    # finite decision before optimizer/evidence writes. Readers default to 0 (legacy bytes).
    'MESH_MUON_SR_WRITEBACK': '1',
    'MESH_NONFINITE_GUARD': '1',
    'MESH_SYNCED_CLIP_FIREWALL': '1',
    'MESH_CANONICAL_GLOBAL_CLIP': '0',
    'MESH_TRUNK_ANCHOR_WINDOWS': '1',
    'MESH_TRUNK_FOLD_ON_INSTALL': '1',
    'MESH_TRUNK_SCHEDULE_BY_VERSION': '1',
    'MESH_TRUNK_FRAGMENT_HYDRATE': '1',
    'MESH_TRUNK_POLL_WORKERS': '4',
    'MESH_TRUNK_HYDRATE_WORKERS': '2',
    'MESH_TIER1_CONSENSUS_EVERY': '0',
    'MESH_FEDERATED_RELORA_NODE_PREREDUCE': '1',
    'MESH_FEDERATED_RELORA_PREREDUCE_WORKER': '1',
    'MESH_PREREDUCE_INITIAL_TAIL_EF': '1',
    'MESH_FEDERATED_RELORA_VERIFY_RESUME_STATE': '1',
    'MESH_PX_TREE_OBSERVER_REANCHOR': '1',
    'MESH_INDEXER_BUNDLE': '1',
    'MESH_INDEXER_FAA': '1',
    # Bootstrap estimate reported for start019, decimal bytes (not a new local
    # measurement). 1.1 growth + 8 GiB reserve requires about 110.890 decimal GB.
    # Live admission and later measured complete cuts remain authoritative.
    'MESH_CHECKPOINT_INITIAL_WAVE_BYTES': '93000000000',
    'MESH_CHECKPOINT_GROWTH_FACTOR': '1.1',
    'MESH_CHECKPOINT_RESERVE_BYTES': '8589934592',
    'MESH_CHECKPOINT_BACKGROUND_ARCHIVE': '1',
    'MESH_FAST_SHARD_COMPACT': '1',
    'MESH_CHECKPOINT_ARCHIVE_WORKERS': '2',
    'MESH_INDEXER_FAA_EVERY': '16',
    'MESH_INDEXER_FAA_WIRE': 'int8',
    'MESH_INDEXER_FAA_UPLOAD_MBPS': '1.2',   # inert: uploads are never paced (indexer_faa_transport); pinned for the fingerprint
    'MESH_INDEXER_FAA_DOWNLOAD_MBPS': '4',
    'MESH_INDEXER_FAA_CHUNK_BYTES': '65536',
    'MESH_INDEXER_FAA_JITTER_S': '3',
    'MESH_INDEXER_FAA_UPLOAD_TIMEOUT_S': '90',
    'MESH_INDEXER_FAA_DOWNLOAD_TIMEOUT_S': '60',
    'MESH_INDEX_FREEZE': '0',
    'MESH_INDEXER_BUNDLE_MAX_LOCAL_AGE': '128',
    'MESH_PX_GDN2_CSRDA': '1',
    'MESH_GDN2_SCALAR_ALL_NODES': '1',
    'MESH_GDN2_SCALAR_SYNC': 'trunk_avg',
    'MESH_COMPLETE_ITERATION_TIMING': '1',
    'MESH_JOIN_VERSION_CLOCK': '1',
    # 2026-09-09 (start023, user decision): a STATIC base count -- floor==max; live-adjustable through
    # runtime_controls accum_freeze only. 30 let the aligner float 24..30; it collapsed six boxes to 1-2 on start022.
    # 2026-09-12 (start024 v12, user decision): 24 -> 20, 'slightly smaller accum since we're so far past critical batch'.
    'MESH_ACCUM_ALIGN_MAX': '20',
    'MESH_ACCUM_ALIGN_FLOOR': '20',
    'MESH_ACCUM_ALIGN_MAX_CHANGE': '1',
    'MESH_ACCUM_ALIGN_HYSTERESIS': '0.03',
    # start024 v12 (USER 2026-09-12): the pacing model's reference step = fixed + reference_accum x micro; follows the sealed accum 20
    'MESH_TRUNK_PACING_REFERENCE_ACCUM': '20',
    'MESH_FLEET_CHECKPOINT_DEADLINE_S': '21600',
    'MESH_PX_FAMILY_WINDOW_GDN2_SCALARS': '8',
    'MESH_PX_TREE_WIRE_DTYPE': 'f32',
    'MESH_PX_TREE_FRAGMENTS': '1',
    'MESH_TERNARY_24': '1',
    'MESH_TERNARY_24_WIRE': '1',
    'MESH_SPARSE_FP4': '0',
}
HOME = {
    'MESH_GDN2_SCALAR_SYNC': 'trunk_avg',
    'MESH_TRUNK_HOME_PULL_WORKERS': '3',
    'MESH_TRUNK_DEADLINE_PARTICIPATION': '1',
    'MESH_TRUNK_ANCHORED_DUE': '1',
    'MESH_TRUNK_STEP_S_TARGET': '0',
    'MESH_TRUNK_PACING_CAPACITY': '1',
    # start024 v12 (USER 2026-09-12): the pacing model's reference step = fixed + reference_accum x micro; follows the sealed accum 20
    'MESH_TRUNK_PACING_REFERENCE_ACCUM': '20',
    'MESH_TRUNK_PACING_QUANTILE': '0.25',
}
# Pin every parsed numerical/configuration default, not only the experiment
# overrides. This prevents an inherited momentum knob escaping the hash.
from dataclasses import fields
from .merge import SyncerConfig, _ENV_SPECIAL
for _field in fields(SyncerConfig):
    # D5 is sealed in each version record, not in the legacy profile contract.
    # Adding it here would change the v2/v3/v4 lease fingerprints.
    if _field.name == 'outer_momentum_rule':
        continue
    # Sealed in the run object and pinned in each version record, like D5: not a profile pin.
    if _field.name == 'outer_arithmetic':
        continue
    _key = _ENV_SPECIAL.get(_field.name, 'MESH_TRUNK_' + _field.name.upper())
    _value = str(int(_field.default)) if isinstance(_field.default, bool) else str(_field.default)
    COMMON.setdefault(_key, _value)
COMMON['MESH_TRUNK_CLOSE_BUDGET'] = 'period+90'
from .syncer import SyncerLoopConfig, _LOOP_ENV
# Opt-in loop experiments must not change the sealed HOME profile tables.
_HOME_PIN_EXCLUSIONS = {
    'MESH_TRUNK_SMALL_FLEET_COHORT',
    'MESH_TRUNK_DYNAMIC_ROSTER',
    'MESH_TRUNK_EVICT_SILENT_PERIODS',
    'MESH_TRUNK_LIVE_ROSTER_ROUNDS',
    'MESH_TRUNK_FOLD_AT_INTAKE',
    'MESH_TRUNK_PAGED_INGEST',
    'MESH_TRUNK_COMPACT_RECORD_STATS',
    'MESH_TRUNK_DYNAMIC_HOMES',
    'MESH_TRUNK_MAX_RETAINED_RECORDS',
    'MESH_TRUNK_MAX_SEEN_OFFERS',
    'MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY',
    'MESH_TRUNK_INGEST_MAX_PAGES',
    'MESH_TRUNK_INGEST_MAX_ENVELOPES',
    'MESH_TRUNK_INGEST_MAX_BYTES',
    'MESH_TRUNK_INGEST_TIME_BUDGET_S',
    'MESH_TRUNK_INTAKE_DECODE_WORKERS',
    'MESH_TRUNK_MAX_COHORT_PER_ROUND',
    'MESH_TRUNK_FIXED_ROUND_CLOCK_S',
    'MESH_TRUNK_STREAMING_INTAKE_DECODE',
    'MESH_TRUNK_PARALLEL_FRAGMENT_CLOSE',
    'MESH_TRUNK_CLOSE_WORKERS',
    'MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER',
    'MESH_TRUNK_COVERAGE_SPREAD',
    'MESH_TRUNK_COVERAGE_MIN_STRATA',
    'MESH_TRUNK_INITIAL_ROUND_WINDOW_S',
    'MESH_TRUNK_QUORUM_HOLD_S',
    'MESH_TRUNK_INSTALL_ON_TURN',
    'MESH_TRUNK_EXACT_PUBLICATION',
    'MESH_TRUNK_ROUTER_DELTA',
    'MESH_TRUNK_PUBLICATION_DIRECT',
    'MESH_TRUNK_SKIP_STALE_PULL',
    'MESH_TRUNK_PUBLICATION_ZSTD_LEVEL',
}
for _field in fields(SyncerLoopConfig):
    _key = _LOOP_ENV.get(_field.name)
    if _key and _key not in COMMON and _key not in _HOME_PIN_EXCLUSIONS:
        _value = str(int(_field.default)) if isinstance(_field.default, bool) else str(_field.default)
        HOME.setdefault(_key, _value)
# Terminal drain is an opt-in operational override, not a sealed profile pin.
# Keep legacy lease fingerprints and home boot validation unchanged.
HOME.pop('MESH_TRUNK_TERMINAL_DRAIN', None)
HOME.pop('MESH_TRUNK_TERMINAL_DRAIN_WAIT_S', None)
HOME['MESH_TRUNK_CLOSE_GAP_FACTOR'] = '0.9'
HOME['MESH_TRUNK_CKPT_MIN_REPLICAS'] = '2'
BOX.update({
    'MESH_ACCUM_ALIGN': '1',
    'MESH_INDEXER_BUNDLE_LEASE_TTL_S': '120',
    'MESH_INDEXER_BUNDLE_FAILOVER_GRACE_S': '600',
})


def validate_runtime_changes(changes, env=None):
    env = os.environ if env is None else env
    if not env.get('MESH_SUCCESSOR_PROFILE'):
        return
    expected = SyncerConfig.from_env(pins('home', profile=env.get('MESH_SUCCESSOR_PROFILE', PROFILE)))
    mismatches = {key: value for key, value in changes.items()
                  if not hasattr(expected, key) or value != getattr(expected, key)}
    if mismatches:
        raise ValueError('successor configuration is pinned; use a new qualified profile: '
                         + ', '.join(sorted(mismatches)))



# Sealed multi-phase schedule (NEXT_STAGES_PROGRAM.md WP C, PHASE_TRANSITION.md 2.9): a phase's accumulation
# pin (MESH_ACCUM_PIN, the phase-table key of mesh/data/phase_table.PHASE_ENV_KEYS) decides the aligner pins
# (floor == max) and the pacing model's reference accumulation on boxes AND homes. The profile's own literal
# (20) is what a release without a phase table seals, byte-identical to before; the profile fingerprint does
# not change with the pin (the pin is sealed per phase in the release, never a new qualified profile).
ACCUM_PIN_ENV = 'MESH_ACCUM_PIN'
ACCUM_PIN_KEYS = ('MESH_ACCUM_ALIGN_MAX', 'MESH_ACCUM_ALIGN_FLOOR', 'MESH_TRUNK_PACING_REFERENCE_ACCUM')
# Staged batching (--batch-ramp-stages; WP13 launch blocker 2026-09-14): a sealed static pin (floor == max) clamps
# every stage crossing on the fleet, so a staged release seals a RANGE instead: MESH_ACCUM_RANGE="lo:hi" with
# lo = the first stage's count (20) and hi = the full count (80). pins() then seals FLOOR=lo, MAX=hi and the pacing
# reference at the accum pin (else lo); validate() reproduces it. Equal bounds are refused: that is the static pin.
ACCUM_RANGE_ENV = 'MESH_ACCUM_RANGE'
# Checkpoint budget (Review round-8 P1, 2026-09-14): a release generated with --checkpoint-budget seals every owner's
# measured INITIAL_WAVE allowance (ops/fleet/checkpoint_budget.node_env) instead of the profile literal; the wrapper
# declares it in MESH_CHECKPOINT_INITIAL_WAVE_SEALED and pins()/validate() require MESH_CHECKPOINT_INITIAL_WAVE_BYTES
# to equal that declaration. Absent = the legacy literal (no budget), byte-identical to before.
INITIAL_WAVE_ENV = 'MESH_CHECKPOINT_INITIAL_WAVE_SEALED'
INITIAL_WAVE_KEY = 'MESH_CHECKPOINT_INITIAL_WAVE_BYTES'


def initial_wave_of(env: Mapping[str, str] | None = None) -> int | None:
    """The sealed initial-wave allowance of ``env`` (None when the env carries none = the profile literal)."""
    env = os.environ if env is None else env
    raw = str(env.get(INITIAL_WAVE_ENV, '') or '').strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f'{INITIAL_WAVE_ENV}={raw!r} is not an integer') from None
    if value < 1:
        raise ValueError(f'{INITIAL_WAVE_ENV} must be >= 1, got {value}')
    return value


def initial_wave_expected(env: Mapping[str, str] | None = None) -> str:
    """What MESH_CHECKPOINT_INITIAL_WAVE_BYTES must be in ``env``: the sealed allowance, else the profile literal."""
    sealed = initial_wave_of(env)
    return str(sealed) if sealed is not None else BOX[INITIAL_WAVE_KEY]


def accum_range_of(env: Mapping[str, str] | None = None) -> tuple[int, int] | None:
    """The sealed staged accumulation range of ``env`` (None when the env carries none)."""
    env = os.environ if env is None else env
    raw = str(env.get(ACCUM_RANGE_ENV, '') or '').strip()
    if not raw:
        return None
    lo_s, sep, hi_s = raw.partition(':')
    try:
        lo, hi = int(lo_s), int(hi_s)
    except ValueError:
        raise ValueError(f'{ACCUM_RANGE_ENV}={raw!r} is not lo:hi') from None
    if not sep or lo < 1 or hi < 1:
        raise ValueError(f'{ACCUM_RANGE_ENV}={raw!r} must be lo:hi with both >= 1')
    if lo >= hi:
        raise ValueError(f'{ACCUM_RANGE_ENV}={raw!r}: a staged run needs floor < max (equal bounds are the static pin '
                         'that clamps every stage crossing)')
    return lo, hi


def staged_accum_range(stages_text: str, full_accum: int) -> tuple[int, int]:
    """The range a staged launch must seal, from its ``--batch-ramp-stages`` text ('100e9:20,600e9:40') and
    ``--grad-accum-steps`` (the full count): (first stage count, full count)."""
    counts = []
    for item in str(stages_text).split(','):
        item = item.strip()
        if not item:
            continue
        _tokens, sep, accum = item.partition(':')
        if not sep:
            raise ValueError(f'--batch-ramp-stages entry {item!r} must be tokens:accum')
        counts.append(int(accum))
    if not counts:
        raise ValueError('staged_accum_range needs at least one stage')
    full = int(full_accum)
    if any(c < 1 for c in counts) or full < 1 or counts != sorted(counts) or full < counts[-1]:
        raise ValueError(f'stage counts {counts} must be nondecreasing and <= the full count {full}')
    if counts[0] == full:
        raise ValueError(f'stage counts {counts} and the full count {full} are equal: not a staged run')
    return counts[0], full


def staged_bounds_from_swaps(swaps: Mapping[str, str]) -> tuple[int, int] | None:
    """The (floor, max) a wrapper's argv swaps require: None without ``--batch-ramp-stages``."""
    stages = str(swaps.get('--batch-ramp-stages', '') or '').strip()
    if not stages:
        return None
    return staged_accum_range(stages, int(swaps.get('--grad-accum-steps', '0') or 0))


def accum_pin_of(env: Mapping[str, str] | None = None) -> int | None:
    """The sealed phase accumulation pin of ``env`` (None when the env carries no phase table)."""
    env = os.environ if env is None else env
    raw = str(env.get(ACCUM_PIN_ENV, '') or '').strip()
    if not raw:
        return None
    try:
        pin = int(raw)
    except ValueError:
        raise ValueError(f'{ACCUM_PIN_ENV}={raw!r} is not an integer') from None
    if pin < 1:
        raise ValueError(f'{ACCUM_PIN_ENV} must be >= 1, got {pin}')
    return pin


def profile_tables(profile: str = PROFILE) -> tuple[dict, dict, dict]:
    """(common, box, home) pin tables of ``profile``: the current profile (v4, kappa), the legacy v3 tables (this
    code's tables with theta's densities, byte-for-byte what theta sealed) or the legacy v2 tables (additionally minus the
    v3 box changes, byte-for-byte what the delta fleet sealed)."""
    if profile == PROFILE:
        return COMMON, BOX, HOME
    if profile == LEGACY_PROFILE_V3:
        return {**COMMON, 'MESH_SUCCESSOR_PROFILE': LEGACY_PROFILE_V3, **LEGACY_V3_COMMON}, BOX, HOME
    if profile == LEGACY_PROFILE_V2:
        common = {**COMMON, 'MESH_SUCCESSOR_PROFILE': LEGACY_PROFILE_V2, **LEGACY_V2_COMMON}
        box = {k: v for k, v in BOX.items() if k not in EPSILON_BOX_KEYS}
        return common, box, HOME
    raise ValueError(f'unknown successor profile {profile!r}')


def pins(role: str, *, accum_pin: int | None = None, accum_range: tuple[int, int] | None = None,
         initial_wave_bytes: int | None = None, profile: str = PROFILE) -> dict[str, str]:
    """The sealed env of ``role``; ``accum_pin`` (a phase's accumulation) re-pins ACCUM_PIN_KEYS;
    ``accum_range`` (a staged run) seals FLOOR=lo and MAX=hi on top (the pacing reference stays the pin, else lo);
    ``initial_wave_bytes`` (a checkpoint budget) seals the owner's INITIAL_WAVE allowance in place of the literal."""
    if role not in ('box', 'home'):
        raise ValueError('successor role must be box or home')
    common, box, home = profile_tables(profile)
    out = {**common, **(box if role == 'box' else home)}
    if initial_wave_bytes is not None:
        if int(initial_wave_bytes) < 1:
            raise ValueError(f'initial_wave_bytes must be >= 1, got {initial_wave_bytes}')
        if INITIAL_WAVE_KEY in out:
            out[INITIAL_WAVE_KEY] = str(int(initial_wave_bytes))
    if accum_pin is not None:
        pin = int(accum_pin)
        if pin < 1:
            raise ValueError(f'accum_pin must be >= 1, got {pin}')
        for key in ACCUM_PIN_KEYS:
            if key in out:
                out[key] = str(pin)
    if accum_range is not None:
        lo, hi = int(accum_range[0]), int(accum_range[1])
        if lo < 1 or lo >= hi:
            raise ValueError(f'accum_range must be (lo, hi) with 1 <= lo < hi, got {accum_range!r}')
        if 'MESH_ACCUM_ALIGN_FLOOR' in out:
            out['MESH_ACCUM_ALIGN_FLOOR'] = str(lo)
        if 'MESH_ACCUM_ALIGN_MAX' in out:
            out['MESH_ACCUM_ALIGN_MAX'] = str(hi)
        if accum_pin is None and 'MESH_TRUNK_PACING_REFERENCE_ACCUM' in out:
            out['MESH_TRUNK_PACING_REFERENCE_ACCUM'] = str(lo)
    return out


def fingerprint(profile: str = PROFILE) -> str:
    common, box, home = profile_tables(profile)
    return hashlib.sha256(json.dumps(
        {'common': common, 'box': box, 'home': home}, sort_keys=True
    ).encode()).hexdigest()


def expected_config_sha256(env: Mapping[str, str] | None = None) -> str:
    """The successor config sha this host presents on the lease wire, requires on head
    probes and signs/verifies terminal records with (review r2 I1): the fingerprint of the
    profile ITS env names (a delta v2 box/home keeps v2's sha), else the sha the relay overlay
    sealed (MESH_SUCCESSOR_CONFIG_SHA256: relays carry no profile), else this code's profile."""
    env = os.environ if env is None else env
    profile = str(env.get('MESH_SUCCESSOR_PROFILE', '') or '')
    if profile:
        return fingerprint(profile)
    sealed = str(env.get('MESH_SUCCESSOR_CONFIG_SHA256', '') or '').strip()
    return sealed or fingerprint()


def validate(role: str, env: Mapping[str, str] | None = None) -> dict:
    env = os.environ if env is None else env
    profile = env.get('MESH_SUCCESSOR_PROFILE', '')
    if not profile:
        return {}
    profile_tables(profile)   # ValueError for an unknown profile
    rule = env.get('MESH_OUTER_MOMENTUM_RULE', 'gated')
    if rule not in ('gated', 'force_apply_0.9_capped'):
        raise ValueError(f'MESH_OUTER_MOMENTUM_RULE invalid: {rule!r}')
    accum_pin = accum_pin_of(env)
    accum_range = accum_range_of(env)
    initial_wave = initial_wave_of(env)
    expected_pins = pins(role, accum_pin=accum_pin, accum_range=accum_range,
                         initial_wave_bytes=initial_wave, profile=profile)
    if (
        role == 'home'
        and env.get('MESH_TRUNK_AUTO_LEARNERS', '').strip().lower() in ('1', 'true', 'yes', 'on')
        and (
            bool(str(env.get('MESH_OPEN_ADMISSION_ETCD_ENDPOINTS', '') or '').strip())
            or env.get('MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS', '').strip().lower() in ('1', 'true', 'yes', 'on')
        )
    ):
        expected_pins = dict(expected_pins)
        expected_pins['MESH_TRUNK_AUTO_LEARNERS'] = env.get('MESH_TRUNK_AUTO_LEARNERS')
        if (
            env.get('MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS', '').strip().lower() in ('1', 'true', 'yes', 'on')
            and env.get('MESH_TRUNK_QUORUM_OWNERS') == '0'
        ):
            expected_pins['MESH_TRUNK_QUORUM_OWNERS'] = '0'
            _auto_mtps = str(env.get('MESH_TRUNK_AUTO_LEARNER_MAX_TOKENS', '') or '').strip()
            if _auto_mtps.isdigit() and int(_auto_mtps) > 0:
                expected_pins['MESH_TRUNK_AUTO_LEARNER_MAX_TOKENS'] = _auto_mtps
    mismatch = {k: {'expected': v, 'actual': env.get(k)}
                for k, v in expected_pins.items() if env.get(k) != v}
    if mismatch:
        raise ValueError('successor configuration mismatch: ' + json.dumps(mismatch, sort_keys=True))
    out = {'profile': profile, 'role': role, 'config_sha256': fingerprint(profile)}
    if accum_pin is not None:
        out['accum_pin'] = accum_pin
    if accum_range is not None:
        out['accum_range'] = list(accum_range)
    if initial_wave is not None:
        out['initial_wave_bytes'] = initial_wave
    return out
