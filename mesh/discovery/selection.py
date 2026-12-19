"""Trainer relay selection (CONTRACTS.md B5, B3.2.4, B3.2 RelayHealth, B7.3).

Pure and deterministic: the clock and the probe sampler are injected. No socket
is opened here. Every B7.3 knob lives in ``SELECTION_DEFAULTS`` and may be
replaced by the RunObject ``selection`` map.
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass

from mesh.control.schema import RELAY_RECORD, _endpoint_check
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus

# B7.2 / B4 gossip caps. These are not RunObject selection knobs.
RELAY_HEALTH_LIFETIME_MS = 15_000
MAX_SKEW_MS = 5_000
HEALTH_ENVELOPE_MAX = 4096

# key -> (default, inclusive lo, inclusive hi). Unknown keys are ignored.
# [DECISION] RunObject `selection` key strings are not named in B3.4; these
# names are the single fallback map for every B5/B7.3 number.
_SELECTION_SPEC: dict[str, tuple[int, int, int]] = {
    "weight_down": (35, 0, 1_000_000),
    "weight_up": (15, 0, 1_000_000),
    "weight_rtt": (25, 0, 1_000_000),
    "weight_loss": (15, 0, 1_000_000),
    "weight_load": (10, 0, 1_000_000),
    "voluntary_margin": (150_000, 0, 1_000_000),
    "voluntary_dwell_ms": (600_000, 1, 86_400_000),
    "voluntary_limit": (1, 0, 1_000),
    "voluntary_window_ms": (1_800_000, 1, 86_400_000),
    "reeval_jitter_min_s": (300, 0, 86_400),
    "reeval_jitter_max_s": (900, 0, 86_400),
    "fast_failover_window_ms": (30_000, 1, 86_400_000),
    "refusal_load_ppm": (800_000, 0, 1_000_000),
    "refusal_egress_ppm": (800_000, 0, 1_000_000),
    "retry_after_min_ms": (1_000, 0, 3_600_000),
    "retry_after_max_ms": (60_000, 0, 3_600_000),
    "sample_period_ms": (60_000, 1, 86_400_000),
    "ewma_half_life_ms": (60_000, 1, 86_400_000),
    "slo_min_failures": (3, 1, 1_000),
    "slo_down_floor_bps": (1_000_000, 0, 1 << 62),
    "slo_down_median_div": (5, 1, 1_000_000),
    "slo_rtt_floor_us": (50_000, 0, 1 << 62),
    "slo_rtt_median_mul": (3, 1, 1_000_000),
    "sampled_probe_bytes": (64 * 1024, 1, 32 * 1024 * 1024),
    "sampled_probe_k": (3, 1, 64),
    "probe_capacity_ppm": (10_000, 0, 1_000_000),
    "probe_budget_window_ms": (600_000, 1, 86_400_000),
    # [DECISION] B5.4 does not name the round period. One round per tick, at
    # this interval, so a clock jump cannot burst probe traffic.
    "probe_round_ms": (60_000, 1, 86_400_000),
    "bulk_probe_min_bytes": (16 * 1024 * 1024, 1, 1 << 62),
    "bulk_probe_max_bytes": (32 * 1024 * 1024, 1, 1 << 62),
    "bulk_probe_bytes": (16 * 1024 * 1024, 1, 1 << 62),
    "bulk_probe_node_cap_bytes": (96 * 1024 * 1024, 1, 1 << 62),
    "bulk_probe_window_ms": (600_000, 1, 86_400_000),
    "bulk_probe_trainer_max": (16, 1, 1_000_000),
}

SELECTION_DEFAULTS: dict[str, int] = {key: spec[0] for key, spec in _SELECTION_SPEC.items()}


@dataclass(frozen=True)
class SelectionConstants:
    weight_down: int
    weight_up: int
    weight_rtt: int
    weight_loss: int
    weight_load: int
    voluntary_margin: int
    voluntary_dwell_ms: int
    voluntary_limit: int
    voluntary_window_ms: int
    reeval_jitter_min_s: int
    reeval_jitter_max_s: int
    fast_failover_window_ms: int
    refusal_load_ppm: int
    refusal_egress_ppm: int
    retry_after_min_ms: int
    retry_after_max_ms: int
    sample_period_ms: int
    ewma_half_life_ms: int
    slo_min_failures: int
    slo_down_floor_bps: int
    slo_down_median_div: int
    slo_rtt_floor_us: int
    slo_rtt_median_mul: int
    sampled_probe_bytes: int
    sampled_probe_k: int
    probe_capacity_ppm: int
    probe_budget_window_ms: int
    probe_round_ms: int
    bulk_probe_min_bytes: int
    bulk_probe_max_bytes: int
    bulk_probe_bytes: int
    bulk_probe_node_cap_bytes: int
    bulk_probe_window_ms: int
    bulk_probe_trainer_max: int


def resolve_selection(mapping: dict | None) -> SelectionConstants:
    """Overlay a RunObject ``selection`` map on ``SELECTION_DEFAULTS``.

    Unknown keys are ignored (forward compatible). A known key with the wrong
    type or out of range is ``RECORD_REJECTED``.
    """
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, dict):
        raise DynError(DynStatus.RECORD_REJECTED, "selection map")
    values = dict(SELECTION_DEFAULTS)
    for key, value in mapping.items():
        if key not in _SELECTION_SPEC:
            continue
        _lo = _SELECTION_SPEC[key][1]
        hi = _SELECTION_SPEC[key][2]
        if isinstance(value, bool) or not isinstance(value, int) or not (_lo <= value <= hi):
            raise DynError(DynStatus.RECORD_REJECTED, f"selection.{key}")
        values[key] = value
    if values["reeval_jitter_min_s"] > values["reeval_jitter_max_s"]:
        raise DynError(DynStatus.RECORD_REJECTED, "selection reeval jitter")
    if values["retry_after_min_ms"] > values["retry_after_max_ms"]:
        raise DynError(DynStatus.RECORD_REJECTED, "selection retry_after")
    if not (values["bulk_probe_min_bytes"] <= values["bulk_probe_bytes"] <= values["bulk_probe_max_bytes"]):
        raise DynError(DynStatus.RECORD_REJECTED, "selection bulk probe size")
    return SelectionConstants(**values)


@dataclass(frozen=True)
class ProbeSample:
    ok: bool
    rtt_us: int | None = None
    down_bps: int | None = None
    up_bps: int | None = None
    bytes_sent: int = 0


@dataclass(frozen=True)
class RelayAssignment:
    primary: bytes
    standbys: tuple[bytes, bytes]
    diversity_degraded: bool
    scores: dict[bytes, int]
    endpoints: dict[bytes, dict]


@dataclass
class _Series:
    down: int | None = None
    down_at: int | None = None
    up: int | None = None
    up_at: int | None = None
    rtt: int | None = None
    rtt_at: int | None = None
    loss: int | None = None
    loss_at: int | None = None
    passive_down: int | None = None
    last_rtt: int | None = None
    last_sample_at: int | None = None


@dataclass
class _Cand:
    pid: bytes
    rec: dict
    score: int | None
    full: bool
    over: bool


def _uint(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= 1 << 64:
        raise DynError(DynStatus.RECORD_REJECTED, name)
    return value


def _median2(values: list[int]) -> int:
    """Twice the arithmetic median. An even count is the sum of the two central samples."""
    ordered = sorted(values)
    n = len(ordered)
    return ordered[(n - 1) // 2] + ordered[n // 2]


def _alpha_ppm(dt_ms: int, half_life_ms: int) -> int:
    # [DECISION] integer EWMA. alpha_ppm = round((1 - 0.5**(dt/half_life)) * 1e6).
    # dt <= 0 replaces the sample (same-millisecond re-measure, or a clock step back).
    if dt_ms <= 0 or half_life_ms <= 0:
        return 1_000_000
    ratio = dt_ms / half_life_ms
    if ratio >= 64:
        return 1_000_000
    ppm = int((1.0 - (0.5 ** ratio)) * 1_000_000 + 0.5)
    if ppm < 0:
        return 0
    if ppm > 1_000_000:
        return 1_000_000
    return ppm


def _ewma(prev: int | None, sample: int, dt_ms: int, half_life_ms: int) -> int:
    if prev is None or dt_ms <= 0:
        return sample
    ppm = _alpha_ppm(dt_ms, half_life_ms)
    if ppm <= 0:
        return prev
    if ppm >= 1_000_000:
        return sample
    # Floor division. For a falling sample this decays at least as fast as the real EWMA.
    return prev + (sample - prev) * ppm // 1_000_000


def _bump(prev: int | None, prev_at: int | None, sample: int, now: int, half_life_ms: int) -> tuple[int, int]:
    dt = 0 if prev_at is None else now - prev_at
    return _ewma(prev, sample, dt, half_life_ms), now


# --------------------------------------------------------------------------------------
# B3.2.4 trainer dial policy
# --------------------------------------------------------------------------------------

def dial_endpoint(endpoint: dict, *, role: str = "trainer") -> dict:
    """Trainers dial ``family=public`` and ``service`` bulk or discovery only."""
    if not isinstance(endpoint, dict):
        raise DynError(DynStatus.RECORD_REJECTED, "endpoint")
    _endpoint_check(endpoint)
    if endpoint["family"] == "backend":
        raise DynError(DynStatus.BACKEND_DIAL_FORBIDDEN, "trainer must not dial family=backend")
    # [DECISION] this module is the trainer dialer. Any other role is rejected here.
    if role != "trainer":
        raise DynError(DynStatus.RECORD_REJECTED, "selection dialer role")
    if endpoint["service"] == "etcd":
        raise DynError(DynStatus.ROLE_DENIED, "trainer must not dial etcd")
    if endpoint["family"] != "public" or endpoint["service"] not in ("bulk", "discovery"):
        raise DynError(DynStatus.RECORD_REJECTED, "trainer dial family/service")
    return endpoint


def endpoint_for(record: dict, service: str, *, role: str = "trainer") -> dict:
    """First advertised public endpoint for ``service``, in RelayRecord order."""
    if service == "etcd":
        raise DynError(DynStatus.ROLE_DENIED, "trainer must not dial etcd")
    if service not in ("bulk", "discovery"):
        raise DynError(DynStatus.RECORD_REJECTED, "service")
    public = [e for e in record.get("public_endpoints") or []
              if e.get("family") == "public" and e.get("service") == service]
    if public:
        return dial_endpoint(public[0], role=role)
    backend = [e for e in record.get("backend_endpoints") or [] if e.get("service") == service]
    if backend:
        raise DynError(DynStatus.BACKEND_DIAL_FORBIDDEN, "trainer must not dial family=backend")
    raise DynError(DynStatus.RECORD_REJECTED, f"no public {service} endpoint")


def bootstrap_endpoint(record: dict) -> dict:
    """B3.2.4 step 7: bootstrap dials only public discovery."""
    return endpoint_for(record, "discovery", role="trainer")


def probe_endpoint(endpoint: dict, *, role: str = "trainer", sampler=None,
                   byte_limit: int | None = None):
    """Apply the trainer dial gate, then a bounded injected sender. No network I/O.

    ``sampler(endpoint, byte_limit) -> ProbeSample | None``. ``byte_limit`` is the
    most the sender may transmit and is fixed before the sender runs. A sample
    that reports more than that limit is ``RECORD_REJECTED`` and is not a measurement.
    """
    dial_endpoint(endpoint, role=role)
    if sampler is None:
        return None
    # [DECISION] A probe with no positive byte limit is not sent. The dial gate
    # still runs first so BACKEND_DIAL_FORBIDDEN wins. Exceeding the limit is
    # RECORD_REJECTED: SIZE_LIMIT is the codec document cap (C-RC2-7), not a
    # probe-budget violation.
    if isinstance(byte_limit, bool) or not isinstance(byte_limit, int) or byte_limit < 1:
        raise DynError(DynStatus.RECORD_REJECTED, "probe byte limit")
    sample = sampler(endpoint, byte_limit)
    if isinstance(sample, ProbeSample) and sample.bytes_sent:
        sent = _uint("bytes_sent", sample.bytes_sent)
        if sent > byte_limit:
            raise DynError(DynStatus.RECORD_REJECTED, "probe exceeded byte limit")
    return sample


# --------------------------------------------------------------------------------------
# B3.2 RelayHealth
# --------------------------------------------------------------------------------------

_HEALTH_REQUIRED = {
    "v": int,
    "run_genesis_id": str,
    "run_id": str,
    "lineage_id": str,
    "peer_id": bytes,
    "seq": int,
    "time_unix_ms": int,
    "expiry_unix_ms": int,
    "load_ppm": int,
    "attached": int,
    "capacity_slots": int,
    "capacity_bps": int,
    "mesh_rtt_us": int,
    "autonat": str,
}
_AUTONAT = frozenset({"public", "private", "unknown"})
_RUN_KEYS = ("run_genesis_id", "run_id", "lineage_id")


def _health_schema(body: dict) -> None:
    if isinstance(body.get("v"), bool):
        raise DynError(DynStatus.RECORD_REJECTED, "relay-health.v")
    envelope.require_fields(body, _HEALTH_REQUIRED)
    for name in _RUN_KEYS:
        if not ids.is_hex32(body[name]):
            raise DynError(DynStatus.RECORD_REJECTED, f"relay-health.{name}")
    try:
        ids.pubkey_from_peer_id(body["peer_id"])
    except ValueError:
        raise DynError(DynStatus.RECORD_REJECTED, "relay-health.peer_id") from None
    if body["load_ppm"] > 1_000_000:
        raise DynError(DynStatus.RECORD_REJECTED, "relay-health.load_ppm")
    if body["autonat"] not in _AUTONAT:
        raise DynError(DynStatus.RECORD_REJECTED, "relay-health.autonat")
    if body["capacity_slots"] < 1 or body["capacity_bps"] < 1:
        raise DynError(DynStatus.RECORD_REJECTED, "relay-health.capacity")


def _set_entries(relay_set) -> tuple[list[dict], dict | None]:
    if isinstance(relay_set, dict):
        if "entries" not in relay_set:
            raise DynError(DynStatus.MISSING_FIELD, "relay set entries")
        entries = relay_set["entries"]
        meta = relay_set
    elif isinstance(relay_set, (list, tuple)):
        entries = list(relay_set)
        meta = None
    else:
        raise DynError(DynStatus.RECORD_REJECTED, "relay set")
    if not isinstance(entries, list):
        raise DynError(DynStatus.RECORD_REJECTED, "relay set entries")
    out = []
    seen: dict[bytes, dict] = {}
    for entry in entries:
        rec = RELAY_RECORD.validate(entry)
        if rec["status"] != "active":
            # RelaySet entries are active only (B3.2.3). A non-active row is not a candidate.
            raise DynError(DynStatus.RECORD_REJECTED, "relay set entry is not active")
        pid = rec["peer_id"]
        if pid in seen:
            raise DynError(DynStatus.RECORD_REJECTED, "duplicate relay peer_id")
        seen[pid] = rec
        out.append(rec)
    return out, meta


def verify_relay_health(envelope_bytes: bytes, relay_set, now_ms: int, last_seq: int | None) -> dict:
    """Every B3.2 RelayHealth validator. Pure: the caller supplies ``last_seq``.

    Order: signature by the subject's PeerId key, schema, subject in the current
    RelaySet, run triple, capacity equals the RelayRecord, expiry shape, skew,
    not expired, ``seq`` strictly greater than the last accepted seq.
    """
    now_ms = _uint("now_ms", now_ms)
    if last_seq is not None:
        last_seq = _uint("last_seq", last_seq)
    raw = bytes(envelope_bytes)
    opened = envelope.open_envelope(raw, max_size=HEALTH_ENVELOPE_MAX)
    body = opened["_body"]
    pid = body.get("peer_id") if isinstance(body, dict) else None
    if isinstance(pid, (bytes, bytearray)) and not isinstance(pid, bool):
        try:
            pub = ids.pubkey_from_peer_id(bytes(pid))
        except ValueError:
            pub = None
        if pub is not None:
            # Kid mismatch means the signer is not the subject. That is a bad
            # signature, checked before schema (B6.3.1).
            if ids.kid(pub) != opened["signer_key_id"]:
                raise DynError(DynStatus.BAD_SIGNATURE, "relay-health signer is not the subject PeerId")
            body = envelope.verify("relay-health", raw, pub, max_size=HEALTH_ENVELOPE_MAX).body
    if not isinstance(body, dict):
        raise DynError(DynStatus.RECORD_REJECTED, "relay-health body")
    _health_schema(body)
    entries, meta = _set_entries(relay_set)
    by_id = {rec["peer_id"]: rec for rec in entries}
    subject = by_id.get(body["peer_id"])
    if subject is None:
        raise DynError(DynStatus.NOT_IN_RELAY_SET, "relay-health subject is not in the RelaySet")
    if meta is not None:
        for key in _RUN_KEYS:
            if key in meta and meta[key] != body[key]:
                raise DynError(DynStatus.WRONG_RUN, f"relay-health.{key}")
    if body["capacity_slots"] != subject["capacity_slots"] or body["capacity_bps"] != subject["capacity_bps"]:
        raise DynError(DynStatus.RECORD_REJECTED, "relay-health capacity does not match RelayRecord")
    if body["expiry_unix_ms"] != body["time_unix_ms"] + RELAY_HEALTH_LIFETIME_MS:
        raise DynError(DynStatus.RECORD_REJECTED, "relay-health expiry must be time + 15s")
    # [DECISION] time_unix_ms more than max_skew ahead of the local clock is NOT_YET_VALID.
    if body["time_unix_ms"] > now_ms + MAX_SKEW_MS:
        raise DynError(DynStatus.NOT_YET_VALID, "relay-health time")
    if now_ms >= body["expiry_unix_ms"]:
        raise DynError(DynStatus.EXPIRED, "relay-health")
    if last_seq is not None and body["seq"] <= last_seq:
        raise DynError(DynStatus.SEQ_REGRESSION, "relay-health seq")
    return body


# --------------------------------------------------------------------------------------
# B5.1 score and B5.5 selection
# --------------------------------------------------------------------------------------

def _metric_table(metrics: dict, health: dict | None, cfg: SelectionConstants, pids: list[bytes]):
    """Return (values, present) per metric name. RTT is direct + mesh when health is live."""
    health = health or {}
    down: dict[bytes, int] = {}
    up: dict[bytes, int] = {}
    rtt: dict[bytes, int] = {}
    loss: dict[bytes, int] = {}
    load: dict[bytes, int] = {}
    mesh_live: set[bytes] = set()
    for pid in pids:
        row = metrics.get(pid) or {}
        if not isinstance(row, dict):
            raise DynError(DynStatus.RECORD_REJECTED, "metrics")
        if "down_bps" in row and row["down_bps"] is not None:
            down[pid] = _uint("down_bps", row["down_bps"])
        if "up_bps" in row and row["up_bps"] is not None:
            up[pid] = _uint("up_bps", row["up_bps"])
        if "loss_ppm" in row and row["loss_ppm"] is not None:
            loss[pid] = _uint("loss_ppm", row["loss_ppm"])
            if loss[pid] > 1_000_000:
                raise DynError(DynStatus.RECORD_REJECTED, "loss_ppm")
        h = health.get(pid)
        direct = row.get("rtt_us") if "rtt_us" in row else None
        if direct is not None:
            direct = _uint("rtt_us", direct)
        if isinstance(h, dict) and "mesh_rtt_us" in h and h["mesh_rtt_us"] is not None:
            mesh = _uint("mesh_rtt_us", h["mesh_rtt_us"])
            mesh_live.add(pid)
            if direct is not None:
                rtt[pid] = direct + mesh
        elif direct is not None:
            # Direct RTT is usable for ranking. Voluntary promotion still requires live mesh.
            rtt[pid] = direct
        if isinstance(h, dict) and "load_ppm" in h and h["load_ppm"] is not None:
            load[pid] = _uint("load_ppm", h["load_ppm"])
            if load[pid] > 1_000_000:
                raise DynError(DynStatus.RECORD_REJECTED, "load_ppm")
    return {"down": down, "up": up, "rtt": rtt, "loss": loss, "load": load}, mesh_live


def _normalize(values: dict[bytes, int], *, higher_better: bool) -> dict[bytes, int]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi == lo:
        return {pid: 1_000_000 for pid in values}
    span = hi - lo
    out = {}
    for pid, x in values.items():
        if higher_better:
            out[pid] = (x - lo) * 1_000_000 // span
        else:
            out[pid] = (hi - x) * 1_000_000 // span
    return out


def _score_candidates(pids: list[bytes], metrics: dict, health: dict | None, cfg: SelectionConstants):
    table, mesh_live = _metric_table(metrics, health, cfg, pids)
    norms = {
        "down": _normalize(table["down"], higher_better=True),
        "up": _normalize(table["up"], higher_better=True),
        "rtt": _normalize(table["rtt"], higher_better=False),
        "loss": _normalize(table["loss"], higher_better=False),
        "load": _normalize(table["load"], higher_better=False),
    }
    weights = {
        "down": cfg.weight_down,
        "up": cfg.weight_up,
        "rtt": cfg.weight_rtt,
        "loss": cfg.weight_loss,
        "load": cfg.weight_load,
    }
    scored: dict[bytes, tuple[int | None, bool]] = {}
    for pid in pids:
        acc = 0
        total_w = 0
        have = {}
        for name, weight in weights.items():
            if weight <= 0:
                have[name] = True
                continue
            if pid not in norms[name]:
                have[name] = False
                continue
            have[name] = True
            acc += weight * norms[name][pid]
            total_w += weight
        score = None if total_w == 0 else acc // total_w
        # Full score: every positive-weight metric is present, and RTT includes live mesh
        # whenever the RTT weight is positive (B5.1.2 voluntary eligibility).
        full = all(have.values())
        if weights["rtt"] > 0 and pid not in mesh_live:
            full = False
        if weights["load"] > 0 and pid not in table["load"]:
            full = False
        scored[pid] = (score, full)
    return scored


def _over_threshold(rec: dict, health_row, egress, cfg: SelectionConstants) -> bool:
    # [DECISION] absent load/attached/egress does not refuse. Bootstrap has no advert yet.
    if isinstance(health_row, dict):
        load = health_row.get("load_ppm")
        if load is not None and _uint("load_ppm", load) > cfg.refusal_load_ppm:
            return True
        attached = health_row.get("attached")
        if attached is not None and _uint("attached", attached) >= rec["capacity_slots"]:
            return True
    if egress is not None:
        egress = _uint("egress_bps", egress)
        # egress / capacity > refusal_egress_ppm / 1_000_000, strict.
        if egress * 1_000_000 > rec["capacity_bps"] * cfg.refusal_egress_ppm:
            return True
    return False


def consistent_hash_enabled(selection=None, *, run_object=None, env=None) -> bool:
    """Return True when Rendezvous (HRW) consistent-hash relay spreading is active.

    Item 3 (N3): Selection is strictly by the sealed RunObject parameter
    ``run_object["relay_tier_policy"]["consistent_hash"]`` (or ``selection["consistent_hash"]``).
    Process environment variables MUST NOT override the sealed value in either direction.
    Defaults OFF so existing runs match 589306942 lowest-id tie-breaking.
    """
    _ = env
    if isinstance(run_object, dict):
        pol = run_object.get("relay_tier_policy")
        if isinstance(pol, dict) and "consistent_hash" in pol:
            return bool(pol["consistent_hash"])
    if isinstance(selection, dict) and "consistent_hash" in selection:
        return bool(selection["consistent_hash"])
    return False


def _normalize_participant_key(participant_key: bytes | str | None) -> bytes | None:
    if participant_key is None:
        return None
    if isinstance(participant_key, str):
        return participant_key.encode("utf-8")
    if isinstance(participant_key, (bytes, bytearray)):
        return bytes(participant_key)
    raise DynError(DynStatus.RECORD_REJECTED, "participant_key")


def hrw_rank(participant_key: bytes, peer_id: bytes) -> bytes:
    """Deterministic Rendezvous / Highest-Random-Weight hash key (lexicographically inverted)."""
    digest = hashlib.sha256(b"mesh-relay-hrw-v1:" + participant_key + b":" + peer_id).digest()
    # Invert bytes so smaller sort tuple corresponds to higher HRW weight.
    return bytes(b ^ 0xFF for b in digest)


def _degraded_peers(pids: list[bytes], metrics: dict, health: dict | None, cfg: SelectionConstants) -> set[bytes]:
    """Identify genuinely degraded relays (SLO RTT/bandwidth/loss violations) for F15 HRW tiering."""
    table, _ = _metric_table(metrics, health, cfg, pids)
    rtts = sorted(table["rtt"].values())
    downs = sorted(table["down"].values())
    med_rtt = rtts[len(rtts) // 2] if rtts else None
    med_down = downs[len(downs) // 2] if downs else None
    degraded: set[bytes] = set()
    for pid in pids:
        loss = table["loss"].get(pid)
        if loss is not None and loss > 50_000:
            degraded.add(pid)
            continue
        rtt = table["rtt"].get(pid)
        if rtt is not None and med_rtt is not None:
            rtt_limit = max(cfg.slo_rtt_floor_us, med_rtt * cfg.slo_rtt_median_mul)
            if rtt > rtt_limit:
                degraded.add(pid)
                continue
        down = table["down"].get(pid)
        if down is not None and med_down is not None:
            down_floor = min(cfg.slo_down_floor_bps, med_down // max(1, cfg.slo_down_median_div))
            if down < down_floor:
                degraded.add(pid)
                continue
    return degraded


def _rank_key(
    cand: _Cand,
    participant_key: bytes | None = None,
    degraded: set[bytes] | None = None,
    *,
    use_hrw: bool = False,
):
    if participant_key is not None and use_hrw:
        is_deg = bool(degraded and cand.pid in degraded)
        if not is_deg:
            # F15: healthy relays spread by Rendezvous HRW hash first (prevents herd onto top score).
            return (0, 0, hrw_rank(participant_key, cand.pid), cand.pid)
        return (1, 0 if cand.score is not None else 1, -(cand.score or 0), hrw_rank(participant_key, cand.pid), cand.pid)
    return (cand.score is None, -(cand.score or 0), cand.pid)


def select_relays(records, metrics, *, health=None, service: str = "bulk", egress_bps=None,
                  selection=None, sticky_primary: bytes | None = None,
                  prefer_primary=None, exclude_primary=None, backoff=None,
                  participant_key: bytes | str | None = None,
                  run_object=None) -> RelayAssignment:
    """Pick one primary and exactly two standbys (B5.5), spread by consistent hashing when sealed."""
    cfg = resolve_selection(selection)
    use_hrw = consistent_hash_enabled(selection, run_object=run_object)
    return _choose(records, metrics, cfg, health=health, service=service, egress_bps=egress_bps,
                   sticky_primary=sticky_primary, prefer_primary=prefer_primary,
                   exclude_primary=exclude_primary, backoff=backoff,
                   participant_key=_normalize_participant_key(participant_key),
                   consistent_hash=use_hrw)


def _choose(records, metrics, cfg: SelectionConstants, *, health=None, service="bulk",
            egress_bps=None, sticky_primary=None, prefer_primary=None,
            exclude_primary=None, backoff=None,
            participant_key: bytes | None = None,
            consistent_hash: bool = False) -> RelayAssignment:
    if service == "etcd":
        raise DynError(DynStatus.ROLE_DENIED, "trainer must not dial etcd")
    if service not in ("bulk", "discovery"):
        raise DynError(DynStatus.RECORD_REJECTED, "service")
    if metrics is None:
        metrics = {}
    if not isinstance(metrics, dict):
        raise DynError(DynStatus.RECORD_REJECTED, "metrics")
    # A bare list of RelayRecords, or a RelaySet map with `entries`.
    recs, _meta = _set_entries(records)
    pids = [rec["peer_id"] for rec in recs]
    scored = _score_candidates(pids, metrics, health, cfg)
    egress_bps = egress_bps or {}
    health = health or {}
    blocked = set(backoff or ())
    excluded = set(exclude_primary or ())
    prefer = set(prefer_primary or ())
    use_hrw = participant_key is not None and bool(consistent_hash)
    degraded = _degraded_peers(pids, metrics, health, cfg) if use_hrw else None
    cands = []
    for rec in recs:
        pid = rec["peer_id"]
        score, full = scored[pid]
        over = _over_threshold(rec, health.get(pid), egress_bps.get(pid), cfg)
        cands.append(_Cand(pid=pid, rec=rec, score=score, full=full, over=over))
    ranked = sorted(cands, key=lambda c: _rank_key(c, participant_key, degraded, use_hrw=use_hrw))
    by_id = {c.pid: c for c in ranked}
    selectable = [c for c in ranked if not c.over and c.pid not in blocked]

    primary = None
    if sticky_primary is not None and sticky_primary in by_id:
        held = by_id[sticky_primary]
        # Sticky keeps an attached primary across the refusal threshold. Backoff still evicts it.
        if held.pid not in blocked and held.pid not in excluded:
            primary = held
    if primary is None and prefer:
        preferred = [c for c in selectable if c.pid in prefer and c.pid not in excluded]
        if preferred:
            primary = preferred[0]
    if primary is None:
        for cand in selectable:
            if cand.pid not in excluded:
                primary = cand
                break
    if primary is None:
        raise DynError(DynStatus.REFUSED_CAPACITY, "no relay under the refusal threshold")

    # B5.5.1 applies the refusal threshold to the primary only. A relay over the
    # threshold may be a standby so the pair still exists for fast failover.
    # Promoting a standby (prefer_primary / selectable) re-checks the threshold
    # and backoff. Backoff blocks a new attachment. The backed-off relay is kept
    # out of the standby pair when two other relays can fill it. [DECISION] If
    # that would leave fewer than three PeerIds, the backed-off relay may still
    # sit as a standby: "do not retry" is about attachment, and B5.5.1 requires
    # three distinct PeerIds.
    eligible = [c for c in ranked if c.pid != primary.pid]
    fresh = [c for c in eligible if c.pid not in blocked]
    if len(fresh) >= 2:
        pool = fresh
    else:
        pool = fresh + [c for c in eligible if c.pid in blocked]
    if len(pool) < 2:
        raise DynError(DynStatus.REFUSED_CAPACITY, "fewer than 3 selectable relays")

    # |Ops| and deployed regions are the whole candidate set (B5.5.1).
    n_ops = len({c.rec["operator_id"] for c in cands})
    multi_region = len({c.rec["region"] for c in cands}) >= 2
    need_new_op = n_ops >= 2

    def _take(chosen: list[_Cand], *, prefer_region: bool) -> tuple[_Cand, bool]:
        if need_new_op:
            op_ok = [c for c in pool if c.pid not in {x.pid for x in chosen}
                     and all(c.rec["operator_id"] != x.rec["operator_id"] for x in chosen)]
        else:
            op_ok = [c for c in pool if c.pid not in {x.pid for x in chosen}]
        if not op_ok:
            rest = [c for c in pool if c.pid not in {x.pid for x in chosen}]
            if not rest:
                raise DynError(DynStatus.REFUSED_CAPACITY, "standby")
            # Distinct PeerId, operator rule unmet.
            return rest[0], True
        if prefer_region and multi_region:
            reg_ok = [c for c in op_ok if all(c.rec["region"] != x.rec["region"] for x in chosen)]
            # Region is a preference. It does not override an operator match, and a miss
            # does not by itself set diversity_degraded.
            if reg_ok:
                return reg_ok[0], False
        return op_ok[0], False

    chosen = [primary]
    standby1, deg1 = _take(chosen, prefer_region=False)
    chosen.append(standby1)
    standby2, deg2 = _take(chosen, prefer_region=True)
    chosen.append(standby2)
    degraded = bool(deg1 or deg2)
    ids_chosen = [c.pid for c in chosen]
    if len(set(ids_chosen)) != 3:
        raise DynError(DynStatus.REFUSED_CAPACITY, "peer ids are not distinct")

    endpoints = {c.pid: endpoint_for(c.rec, service, role="trainer") for c in chosen}
    scores = {c.pid: c.score for c in cands if c.score is not None}
    return RelayAssignment(
        primary=primary.pid,
        standbys=(standby1.pid, standby2.pid),
        diversity_degraded=degraded,
        scores=scores,
        endpoints=endpoints,
    )


# --------------------------------------------------------------------------------------
# Per-trainer state machine
# --------------------------------------------------------------------------------------

class ProbeBudget:
    """Shared per-relay probe allowance (B5.4.2).

    Every selector that can reach a relay reserves from the same instance before
    its sender runs. A failed reservation defers that probe. The object is
    in-process: callers serialize ``reserve``. There is no second counter.

    [DECISION] The allowance for a reservation is ``capacity_bps`` from that
    call (the signed RelayRecord) times ``probe_capacity_ppm`` over
    ``probe_budget_window_ms``, using this budget's selection map. A selector
    must not keep a private copy of the relay cap.
    """

    def __init__(self, clock, *, selection: dict | None = None):
        if not callable(clock):
            raise DynError(DynStatus.RECORD_REJECTED, "probe budget clock")
        self._clock = clock
        self.cfg = resolve_selection(selection)
        self._next_id = 1
        # hold id -> [id, time_ms, bytes, settled]
        self._slots: dict[int, list] = {}
        self._by_peer: dict[bytes, list] = {}

    def allowance(self, capacity_bps: int) -> int:
        capacity_bps = _uint("capacity_bps", capacity_bps)
        if capacity_bps < 1:
            raise DynError(DynStatus.RECORD_REJECTED, "capacity_bps")
        window = self.cfg.probe_budget_window_ms
        return capacity_bps * self.cfg.probe_capacity_ppm * window // (1_000_000 * 1000)

    def charged(self, peer_id: bytes, now_ms: int | None = None) -> int:
        """Bytes still reserved for ``peer_id`` in ``(now - window, now]``."""
        peer_id = _peer(peer_id)
        now = self._now(now_ms)
        self._prune(peer_id, now)
        return sum(slot[2] for slot in self._by_peer.get(peer_id, ()))

    def reserve(self, peer_id: bytes, nbytes: int, *, capacity_bps: int, now_ms: int) -> int | None:
        """Reserve ``nbytes`` against the relay. ``None`` means defer the probe.

        The charge is visible to later reservations immediately. ``settle``
        either keeps it (partial failure) or reduces it to the bytes actually
        transmitted.
        """
        peer_id = _peer(peer_id)
        nbytes = _uint("nbytes", nbytes)
        if nbytes < 1:
            raise DynError(DynStatus.RECORD_REJECTED, "probe reserve")
        now = self._now(now_ms)
        self._prune(peer_id, now)
        if self.charged(peer_id, now) + nbytes > self.allowance(capacity_bps):
            return None
        hold_id = self._next_id
        self._next_id += 1
        slot = [hold_id, now, nbytes, False]
        self._slots[hold_id] = slot
        self._by_peer.setdefault(peer_id, []).append(slot)
        return hold_id

    def settle(self, hold_id: int, actual_bytes: int, *, retain: bool) -> None:
        """Close a reservation. ``retain`` keeps the reserved bytes.

        A successful probe passes ``retain=False`` and ``actual_bytes`` equal to
        what the sender transmitted (never above the reservation). A partial
        failure passes ``retain=True`` and does not give the bytes back.
        """
        if isinstance(hold_id, bool) or not isinstance(hold_id, int) or hold_id not in self._slots:
            raise DynError(DynStatus.RECORD_REJECTED, "probe hold")
        slot = self._slots[hold_id]
        if slot[3]:
            raise DynError(DynStatus.RECORD_REJECTED, "probe hold settled")
        slot[3] = True
        if retain:
            return
        actual = _uint("actual_bytes", actual_bytes)
        if actual > slot[2]:
            raise DynError(DynStatus.RECORD_REJECTED, "probe settle")
        slot[2] = actual

    def _now(self, now_ms: int | None) -> int:
        if now_ms is None:
            return _uint("now_ms", self._clock())
        return _uint("now_ms", now_ms)

    def _prune(self, peer_id: bytes, now: int) -> None:
        window = self.cfg.probe_budget_window_ms
        live = []
        for slot in self._by_peer.get(peer_id, ()):
            if now - window < slot[1] <= now:
                live.append(slot)
            else:
                self._slots.pop(slot[0], None)
        self._by_peer[peer_id] = live


def _peer(value: object) -> bytes:
    if isinstance(value, bool) or not isinstance(value, (bytes, bytearray)):
        raise DynError(DynStatus.RECORD_REJECTED, "peer_id")
    return bytes(value)


class RelaySelector:
    """One trainer's primary, two standbys, probe budget, and switch policy.

    ``clock`` returns unix milliseconds. ``probe`` is the bounded sender:
    ``(endpoint, byte_limit) -> ProbeSample | None``. ``budget`` is the shared
    per-relay allowance; every trainer on a relay uses the same object. ``seed``
    feeds only the B5.3 re-eval jitter.
    """

    def __init__(self, clock, probe, *, seed: int = 0, trainer_count: int | None = None,
                 selection: dict | None = None, service: str = "bulk",
                 budget: ProbeBudget | None = None,
                 participant_key: bytes | str | None = None,
                 run_object=None):
        if not callable(clock) or not callable(probe):
            raise DynError(DynStatus.RECORD_REJECTED, "clock and probe are required")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise DynError(DynStatus.RECORD_REJECTED, "seed")
        if trainer_count is not None:
            trainer_count = _uint("trainer_count", trainer_count)
        if service not in ("bulk", "discovery"):
            raise DynError(DynStatus.ROLE_DENIED if service == "etcd" else DynStatus.RECORD_REJECTED, "service")
        self._clock = clock
        self._probe = probe
        self.cfg = resolve_selection(selection)
        self._consistent_hash = consistent_hash_enabled(selection, run_object=run_object)
        # [DECISION] No private fallback. A missing budget would give each trainer
        # the relay's whole 1% allowance. Callers inject one shared ProbeBudget.
        if not isinstance(budget, ProbeBudget):
            raise DynError(DynStatus.RECORD_REJECTED, "probe budget")
        self.budget = budget
        self.service = service
        self.trainer_count = trainer_count
        self._participant_key = _normalize_participant_key(participant_key)
        self._rng = random.Random(seed)
        self._next_reeval = 0
        self._draw_reeval(clock())
        self._next_probe: int | None = None
        self._records: dict[bytes, dict] = {}
        self._record_list: list[dict] = []
        self._relay_set: dict = {"entries": []}
        self._st: dict[bytes, _Series] = {}
        self._health: dict[bytes, dict] = {}
        self._last_seq: dict[bytes, int] = {}
        self._backoff: dict[bytes, int] = {}
        self._above_since: dict[bytes, int] = {}
        self._voluntary_at: list[int] = []
        self._primary: bytes | None = None
        self._assignment: RelayAssignment | None = None
        self._scored = False
        # One timer per B5.2.1 clause. A relay is in violation only when the same
        # clause has held for the whole window.
        self._slo_down_since: int | None = None
        self._slo_rtt_since: int | None = None
        self._slo_fail_since: int | None = None
        self._slo_checked_at: int | None = None
        # Set when a clause reached its deadline on the view before an expiry
        # boundary replaced that view (B5.2.2).
        self._slo_latched = False
        self._margin_checked_at: int | None = None
        self._fail_streak = 0
        self.switch_log: list[tuple[int, str, bytes]] = []
        self.probe_log: list[tuple[int, bytes, int]] = []
        self._charges: list[tuple[int, bytes, int, str]] = []
        self.bulk_probes_sent = 0

    def _draw_reeval(self, now: int) -> None:
        seconds = self._rng.randint(self.cfg.reeval_jitter_min_s, self.cfg.reeval_jitter_max_s)
        self._next_reeval = now + seconds * 1000

    def _bulk_mode(self) -> bool:
        return self.trainer_count is not None and self.trainer_count <= self.cfg.bulk_probe_trainer_max

    def set_relays(self, records, relay_set=None) -> RelayAssignment:
        """Install the accepted RelaySet and make a provisional (unscored) pick."""
        signed = relay_set if relay_set is not None else records
        recs, meta = _set_entries(signed)
        if relay_set is not None:
            arg_recs, _ = _set_entries(records)
            if {r["peer_id"] for r in arg_recs} != {r["peer_id"] for r in recs}:
                raise DynError(DynStatus.RECORD_REJECTED, "records do not match the relay set")
        if isinstance(relay_set, dict):
            meta = relay_set
        elif meta is None:
            meta = {"entries": recs}
        now = self._clock()
        # Expiry boundaries and the score margin belong to the set still stored.
        # A window that has already elapsed switches before the new set can
        # clear it, when a replacement exists (B5.2.2). No replacement keeps
        # the latch and lets this set install; the retry below uses it.
        self._update_slo(now)
        self._update_margin(now)
        self._failover_if_due(now)
        old = self._primary
        old_peers = set(self._records)
        self._record_list = recs
        self._records = {r["peer_id"]: r for r in recs}
        added_peers = set(self._records) - old_peers
        self._relay_set = meta if isinstance(meta, dict) else {"entries": recs}
        self._st = {pid: self._st.get(pid, _Series()) for pid in self._records}
        # Last accepted health seq is per PeerId for the life of the process.
        # Leaving the RelaySet and returning does not reopen a lower seq (B3.2).
        self._health = {pid: body for pid, body in self._health.items() if pid in self._records}
        # [DECISION] B5.5.2 forbids retry before retry_after_ms. Leaving the
        # RelaySet does not erase that deadline. Only an elapsed deadline is dropped.
        self._backoff = {pid: until for pid, until in self._backoff.items() if until > now}
        if old is not None and old not in self._records:
            self._primary = None
            self._scored = False
            self._reselect(now, reason="left", sticky=False)
        elif old is None:
            self._reselect(now, reason="initial", sticky=False)
        elif (
            added_peers
            and self._participant_key is not None
            and self._consistent_hash
        ):
            # Consistent-hash rebalance: only the ~1/(R+1) fraction of learners whose
            # HRW winner is a newly admitted healthy relay move; all others stay sticky.
            blocked = self._backoff_set(now)
            _, health = self._view(now)
            old_rank = hrw_rank(self._participant_key, old)
            better_new = [
                pid for pid in added_peers
                if pid not in blocked
                and not _over_threshold(self._records[pid], health.get(pid), None, self.cfg)
                and hrw_rank(self._participant_key, pid) < old_rank
            ]
            if better_new:
                better_new.sort(key=lambda pid: hrw_rank(self._participant_key, pid))
                self._reselect(now, reason="rebalance-added", sticky=False, prefer=[better_new[0]])
            else:
                self._reselect(now, reason=None, sticky=True)
        elif not self._scored:
            if self._participant_key is not None and self._consistent_hash:
                self._reselect(now, reason=None, sticky=True)
            else:
                self._reselect(now, reason="initial", sticky=False)
        else:
            self._reselect(now, reason=None, sticky=True)
        # Joining or leaving changes the B5.2.1 median and the B5.3 score margin.
        self._update_slo(now)
        self._update_margin(now)
        # The installed set may be the first view with an eligible replacement.
        self._failover_if_due(now)
        return self.assignment()

    def assignment(self) -> RelayAssignment:
        if self._assignment is None:
            raise DynError(DynStatus.RECORD_REJECTED, "no relay set")
        return self._assignment

    def endpoint(self, peer_id: bytes, service: str) -> dict:
        rec = self._records.get(peer_id)
        if rec is None:
            raise DynError(DynStatus.NOT_IN_RELAY_SET, "endpoint")
        return endpoint_for(rec, service, role="trainer")

    def dial(self, endpoint: dict) -> dict:
        return dial_endpoint(endpoint, role="trainer")

    def observe(self, peer_id: bytes, *, ok: bool, rtt_us: int | None = None,
                down_bps: int | None = None, up_bps: int | None = None) -> None:
        """Passive RPC sample. Throughput SLO uses this down_bps, not the probe EWMA."""
        if peer_id not in self._records:
            raise DynError(DynStatus.RECORD_REJECTED, "observe: peer is not in the relay set")
        if not isinstance(ok, bool):
            raise DynError(DynStatus.RECORD_REJECTED, "observe.ok")
        now = self._clock()
        # Judge the stored view before replacing it. RelayHealth may have expired
        # since the last call, which drops mesh RTT and can end the violation.
        # Writing last_rtt or passive_down first would let the old timer span
        # that gap (B5.2.1). The same gap can close a B5.3 margin.
        self._update_slo(now)
        self._update_margin(now)
        # A window that has already elapsed switches before this sample can
        # clear it, when a replacement exists (B5.2.2). No replacement keeps
        # the latch; the sample is still stored. A recovery earlier than now
        # still resets the window.
        self._failover_if_due(now)
        st = self._st[peer_id]
        half = self.cfg.ewma_half_life_ms
        if down_bps is not None:
            down_bps = _uint("down_bps", down_bps)
            st.down, st.down_at = _bump(st.down, st.down_at, down_bps, now, half)
            st.passive_down = down_bps
        elif ok:
            # A successful heartbeat with no throughput sample is not an
            # attempted-request below the floor (B5.2.1). The score EWMA stays.
            st.passive_down = None
        if up_bps is not None:
            up_bps = _uint("up_bps", up_bps)
            st.up, st.up_at = _bump(st.up, st.up_at, up_bps, now, half)
        if rtt_us is not None:
            rtt_us = _uint("rtt_us", rtt_us)
            st.rtt, st.rtt_at = _bump(st.rtt, st.rtt_at, rtt_us, now, half)
            st.last_rtt = rtt_us
        loss = 0 if ok else 1_000_000
        st.loss, st.loss_at = _bump(st.loss, st.loss_at, loss, now, half)
        st.last_sample_at = now
        # The failure streak is primary attempts only (B5.2.1). Standby samples
        # still move the medians, so the primary's SLO timers are judged here too.
        if peer_id == self._primary:
            self._fail_streak = 0 if ok else self._fail_streak + 1
        self._update_slo(now)
        # B5.3: a sample inside the margin resets dwell at the sample, not at the next tick.
        self._update_margin(now)

    def ingest_health(self, envelope_bytes: bytes) -> dict:
        now = self._clock()
        last = None
        try:
            opened = envelope.open_envelope(bytes(envelope_bytes), max_size=HEALTH_ENVELOPE_MAX)
            pid = opened["_body"].get("peer_id")
            if isinstance(pid, bytes):
                last = self._last_seq.get(pid)
        except DynError:
            last = None
        body = verify_relay_health(envelope_bytes, self._relay_set, now, last)
        # Judge the stored view before replacing it. An advert that has already
        # expired is not live, so path RTT and the full-metric margin may have
        # recovered since the last call. Replacing the body first would let the
        # old timer span that gap (B5.2.1 continuous window, B5.3 dwell).
        # A rejected advert raises above and never reaches either update.
        self._update_slo(now)
        self._update_margin(now)
        # A completed window switches before this advert can clear it, when a
        # replacement exists (B5.2.2). Otherwise the latch stays and the
        # validated advert is stored; the retry below uses that view.
        self._failover_if_due(now)
        self._last_seq[body["peer_id"]] = body["seq"]
        self._health[body["peer_id"]] = body
        self._update_slo(now)
        self._update_margin(now)
        self._failover_if_due(now)
        return body

    def note_refusal(self, peer_id: bytes, retry_after_ms: int, suggestions) -> RelayAssignment:
        """RELAY_BUSY: back off, then attach to the best in-set suggestion."""
        if peer_id not in self._records:
            raise DynError(DynStatus.NOT_IN_RELAY_SET, "refusal")
        if not isinstance(suggestions, (list, tuple)):
            raise DynError(DynStatus.RECORD_REJECTED, "suggestions")
        wait = _uint("retry_after_ms", retry_after_ms)
        if wait < self.cfg.retry_after_min_ms:
            wait = self.cfg.retry_after_min_ms
        elif wait > self.cfg.retry_after_max_ms:
            wait = self.cfg.retry_after_max_ms
        now = self._clock()
        # [DECISION] B5.5.2 forbids retry before retry_after_ms. Overlapping
        # refusals of the same relay keep the later deadline, so a shorter
        # follow-up cannot open the relay early.
        self._backoff[peer_id] = max(self._backoff.get(peer_id, 0), now + wait)
        if peer_id != self._primary:
            # A standby refusal is not a reason to leave a healthy primary.
            # B5.3 still gates that switch. Refresh the standby pair only.
            self._reselect(now, reason=None, sticky=True)
            return self.assignment()
        valid = []
        for sug in suggestions:
            if sug == peer_id or sug not in self._records:
                continue
            until = self._backoff.get(sug)
            if until is not None and until > now:
                continue
            if sug not in valid:
                valid.append(sug)
        self._reselect(now, reason="refusal", sticky=False, prefer=valid, exclude={peer_id})
        return self.assignment()

    def retry_deadline_ms(self, peer_id: bytes) -> int | None:
        """B5.5.2 refusal deadline on the selector clock, or None when eligible.

        The value is the later of the outstanding ``note_refusal`` windows for
        this PeerId. A shorter follow-up does not move it earlier. ``None``
        means there is no deadline, or ``clock()`` is not strictly before it,
        so the peer may be retried. Reading this does not drop a stored
        deadline. A deadline kept after the peer leaves the RelaySet is still
        reported. The load threshold is not part of this deadline.
        """
        peer_id = _peer(peer_id)
        until = self._backoff.get(peer_id)
        if until is None or until <= self._clock():
            return None
        return until

    def is_eligible(self, peer_id: bytes, now_ms: int) -> bool:
        """True when ``now_ms`` is not strictly before this peer's refusal deadline.

        [DECISION] B5.5.2 does not name this accessor. Eligibility here is the
        retry gate only, the same predicate as attachment backoff: blocked
        while ``deadline > now_ms``, eligible at the deadline. It is not the
        load / attached / egress threshold and not B5.1.2 voluntary-score
        eligibility. A peer with no outstanding refusal is eligible, including
        one absent from the current RelaySet.
        """
        peer_id = _peer(peer_id)
        now_ms = _uint("now_ms", now_ms)
        until = self._backoff.get(peer_id)
        return until is None or until <= now_ms

    def _has_eligible_replacement(self, now: int) -> bool:
        """True when a relay other than the primary can take the attachment."""
        if self._primary is None:
            return False
        _, health = self._view(now)
        blocked = self._backoff_set(now)
        for rec in self._record_list:
            pid = rec["peer_id"]
            if pid == self._primary or pid in blocked:
                continue
            if not _over_threshold(rec, health.get(pid), None, self.cfg):
                return True
        return False

    def _failover_if_due(self, now: int) -> bool:
        """Switch if the stored view has already completed a 30 s violation.

        [DECISION] B5.2.2 does not say what happens when every other relay is
        over the refusal threshold or in backoff. Keep the due latch and
        return without switching, so the caller can store the update that may
        create a replacement and retry. That deferral is not
        ``REFUSED_CAPACITY``. A reselect that fails for another reason still
        propagates.
        """
        if self._primary is None or not (self._slo_latched or self._slo_due(now)):
            return False
        if not self._has_eligible_replacement(now):
            self._slo_latched = True
            return False
        standbys = self._assignment.standbys if self._assignment is not None else ()
        old = self._primary
        self._reselect(
            now, reason="failover", sticky=False,
            prefer=list(standbys), exclude={old} if old else set(),
        )
        return True

    def tick(self) -> RelayAssignment:
        """One control step: due failover, then at most one probe round, then voluntary / sticky."""
        now = self._clock()
        # Judge the stored view, including expiry gaps, and switch before this
        # round's probes can move the median (B5.2.2). A recovery that landed
        # before this tick still clears the window inside _update_slo.
        self._update_slo(now)
        failed_over = self._failover_if_due(now)
        self._maybe_probe(now)
        self._update_slo(now)
        self._update_margin(now)
        if self._primary is not None and self._primary not in self._records:
            self._reselect(now, reason="left", sticky=False)
        elif not self._scored and self._any_metric(now):
            # First scored pick is not a voluntary switch and does not spend that budget.
            self._reselect(now, reason="initial", sticky=False)
            self._scored = True
        elif failed_over:
            pass
        elif now >= self._next_reeval:
            switched = self._try_voluntary(now)
            self._draw_reeval(now)
            if not switched:
                self._reselect(now, reason=None, sticky=True)
        else:
            self._reselect(now, reason=None, sticky=True)
        return self.assignment()

    def bulk_bytes_in_window(self, window_ms: int) -> int:
        window_ms = _uint("window_ms", window_ms)
        now = self._clock()
        return sum(n for t, _pid, n, kind in self._charges
                   if kind == "bulk" and now - window_ms < t <= now)

    # ----- internals -----

    def _live(self, pid: bytes, now: int) -> dict | None:
        body = self._health.get(pid)
        if body is None or now >= body["expiry_unix_ms"]:
            return None
        return body

    def _backoff_set(self, now: int) -> set[bytes]:
        return {pid for pid, until in self._backoff.items() if until > now}

    def _view(self, now: int):
        metrics: dict[bytes, dict] = {}
        health: dict[bytes, dict] = {}
        for pid, st in self._st.items():
            row = {}
            if st.down is not None:
                row["down_bps"] = st.down
            if st.up is not None:
                row["up_bps"] = st.up
            if st.rtt is not None:
                row["rtt_us"] = st.rtt
            if st.loss is not None:
                row["loss_ppm"] = st.loss
            if row:
                metrics[pid] = row
        for pid in self._records:
            body = self._live(pid, now)
            if body is not None:
                health[pid] = {
                    "load_ppm": body["load_ppm"],
                    "mesh_rtt_us": body["mesh_rtt_us"],
                    "attached": body["attached"],
                }
        return metrics, health

    def _any_metric(self, now: int) -> bool:
        for st in self._st.values():
            if st.down is not None or st.up is not None or st.rtt is not None or st.loss is not None:
                return True
        return any(self._live(pid, now) is not None for pid in self._records)

    def _fresh(self, pid: bytes, now: int) -> bool:
        st = self._st.get(pid)
        if st is None or st.last_sample_at is None:
            return False
        return now - st.last_sample_at <= self.cfg.sample_period_ms

    def _details(self, now: int) -> dict[bytes, tuple[int | None, bool]]:
        metrics, health = self._view(now)
        return _score_candidates(list(self._records), metrics, health, self.cfg)

    def _reselect(self, now: int, *, reason: str | None, sticky: bool,
                  prefer=None, exclude=None) -> None:
        metrics, health = self._view(now)
        asg = _choose(
            self._record_list, metrics, self.cfg, health=health, service=self.service,
            sticky_primary=self._primary if sticky else None,
            prefer_primary=prefer, exclude_primary=exclude, backoff=self._backoff_set(now),
            participant_key=self._participant_key,
            consistent_hash=self._consistent_hash,
        )
        self._apply(asg, now, reason)

    def _apply(self, asg: RelayAssignment, now: int, reason: str | None) -> None:
        old = self._primary
        self._assignment = asg
        self._primary = asg.primary
        if old != asg.primary:
            self._above_since.clear()
            self._clear_slo()
            # The new primary's window starts now. Do not replay the previous
            # primary's expiry gaps onto it.
            self._slo_checked_at = now
            self._margin_checked_at = now
            if reason is not None:
                self.switch_log.append((now, reason, asg.primary))
            self._update_slo(now)

    def _clear_slo(self) -> None:
        self._slo_down_since = None
        self._slo_rtt_since = None
        self._slo_fail_since = None
        self._fail_streak = 0
        self._slo_latched = False

    def _arm_clause(self, since: int | None, bad: bool, now: int) -> int | None:
        if not bad:
            return None
        return now if since is None else since

    def _passive_downs(self) -> list[int]:
        return [st.passive_down for st in self._st.values() if st.passive_down is not None]

    def _path_rtts(self, now: int) -> list[int]:
        out = []
        for pid, st in self._st.items():
            if st.last_rtt is None:
                continue
            body = self._live(pid, now)
            out.append(st.last_rtt + (body["mesh_rtt_us"] if body is not None else 0))
        return out

    def _down_bad(self) -> bool:
        if self._primary is None:
            return False
        st = self._st.get(self._primary)
        if st is None or st.passive_down is None:
            return False
        downs = self._passive_downs()
        if not downs:
            return False
        # Twice the arithmetic median, so an even count keeps the half-step.
        # Compare in that scale: below max(floor, median / div) (B5.2.1).
        median2 = _median2(downs)
        div = self.cfg.slo_down_median_div
        floor = self.cfg.slo_down_floor_bps
        return 2 * div * st.passive_down < max(2 * div * floor, median2)

    def _rtt_bad(self, now: int) -> bool:
        if self._primary is None:
            return False
        st = self._st.get(self._primary)
        if st is None or st.last_rtt is None:
            return False
        rtts = self._path_rtts(now)
        if not rtts:
            return False
        body = self._live(self._primary, now)
        primary_rtt = st.last_rtt + (body["mesh_rtt_us"] if body is not None else 0)
        # Twice the arithmetic median. Above max(floor, mul × median) (B5.2.1).
        median2 = _median2(rtts)
        floor = self.cfg.slo_rtt_floor_us
        return 2 * primary_rtt > max(2 * floor, self.cfg.slo_rtt_median_mul * median2)

    def _expiry_bounds(self, after: int, before: int) -> list[int]:
        bounds = set()
        for body in self._health.values():
            exp = body["expiry_unix_ms"]
            if after < exp < before:
                bounds.add(exp)
        return sorted(bounds)

    def _apply_slo(self, now: int) -> None:
        if self._primary is None:
            return
        self._slo_down_since = self._arm_clause(self._slo_down_since, self._down_bad(), now)
        self._slo_rtt_since = self._arm_clause(self._slo_rtt_since, self._rtt_bad(now), now)
        self._slo_fail_since = self._arm_clause(
            self._slo_fail_since, self._fail_streak >= self.cfg.slo_min_failures, now)

    def _update_slo(self, now: int) -> None:
        # Health expires with no call. A recovery and a new violation can both
        # land between judgments. Walk those instants before the current view
        # so a timer cannot span the gap (B5.2.1).
        if self._primary is None:
            self._slo_checked_at = now
            return
        previous = self._slo_checked_at
        if previous is not None and now > previous:
            for boundary in self._expiry_bounds(previous, now):
                # The deadline can fall on the same instant the view recovers.
                # Latch the completed window before that view clears the timer.
                self._latch_due(boundary)
                self._apply_slo(boundary)
        self._latch_due(now)
        self._apply_slo(now)
        self._slo_checked_at = now

    def _latch_due(self, now: int) -> None:
        if self._slo_due(now):
            self._slo_latched = True

    def _slo_due(self, now: int) -> bool:
        window = self.cfg.fast_failover_window_ms
        return any(since is not None and now - since >= window
                   for since in (self._slo_down_since, self._slo_rtt_since, self._slo_fail_since))

    def _apply_margin(self, now: int) -> None:
        if not self._scored or self._primary is None:
            return
        details = self._details(now)
        primary = details.get(self._primary)
        if primary is None or not primary[1] or primary[0] is None or not self._fresh(self._primary, now):
            self._above_since.clear()
            return
        pscore = primary[0]
        keep: set[bytes] = set()
        for pid, (score, full) in details.items():
            if pid == self._primary or not full or score is None:
                continue
            if self._fresh(pid, now) and score - pscore >= self.cfg.voluntary_margin:
                self._above_since.setdefault(pid, now)
                keep.add(pid)
        for pid in list(self._above_since):
            if pid not in keep:
                self._above_since.pop(pid, None)

    def _update_margin(self, now: int) -> None:
        # Health expires with no call. A lead can close and reopen between
        # judgments. Walk those instants before the current view so dwell
        # cannot span the gap (B5.3).
        if not self._scored or self._primary is None:
            self._margin_checked_at = now
            return
        previous = self._margin_checked_at
        if previous is not None and now > previous:
            for boundary in self._expiry_bounds(previous, now):
                self._apply_margin(boundary)
        self._apply_margin(now)
        self._margin_checked_at = now

    def _voluntary_blocked(self, now: int) -> bool:
        window = self.cfg.voluntary_window_ms
        recent = [t for t in self._voluntary_at if now - t < window]
        return len(recent) >= self.cfg.voluntary_limit

    def _try_voluntary(self, now: int) -> bool:
        if self._primary is None or self._voluntary_blocked(now):
            return False
        if self._participant_key is not None and self._consistent_hash:
            # F15: under consistent hashing, never voluntarily abandon a healthy HRW primary
            # just because another healthy relay normalized to a slightly higher probe score.
            metrics, health = self._view(now)
            degraded = _degraded_peers(list(self._records), metrics, health, self.cfg)
            if self._primary not in degraded:
                return False
        details = self._details(now)
        blocked = self._backoff_set(now)
        best: bytes | None = None
        best_rank = None
        for pid, since in self._above_since.items():
            if now - since < self.cfg.voluntary_dwell_ms:
                continue
            info = details.get(pid)
            if info is None or not info[1] or info[0] is None:
                continue
            if pid in blocked:
                continue
            cand = self._records.get(pid)
            if cand is None:
                continue
            health_row = None
            body = self._live(pid, now)
            if body is not None:
                health_row = {"load_ppm": body["load_ppm"], "attached": body["attached"],
                              "mesh_rtt_us": body["mesh_rtt_us"]}
            if _over_threshold(cand, health_row, None, self.cfg):
                continue
            rank = (-info[0], pid)
            if best_rank is None or rank < best_rank:
                best = pid
                best_rank = rank
        if best is None:
            return False
        self._reselect(now, reason="voluntary", sticky=False, prefer=[best])
        if self._primary == best:
            self._voluntary_at.append(now)
            return True
        return False

    def _maybe_probe(self, now: int) -> None:
        if not self._records:
            return
        if self._next_probe is not None and now < self._next_probe:
            return
        # Expired health can end the violation between ticks, and a sample older
        # than the B5.3 period has already reset dwell. Judge both before this
        # round replaces last_rtt or refreshes freshness.
        self._update_slo(now)
        self._update_margin(now)
        self._next_probe = now + self.cfg.probe_round_ms
        if self._bulk_mode():
            self._bulk_round(now)
        else:
            self._sampled_round(now)
        # Probe RTT samples move the B5.2.1 median. Judge the round's final view.
        self._update_slo(now)

    def _local_bulk_ok(self, pid: bytes, now: int, nbytes: int) -> bool:
        # B5.4.1 is per node: one bulk probe per candidate per window, and the
        # node's own bulk bytes stay within the node cap. The relay's 1% cap is
        # the shared ProbeBudget, not this list.
        last = [t for t, p, _n, k in self._charges if p == pid and k == "bulk"]
        if last and now - max(last) < self.cfg.bulk_probe_window_ms:
            return False
        bulk_used = sum(n for t, _p, n, k in self._charges
                        if k == "bulk" and now - self.cfg.bulk_probe_window_ms < t <= now)
        return bulk_used + nbytes <= self.cfg.bulk_probe_node_cap_bytes

    def _commit_charge(self, now: int, pid: bytes, nbytes: int, kind: str) -> None:
        self._charges.append((now, pid, nbytes, kind))
        self.probe_log.append((now, pid, nbytes))
        if kind == "bulk":
            self.bulk_probes_sent += 1

    def _fail_probe(self, hold: int, now: int, pid: bytes, nbytes: int, kind: str) -> None:
        """Keep a reservation that the sender did not complete successfully."""
        self.budget.settle(hold, nbytes, retain=True)
        self._commit_charge(now, pid, nbytes, kind)

    def _emit_probe(self, pid: bytes, now: int, nbytes: int, kind: str) -> bool:
        """Reserve ``nbytes``, then hand that limit to the sender.

        Returns False when the shared allowance cannot take the reservation
        (the sender is not called). A partial failure keeps the reservation.
        A success charges the bytes the sender actually transmitted. A timeout
        or transport error is a failed probe: the reservation stays and the
        caller continues.
        """
        rec = self._records[pid]
        hold = self.budget.reserve(pid, nbytes, capacity_bps=rec["capacity_bps"], now_ms=now)
        if hold is None:
            return False
        ep = endpoint_for(rec, self.service, role="trainer")
        try:
            sample = probe_endpoint(ep, role="trainer", sampler=self._probe, byte_limit=nbytes)
        except OSError:
            # [DECISION] TimeoutError, ConnectionError, and any other OSError
            # from the sender are transport failures. Keep the reservation and
            # return as a failed probe so tick still evaluates SLO. DynError
            # and other faults still propagate after the reservation is kept.
            self._fail_probe(hold, now, pid, nbytes, kind)
            return True
        except Exception:
            # The reservation was taken before the sender ran. Keep it.
            self._fail_probe(hold, now, pid, nbytes, kind)
            raise
        # [DECISION] None or ok=False is a partial failure: the reservation stays
        # even when bytes_sent is smaller. A success charges bytes_sent (0 when
        # the sample omits a positive count) and releases the remainder.
        if not isinstance(sample, ProbeSample) or not sample.ok:
            self.budget.settle(hold, nbytes, retain=True)
            self._commit_charge(now, pid, nbytes, kind)
            return True
        sent = _uint("bytes_sent", sample.bytes_sent) if sample.bytes_sent else 0
        if sent > nbytes:
            self.budget.settle(hold, nbytes, retain=True)
            self._commit_charge(now, pid, nbytes, kind)
            raise DynError(DynStatus.RECORD_REJECTED, "probe exceeded byte limit")
        self.budget.settle(hold, sent, retain=False)
        self._commit_charge(now, pid, sent, kind)
        self._apply_probe(pid, sample, now)
        # A probe sample is part of the continuous B5.2.1 window. Judge it
        # before the next probe in this round can open the violation again.
        self._update_slo(now)
        # Active probes are samples (B5.1.2) and refresh the B5.3 freshness clock.
        # A sample inside the margin resets dwell even when a later probe in this
        # same round opens the margin again (B5.3).
        self._st[pid].last_sample_at = now
        self._update_margin(now)
        return True

    def _apply_probe(self, pid: bytes, sample: ProbeSample, now: int) -> None:
        # [DECISION] probe failures are not the B5.2 RPC-failure streak. SLO down_bps
        # stays on passive observe(); probes feed the score EWMA only.
        st = self._st[pid]
        half = self.cfg.ewma_half_life_ms
        # Active probes are samples (B5.1.2). dt<=0 replaces, so a probe in the
        # same millisecond as a passive sample still counts and can reset dwell.
        if sample.rtt_us is not None:
            rtt = _uint("rtt_us", sample.rtt_us)
            st.rtt, st.rtt_at = _bump(st.rtt, st.rtt_at, rtt, now, half)
            st.last_rtt = rtt
        if sample.down_bps is not None:
            down = _uint("down_bps", sample.down_bps)
            st.down, st.down_at = _bump(st.down, st.down_at, down, now, half)
        if sample.up_bps is not None:
            up = _uint("up_bps", sample.up_bps)
            st.up, st.up_at = _bump(st.up, st.up_at, up, now, half)

    def _bulk_round(self, now: int) -> None:
        nbytes = self.cfg.bulk_probe_bytes
        for rec in self._record_list:
            pid = rec["peer_id"]
            if not self._local_bulk_ok(pid, now, nbytes):
                continue
            self._emit_probe(pid, now, nbytes, "bulk")

    def _sampled_round(self, now: int) -> None:
        if self._primary is None or self._assignment is None:
            return
        nbytes = self.cfg.sampled_probe_bytes
        k = min(self.cfg.sampled_probe_k, max(0, len(self._records) - 1))
        if k <= 0:
            return
        ordered: list[bytes] = []
        for pid in self._assignment.standbys:
            if pid != self._primary and pid in self._records and pid not in ordered:
                ordered.append(pid)
        metrics, health = self._view(now)
        scored = _score_candidates(list(self._records), metrics, health, self.cfg)
        rest = sorted(self._records, key=lambda pid: (
            scored[pid][0] is None, -(scored[pid][0] or 0), pid))
        for pid in rest:
            if pid != self._primary and pid not in ordered:
                ordered.append(pid)
        sent = 0
        for pid in ordered:
            if sent >= k:
                break
            if self._emit_probe(pid, now, nbytes, "sampled"):
                sent += 1
