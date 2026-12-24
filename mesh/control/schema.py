"""Control-plane key paths and quorum-value schemas (CONTRACTS.md B0.3, B1.2.9, B3.x; Part A A0).

A small declarative schema layer over ``mesh.wire.cbor``: every quorum value is a
canonical CBOR map validated on encode and on decode. Packages that add records
(members, projection, placement, ...) build their schemas with the same ``Field``
and ``Schema`` types so that one validator enforces B1.2.9 everywhere.
"""

from __future__ import annotations

import hashlib
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache as _lru_cache
from typing import Any, Callable, Iterable

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus

DOMAINS = ("members", "ownership", "grants", "placement", "relays", "services")
RUN_STATUSES = ("OPENING", "GENESIS", "TRAINING", "DRAINING", "CLOSED")

_COMPONENT = re.compile(r"^[A-Za-z0-9_.:*-]{1,200}$")
_PARTITION = re.compile(r"^(0|[1-9][0-9]*)$")
_HEX = re.compile(r"^[0-9a-f]+$")


# ---------------------------------------------------------------------------
# Key paths
# ---------------------------------------------------------------------------

def component(value: Any) -> str:
    """One path-safe key component (no ``/``; ASCII identifier characters)."""
    if isinstance(value, bool):
        raise ValueError("bool is not a key component")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("negative key component")
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()  # B0.3: peer ids in paths are lowercase hex of the binary id
    if not isinstance(value, str) or not _COMPONENT.match(value):
        raise ValueError(f"unsafe key component {value!r}")
    return value


def rest(*parts: Any) -> str:
    """Join components into a partition-relative key suffix, e.g. rest('auth', pid, 1)."""
    if not parts:
        raise ValueError("empty key suffix")
    return "/".join(component(p) for p in parts)


@dataclass(frozen=True)
class Partition:
    """``P = /<run_id>/<domain>/<partition>/`` (A0-01, B0.3)."""

    run_id: str
    domain: str
    partition: str = "0"

    def __post_init__(self):
        if not ids.is_hex32(self.run_id):
            raise ValueError("run_id must be 32 lowercase hex")
        if self.domain not in DOMAINS:
            raise ValueError(f"unknown domain {self.domain!r}")
        object.__setattr__(self, "partition", str(self.partition))
        if not _PARTITION.match(self.partition):
            raise ValueError("partition must be a decimal with no leading zeros")

    @property
    def prefix(self) -> str:
        return f"/{self.run_id}/{self.domain}/{self.partition}/"

    def key(self, suffix: str) -> str:
        if not suffix or suffix.startswith("/") or "//" in suffix:
            raise ValueError(f"bad key suffix {suffix!r}")
        return self.prefix + suffix

    def suffix_of(self, key: str) -> str:
        if not key.startswith(self.prefix):
            raise ValueError(f"key {key!r} is outside partition {self.prefix}")
        return key[len(self.prefix):]

    @property
    def label(self) -> str:
        return f"{self.domain}/{self.partition}"


# Election key suffix: svc/<name>/<partition> (A0-03, B3.10.5)
def svc_key(name: str, partition: Partition) -> str:
    return rest("svc", name, partition.partition)


# ---------------------------------------------------------------------------
# Schema DSL (B1.2.9 schema pass; B1.7 type glossary)
# ---------------------------------------------------------------------------

UINT, TSTR, BSTR, BOOL, KID, PEER_ID, CID, DIGEST, UNIX_MS, PPM, F64BE = (
    "uint", "tstr", "bstr", "bool", "kid", "peer_id", "cid", "digest", "unix_ms", "ppm", "f64be")
HEX32, HEX64, MAP, ARRAY = "hex32", "hex64", "map", "array"


def _reject(msg: str) -> DynError:
    return DynError(DynStatus.RECORD_REJECTED, msg)


@dataclass(frozen=True)
class Field:
    name: str
    type: str
    required: bool = True
    choices: tuple | None = None
    length: int | None = None          # exact bstr length
    max_len: int | None = None         # bstr/tstr/array max length
    elem: Any = None                   # array element: a type name, a Field, or a Schema
    order: str | None = None           # "set" | ("iarray", fields)
    iarray: tuple[str, ...] | None = None
    schema: "Schema | None" = None     # nested map schema
    check: Callable[[Any], None] | None = None


def _check_scalar(name: str, typ: str, v: Any, f: Field | None = None) -> None:
    if typ in (UINT, UNIX_MS, PPM):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v >= 1 << 64:
            raise _reject(f"{name}: expected uint")
        if typ == PPM and v > 1_000_000:
            raise _reject(f"{name}: ppm out of range")
    elif typ == TSTR:
        if not isinstance(v, str):
            raise _reject(f"{name}: expected tstr")
    elif typ == HEX32:
        if not ids.is_hex32(v):
            raise _reject(f"{name}: expected 32 lowercase hex")
    elif typ == HEX64:
        if not ids.is_hex64(v):
            raise _reject(f"{name}: expected 64 lowercase hex")
    elif typ == BSTR:
        if not isinstance(v, bytes):
            raise _reject(f"{name}: expected bstr")
    elif typ == BOOL:
        if not isinstance(v, bool):
            raise _reject(f"{name}: expected bool")
    elif typ == KID:
        if not ids.is_kid(v):
            raise _reject(f"{name}: expected kid")
    elif typ == PEER_ID:
        if not isinstance(v, bytes) or not (2 <= len(v) <= 64):
            raise _reject(f"{name}: expected peer_id bstr")
    elif typ == CID:
        if not ids.is_cid(v):
            raise _reject(f"{name}: expected cid")
    elif typ == DIGEST:
        if not isinstance(v, bytes) or len(v) != 32:
            raise _reject(f"{name}: expected 32-byte digest")
    elif typ == F64BE:
        try:
            cbor.from_f64be(v)
        except cbor.CanonicalError as exc:
            raise _reject(f"{name}: {exc}") from None
    elif typ == MAP:
        if not isinstance(v, dict):
            raise _reject(f"{name}: expected map")
    else:
        raise ValueError(f"unknown schema type {typ}")


def _check_field(f: Field, v: Any) -> None:
    if f.type == ARRAY:
        if not isinstance(v, list):
            raise _reject(f"{f.name}: expected array")
        if f.max_len is not None and len(v) > f.max_len:
            raise _reject(f"{f.name}: too many elements")
        for i, e in enumerate(v):
            el = f.elem
            if isinstance(el, Schema):
                el.validate(e)
            elif isinstance(el, Field):
                _check_field(el, e)
            elif isinstance(el, str):
                _check_scalar(f"{f.name}[{i}]", el, e)
        try:
            if f.order == "set":
                cbor.check_set(v)
            elif f.iarray is not None:
                cbor.check_iarray(v, f.iarray)
        except cbor.CanonicalError as exc:
            raise DynError(exc.status, f"{f.name}: {exc}") from None
    else:
        _check_scalar(f.name, f.type, v, f)
        if f.schema is not None:
            f.schema.validate(v)
    if f.choices is not None and v not in f.choices:
        raise _reject(f"{f.name}: {v!r} not in {f.choices}")
    if f.length is not None and len(v) != f.length:
        raise _reject(f"{f.name}: length {len(v)} != {f.length}")
    if f.max_len is not None and f.type != ARRAY and len(v) > f.max_len:
        raise _reject(f"{f.name}: length exceeds {f.max_len}")
    if f.check is not None:
        f.check(v)


_ORIGINAL_CHECK_FIELD = _check_field
_ORIGINAL_CHECK_SCALAR = _check_scalar
_SCALAR_KINDS=(UINT,UNIX_MS,PPM,TSTR,HEX32,HEX64,BSTR,BOOL,KID,PEER_ID,CID,DIGEST,MAP)


@dataclass(frozen=True)
class Schema:
    record: str                         # B1.4 record name (quorum-value or signed)
    fields: tuple[Field, ...]
    version: int = 1
    max_size: int | None = None
    validator: Callable[[dict], None] | None = None   # cross-field rules
    _index: dict = field(default_factory=dict, compare=False, repr=False)
    _scalar_groups: list = field(default_factory=list, init=False, compare=False, repr=False)

    def __post_init__(self):
        self._index.update({f.name: f for f in self.fields})
        if "v" not in self._index:
            raise ValueError(f"schema {self.record} lacks v")
        group=[]
        def finish():
            if group:
                self._scalar_groups.append((tuple(group),tuple((f.name,_SCALAR_KINDS.index(f.type),
                    int(f.required),-1 if f.length is None else f.length,
                    -1 if f.max_len is None else f.max_len)+(() if f.choices is None else (f.choices,))
                    for f in group)))
                group.clear()
        for f in self.fields:
            if (type(f) is Field and type(f.name) is str and type(f.type) is str
                    and type(f.required) is bool and f.type in _SCALAR_KINDS
                    and (f.choices is None or type(f.choices) is tuple and len(f.choices)<=128
                        and all(type(choice) in (bool,int,str,bytes) for choice in f.choices))
                    and f.check is None and f.schema is None and f.elem is None
                    and (f.length is None or type(f.length) is int and f.length>=0)
                    and (f.max_len is None or type(f.max_len) is int and f.max_len>=0)):
                group.append(f)
            else:
                finish();self._scalar_groups.append(((f,),None))
        finish()

    def validate(self, value: Any) -> dict:
        if not isinstance(value, dict):
            raise _reject(f"{self.record}: not a map")
        v = value.get("v")
        if v is None:
            raise DynError(DynStatus.MISSING_FIELD, f"{self.record}.v")
        if isinstance(v, bool) or not isinstance(v, int) or v != self.version:
            # B1.2.9: a decoder implements every v it accepts; v1 decoders accept only v=1.
            raise DynError(DynStatus.UNKNOWN_FIELD if isinstance(v, int) and v > self.version
                           else DynStatus.RECORD_REJECTED, f"{self.record}: unsupported v={v!r}")
        native=getattr(cbor._native_container_encode,'scalar_fields',None)
        for fields,plan in self._scalar_groups:
            checked=False
            if (plan is not None and native is not None and _check_field is _ORIGINAL_CHECK_FIELD
                    and _check_scalar is _ORIGINAL_CHECK_SCALAR):
                try:checked=native(value,plan) is True
                except Exception:pass  # Optional math never owns the refusal.
            if checked:continue
            for f in fields:
                if f.name not in value:
                    if f.required:
                        raise DynError(DynStatus.MISSING_FIELD, f"{self.record}.{f.name}")
                    continue
                _check_field(f, value[f.name])
        extra = value.keys() - self._index.keys()
        if extra:
            raise DynError(DynStatus.UNKNOWN_FIELD, f"{self.record}: {sorted(extra)}")
        if self.validator is not None:
            self.validator(value)
        return value

    def encode(self, value: dict) -> bytes:
        self.validate(value)
        return cbor.encode(value, max_size=self.max_size)

    def decode(self, data: bytes) -> dict:
        try:
            value = cbor.decode(data, max_size=self.max_size)
        except cbor.CanonicalError as exc:
            raise DynError(exc.status, f"{self.record}: {exc}") from None
        return self.validate(value)


def F(name: str, typ: str, required: bool = True, **kw) -> Field:
    return Field(name, typ, required, **kw)


def context_fields() -> tuple[Field, ...]:
    """Effect context B1.4.1 / A0-04."""
    return (F("run_genesis_id", HEX32), F("run_id", HEX32), F("lineage_id", HEX32))


def binding_of(value: dict) -> dict:
    return {k: value[k] for k in ("run_genesis_id", "run_id", "lineage_id")}


# ---------------------------------------------------------------------------
# A1-owned quorum values
# ---------------------------------------------------------------------------

LINEAGE_BINDING = Schema("lineage-binding", (F("v", UINT), *context_fields()))


def _activation_check(r: dict) -> None:
    if r["term"] == 0:
        raise _reject("ActivationRecord.term must be nonzero")
    # [DECISION] A2-05 exact state declares no resets; A2-06 reconstruction
    # declares both cold optimizer and head reset. No other reset is allocated.
    expected = [] if r["mode"] == "exact" else cbor.sorted_set(["cold-optimizer", "head-reset"])
    if r["reset_flags"] != expected:
        raise _reject("ActivationRecord reset flags disagree with mode (A2-05/06)")


ACTIVATION_RECORD = Schema("activation", (
    F("v", UINT), F("block", UINT), F("mode", TSTR, choices=("exact", "head-reset")),
    F("reset_flags", ARRAY, elem=TSTR, order="set"), F("head_digest", DIGEST), F("fold_seq", UINT),
    F("consumed_vector_cid", CID), F("consumed_vector_digest", DIGEST), F("state_digest", DIGEST),
    F("term", UINT)), validator=_activation_check)  # C-RC2-47(b), activation/<block>

LEADER_RECORD = Schema("leader", (
    F("v", UINT), F("service", TSTR), F("partition", TSTR), F("principal_peer_id", PEER_ID),
    F("election_generation", UINT), F("lease_id", TSTR), F("certificate_digest", DIGEST), F("term", UINT)))

ELECTION_FLOOR = Schema("election-floor", (
    F("v", UINT), F("service", TSTR), F("generation", UINT), F("term", UINT),
    F("state", TSTR, choices=("OPEN", "TERMINAL"))))

RESULT_NAMES = tuple(s.name for s in DynStatus)

OPERATION_RECEIPT = Schema("op", (
    F("v", UINT), F("q", TSTR), F("payload_hash", DIGEST), F("result", TSTR, choices=RESULT_NAMES + ("NOOP", "UPDATE")),
    F("affected_keys", ARRAY, elem=TSTR), F("decision_digest", DIGEST), *context_fields(), F("term", UINT)))

# T-46 -> T-47, before the next coherent head can exist. The certified
# control-service signs these exact bytes; the original source transaction
# commits them with policy and its receipt. This document is never service
# authority on its own (see control.policy_decision).
POLICY_DECISION = Schema("policy-decision", (
    F("v", UINT), *context_fields(), F("previous_policy", BSTR), F("policy", BSTR),
    F("q", TSTR), F("payload_hash", DIGEST)))

def _package_entry_validate(e: Any) -> None:
    if not isinstance(e, dict) or set(e) != {"digest", "valid_from_token"}:
        raise _reject("packages[]: exactly {digest, valid_from_token}")
    _check_scalar("packages[].digest", DIGEST, e["digest"])
    _check_scalar("packages[].valid_from_token", UINT, e["valid_from_token"])


def _policy_validate(p: dict) -> None:
    if p["protocol_version_max"] < p["protocol_version_min"] or \
            p["protocol_version_max"] - p["protocol_version_min"] > 1:
        raise _reject("policy: RPC interval must satisfy 0 <= max-min <= 1 (B6.1.1)")
    allowed = {e["digest"] for e in p["packages"]}
    if allowed & set(p["packages_revoked"]):
        raise _reject("policy: a digest is both allowed and revoked (B6.2)")


POLICY_COPY = Schema("policy-copy", (
    F("v", UINT), F("policy_seq", UINT), F("source_revision", UINT), F("run_object_cid", CID),
    F("run_object_digest", DIGEST), F("run_status", TSTR, choices=RUN_STATUSES),
    F("protocol_version_min", UINT), F("protocol_version_max", UINT),
    F("packages", ARRAY, elem=Field("packages[]", MAP, check=_package_entry_validate), iarray=("digest",)),
    F("packages_revoked", ARRAY, elem=DIGEST, order="set"),
    F("admission_policy", TSTR), F("owner_policy", TSTR), F("capability_limits", CID), F("rate_limits", CID),
    F("partition_enablement", CID), F("source_policy_cid", CID), F("source_policy_digest", DIGEST),
    F("valid_from_tokens", UINT), F("rank_count", UINT), F("orders_cid", CID),
    F("controls_cid", CID), F("term", UINT)),   # controls_cid: C-RC2-13
    validator=_policy_validate)

ROUTE_SPEC_FIELDS = ("v", "route_generation", "domain", "partition", "ranges", "complete_cover_digest", "enabled", "term")


def _ranges_check(r: list) -> None:
    if any(r[i] >= r[i + 1] for i in range(len(r) - 1)):
        raise _reject("ranges must be ascending without duplicates")


ROUTE_RECORD = Schema("route", (
    F("v", UINT), F("route_generation", UINT), F("domain", TSTR, choices=DOMAINS),
    F("partition", TSTR, check=lambda x: None if _PARTITION.fullmatch(x) else (_ for _ in ()).throw(_reject("partition"))),
    F("ranges", ARRAY, elem=UINT, check=_ranges_check), F("complete_cover_digest", DIGEST),
    F("run_object_cid", CID), F("enabled", BOOL), F("term", UINT)))

RUN_OBJECT_POINTER = Schema("run-object-pointer", (
    F("v", UINT), F("term", UINT), F("record_cid", CID), F("record_digest", DIGEST)))

def _replay_validate(r: dict) -> None:
    if r["occupancy"] + r["reserved_slots"] > r["live_window"]:
        raise _reject("replay index: occupancy + reserved_slots exceeds live_window")


REPLAY_INDEX = Schema("replay-index", (
    F("v", UINT), F("term", UINT), F("scope", TSTR), F("retired_sequence_floor", UINT), F("live_window", UINT),
    F("occupancy", UINT), F("reserved_slots", UINT), F("archive_cid", CID), F("source_lineage", HEX32)),
    validator=lambda r: _replay_validate(r))

# [DECISION] GenesisInstall (T-57 `genesis` row). Part B names the T-57 row but has no table for it;
# this is the minimal schema; raised to the reviewer's contract queue as CONTRACTS v1-rc2 item C-RC2-1.
GENESIS_INSTALL = Schema("genesis-install", (
    F("v", UINT), *context_fields(), F("run_object_cid", CID), F("route_generation", UINT),
    F("state", TSTR, choices=("PENDING", "COMPLETE")), F("chunk_count", UINT), F("next_chunk", UINT),
    F("term", UINT)))


def lineage_binding(run_genesis_id: str, run_id: str, lineage_id: str) -> dict:
    return LINEAGE_BINDING.validate({"v": 1, "run_genesis_id": run_genesis_id, "run_id": run_id,
                                     "lineage_id": lineage_id})


def all_partitions(run_id: str) -> list[Partition]:
    """Stage 1: one partition per domain, path component 0 (A0-02)."""
    return [Partition(run_id, d, "0") for d in DOMAINS]


def iter_fields(schema: Schema) -> Iterable[str]:
    return (f.name for f in schema.fields)


# ---------------------------------------------------------------------------
# RunObject (B3.4) and route spec (B3.4.4)
# ---------------------------------------------------------------------------

TIMING_KEYS = ("T_hb", "T_hb_max", "T_rank", "T_coll", "session_ttl", "T_reconnect", "T_seal", "T_ready",
               "T_stale", "max_skew", "T_observe", "T_open_max")
PLACEMENT_TIMING_CEILINGS = {"copy_deadline_ms": 900_000, "cut_deadline_ms": 60_000}  # A9 N-14


def placement_timing(run_object: dict) -> dict[str, int]:
    """N-14: require explicit sealed placement deadlines; old seals grant no move authority."""
    timing = run_object["timing"]
    if any(k not in timing for k in PLACEMENT_TIMING_CEILINGS):
        raise DynError(DynStatus.MISSING_FIELD, "placement needs sealed copy_deadline_ms and cut_deadline_ms")
    for key, cap in PLACEMENT_TIMING_CEILINGS.items():
        if type(timing[key]) is not int or not 0 < timing[key] <= cap:
            raise _reject(f"timing.{key} must be 1..{cap} (N-14)")
    return {k: timing[k] for k in PLACEMENT_TIMING_CEILINGS}


def _timing_check(t: dict) -> None:
    # [DECISION] Pre-S4 signed objects stay valid for retained consumers. Placement
    # must call placement_timing; no deadline is synthesized for an old seal.
    if set(t) & PLACEMENT_TIMING_CEILINGS.keys():
        if not PLACEMENT_TIMING_CEILINGS.keys() <= t.keys():
            raise _reject("timing needs both copy_deadline_ms and cut_deadline_ms (N-14)")
        placement_timing({"timing": t})
    for k in TIMING_KEYS:
        if not isinstance(t.get(k), int) or isinstance(t.get(k), bool) or t[k] <= 0:
            raise _reject(f"timing.{k} must be a positive uint (ms)")
    for k, v in t.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise _reject(f"timing.{k} must be uint")
    if not (t["T_hb"] < t["T_hb_max"] < t["T_rank"] <= t["T_coll"] < t["session_ttl"] - t["T_reconnect"]):
        raise _reject("timing violates T_hb < T_hb_max < T_rank <= T_coll < session_ttl - T_reconnect (B3.4.5)")
    if t["T_hb_max"] > t["T_stale"]:
        raise _reject("timing violates T_hb_max <= T_stale")


# B3.4.5 `limits`: every key named there, uint; batch ceilings may only be LOWER than the worked fits.
LIMIT_KEYS = ("max_txn_ops", "max_request_bytes", "max_value_bytes", "p99_value_bytes", "expert_publish_blocks",
              "orphan_batch_blocks", "tile_completion_batch", "mailbox_catalog_batch", "faa_contributor_batch",
              "heartbeat_batch", "projection_batch", "replay_window_keys", "max_parts_per_range",
              "archive_reserve_keys", "at31_sustained_txn_per_s", "at31_burst_txn_per_s", "at31_burst_window_s",
              "at31_leases", "at31_watches", "grant_target_s", "young_grant_s", "cas_retry_min_ms", "cas_retry_max_ms",
              "store_retry_min_ms", "store_retry_max_ms", "rpc_submit_deadline_ms", "rpc_query_deadline_ms",
              "repair_retry_min_ms", "repair_retry_max_ms", "copy_overlap_max", "normal_replicas_min",
              "handoffs_per_donor", "adoptions_per_target", "placement_moves_per_relay", "learner_catchup_ms",
              "member_api_deadline_ms", "target_retries", "active_workflow_budget_ms")
LIMIT_CEILINGS = {"max_txn_ops": 100, "max_request_bytes": 1048576, "max_value_bytes": 262144,
                  "p99_value_bytes": 32768, "expert_publish_blocks": 13, "orphan_batch_blocks": 13,
                  "tile_completion_batch": 9, "mailbox_catalog_batch": 8, "faa_contributor_batch": 13,
                  "heartbeat_batch": 9}


def _limits_check(lim: dict) -> None:
    missing = [k for k in LIMIT_KEYS if k not in lim]
    if missing:
        raise DynError(DynStatus.MISSING_FIELD, f"limits lacks {missing}")
    unknown = set(lim) - set(LIMIT_KEYS)
    if unknown:
        raise DynError(DynStatus.UNKNOWN_FIELD, f"limits has {sorted(unknown)}")
    for k, v in lim.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise _reject(f"limits.{k} must be uint")
    for k, cap in LIMIT_CEILINGS.items():
        if lim[k] > cap or lim[k] == 0:
            raise _reject(f"limits.{k} must be 1..{cap}")
    if lim["cas_retry_min_ms"] > lim["cas_retry_max_ms"] or lim["store_retry_min_ms"] > lim["store_retry_max_ms"] \
            or lim["repair_retry_min_ms"] > lim["repair_retry_max_ms"]:
        raise _reject("limits retry min > max")


def _geometry_check(g: dict) -> None:
    for k in ("layers", "experts", "B", "slots"):
        if isinstance(g.get(k), bool) or not isinstance(g.get(k), int) or g[k] <= 0:
            raise _reject(f"geometry.{k} must be a positive uint")
    if set(g) != {"layers", "experts", "B", "slots"}:
        raise _reject("geometry keys are exactly layers, experts, B, slots")
    if g["slots"] != g["layers"] * g["experts"]:
        raise _reject("geometry.slots != layers * experts")


def _run_object_validate(r: dict) -> None:
    if r["protocol_version_max"] not in (r["protocol_version_min"], r["protocol_version_min"] + 1):
        raise _reject("run object RPC interval must be [min, min] or [min, min+1]")
    if r["probation_windows"] == 0:
        raise _reject("probation_windows 0")
    lim = r["limits"]
    for k in ("replay_window_keys", "max_parts_per_range", "archive_reserve_keys"):
        if k in lim and lim[k] != r[k]:
            raise _reject(f"limits.{k} disagrees with the top-level field (B3.4.5)")
    if cbor.from_f64be(r["norm_max"]) <= 0:
        raise _reject("norm_max must be positive")
    if r["quorum_f_den"] == 0 or r["quorum_f_num"] > r["quorum_f_den"]:
        raise _reject("quorum_f must be num/den with 0 < den and num <= den")
    if r["weight_mode"] != "equal-node":
        raise _reject("v1 verifiers reject unknown weight modes (B3.4.1)")
    for k in ("retained_head_window", "rank_count", "replay_window_keys", "max_parts_per_range", "max_range_tokens",
              "max_part_tokens", "w_min", "max_outstanding_ranges"):
        if r[k] == 0:
            raise _reject(f"{k} must be nonzero")
    # Stage 1 seals (B3.4 table): reject values a v1 Stage 1 verifier must not accept.
    stage1 = {"rank_count": 8, "quorum_f_num": 1, "quorum_f_den": 2, "w_min": 1, "max_outstanding_ranges": 2,
              "young_outstanding_ranges": 1, "admission_policy": "token-v1", "owner_policy": "ss-10",
              "capability_policy": "class-caps", "durability_mode": "two-copy", "diversity_mode": "operator",
              "replay_window_keys": 256, "max_parts_per_range": 60, "archive_reserve_keys": 8,
              "protocol_version_min": 1, "domain_version": 1, "retained_head_window": 64, "probation_windows": 1800,
              "weight_mode": "equal-node", "abandon_budget_ppm": 5000, "max_range_tokens": 64000000,
              "max_part_tokens": 1000000, "rendezvous_enabled": False}
    for k, want in stage1.items():
        if r[k] != want:
            raise _reject(f"Stage 1 seals {k}={want!r}")
    if r["young_outstanding_ranges"] > r["max_outstanding_ranges"]:
        raise _reject("young_outstanding_ranges > max_outstanding_ranges")
    if r["archive_reserve_keys"] >= r["replay_window_keys"]:
        raise _reject("archive_reserve_keys must stay inside the replay window")
    if any(k not in TIMING_KEYS and k not in PLACEMENT_TIMING_CEILINGS and not k.startswith("T_") for k in r["timing"]):
        raise _reject("unknown timing key")
    if r["timing"]["T_open_max"] < r["timing"]["T_ready"]:
        raise _reject("timing.T_open_max must be >= T_ready")


RUN_OBJECT = Schema("run-object", (
    F("v", UINT), *context_fields(), F("protocol_version_min", UINT), F("protocol_version_max", UINT),
    F("domain_version", UINT, choices=(1,)), F("geometry", MAP, check=_geometry_check),
    F("packages", ARRAY, elem=Field("packages[]", MAP, check=_package_entry_validate), iarray=("digest",)),
    F("corpus_manifest_cid", CID, required=False), F("norm_max", F64BE), F("admission_policy", TSTR),
    F("allowed_capacity_classes", ARRAY, elem=TSTR, order="set"),
    F("token_issuer_kids", ARRAY, elem=KID, order="set"), F("rank_count", UINT), F("weight_mode", TSTR),
    F("quorum_f_num", UINT), F("quorum_f_den", UINT), F("w_min", UINT), F("max_outstanding_ranges", UINT),
    F("young_outstanding_ranges", UINT), F("probation_windows", UINT), F("abandon_budget_ppm", PPM),
    F("lead_fleet_tokens", UINT, required=False), F("lead_young_tokens", UINT, required=False),
    F("lead_young_inc_tokens", UINT, required=False), F("max_range_tokens", UINT), F("max_part_tokens", UINT),
    F("replay_window_keys", UINT), F("max_parts_per_range", UINT), F("archive_reserve_keys", UINT),
    F("retained_head_window", UINT), F("route_generation", UINT), F("route_map_cid", CID),
    F("route_map_digest", DIGEST), F("owner_policy", TSTR), F("capability_policy", TSTR),
    F("durability_mode", TSTR), F("diversity_mode", TSTR), F("timing", MAP, check=_timing_check),
    F("limits", MAP, check=_limits_check), F("selection", MAP), F("rendezvous_enabled", BOOL),
    F("failpoints", BOOL), F("m_min", UINT, required=False), F("reserve", UINT, required=False),
    F("residency_caps", MAP, required=False), F("genesis_seed", BSTR, length=32),
    F("genesis_digest", DIGEST, required=False), F("canon_corpus", MAP, required=False)),
    validator=_run_object_validate)


def route_spec(route_generation: int, domains_partitions: list[tuple[str, str, list[int]]], *,
               enabled: bool = True, term: int = 1) -> list[dict]:
    """Route-spec array (B3.4.4): iarray(domain, partition) of maps WITHOUT run_object_cid."""
    cover = cbor.sorted_iarray([{"domain": d, "partition": p, "ranges": list(r)} for d, p, r in domains_partitions],
                               ("domain", "partition"))
    cover_digest = __import__("hashlib").sha256(cbor.encode(cover)).digest()
    elems = [{"v": 1, "route_generation": route_generation, "domain": d, "partition": p, "ranges": list(r),
              "complete_cover_digest": cover_digest, "enabled": enabled, "term": term}
             for d, p, r in domains_partitions]
    return cbor.sorted_iarray(elems, ("domain", "partition"))


def route_map_commitments(spec: list[dict]) -> tuple[bytes, bytes]:
    b = cbor.encode(spec)
    return ids.cid(b), __import__("hashlib").sha256(b).digest()


# ---------------------------------------------------------------------------
# Heads (B3.3) — A1 head service
# ---------------------------------------------------------------------------

SNAPSHOT_FIELDS = ("relay_set_cid", "run_object_cid", "crl_cid", "voter_list_cid", "policy_cid",
                   "own_snapshot_cid", "home_snapshot_cid", "tile_snapshot_cid", "mbox_snapshot_cid",
                   "participant_term_snapshot_cid", "fence_snapshot_cid", "xfer_snapshot_cid")

CONTROL_HEAD = Schema("control-head", (
    F("v", UINT), *context_fields(), F("lineage_generation", UINT), F("seq", UINT), F("predecessor_digest", DIGEST),
    F("time_unix_ms", UNIX_MS), F("signer_key_id", KID), *(F(n, CID) for n in SNAPSHOT_FIELDS),
    F("head_bundle_cid", CID), F("single_region", BOOL)), max_size=8192)

HEAD_POINTER = Schema("head-pointer", (
    F("v", UINT), *context_fields(), F("lineage_generation", UINT), F("seq", UINT), F("head_cid", CID),
    F("time_unix_ms", UNIX_MS), F("predecessor_lineage_id", HEX32, required=False)),
    validator=lambda h: _hp_validate(h))


def _hp_validate(h: dict) -> None:
    if (h["lineage_generation"] > 0) != ("predecessor_lineage_id" in h):
        raise _reject("predecessor_lineage_id is required iff lineage_generation > 0")


# [DECISION] HeadsCurrent (`services/0/heads/current`): Part A T-43 names it, Part B has no table.
# Contract queue item C-RC2-2.
HEADS_CURRENT = Schema("heads-current", (
    F("v", UINT), F("term", UINT), F("lineage_id", HEX32), F("seq", UINT), F("body_cid", CID),
    F("body_digest", DIGEST)))

def _heads_floor_validate(r: dict) -> None:
    if r["retained_window"] == 0:
        raise _reject("HeadsFloor.retained_window must be nonzero (B3.3.5)")


def _heads_window_validate(r: dict) -> None:
    if r["retained_window"] == 0:
        raise _reject("HeadsWindow.retained_window must be nonzero (B3.3.5)")
    if r["occupancy"] > r["retained_window"]:
        raise _reject("HeadsWindow.occupancy exceeds retained_window (B3.3.5)")


HEADS_FLOOR = Schema("heads-floor", (
    F("v", UINT), F("term", UINT), F("seq", UINT), F("retained_window", UINT), F("closure_digest", DIGEST)),
    validator=_heads_floor_validate)

HEADS_WINDOW = Schema("heads-window", (
    F("v", UINT), F("term", UINT), F("occupancy", UINT), F("retained_window", UINT)),
    validator=_heads_window_validate)

SNAPSHOT_INDEX = Schema("snapshot-index", (
    F("v", UINT), F("term", UINT), F("snapshot_cid", CID), F("snapshot_count", UINT),
    F("validation_chunk_receipts", CID), F("source_vector_cid", CID), F("source_vector_digest", DIGEST),
    F("dependency_vector_cid", CID), F("coherent_policy_generation", UINT)))

HEAD_BUNDLE = Schema("head-bundle", (
    F("v", UINT), F("seq", UINT), F("snapshot_commitments", MAP,
                                    check=lambda m: None if set(m) == set(SNAPSHOT_FIELDS) and all(ids.is_cid(x) for x in m.values())
                                    else (_ for _ in ()).throw(_reject("snapshot_commitments keys"))),
    F("snapshot_cid", CID), F("snapshot_count", UINT), F("source_vector_cid", CID), F("dependency_vector_cid", CID),
    F("coherent_policy_generation", UINT)))

RETENTION_ROOT = Schema("retention-root", (
    F("v", UINT), F("term", UINT), F("object", TSTR), F("root_kind", TSTR), F("cid", CID),
    F("source_decision", DIGEST), F("pin_generation", UINT)))

def snapshot_bytes(elements: list[dict]) -> bytes:
    """B3.12.1: canonical iarray(domain, partition, k) of {domain, partition, k, row}."""
    for e in elements:
        if not isinstance(e, dict) or set(e) != {"domain", "partition", "k", "row"} or not isinstance(e["row"], bytes):
            raise _reject("snapshot element must be exactly {domain, partition, k, row}")
        if e["domain"] not in DOMAINS or not isinstance(e["partition"], str) or not _PARTITION.fullmatch(e["partition"]):
            raise _reject("snapshot element domain/partition")
        if not isinstance(e["k"], str) or not e["k"] or e["k"].startswith("/") or "//" in e["k"]:
            raise _reject("snapshot element key suffix")
        try:
            cbor.check(e["row"])          # every quorum value is canonical CBOR (B0.1)
        except cbor.CanonicalError as exc:
            raise _reject(f"snapshot row {e['k']} is not canonical CBOR: {exc}") from None
    cbor.check_iarray(elements, ("domain", "partition", "k"))
    return cbor.encode(elements)


SOURCE_VECTOR_ENTRY = Schema("source-vector-entry", (
    F("v", UINT, required=False), F("domain", TSTR, choices=DOMAINS), F("partition", TSTR,
                                                                      check=lambda x: None if _PARTITION.fullmatch(x) else (_ for _ in ()).throw(_reject("partition"))),
    F("lineage_id", HEX32), F("revision", UINT), F("digest", DIGEST)))


def source_vector_bytes(entries: list[dict]) -> bytes:
    for e in entries:
        if set(e) != {"domain", "partition", "lineage_id", "revision", "digest"}:
            raise _reject("source-vector entry keys")
        SOURCE_VECTOR_ENTRY.validate(dict(e, v=1))
    cbor.check_iarray(entries, ("domain", "partition", "lineage_id"))
    return cbor.encode(entries)


def dependency_vector_bytes(entries: list[dict]) -> bytes:
    for e in entries:
        if set(e) != {"cid", "record"} or not ids.is_cid(e["cid"]) or not isinstance(e["record"], str):
            raise _reject("dependency-vector entry keys")
    cbor.check_iarray(entries, ("cid",))
    return cbor.encode(entries)


# ---------------------------------------------------------------------------
# Quorum membership (B3.3.4) and cluster genesis (B3.11)
# ---------------------------------------------------------------------------

def _membership_validate(m: dict) -> None:
    if set(m["voter_ids"]) & set(m["learner_ids"]):
        raise _reject("voter_ids and learner_ids overlap")
    pre = {k: m[k] for k in ("v", "term", "cluster_id", "etcd_cluster_id", "membership_revision", "voter_ids",
                             "learner_ids")}
    if __import__("hashlib").sha256(cbor.encode(pre)).digest() != m["member_list_digest"]:
        raise _reject("member_list_digest is not SHA-256 of the ClusterMembership preimage")


CLUSTER_MEMBERSHIP = Schema("cluster-membership", (
    F("v", UINT), F("term", UINT), F("cluster_id", HEX32), F("etcd_cluster_id", TSTR),
    F("membership_revision", UINT), F("member_list_digest", DIGEST),
    F("voter_ids", ARRAY, elem=PEER_ID, order="set"), F("learner_ids", ARRAY, elem=PEER_ID, order="set")),
    validator=_membership_validate)


def membership_digest(m: dict) -> bytes:
    pre = {k: m[k] for k in ("v", "term", "cluster_id", "etcd_cluster_id", "membership_revision", "voter_ids",
                             "learner_ids")}
    return __import__("hashlib").sha256(cbor.encode(pre)).digest()


QUORUM_PHASES = ("ADD_INTENT", "LEARNER_ADDED", "PROMOTE_INTENT", "PROMOTED", "REMOVE_INTENT", "DONE")

def _qcr_validate(r: dict) -> None:
    if r["old_member_ids"] != r["prev_voter_ids"]:
        raise _reject("prev_voter_ids must equal old_member_ids")
    if r["steady_cardinality"] not in (3, 5):
        raise _reject("steady_cardinality must be 3 or 5")
    if r["phase"] in ("LEARNER_ADDED", "PROMOTED", "DONE") and "api_result" not in r:
        raise _reject(f"api_result required at {r['phase']}")
    if r["phase"] == "PROMOTED" and "catchup_receipt" not in r:
        raise _reject("catchup_receipt required at PROMOTED")
    pre = {k: v for k, v in r.items() if k != "decision_digest"}
    if __import__("hashlib").sha256(cbor.encode(pre)).digest() != r["decision_digest"]:
        raise _reject("decision_digest mismatch")
    old, new, t, steady = set(r["old_member_ids"]), set(r["new_member_ids"]), r["target_peer_id"], r["steady_cardinality"]
    phase = r["phase"]
    if len(new) < 3 or len(new) > 6:
        raise _reject("voting cardinality outside 3..6")
    # B3.3.4: the role is the array the phase writes (Stage 1 replacement workflow).
    want_role = "learner" if phase in ("ADD_INTENT", "LEARNER_ADDED") else "voter"
    if r["role"] != want_role:
        raise _reject(f"{phase} requires role={want_role}")
    if phase in ("ADD_INTENT", "LEARNER_ADDED", "PROMOTE_INTENT", "REMOVE_INTENT"):
        if new != old:
            raise _reject(f"{phase} must not change the voter set")
        if phase in ("ADD_INTENT", "LEARNER_ADDED") and (len(old) != steady or t in old or r["role"] != "learner"):
            raise _reject("learner phases run at steady cardinality on a non-voter target")
        if phase == "PROMOTE_INTENT" and (len(old) != steady or t in old):
            raise _reject("PROMOTE_INTENT target must be a learner at steady cardinality")
        if phase == "REMOVE_INTENT" and (len(old) != steady + 1 or t not in old):
            raise _reject("REMOVE_INTENT runs at steady+1 on a voter target")
    elif phase == "PROMOTED":
        if new != old | {t} or t in old or len(new) != steady + 1:
            raise _reject("PROMOTED must add exactly the target, raising cardinality by 1")
    elif phase == "DONE":
        if new != old - {t} or t not in old or len(new) != steady:
            raise _reject("DONE must remove exactly the target and restore steady cardinality")
        if 2 * len(new & old) <= len(old):
            raise _reject("survivors are not a majority of prev_voter_ids")
    survivors = sorted(new & old, key=cbor.encode)
    proof = __import__("hashlib").sha256(cbor.encode({"prev_voter_ids": r["prev_voter_ids"],
                                                       "survivors": survivors})).digest()
    if proof != r["quorum_proof"]:
        raise _reject("quorum_proof mismatch")


QUORUM_CHANGE = Schema("membership-change", (
    F("v", UINT), *context_fields(), F("cluster_id", HEX32), F("etcd_cluster_id", TSTR), F("workflow_id", HEX32),
    F("operator_decision_digest", DIGEST), F("phase", TSTR, choices=QUORUM_PHASES),
    F("steady_cardinality", UINT), F("target_peer_id", PEER_ID), F("role", TSTR, choices=("voter", "learner")),
    F("old_member_ids", ARRAY, elem=PEER_ID, order="set"), F("new_member_ids", ARRAY, elem=PEER_ID, order="set"),
    F("prev_voter_ids", ARRAY, elem=PEER_ID, order="set"),
    F("endpoints", ARRAY, elem=Field("endpoints[]", MAP, check=lambda e: _endpoint_check(e)), max_len=4),
    F("api_intent", TSTR), F("api_result", TSTR, required=False), F("member_list_digest", DIGEST),
    F("catchup_receipt", CID, required=False), F("quorum_proof", DIGEST), F("membership_revision", UINT),
    F("decision_digest", DIGEST), F("term", UINT)),
    validator=_qcr_validate)

MEMBERSHIP_CATCHUP = Schema("membership-catchup", (
    F("v", UINT), *context_fields(), F("cluster_id", HEX32), F("etcd_cluster_id", TSTR), F("workflow_id", HEX32),
    F("peer_id", PEER_ID), F("etcd_member_id", TSTR), F("role_cert_cid", CID), F("membership_revision", UINT),
    F("applied_index", UINT)))

CLUSTER_GENESIS = Schema("cluster-genesis", (
    F("v", UINT), F("run_genesis_id", HEX32), F("run_id", HEX32), F("cluster_id", HEX32), F("lineage_id", HEX32),
    F("etcd_cluster_id", TSTR), F("initial_voters", ARRAY, elem=PEER_ID, order="set"),
    F("control_service_cert_cid", CID), F("created_unix_ms", UNIX_MS)))

def _voter_list_validate(vl: dict) -> None:
    vs = {m["peer_id"] for m in vl["voters"]}
    ls = {m["peer_id"] for m in vl["learners"]}
    if vs & ls:
        raise _reject("peer id in both voters and learners")
    for arr, role in ((vl["voters"], "voter"), (vl["learners"], "learner")):
        for m in arr:
            if set(m) != {"peer_id", "etcd_member_id", "operator_id", "role", "role_cert_cid", "membership_revision",
                          "endpoints"} or m["role"] != role:
                raise _reject("voter-list member map")
            if not isinstance(m["endpoints"], list) or not (1 <= len(m["endpoints"]) <= 4):
                raise _reject("voter-list member endpoints 1..4")
            for e in m["endpoints"]:
                _endpoint_check(e)
            if not any(e["service"] == "etcd" for e in m["endpoints"]):
                raise _reject("voter-list member needs a service=etcd endpoint")
            _check_scalar("peer_id", PEER_ID, m["peer_id"])
            _check_scalar("etcd_member_id", TSTR, m["etcd_member_id"])
            _check_scalar("operator_id", TSTR, m["operator_id"])
            _check_scalar("role_cert_cid", CID, m["role_cert_cid"])
            _check_scalar("membership_revision", UINT, m["membership_revision"])
            if not (1 <= m["membership_revision"] <= vl["membership_revision"]):
                raise _reject("member addition revision must be 1..list membership_revision")
    if not (3 <= len(vl["voters"]) <= 6):
        raise _reject("voter cardinality outside 3..6")


VOTER_LIST = Schema("voter-list", (
    F("v", UINT), F("run_genesis_id", HEX32), F("run_id", HEX32), F("cluster_id", HEX32), F("etcd_cluster_id", TSTR),
    F("lineage_id", HEX32), F("membership_revision", UINT), F("seq", UINT),
    F("voters", ARRAY, elem=MAP, iarray=("peer_id",)), F("learners", ARRAY, elem=MAP, iarray=("peer_id",))),
    validator=_voter_list_validate)


# ---------------------------------------------------------------------------
# Relays (B3.2) — schemas shared by the relay registry (A2), heads (A1), discovery (X2/Y)
# ---------------------------------------------------------------------------

_BACKEND_ID = re.compile(r"admin:[a-z0-9-]{1,32}/[A-Za-z0-9._-]{1,32}")


def _endpoint_check(e: dict) -> None:
    allowed = {"family", "service", "transport", "multiaddr", "backend_network_id"}
    if not isinstance(e, dict) or not {"family", "service", "transport", "multiaddr"} <= set(e) or set(e) - allowed:
        raise _reject("Endpoint keys (B3.2.1)")
    if e["family"] not in ("public", "backend") or e["service"] not in ("discovery", "bulk", "etcd") \
            or e["transport"] not in ("tcp", "quic", "tls"):
        raise _reject("Endpoint family/service/transport")
    if not isinstance(e["multiaddr"], bytes) or not (1 <= len(e["multiaddr"]) <= 256):
        raise _reject("Endpoint multiaddr must be 1..256 bytes")
    has_id = "backend_network_id" in e
    if (e["family"] == "backend") != has_id:
        raise _reject("backend_network_id is required iff family=backend")
    if has_id and (not isinstance(e["backend_network_id"], str) or len(e["backend_network_id"]) > 64
                   or _BACKEND_ID.fullmatch(e["backend_network_id"]) is None):
        raise _reject("backend_network_id grammar (B3.2.2)")


def endpoint_field(name: str, family: str, *, required: bool, max_len: int, min_len: int) -> Field:
    def check(arr: list) -> None:
        if not (min_len <= len(arr) <= max_len):
            raise _reject(f"{name}: {min_len}..{max_len} endpoints")
        for e in arr:
            if e.get("family") != family:
                raise _reject(f"{name}: every endpoint must be family={family}")
    return F(name, ARRAY, required, elem=Field(f"{name}[]", MAP, check=_endpoint_check), check=check)


def _relay_record_validate(r: dict) -> None:
    if r["relay_id"] != r["peer_id"].hex():
        raise _reject("relay_id must equal hex(peer_id) in Stage 1")
    if r["role_cert_cid"] not in r["certificates"]:
        raise _reject("certificates must include role_cert_cid")
    if not (1 <= r["capacity_slots"] <= 10_000) or r["capacity_bps"] < 1:
        raise _reject("capacity bounds")
    if (r["status"] == "gone") != ("gone_reason" in r):
        raise _reject("gone_reason is required iff status=gone")
    # C-RC2-12: genesis-installed (initial_voters) RelayRecords are active WITHOUT probe receipts; T-48
    # admission (S4) requires them and enforces that in its own transaction, not in the value schema.


RELAY_RECORD = Schema("relay", (
    F("v", UINT), F("relay_id", TSTR), F("peer_id", PEER_ID), F("role_cert_cid", CID),
    F("certificates", ARRAY, elem=CID), F("operator_id", TSTR), F("region", TSTR), F("failure_domain", TSTR),
    endpoint_field("public_endpoints", "public", required=True, max_len=8, min_len=1),
    endpoint_field("backend_endpoints", "backend", required=False, max_len=8, min_len=0),
    F("configured_backend_network_ids", ARRAY, elem=TSTR, order="set"), F("capacity_slots", UINT),
    F("capacity_bps", UINT), F("probe_receipts_cid", CID, required=False), F("package_digest", DIGEST),
    F("protocols", ARRAY, elem=TSTR, order="set"),
    F("status", TSTR, choices=("joining", "active", "draining", "gone")), F("gone_reason", TSTR, required=False),
    F("term", UINT), F("peer_seq", UINT)),
    validator=_relay_record_validate)


def _relay_set_validate(rs: dict) -> None:
    for e in rs["entries"]:
        RELAY_RECORD.validate(e)
        if e["status"] != "active":
            raise _reject("RelaySet entries must be status=active (B3.2.3)")


RELAY_SET = Schema("relay-set", (
    F("v", UINT), F("run_id", HEX32), F("lineage_id", HEX32), F("set_seq", UINT), F("run_genesis_id", HEX32),
    F("entries", ARRAY, elem=MAP, iarray=("peer_id",))),
    validator=_relay_set_validate)


CRL_REVOKED = Schema("crl-revoked", (F("v", UINT, required=False), F("issuer_kid", KID), F("serial", UINT),
                                     F("revoked_unix_ms", UNIX_MS)))
CRL_REVOKED_TOKEN = Schema("crl-revoked-token", (F("v", UINT, required=False), F("issuer_kid", KID),
                                                 F("token_id", TSTR), F("revoked_unix_ms", UNIX_MS)))


def _crl_validate(c: dict) -> None:
    for e in c["revoked"]:
        if not isinstance(e, dict) or set(e) != {"issuer_kid", "serial", "revoked_unix_ms"}:
            raise _reject("crl revoked entry keys")
        CRL_REVOKED.validate(dict(e, v=1))
        if e["serial"] < 1:
            raise _reject("crl serial must be >= 1")
    for e in c["revoked_tokens"]:
        if not isinstance(e, dict) or set(e) != {"issuer_kid", "token_id", "revoked_unix_ms"}:
            raise _reject("crl revoked_tokens entry keys")
        CRL_REVOKED_TOKEN.validate(dict(e, v=1))
    if c["seq"] < 1:
        raise _reject("crl seq starts at 1")


# CrlDoc (B2.2), signed by the control-service key. Root assertions are verified by package B.
CRL_DOC = Schema("crl", (
    F("v", UINT), *context_fields(), F("seq", UINT), F("time_unix_ms", UNIX_MS),
    F("revoked", ARRAY, elem=MAP, iarray=("issuer_kid", "serial")),
    F("revoked_tokens", ARRAY, elem=MAP, iarray=("issuer_kid", "token_id")),
    F("root_assertions", ARRAY, elem=BSTR)),
    validator=_crl_validate)


def crl_successor_ok(prev: dict, new: dict) -> bool:
    """B2.2.1: a newer CRL keeps every previous serial, token id and root assertion."""
    if new["seq"] < prev["seq"]:
        return False
    old_s = {(e["issuer_kid"], e["serial"]) for e in prev["revoked"]}
    new_s = {(e["issuer_kid"], e["serial"]) for e in new["revoked"]}
    old_t = {(e["issuer_kid"], e["token_id"]) for e in prev["revoked_tokens"]}
    new_t = {(e["issuer_kid"], e["token_id"]) for e in new["revoked_tokens"]}
    return old_s <= new_s and old_t <= new_t and set(prev["root_assertions"]) <= set(new["root_assertions"])

# FIN-SCHEMA-1: explicit opt-in dispatch; unported boundaries retain strict v1.
RUN_OBJECT_V1 = RUN_OBJECT
POLICY_COPY_V1 = POLICY_COPY
PRODUCTION_CLASSES = ("spark-gb10-128", "m5max-128")
EXECUTION_PROFILES = ("production", "cpu", "sim")


def _bounded_record(value, cap):
    try:
        cbor.check_encoded_size(value, cap)
    except cbor.CanonicalError as exc:
        raise DynError(DynStatus.REFUSED_LIMIT if exc.status == "SIZE_LIMIT" else DynStatus.RECORD_REJECTED,
                       str(exc)) from None


def _flat_record(value, fields, *, versioned=False):
    """C-RC2-55.9/57, including the unversioned R2/T4 maps."""
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise _reject("sealed record must be a text-keyed map")
    if any(isinstance(value.get(k), dict) for k in ("limits", "timing")):
        raise _reject("nested policy limits/timing are forbidden")
    if versioned and "v" in value:
        if type(value["v"]) is not int or value["v"] < 1:
            raise _reject("policy v must be a positive uint")
        if value["v"] != 1:
            raise DynError(DynStatus.UNKNOWN_FIELD, "unknown policy version")
    extra = set(value) - {f.name for f in fields}
    if extra:
        raise DynError(DynStatus.UNKNOWN_FIELD, f"unknown policy keys: {sorted(extra)}")
    for f in fields:
        if f.name not in value:
            if f.required:
                raise DynError(DynStatus.MISSING_FIELD, f"policy.{f.name}")
        else:
            _check_field(f, value[f.name])
    return value


def _positive(value):
    if value == 0:
        raise _reject("positive uint required")


def _uint_fields(*names):
    return tuple(F(k, UINT) for k in names)


POLICY_FIELDS = {
    "standby_policy": _uint_fields("v", "standby_generation", "promote_bound_ms", "standbys_per_block"),
    "verification_policy": (*_uint_fields("v", "duplicate_num", "duplicate_den", "cosine_num", "cosine_den",
        "min_checks", "max_disagreements"), F("selection_key_digest", DIGEST),
        F("trusted_verifiers", ARRAY, elem=HEX64, order="set")),
    "aggregation_policy": _uint_fields("v", "clip_ratio_ppm", "norm_ratio_ppm", "stale_ratio_ppm",
        "cosine_floor_ppm", "reputation_decay_ppm", "malicious_fraction_ppm", "false_ejection_ceiling_ppm"),
    "async_policy": (*_uint_fields("v", "staleness_bound_rounds", "weight_denominator"),
        F("weight_numerators", ARRAY, elem=UINT), *_uint_fields("async_fraction_cap_num", "async_fraction_cap_den", "max_record_bytes")),
    "sybil_policy": _uint_fields("vouch_max_record_bytes", "vouch_max_lifetime_ms", "puzzle_cost_bits",
        "puzzle_max_record_bytes", "puzzle_challenge_ttl_ms", "bucket_capacity", "bucket_per_operator",
        "bucket_per_ipv4_prefix", "bucket_per_ipv6_prefix"),
    "rollout": _uint_fields("canary_count", "small_fleet_threshold", "small_fleet_canary_count", "health_window_tokens",
        "max_inflight_ppm", "wave_min", "protocol_version", "protocol_span"),
    "recompute_policy": (F("v", UINT), F("mode", TSTR, choices=("same-class", "canonical-recompute")),
        F("canonical_class", TSTR, required=False, choices=PRODUCTION_CLASSES), F("certification_cid", CID, required=False)),
}


def validate_run_policies(r):
    cap = min(r["limits"]["max_value_bytes"], 64 << 10)
    for name, fields in POLICY_FIELDS.items():
        if name in r:
            _flat_record(r[name], fields, versioned=name not in ("sybil_policy", "rollout"))
            _bounded_record(r[name], cap)
    if ("standby_policy" in r) != ("verification_policy" in r):
        raise _reject("standby and verification activate as one bundle")
    if "standby_policy" in r and any(not v for v in r["standby_policy"].values()):
        raise _reject("standby policy fields must be positive")
    if "verification_policy" in r:
        p = r["verification_policy"]
        if not (p["duplicate_num"] <= p["duplicate_den"] and p["duplicate_den"] > 0
                and 0 < p["cosine_num"] <= p["cosine_den"]
                and 1 <= p["max_disagreements"] <= p["min_checks"] and p["trusted_verifiers"]):
            raise _reject("verification policy bounds")
        if "recompute_policy" not in r:
            raise DynError(DynStatus.MISSING_FIELD, "verification requires recompute_policy")
    if "recompute_policy" in r:
        p = r["recompute_policy"]
        if p["mode"] == "canonical-recompute" and not {"canonical_class", "certification_cid"} <= p.keys():
            raise DynError(DynStatus.MISSING_FIELD, "canonical recomputation requires class and certification CID")
        if p["mode"] == "same-class" and ("canonical_class" in p or "certification_cid" in p):
            raise _reject("same-class policy cannot carry a canonical certificate")
    if "aggregation_policy" in r:
        p = r["aggregation_policy"]
        if not (1 <= p["clip_ratio_ppm"] <= p["norm_ratio_ppm"] <= 10**9
                and 1 <= p["stale_ratio_ppm"] <= p["norm_ratio_ppm"]
                and p["cosine_floor_ppm"] <= 10**6 and p["reputation_decay_ppm"] <= 10**6
                and 1 <= p["malicious_fraction_ppm"] < 10**6 and p["false_ejection_ceiling_ppm"] <= 10**6):
            raise _reject("aggregation policy bounds")
    if "async_policy" in r:
        p = r["async_policy"]
        weights, den = p["weight_numerators"], p["weight_denominator"]
        if not (den > 0 and len(weights) == p["staleness_bound_rounds"] + 1 and weights[0] == den
                and all(a >= b for a, b in zip(weights, weights[1:])) and p["async_fraction_cap_den"] > 0
                and p["async_fraction_cap_num"] <= p["async_fraction_cap_den"]
                and 0 < p["max_record_bytes"] <= cap):
            raise _reject("async policy bounds")
        _bounded_record(p, p["max_record_bytes"])
    if "sybil_policy" in r:
        p = r["sybil_policy"]
        bounds = dict(vouch_max_record_bytes=16384, vouch_max_lifetime_ms=2592000000,
            puzzle_max_record_bytes=4096, bucket_capacity=20, bucket_per_operator=2,
            bucket_per_ipv4_prefix=2, bucket_per_ipv6_prefix=2)
        if p["puzzle_cost_bits"] > 256 or not p["puzzle_challenge_ttl_ms"] or any(
                not 1 <= p[k] <= maximum for k, maximum in bounds.items()):
            raise _reject("sybil policy bounds")
    if "rollout" in r:
        p = r["rollout"]
        if not (p["protocol_span"] in (0, 1) and 1 <= p["max_inflight_ppm"] <= 10**6
                and all(p[k] > 0 for k in p if k != "protocol_span")
                and p["protocol_version"] == r["protocol_version_min"]
                and p["protocol_version"] + p["protocol_span"] <= r["protocol_version_max"]):
            raise _reject("rollout bounds/RPC interval")


MODEL = Schema("run-model", (F("v", UINT), F("shape_id", TSTR, max_len=128), F("tokenizer_id", TSTR, max_len=128),
    F("sequence_length", UINT, check=_positive), F("adapter_rank", UINT, check=_positive),
    F("shape_cid", CID), F("recipe_cid", CID),
    F("optimized_recipe", BOOL, required=False),
    F("ordered_reductions", BOOL, required=False),
    # What the trusted join export need not carry as it is (derived tensors, encoded bank chunks).
    # Absent: every checkpoint chunk is a payload of the export, as in the base commit.
    F("join_transport", TSTR, max_len=96, required=False)))

# Features of model.join_transport, in their one canonical order, joined by '+'.
JOIN_TRANSPORT_FEATURES = ("bank-copy-derived", "runtime-copies-derived", "ternary-mixed")


def join_transport_features(text) -> tuple:
    """'' or None -> (); otherwise the listed features, which must be known, unique and in order."""
    if text is None or text == "":
        return ()
    if type(text) is not str:
        raise _reject("text model.join_transport required")
    parts = tuple(text.split("+"))
    if parts != tuple(f for f in JOIN_TRANSPORT_FEATURES if f in parts) or any(
            p not in JOIN_TRANSPORT_FEATURES for p in parts):
        raise _reject("model.join_transport must list known features in order: " + "+".join(JOIN_TRANSPORT_FEATURES))
    return parts


def join_transport_of(run_object: dict) -> tuple:
    """The authenticated join transport features of a RunObject; () when the key is absent."""
    model = run_object.get("model") if isinstance(run_object, dict) else None
    if not isinstance(model, dict):
        raise _reject("run model policy missing")
    if "join_transport" in model and not model["join_transport"]:
        raise _reject("model.join_transport must be absent or name a feature")
    return join_transport_features(model.get("join_transport"))


OPTIMIZED_PRODUCTION_SHAPES = {
    "fine3_f7168_k10": (22, 96),
    "fine3_p20_e80_k4_f7168": (20, 80),
    "fine3_p16_e80_k4_f7680": (16, 80),
    "fine3_p14_e96_k4_f7168": (14, 96),
    "fine3_p12_e64_k6_f14080": (12, 64),
    "fine3_p12_e80_k8_f11008_nosh": (12, 80),
    "fine3_p20_e96_k10_f7168": (20, 96),
    "fine3_p16_e112_k10_f7168": (16, 112),
    "fine3_p2_e8_k2_f1024": (2, 8),
    "fine3_p2_e8_k2_d128_cpu": (2, 8),
}

# Registered fine-3 family shapes reserved for fast integration/bringup validation
# and explicitly ineligible for production training runs.
NON_PRODUCTION_SHAPES = frozenset({
    "fine3_p2_e8_k2_f1024",
    "fine3_p2_e8_k2_d128_cpu",
})


def is_production_launch_eligible(shape_id: str) -> bool:
    """Return True iff shape_id is an approved shape eligible for a production run."""
    return shape_id in OPTIMIZED_PRODUCTION_SHAPES and shape_id not in NON_PRODUCTION_SHAPES

NATIVE_OWNER_LAYOUT_LEGACY = 'r-ownersim-128-v1'
NATIVE_OWNER_LAYOUT_V2 = 'native-owner-grid-v2'
NATIVE_OWNER_LAYOUTS = (NATIVE_OWNER_LAYOUT_LEGACY, NATIVE_OWNER_LAYOUT_V2)

TRUNK_AUTHORITY_LEGACY_HOME = 'legacy_home'
TRUNK_AUTHORITIES = (TRUNK_AUTHORITY_LEGACY_HOME,)

DATA_SOURCE_CANON_SERVER = 'canon_server'
DATA_SOURCE_TILE_EXPORTER = 'tile_exporter'
DATA_SOURCES = (DATA_SOURCE_CANON_SERVER, DATA_SOURCE_TILE_EXPORTER)


def data_source_of(run_object: dict) -> str:
    """Read and validate the single authenticated data_source policy from a RunObject."""
    has_canon = 'canon_corpus' in run_object and run_object['canon_corpus'] is not None
    has_tile = 'corpus_manifest_cid' in run_object and run_object['corpus_manifest_cid'] is not None
    if has_canon and has_tile:
        raise DynError(DynStatus.REFUSED_POLICY, 'RunObject cannot bind both canon_corpus and corpus_manifest_cid')
    explicit = run_object.get('data_source')
    if explicit is not None:
        if explicit not in DATA_SOURCES:
            raise DynError(DynStatus.RECORD_REJECTED, f'unsupported data_source {explicit!r}')
        if explicit == DATA_SOURCE_CANON_SERVER:
            if not has_canon:
                raise DynError(DynStatus.REFUSED_POLICY, 'data_source=canon_server requires canon_corpus')
            return DATA_SOURCE_CANON_SERVER
        if has_canon or not has_tile:
            raise DynError(DynStatus.REFUSED_POLICY, 'data_source=tile_exporter requires corpus_manifest_cid without canon_corpus')
        return DATA_SOURCE_TILE_EXPORTER
    return DATA_SOURCE_CANON_SERVER if has_canon else DATA_SOURCE_TILE_EXPORTER


def trunk_authority_of(run_object: dict) -> str | None:
    """Read and validate the authenticated trunk_authority policy from a RunObject."""
    from mesh.control.trunk_authority import trunk_authority_of as _read
    return _read(run_object)


def legacy_trunk_home_enabled(run_object: dict) -> bool:
    """Return True iff the authenticated RunObject selects trunk_authority == 'legacy_home'."""
    from mesh.control.trunk_authority import legacy_trunk_home_enabled as _enabled
    return _enabled(run_object)


DEFAULT_NATIVE_MAX_NODES = 128
MAX_NATIVE_MAX_NODES = 4096


def native_max_nodes(run_object: dict) -> int:
    """Return the signed fleet node bound from RunObject, defaulting to legacy 128."""
    if not isinstance(run_object, dict) or 'max_nodes' not in run_object:
        return DEFAULT_NATIVE_MAX_NODES
    bound = run_object['max_nodes']
    if type(bound) is not int or not (1 <= bound <= MAX_NATIVE_MAX_NODES):
        raise _reject(f"max_nodes must be 1..{MAX_NATIVE_MAX_NODES}")
    return bound


def is_native_owner_layout(run_object: dict) -> bool:
    """Return True when run_object declares a supported signed native owner layout."""
    return isinstance(run_object, dict) and run_object.get('native_owner_layout') in NATIVE_OWNER_LAYOUTS


def optimized_recipe_enabled(run_object: dict) -> bool:
    """Read the authenticated optimized_recipe policy flag from a RunObject."""
    model = run_object.get("model") if isinstance(run_object, dict) else None
    if not isinstance(model, dict):
        raise _reject("run model policy missing")
    flag = model.get("optimized_recipe", False)
    if type(flag) is not bool:
        raise _reject("boolean model.optimized_recipe required")
    return flag


def ordered_reductions_enabled(run_object: dict) -> bool:
    """Read the authenticated ordered_reductions policy flag from a RunObject."""
    model = run_object.get("model") if isinstance(run_object, dict) else None
    if not isinstance(model, dict):
        raise _reject("run model policy missing")
    flag = model.get("ordered_reductions", False)
    if type(flag) is not bool:
        raise _reject("boolean model.ordered_reductions required")
    if flag and not optimized_recipe_enabled(run_object):
        raise _reject("model.ordered_reductions requires model.optimized_recipe=True")
    return flag


CPU_STATE_PAGING = dict(v=1, max_state_bytes=32 << 20, page_bytes=512 << 10,
                        max_pages=64, staging_quota_bytes=72 << 20)
# Explicit opt-in to reusable chunks. All original byte/count/quota caps stay
# identical. The full signed descriptor still binds the complete state digest.
CPU_SHARED_STATE_PAGING = dict(CPU_STATE_PAGING,v=2)
# Explicit lossless CPU transport layout. Leave room for the original page
# envelope inside BULK_BYTES; all state/count/quota and B4.5 budgets stay fixed.
CPU_BULK_STATE_PAGING = dict(CPU_SHARED_STATE_PAGING,v=3,page_bytes=(1 << 20)-4096)


_OWNER_IDENTITY = (F('block', UINT), F('participant_id', HEX64), F('incarnation', UINT, check=_positive))
_OWNER_OPERATOR = _OWNER_IDENTITY + (
    F('operator_id', TSTR, max_len=32, check=lambda v:
        _require_record(bool(re.fullmatch('[a-z0-9-]{1,32}', v)), 'invalid owner operator')),
    F('asn', UINT, check=lambda v: _require_record(0 < v < 1 << 32, 'invalid owner ASN')),
)


@_lru_cache(maxsize=512, typed=True)
def _native_owner_scalars(block, participant_id, incarnation, operator_id=None, asn=None):
    row = dict(block=block, participant_id=participant_id, incarnation=incarnation)
    fields = _OWNER_IDENTITY
    if operator_id is not None:
        row.update(operator_id=operator_id, asn=asn)
        fields = _OWNER_OPERATOR
    _flat_record(row, fields)


def _native_owner_row(row, version):
    # Only memoize closed rows of exact immutable scalars. Any malformed or
    # non-builtin input follows the original validator and refusal mapping.
    if type(row) is dict and all(type(k) is str for k in row) and type(row.get('block')) is int \
            and type(row.get('incarnation')) is int \
            and type(row.get('participant_id')) is str:
        if version < 3 and len(row) == 3:
            return _native_owner_scalars(row['block'], row['participant_id'], row['incarnation'])
        if version == 3 and len(row) == 5 and type(row.get('operator_id')) is str and type(row.get('asn')) is int:
            return _native_owner_scalars(row['block'], row['participant_id'], row['incarnation'],
                row['operator_id'], row['asn'])
    _flat_record(row, _OWNER_OPERATOR if version == 3 else _OWNER_IDENTITY)


_RESERVED_IDENTITY = (
    F('participant_id', HEX64),
    F('incarnation', UINT, check=_positive),
    F('capacity_class', TSTR, choices=PRODUCTION_CLASSES),
)


def _native_reserved_row(row):
    _flat_record(row, _RESERVED_IDENTITY, versioned=False)


def _native_initialization_policy(r):
    if 'native_ready_groups' in r:
        groups = r['native_ready_groups']
        _require_record(
            type(groups) is dict
            and {'v', 'mode'} <= set(groups) <= {'v', 'mode', 'allow_hb_advance'}
            and type(groups.get('v')) is int
            and groups.get('v') == 1
            and groups.get('mode') == 'original-native-ready-groups-v1'
            and ('allow_hb_advance' not in groups or type(groups['allow_hb_advance']) is bool)
            and 'native_initialization' in r,
            'native READY groups require the signed original placement',
        )
    if 'native_learner_roster' in r:
        _require_record('native_initialization' in r, 'native learners require original owners')
    if 'native_initialization' not in r:
        return
    p = r['native_initialization']
    version = p.get('v') if type(p) is dict else None
    modes = {1: 'signed-owner-inventory-v1', 2: 'signed-owner-parent-v2',
        3: 'signed-owner-verifier-roster-v3'}
    _require_record(type(version) is int and version in modes, 'unknown native initialization version')
    if version >= 2:
        _require_record('verification_policy' in r and 'aggregation_policy' in r,
            'native initial parent requires independent verification and screened publication')
    native_layout = r.get('native_owner_layout')
    geom_blocks = r.get('geometry', {}).get('B', 128) if native_layout == NATIVE_OWNER_LAYOUT_V2 else 128
    max_owners = geom_blocks if isinstance(geom_blocks, int) and geom_blocks > 0 else 128
    max_nodes = native_max_nodes(r)
    fields = [
        F('v', UINT, choices=(version,)),
        F('mode', TSTR, choices=(modes[version],)),
        F('inventory_cid', CID),
        F('owners', ARRAY, max_len=max_owners, iarray=('block',), elem=F('owner', MAP,
            check=lambda row: _native_owner_row(row, version))),
    ]
    if native_layout == NATIVE_OWNER_LAYOUT_V2:
        fields.append(
            F('reserved', ARRAY, required=False, max_len=max_nodes, iarray=('participant_id',),
              elem=F('reserved_participant', MAP, check=_native_reserved_row))
        )
    _flat_record(p, tuple(fields), versioned=False)
    _require_record(r.get('execution_profile') == 'production'
        and native_layout in NATIVE_OWNER_LAYOUTS
        and r.get('state_paging', {}).get('v') == 4
        and p['inventory_cid'] == r.get('native_exports_cid'),
        'native initialization requires its separately signed original inventory')
    if native_layout == NATIVE_OWNER_LAYOUT_LEGACY:
        _require_record([entry['block'] for entry in p['owners']] == list(range(128))
            and len({entry['participant_id'] for entry in p['owners']}) == 128,
            'native initialization requires exactly 128 separately identified original shares')
    else:
        from mesh.control import open_admission as _OA_s
        oa_on = _OA_s.is_enabled(r)
        zero_ok = _OA_s.allow_zero_learners(r)
        owner_blocks = [entry['block'] for entry in p['owners']]
        owner_pids = {entry['participant_id'] for entry in p['owners']}
        if zero_ok or oa_on:
            _require_record(
                len(owner_blocks) == 0,
                'open-admission run must not seal pre-sealed learner or owner identities in native_initialization.owners',
            )
        else:
            _require_record(1 <= len(owner_blocks) <= max_owners
                and owner_blocks == sorted(set(owner_blocks))
                and all(0 <= b < max_owners for b in owner_blocks)
                and 1 <= len(owner_pids) <= max_owners,
                'native initialization requires valid signed owner block shares within geometry')
        reserved = p.get('reserved')
        if reserved is not None:
            if oa_on:
                _require_record(
                    False,
                    'reserved native participants are forbidden when open_admission is sealed',
                )
            reserved_pids = [entry['participant_id'] for entry in reserved]
            _require_record(
                len(reserved_pids) == len(set(reserved_pids))
                and owner_pids.isdisjoint(reserved_pids)
                and len(owner_blocks) + len(reserved_pids) <= max_nodes,
                'reserved native participants must be unique, disjoint from founding owners, and within max_nodes',
            )
    from mesh.control.native_learner_roster import identities
    identities(r)


def native_reserved_participants(run) -> tuple[dict, ...]:
    """Return signed reserved (non-founding) participants from RunObject, if any."""
    from mesh.control import open_admission as _OA_r
    if _OA_r.is_enabled(run):
        return ()
    if isinstance(run, dict) and run.get('native_owner_layout') == NATIVE_OWNER_LAYOUT_V2:
        init = run.get('native_initialization')
        if isinstance(init, dict) and isinstance(init.get('reserved'), list):
            return tuple(init['reserved'])
    return ()


def is_native_reserved(run, participant_id: str, incarnation: int | None = None, *,
                       capacity_class: str | None = None) -> bool:
    """Return True iff participant_id is declared in RunObject's signed reserved list."""
    for entry in native_reserved_participants(run):
        if entry['participant_id'] != participant_id:
            continue
        if capacity_class is not None and entry['capacity_class'] != capacity_class:
            return False
        if incarnation is None:
            return True
        if incarnation == entry['incarnation']:
            return True
        if trunk_authority_of(run) == TRUNK_AUTHORITY_LEGACY_HOME and incarnation >= 1:
            return True
        return False
    return False


def native_reserved_composer_id(run, participant_id: str) -> int | None:
    """Deterministic composer_id for a signed reserved participant, disjoint from founding blocks."""
    reserved = native_reserved_participants(run)
    if not reserved:
        return None
    owners = (run.get('native_initialization') or {}).get('owners') or ()
    base = (max(int(o['block']) for o in owners) + 1) if owners else 0
    for idx, entry in enumerate(reserved):
        if entry['participant_id'] == participant_id:
            return base + idx
    return None


def native_composer_world_size(run) -> int:
    """Total signed composer slots (founding owners + reserved non-founding learners)."""
    if isinstance(run, dict) and run.get('native_owner_layout') == NATIVE_OWNER_LAYOUT_V2:
        init = run.get('native_initialization')
        if isinstance(init, dict) and isinstance(init.get('owners'), list) and init['owners']:
            owner_base = max(int(o['block']) for o in init['owners']) + 1
            reserved = init.get('reserved') or ()
            return max(len(init['owners']), owner_base) + len(reserved)
    return len(active_owner_blocks(run))


def active_owner_blocks(run):
    """Return sorted active block ids from the authenticated RunObject.

    Legacy layouts always own every block 0..B-1. Under native-owner-grid-v2,
    when native_initialization declares a strict subset of blocks (small-fleet
    launches where remaining blocks are FROZEN no-capacity), return those exact
    signed active blocks.
    """
    if isinstance(run, dict) and run.get('native_owner_layout') == NATIVE_OWNER_LAYOUT_V2:
        init = run.get('native_initialization')
        if isinstance(init, dict) and isinstance(init.get('owners'), list) and init['owners']:
            return tuple(entry['block'] for entry in init['owners'])
    return tuple(range(run['geometry']['B']))


def _state_paging_policy(r):
    if 'state_paging' in r:
        if type(r['state_paging']) is dict and r['state_paging'].get('v') == 4:
            from mesh.control.native_state_policy import validate
            validate(r['state_paging'],r)
            return
        if (r.get('execution_profile') not in ('cpu', 'sim')
                or r.get('model', {}).get('shape_id') != 'fin-cpu-tiny-v1'
                or type(r['state_paging']) is not dict or r['state_paging'] not in
                    (CPU_STATE_PAGING,CPU_SHARED_STATE_PAGING,CPU_BULK_STATE_PAGING)
                or any(type(v) is not int for v in r['state_paging'].values())):
            raise _reject('state paging requires the exact signed CPU/sim policy')


# R-WIDTH2 selects a distinct content-addressed shape in the founding cohort.
def cpu_model_shape(hidden=8):
    if type(hidden) is not int or hidden not in (2, 8):
        raise _reject("unknown CPU embedding width")
    return dict(v=1, shape_id='fin-cpu-tiny-v1', vocab=201216, hidden=hidden, sequence_length=8)


_CPU_WIDTH_BY_CID = {ids.cid(cbor.encode(cpu_model_shape(width))): width for width in (2, 8)}


def cpu_model_width(shape_cid):
    if type(shape_cid) is not bytes or shape_cid not in _CPU_WIDTH_BY_CID:
        raise _reject("unknown CPU shape CID")
    return _CPU_WIDTH_BY_CID[shape_cid]


def cpu_lifetime_tokens(run):
    """Lifetime reservation authorized by the signed local CPU policy."""
    return run.get('cpu_execution', {}).get('lifetime_input_tokens', 24)


def cpu_qualification_steps(run):
    """Each optimizer boundary consumes one eight-token grant in the signed CPU profile."""
    return cpu_lifetime_tokens(run) // 8


def cpu_batch_steps(run, domain):
    # The first canonical FAA round always consumes the original G1..G3 cohort.
    return cpu_qualification_steps(run) if domain == 'ownership' else 3


def _cpu_execution_policy(r):
    if 'cpu_execution' not in r:
        return
    # This is pure structural/signature validation, never live authorization.
    # Freeze EVERY input consumed below, including original signed bytes and
    # subject keys. Current trust, leases, fences, expiry and policy CAS remain
    # in the consumer and are never cached here.
    raw = cbor.encode({key:r[key] for key in (*binding_of(r), 'cpu_execution',
        'execution_profile', 'model', 'geometry', 'packages', 'allowed_capacity_classes')})
    _checked_cpu_execution_policy(raw)
    if 'lifetime_input_tokens' in r['cpu_execution']:
        _require_record(r['cpu_execution']['v'] == 2 and len(r['cpu_execution']['subjects']) == 2
            and r.get('cpu_lifecycle', {}).get('v') == 2 and 'bootstrap_contributors_cid' in r,
            'later CPU safe point requires the signed qualification cohort')


def _cpu_ownership_policy(r):
    if 'cpu_ownership' not in r:
        return
    p = r['cpu_ownership']
    _flat_record(p, (F('v', UINT, choices=(1,)),
        F('mode', TSTR, choices=('signed-local-cpu-owners-v1',)), F('initial_holder', HEX64),
        F('max_blocks_per_subject', UINT, choices=(1,))), versioned=False)
    _require_record(r.get('execution_profile') in ('cpu', 'sim')
        and r.get('model', {}).get('shape_id') == 'fin-cpu-tiny-v1'
        and r.get('cpu_execution', {}).get('v') == 2
        and p['initial_holder'] in {s['participant_id'] for s in r['cpu_execution']['subjects']},
        'CPU ownership requires its separate signed policy and measured subject')


def _cpu_lifecycle_policy(r):
    if 'cpu_lifecycle' not in r:
        return
    _require_record(r.get('execution_profile') in ('cpu', 'sim')
        and r.get('model', {}).get('shape_id') == 'fin-cpu-tiny-v1'
        and 'cpu_ownership' in r and r.get('cpu_execution', {}).get('v') == 2
        and 'verification_policy' not in r and 'standby_policy' not in r,
        'CPU lifecycle needs separately signed CPU ownership, never hardware qualification')
    policy=r['cpu_lifecycle']
    trained=policy.get('v') == 2
    _flat_record(policy, (F('v', UINT, choices=(2,) if trained else (1,)),
        F('mode', TSTR, choices=('cpu-full-lifecycle-v2',) if trained else ('cpu-full-lifecycle-v1',)),
        F('seed_recipe', TSTR, choices=('embedding-prefix-v1',)),
        F('trunk_fragments', UINT, choices=(1,)),
        F('faa_names', ARRAY, elem=TSTR),
        *((F('faa_work_recipe',TSTR,choices=('masked-prefix-ce-v1',)),
           F('router_min_tokens',UINT,choices=(21,))) if trained else ())), versioned=False)
    _require_record(r['cpu_lifecycle']['faa_names'] == ['indexer', 'router'], 'complete FAA seed inventory')


@_lru_cache(maxsize=32)
def _checked_cpu_execution_policy(raw):
    r = cbor.decode(raw)
    from mesh.wire import envelope
    p = r['cpu_execution']
    _flat_record(p, (F('v', UINT, choices=(1, 2)), F('mode', TSTR, choices=('trusted-local-cpu-v1', 'trusted-local-cpu-v2')),
        F('lifetime_input_tokens', UINT, choices=(32,), required=False),
        F('work_verifier', TSTR, required=False, choices=('bit-exact-cpu-replay-v1',)),
        F('subjects', ARRAY, iarray=('participant_id',), max_len=8,
          elem=F('subject', MAP, check=lambda s: _flat_record(s, (
              F('participant_id', HEX64), F('node_pubkey', BSTR, length=32),
              F('measurement', BSTR, max_len=4096), F('owner_blocks', UINT, choices=(1,)),
              F('grant_token_cap', UINT, choices=(8,))))))), versioned=False)
    _require_record((p['v'] == 1 and p['mode'] == 'trusted-local-cpu-v1' and 'work_verifier' not in p)
        or (p['v'] == 2 and p['mode'] == 'trusted-local-cpu-v2'
            and p.get('work_verifier') == 'bit-exact-cpu-replay-v1'), 'CPU execution policy version/mode differs')
    _require_record(r.get('execution_profile') in ('cpu', 'sim')
        and r.get('model', {}).get('shape_id') == 'fin-cpu-tiny-v1'
        and r.get('geometry', {}) == dict(layers=1, experts=2, B=1, slots=2)
        and bool(p['subjects']), 'CPU test execution requires the tiny CPU/sim profile')
    for row in p['subjects']:
        m = CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
            row['measurement'], row['node_pubkey']).body_bytes)
        _require_record(row['participant_id'] == ids.participant_id(row['node_pubkey']) == m['participant_id']
            and binding_of(m) == binding_of(r)
            and (m['execution_profile'], m['shape_cid'], m['recipe_cid']) ==
                (r['execution_profile'], r['model']['shape_cid'], r['model']['recipe_cid'])
            and m['package_digest'] in {e['digest'] for e in r['packages']}
            and m['capacity_class'] in r['allowed_capacity_classes'], 'CPU test measurement binding differs')
    _bounded_record(p, 32 << 10)


# Production model closure documents are content-addressed by the authenticated
# v2 RunObject. They do not introduce a new signing domain or relax v1.
_PRODUCTION_SHAPE_FIELDS = dict(
    kind='production-model-shape', shape_id='fine3_f7168_k10', tokenizer_id='o200k-d1',
    sequence_length=4096, adapter_rank=32, vocab_padded=201216, d_model=2048,
    layers=22, experts=96, top_k=10, expert_hidden=7168, moe_latent=2048,
    shared_expert=4096, slots=2112,
    source='docs/ops/dynamic_fleet/TARGET_FREEZE_2026-11-12.md')


def _production_shape_validate(r):
    if any(r[k] != v for k, v in _PRODUCTION_SHAPE_FIELDS.items()):
        raise _reject('production model differs from frozen target')
    if not r['B'] or r['slots'] % r['B']:
        raise _reject('production shape must contain whole blocks')


PRODUCTION_MODEL_SHAPE = Schema('model-shape', (F('v', UINT),
    *(F(k, TSTR if type(v) is str else UINT) for k, v in _PRODUCTION_SHAPE_FIELDS.items()),
    F('B', UINT)), validator=_production_shape_validate)

PRODUCTION_RECIPE_COMPONENT = Schema('production-recipe-component', (
    F('v', UINT), F('kind', TSTR, choices=('optimizer', 'codec', 'sync')),
    F('digest', DIGEST), F('provenance', TSTR, required=False, max_len=4096),
    F('payload', BSTR, required=False, max_len=192 << 10)))


def _production_recipe_validate(r):
    if (r['kind'] != 'production-training-recipe' or r['execution_profile'] != 'production'
            or r['sequence_length'] != 4096
            or r['spark_execution_recipe_id'] not in ('spark-gb10-flex-head4096-v2', 'spark-gb10-dense-head1024-v1')
            or r['dense_recipe_id'] != 'spark-gb10-dense-head1024-v1'):
        raise _reject('production training recipe differs')
    if not r['genesis_model']['provenance'].strip():
        raise _reject('production genesis provenance required')
    for kind in ('optimizer', 'codec', 'sync'):
        raw = r[kind + '_body']
        if ids.cid(raw) != r[kind + '_cid']:
            raise _reject('production recipe component CID differs')
        component = PRODUCTION_RECIPE_COMPONENT.decode(raw)
        if component['kind'] != kind:
            raise _reject('production recipe component kind differs')
        if 'payload' in component and ids.sha256(component['payload']) != component['digest']:
            raise _reject('production recipe payload digest differs')


PRODUCTION_TRAINING_RECIPE = Schema('training-recipe', (
    F('v', UINT), F('kind', TSTR), F('execution_profile', TSTR), F('shape_cid', CID),
    F('sequence_length', UINT), F('source_digest', DIGEST),
    F('spark_execution_recipe_id', TSTR), F('dense_recipe_id', TSTR),
    F('genesis_model', MAP, check=lambda r: _flat_record(r, (
        F('packed_ternary_bases_sha256', DIGEST), F('trunk_shared_sha256', DIGEST),
        F('factors_anchors_sha256', DIGEST), F('optimizer_rng_policy_sha256', DIGEST),
        F('provenance', TSTR, max_len=4096)))),
    *(f for kind in ('optimizer', 'codec', 'sync') for f in
        (F(kind + '_body', BSTR, max_len=200 << 10), F(kind + '_cid', CID)))),
    validator=_production_recipe_validate)


def validate_production_model_document(record, value, run_object):
    if run_object is None or run_object['v'] != 2 or run_object['execution_profile'] != 'production':
        raise _reject('production model dependency needs authenticated production v2 RunObject')
    schema, key = {'model-shape': (PRODUCTION_MODEL_SHAPE, 'shape_cid'),
                   'training-recipe': (PRODUCTION_TRAINING_RECIPE, 'recipe_cid')}[record]
    schema.validate(value)
    if ids.cid(cbor.encode(value)) != run_object['model'][key]:
        raise _reject('production model dependency CID differs from RunObject')
    if record == 'model-shape' and any(value[k] != run_object['geometry'][k] for k in ('layers', 'experts', 'slots', 'B')):
        raise _reject('production shape geometry differs from RunObject')
    if record == 'training-recipe' and value['shape_cid'] != run_object['model']['shape_cid']:
        raise _reject('production recipe shape CID differs from RunObject')


def _attestation_policy_check(r: dict) -> None:
    if r.get("attestation") is not None:
        from mesh.control import attestation as _attestation
        try:
            _attestation.validate_policy(r["attestation"], r)
        except DynError as exc:
            raise _reject(str(exc)) from None
    if r.get("release_pins") is not None:
        pins = r["release_pins"]
        keys = pins.get("keys") if type(pins) is dict else None
        if not (type(keys) is list and keys and type(pins.get("k")) is int and 1 <= pins["k"] <= len(keys)
                and all(type(e) is dict and type(e.get("ed25519_pub_hex")) is str and len(e["ed25519_pub_hex"]) == 64
                        for e in keys)):
            raise _reject("release_pins must hold k (1..n) and n keys with ed25519_pub_hex: a release needs at least one signature")
    if r.get("learner_protection") is not None:
        from mesh.control import learner_protection as _learner_protection
        try:
            _learner_protection.validate_policy(r["learner_protection"], r)
        except DynError as exc:
            raise _reject(str(exc)) from None


def _learner_tier_policy_check(r: dict) -> None:
    p = r.get("learner_tier")
    if p is None:
        return
    _flat_record(
        p,
        (
            F("v", UINT, choices=(1,)),
            F("enabled", BOOL),
            F("mode", TSTR, choices=("two_tier",)),
            F("session_lease_ms", UINT, check=lambda n: _require_record(5_000 <= n <= 60_000, "session_lease_ms 5000..60000")),
            F("vouch_period_ms", UINT, check=lambda n: _require_record(1_000 <= n <= 30_000, "vouch_period_ms 1000..30000")),
            F("max_learners_per_relay", UINT, check=lambda n: _require_record(1 <= n <= 8_192, "max_learners_per_relay 1..8192")),
            F("allow_zero_learners", BOOL),
        ),
        versioned=False,
    )
    _require_record(p["vouch_period_ms"] <= p["session_lease_ms"] // 2, "vouch_period_ms must be <= session_lease_ms // 2")
    timing = r.get("timing")
    if isinstance(timing, dict) and type(timing.get("T_stale")) is int and timing["T_stale"] > 0:
        _require_record(p["session_lease_ms"] <= timing["T_stale"], "session_lease_ms must not exceed timing.T_stale")


def _ownership_epochs_policy_check(r: dict) -> None:
    p = r.get("ownership_epochs")
    if p is None:
        return
    _flat_record(
        p,
        (
            F("v", UINT, choices=(1,)),
            F("enabled", BOOL),
            F("max_blocks_per_node", UINT, required=False,
              check=lambda n: _require_record(1 <= n <= MAX_GEOMETRY_BLOCKS, f"max_blocks_per_node 1..{MAX_GEOMETRY_BLOCKS}")),
            F("failover_heartbeat_timeout_ms", UINT, required=False,
              check=lambda n: _require_record(1_000 <= n <= 600_000, "failover_heartbeat_timeout_ms 1000..600000")),
            F("quiesce_timeout_ms", UINT, required=False,
              check=lambda n: _require_record(1_000 <= n <= 600_000, "quiesce_timeout_ms 1000..600000")),
            F("opening_block_quorum", UINT, required=False,
              check=lambda n: _require_record(1 <= n <= MAX_GEOMETRY_BLOCKS, f"opening_block_quorum 1..{MAX_GEOMETRY_BLOCKS}")),
        ),
        versioned=False,
    )
    if p["enabled"]:
        has_vq = "validator_quorum" in r and r["validator_quorum"] is not None
        oa = r.get("open_admission")
        has_oa_vals = isinstance(oa, dict) and "validators" in oa
        _require_record(has_vq or has_oa_vals, "ownership_epochs.enabled requires sealed validator_quorum or open_admission validators")


def _transport_security_policy_check(r: dict) -> None:
    p = r.get("transport_security")
    if p is None:
        return
    _flat_record(
        p,
        (
            F("v", UINT, choices=(1,)),
            F("tls_required", BOOL),
            F("run_ca_sha256", DIGEST, required=False),
            F("mtls_control", BOOL, required=False),
            F("control_port_offset", UINT, required=False),
            F("pq_kex", TSTR, required=False, choices=("off", "preferred", "required")),
            F("content_keys", TSTR, required=False, choices=("off", "required")),
            F("content_key_threshold", UINT, required=False),
            F("content_key_dealers", ARRAY, elem=DIGEST, order="set", required=False),
            F("content_key_publishers", ARRAY, elem=DIGEST, order="set", required=False),
            F("content_key_auditors", ARRAY, elem=DIGEST, order="set", required=False),
            F("content_key_gateways", ARRAY, elem=TSTR, order="set", required=False),
        ),
        versioned=False,
    )
    if p.get("content_keys") == "required":
        _require_record(p["tls_required"] is True, "transport_security.content_keys requires tls_required=True")
        _require_record(
            type(p.get("content_key_threshold")) is int and p["content_key_threshold"] >= 2,
            "transport_security.content_keys=required requires content_key_threshold >= 2",
        )
        _require_record(
            bool(p.get("content_key_dealers")) and bool(p.get("content_key_publishers")),
            "transport_security.content_keys=required requires content_key_dealers and content_key_publishers",
        )
        # where relays, learners and auditors ask for epoch keys (the admission coordinator); a run sealed
        # without any still validates and every key request is then refused by name
        _require_record(
            all(type(u) is str and u.startswith("https://") and len(u) <= 256 for u in (p.get("content_key_gateways") or [])),
            "transport_security.content_key_gateways must be https URLs of the key release gateway",
        )
        # Relays serve learners sealed envelopes on the trunk reads only. These three sealed features
        # hand a learner a published blob by its plaintext content id over another path (the peer swarm,
        # an untrusted mirror, the compact fetch), which carries no envelope: refused together, by name.
        _lth = r.get("legacy_trunk_home")
        for _key in ("trunk_swarm", "dist_mirrors", "sync_compact"):
            _require_record(
                not (isinstance(_lth, dict) and _lth.get(_key) not in (None, False)),
                f"REFUSED_CONTENT_KEYS_PLAINTEXT_BLOB_PATH: transport_security.content_keys=required cannot be sealed "
                f"with legacy_trunk_home.{_key}: that path serves learners published blobs without an envelope",
            )
    if p.get("pq_kex") in ("preferred", "required"):
        _require_record(p["tls_required"] is True, "transport_security.pq_kex requires tls_required=True")
    if p.get("control_port_offset") is not None:
        _require_record(
            p["tls_required"] is True and p.get("mtls_control", True) is True,
            "transport_security.control_port_offset requires tls_required=True and mtls_control=True",
        )
        _require_record(
            1 <= p["control_port_offset"] <= 32767,
            "transport_security.control_port_offset must be 1..32767",
        )
    if p["tls_required"]:
        _require_record(
            "run_ca_sha256" in p and type(p["run_ca_sha256"]) is bytes and len(p["run_ca_sha256"]) == 32,
            "transport_security.tls_required=True requires 32-byte run_ca_sha256",
        )


def _head_sections_check(m: dict) -> None:
    from mesh.control import head_sections
    head_sections.validate(m)


def _pure_memo_check(m: dict) -> None:
    from mesh.control import relay_memo
    relay_memo.validate(m)


def _blackout_reentry_check(m: dict) -> None:
    from mesh.control import blackout_quorum
    blackout_quorum.validate_policy(m)


def _store_recovery_check(m: dict) -> None:
    from mesh.control import store_recovery
    store_recovery.validate(m)


def _relay_capacity_check(m: dict) -> None:
    from mesh.control import relay_capacity
    relay_capacity.validate(m)


def _request_line_check(m: dict) -> None:
    from mesh.control import request_line
    request_line.validate(m)


def _wide_area_check(m: dict) -> None:
    from mesh.control import wide_area
    wide_area.validate(m)


def _head_publication_check(m: dict) -> None:
    from mesh.control import head_publication
    head_publication.validate(m)


def _grant_shard_balance_check(m: dict) -> None:
    from mesh.control.services import shard_balance
    shard_balance.validate(m)


def _signed_bootstrap_check(m: dict) -> None:
    from mesh.control import bootstrap_record
    bootstrap_record.validate_policy(m)


def _relay_tier_policy_check(r: dict) -> None:
    p = r.get("relay_tier_policy")
    if p is None:
        return

    def _check_class_map(m: dict, *, label: str, max_val: int) -> None:
        allowed = {"control", "join", "trunk", "blob"}
        unknown = set(m) - allowed
        if unknown:
            raise DynError(DynStatus.UNKNOWN_FIELD, f"{label} has {sorted(unknown)}")
        for k, v in m.items():
            if type(v) is not int or v < 1 or v > max_val:
                raise _reject(f"{label}.{k} must be 1..{max_val}")

    _flat_record(
        p,
        (
            F("v", UINT, choices=(1,)),
            F("relay_count", UINT, required=False,
              check=lambda n: _require_record(3 <= n <= 256, "relay_count 3..256")),
            F("classed_admission", BOOL, required=False),
            F("class_slots", MAP, required=False,
              check=lambda m: _check_class_map(m, label="relay_tier_policy.class_slots", max_val=4096)),
            F("class_deadlines_ms", MAP, required=False,
              check=lambda m: _check_class_map(m, label="relay_tier_policy.class_deadlines_ms", max_val=3_600_000)),
            F("join_prep_slots", UINT, required=False,
              check=lambda n: _require_record(1 <= n <= 256, "join_prep_slots 1..256")),
            F("consistent_hash", BOOL, required=False),
            F("sidecar_max_connections", UINT, required=False,
              check=lambda n: _require_record(64 <= n <= 65536, "sidecar_max_connections 64..65536")),
            F("follow_store_members", BOOL, required=False),   # mesh.control.client.follow_members
            F("voter_url_records", BOOL, required=False),      # mesh.control.voter_urls
            F("unverified_per_address", BOOL, required=False), # mesh.runtime.backbone.admission_control
            F("runtime_relay_no_head_wait", BOOL, required=False),  # dyn_handlers/control_core.py: register
            F("signed_bootstrap", MAP, required=False, check=_signed_bootstrap_check),   # mesh.control.bootstrap_record
            F("genesis_relays_ordinary", BOOL, required=False),  # runtime._refresh_member_relay_copies; pxp2p add_certified_relay_keys
            F("relay_cert_renewal", BOOL, required=False),       # relay_membership.DynamicRelayRegistry; runtime._refresh_relay_eligibility_copies
            F("control_member_cert_renewal", BOOL, required=False),  # control_member_renewal; in-place control-relay/voter role cert renewal
            F("head_signer_replacement", BOOL, required=False),  # head_signer_order; operator + validator-quorum ordered head signer
            F("store_role_auth", BOOL, required=False),          # store_role_auth; etcd RBAC authorization by host certificate role + live CRL revocation
            F("sidecar_admission_gate", BOOL, required=False),   # dyn_relay.sidecar: `--admission-gate on`; pxp2p parallax_admission
            F("relay_session_recovery", BOOL, required=False),   # dyn_relay.runtime._recover_relay_session_if_lost
            F("authority_loss_exit_s", UINT, required=False,     # dyn_relay.runtime._authority_watch
              check=lambda n: _require_record(30 <= n <= 86400, "authority_loss_exit_s 30..86400")),
            F("services_archive_prune_retain_revs", UINT, required=False,   # mesh.control.replay.set_sealed_archive_prune
              check=lambda n: _require_record(100 <= n <= 100_000_000, "services_archive_prune_retain_revs 100..100000000")),
            F("grants_archive_prune_retain_revs", UINT, required=False,     # mesh.control.replay.set_sealed_grants_archive_prune
              check=lambda n: _require_record(100 <= n <= 100_000_000, "grants_archive_prune_retain_revs 100..100000000")),
            F("grants_terminal_prune_retain_revs", UINT, required=False,    # mesh.control.replay.set_sealed_grants_terminal_prune
              check=lambda n: _require_record(100 <= n <= 100_000_000, "grants_terminal_prune_retain_revs 100..100000000")),
            F("head_sections", MAP, required=False, check=_head_sections_check),
            F("pure_memo", MAP, required=False, check=_pure_memo_check),
            F("grant_shard_balance", MAP, required=False, check=_grant_shard_balance_check),   # mesh.control.services.shard_balance
            F("head_publication", MAP, required=False, check=_head_publication_check),   # mesh.control.head_publication
            F("request_line", MAP, required=False, check=_request_line_check),   # mesh.control.request_line
            F("relay_capacity", MAP, required=False, check=_relay_capacity_check),   # mesh.control.relay_capacity
            F("wide_area", MAP, required=False, check=_wide_area_check),   # mesh.control.wide_area
            F("worker_processes", UINT, required=False,
              check=lambda n: _require_record(1 <= n <= 16, "worker_processes 1..16")),
            F("blackout_reentry", MAP, required=False, check=_blackout_reentry_check),   # mesh.control.blackout_quorum
            F("store_recovery", MAP, required=False, check=_store_recovery_check),   # mesh.control.store_recovery
        ),
        versioned=False,
    )


def _update_guards_policy_check(r: dict) -> None:
    if r.get("update_guards") is None:
        return
    from mesh.control.update_guards import check_run as update_guards_run_check, optional as update_guards_policy
    update_guards_policy(r)
    update_guards_run_check(r)     # what a sealed key of the block needs from the rest of the run object


def _scale_profile_policy_check(r: dict) -> None:
    if r.get("scale_profile") is None:
        return
    from mesh.control import scale_profile as _sp
    try:
        _sp.check_run_object(r)
    except _sp.ScaleProfileError as exc:
        raise _reject(str(exc)) from None


def _native_kernels_policy_check(r: dict) -> None:
    p = r.get("native_kernels")
    if p is None:
        return
    from mesh.native._loader import validate_native_kernels_policy
    try:
        validate_native_kernels_policy(p)
    except ValueError as exc:
        raise _reject(str(exc)) from None


def _run_object_v2_validate(r):
    # FIN-SCHEMAFIX: only the explicitly replaced v1 seals change in v2.
    for key, want in dict(quorum_f_num=1, quorum_f_den=2, w_min=1,
            max_outstanding_ranges=2, young_outstanding_ranges=1, replay_window_keys=256,
            max_parts_per_range=60, archive_reserve_keys=8, domain_version=1,
            retained_head_window=64, probation_windows=1800, abandon_budget_ppm=5000,
            max_range_tokens=64000000, max_part_tokens=1000000).items():
        if r[key] != want:
            raise _reject(f"v2 retains Stage 1 seal {key}={want}")
    if (r["rank_count"] != 1 or r["allowed_capacity_classes"] != cbor.sorted_set(list(PRODUCTION_CLASSES))
            or r["protocol_version_min"] != 1 or r["protocol_version_max"] not in (1, 2)):
        raise _reject("v2 requires the two frozen classes, rank1 and supported RPC interval")
    if _CPU_WIDTH_BY_CID.get(r['model']['shape_cid']) == 2:
        _require_record(r['execution_profile'] in ('cpu', 'sim') and r.get('cpu_lifecycle', {}).get('v') == 2
            and 'bootstrap_contributors_cid' in r and len(r.get('cpu_execution', {}).get('subjects', ())) == 2,
            'width-2 CPU shape requires the signed qualification cohort')
    if r["execution_profile"] == "production":
        opt_flag = r["model"].get("optimized_recipe", False)
        if type(opt_flag) is not bool:
            raise _reject("boolean model.optimized_recipe required")
        ord_flag = r["model"].get("ordered_reductions", False)
        if type(ord_flag) is not bool:
            raise _reject("boolean model.ordered_reductions required")
        if ord_flag and not opt_flag:
            raise _reject("model.ordered_reductions requires model.optimized_recipe=True")
        if opt_flag:
            shape_id = r["model"]["shape_id"]
            if shape_id not in OPTIMIZED_PRODUCTION_SHAPES:
                raise _reject("production optimized model shape unsupported")
            expected_geom = OPTIMIZED_PRODUCTION_SHAPES[shape_id]
            expected = dict(tokenizer_id="o200k-d1", sequence_length=4096, adapter_rank=32)
            if any(r["model"][k] != v for k, v in expected.items()) or (
                    r["geometry"]["layers"], r["geometry"]["experts"]) != expected_geom:
                raise _reject("production optimized model differs from approved shape")
        else:
            expected = dict(shape_id="fine3_f7168_k10", tokenizer_id="o200k-d1", sequence_length=4096, adapter_rank=32)
            if any(r["model"][k] != v for k, v in expected.items()) or (
                    r["geometry"]["layers"], r["geometry"]["experts"]) != (22, 96):
                raise _reject("production model differs from C01 frozen shape")
        if r["failpoints"]:
            raise _reject("production failpoints are forbidden")
    native_layout = r.get('native_owner_layout')
    if native_layout is not None:
        if native_layout == NATIVE_OWNER_LAYOUT_LEGACY:
            if not (r['execution_profile'] == 'production'
                    and r['geometry'] == dict(layers=22, experts=96, B=128, slots=2112)
                    and r.get('state_paging', {}).get('v') == 4):
                raise _reject('native owner layout differs from the signed R-OWNERSIM policy')
        elif native_layout == NATIVE_OWNER_LAYOUT_V2:
            g = r['geometry']
            if not (r['execution_profile'] == 'production'
                    and r.get('state_paging', {}).get('v') == 4
                    and 0 < g['B'] <= g['slots']
                    and g['slots'] == g['layers'] * g['experts']):
                raise _reject('native owner layout differs from the signed native-owner-grid-v2 policy')
        else:
            raise _reject('native owner layout differs from the signed R-OWNERSIM policy')
    _native_initialization_policy(r)
    from mesh.control.native_input_policy import optional as native_input_policy
    native_input_policy(r)
    from mesh.control.native_replay_policy import optional as native_replay_policy
    native_replay_policy(r)
    from mesh.control.native_worker_policy import optional as native_worker_policy
    native_worker_policy(r)
    from mesh.control.native_numerical_policy import optional as native_numerical_policy
    native_numerical_policy(r)
    from mesh.control.native_checkpoint_policy import optional as native_checkpoint_policy
    native_checkpoint_policy(r)
    from mesh.control.native_departure_policy import optional as native_departure_policy
    native_departure_policy(r)
    from mesh.control.native_training_policy import optional as native_training_policy
    native_training_policy(r)
    from mesh.control.native_fold_policy import optional as native_fold_policy
    native_fold_policy(r)
    from mesh.control.native_fold_round import optional as native_fold_round
    native_fold_round(r)
    from mesh.control.native_faa_paging import optional as faa_paging
    faa_paging(r)
    from mesh.control.native_trunk_model import optional as trunk_model
    trunk_model(r)
    from mesh.control.canon_corpus_policy import optional as canon_corpus_policy
    canon_corpus_policy(r)
    data_source_of(r)
    from mesh.control.trunk_authority import optional as trunk_authority_policy
    trunk_authority_policy(r)
    from mesh.control.native_lr_schedule import optional as native_lr_schedule_policy
    native_lr_schedule_policy(r)
    from mesh.control.credential_validity import optional as credential_validity_policy
    credential_validity_policy(r)
    from mesh.control.open_admission import (
        allow_zero_learners as _allow_zero_learners,
        optional as open_admission_policy,
        validate_validator_quorum,
    )
    if "validator_quorum" in r:
        validate_validator_quorum(r["validator_quorum"])
    open_admission_policy(r)
    _learner_tier_policy_check(r)
    _attestation_policy_check(r)
    _ownership_epochs_policy_check(r)
    _relay_tier_policy_check(r)
    _transport_security_policy_check(r)
    _update_guards_policy_check(r)
    _scale_profile_policy_check(r)
    _native_kernels_policy_check(r)
    if r["geometry"]["slots"] % r["geometry"]["B"] and native_layout is None:
        raise _reject("block geometry must contain whole blocks")
    if (r["owner_policy"] != "ss-10" or r["capability_policy"] != "class-caps"
            or r["durability_mode"] != "two-copy" or r["diversity_mode"] != "operator" or r["rendezvous_enabled"]):
        raise _reject("v2 preserves owner, capability, durability, diversity and discovery guards")
    if r["admission_policy"] not in ("token-v1", "open-ish", "vouch-only"):
        raise _reject("unknown admission policy")
    if not 0 < r["quorum_f_num"] <= r["quorum_f_den"]:
        raise _reject("invalid rational quorum")
    for k in ("retained_head_window", "replay_window_keys", "max_parts_per_range", "max_range_tokens", "max_part_tokens",
              "w_min", "max_outstanding_ranges", "probation_windows", "m_min", "route_generation"):
        if k == "m_min" and _allow_zero_learners(r):
            continue
        if not r[k]:
            raise _reject(f"{k} must be positive")
    if r["young_outstanding_ranges"] > r["max_outstanding_ranges"] or r["archive_reserve_keys"] >= r["replay_window_keys"]:
        raise _reject("invalid outstanding/replay bounds")
    if cbor.from_f64be(r["norm_max"]) <= 0:
        raise _reject("norm_max must be positive")
    for k in ("replay_window_keys", "max_parts_per_range", "archive_reserve_keys"):
        if r[k] != r["limits"][k]:
            raise _reject(f"limits.{k} disagrees with RunObject")
    if set(r["timing"]) - set(TIMING_KEYS) - PLACEMENT_TIMING_CEILINGS.keys():
        raise DynError(DynStatus.UNKNOWN_FIELD, "unknown timing key")
    if r["timing"]["T_open_max"] < r["timing"]["T_ready"]:
        raise _reject("opening deadline precedes readiness deadline")
    if "ownership_ranges" in r:
        ranges = r["ownership_ranges"]
        blocks = [b for row in ranges for b in row["blocks"]]
        if ({row["range"] for row in ranges} != set(range(len(ranges)))
                or len(blocks) != r["geometry"]["B"] or len(blocks) != len(set(blocks))
                or any(b >= r["geometry"]["B"] for b in blocks)):
            raise _reject("ownership range table must exactly cover every block once")
    validate_run_policies(r)
    if r.get("production_launch") is True and r.get("proof_run") is True:
        raise _reject("production_launch and proof_run cannot both be True")
    _state_paging_policy(r)
    _cpu_execution_policy(r)
    _cpu_ownership_policy(r)
    _cpu_lifecycle_policy(r)
    _bounded_record(r, 256 << 10)


class SealedSchema(Schema):
    """V2 sealed-record fault mapping without changing the v1 schema DSL."""
    def validate(self, value):
        if isinstance(value, dict) and any(not isinstance(k, str) for k in value):
            raise _reject("sealed record keys must be text")
        return super().validate(value)

    def decode(self, data):
        try:
            return super().decode(data)
        except DynError as exc:
            if exc.status == DynStatus.SIZE_LIMIT:
                raise DynError(DynStatus.REFUSED_LIMIT, str(exc)) from None
            raise


DEFAULT_JOIN_CERT_MAX_LIFETIME_MS = 86_400_000
MAX_JOIN_CERT_MAX_LIFETIME_MS = 30 * 86_400_000


def join_cert_max_lifetime_ms(run_or_policy) -> int:
    """Return signed JoinCertificate lifetime cap from RunObject/PolicyCopy (default 24 h, max 30 d)."""
    if not isinstance(run_or_policy, dict) or "join_cert_max_lifetime_ms" not in run_or_policy or run_or_policy["join_cert_max_lifetime_ms"] is None:
        return DEFAULT_JOIN_CERT_MAX_LIFETIME_MS
    val = run_or_policy["join_cert_max_lifetime_ms"]
    if type(val) is not int or not 1 <= val <= MAX_JOIN_CERT_MAX_LIFETIME_MS:
        raise _reject(f"join_cert_max_lifetime_ms must be 1..{MAX_JOIN_CERT_MAX_LIFETIME_MS}")
    return val


RUN_OBJECT_V2 = SealedSchema("run-object", tuple(
    F("weight_mode", TSTR, choices=("equal-node", "tokens", "reputation")) if f.name == "weight_mode" else
    F("m_min", UINT) if f.name == "m_min" else f for f in RUN_OBJECT.fields) + (
    F("execution_profile", TSTR, choices=EXECUTION_PROFILES), F("model", MAP, schema=MODEL),
    F("capability_limits", CID), F("rate_limits", CID), F("cluster_map_cid", CID), F("cluster_map_digest", DIGEST),
    F("cluster_geneses_cid", CID, required=False),
    F("state_paging", MAP, required=False),
    F("cpu_execution", MAP, required=False),
    F("cpu_ownership", MAP, required=False),
    F("cpu_lifecycle", MAP, required=False),
    F("bootstrap_contributors_cid", CID, required=False),
    F("native_exports_cid", CID, required=False),
    F("max_nodes", UINT, required=False,
      check=lambda v: _require_record(1 <= v <= MAX_NATIVE_MAX_NODES, f"max_nodes must be 1..{MAX_NATIVE_MAX_NODES}")),
    F("native_owner_layout", TSTR, choices=NATIVE_OWNER_LAYOUTS, required=False),
    F("native_initialization", MAP, required=False),
    F("native_learner_roster", MAP, required=False),
    F("native_ready_groups", MAP, required=False),
    F("native_input_completion", MAP, required=False),
    F("native_replay_inputs", MAP, required=False),
    F("native_replay_workers", MAP, required=False),
    F("native_numerical_work", MAP, required=False),
    F("native_checkpoints", MAP, required=False),
    F("native_departure", MAP, required=False),
    F("native_training", MAP, required=False),
    F("native_member_history", MAP, required=False),
    F("native_fold_replay", MAP, required=False),
    F("native_fold_round", MAP, required=False),
    F("native_faa_paging", MAP, required=False),
    F("native_faa_mount", MAP, required=False),
    F("native_faa_seed", MAP, required=False),
    F("native_faa_backward", MAP, required=False),
    F("native_trunk_model", MAP, required=False),
    F("canon_corpus", MAP, required=False),
    F("data_source", TSTR, choices=DATA_SOURCES, required=False),
    F("trunk_authority", TSTR, choices=TRUNK_AUTHORITIES, required=False),
    F("legacy_trunk_home", MAP, required=False),
    F("native_lr_schedule", MAP, required=False),
    F("credential_validity", MAP, required=False),
    F("validator_quorum", MAP, required=False),
    F("open_admission", MAP, required=False),
    F("learner_tier", MAP, required=False),
    F("attestation", MAP, required=False),
    F("ownership_epochs", MAP, required=False),
    F("relay_tier_policy", MAP, required=False),
    F("transport_security", MAP, required=False),
    F("update_guards", MAP, required=False),
    F("scale_profile", MAP, required=False),
    F("native_kernels", MAP, required=False),
    F("release_pins", MAP, required=False),
    F("learner_protection", MAP, required=False),
    F("production_launch", BOOL, required=False),
    F("proof_run", BOOL, required=False),
    F("join_cert_max_lifetime_ms", UINT, required=False,
      check=lambda v: _require_record(1 <= v <= MAX_JOIN_CERT_MAX_LIFETIME_MS,
        f"join_cert_max_lifetime_ms must be 1..{MAX_JOIN_CERT_MAX_LIFETIME_MS}")),
    F("ownership_ranges", ARRAY, required=False, iarray=("range",),
      elem=Field("ownership-range", MAP, check=lambda row: _flat_record(row,
        (F("range", UINT), F("blocks", ARRAY, elem=UINT, order="set", check=lambda v: _require_record(bool(v), "empty ownership range")))))),
    *(F(k, MAP, required=k in ("aggregation_policy", "async_policy", "sybil_policy", "rollout")) for k in POLICY_FIELDS)),
    version=2, max_size=256 << 10, validator=_run_object_v2_validate)


class VersionedSchemas:
    """Explicit dispatch only; Schema remains a single-version boundary."""
    def __init__(self, *schemas):
        self.schemas = {s.version: s for s in schemas}

    def _schema(self, value):
        if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
            raise _reject("versioned record must be a text-keyed map")
        if "v" not in value:
            raise DynError(DynStatus.MISSING_FIELD, "record.v")
        v = value["v"]
        if type(v) is not int or v < 1:
            raise _reject("record.v must be a positive uint")
        if v not in self.schemas:
            raise DynError(DynStatus.UNKNOWN_FIELD, f"unsupported record version {v}")
        return self.schemas[v]

    def validate(self, value):
        return self._schema(value).validate(value)

    def encode(self, value):
        return self._schema(value).encode(value)

    def decode(self, raw):
        try:
            return self.validate(cbor.decode(raw, max_size=256 << 10))
        except cbor.CanonicalError as exc:
            raise DynError(DynStatus.REFUSED_LIMIT if exc.status == "SIZE_LIMIT" else exc.status, str(exc)) from None


_native_policy_bytes = ContextVar('native_policy_bytes', default=None)


@contextmanager
def native_policy_scope():
    """Retain the last decoded RunObject and policy copy during one native read."""
    if _native_policy_bytes.get() is not None:
        yield
        return
    token = _native_policy_bytes.set({})
    try:
        yield
    finally:
        _native_policy_bytes.reset(token)


class NativePolicySchemas(VersionedSchemas):
    """Reuse structural validation only for the complete original canonical bytes."""

    def _matching_bytes(self, value):
        scope = _native_policy_bytes.get()
        raw = None if scope is None else scope.get(self)
        matches = getattr(cbor._native_container_encode, 'matches', None)
        # The exact-builtin comparator distinguishes bool/int, tuple/list,
        # bytes/bytearray and subclasses. Unsupported inputs still pass
        # through the original field validator with its own refusal mapping.
        if raw is not None and callable(matches):
            try:
                if matches(value, raw) is True:
                    return raw
            except Exception:
                pass  # Optional native comparison. Use the full schema below.
        return None

    def validate(self, value):
        if self._matching_bytes(value) is not None:
            return value
        return super().validate(value)

    def encode(self, value):
        raw = self._matching_bytes(value)
        return raw if raw is not None else super().encode(value)

    def decode(self, raw):
        value = super().decode(raw)
        scope = _native_policy_bytes.get()
        if scope is not None and type(raw) is bytes and value.get('native_initialization', {}).get('v') == 3:
            scope[self] = raw
        return value


# UNADOPTED: explicit genesis commitment; the legacy descriptor stays strict.
GENESIS_RUN_MODES = ("production", "proof")
_GENESIS_V3_DOMAIN = b"mesh-run-genesis-v3\x00"


def compute_bound_run_genesis_id(
    *,
    run_mode: str,
    genesis_nonce: str,
    run_id: str,
    lineage_id: str,
) -> str:
    """Derive the 32-hex run_genesis_id cryptographically bound to run_mode under offline root."""
    if run_mode not in GENESIS_RUN_MODES:
        raise _reject(f"run_mode must be one of {GENESIS_RUN_MODES}, got {run_mode!r}")
    for label, val in (("genesis_nonce", genesis_nonce), ("run_id", run_id), ("lineage_id", lineage_id)):
        if not ids.is_hex32(val):
            raise _reject(f"{label} must be 32 lowercase hex chars")
    h = hashlib.sha256(
        _GENESIS_V3_DOMAIN
        + run_mode.encode("ascii")
        + b"\x00"
        + bytes.fromhex(genesis_nonce)
        + bytes.fromhex(run_id)
        + bytes.fromhex(lineage_id)
    ).digest()
    return h[:16].hex()


def _validate_cluster_genesis_v3(cg: dict) -> None:
    expected = compute_bound_run_genesis_id(
        run_mode=cg["run_mode"],
        genesis_nonce=cg["genesis_nonce"],
        run_id=cg["run_id"],
        lineage_id=cg["lineage_id"],
    )
    if cg["run_genesis_id"] != expected:
        raise DynError(
            DynStatus.WRONG_RUN,
            "cluster-genesis v3 run_genesis_id does not match run_mode binding",
        )


CLUSTER_GENESIS_V1 = CLUSTER_GENESIS
CLUSTER_GENESIS_V2 = SealedSchema("cluster-genesis", CLUSTER_GENESIS_V1.fields + (
    F("bootstrap_contributors_cid", CID),), version=2)
CLUSTER_GENESIS_V3 = SealedSchema("cluster-genesis", CLUSTER_GENESIS_V1.fields + (
    F("run_mode", TSTR, choices=GENESIS_RUN_MODES),
    F("genesis_nonce", HEX32),
    F("bootstrap_contributors_cid", CID, required=False),), version=3,
    validator=_validate_cluster_genesis_v3)


class GenesisSchemas(VersionedSchemas):
    """Keep every legacy decoder/refusal byte, opting in only at exact v=2 or v=3."""
    record = 'cluster-genesis'

    def _schema(self, value):
        if isinstance(value, dict) and type(value.get('v')) is int:
            if value['v'] == 3:
                return CLUSTER_GENESIS_V3
            if value['v'] == 2:
                return CLUSTER_GENESIS_V2
        return CLUSTER_GENESIS_V1

    def validate(self, value):
        return self._schema(value).validate(value)

    def encode(self, value):
        return self._schema(value).encode(value)

    def decode(self, raw):
        try:
            return CLUSTER_GENESIS_V1.decode(raw)
        except DynError as exc:
            if exc.status != DynStatus.UNKNOWN_FIELD:
                raise
            value = cbor.decode(raw, max_size=CLUSTER_GENESIS_V1.max_size)
            schema = self._schema(value)
            if schema is CLUSTER_GENESIS_V1:
                raise
            return schema.decode(raw)


CLUSTER_GENESIS = GenesisSchemas(CLUSTER_GENESIS_V1, CLUSTER_GENESIS_V2, CLUSTER_GENESIS_V3)

BOOTSTRAP_CONTRIBUTORS = SealedSchema("bootstrap-contributors", (
    F("v", UINT), *context_fields(), F("trust_basis", TSTR, choices=("genesis",)),
    F("profiles", ARRAY, elem=TSTR, order="set", max_len=8),
    F("subjects", ARRAY, iarray=("participant_id", "incarnation"), max_len=8,
      elem=Field("subject", MAP, check=lambda s: _flat_record(s, (
          F("participant_id", HEX64), F("incarnation", UINT, check=lambda n:
              _require_record(n > 0, "bootstrap incarnation must be positive")))))),
    F("status", TSTR, choices=("active", "revoked")),
    F("not_before_unix_ms", UNIX_MS), F("expiry_unix_ms", UNIX_MS)),
    validator=lambda r: _require_record(bool(r['subjects']) and bool(r['profiles'])
        and all(0 < len(p) <= 64 for p in r['profiles'])
        and r['not_before_unix_ms'] < r['expiry_unix_ms'], "bootstrap scope/validity"))

RUN_OBJECTS = NativePolicySchemas(RUN_OBJECT, RUN_OBJECT_V2)


def is_production_run(run_object: Any) -> bool:
    """Return True iff the RunObject carries the explicit sealed production_launch=True marker."""
    return isinstance(run_object, dict) and run_object.get("production_launch") is True


def is_proof_run(run_object: Any) -> bool:
    """Return True iff the RunObject carries an explicit signed proof-run marker (and NOT production_launch)."""
    if not isinstance(run_object, dict) or run_object.get("production_launch") is True:
        return False
    if run_object.get("proof_run") is True:
        return True
    sp = run_object.get("scale_profile")
    return isinstance(sp, dict) and sp.get("proof_run") is True


V2_POLICY_INPUTS = ("execution_profile", "model", "state_paging", "cpu_execution", "cpu_ownership", "cpu_lifecycle", "bootstrap_contributors_cid", "native_exports_cid", "max_nodes", "native_owner_layout", "native_initialization", "native_learner_roster", "native_ready_groups", "native_input_completion", "native_replay_inputs", "native_replay_workers", "native_numerical_work", "native_checkpoints", "native_departure", "native_training", "native_member_history", "native_fold_replay", "native_fold_round", "native_faa_paging", "native_faa_mount", "native_faa_seed", "native_faa_backward", "native_trunk_model", "canon_corpus", "data_source", "trunk_authority", "legacy_trunk_home", "native_lr_schedule", "credential_validity", "validator_quorum", "open_admission", "learner_tier", "attestation", "ownership_epochs", "relay_tier_policy", "transport_security", "update_guards", "scale_profile", "native_kernels", "release_pins", "learner_protection", "production_launch", "proof_run", "join_cert_max_lifetime_ms", "domain_version", "weight_mode", "allowed_capacity_classes",
    "cluster_map_cid", "cluster_map_digest", "cluster_geneses_cid", "ownership_ranges", "route_generation", "route_map_cid", "route_map_digest", "timing", "limits", *POLICY_FIELDS)
def _cpu_training_clock(p):
    if 'training_started_unix_ms' in p:
        _require_record('cpu_lifecycle' in p and p['run_status'] in ('TRAINING','DRAINING','CLOSED')
            and p['training_started_unix_ms'] > 0, 'CPU training clock requires the released lifecycle')


def _native_input_policy(p):
    from mesh.control.native_input_policy import optional
    optional(p)
    from mesh.control.native_replay_policy import optional as replay_inputs
    replay_inputs(p)
    from mesh.control.native_worker_policy import optional as replay_workers
    replay_workers(p)
    from mesh.control.native_numerical_policy import optional as numerical_work
    numerical_work(p)
    from mesh.control.native_checkpoint_policy import optional as checkpoints
    checkpoints(p)
    from mesh.control.native_departure_policy import optional as departure
    departure(p)
    from mesh.control.native_training_policy import optional as training
    training(p)
    from mesh.control.native_fold_policy import optional as fold
    fold(p)
    from mesh.control.native_fold_round import optional as fold_round
    fold_round(p)
    from mesh.control.native_faa_paging import optional as faa_paging
    faa_paging(p)
    from mesh.control.native_trunk_model import optional as trunk_model
    trunk_model(p)
    from mesh.control.canon_corpus_policy import optional as canon_corpus_policy
    canon_corpus_policy(p)
    ds = p.get("data_source")
    if ds == DATA_SOURCE_CANON_SERVER and "canon_corpus" not in p:
        raise DynError(DynStatus.REFUSED_POLICY, "policy copy data_source=canon_server requires canon_corpus")
    if ds == DATA_SOURCE_TILE_EXPORTER and "canon_corpus" in p:
        raise DynError(DynStatus.REFUSED_POLICY, "policy copy data_source=tile_exporter forbids canon_corpus")
    from mesh.control.trunk_authority import optional as trunk_authority_policy
    trunk_authority_policy(p)
    from mesh.control.native_lr_schedule import optional as native_lr_schedule_policy
    native_lr_schedule_policy(p)
    from mesh.control.credential_validity import optional as credential_validity_policy
    credential_validity_policy(p)
    from mesh.control.open_admission import optional as open_admission_policy, validate_validator_quorum
    if "validator_quorum" in p:
        validate_validator_quorum(p["validator_quorum"])
    open_admission_policy(p)
    _learner_tier_policy_check(p)
    _attestation_policy_check(p)
    _ownership_epochs_policy_check(p)
    _relay_tier_policy_check(p)
    _transport_security_policy_check(p)
    _update_guards_policy_check(p)
    _scale_profile_policy_check(p)
    _native_kernels_policy_check(p)


POLICY_COPY_V2 = SealedSchema("policy-copy", POLICY_COPY.fields + context_fields() + (F("run_object_version", UINT, choices=(2,)),
    F('training_started_unix_ms', UNIX_MS, required=False),
    *(f for f in RUN_OBJECT_V2.fields if f.name in V2_POLICY_INPUTS)), version=2, max_size=64 << 10,
    validator=lambda p: (_policy_validate(p), validate_run_policies(p), _state_paging_policy(p),
        _cpu_ownership_policy(p), _cpu_lifecycle_policy(p), _cpu_training_clock(p),
        _native_initialization_policy(p), _native_input_policy(p), _bounded_record(p, 64 << 10)))
POLICY_COPIES = NativePolicySchemas(POLICY_COPY, POLICY_COPY_V2)


def supported_versions(versions):
    versions = tuple(versions)
    if not versions or any(type(v) is not int or v not in (1, 2) for v in versions):
        raise DynError(DynStatus.UNKNOWN_FIELD, "unsupported policy/RunObject version opt-in")
    return versions


def membership_mode(run_object, policy, run_object_env):
    """The authenticated immutable version selects the algorithm; no local switch."""
    validate_policy_binding(policy, run_object, run_object_env)
    return {1: "S1", 2: "R1"}[run_object["v"]]


def validate_policy_context(policy, binding):
    POLICY_COPIES.validate(policy)
    if policy["v"] == 2 and (binding_of(policy) != binding_of(binding)
            or policy["run_object_version"] != 2):
        raise DynError(DynStatus.REFUSED_BINDING, "policy context/version differs")


def validate_policy_binding(policy, run_object, run_object_env):
    """After signature verification, bind copy inputs to the exact Signed<RunObject>."""
    from mesh.wire import envelope
    RUN_OBJECTS.validate(run_object)
    POLICY_COPIES.validate(policy)
    body = envelope.open_envelope(run_object_env)["body"]
    if (cbor.encode(run_object) != body or policy["v"] != run_object["v"]
            or policy["run_object_cid"] != ids.cid(run_object_env) or policy["run_object_digest"] != ids.sha256(body)):
        raise DynError(DynStatus.REFUSED_BINDING, "policy/RunObject version, CID or digest differs")
    keys = ("protocol_version_min", "protocol_version_max", "packages", "admission_policy", "owner_policy", "rank_count")
    if run_object["v"] == 2:
        keys += (*binding_of(run_object), "capability_limits", "rate_limits", *V2_POLICY_INPUTS)
    if run_object["v"] == 2 and (policy["source_policy_cid"] != policy["run_object_cid"]
            or policy["source_policy_digest"] != policy["run_object_digest"]):
        raise DynError(DynStatus.REFUSED_BINDING, "policy source differs from signed RunObject")
    if any(policy.get(k) != run_object.get(k) or (k in policy) != (k in run_object) for k in keys):
        raise DynError(DynStatus.REFUSED_BINDING, "policy changes an immutable signed RunObject field")


CAPABILITY_CLASS_V2 = Schema("capability-class", (F("v", UINT), F("hardware_cid", CID), F("benchmark_cid", CID),
    F("owner_eligible", BOOL), *_uint_fields("measured_tokens_per_s", "min_vram_bytes", "min_tokens_per_s",
        "microbatch_tokens", "accumulation", "block_cap_1x", "block_cap_2x", "grant_token_cap")))

# v2 maps retain their implicit legacy dense Spark recipe. A signed v3 map
# must name the Spark numerical recipe; M5 rows keep their existing schema.
from mesh.runtime.capability import SPARK_EXECUTION_RECIPES
CAPABILITY_SPARK_CLASS_V3 = Schema("capability-spark-class", (*CAPABILITY_CLASS_V2.fields,
    F("execution_recipe_id", TSTR, choices=SPARK_EXECUTION_RECIPES)))


_CAP_LIMITS_CACHE_LOCK = __import__('threading').Lock()
_CAP_LIMITS_CACHE = __import__('collections').OrderedDict()
_CAP_LIMITS_CACHE_MAX = 8


def validate_capability_limits(raw, run_object):
    """Authenticate content through the signed CID; qualification remains an issuer duty."""
    if not isinstance(raw, bytes):
        raise DynError(DynStatus.REFUSED_BINDING, "capability map CID differs from signed RunObject")
    raw_cid = ids.cid(raw)
    if raw_cid != run_object["capability_limits"]:
        raise DynError(DynStatus.REFUSED_BINDING, "capability map CID differs from signed RunObject")
    model = run_object.get("model")
    limits = run_object.get("limits")
    cache_enabled = os.environ.get("MESH_CAPABILITY_LIMITS_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")
    cache_key = None
    if cache_enabled and isinstance(model, dict) and isinstance(limits, dict):
        cache_key = (
            raw_cid,
            run_object.get("execution_profile"),
            run_object.get("rank_count"),
            model.get("shape_id"),
            model.get("shape_cid"),
            optimized_recipe_enabled(run_object),
            native_max_nodes(run_object),
            limits.get("max_value_bytes"),
        )
        with _CAP_LIMITS_CACHE_LOCK:
            cached = _CAP_LIMITS_CACHE.get(cache_key)
            if cached is not None:
                _CAP_LIMITS_CACHE.move_to_end(cache_key)
                return cached
    try:
        table = cbor.decode(raw)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, str(exc)) from None
    is_v4_scaled = (
        type(table) is dict
        and type(table.get('v')) is int
        and table['v'] == 4
        and native_max_nodes(run_object) > DEFAULT_NATIVE_MAX_NODES
    )
    cap = BULK_BYTES if is_v4_scaled else min(run_object["limits"]["max_value_bytes"], 64 << 10)
    _bounded_record(table, cap)
    if type(table) is dict and type(table.get('v')) is int and table['v'] == 4:
        from mesh.control.native_capability_policy import validate
        validated = validate(table, run_object)
        if cache_key is not None:
            with _CAP_LIMITS_CACHE_LOCK:
                _CAP_LIMITS_CACHE[cache_key] = validated
                _CAP_LIMITS_CACHE.move_to_end(cache_key)
                while len(_CAP_LIMITS_CACHE) > _CAP_LIMITS_CACHE_MAX:
                    _CAP_LIMITS_CACHE.popitem(last=False)
        return validated
    _flat_record(table, (F("v", UINT), F("execution_profile", TSTR, choices=EXECUTION_PROFILES), F("shape_cid", CID), F("classes", MAP)))
    if table["v"] not in (2, 3):
        raise DynError(DynStatus.UNKNOWN_FIELD, "unsupported capability map version")
    if (table["execution_profile"] != run_object["execution_profile"] or table["shape_cid"] != run_object["model"]["shape_cid"]
            or set(table["classes"]) != set(PRODUCTION_CLASSES)):
        raise DynError(DynStatus.REFUSED_BINDING, "capability profile/shape/class coverage differs")
    for name, row in table["classes"].items():
        _validate_capability_class(name, row, table['v'])
    if cache_key is not None:
        with _CAP_LIMITS_CACHE_LOCK:
            _CAP_LIMITS_CACHE[cache_key] = table
            _CAP_LIMITS_CACHE.move_to_end(cache_key)
            while len(_CAP_LIMITS_CACHE) > _CAP_LIMITS_CACHE_MAX:
                _CAP_LIMITS_CACHE.popitem(last=False)
    return table


def _validate_capability_class(name, row, version):
    if not isinstance(row, dict) or "v" in row:
        raise _reject("class row is an unversioned map")
    validator = CAPABILITY_SPARK_CLASS_V3 if version == 3 and name == 'spark-gb10-128' else CAPABILITY_CLASS_V2
    validator.validate(dict(row, v=1))
    if not all(row[k] > 0 for k in ("measured_tokens_per_s", "min_vram_bytes", "min_tokens_per_s", "microbatch_tokens", "accumulation", "grant_token_cap")):
        raise _reject("class measurements and learner limits must be positive")
    if (row["block_cap_1x"] > row["block_cap_2x"] or row["owner_eligible"] != (row["block_cap_1x"] > 0)
            or not row["owner_eligible"] and row["block_cap_2x"] != 0):
        raise _reject("owner qualification/caps disagree")


def validate_verifier_fields(run_object, candidate, *, field="verifier_digest"):
    """Structural guard; signed proof, assignment, cut and live CAS are still mandatory."""
    if field not in ("verifier_digest", "verifier_binding"):
        raise ValueError("unknown verifier field")
    enabled = "verification_policy" in RUN_OBJECTS.validate(run_object)
    if enabled and field not in candidate:
        raise DynError(DynStatus.MISSING_FIELD, field)
    if not enabled and field in candidate:
        raise _reject("verification field forbidden while policy is absent")
    if enabled:
        _check_scalar(field, DIGEST, candidate[field])


def run_policy_dependencies(run_object):
    """Additional immutable dependencies required by every v2 head/policy copy."""
    if run_object["v"] == 1:
        return []
    pairs = [(run_object[k], rec) for k, rec in (("capability_limits", "capability-limits"),
        ("cluster_map_cid", "t1-cluster-map"), ("route_map_cid", "route-spec"), ("rate_limits", "admission-policy"))]
    pairs += [(run_object["model"]["shape_cid"], "model-shape"), (run_object["model"]["recipe_cid"], "training-recipe")]
    p = run_object.get("recompute_policy", {})
    if "certification_cid" in p:
        pairs.append((p["certification_cid"], "recompute-certification"))
    if "native_fold_replay" in run_object:
        from mesh.control.native_fold_policy import RECORD
        pairs.append((run_object["native_fold_replay"]["certification_cid"], RECORD))
    if "cluster_geneses_cid" in run_object:
        pairs.append((run_object["cluster_geneses_cid"], "cluster-genesis-cover"))
    if "bootstrap_contributors_cid" in run_object:
        pairs.append((run_object["bootstrap_contributors_cid"], "bootstrap-contributors"))
    if "native_exports_cid" in run_object:
        pairs.append((run_object["native_exports_cid"], "native-export-inventory-v1"))
    if "canon_corpus" in run_object:
        pairs.append((run_object["canon_corpus"]["manifest_cid"], "canon-manifest"))
    return pairs


# FIN-SCHEMAFIX-1. These descriptors allocate bytes, never signature authority.
CONTROL_BYTES = 64 << 10
BULK_BYTES = 1 << 20


def _contract(record, fields, *, version=1, check=None, cap=CONTROL_BYTES):
    def validate(value):
        _bounded_record(value, cap)
        for prefix in ('packet', 'state', 'payload', 'work', 'evidence', 'proposal', 'entries', 'accepted_set', 'excluded_set', 'genesis'):
            cid, digest = value.get(prefix + '_cid'), value.get(prefix + '_digest')
            if cid is not None and digest is not None and cid != ids.CID_PREFIX + digest:
                raise DynError(DynStatus.REFUSED_DIGEST, prefix + ' CID/SHA256 pair differs')
        if check:
            check(value)
    return SealedSchema(record, (F("v", UINT), *fields), version=version, max_size=cap, validator=validate)


def _nested_fields(value, fields):
    return _flat_record(value, fields)


def _require_record(ok, message):
    if not ok:
        raise _reject(message)


POS_UINT = lambda name: F(name, UINT, check=_positive)
BINDING_FIELD = F("binding", MAP, check=lambda b: _flat_record(b, context_fields()))
READ_SELECTORS = {
    "corpus-manifest": (), "clock": (), "relay-set": (), "policy": (), "counter": (),
    "member": (F("table_cid", CID), F("name", TSTR, check=lambda v: _require_record(bool(v), "empty field"), max_len=256)),
    "member-table": (F("table_cid", CID),),
    "range": (F("range_id", HEX32),), "grant": (F("range_id", HEX32),),
    "completion": (F("range_id", HEX32), F("part", UINT)),
    "own": (F("block", UINT),), "head": (F("block", UINT),),
    "head-absence": (F("block", UINT),), "attempt": (F("block", UINT),),
    "current-member": (F("participant_id", HEX64),),
    "session": (F("participant_id", HEX64), POS_UINT("incarnation")),
    "owner-evidence": (F("participant_id", HEX64), POS_UINT("incarnation")),
    "serving": (F("kind", TSTR, choices=("trunk-home", "tile", "mailbox")),
        F("object_id", TSTR, check=lambda v: _require_record(bool(v), "empty field"), max_len=256), F("caller_epoch", UINT)),
}
READ_IDENTITY_FIELDS = (*context_fields(), F("participant_id", HEX64), POS_UINT("incarnation"),
    F("head_cid", CID), F("kind", TSTR, choices=tuple(READ_SELECTORS)), F("selector", MAP))


def _read_request(r):
    _flat_record(r["selector"], READ_SELECTORS[r["kind"]])


READ_REQUEST = _contract("read-request", READ_IDENTITY_FIELDS, check=_read_request)
READ_PROOF = _contract("read-proof", (F("mode", TSTR, choices=("row", "absence", "dependency")),
    F("bundle_cid", CID), F("source_vector_cid", CID), F("dependency_vector_cid", CID),
    F("domain", TSTR, choices=DOMAINS), F("partition", TSTR, check=lambda p: _require_record(_PARTITION.fullmatch(p) is not None, "partition grammar")),
    F("lineage_id", HEX32), POS_UINT("revision"), F("digest", DIGEST)))


def _read_result(r):
    _read_request(r)
    absent = r["kind"] == "head-absence"
    _require_record((r["proof"]["mode"] == "absence") == absent, "absence proof kind differs")
    _require_record(("record_cid" in r) != absent and not (absent and "record_bytes" in r), "read result extent")
    if "record_bytes" in r:
        cbor.check(r["record_bytes"])
        _require_record(ids.cid(r["record_bytes"]) == r["record_cid"], "read result CID differs")


READ_RESULT = _contract("read-result", (*READ_IDENTITY_FIELDS, F("record_cid", CID, required=False),
    F("record_bytes", BSTR, required=False, max_len=CONTROL_BYTES), F("proof", MAP, schema=READ_PROOF)), check=_read_result)

# Independent qualification preimage: it deliberately contains neither the
# containing RunObject CID, capability-map CID, nor containing head CID.
QUALIFICATION_FIELDS = (*context_fields(), F("shape_cid", CID), F("package_digest", DIGEST),
    F("participant_id", HEX64), POS_UINT("incarnation"), F("node_pubkey", BSTR, length=32),
    F("capacity_class", TSTR, choices=PRODUCTION_CLASSES), F("backend", TSTR, choices=("cuda", "mlx-metal")),
    F("architecture", TSTR, choices=("arm64",)), F("rank_count", UINT, choices=(1,)),
    F("accelerator_count", UINT, choices=(1,)), F("execution_profile", TSTR, choices=EXECUTION_PROFILES))


def _qualification(r):
    _require_record(ids.participant_id(r["node_pubkey"]) == r["participant_id"], "qualification subject key")
    _require_record(r["backend"] == {"spark-gb10-128": "cuda", "m5max-128": "mlx-metal"}[r["capacity_class"]],
                    "qualification backend/class")
    _require_record(r["not_before_unix_ms"] < r["expiry_unix_ms"], "qualification lifetime")
    if r["execution_profile"] != "production":
        _require_record(not r["owner_eligible"], "cpu/sim evidence cannot qualify an owner")


OWNER_CAPABILITY_EVIDENCE = _contract("owner-capability-evidence", (*QUALIFICATION_FIELDS,
    F("hardware_cid", CID), F("benchmark_cid", CID), F("issuer_certificate_cid", CID),
    F("issuer_operator_id", TSTR, max_len=32), F("issuer_asn", UINT, check=_positive),
    F("owner_eligible", BOOL), POS_UINT("measured_tokens_per_s"), F("owner_blocks", UINT),
    F("not_before_unix_ms", UNIX_MS), F("expiry_unix_ms", UNIX_MS)), check=_qualification)
QUALIFIED_ISSUER_SOURCE = _contract("qualified-issuer-source", (*context_fields(),
    F("issuer_pubkey", BSTR, length=32), F("issuer_certificate_cid", CID), F("operator_certificate_cid", CID),
    F("operator_id", TSTR, max_len=32), POS_UINT("asn"), F("capability", TSTR, choices=("qualify-owner",)),
    F("crl_cid", CID), F("status", TSTR, choices=("live", "revoked")),
    POS_UINT("source_generation"), POS_UINT("source_revision"), F("dependencies", CID)))
EVIDENCE_SOURCE_FIELDS = (*context_fields(), F("participant_id", HEX64), POS_UINT("incarnation"),
    POS_UINT("participant_term"), F("evidence_cid", CID), F("evidence_digest", DIGEST),
    F("capability_limits_cid", CID), F("run_object_cid", CID), F("policy_cid", CID),
    F("member_digest", DIGEST), F("session_digest", DIGEST), F("fence_digest", DIGEST),
    POS_UINT("source_generation"), POS_UINT("source_revision"), F("dependencies", CID))
OWNER_CAPABILITY_SOURCE = _contract("owner-capability-source", EVIDENCE_SOURCE_FIELDS)

RELAY_OPERATOR_POLICY = _contract("relay-operator-policy", (*context_fields(),
    F("operator_ids", ARRAY, elem=TSTR, order="set"), F("third_party_relays", BOOL, choices=(False,))),
    check=lambda r: _require_record(bool(r["operator_ids"]), "our relay operator policy is empty"))
RELAY_ELIGIBILITY_SOURCE = _contract("relay-eligibility-source", (BINDING_FIELD, F("peer_id", PEER_ID),
    F("pubkey", BSTR, length=32), F("role_cert_cid", CID), F("operator_cert_cid", CID), POS_UINT("term"),
    F("lease_id", TSTR, check=lambda v: _require_record(bool(v), "empty field"), max_len=20), F("status", TSTR, choices=("live", "revoked")),
    POS_UINT("source_generation"), POS_UINT("source_revision"), F("dependencies", CID), F("fence", DIGEST)),
    check=lambda r: _require_record(ids.peer_id(r["pubkey"]) == r["peer_id"] and r["lease_id"].isascii() and r["lease_id"].isdecimal()
        and str(int(r["lease_id"])) == r["lease_id"] and 0 < int(r["lease_id"]) < 1 << 63, "relay lease"))

INITIAL_RELAY_SESSION = _contract('initial-relay-session', (*context_fields(),
    F('peer_id', PEER_ID), F('pubkey', BSTR, length=32), POS_UINT('term'),
    F('lease_id', TSTR), F('nonce', HEX32), F('run_object_cid', CID),
    F('cluster_genesis_cid', CID), F('relay_set_cid', CID),
    F('role_cert_cid', CID), F('operator_cert_cid', CID),
    F('original_deadline_unix_ms', UNIX_MS)), version=2,
    check=lambda r: _require_record(ids.peer_id(r['pubkey']) == r['peer_id']
        and r['lease_id'].isascii() and r['lease_id'].isdecimal()
        and str(int(r['lease_id'])) == r['lease_id'] and 0 < int(r['lease_id']) < 1 << 63,
        'initial relay identity/lease'))

# Signed candidate authorization preimage has no candidate/head digest or
# verifier fields. The independent assignment and policy are explicit inputs.
CANDIDATE_PREIMAGE = _contract("candidate-preimage", (*context_fields(), F("kind", TSTR,
    choices=("fold", "handoff", "activation", "faa")), F("object_id", TSTR, check=lambda v: _require_record(bool(v), "empty field"), max_len=256),
    POS_UINT("term"), F("parent_cid", CID), F("cut_cid", CID), F("state_cid", CID), F("state_digest", DIGEST),
    F("rank_digests", ARRAY, elem=DIGEST), F("assignment_cid", CID), F("policy_cid", CID),
    F("capacity_class", TSTR, choices=PRODUCTION_CLASSES), F("recompute_policy_cid", CID)))
ASSIGNMENT_EVIDENCE = _contract("assignment-evidence", (*context_fields(), F("object_id", TSTR, check=lambda v: _require_record(bool(v), "empty field")),
    POS_UINT("term"), F("owner_pid", HEX64), POS_UINT("owner_inc"), F("verifier_pid", HEX64),
    POS_UINT("verifier_inc"), F("owner_operator", TSTR, max_len=32), F("verifier_operator", TSTR, max_len=32),
    POS_UINT("owner_asn"), POS_UINT("verifier_asn"), F("policy_cid", CID), F("source_cid", CID)),
    check=lambda r: _require_record(r["owner_pid"] != r["verifier_pid"]
        and r["owner_operator"] != r["verifier_operator"] and r["owner_asn"] != r["verifier_asn"], "assignment independence"))

HANDOFF_PAYLOAD = _contract("handoff-payload", (F("block", UINT), F("participant_id", HEX64),
    POS_UINT("incarnation"), F("envelope", BSTR, check=lambda v: _require_record(bool(v), "empty field"), max_len=CONTROL_BYTES),
    F("receipt_set", BSTR, check=lambda v: _require_record(bool(v), "empty field"), max_len=CONTROL_BYTES)))
HANDOFF_REQUEST = _contract("handoff-request", (BINDING_FIELD, F("q", TSTR, check=lambda v: _require_record(bool(v), "empty field"), max_len=256),
    F("kind", TSTR, choices=("seal", "activate")), POS_UINT("expected_own_term"), F("attempt_id", HEX32),
    F("payload", MAP, check=lambda p: HANDOFF_PAYLOAD.validate(dict(p, v=1))
        if "v" not in p else (_ for _ in ()).throw(_reject("nested payload has no v")))))

FAA_NAMES = ("indexer", "router")
FAA_NAME = F("name", TSTR, choices=FAA_NAMES)
FAA_RECORD = _contract("faa-record", (POS_UINT("term"), FAA_NAME, F("version", UINT), F("base", UINT, required=False),
    F("state_cid", CID), F("state_digest", DIGEST), F("accepted_set_cid", CID), F("accepted_set_digest", DIGEST),
    F("accepted_count", UINT), F("settlement", TSTR, choices=("canonical", "pending"))),
    check=lambda r: _require_record((r["version"] == 0 and "base" not in r and r["accepted_count"] == 0)
        or ("base" in r and r["version"] == r["base"] + 1), "FAA predecessor"))
FAA_ADMISSION = _contract("faa-admission", (F("term", UINT, choices=(1,)), FAA_NAME, F("contributor_pid", HEX64),
    POS_UINT("contributor_inc"), POS_UINT("seq"), F("packet_cid", CID), F("packet_digest", DIGEST),
    POS_UINT("actual_tokens"), F("grant_context", DIGEST), F("rng_context", DIGEST)))
FAA_OUTCOME = _contract("faa-outcome", (POS_UINT("term"), FAA_NAME, F("version", UINT),
    F("accepted_set_cid", CID), F("accepted_set_digest", DIGEST), F("accepted_count", UINT),
    F("excluded_set_cid", CID), F("excluded_set_digest", DIGEST), F("excluded_count", UINT),
    F("settlement", TSTR, choices=("canonical",))))
FAA_PENDING = _contract("faa-pending", (POS_UINT("term"), FAA_NAME, F("entries_cid", CID),
    F("entries_digest", DIGEST), F("count", UINT)))
FAA_IDENTITY_FIELDS = (*context_fields(), FAA_NAME, POS_UINT("term"), F("version", UINT), F("round", UINT),
    F("cohort_digest", DIGEST), F("proposal_cid", CID), F("proposal_digest", DIGEST))
FAA_VERSION_GET = _contract("faa-version-get", (*FAA_IDENTITY_FIELDS, F("kind", TSTR, choices=("faa-version",))))
FAA_QUERY = _contract("faa-query", (*context_fields(), FAA_NAME, F("q", TSTR, check=lambda v: _require_record(bool(v), "empty field"), max_len=256)))
FAA_SUBMIT = _contract("faa-submit", (*FAA_IDENTITY_FIELDS, F("participant_id", HEX64), POS_UINT("incarnation"),
    POS_UINT("seq"), F("base_version", UINT), F("packet_cid", CID), F("packet_digest", DIGEST),
    POS_UINT("actual_tokens"), F("grant_context", DIGEST), F("rng_context", DIGEST),
    F("work_cid", CID), F("work_digest", DIGEST)),
    check=lambda r: _require_record(r["version"] == r["base_version"], "FAA submit base/version"))
# The numerical JSON/binary codecs are unchanged. Wire signs ONLY this metadata.
FAA_PACKET_METADATA = _contract("faa-packet", tuple(f for f in FAA_SUBMIT.fields if f.name != "v"), version=2, check=FAA_SUBMIT.validator)
FAA_STATE_METADATA = _contract("faa-state", (*FAA_IDENTITY_FIELDS, F("state_cid", CID), F("state_digest", DIGEST),
    F("accepted_set_cid", CID), F("accepted_set_digest", DIGEST), F("source_cid", CID),
    F("dependencies", CID)), version=2)
PRODUCTIVE_WORK_EVIDENCE = _contract("productive-work-evidence", (*context_fields(), FAA_NAME,
    F("participant_id", HEX64), POS_UINT("incarnation"), POS_UINT("seq"), F("base_version", UINT),
    F("rng_context", DIGEST), F("payload_cid", CID), F("payload_digest", DIGEST),
    F("grant_cid", CID), F("completion_cid", CID), F("assignment_cid", CID), F("policy_cid", CID),
    F("work_class", TSTR, choices=("training", "verification")), POS_UINT("input_tokens"),
    F("productive_unmasked_tokens", UINT), F("norm", F64BE), POS_UINT("source_generation"),
    POS_UINT("source_revision"), F("dependencies", CID)), check=lambda r: _require_record(
        r["productive_unmasked_tokens"] <= r["input_tokens"] and cbor.from_f64be(r["norm"]) >= 0,
        "productive work bounds"))

BUCKET_FIELDS = tuple(POS_UINT(k) for k in ('rate_per_s', 'burst', 'max_buckets'))
ADMISSION_POLICY = _contract('admission-policy', (*context_fields(),
    F('arm', TSTR, choices=('token-v1', 'open-ish', 'vouch-only')),
    F('capacity_class', TSTR, choices=PRODUCTION_CLASSES), F('ipv4_prefix', UINT), F('ipv6_prefix', UINT),
    F('asn_source', TSTR, check=lambda v: _asn_source(v)),
    F('buckets', MAP, check=lambda b: _flat_record(b, tuple(F(k, MAP,
        check=lambda row: _flat_record(row, BUCKET_FIELDS)) for k in ('key', 'ip_prefix', 'asn')))),
    *(POS_UINT(k) for k in ('queue_bound', 'capacity', 'service_time_ms', 'probation_k',
        'probation_window_s', 'proven_windows'))), check=lambda r: _require_record(
            r['ipv4_prefix'] <= 32 and r['ipv6_prefix'] <= 128, 'admission prefix lengths'))


def _asn_prefix(row):
    import ipaddress
    _flat_record(row, (F('prefix', TSTR), F('asn', TSTR)))
    try:
        network = ipaddress.ip_network(row['prefix'], strict=True)
        valid = (str(network) == row['prefix'] and row['asn'].isascii() and row['asn'].isdecimal()
            and str(int(row['asn'])) == row['asn'] and 0 < int(row['asn']) < 1 << 32)
    except ValueError:
        valid = False
    _require_record(valid, 'ASN prefix/number')


ADMISSION_ASN = _contract('admission-asn', (*context_fields(), F('operator_id', TSTR),
    F('operator_certificate_cid', CID), F('not_before_unix_ms', UNIX_MS), F('expiry_unix_ms', UNIX_MS),
    POS_UINT('prefix_bound'), POS_UINT('cache_bound'),
    F('prefixes', ARRAY, elem=Field('prefix', MAP, check=_asn_prefix))), check=lambda r: _require_record(
        r['not_before_unix_ms'] < r['expiry_unix_ms'] and r['prefix_bound'] <= CONTROL_BYTES
        and r['cache_bound'] <= CONTROL_BYTES and len(r['prefixes']) <= r['prefix_bound']
        and len({p['prefix'] for p in r['prefixes']}) == len(r['prefixes']), 'ASN lifetime/cover'))
ADMISSION_FIELDS = (F('participant_id', HEX64), F('node_pubkey', BSTR, length=32), F('token_id', HEX32),
    F('capacity_class', TSTR), POS_UINT('launch_generation'), F('launch_nonce_digest', DIGEST),
    F('expected_participant_floor', UINT), POS_UINT('protocol_version'), F('package_digest', DIGEST))


def _queue_entry(entry, *, previous=False):
    fields = (F('ticket', DIGEST), F('admission', MAP, check=lambda a: _flat_record(a, ADMISSION_FIELDS)),
        F('enqueued_ms', UNIX_MS), F('state', TSTR, choices=('admitted',) if previous else ('waiting', 'active', 'admitted')),
        F('expires_unix_ms', UNIX_MS), F('deadline_unix_ms', UNIX_MS), F('original_deadline_unix_ms', UNIX_MS))
    if not previous:
        fields += (F('previous', MAP, required=False, check=lambda e: _queue_entry(e, previous=True)),)
    _flat_record(entry, fields)
    a = entry['admission']
    _require_record(a['participant_id'] == ids.participant_id(a['node_pubkey'])
        and entry['ticket'] == ids.sha256(cbor.encode(a)), 'FIFO immutable launch identity')
    _require_record(entry['deadline_unix_ms'] == entry['original_deadline_unix_ms'], 'FIFO deadline moved from its original value')
    if 'previous' in entry:
        old = entry['previous']['admission']
        _require_record(old['participant_id'] == a['participant_id'] and old['launch_generation'] < a['launch_generation'],
                        'FIFO saved previous reservation')


ADMISSION_QUEUE_STATE = _contract('admission-queue-state', (*context_fields(), F('policy_cid', CID), POS_UINT('term'),
    F('entries', ARRAY, elem=Field('entry', MAP, check=_queue_entry))), version=2,
    check=lambda r: _require_record(len({e['ticket'] for e in r['entries']}) == len(r['entries']) and
        len({(e['admission']['participant_id'], e['admission']['launch_generation']) for e in r['entries']}) == len(r['entries']),
        'FIFO duplicate launch'))


def validate_admission_queue_successor(previous, current):
    """Call in the queue actor's same-CAS builder before writing a v2 state.

    A saved previous reservation belongs to an OLDER launch; it has its own
    deadline. A retained ticket's original deadline cannot change on retry,
    recovery or state transition, even by changing both deadline fields.
    """
    ADMISSION_QUEUE_STATE.validate(previous)
    ADMISSION_QUEUE_STATE.validate(current)
    if (binding_of(previous) != binding_of(current) or previous['policy_cid'] != current['policy_cid']
            or current['term'] != previous['term'] + 1):
        raise DynError(DynStatus.REFUSED_PREDECESSOR, 'FIFO state binding/term changed')
    originals = {}
    for state in (previous, current):
        for entry in state['entries']:
            for retained in (entry, entry.get('previous')):
                if retained is None:
                    continue
                identity = {k: retained[k] for k in ('ticket', 'admission', 'enqueued_ms', 'expires_unix_ms',
                                                     'deadline_unix_ms', 'original_deadline_unix_ms')}
                old = originals.setdefault(retained['ticket'], identity)
                if old != identity:
                    raise DynError(DynStatus.REFUSED_DEADLINE, 'retained FIFO ticket identity/deadline changed')
    return current
ADMISSION_TERMINAL = _contract('admission-terminal', (F('ticket', DIGEST), F('status', UINT, choices=tuple(int(v) for v in
    (DynStatus.SUPERSEDED, DynStatus.REFUSED_PACKAGE, DynStatus.REFUSED_FLOOR, DynStatus.TOKEN_REJECTED,
     DynStatus.PAYLOAD_FORK, DynStatus.REFUSED_POLICY, DynStatus.REVOKED, DynStatus.REFUSED_DEADLINE)))))
ADMISSION_LEDGER = _contract('admission-ledger', (*context_fields(), F('node_pubkey_digest', DIGEST),
    F('credential_id', HEX32), F('revoked_unix_ms', UNIX_MS), F('evidence_cid', CID)))
ADMISSION_DECISION = _contract('admission-decision', (*context_fields(), F('node_pubkey', BSTR, length=32),
    F('participant_id', HEX64), POS_UINT('incarnation'), F('evidence_cid', CID), F('policy_cid', CID),
    F('decision', TSTR, choices=('revoke',)), POS_UINT('term'), POS_UINT('source_generation'),
    POS_UINT('source_revision'), F('dependencies', CID)),
    check=lambda r: _require_record(ids.participant_id(r['node_pubkey']) == r['participant_id'], 'admission decision subject'))
ADMISSION_ALARM = _contract('admission-alarm', (*context_fields(), F('alarm_id', HEX32), F('policy_cid', CID),
    F('head_cid', CID), F('evidence_cid', CID), F('scope', TSTR), F('reason', TSTR, max_len=256),
    F('observed_unix_ms', UNIX_MS), POS_UINT('source_generation'), POS_UINT('source_revision'), F('dependencies', CID)))

CLUSTER_GENESIS_COVER = _contract('cluster-genesis-cover', (F('entries', ARRAY,
    elem=Field('entry', MAP, check=lambda e: _flat_record(e, (POS_UINT('cluster_id'),
        F('genesis_env', BSTR, max_len=CONTROL_BYTES), F('genesis_cid', CID), F('genesis_digest', DIGEST)))),
    iarray=('cluster_id',)),))
FENCE_SHARD_DESCRIPTOR = _contract('fence-shard-descriptor', (F('domain', TSTR, choices=DOMAINS),
    F('partition', TSTR), F('cid', CID), F('digest', DIGEST), F('count', UINT), F('byte_length', UINT)),
    check=lambda r: _require_record(r['byte_length'] <= BULK_BYTES, 'fence shard extent'))

# V2 FAA copies explicitly carry the source identity; old record names stay v1.
FAA_RECORD_V2 = _contract('faa-record', tuple(f for f in FAA_RECORD.fields if f.name != 'v') +
    (*context_fields(), F('round', UINT), F('cohort_digest', DIGEST), F('proposal_cid', CID),
     F('proposal_digest', DIGEST), F('source_cid', CID), F('dependencies', CID)), version=2,
    check=FAA_RECORD.validator)
FAA_ADMISSION_V2 = _contract('faa-admission', tuple(f for f in FAA_ADMISSION.fields if f.name != 'v') +
    (*context_fields(), F('base_version', UINT), F('round', UINT), F('work_cid', CID), F('work_digest', DIGEST)), version=2)
FAA_OUTCOME_V2 = _contract('faa-outcome', tuple(f for f in FAA_OUTCOME.fields if f.name != 'v') +
    (*context_fields(), F('round', UINT), F('cohort_digest', DIGEST), F('proposal_cid', CID),
     F('proposal_digest', DIGEST), F('source_cid', CID), F('dependencies', CID)), version=2)
FAA_PENDING_V2 = _contract('faa-pending', tuple(f for f in FAA_PENDING.fields if f.name != 'v') +
    (*context_fields(), F('source_cid', CID), F('dependencies', CID)), version=2)


def validate_faa_blob(metadata, raw, *, kind, bulk_cap):
    """Bind existing numerical bytes; neither decode nor re-encode their codec."""
    if kind not in ('packet', 'state'):
        raise DynError(DynStatus.UNKNOWN_FIELD, 'FAA blob kind')
    schema = FAA_PACKET_METADATA if kind == 'packet' else FAA_STATE_METADATA
    schema.validate(metadata)
    if type(bulk_cap) is not int or not 0 < bulk_cap <= BULK_BYTES or type(raw) is not bytes or len(raw) > bulk_cap:
        raise DynError(DynStatus.REFUSED_LIMIT, 'FAA bulk extent needs an accepted cap/paging')
    prefix = 'packet' if kind == 'packet' else 'state'
    if metadata[prefix+'_cid'] != ids.cid(raw) or metadata[prefix+'_digest'] != ids.sha256(raw):
        raise DynError(DynStatus.REFUSED_DIGEST, 'FAA numerical bytes differ from signed metadata')


def handoff_preimage(request, *, method, binding, participant_id, incarnation):
    HANDOFF_REQUEST.validate(request)
    if (method not in ('Seal', 'Activate') or request['kind'] != method.lower()
            or request['binding'] != binding_of(binding)
            or (request['payload']['participant_id'], request['payload']['incarnation']) != (participant_id, incarnation)):
        raise DynError(DynStatus.REFUSED_BINDING, 'handoff RPC method/context/actor differs')
    for name in ('envelope', 'receipt_set'):
        try:
            cbor.check(request['payload'][name])
        except cbor.CanonicalError as exc:
            raise DynError(exc.status, str(exc)) from None
    return HANDOFF_REQUEST.encode(request)


def _asn_source(value):
    try:
        valid = re.fullmatch(r'cid:[0-9a-f]+', value) is not None and ids.is_cid(bytes.fromhex(value[4:]))
    except ValueError:
        valid = False
    _require_record(valid, 'canonical pinned ASN source CID')

READY_ACK_REQUEST = _contract('ready-ack-request', (F('kind', TSTR, choices=('ready',)),
    F('attempt_id', HEX32), F('ready', BSTR, max_len=CONTROL_BYTES)))
READY_IMPORT_REQUEST = _contract('ready-import-request', (F('kind', TSTR, choices=('ready-import',)),
    F('attempt_id', HEX32), F('ready', BSTR, max_len=CONTROL_BYTES),
    F('receipts', ARRAY, elem=F('receipt', BSTR, max_len=CONTROL_BYTES), max_len=2)),
    check=lambda r: _require_record(len(r['receipts']) == 2, 'two original READY receipts required'))
CPU_FAA_SEED_REQUEST = _contract('cpu-faa-seed-request', (F('kind', TSTR, choices=('cpu-faa-seed',)),
    FAA_NAME), version=2)
CPU_FAA_IMPORT_REQUEST = _contract('cpu-faa-import-request', (F('kind', TSTR, choices=('cpu-faa-import',)),
    FAA_NAME, F('metadata', BSTR, max_len=CONTROL_BYTES),
    F('receipts', ARRAY, elem=F('receipt', BSTR, max_len=CONTROL_BYTES), max_len=2)), version=2,
    check=lambda r: _require_record(len(r['receipts']) == 2, 'two physical FAA seed copies required'))
HANDOFF_BLOB_GET = _contract('handoff-blob-get', (*context_fields(), F('kind', TSTR, choices=('handoff-component',)),
    F('block', UINT), POS_UINT('expected_own_term'), F('attempt_id', HEX32), F('cid', CID), F('digest', DIGEST)),
    check=lambda r: _require_record(r['cid'] == ids.CID_PREFIX+r['digest'], 'handoff component CID/SHA256'))

CPU_HANDOFF_SAFE_POINT = _contract('cpu-handoff-safe-point', (*context_fields(),
    F('block', UINT, choices=(0,)), F('participant_id', HEX64), POS_UINT('incarnation'),
    F('target_pid', HEX64), POS_UINT('target_inc'), POS_UINT('own_term'),
    F('head_digest', DIGEST), F('state_cid', CID), F('state_digest', DIGEST),
    F('rank_digests', ARRAY, elem=DIGEST, max_len=1), POS_UINT('byte_length'),
    F('optimizer_steps', UINT, choices=(0, 3)), F('model', BSTR, max_len=CONTROL_BYTES),
    F('manifest', BSTR, max_len=CONTROL_BYTES), F('captured_unix_ms', UNIX_MS),
    F('original_deadline_unix_ms', UNIX_MS)), version=2,
    check=lambda r: _require_record(r['state_cid'] == ids.CID_PREFIX+r['state_digest']
        and len(r['rank_digests']) == 1 and r['participant_id'] != r['target_pid']
        and r['captured_unix_ms'] < r['original_deadline_unix_ms'], 'exact CPU donor cut'))

CPU_HANDOFF_REQUEST = _contract('cpu-handoff-request', (F('kind', TSTR, choices=('cpu-handoff', 'cpu-handoff-reserve')),
    F('point', BSTR, max_len=CONTROL_BYTES)), version=2)


def handoff_transaction_identity(request, *, proof=None, verifier_digest=None):
    """Keep the existing participant q/phash semantic identity on RPC forwarding."""
    from . import txn
    HANDOFF_REQUEST.validate(request)
    p = request['payload']
    q = txn.q_key('handoff', p['block'], request['attempt_id'], request['kind'])
    if request['q'] != q:
        raise DynError(DynStatus.PAYLOAD_FORK, 'handoff transaction q differs')
    semantic = dict(block=p['block'], attempt_id=request['attempt_id'], effect=request['kind'],
        participant_id=p['participant_id'], incarnation=p['incarnation'], envelope=p['envelope'], receipt_set=p['receipt_set'])
    if proof is not None:
        _check_scalar('verifier_digest', DIGEST, verifier_digest)
        if (type(proof) is not txn.CandidateGuard or
                (proof.inputs.kind, proof.inputs.object_id, proof.inputs.term) !=
                ('handoff' if request['kind'] == 'seal' else 'activation', str(p['block']), request['expected_own_term'])):
            raise DynError(DynStatus.REFUSED_BINDING, 'handoff proof differs from original effect')
        semantic['authorization'] = proof.identity()
        semantic['verifier_digest'] = verifier_digest
    return q, txn.payload_hash(semantic)


def ownership_home(run, routes, block):
    if type(block) is not int or not 0 <= block < run['geometry']['B']:
        raise DynError(DynStatus.REFUSED_BINDING, 'ownership block is outside the run')
    owners = [r for r in routes if r['domain'] == 'ownership']
    if 'ownership_ranges' not in run:
        if len(owners) == 1 and owners[0]['partition'] == '0' and owners[0]['ranges'] == [0]:
            return '0'
        raise DynError(DynStatus.MISSING_FIELD, 'ownership requires a signed block/range table')
    ids_for_block = [row['range'] for row in run['ownership_ranges'] if block in row['blocks']]
    homes = [row['partition'] for row in owners if any(index in row['ranges'] for index in ids_for_block)]
    if len(ids_for_block) != 1 or len(homes) != 1:
        raise DynError(DynStatus.REFUSED_BINDING, 'ownership block does not have one signed home')
    return homes[0]


# FIN-PROOFGUARD-1: ratify the exact merged proofs preimage, without changing
# CANDIDATE_PREIMAGE, ASSIGNMENT_EVIDENCE or any v1 descriptor.
CANDIDATE_KIND = F('kind', TSTR, choices=('fold', 'handoff', 'activation', 'faa'))
ASSIGNMENT_CUT = _contract('assignment-cut', (*context_fields(), CANDIDATE_KIND,
    F('object_id', TSTR, max_len=256), POS_UINT('term'), POS_UINT('generation'),
    F('sequence', UINT), F('role', TSTR, choices=('verifier',)),
    F('owner_class', TSTR, choices=PRODUCTION_CLASSES), F('verifier_class', TSTR, choices=PRODUCTION_CLASSES)))
def _candidate_cut(value):
    _require_record(('block' not in value) == (value['kind'] == 'faa'), 'candidate block/kind')
    for name in ('assignment', 'parent', 'evidence', 'consumed_vector', 'filtered_set'):
        _require_record(value[name+'_cid'] == ids.CID_PREFIX + value[name+'_digest'], 'candidate cut CID/digest')


CANDIDATE_CUT = _contract('candidate-cut', (*context_fields(), CANDIDATE_KIND,
    F('object_id', TSTR, max_len=256), POS_UINT('term'), F('sequence', UINT), POS_UINT('generation'),
    F('block', UINT, required=False),
    *(f for prefix in ('assignment', 'parent', 'evidence', 'consumed_vector', 'filtered_set')
      for f in (F(prefix+'_cid', CID), F(prefix+'_digest', DIGEST))), F('geometry_digest', DIGEST)),
    check=_candidate_cut)

# Exact existing VerificationWork assignment. G remains the sole issuer and
# these structural records do not authenticate sampling, qualification or work.
VERIFICATION_WORK_ASSIGNMENT = _contract('verification-work-assignment', (*context_fields(),
    F('work_class', TSTR, choices=('verification',)), F('original_range_id', HEX32),
    F('duplicate_range_id', HEX32), F('participant_id', HEX64), POS_UINT('incarnation'),
    F('verifier_pid', HEX64), POS_UINT('verifier_inc'),
    *(F(k, CID) for k in ('accepted_state_cid', 'evidence_cid', 'original_range_cid',
                         'duplicate_range_cid', 'run_object_cid')),
    F('owner_class', TSTR, choices=PRODUCTION_CLASSES), F('verifier_class', TSTR, choices=PRODUCTION_CLASSES)),
    check=lambda r: _require_record(r['original_range_id'] != r['duplicate_range_id']
        and r['participant_id'] != r['verifier_pid'], 'duplicate work identity'))
VERIFICATION_ACCOUNTING = _contract('verification-accounting', (POS_UINT('term'),
    *(F(k, UINT) for k in ('issued_grants', 'issued_tokens', 'completed_grants', 'completed_tokens'))),
    check=lambda r: _require_record(r['completed_grants'] <= r['issued_grants']
        and r['completed_tokens'] <= r['issued_tokens'], 'verification accounting exceeds issues'))
VERIFICATION_DECISION = _contract('verification-verdict', (F('original_digest', DIGEST),
    F('duplicate_digest', DIGEST), F('match', BOOL)))

# T2 canonical_decisions() has precisely this unversioned entry shape. Do not
# attribute malformed/unauthenticated packets to a subject or invent a status.
def aggregation_decision_entry(row):
    fields = (F('packet_digest', DIGEST), F('participant_id', HEX64, required=False),
        F('incarnation', UINT, required=False, check=_positive), F('status', UINT, choices=tuple(int(s) for s in DynStatus)),
        F('weight', UINT))
    _flat_record(row, fields)
    _require_record(('participant_id' in row) == ('incarnation' in row), 'partial decision subject')
    _require_record(row['status'] == int(DynStatus.OK) or row['weight'] == 0, 'refused decision has weight')
    _require_record(row['status'] != int(DynStatus.OK) or 'participant_id' in row, 'accepted decision has no subject')

AGGREGATION_DECISION_SOURCE = _contract('aggregation-decision-source', (*context_fields(),
    F('object_id', TSTR, max_len=256), POS_UINT('round_id'), F('policy_cid', CID),
    F('accepted_set_cid', CID), F('accepted_set_digest', DIGEST), F('decisions_cid', CID),
    F('decisions_digest', DIGEST), F('replay_history_cid', CID),
    POS_UINT('source_generation'), POS_UINT('source_revision'), F('dependencies', CID)),
    check=lambda r: _require_record(r['decisions_cid'] == ids.CID_PREFIX + r['decisions_digest'],
                                    'aggregation decisions CID/digest'))

# Closed serialization of FleetAsync.AsyncSnapshot. Cadence and staleness are
# derived from the signed policy, never accepted as caller-chosen weights.
ASYNC_SOURCE = _contract('async-source', (*context_fields(), F('packet_digest', DIGEST),
    *(F(k, CID) for k in ('head_cid', 'source_vector_cid', 'dependency_vector_cid', 'policy_cid')),
    F('participant_pubkey', BSTR, length=32), F('participant_id', HEX64), POS_UINT('incarnation'),
    *(F(k, UINT) for k in ('frag', 'version', 'base_version', 'head_version')),
    F('base_digest', DIGEST), F('grant_id', HEX32), POS_UINT('actual_tokens'),
    F('capacity_class', TSTR, choices=PRODUCTION_CLASSES), F('capability_limits_cid', CID),
    F('deadline_unix_ms', UNIX_MS), F('state_digest', DIGEST), F('consumed_vector', BSTR, max_len=CONTROL_BYTES),
    F('stream_id', TSTR, max_len=200), POS_UINT('source_generation'), POS_UINT('source_revision'),
    F('dependencies', CID)), check=lambda r: _require_record(
        ids.participant_id(r['participant_pubkey']) == r['participant_id']
        and r['base_version'] <= r['head_version'] < r['version'], 'async identity/base'))


def validate_productive_work(value):
    PRODUCTIVE_WORK_EVIDENCES.validate(value)
    _require_record(value['work_class'] == 'training' or value['productive_unmasked_tokens'] == 0,
                    'verification work cannot receive productive credit')
    return value


def rational_factor(value):
    from fractions import Fraction
    _require_record(type(value) is list and len(value) == 2
        and all(type(x) is int for x in value) and 0 <= value[0] <= value[1]
        and 0 < value[1] <= cbor.UINT64_MAX, 'bounded rational factor')
    result = Fraction(*value)
    _require_record(value == [result.numerator, result.denominator], 'noncanonical rational factor')
    return result


def aggregation_weight_entry(row):
    from mesh.runtime.aggregation.robust import terminal_merge_weight
    _flat_record(row, (F('participant_id', HEX64), POS_UINT('incarnation'), POS_UINT('sequence'),
        F('packet_digest', DIGEST), POS_UINT('actual_tokens'), F('staleness', ARRAY),
        F('probation', ARRAY), F('reputation', ARRAY), F('weight', UINT)))
    expected = terminal_merge_weight(row['actual_tokens'], *(rational_factor(row[k])
        for k in ('staleness', 'probation', 'reputation')))
    _require_record(row['weight'] == expected, 'T2 single terminal floor differs')


def aggregation_accepted_bytes(entries):
    return cbor.encode(sorted({ids.CID_PREFIX + row['packet_digest'] for row in entries}))


def aggregation_replay_history(rows):
    _require_record(type(rows) is list and all(type(row) is list and len(row) == 2 and ids.is_hex64(row[0])
        and type(row[1]) is bytes and len(row[1]) == 32 for row in rows), 'aggregation replay history differs')
    _require_record(rows == sorted(rows) and len(rows) == len({tuple(row) for row in rows}),
                    'aggregation replay order differs')


def _aggregation_set(value):
    entries = {(r['packet_digest'], r['participant_id'], r['incarnation']): r['weight'] for r in value['entries']}
    accepted = [r for r in value['decisions'] if r['status'] == int(DynStatus.OK)]
    _require_record(len(entries) == len(value['entries']) == len(accepted)
        and entries == {(r['packet_digest'], r['participant_id'], r['incarnation']): r['weight'] for r in accepted},
        'accepted aggregation decisions/weights differ')
    ordered = sorted(value['decisions'], key=lambda r: (r.get('participant_id', ''), r.get('incarnation', 0),
                                                       r['packet_digest'], r['status'], r['weight']))
    _require_record(value['decisions'] == ordered, 'aggregation decision order')
    raw = aggregation_accepted_bytes(value['entries'])
    _require_record(value['accepted_set_cid'] == ids.cid(raw)
        and value['accepted_set_digest'] == ids.sha256(raw), 'aggregation original accepted set differs')
    if 'inline_replay_history' in value:
        _require_record(value['object_id'] == '0' and value['round_id'] == 2 and 'inline_dependencies' in value,
                        'trained aggregation source differs')
        replay = value['inline_replay_history']
        _require_record(ids.cid(replay) == value['replay_history_cid'], 'inline aggregation replay CID differs')
        aggregation_replay_history(cbor.decode(replay))
    if 'inline_dependencies' in value:
        _require_record(ids.cid(value['inline_dependencies']) == value['dependencies'],
                        'inline aggregation source bytes differ from original CID')
        rows = cbor.decode(value['inline_dependencies'])
        _require_record(type(rows) is list, 'inline aggregation source must be a list')
        seen = set()
        for row in rows:
            _require_record(type(row) is dict and (row.keys() == {'key','absent'} and row['absent'] is True
                or row.keys() == {'key','value','revision','lease'} and type(row['value']) is bytes
                and type(row['revision']) is int and row['revision'] > 0
                and type(row['lease']) is int and row['lease'] >= 0), 'inline aggregation source row differs')
            _require_record(type(row['key']) is str and row['key'] not in seen, 'inline aggregation source key differs')
            seen.add(row['key'])


AGGREGATION_SET = _contract('aggregation-set', (*context_fields(), F('object_id', TSTR, max_len=256),
    POS_UINT('term'), POS_UINT('round_id'), F('policy_cid', CID),
    F('accepted_set_cid', CID), F('accepted_set_digest', DIGEST),
    F('entries', ARRAY, elem=F('entry', MAP, check=aggregation_weight_entry),
      iarray=('participant_id', 'incarnation', 'sequence')), F('decisions', ARRAY,
      elem=F('decision', MAP, check=aggregation_decision_entry)), F('replay_history_cid', CID),
    POS_UINT('source_generation'), POS_UINT('source_revision'), F('dependencies', CID),
    F('inline_dependencies', BSTR, max_len=32<<10, required=False),
    F('inline_replay_history', BSTR, max_len=32<<10, required=False)), check=_aggregation_set)


def faa_aggregation_weight_entry(row):
    # T24's retained admission and its numerical packet have distinct bytes.
    # Keep both identities; the original terminal floor still validates every
    # factor exactly once.
    _require_record(type(row) is dict and 'admission_digest' in row, 'FAA admission digest missing')
    _check_scalar('admission_digest', DIGEST, row['admission_digest'])
    aggregation_weight_entry({k:v for k,v in row.items() if k != 'admission_digest'})


def _faa_aggregation_set(value):
    _require_record(value['object_id'] in FAA_NAMES, 'FAA aggregation family differs')
    original = dict(value)
    original['entries'] = [dict({k:v for k,v in row.items() if k != 'admission_digest'},
        packet_digest=row['admission_digest']) for row in value['entries']]
    admissions = cbor.encode(sorted({ids.CID_PREFIX+r['admission_digest'] for r in value['entries']}))
    original.update(accepted_set_cid=ids.cid(admissions),accepted_set_digest=ids.sha256(admissions))
    _aggregation_set(original)
    packets=cbor.encode(sorted({ids.CID_PREFIX+r['packet_digest'] for r in value['entries']}))
    _require_record(value['accepted_set_cid'] == ids.cid(packets)
        and value['accepted_set_digest'] == ids.sha256(packets), 'FAA filtered packet set differs')


FAA_AGGREGATION_SET = _contract('faa-aggregation-set', tuple(
    F('entries', ARRAY, elem=F('entry', MAP, check=faa_aggregation_weight_entry),
      iarray=('participant_id','incarnation','sequence')) if f.name == 'entries' else f
    for f in AGGREGATION_SET.fields if f.name != 'v'), check=_faa_aggregation_set)


def validate_async_source(value, *, run_object, policy, now_ms, previous=None):
    """T5 structural/time/policy gate; authentication and SAME-CAS are additional."""
    from mesh.runtime.async_contrib import sealed_staleness_weight
    ASYNC_SOURCE.validate(value)
    RUN_OBJECTS.validate(run_object)
    POLICY_COPIES.validate(policy)
    _check_scalar('now_ms', UNIX_MS, now_ms)
    _require_record(run_object['v'] == policy['v'] == 2
        and binding_of(value) == binding_of(policy) == binding_of(run_object)
        and policy['run_object_digest'] == ids.sha256(RUN_OBJECTS.encode(run_object))
        and value['policy_cid'] == ids.cid(POLICY_COPIES.encode(policy))
        and value['capability_limits_cid'] == run_object['capability_limits'], 'async sealed policy differs')
    if now_ms >= value['deadline_unix_ms']:
        raise DynError(DynStatus.REFUSED_DEADLINE, 'original async deadline exhausted')
    vector = cbor.decode(value['consumed_vector'])
    _require_record(type(vector) is list, 'async vector')
    for entry in vector:
        _flat_record(entry, (F('stream_id', TSTR), F('seq', UINT)))
    cbor.check_iarray(vector, ('stream_id',))
    if previous is not None:
        ASYNC_SOURCE.validate(previous)
        # Same original packet never gets a new deadline or base/state/stamp.
        for key in previous:
            if value[key] != previous[key]:
                raise DynError(DynStatus.REFUSED_DEADLINE if key == 'deadline_unix_ms'
                               else DynStatus.PAYLOAD_FORK, 'async retry identity changed')
    age = value['head_version'] - value['base_version']
    return sealed_staleness_weight(age, value['base_version'], value['head_version'], run_object['async_policy'])


def validate_terminal_transition(previous, current):
    """Retained terminal attempts are immutable; DONE always releases activity."""
    from mesh.discovery.records import XFERS
    XFERS.validate(previous)
    XFERS.validate(current)
    if previous['v'] != current['v']:
        raise DynError(DynStatus.REFUSED_ATTEMPT, 'transfer record version changed')
    if previous['status'] in ('DONE', 'ABORTED'):
        if previous != current:
            raise DynError(DynStatus.REFUSED_ATTEMPT, 'terminal transfer cannot resume or fork')
        return current
    if (current['term'] != previous['term'] + 1 or any(current[k] != previous[k]
            for k in ('block', 'attempt_id', 'from_pid', 'from_inc', 'to_pid', 'to_inc', 'kind', 'cut_fold_seq'))):
        raise DynError(DynStatus.REFUSED_ATTEMPT, 'transfer successor identity differs')
    if current['status'] in ('DONE', 'ABORTED') and current['attempt_active']:
        raise DynError(DynStatus.REFUSED_ATTEMPT, 'terminal transfer is active')
    return current


def validate_rollout_effect(order, *, run_object, policy, committed_clock, previous_clock,
                            current_digest, target_digest):
    """Effect-time R2 conjunct; caller compares these exact source rows in CAS.

    This does not widen controls.ORDER or enable write_order's upgrade arm.
    """
    RUN_OBJECTS.validate(run_object)
    POLICY_COPIES.validate(policy)
    fields = (F('target_digest', DIGEST), F('boundary_token', UINT),
              F('protocol_version_min', UINT), F('protocol_version_max', UINT))
    _flat_record(order, fields)
    for key, value in (('clock', committed_clock), ('previous clock', previous_clock)):
        _check_scalar(key, UINT, value)
    _require_record(committed_clock >= previous_clock, 'committed clock decreased')
    _require_record(policy['run_object_digest'] == ids.sha256(RUN_OBJECTS.encode(run_object)), 'rollout policy differs')
    _require_record(order['protocol_version_min'] == policy['protocol_version_min']
        and order['protocol_version_max'] == policy['protocol_version_max'], 'rollout protocol interval differs')
    packages = {entry['digest']: entry['valid_from_token'] for entry in policy['packages']}
    _require_record(current_digest in packages and target_digest in packages
        and target_digest == order['target_digest'] and committed_clock >= packages[current_digest]
        and order['boundary_token'] >= packages[target_digest]
        and committed_clock >= order['boundary_token'], 'rollout package/boundary is not effective')


# FIN-SCHEMAEND-1. New records remain separate from every strict v1 descriptor.
def ownership_schema(record, run_object):
    """Select ownership records only after the caller authenticates the RunObject."""
    RUN_OBJECTS.validate(run_object)
    from mesh.discovery.records import XFER, XFER_V2
    from mesh.runtime import promotion_adoption as I
    old = {'xfer': XFER, 'ready': I.READY_RECORD, 'handoff-manifest': I.HANDOFF_MANIFEST}
    if record not in old:
        raise DynError(DynStatus.UNKNOWN_FIELD, 'unknown ownership record')
    if run_object['v'] == 1:
        return old[record]
    if record == 'xfer':
        return XFER_V2
    if record == 'ready':
        def check(r):
            _require_record(('manifest_cid' in r) != ('head_digest' in r)
                and r['rank_count'] == len(r['rank_digests']) == 1
                and r['participant_id'] == r['target_pid'] and 'verifier_binding' not in r,
                'v2 READY requires one complete positional digest and exact target/extent')
        return Schema('ready', I.READY_RECORD.fields, version=2, validator=check)
    def expected(r):
        _flat_record(r, (F('rank_count', UINT, choices=(1,)), F('digests', ARRAY, elem=DIGEST, max_len=1)))
        _require_record(len(r['digests']) == 1, 'v2 manifest needs one full rank digest')
    fields = tuple(F('expected_by_n', ARRAY, elem=F('expected', MAP, check=expected), max_len=1)
                   if f.name == 'expected_by_n' else f for f in I.HANDOFF_MANIFEST.fields)
    if run_object.get('state_paging',{}).get('v') == 4:
        return Schema('handoff-manifest',fields+(F('state_model',BSTR,max_len=64 << 10),),
            version=3,validator=I._manifest_check)
    return Schema('handoff-manifest', fields, version=2, validator=I._manifest_check)


def validate_ownership_record(record, value, *, run_object):
    schema = ownership_schema(record, run_object)
    return schema.decode(value) if type(value) is bytes else schema.validate(value)


SOURCE_FIELDS = (POS_UINT('source_generation'), POS_UINT('source_revision'), F('dependencies', CID))
OPENING_SOURCE = _contract('opening-source', (*context_fields(), F('run_object_cid', CID),
    F('opened_unix_ms', UNIX_MS), F('sealed_blocks', ARRAY, elem=UINT, order='set'),
    F('q', TSTR, max_len=256)), version=2)
OPENING_ASSIGNMENT = _contract('opening-assignment', (*context_fields(), F('run_object_cid', CID),
    F('block', UINT), F('holder_pid', HEX64), POS_UINT('holder_inc'), POS_UINT('own_term'),
    F('head_digest', DIGEST), F('assigned_unix_ms', UNIX_MS), F('q', TSTR, max_len=256)), version=2)
NATIVE_INITIAL_ORIGIN = _contract('native-initial-origin', (*context_fields(),
    F('run_object_cid', CID), F('inventory_cid', CID), F('opened_unix_ms', UNIX_MS),
    F('q', TSTR, max_len=256)), version=1)
NATIVE_OWNER_BOOTSTRAP = _contract('native-owner-bootstrap', (*context_fields(),
    F('run_object_cid', CID), F('source_cid', CID), F('block', UINT),
    F('holder_pid', HEX64), POS_UINT('holder_inc'), F('own_term', UINT, choices=(1,)),
    F('assigned_unix_ms', UNIX_MS), F('q', TSTR, max_len=256)), version=1)
MAX_GEOMETRY_BLOCKS = 4096
NATIVE_INITIAL_PARENT = _contract('native-initial-parent', (*context_fields(),
    F('run_object_cid', CID), F('source_cid', CID), F('checkpoint_cid', CID),
    F('state_digest', DIGEST), F('block', UINT), F('holder_pid', HEX64), POS_UINT('holder_inc'),
    F('term', UINT, choices=(1,)), F('fold_seq', UINT, choices=(0,)), F('assigned_unix_ms', UNIX_MS)),
    version=2, check=lambda r: _require_record(r['block'] < MAX_GEOMETRY_BLOCKS, 'native initial parent block outside placement'))
NATIVE_INITIAL_GROUP = _contract('native-initial-group', (*context_fields(),
    F('run_object_cid', CID), F('inventory_cid', CID), POS_UINT('term'), F('group',UINT),
    F('last_block',UINT), F('heads',ARRAY,max_len=16,iarray=('block',),elem=F('head',MAP,
        check=lambda row:_flat_record(row,(F('block',UINT),F('head_digest',DIGEST)),versioned=False)))),
    version=1,check=lambda row:_require_record(row['group'] < 8 and row['term']==len(row['heads'])
        and 0 < len(row['heads']) <= 16 and row['last_block'] in {h['block'] for h in row['heads']}
        and all(h['block']//16==row['group'] for h in row['heads']), 'native initial group extent differs'))

NATIVE_READY_GROUP = _contract('native-ready-group', (*context_fields(), F('run_object_cid', CID),
    POS_UINT('term'), F('group', UINT), F('entries', ARRAY, max_len=16, iarray=('block',),
        elem=F('entry', MAP, check=lambda e: _flat_record(e, (
            F('block', UINT), F('ready_cid', CID), F('replicas_cid', CID)), versioned=False)))),
    version=1, check=lambda r: _require_record(r['group'] < 8 and r['term'] == len(r['entries'])
        and all(e['block']//16 == r['group'] for e in r['entries']), 'native READY group extent differs'))


# Original input completion is optional here: measured productive work is an
# independently signed source. Completion never establishes norm or mask credit.
PRODUCTIVE_WORK_EVIDENCE_V2 = _contract('productive-work-evidence', tuple(
    F('completion_cid', CID, required=False) if f.name == 'completion_cid' else f
    for f in PRODUCTIVE_WORK_EVIDENCE.fields if f.name != 'v') + (
    F('work_id', DIGEST), F('producer_pubkey', BSTR, length=32), POS_UINT('capture_seq'),
    F('measurement_cid', CID), F('source_head_cid', CID), F('source_vector_cid', CID),
    F('dependency_vector_cid', CID), F('original_deadline_unix_ms', UNIX_MS)), version=2,
    check=lambda r: (_require_record(ids.participant_id(r['producer_pubkey']) == r['participant_id'],
        'productive work producer identity'), PRODUCTIVE_WORK_EVIDENCE.validator(r),
        _require_record(r['payload_cid'] == ids.CID_PREFIX + r['payload_digest']
            and (r['work_class'] == 'training' or r['productive_unmasked_tokens'] == 0),
            'work payload or verification credit differs')))
PRODUCTIVE_WORK_EVIDENCES = VersionedSchemas(PRODUCTIVE_WORK_EVIDENCE, PRODUCTIVE_WORK_EVIDENCE_V2)

# The source import retains both ORIGINAL node envelopes in the same CAS as
# its measured work and cursor. A fresh reader never needs a signer's cache.
NATIVE_FAA_WORK_CERT = _contract('native-faa-work-cert', (*context_fields(),
    F('work_id', DIGEST), F('work', BSTR, max_len=CONTROL_BYTES),
    F('metadata', BSTR, max_len=CONTROL_BYTES)), cap=CONTROL_BYTES)
NATIVE_FAA_WORK_CERT_V2 = _contract('native-faa-work-cert', tuple(
    f for f in NATIVE_FAA_WORK_CERT.fields if f.name != 'v') + (
        F('index', BSTR, max_len=CONTROL_BYTES), F('dependencies', BSTR, max_len=CONTROL_BYTES),
        F('source_cids', ARRAY, elem=F('cid', CID))), version=2)


CPU_FAA_WORK_CERT = _contract('cpu-faa-work-cert', (*context_fields(),
    F('work_id', DIGEST), F('work', BSTR, max_len=CONTROL_BYTES),
    F('metadata', BSTR, max_len=CONTROL_BYTES)), cap=CONTROL_BYTES)

PROVEN_G_WINDOW = _contract('proven-g-window', (*context_fields(), F('participant_id', HEX64),
    POS_UINT('incarnation'), POS_UINT('participant_term'), F('policy_cid', CID),
    F('probation_end_unix_ms', UNIX_MS), F('window_start_unix_ms', UNIX_MS), F('window_end_unix_ms', UNIX_MS),
    POS_UINT('window_sequence'), F('previous_window_cid', CID), F('productive_work_cids', ARRAY, elem=CID, order='set'),
    POS_UINT('productive_unmasked_tokens'), *SOURCE_FIELDS), version=2,
    check=lambda r: _require_record(r['probation_end_unix_ms'] <= r['window_start_unix_ms'] < r['window_end_unix_ms']
        and bool(r['productive_work_cids']), 'post-probation G window extent'))


def validate_g_window_successor(previous, current):
    PROVEN_G_WINDOW.validate(current)
    if previous is None:
        _require_record(current['window_sequence'] == 1 and current['previous_window_cid'] == ids.cid(cbor.encode([])),
                        'first proven window identity')
    else:
        PROVEN_G_WINDOW.validate(previous)
        _require_record(all(previous[k] == current[k] for k in (*binding_of(previous), 'participant_id',
            'incarnation', 'participant_term', 'policy_cid', 'probation_end_unix_ms'))
            and current['window_sequence'] == previous['window_sequence'] + 1
            and current['window_start_unix_ms'] == previous['window_end_unix_ms']
            and current['previous_window_cid'] == ids.cid(PROVEN_G_WINDOW.encode(previous))
            and not set(current['productive_work_cids']) & set(previous['productive_work_cids']),
            'proven window gap, reuse or identity fork')
    return current


DOCUMENT_SOURCE = _contract('document-source', (*context_fields(), F('manifest_cid', CID),
    F('member_table_cid', CID), F('tokenizer_cid', CID), POS_UINT('total_tokens'),
    F('documents', ARRAY, elem=F('document', MAP, check=lambda r: _flat_record(r, (
        F('document_id', TSTR, max_len=256), F('member_cid', CID), F('token_start', UINT), POS_UINT('token_count'))))),
    *SOURCE_FIELDS), version=2)

CPU_CORPUS_TILE = _contract('cpu-corpus-tile', (*context_fields(),
    F('manifest', BSTR, max_len=64 << 10), F('tile_cid', CID), F('payload', BSTR, length=32)), version=2,
    check=lambda r: _require_record(ids.cid(r['payload']) == r['tile_cid'], 'CPU corpus payload CID differs'))


def validate_document_source(value):
    DOCUMENT_SOURCE.validate(value)
    cursor, names = 0, set()
    for row in value['documents']:
        _require_record(bool(row['document_id']) and row['document_id'] not in names and row['token_start'] == cursor,
                        'document source must cover arbitrary contiguous boundaries exactly once')
        cursor += row['token_count']
        names.add(row['document_id'])
    _require_record(cursor == value['total_tokens'], 'document source total differs')
    return value


NATIVE_BENCHMARK_RESULT = _contract('native-benchmark-result', (*QUALIFICATION_FIELDS,
    F('hardware_cid', CID), F('benchmark_cid', CID), F('issuer_certificate_cid', CID),
    F('result', TSTR, choices=('qualified', 'ineligible')), F('owner_eligible', BOOL),
    POS_UINT('measured_tokens'), POS_UINT('elapsed_ns'), POS_UINT('physical_memory_bytes'),
    F('memory_components', MAP, check=lambda r: _flat_record(r, tuple(F(k, UINT) for k in
        ('replica', 'learner', 'owner', 'os', 'workspace', 'staging', 'reserve')))),
    F('not_before_unix_ms', UNIX_MS), F('expiry_unix_ms', UNIX_MS)), version=2,
    check=lambda r: (_qualification(r), _require_record(sum(r['memory_components'].values()) <= r['physical_memory_bytes']
        and (r['result'] == 'qualified' or not r['owner_eligible']), 'native residency/result differs')))

FAA_INITIAL_PARENT = _contract('faa-initial-parent', (*context_fields(), FAA_NAME, POS_UINT('term'),
    F('version', UINT, choices=(0,)), F('seed_cid', CID), F('seed_digest', DIGEST),
    F('run_object_cid', CID), *SOURCE_FIELDS), version=2,
    check=lambda r: _require_record(r['seed_cid'] == ids.CID_PREFIX + r['seed_digest'], 'FAA initial seed identity'))
CPU_FAA_INITIAL_PROPOSAL = _contract('cpu-faa-initial-proposal', (*context_fields(), FAA_NAME,
    F('version', UINT, choices=(0,)), F('parent_cid', CID), F('state_cid', CID), F('accepted_set_cid', CID)),
    check=lambda r: _require_record(r['accepted_set_cid'] == ids.cid(cbor.encode([])), 'CPU FAA seed has no accepted packets'))

CPU_FAA_ROUND_PROPOSAL = _contract('cpu-faa-round-proposal', (*context_fields(), FAA_NAME,
    F('version', UINT, choices=(1,)), F('parent_cid', CID), F('state_cid', CID),
    F('accepted_set_cid', CID), F('aggregation_cid', CID),
    F('requests', ARRAY, elem=F('request', BSTR, max_len=CONTROL_BYTES), max_len=8)))
CPU_FAA_ROUND_REQUEST = _contract('cpu-faa-round-request', (F('kind', TSTR, choices=('cpu-faa-round',)),
    FAA_NAME), version=2)
CPU_FAA_ROUND_IMPORT_REQUEST = _contract('cpu-faa-round-import-request',
    (F('kind', TSTR, choices=('cpu-faa-round-import',)), FAA_NAME, F('metadata', BSTR, max_len=CONTROL_BYTES),
     F('receipts', ARRAY, elem=F('receipt', BSTR, max_len=CONTROL_BYTES), max_len=2)), version=2,
    check=lambda r: _require_record(len(r['receipts']) == 2, 'two physical full FAA candidate copies required'))


# CPU/sim preparation input only; original v2 selectors remain closed.
CPU_FAA_CANDIDATE_QUERY = _contract('cpu-faa-candidate-query',
    (F('kind', TSTR, choices=('cpu-faa-candidate',)), FAA_NAME), version=3)
CPU_FAA_CANDIDATE_PUT = _contract('cpu-faa-candidate-put',
    (F('kind', TSTR, choices=('cpu-faa-candidate',)), F('metadata', BSTR, max_len=CONTROL_BYTES),
     F('payload', BSTR, max_len=BULK_BYTES), POS_UINT('source_revision')), version=3)
CPU_FAA_CANDIDATE_ACK = _contract('cpu-faa-candidate-ack',
    (F('kind', TSTR, choices=('cpu-faa-candidate',)), F('metadata', BSTR, max_len=CONTROL_BYTES),
     POS_UINT('source_revision')), version=3)

# A distinct signed operation owns both physical copy and durability proof.
# The original v3 Put/Ack grammars and retained requests remain unchanged.
CPU_FAA_CANDIDATE_COPY = _contract('cpu-faa-candidate-copy',
    (F('kind', TSTR, choices=('cpu-faa-candidate-copy',)),
     F('metadata', BSTR, max_len=CONTROL_BYTES), F('payload', BSTR, max_len=BULK_BYTES),
     POS_UINT('source_revision')), version=4)

CPU_FAA_WORK_COPY = _contract('cpu-faa-work-copy',
    (F('kind', TSTR, choices=('cpu-faa-work-copy',)), F('work', BSTR, max_len=CONTROL_BYTES),
     F('metadata', BSTR, max_len=CONTROL_BYTES), F('payload', BSTR, max_len=BULK_BYTES)), version=3)


def validate_faa_parent(parent, *, binding, name, version, term):
    """Version zero uses an authenticated seed source, never a made-up version -1."""
    (FAA_INITIAL_PARENT if version == 0 else FAA_RECORD_V2).validate(parent)
    _require_record(binding_of(parent) == binding_of(binding) and parent['name'] == name
        and parent['term'] <= term and (parent['version'] == 0 if version == 0 else parent['version'] + 1 == version),
        'FAA parent identity/version/term differs')
    return parent


ASYNC_INSTALL_SOURCE = _contract('async-install-source', (*context_fields(), F('block', UINT), POS_UINT('term'),
    F('head_cid', CID), F('policy_cid', CID), F('state_digest', DIGEST), F('consumed_vector_cid', CID),
    F('original_deadline_unix_ms', UNIX_MS), F('streams', ARRAY, elem=F('stream', MAP,
        check=lambda r: _flat_record(r, (F('stream_id', TSTR, max_len=200), F('first_sequence', UINT),
            F('last_sequence', UINT), F('packet_cids', ARRAY, elem=CID)))), iarray=('stream_id',)),
    *SOURCE_FIELDS), version=2)


def validate_install_sources(value, *, before, after, packet_sequences, now_ms):
    """Every changed stream is exactly one contiguous authenticated packet prefix."""
    ASYNC_INSTALL_SOURCE.validate(value)
    if now_ms >= value['original_deadline_unix_ms']:
        raise DynError(DynStatus.REFUSED_DEADLINE, 'original install deadline exhausted')
    def vector(raw):
        rows = cbor.decode(raw)
        for row in rows:
            _flat_record(row, (F('stream_id', TSTR), F('seq', UINT)))
        cbor.check_iarray(rows, ('stream_id',))
        return {r['stream_id']: r['seq'] for r in rows}
    old, new = vector(before), vector(after)
    _require_record(value['consumed_vector_cid'] == ids.cid(after) and set(old) <= set(new)
        and all(new[k] >= old[k] for k in old), 'install vector rollback or identity differs')
    changed = {k for k in new if new[k] != old.get(k, 0)}
    _require_record(changed == {r['stream_id'] for r in value['streams']}, 'install source stream cover differs')
    used = set()
    for row in value['streams']:
        stream, first, last = row['stream_id'], row['first_sequence'], row['last_sequence']
        _require_record(first == old.get(stream, 0) + 1 and last == new[stream]
            and len(row['packet_cids']) == last - first + 1, 'install prefix gap or unrelated stream')
        for seq, cid in enumerate(row['packet_cids'], first):
            _require_record(cid not in used and packet_sequences.get(cid) == (stream, seq), 'install packet sequence differs')
            used.add(cid)
    return value


# Framing stays mesh.dyn.v1. V2 CBOR reads opt in independently from RPC v1.
READ_SELECTORS_V2 = dict(READ_SELECTORS, **{
    'issued-range': (F('range_id', HEX32), F('participant_id', HEX64), POS_UINT('incarnation')),
    'terminal-work': (F('work_id', DIGEST),),
    'request-index': (F('participant_id', HEX64), POS_UINT('incarnation')),
    'sharded-clock': (), 'ready': (F('block', UINT), F('attempt_id', HEX32)),
    'receipt': (F('object_kind', TSTR, choices=('manifest', 'ready')), F('block', UINT), F('attempt_id', HEX32)),
    'relay-copy': (F('peer_id', PEER_ID), F('partition', TSTR,
        check=lambda p: _require_record(_PARTITION.fullmatch(p) is not None, 'partition grammar'))),
    'revoke': (F('revoke_id', HEX32),),
    'relay-eligibility': (F('peer_id', PEER_ID),),
})
READ_IDENTITY_FIELDS_V2 = tuple(F('kind', TSTR, choices=tuple(READ_SELECTORS_V2))
    if f.name == 'kind' else f for f in READ_IDENTITY_FIELDS)
READ_REQUEST_V2 = _contract('read-request', READ_IDENTITY_FIELDS_V2, version=2,
    check=lambda r: _flat_record(r['selector'], READ_SELECTORS_V2[r['kind']]))
READ_RESULT_V2 = _contract('read-result', (*READ_IDENTITY_FIELDS_V2, F('record_cid', CID, required=False),
    F('record_bytes', BSTR, required=False, max_len=CONTROL_BYTES), F('proof', MAP, schema=READ_PROOF),
    F('relay_read', BSTR, required=False, max_len=CONTROL_BYTES)), version=2,
    check=lambda r: (READ_REQUEST_V2.validator(r), _read_result_extent(r)))


def _read_result_extent(r):
    _require_record('relay_read' not in r or r['kind'] == 'relay-eligibility',
        'current relay attestation requires its exact v2 eligibility read')
    absent = r['kind'] == 'head-absence'
    _require_record((r['proof']['mode'] == 'absence') == absent
        and ('record_cid' in r) != absent and not (absent and 'record_bytes' in r), 'read result extent differs')
    if 'record_bytes' in r:
        cbor.check(r['record_bytes'])
        _require_record(ids.cid(r['record_bytes']) == r['record_cid'], 'read result CID differs')


READ_REQUESTS = VersionedSchemas(READ_REQUEST, READ_REQUEST_V2)
READ_RESULTS = VersionedSchemas(READ_RESULT, READ_RESULT_V2)

# Request-bound, certified relay statement of an actual current quorum read.
# The source proof still independently authenticates every returned byte. This
# statement is not an effect entitlement and cannot replace a local CAS guard.
RELAY_READ_ATTESTATION = _contract('relay-read-attestation', (*context_fields(),
    F('head_cid', CID), F('request_cid', CID), F('request_auth_digest', DIGEST), F('result_digest', DIGEST),
    F('serving_peer', PEER_ID), F('role_cert_cid', CID), F('peer_id', PEER_ID), POS_UINT('term'),
    F('lease_id', TSTR, max_len=20, check=lambda v: _require_record(v.isascii() and v.isdecimal()
        and str(int(v)) == v and 0 < int(v) < 1 << 63, 'relay read lease')),
    POS_UINT('source_revision'), F('observed_unix_ms', UNIX_MS)), version=2)

# Authenticated paging describes existing CID-addressed bytes; no raw offsets
# select a mutable file. Both request identity and the original expiry are signed.
BLOB_PAGE = _contract('blob-page', (*context_fields(), F('head_cid', CID), F('object_cid', CID),
    F('object_digest', DIGEST), F('byte_length', UINT), POS_UINT('page_bytes'),
    F('page_cids', ARRAY, elem=CID), F('original_deadline_unix_ms', UNIX_MS)), version=2,
    check=lambda r: _require_record(r['object_cid'] == ids.CID_PREFIX + r['object_digest']
        and r['page_bytes'] <= BULK_BYTES and 0 < r['byte_length'] <= 4 << 20
        and len(r['page_cids']) == (r['byte_length'] + r['page_bytes'] - 1) // r['page_bytes'], 'page extent/cap differs'))


# This is an immutable model representation inside an E frame. Its authority
# remains the original signed frame and two-copy fold receipts, never a page.
BLOCK_STATE_PAGES_V2 = _contract('paged-block-state', (*context_fields(),
    F('kind', TSTR, choices=('paged-block-state',)), F('block', UINT), POS_UINT('term'), POS_UINT('fold_seq'),
    F('state_cid', CID), F('state_digest', DIGEST), POS_UINT('byte_length'),
    F('page_cids', ARRAY, elem=CID, max_len=64)), version=2,
    check=lambda r: _require_record(r['state_cid'] == ids.CID_PREFIX + r['state_digest']
        and r['byte_length'] <= CPU_STATE_PAGING['max_state_bytes']
        and len(r['page_cids']) == (r['byte_length'] + CPU_STATE_PAGING['page_bytes'] - 1) // CPU_STATE_PAGING['page_bytes']
        and len(set(r['page_cids'])) == len(r['page_cids']), 'full state page extent differs'))
BLOCK_STATE_PAGE_V2 = _contract('block-state-page', (*context_fields(),
    F('block', UINT), POS_UINT('term'), POS_UINT('fold_seq'), F('state_cid', CID), F('index', UINT),
    F('data', BSTR, max_len=512 << 10)), version=2,
    check=lambda r: _require_record(r['index'] < CPU_STATE_PAGING['max_pages'] and bool(r['data']),
                                    'full state page index/extent differs'), cap=BULK_BYTES)

# A chunk's enclosing state is authenticated by the complete descriptor/hash,
# rather than repeated as a self-declared field in EVERY chunk. Identical bytes
# at the same run/block/epoch/index can therefore be shared between captures.
# This preserves all original v2 validation and full-state reconstruction.
BLOCK_STATE_PAGES_V3 = _contract('paged-block-state',tuple(f for f in BLOCK_STATE_PAGES_V2.fields if f.name != 'v'),
    version=3,check=BLOCK_STATE_PAGES_V2.validator)
BLOCK_STATE_PAGE_V3 = _contract('block-state-page',tuple(f for f in BLOCK_STATE_PAGE_V2.fields
    if f.name not in ('v','state_cid')),version=3,check=BLOCK_STATE_PAGE_V2.validator,cap=BULK_BYTES)
BLOCK_STATE_PAGES_V4 = _contract('paged-block-state',tuple(f for f in BLOCK_STATE_PAGES_V3.fields if f.name != 'v'),
    version=4,check=lambda r: _require_record(r['state_cid'] == ids.CID_PREFIX + r['state_digest']
        and r['byte_length'] <= CPU_BULK_STATE_PAGING['max_state_bytes']
        and len(r['page_cids']) == (r['byte_length'] + CPU_BULK_STATE_PAGING['page_bytes'] - 1)
            // CPU_BULK_STATE_PAGING['page_bytes']
        and len(set(r['page_cids'])) == len(r['page_cids']), 'full state page extent differs'))
BLOCK_STATE_PAGE_V4 = _contract('block-state-page',tuple(
    F('data',BSTR,max_len=CPU_BULK_STATE_PAGING['page_bytes']) if f.name=='data' else f
    for f in BLOCK_STATE_PAGE_V3.fields if f.name!='v'),version=4,
    check=BLOCK_STATE_PAGE_V2.validator,cap=BULK_BYTES)
BLOCK_STATE_PAGES_V5 = _contract('paged-block-state', (*context_fields(),
    F('kind', TSTR, choices=('paged-block-state',)), F('block', UINT), POS_UINT('term'), POS_UINT('fold_seq'),
    F('state_cid', CID), F('state_digest', DIGEST), POS_UINT('byte_length'),
    F('policy_cid', CID), F('page_cids', ARRAY, elem=CID, max_len=64),
    F('component_digests', ARRAY, elem=DIGEST, max_len=12),
    F('rank_digests', ARRAY, elem=DIGEST, max_len=1)), version=5,
    check=lambda r:_require_record(r['block'] < MAX_GEOMETRY_BLOCKS and 0 < r['byte_length'] <= 32 << 30 and
        r['state_cid'] == ids.CID_PREFIX+r['state_digest'] and len(r['component_digests']) == 12 and
        len(r['rank_digests']) == 1 and len(r['page_cids']) ==
        (r['byte_length']+(512 << 10)*1024-1)//((512 << 10)*1024) and
        len(set(r['page_cids'])) == len(r['page_cids']),'native state descriptor extent differs'))
BLOCK_STATE_PAGE_V5 = _contract('block-state-page', (*context_fields(),
    F('block', UINT), POS_UINT('term'), POS_UINT('fold_seq'), F('state_cid', CID), F('index', UINT),
    F('kind',TSTR,choices=('data','index')), F('data',BSTR,max_len=512 << 10,required=False),
    F('data_cids',ARRAY,elem=CID,max_len=1024,required=False)),version=5,
    check=lambda r:_require_record(r['block'] < MAX_GEOMETRY_BLOCKS and
        ((r['kind'] == 'data' and r['index'] < 65536 and bool(r.get('data')) and 'data_cids' not in r) or
         (r['kind'] == 'index' and r['index'] < 64 and bool(r.get('data_cids')) and 'data' not in r and
          len(set(r['data_cids'])) == len(r['data_cids']))),'native state page extent differs'),cap=BULK_BYTES)
BLOCK_STATE_PAGES = VersionedSchemas(BLOCK_STATE_PAGES_V2,BLOCK_STATE_PAGES_V3,BLOCK_STATE_PAGES_V4,BLOCK_STATE_PAGES_V5)


class _BulkPageSchemas(VersionedSchemas):
    def decode(self,raw):
        try:return self.validate(cbor.decode(raw,max_size=BULK_BYTES))
        except cbor.CanonicalError as exc:
            raise DynError(DynStatus.REFUSED_LIMIT if exc.status == 'SIZE_LIMIT' else exc.status,str(exc)) from None


BLOCK_STATE_PAGE = _BulkPageSchemas(BLOCK_STATE_PAGE_V2,BLOCK_STATE_PAGE_V3,BLOCK_STATE_PAGE_V4,BLOCK_STATE_PAGE_V5)

# Local qualification evidence only. This never substitutes for E/READY/I or
# an install authorization; the producer has already checked the actual rank
# readback and the complete original committed source under its live budget.
CPU_TRAINED_INSTALL = _contract('cpu-trained-install', (*context_fields(),
    F('participant_id',HEX64),POS_UINT('incarnation'),F('run_object_cid',CID),
    F('source_head_cid',CID),F('head_digest',DIGEST),F('state_cid',CID),F('state_digest',DIGEST),
    F('rank_digests',ARRAY,elem=DIGEST,max_len=1),POS_UINT('steps'),F('observed_unix_ms',UNIX_MS)),
    check=lambda r: _require_record(r['state_cid']==ids.CID_PREFIX+r['state_digest']
        and len(r['rank_digests'])==1 and r['steps']==(3 if r['v'] == 1 else 4), 'exact CPU trained install evidence differs'))

# Passive local qualification evidence, after the original canonical FAA
# exact Get and complete physical rank readback. This grants no permission.
CPU_FAA_INSTALL = _contract('cpu-faa-install', (*context_fields(),
    F('participant_id',HEX64),POS_UINT('incarnation'),F('run_object_cid',CID),
    F('source_head_cid',CID),F('name',TSTR,choices=('indexer','router')),
    F('version',UINT),F('record_digest',DIGEST),F('metadata_cid',CID),
    F('state_cid',CID),F('state_digest',DIGEST),F('observed_unix_ms',UNIX_MS)),
    check=lambda r: _require_record(r['version']==1
        and r['state_cid']==ids.CID_PREFIX+r['state_digest'], 'exact CPU FAA install evidence differs'))


def read_blob_pages(descriptor, fetch, *, now_ms, cancel):
    BLOB_PAGE.validate(descriptor)
    import time
    # Convert the signed expiry to a monotonic budget once. Cancellation is
    # checked between every bounded fetch; the transport receives the budget.
    deadline = time.monotonic() + max(0, descriptor['original_deadline_unix_ms'] - now_ms) / 1000
    chunks = []
    for index, cid in enumerate(descriptor['page_cids']):
        if cancel.is_set():
            raise DynError(DynStatus.RETRY_UNAVAILABLE, 'paged read cancelled')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DynError(DynStatus.REFUSED_DEADLINE, 'original page deadline exhausted')
        raw = fetch(cid, timeout_s=remaining, cancel=cancel)
        expected = min(descriptor['page_bytes'], descriptor['byte_length'] - index * descriptor['page_bytes'])
        if type(raw) is not bytes or len(raw) != expected or ids.cid(raw) != cid:
            raise DynError(DynStatus.REFUSED_DIGEST, 'page unavailable or differs from authenticated descriptor')
        chunks.append(raw)
    if cancel.is_set() or time.monotonic() >= deadline:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, 'paged read cancelled or exhausted')
    raw = b''.join(chunks)
    _require_record(ids.cid(raw) == descriptor['object_cid'], 'paged object CID differs')
    return raw

READINESS_PROOF = _contract('readiness-proof', (*context_fields(), F('sealed_block_set_digest', DIGEST),
    F('source_vector_digest', DIGEST), F('entries', ARRAY, elem=F('entry', MAP,
        check=lambda r: _flat_record(r, (F('block', UINT), F('holder_pid', HEX64),
            POS_UINT('holder_inc'), POS_UINT('own_term'), F('ready_cid', CID)))), iarray=('block',))))


def validate_opening_assignment(source, assignment, *, run_object, run_object_env, receipt):
    """Validate the original immutable origin; the writer compares these rows in CAS."""
    from .txn import payload_hash, q_key
    OPENING_SOURCE.validate(source)
    OPENING_ASSIGNMENT.validate(assignment)
    OPERATION_RECEIPT.validate(receipt)
    RUN_OBJECTS.validate(run_object)
    _require_record(run_object['v'] == 2 and source['sealed_blocks'] == list(range(run_object['geometry']['B']))
        and all(binding_of(r) == binding_of(run_object) for r in (source, assignment, receipt))
        and source['run_object_cid'] == assignment['run_object_cid'] == ids.cid(run_object_env)
        and assignment['own_term'] == 1 and assignment['block'] in source['sealed_blocks']
        and assignment['assigned_unix_ms'] == source['opened_unix_ms'], 'opening origin/geometry differs')
    _require_record(source['q'] == q_key('opening-source', source['run_object_cid'].hex()),
                    'opening source original q differs')
    semantic = {k: v for k, v in assignment.items() if k not in ('v', 'q')}
    _require_record(assignment['q'] == receipt['q'] == q_key('genesis-assignment', assignment['block'], 1)
        and receipt['result'] == 'OK' and receipt['payload_hash'] == payload_hash(semantic)
        and {rest('assignment', assignment['block'], 1), rest('own', assignment['block']),
             rest('head', assignment['block'])} <= set(receipt['affected_keys']), 'opening original assignment receipt differs')
    return assignment


TRUNK_PARENT_V2 = _contract('trunk-parent', (*context_fields(), POS_UINT('term'), F('frag', UINT),
    F('version', UINT), F('model_cid', CID), F('model_digest', DIGEST), F('outcome_cid', CID),
    F('outcome_digest', DIGEST), F('state_cid', CID), F('state_digest', DIGEST),
    F('rank_digests', ARRAY, elem=DIGEST, max_len=1), F('policy_cid', CID),
    F('state_pages_cid', CID, required=False), *SOURCE_FIELDS), version=2,
    check=lambda r: _require_record(len(r['rank_digests']) == 1
        and all(r[k+'_cid'] == ids.CID_PREFIX + r[k+'_digest'] for k in ('model', 'outcome', 'state')),
        'full trunk parent identity differs'))
NATIVE_TRUNK_SEED = _contract('native-trunk-seed', (*context_fields(), POS_UINT('term'), F('frag', UINT),
    F('version', UINT), F('run_object_cid', CID), F('origin_pid', TSTR), POS_UINT('origin_inc'),
    F('export_cid', CID), F('model_cid', CID), F('state_pages_cid', CID), F('state_cid', CID),
    F('rank_digests', ARRAY, elem=DIGEST, max_len=1), F('copies', BSTR, max_len=CONTROL_BYTES),
    F('genesis_cid', CID), F('genesis', BSTR, max_len=CONTROL_BYTES), F('q', TSTR), *SOURCE_FIELDS), version=2,
    check=lambda r: _require_record((r['term'], r['version']) == (1, 0) and len(r['rank_digests']) == 1
        and ids.is_hex64(r['origin_pid']) and ids.cid(r['genesis']) == r['genesis_cid'],
        'native initial trunk identity differs'))
CPU_TRUNK_SEED_V2 = _contract('cpu-trunk-seed', (*context_fields(), POS_UINT('term'),
    F('frag', UINT), F('version', UINT), F('run_object_cid', CID), F('state_cid', CID),
    F('state_digest', DIGEST), F('state_pages_cid', CID), F('e_head_cid', CID), F('e_head', BSTR),
    F('state_pages', BSTR, max_len=CONTROL_BYTES), F('inline_dependencies', BSTR, max_len=CONTROL_BYTES),
    F('e_receipts_cid', CID), F('q', TSTR), *SOURCE_FIELDS), version=2,
    check=lambda r: _require_record((r['term'], r['frag'], r['version']) == (1, 0, 0)
        and r['state_cid'] == ids.CID_PREFIX + r['state_digest'] and ids.cid(r['e_head']) == r['e_head_cid']
        and ids.cid(r['state_pages']) == r['state_pages_cid'] and ids.cid(r['inline_dependencies']) == r['dependencies']
        and len(r['e_head']) <= CONTROL_BYTES, 'CPU initial F identity differs'))
TRUNK_FREEZE_V2 = _contract('trunk-freeze', (*context_fields(), POS_UINT('term'), F('frag', UINT),
    POS_UINT('version'), F('parent_cid', CID), F('base_version', UINT), F('base_digest', DIGEST),
    POS_UINT('home_epoch'), POS_UINT('election_generation'), F('deadline_unix_ms', UNIX_MS),
    F('weight_mode', TSTR, choices=('equal-node', 'tokens', 'reputation')), F('policy_cid', CID),
    POS_UINT('quorum_f_num'), POS_UINT('quorum_f_den'), POS_UINT('w_min'),
    F('contributors', ARRAY, elem=F('contributor', MAP, check=lambda r: _flat_record(r, (
        F('participant_id', HEX64), POS_UINT('incarnation'), POS_UINT('promised_tokens'),
        F('probation', ARRAY), F('reputation', ARRAY), F('weight', UINT)))),
        iarray=('participant_id', 'incarnation')), F('source_population_cid', CID), *SOURCE_FIELDS), version=2)


def trunk_freeze_quorum(value, *, accepted_identities):
    """Exact Fraction quorum on frozen weights. Productive accounting is separate."""
    from fractions import Fraction
    TRUNK_FREEZE_V2.validate(value)
    _require_record(value['version'] == value['base_version'] + 1
        and 0 < value['quorum_f_num'] <= value['quorum_f_den'], 'trunk freeze predecessor/quorum differs')
    weights = {}
    for row in value['contributors']:
        factors = rational_factor(row['probation']) * rational_factor(row['reputation'])
        weight = Fraction(1) if value['weight_mode'] == 'equal-node' else row['promised_tokens'] * factors
        _require_record(row['weight'] == weight.numerator // weight.denominator,
                        'frozen terminal contributor weight differs')
        weights[row['participant_id'], row['incarnation']] = Fraction(row['weight'])
    accepted = set(accepted_identities)
    _require_record(accepted <= weights.keys() and sum(weights.values()) > 0, 'trunk contributor set differs')
    actual = sum((weights[k] for k in accepted), Fraction(0))
    required = max(Fraction(value['w_min']), sum(weights.values()) * Fraction(value['quorum_f_num'], value['quorum_f_den']))
    return actual >= required


PACKAGE_AMENDMENT = _contract('package-amendment', (*context_fields(), F('run_object_cid', CID),
    F('previous_policy_cid', CID), POS_UINT('sequence'), F('valid_from_token', UINT),
    F('protocol_version_min', UINT), F('protocol_version_max', UINT), F('packages', ARRAY,
        elem=F('package', MAP, check=lambda r: _flat_record(r, (F('digest', DIGEST), F('valid_from_token', UINT)))),
        iarray=('digest',)), F('packages_revoked', ARRAY, elem=DIGEST, order='set'),
    F('health_policy_cid', CID), *SOURCE_FIELDS), version=2)


def verify_package_amendment(raw, *, control_service_pubkey, run_object_env, previous_policy, committed_clock):
    """Caller pins the certified RunObject signer and prior policy in the effect CAS."""
    from mesh.wire import envelope
    run = RUN_OBJECTS.decode(envelope.verify('run-object', run_object_env, control_service_pubkey).body_bytes)
    POLICY_COPY_V2.validate(previous_policy)
    body = PACKAGE_AMENDMENT.decode(envelope.verify('package-amendment', raw, control_service_pubkey).body_bytes)
    _require_record(run['v'] == 2 and binding_of(body) == binding_of(run) == binding_of(previous_policy)
        and body['run_object_cid'] == ids.cid(run_object_env) == previous_policy['run_object_cid']
        and body['previous_policy_cid'] == ids.cid(POLICY_COPY_V2.encode(previous_policy))
        and body['sequence'] == previous_policy['policy_seq'] + 1
        and body['valid_from_token'] >= committed_clock
        and body['protocol_version_min'] == run['protocol_version_min']
        and body['protocol_version_max'] == run['protocol_version_max'], 'signed package amendment context/floor differs')
    old = {r['digest']: r['valid_from_token'] for r in previous_policy['packages']}
    new = {r['digest']: r['valid_from_token'] for r in body['packages']}
    revoked = set(body['packages_revoked'])
    _require_record(bool(new) and old.keys() <= new.keys() | revoked
        and all(new[k] == v for k, v in old.items() if k in new)
        and all(new[k] >= body['valid_from_token'] for k in new.keys() - old.keys())
        and set(previous_policy['packages_revoked']) <= revoked <= old.keys() | set(previous_policy['packages_revoked'])
        and not new.keys() & revoked,
        'package retirement, revocation or boundary rollback')
    return body


def load_ownership_manifest(raw, pubkey, *, run_object, binding, geometry, block, term,
                            cut_fold_seq, consumed_vector_cid, read_blob):
    """Authenticate and read back every existing I component without changing its bytes."""
    from mesh.wire import envelope
    from mesh.runtime.promotion_adoption import BlockInstallState
    body = ownership_schema('handoff-manifest', run_object).validate(envelope.verify('handoff-manifest', raw, pubkey).body)
    expected = dict(binding_of(binding), block=block, term=term, cut_fold_seq=cut_fold_seq,
                    consumed_vector_cid=consumed_vector_cid)
    _require_record(all(body.get(k) == v for k, v in expected.items())
        and geometry.rank_count == run_object['rank_count'], 'manifest cut/geometry differs')
    if body['v'] == 3:
        from mesh.runtime.fleet_native_manifest import load
        state,_ = load(body,read_blob,run_object=run_object,geometry=geometry)
        state.check_consumed_vector(consumed_vector_cid)
        return body,state
    components = []
    for entry in body['components']:
        value = read_blob(entry['cid'])
        if type(value) is not bytes or ids.cid(value) != entry['cid'] or len(value) != entry['byte_len']:
            raise DynError(DynStatus.REFUSED_DIGEST, 'manifest component unavailable or corrupt')
        components.append(value)
    state = BlockInstallState(geometry, block, tuple(components))
    state.check_consumed_vector(consumed_vector_cid)
    _require_record(body['expected_by_n'] == [dict(rank_count=geometry.rank_count, digests=list(state.rank_digests()))],
                    'manifest positional full-state digests differ')
    return body, state

CPU_MODEL_SHAPE = Schema('model-shape', (F('v', UINT),
    F('shape_id', TSTR, choices=('fin-cpu-tiny-v1',)), F('vocab', UINT, choices=(201216,)),
    F('hidden', UINT, choices=(2, 8)), F('sequence_length', UINT, choices=(8,))))

CPU_THREE_STEP_RECIPE = _contract('cpu-three-step-recipe', (*context_fields(), F('shape_cid', CID),
    F('base_recipe_cid', CID), F('execution_profile', TSTR, choices=('cpu', 'sim')),
    F('optimizer_cid', CID), F('codec_cid', CID), F('sync_cid', CID), F('initial_state_cid', CID),
    F('steps', UINT, choices=(3,)), F('sequence_length', UINT), F('seed', UINT)), version=2,
    check=lambda r: _require_record(r['sequence_length'] > 0, 'CPU recipe sequence seal'))

CPU_SAFE_POINT_RECIPE = _contract('cpu-three-step-recipe', (
    *(field for field in CPU_THREE_STEP_RECIPE.fields[1:] if field.name != 'steps'),
    F('steps', UINT, choices=(4,)), F('lifetime_input_tokens', UINT, choices=(32,))),
    version=3, check=lambda r: _require_record(r['sequence_length'] == 8, 'CPU safe-point sequence seal'))
CPU_RECIPES = VersionedSchemas(CPU_THREE_STEP_RECIPE, CPU_SAFE_POINT_RECIPE)

# Test execution evidence is a distinct domain. It cannot be used as native
# class evidence or set either hardware owner-eligibility flag.
CPU_EXECUTION_MEASUREMENT = _contract('cpu-execution-measurement', (*context_fields(),
    F('participant_id', HEX64), F('incarnation', UINT, choices=(1,)),
    F('capacity_class', TSTR, choices=PRODUCTION_CLASSES), F('package_digest', DIGEST),
    F('execution_profile', TSTR, choices=('cpu', 'sim')), F('shape_cid', CID), F('recipe_cid', CID),
    F('input_tokens', UINT, choices=(8,)), F('productive_tokens', UINT, choices=(7,)),
    F('optimizer_steps', UINT, choices=(1,)), F('elapsed_ns', UINT, check=_positive),
    F('before_digest', DIGEST), F('after_digest', DIGEST),
    F('hardware_owner_eligible', BOOL, choices=(False,)),
    F('not_before_unix_ms', UNIX_MS), F('expiry_unix_ms', UNIX_MS)), version=2,
    check=lambda r: _require_record(r['before_digest'] != r['after_digest']
        and 0 < r['expiry_unix_ms'] - r['not_before_unix_ms'] <= 600000,
        'CPU test measurement requires changed parameters and bounded lifetime'))

CPU_EXECUTION_BUDGET = _contract('cpu-execution-budget', (*context_fields(),
    F('participant_id', HEX64), F('incarnation', UINT, choices=(1,)),
    F('term', UINT, check=_positive), F('issued_tokens', UINT, check=lambda n:
        _require_record(0 < n <= 24 and n % 8 == 0, 'CPU lifetime input reservation differs')),
    F('measurement_digest', DIGEST)), version=2)

def _later_boundary(schema, field, value):
    """Preserve the original grammar and allocate one exact later record."""
    later = SealedSchema(schema.record,
        tuple(F(field, UINT, choices=(value,)) if f.name == field else f for f in schema.fields),
        version=schema.version + 1, max_size=schema.max_size, validator=schema.validator)
    family = VersionedSchemas(schema, later)
    family.record = schema.record
    return family


CPU_TRAINED_INSTALL = _later_boundary(CPU_TRAINED_INSTALL, 'steps', 4)
CPU_HANDOFF_SAFE_POINT = _later_boundary(CPU_HANDOFF_SAFE_POINT, 'optimizer_steps', 4)
CPU_EXECUTION_BUDGET = _later_boundary(CPU_EXECUTION_BUDGET, 'issued_tokens', 32)


def _cpu_work_report(r):
    _require_record(r['before_digest'] != r['after_digest']
        and r['mask'] == bytes([1]*7+[0]), 'CPU work changed-state/mask differs')


CPU_FAA_STEP = _contract('cpu-faa-step', (F('step',UINT,choices=(1,2,3)),
    F('inputs',BSTR,length=32), F('targets',BSTR,length=32), F('mask',BSTR,length=8),
    F('before_digest',DIGEST), F('after_digest',DIGEST), F('packets',MAP,
        check=lambda m:_require_record(set(m) == {'indexer','router'}
            and all(type(raw) is bytes and 0 < len(raw) <= 2048 for raw in m.values()),
            'CPU auxiliary packet inventory differs'))), cap=3072,
    check=lambda r:_require_record(r['mask'] == bytes([1]*7+[0])
        and r['before_digest'] != r['after_digest'], 'CPU auxiliary changed-state/mask differs'))


CPU_FAA_STEP = _later_boundary(CPU_FAA_STEP, 'step', 4)


def _cpu_work_report_v3(r):
    _cpu_work_report(r)
    step = CPU_FAA_STEP.decode(r['faa_step'])
    _require_record((step['step'],step['before_digest'],step['after_digest'],step['mask']) ==
        (r['capture_seq'],r['before_digest'],r['after_digest'],r['mask']),
        'CPU auxiliary step differs from its original main work')


CPU_WORK_REPORT = _contract('cpu-work-report', (*context_fields(), F('participant_id', HEX64),
    F('incarnation', UINT, choices=(1,)), F('package_digest', DIGEST), F('recipe_cid', CID),
    F('range_id', HEX32), F('part', UINT, choices=(0,)),
    F('capture_seq', UINT, choices=(1, 2, 3)), F('before_digest', DIGEST), F('after_digest', DIGEST),
    F('loss', F64BE),
    F('input_tokens', UINT, choices=(8,)), F('productive_tokens', UINT, choices=(7,)),
    F('mask', BSTR, length=8), F('original_deadline_unix_ms', UNIX_MS)), version=2,
    check=_cpu_work_report)

CPU_WORK_REPORT_V3 = _contract('cpu-work-report', (*CPU_WORK_REPORT.fields[1:],
    F('faa_step',BSTR,max_len=3072)), version=3, cap=4096, check=_cpu_work_report_v3)
CPU_WORK_REPORT_V4 = _later_boundary(CPU_WORK_REPORT_V3, 'capture_seq', 4).schemas[4]
CPU_WORK_REPORTS = VersionedSchemas(CPU_WORK_REPORT, CPU_WORK_REPORT_V3, CPU_WORK_REPORT_V4)


def validate_cpu_work_report(run_object, report):
    """An already authenticated RunObject selects its exact work contract."""
    CPU_WORK_REPORTS.validate(report)
    _cpu_lifecycle_policy(run_object)
    auxiliary = run_object.get('cpu_lifecycle',{}).get('v') == 2
    if (report['v'] in (3, 4)) != auxiliary or report['capture_seq'] * 8 > cpu_lifetime_tokens(run_object):
        raise DynError(DynStatus.REFUSED_POLICY,'CPU work report differs from signed auxiliary recipe')
    return report

CPU_WORK_RESULT = _contract('cpu-work-result', (*context_fields(), F('participant_id', HEX64),
    F('incarnation', UINT, choices=(1,)), F('range_id', HEX32), F('capture_seq', UINT, choices=(1, 2, 3)),
    F('report', BSTR, max_len=4096), F('report_digest', DIGEST), F('grant_bytes', BSTR, max_len=4096),
    F('before_digest', DIGEST), F('after_digest', DIGEST),
    F('loss', F64BE),
    F('input_tokens', UINT, choices=(8,)), F('productive_unmasked_tokens', UINT, choices=(7,))), version=2,
    check=lambda r: _require_record(ids.sha256(r['report']) == r['report_digest'], 'CPU report digest differs'))

CPU_WORK_PROGRESS = _contract('cpu-work-progress', (*context_fields(), F('participant_id', HEX64),
    F('incarnation', UINT, choices=(1,)), F('term', UINT, check=_positive),
    F('capture_seq', UINT, choices=(1, 2, 3)), F('range_id', HEX32), F('state_digest', DIGEST),
    F('input_tokens', UINT), F('productive_unmasked_tokens', UINT)), version=2,
    check=lambda r: _require_record((r['term'], r['input_tokens'], r['productive_unmasked_tokens']) ==
        (r['capture_seq'], 8*r['capture_seq'], 7*r['capture_seq']), 'CPU progress accounting differs'))


CPU_OWNER_BOOTSTRAP = _contract('cpu-owner-bootstrap', (*context_fields(), F('run_object_cid', CID),
    F('block', UINT, choices=(0,)), F('holder_pid', HEX64), F('holder_inc', UINT, choices=(1,)),
    F('own_term', UINT, choices=(1,)), F('assigned_unix_ms', UNIX_MS), F('q', TSTR, max_len=256)), version=2)


# A complete ordered work chain, imported by the existing source-proj service.
# The last grant is a selector, never the credit for all three optimizer steps.
CPU_WORK_BATCH = _contract('cpu-work-batch', (*context_fields(), F('participant_id', HEX64),
    F('incarnation', UINT, choices=(1,)), F('source_generation', UINT, choices=(3,)),
    POS_UINT('source_revision'), F('source_digest', DIGEST), F('dependencies', CID),
    F('source_head_cid', CID), F('bundle_cid', CID), F('snapshot_cid', CID), F('source_vector_cid', CID),
    F('progress_cid', CID), F('range_ids', ARRAY, elem=HEX32, length=3),
    F('work_cids', ARRAY, elem=CID, length=3), F('completion_cids', ARRAY, elem=CID, length=3),
    F('grant_cids', ARRAY, elem=CID, length=3), F('input_tokens', UINT, choices=(24,)),
    F('productive_unmasked_tokens', UINT, choices=(21,))), version=2,
    check=lambda r: _require_record(all(len(set(r[k])) == 3 for k in
        ('range_ids', 'work_cids', 'completion_cids', 'grant_cids')), 'CPU batch repeats original work'))


def _later_work_batch():
    from dataclasses import replace
    fields = []
    for field in CPU_WORK_BATCH.fields[1:]:
        if field.name in ('range_ids', 'work_cids', 'completion_cids', 'grant_cids'):
            field = replace(field, length=4)
        elif field.name in ('source_generation', 'input_tokens', 'productive_unmasked_tokens'):
            count = dict(source_generation=4, input_tokens=32, productive_unmasked_tokens=28)[field.name]
            field = replace(field, choices=(count,))
        fields.append(field)
    return _contract('cpu-work-batch', fields, version=3,
        check=lambda r: _require_record(all(len(set(r[k])) == 4 for k in
            ('range_ids', 'work_cids', 'completion_cids', 'grant_cids')), 'CPU batch repeats original work'))


CPU_WORK_BATCH_V3 = _later_work_batch()
CPU_WORK_BATCH = VersionedSchemas(CPU_WORK_BATCH, CPU_WORK_BATCH_V3)
CPU_WORK_BATCH.record = 'cpu-work-batch'

# A current accepted cut, rather than a missing local row, proves screen-input
# absence. The full signed source closure is retained by the ordinary T58 copy.
CPU_SCREEN_CUT = _contract('cpu-screen-cut', (*context_fields(),
    POS_UINT('source_generation'), POS_UINT('source_revision'), F('source_digest', DIGEST),
    F('dependencies', CID), F('source_head_cid', CID), F('bundle_cid', CID),
    F('snapshot_cid', CID), F('source_vector_cid', CID)), version=2)

CPU_HANDOFF_INPUT = _contract('cpu-handoff-input', (*CPU_SCREEN_CUT.fields[1:],
    F('point', BSTR, max_len=CONTROL_BYTES), F('attempt_id', HEX32)), version=2)


CPU_WORK_OBSERVATION = _contract('cpu-work-observation', (*context_fields(), F('participant_id',HEX64),
    F('incarnation',UINT,choices=(1,)), POS_UINT('participant_term'), F('range_id',HEX32),
    F('capture_seq',UINT,choices=(1,2,3)), F('result_cid',CID), F('member',BSTR,max_len=4096),
    F('admitted_unix_ms',UNIX_MS), F('completed_unix_ms',UNIX_MS)),version=2,
    check=lambda r: _require_record(r['completed_unix_ms'] >= r['admitted_unix_ms'],'CPU completion precedes admission'))

CPU_WORK_RESULT = _later_boundary(CPU_WORK_RESULT, 'capture_seq', 4)
CPU_WORK_PROGRESS = _later_boundary(CPU_WORK_PROGRESS, 'capture_seq', 4)
CPU_WORK_OBSERVATION = _later_boundary(CPU_WORK_OBSERVATION, 'capture_seq', 4)

CPU_TRAINED_CONTRIBUTION = _contract('cpu-trained-contribution', (*context_fields(),F('model',BSTR),
    F('range_ids',ARRAY,elem=HEX32),F('base_head',BSTR),F('numerical_digest',DIGEST),
    F('work_cids',ARRAY,elem=CID),F('completion_cids',ARRAY,elem=CID),F('rng_context',DIGEST),
    F('original_deadline_unix_ms',UNIX_MS)))


def validate_cpu_recipe(value, *, run_object):
    CPU_RECIPES.validate(value)
    RUN_OBJECT_V2.validate(run_object)
    _require_record(value['steps'] * 8 == cpu_lifetime_tokens(run_object),
                    'CPU recipe differs from its signed lifetime budget')
    _require_record(binding_of(value) == binding_of(run_object)
        and value['execution_profile'] == run_object['execution_profile'] in ('cpu', 'sim')
        and value['shape_cid'] == run_object['model']['shape_cid']
        and value['sequence_length'] == run_object['model']['sequence_length'], 'CPU recipe/run seal differs')
    _require_record(ids.cid(CPU_RECIPES.encode(value)) == run_object['model']['recipe_cid'],
                    'CPU recipe CID differs from the signed RunObject')
    return value

ROLLOUT_HEALTH_POLICY = _contract('rollout-health-policy', (*context_fields(),
    F('execution_profile', TSTR, choices=EXECUTION_PROFILES), F('max_inflight', UINT, choices=(1,)),
    F('canary_count', UINT, choices=(1,)), F('health_window_ms', UINT, choices=(120000,)),
    POS_UINT('m_min'), F('reserve', UINT), F('measurement_cid', CID), F('seal_cid', CID)), version=2)
BLOB_PAGE_GET = _contract('blob-page-get', (*context_fields(), F('kind', TSTR, choices=('blob-page',)),
    F('head_cid', CID), F('descriptor_cid', CID), F('page_index', UINT), F('page_cid', CID),
    F('original_deadline_unix_ms', UNIX_MS)), version=2)

ISSUED_RANGE_SOURCE = _contract('issued-range-source', (*context_fields(), F('range_id', HEX32),
    F('participant_id', HEX64), POS_UINT('incarnation'), F('request_sequence', UINT),
    F('original_q', TSTR, max_len=256), F('original_payload_hash', DIGEST),
    F('grant_bytes', BSTR, max_len=CONTROL_BYTES), F('grant_cid', CID), F('receipt_cid', CID),
    *SOURCE_FIELDS), version=2, check=lambda r: _require_record(ids.cid(r['grant_bytes']) == r['grant_cid'],
        'retained issued grant bytes differ'))
TERMINAL_WORK = _contract('terminal-work', (*context_fields(), F('work_id', DIGEST), F('range_id', HEX32),
    F('participant_id', HEX64), POS_UINT('incarnation'), F('issued_range_cid', CID),
    F('terminal_kind', TSTR, choices=('completed', 'abandoned')), F('work_class', TSTR, choices=('training', 'verification')),
    F('input_tokens', UINT), F('productive_unmasked_tokens', UINT),
    F('productive_work_cids', ARRAY, elem=CID, order='set'), F('receipt_cids', ARRAY, elem=CID, order='set'),
    *SOURCE_FIELDS), version=2, check=lambda r: _require_record(
        r['productive_unmasked_tokens'] <= r['input_tokens'] and bool(r['receipt_cids'])
        and (r['productive_unmasked_tokens'] == 0 or r['terminal_kind'] == 'completed'
             and r['work_class'] == 'training' and bool(r['productive_work_cids'])), 'retained terminal work credit differs'))
