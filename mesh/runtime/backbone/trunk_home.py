"""Relay-side trunk HOMES for the syncer lane (track S3).

Design of record: ``ops/a0/SYNCER_ALGORITHM_20260904.md`` (v6) sections 2
(roles), 4.3 (commit order), 6 (retention), 7 (failure / fencing) and 15.1
(homes sharded by fragment); ownership and contracts in
``ops/a0/SYNCER_BUILD_TRACKS_20260904.md``; the FINAL/lease contract of
2026-09-04 (coordinator, after Review review round 1). This module is
TORCH-FREE and runs inside the relay process; the syncer (torch-CPU) and
the learners talk to it through ``trunk_transport.py`` over the ``Trunk*``
RPCs added to ``backbone.proto``.

Home map
--------
``home_of(p, relays) = sorted(relays)[p mod len(relays)]``. The hash is the
identity on non-negative ints: stable across processes, Python versions
and hosts (no ``PYTHONHASHSEED`` dependence, unlike ``hash(str)``), and for
P = 24 fragments over the four production relays exactly six per home.
The relay SET is the canonical sorted backbone list every relay validates
identical at startup (``BackboneServicer.backbones``); changing the set
changes every home, which is why a relay-set change is a run-epoch change.

What the home retains (all bytes under CID in the blob store, written
``durable=True`` BEFORE any row names them; every row a GC root)
-----------------------------------------------------------------------
* envelopes: one row per (node, incarnation, fragment, version) keyed by
  ONE run-global ``seq`` (never reused; a pull page is globally ordered so
  a scalar cursor can never skip a fragment's rows), packets under CID,
  each packet's CSRC header bound to its envelope (fragment, box, version;
  ``MESH_TRUNK_HOME_VERIFY_CSRC=0`` turns the peek off), retained until
  the syncer's ``retain_until``. A box that hydrates mid-version bumps its
  incarnation and can resubmit; "one admitted offer per (member, fragment,
  version)" is admission's rule (S1a keeps the newest incarnation).
* version records: ``(fragment, version)`` rows with the committed flag;
  UPDATE blobs retained for the newest ``KEEP_BLOBS`` (8) versions, rows
  forever; committed records (+ blob) are pushed to every peer relay by a
  background worker (best effort; pull-through is the safety net).
* absolutes: bf16 ``Pub_p(v)`` -- the ``pub`` payload of every checkpoint
  and on-demand ``PutAbsolute`` -- newest ``keep_absolutes`` (2) kept; on a
  sealed fragment the FINAL version's absolute is kept forever; also a
  static-plane file when ``MESH_TRUNK_STATIC_DIR`` is set (nginx).
* checkpoints: replicated to every peer relay on put; the ack counts the
  replicas and retention is gated on it (below); newest 2 kept.
* the term lease per home (``trunk_leases``): an opaque token minted by
  ``TrunkLease`` only.

Commit order on publish (section 4.3, enforced HERE, not trusted)
-------------------------------------------------------------------
  (1) every contributor's envelope + packets present at the home and the
      blob durable under ``record.blob_cid`` (verified by content id);
  (2) the record row fsync'd with ``committed = 0`` (invisible);
  (3) head swap + committed flag (+ sealed for a FINAL record) in ONE
      durable store transaction, as a compare-and-swap on (fragment,
      version - 1, prev_digest, term) AND the exact unexpired lease
      (holder, term, token) read in that same transaction: a lapsed or
      foreign lease is ``lease_lost``; a record cannot mint a term.
A crash between (1) and (3) leaves an orphan blob and/or an uncommitted
row: no reader ever sees them; ``TrunkVersionState`` (reconcile) reports
absent | uncommitted | committed so a syncer with a lost reply knows what
landed, and the syncer's replay republishes the same record and completes.
Idempotent by (fragment, version, record hash).

FINAL (15.4): one NOOP record with reason "final" and ``final = True`` seals
the fragment in the same transaction; afterwards envelopes are refused
``sealed``, no record can commit, and the head/trailer report ``sealed``.

Retention (section 6): ``retain_until`` is honoured only from the lease
holder and never past the newest checkpoint acknowledged by
``MESH_TRUNK_CKPT_MIN_REPLICAS`` peers (default: 1 with peers, 0 solo);
the relay never collects a replay suffix nobody else holds.

Mirrors (every relay that is not the fragment's home) install committed
records pushed by the home or pulled through from it (paginated to the
authoritative head the trailer carries; a rollback or a same-version
digest disagreement rebuilds the mirror's chain from the home), fetch
version blobs / absolutes / checkpoints by CID from the home on a local
miss, and FORWARD every write to the home. Boxes therefore dial any relay
(INV-2), never a peer box, never a home directly. A mirror's answer is
marked ``stale`` when its last sync could not reach the home; it carries
the home's head as last learned (``authoritative_version``) and it NEVER
answers below the highest head it already served for the fragment unless
the home itself rolled it back (``mirror_regressed`` otherwise) -- so a
learner can never be rolled backward by a lagging relay.

Replication (checkpoints, absolutes, committed records) is ASYNCHRONOUS on
relay-side workers: neither the commit path nor a checkpoint ack ever
waits on a peer; ``TrunkCheckpointState`` reports replicas vs. required and
retention is gated on it (section 6 / Review final review #9).

Per-relay egress budget (Review final review #15; 24 fragments, 20-24
boxes, 8.6 MB envelopes / 11 MB blobs per fragment version every ~222 s):
home ingest 37-45 Mb/s; blob fan-out MUST be served from every relay --
``RelayLearnerTransport`` shards blob fetches across its endpoint list by
(node, fragment) and every relay holds every blob within seconds of the
commit (push) -- which makes balanced blob egress 48-57 Mb/s per relay
(190 Mb/s if one relay served all 20 boxes); mirror push ~7 Mb/s;
checkpoint replication ~18 Mb/s averaged. Bandwidth is a target, never a
cap (no relay-side rate limiting: fix payloads instead); the gate is a
simultaneous 24-box traffic + checkpoint + hydrate soak before launch.
"""

from __future__ import annotations

from mesh.control import cache_budget as _cb
from mesh.runtime import threads as _mesh_threads

import collections.abc
import contextlib
import dataclasses
import json
import logging
import os
import queue
import secrets
import threading
import time
import typing
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import grpc

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import csrda_wire
from mesh.runtime.backbone.store import BackboneStore, BlobStore, CorruptBlob
from mesh.runtime.backbone.trunk_state import (
    StaticPlane,
    TrunkStateError,
    trunk_base_url,
)
from mesh.runtime.canonical_root import blake, canonical_json
from mesh.runtime.trunk_home_map import resolve_home_map, home_map_binding, validate_home_map_binding, round_periods

from mesh.runtime import said_hooks as _said_hooks
logger = logging.getLogger(__name__)

__all__ = [
    "UPDATE",
    "NOOP",
    "REASON_FINAL",
    "PACKET_KINDS",
    "PAYLOAD_NAMES",
    "TrunkHomeError",
    "MirrorRegressed",
    "NotHome",
    "home_index",
    "home_of",
    "homes_of",
    "to_plain",
    "from_plain",
    "record_hash_of",
    "check_envelope",
    "check_record",
    "check_checkpoint",
    "TrunkHome",
    "envelope_frames",
    "parse_envelope_stream",
    "publish_frames",
    "parse_publish_stream",
    "absolute_put_frames",
    "parse_absolute_put_stream",
    "checkpoint_frames",
    "checkpoint_frames_from_blobs",
    "parse_checkpoint_stream",
    "stream_checkpoint_to_blobs",
    "absolute_put_frames_from_blob",
    "version_items",
    "parse_version_stream",
    "absolute_frames",
    "parse_absolute_stream",
    "blob_chunks",
    "collect_blob_chunks",
]

UPDATE = "UPDATE"
NOOP = "NOOP"
REASON_FINAL = "final"
PACKET_KINDS = ("fresh", "debt")
PAYLOAD_NAMES = ("pub", "u", "r", "controller", "meta")

DEFAULT_KEEP_BLOBS = 8
DEFAULT_KEEP_ABSOLUTES = 2
DEFAULT_KEEP_CHECKPOINTS = 2
DEFAULT_MIRROR_PULL_MIN_S = 1.0
DEFAULT_LEASE_TTL_S = 300.0
DEFAULT_PULL_MAX_ENVELOPES = 256
DEFAULT_PULL_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_FETCH_MAX_RECORDS = 512
DEFAULT_MAX_SYNC_PAGES = 64
_CHUNK = 4 * 1024 * 1024

ENVELOPE_FIELDS = (
    "run_epoch", "term", "fragment_id", "version", "node_id", "incarnation",
    "offer_id", "c_tokens", "c_steps", "base_digest", "lanes",
)
LANE_FIELDS = ("cls", "g_norm", "e_norm", "fresh_cid", "debt_cid", "fresh_bytes", "debt_bytes")
RECORD_FIELDS = (
    "run_epoch", "term", "fragment_id", "version", "kind", "reason", "digest",
    "prev_digest", "blob_cid", "contributors", "stats", "reduction", "code_version",
    "env_digest",
)
CONTRIBUTOR_FIELDS = (
    "node_id", "incarnation", "offer_id", "c_tokens", "c_steps", "weight", "per_class",
    "disposition",
)
CHECKPOINT_FIELDS = (
    "fragment_id", "version", "term", "pub_cid", "u_cid", "controller_cid", "digest",
    "env_digest",
)
# Optional payload cids (the momentum-lane residual ``r`` was dropped from
# the design on 2026-09-04; a checkpoint that still names it is accepted).
CHECKPOINT_OPTIONAL_CIDS = ("r_cid",)
# The header in which a home sends its signed statement over a checkpoint's
# content (trunk_auth.HOME_CONTENT_AUTH_HEADER). The relay keeps the value
# with the stored row on every leg and hands it back with the checkpoint, so
# the home that reads it verifies who wrote it: a relay is trusted to be
# available, not to say who wrote something. The relay stores it as given.
CHECKPOINT_STATEMENT_HEADER = "x-mesh-trunk-home-content-auth"
CHECKPOINT_STATEMENT_MAX_CHARS = 4096


def checkpoint_statement(auth_md: Sequence[tuple[str, str]] | None) -> str:
    """The home's signed content statement among a put's headers ('' when
    there is none or it is not a plausible statement)."""
    for key, value in (auth_md or ()):
        if str(key).lower() == CHECKPOINT_STATEMENT_HEADER:
            value = str(value or "")
            return value if 0 < len(value) <= CHECKPOINT_STATEMENT_MAX_CHARS else ""
    return ""


def checkpoint_statement_of_header(header: Any) -> str:
    """The stored statement a TrunkGetCheckpoint RESPONSE carries. It rides
    in the header's ``lease_token`` field, which has no other meaning in a
    response (a lease token is only ever sent BY a home, with a put)."""
    value = str(getattr(header, "lease_token", "") or "")
    return value if len(value) <= CHECKPOINT_STATEMENT_MAX_CHARS else ""


class TrunkHomeError(RuntimeError):
    """A malformed request or a home that cannot serve (never a refusal
    with a reason: refusals come back as ack dicts)."""


class MirrorRegressed(TrunkHomeError):
    """A mirror's cached chain is below the highest head it already served
    and the home cannot be reached to confirm a rollback: refused rather
    than served (a learner must never be rolled backward by a lagging
    relay)."""


class SeatNotReady(TrunkHomeError):
    """Trunk seats: this relay holds the fragment's seat but took it over from another relay key and
    has not yet brought the fragment up from the other relays. It answers nothing for the fragment
    until then: a mirror that read an empty home would drop its own copy of the chain."""


class NotHome(TrunkHomeError):
    """A home-only operation reached a relay that is not the fragment's
    home. The servicer forwards to the home instead of failing."""

    def __init__(self, fragment_id: int, home: str) -> None:
        super().__init__(f"fragment {fragment_id} is homed at {home}")
        self.fragment_id = int(fragment_id)
        self.home = str(home)


# --------------------------------------------------------------------------
# home map
# --------------------------------------------------------------------------

def home_index(fragment_id: int, n_relays: int) -> int:
    """``hash(p) mod n`` with ``hash(p) = p`` (identity on non-negative
    ints). Stable everywhere; balanced when n divides P (24 / 4 = 6)."""
    n = int(n_relays)
    f = int(fragment_id)
    if n <= 0:
        raise TrunkHomeError("home map needs at least one relay")
    if f < 0:
        raise TrunkHomeError(f"fragment id {fragment_id} is negative")
    return f % n


def _canonical_relays(relays: Iterable[str]) -> list[str]:
    """Sorted unique relay identities.

    When MESH_BACKBONE_RELAY_IDS is set, endpoint hints become relay ids
    before the sort (A6-01 / B3.2.4). Unset, the identity is the endpoint
    string, exactly as before.
    """
    items = [str(r).strip() for r in relays if str(r).strip()]
    raw_ids = os.environ.get("MESH_BACKBONE_RELAY_IDS", "").strip()
    if raw_ids:
        from mesh.runtime.trunk_home_map import endpoints_to_relay_ids

        try:
            items = endpoints_to_relay_ids(items, raw_ids)
        except ValueError as exc:
            raise TrunkHomeError(str(exc)) from exc
    out = sorted(set(items))
    if not out:
        raise TrunkHomeError("home map needs at least one relay")
    return out


def home_of(fragment_id: int, relays: Iterable[str]) -> str:
    """The home relay (logical endpoint) of ``fragment_id``. ``relays`` is
    the fleet's relay SET; order does not matter (sorted here) and
    duplicates are collapsed, so every caller gets the same answer."""
    canonical = _canonical_relays(relays)
    if os.environ.get("MESH_TRUNK_HOME_MAP", "").strip():
        try:
            return resolve_home_map(canonical)[int(fragment_id)]
        except (ValueError, KeyError) as exc:
            raise TrunkHomeError(str(exc)) from exc
    return canonical[home_index(fragment_id, len(canonical))]


def homes_of(relays: Iterable[str], n_fragments: int) -> dict[str, list[int]]:
    """{relay: [fragment ids it homes]} for ``n_fragments`` fragments."""
    canonical = _canonical_relays(relays)
    out: dict[str, list[int]] = {r: [] for r in canonical}
    for f in range(int(n_fragments)):
        out[home_of(f, canonical)].append(f)
    return out


# --------------------------------------------------------------------------
# codec: dataclasses <-> plain JSON dicts (field-named, canonical)
# --------------------------------------------------------------------------

def to_plain(obj: Any) -> Any:
    """A dataclass (or nested dataclass / tuple / mapping structure) as
    plain JSON-able Python: dicts keyed by field name, lists for tuples.
    A type's own ``to_dict`` (S1a wire.py) is authoritative when present.
    This is the on-relay representation of Envelope / VersionRecord /
    Checkpoint whatever dataclass module the caller uses."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            return to_plain(to_dict())
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, collections.abc.Mapping):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    raise TypeError(f"not JSON-able: {type(obj).__name__}")


def _coerce(hint: Any, value: Any) -> Any:
    if hint is None:
        return value
    if dataclasses.is_dataclass(hint) and isinstance(value, collections.abc.Mapping):
        return from_plain(hint, value)
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (tuple, list, collections.abc.Sequence, Sequence) and isinstance(value, (list, tuple)):
        elem = args[0] if args and args[0] is not Ellipsis else None
        items = [_coerce(elem, v) for v in value]
        return items if origin is list else tuple(items)
    if origin in (dict, collections.abc.Mapping, Mapping) and isinstance(value, collections.abc.Mapping):
        vt = args[1] if len(args) == 2 else None
        return {k: _coerce(vt, v) for k, v in value.items()}
    if origin is typing.Union:
        for arg in args:
            if arg is type(None):
                continue
            try:
                return _coerce(arg, value)
            except (TypeError, ValueError):
                continue
    return value


def from_plain(cls: type, data: Mapping[str, Any]) -> Any:
    """Build dataclass ``cls`` from its plain form: the type's own
    ``from_dict`` when it has one (S1a wire.py), else field-by-field with
    nested dataclasses resolved through the class's type hints. Unknown
    keys are ignored so a newer relay row still loads into an older type."""
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    from_dict = getattr(cls, "from_dict", None)
    if callable(from_dict):
        return from_dict(dict(data))
    try:
        hints = typing.get_type_hints(cls)
    except Exception:  # noqa: BLE001 - unresolvable forward refs: best effort
        hints = {}
    kwargs = {}
    for field in dataclasses.fields(cls):
        if field.name in data:
            kwargs[field.name] = _coerce(hints.get(field.name), data[field.name])
    return cls(**kwargs)


def record_hash_of(record: Mapping[str, Any]) -> str:
    """blake2b-128 of the record's canonical JSON (the id every relay,
    syncer and learner agrees on; == ``VersionRecord.hash``)."""
    return blake(canonical_json(dict(record)))


def _req(d: Mapping, fields: Sequence[str], what: str) -> None:
    missing = [f for f in fields if f not in d]
    if missing:
        raise TrunkHomeError(f"malformed {what}: missing {missing}")


def _as_int(value, what: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
        raise TrunkHomeError(f"malformed {what}: not an integer")
    out = int(value)
    if minimum is not None and out < minimum:
        raise TrunkHomeError(f"malformed {what}: {out} < {minimum}")
    return out


def check_envelope(env: Any) -> dict:
    """Validate + normalize an Envelope (dataclass or plain dict). Returns
    the plain dict. Raises TrunkHomeError('malformed ...')."""
    d = to_plain(env)
    if not isinstance(d, dict):
        raise TrunkHomeError("malformed envelope: not a mapping")
    validate_home_map_binding(d)
    _req(d, ENVELOPE_FIELDS, "envelope")
    for key in ("run_epoch", "term", "fragment_id", "version", "node_id", "incarnation"):
        d[key] = _as_int(d[key], f"envelope.{key}", minimum=0)
    for key, minimum in (("fragment_generation", 0), ("density_epoch", -1)):
        if key in d:
            d[key] = _as_int(d[key], f"envelope.{key}", minimum=minimum)
    d["c_tokens"] = _as_int(d["c_tokens"], "envelope.c_tokens", minimum=0)
    d["c_steps"] = _as_int(d["c_steps"], "envelope.c_steps", minimum=0)
    if not isinstance(d["offer_id"], str) or not d["offer_id"]:
        raise TrunkHomeError("malformed envelope: empty offer_id")
    if not isinstance(d["base_digest"], str):
        raise TrunkHomeError("malformed envelope: base_digest")
    if not isinstance(d["lanes"], list) or not d["lanes"]:
        raise TrunkHomeError("malformed envelope: lanes")
    seen = set()
    for lane in d["lanes"]:
        if not isinstance(lane, dict):
            raise TrunkHomeError("malformed envelope: lane")
        _req(lane, LANE_FIELDS, "lane")
        if not isinstance(lane["cls"], str) or not lane["cls"] or lane["cls"] in seen:
            raise TrunkHomeError("malformed envelope: lane cls")
        seen.add(lane["cls"])
    if [lane["cls"] for lane in d["lanes"]] != sorted(seen):
        raise TrunkHomeError("malformed envelope: lanes must be sorted by class")
    for lane in d["lanes"]:
        if not isinstance(lane["fresh_cid"], str) or not lane["fresh_cid"]:
            raise TrunkHomeError("malformed envelope: lane fresh_cid")
        if not isinstance(lane["debt_cid"], str):
            raise TrunkHomeError("malformed envelope: lane debt_cid")
        lane["fresh_bytes"] = _as_int(lane["fresh_bytes"], "lane.fresh_bytes", minimum=0)
        lane["debt_bytes"] = _as_int(lane["debt_bytes"], "lane.debt_bytes", minimum=0)
    return d


def check_record(record: Any) -> dict:
    """Validate + normalize a VersionRecord (dataclass or plain dict).
    ``final`` (optional, default False) marks the FINAL NOOP that seals
    the fragment."""
    d = to_plain(record)
    if not isinstance(d, dict):
        raise TrunkHomeError("malformed record: not a mapping")
    validate_home_map_binding(d)
    _req(d, RECORD_FIELDS, "record")
    for key in ("run_epoch", "term", "fragment_id"):
        d[key] = _as_int(d[key], f"record.{key}", minimum=0)
    d["version"] = _as_int(d["version"], "record.version", minimum=1)
    if d["kind"] not in (UPDATE, NOOP):
        raise TrunkHomeError(f"malformed record: kind {d['kind']!r}")
    for key in ("reason", "digest", "prev_digest", "blob_cid", "reduction", "code_version",
                "env_digest"):
        if not isinstance(d[key], str):
            raise TrunkHomeError(f"malformed record: {key}")
    if not d["digest"]:
        raise TrunkHomeError("malformed record: empty digest")
    if d["kind"] == UPDATE and not d["blob_cid"]:
        raise TrunkHomeError("malformed record: UPDATE without blob_cid")
    if d["kind"] == NOOP and (d["blob_cid"] or d["digest"] != d["prev_digest"]):
        raise TrunkHomeError("malformed record: NOOP carries a blob or changes the digest")
    final = d.get("final", False)
    if not isinstance(final, bool):
        raise TrunkHomeError("malformed record: final is not a bool")
    if final and (d["kind"] != NOOP or d["reason"] != REASON_FINAL):
        raise TrunkHomeError("malformed record: a FINAL record is a NOOP with reason 'final'")
    if d["kind"] == NOOP and d["reason"] == REASON_FINAL and not final:
        d["final"] = True          # reason "final" IS the seal; the flag follows
    elif "final" in d:
        d["final"] = final
    if not isinstance(d["contributors"], list) or not isinstance(d["stats"], dict):
        raise TrunkHomeError("malformed record: contributors/stats")
    offers = set()
    for c in d["contributors"]:
        if not isinstance(c, dict):
            raise TrunkHomeError("malformed record: contributor")
        _req(c, CONTRIBUTOR_FIELDS, "contributor")
        c["node_id"] = _as_int(c["node_id"], "contributor.node_id", minimum=0)
        c["incarnation"] = _as_int(c["incarnation"], "contributor.incarnation", minimum=0)
        if not isinstance(c["offer_id"], str) or not c["offer_id"] or c["offer_id"] in offers:
            raise TrunkHomeError("malformed record: contributor offer_id")
        offers.add(c["offer_id"])
        if not isinstance(c["disposition"], str):
            raise TrunkHomeError("malformed record: disposition")
    # canonical order (section 4.1 / wire.py): sorted (node_id, incarnation,
    # offer_id). Verified, never re-imposed: the record's canonical JSON --
    # and so its hash -- must be the same bytes on the syncer, the relay
    # and every learner.
    keys = [(c["node_id"], c["incarnation"], c["offer_id"]) for c in d["contributors"]]
    if keys != sorted(keys):
        raise TrunkHomeError("malformed record: contributors are not in canonical order")
    return d


def check_checkpoint(ckpt: Any) -> dict:
    d = to_plain(ckpt)
    if not isinstance(d, dict):
        raise TrunkHomeError("malformed checkpoint: not a mapping")
    validate_home_map_binding(d)
    _req(d, CHECKPOINT_FIELDS, "checkpoint")
    d["fragment_id"] = _as_int(d["fragment_id"], "checkpoint.fragment_id", minimum=0)
    d["version"] = _as_int(d["version"], "checkpoint.version", minimum=0)
    d["term"] = _as_int(d["term"], "checkpoint.term", minimum=0)
    for key in CHECKPOINT_OPTIONAL_CIDS:
        d.setdefault(key, "")
    d.setdefault("meta_cid", "")
    for key in ("pub_cid", "u_cid", "r_cid", "controller_cid", "meta_cid", "digest", "env_digest"):
        if not isinstance(d[key], str):
            raise TrunkHomeError(f"malformed checkpoint: {key}")
    if not d["digest"]:
        raise TrunkHomeError("malformed checkpoint: empty digest")
    return d


# --------------------------------------------------------------------------
# the home
# --------------------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


from mesh.runtime.checkpoint_authority import fenced_trunk_write


class TrunkHome:
    """One relay's view of every fragment: home for ``homes_of(relays)[self]``,
    mirror for the rest. Every public method is thread-safe; refusals are
    returned as ack dicts ``{"accepted": False, "reason": ...}``; malformed
    input raises ``TrunkHomeError``; home-only operations on a mirror raise
    ``NotHome`` (the servicer forwards)."""

    def __init__(
        self,
        *,
        store: BackboneStore,
        relays: Iterable[str],
        self_relay: str,
        peer_stub: Callable[[str], Any] | None = None,
        keep_blobs: int | None = None,
        keep_absolutes: int | None = None,
        keep_checkpoints: int | None = None,
        mirror_pull_min_s: float | None = None,
        lease_ttl_s: float | None = None,
        min_replicas: int | None = None,
        max_envelope_bytes: int = 64 * 1024 * 1024,
        max_blob_bytes: int = 4 * 1024 ** 3,
        static_dir: str | None = None,
        peer_timeout_s: float = 120.0,
        replicate_timeout_s: float | None = None,
        verify_csrc: bool | None = None,
        push_records: bool = True,
        clock: Callable[[], float] = time.time,
        run_epoch: int | None = None,
        max_pending_envelopes: int | None = None,
        max_pending_bytes: int | None = None,
        sealed_env: Mapping[str, str] | None = None,
    ) -> None:
        if store is None:
            raise TrunkHomeError("a trunk home needs a durable store")
        self.store = store
        # What the sealed run object says of the settings this relay reads as variables (the relay hands
        # trunk_authority.sealed_scale_env and sealed_relay_storage_env of ITS verified run object). A
        # sealed value wins over the process environment (design ruling); a setting the run does not
        # seal is read from the environment as before.
        self._sealed_env = {str(k): str(v) for k, v in dict(sealed_env or {}).items()}

        _plain = globals()["_env_int"]

        def _env_int(name: str, default: int) -> int:
            if name in self._sealed_env:
                try:
                    return int(self._sealed_env[name])
                except ValueError:
                    pass
            return _plain(name, default)
        self._ordered_relays = tuple(dict.fromkeys(str(r).strip().split("=", 1)[-1].strip() for r in relays if str(r).strip()))
        self.relays = _canonical_relays(relays)
        if os.environ.get("MESH_TRUNK_HOME_MAP", "").strip():
            try:
                resolve_home_map(self.relays)
            except ValueError as exc:
                raise TrunkHomeError(f"MESH_TRUNK_HOME_MAP: {exc}") from exc
        # The run epoch the explicit map is bound to (register_genesis persists (run, epoch,
        # digest)); rendered into the relay overlay by release_bundle, the same value as
        # boxes and homes (review I4).
        self.run_epoch = int(os.environ.get("MESH_TRUNK_RUN_EPOCH", "0") or 0) if run_epoch is None else int(run_epoch)
        self.self_relay = str(self_relay)
        if self.self_relay not in self.relays:
            raise TrunkHomeError(f"{self.self_relay} is not in the relay set {self.relays}")
        self._peer_stub = peer_stub
        self.keep_blobs = _env_int("MESH_TRUNK_KEEP_BLOBS", DEFAULT_KEEP_BLOBS) if keep_blobs is None else int(keep_blobs)
        self.keep_absolutes = (_env_int("MESH_TRUNK_KEEP_ABSOLUTES", DEFAULT_KEEP_ABSOLUTES)
                               if keep_absolutes is None else int(keep_absolutes))
        self.keep_checkpoints = (_env_int("MESH_TRUNK_KEEP_CHECKPOINTS", DEFAULT_KEEP_CHECKPOINTS)
                                 if keep_checkpoints is None else int(keep_checkpoints))
        self.max_pending_envelopes = (
            _env_int("MESH_TRUNK_HOME_MAX_PENDING_ENVELOPES", 0)
            if max_pending_envelopes is None else max(0, int(max_pending_envelopes))
        )
        self.max_pending_bytes = (
            _env_int("MESH_TRUNK_HOME_MAX_PENDING_BYTES", 0)
            if max_pending_bytes is None else max(0, int(max_pending_bytes))
        )
        self._pending_lock = threading.Lock()
        self._pending_count: dict[tuple[str, int], int] = {}
        self._pending_bytes: dict[tuple[str, int], int] = {}
        self.mirror_pull_min_s = (_env_float("MESH_TRUNK_MIRROR_PULL_MIN_S", DEFAULT_MIRROR_PULL_MIN_S)
                                  if mirror_pull_min_s is None else float(mirror_pull_min_s))
        self.lease_ttl_s = (_env_float("MESH_TRUNK_LEASE_TTL_S", DEFAULT_LEASE_TTL_S)
                            if lease_ttl_s is None else float(lease_ttl_s))
        self.min_replicas = (
            _env_int("MESH_TRUNK_CKPT_MIN_REPLICAS", 1 if len(self.relays) > 1 else 0)
            if min_replicas is None else int(min_replicas)
        )
        self.max_envelope_bytes = int(max_envelope_bytes)
        self.max_blob_bytes = int(max_blob_bytes)
        self.peer_timeout_s = float(peer_timeout_s)
        self.replicate_timeout_s = (
            _env_float("MESH_TRUNK_REPLICATE_TIMEOUT_S", 600.0)
            if replicate_timeout_s is None else float(replicate_timeout_s)
        )
        _sealed_ro_present = bool(
            os.environ.get("MESH_OPEN_ADMISSION_RUN_OBJECT", "").strip()
            or os.environ.get("MESH_TRUNK_RUN_OBJECT", "").strip()
            or os.environ.get("MESH_TRUNK_RUN_OBJECT_PATH", "").strip()
        )
        self.verify_csrc = (
            (True if _sealed_ro_present else os.environ.get("MESH_TRUNK_HOME_VERIFY_CSRC", "1") != "0")
            if verify_csrc is None else bool(verify_csrc)
        )
        self.push_records = bool(push_records)
        self.mirror_page = DEFAULT_FETCH_MAX_RECORDS
        self.max_sync_pages = DEFAULT_MAX_SYNC_PAGES
        self.static_dir = static_dir if static_dir is not None else (
            os.environ.get("MESH_TRUNK_STATIC_DIR", "").strip() or None
        )
        self._clock = clock
        self._planes: dict[str, StaticPlane] = {}
        self._frag_locks: dict[tuple[str, int], threading.RLock] = {}
        self._locks_lock = threading.Lock()
        self._lease_lock = threading.Lock()
        self._pull_lock = threading.Lock()
        self._pull_last: dict[tuple, float] = {}
        self._pull_inflight: set = set()
        self._pull_cv = threading.Condition(self._pull_lock)
        self._push_queue: "queue.Queue" = queue.Queue(maxsize=4096)
        self._push_thread: threading.Thread | None = None
        self._repl_queue: "queue.Queue" = queue.Queue(maxsize=1024)
        self._repl_thread: threading.Thread | None = None
        self._repl_state: _cb.ByteBoundedOrderedDict = _cb.ByteBoundedOrderedDict("trunk_repl_state")  # (run, f, version) -> replication state
        self._repl_lock = threading.Lock()
        self.max_checkpoint_bytes = _env_int("MESH_TRUNK_MAX_CKPT_BYTES", 1024 ** 3)
        self._auth: dict[tuple, dict] = {}                # (run, f) -> {version, digest, synced_at, ok}
        self._served_high: dict[tuple, int] = {}          # (run, f) -> highest head served by this mirror
        self._stop = threading.Event()
        self.metrics: dict[str, float] = {}
        self._dynamic_homes_enabled = str(
            self._sealed_env.get("MESH_TRUNK_DYNAMIC_HOMES", os.environ.get("MESH_TRUNK_DYNAMIC_HOMES", "0"))
        ).strip().lower() in ("1", "true", "yes", "on")
        raw_env_repl = str(
            self._sealed_env.get("MESH_TRUNK_ENVELOPE_REPLICATE", os.environ.get("MESH_TRUNK_ENVELOPE_REPLICATE", "")) or ""
        ).strip().lower()
        if raw_env_repl in ("0", "false", "no", "off"):
            self._envelope_repl_enabled = False
        elif raw_env_repl in ("1", "true", "yes", "on"):
            self._envelope_repl_enabled = True
        else:
            self._envelope_repl_enabled = bool(self._dynamic_homes_enabled)
        self.min_env_replicas = min(
            len(self.peers),
            max(0, _env_int("MESH_TRUNK_ENV_MIN_REPLICAS", 1 if len(self.relays) > 1 else 0)),
        )
        self.env_replicate_timeout_s = _env_float("MESH_TRUNK_ENV_REPLICATE_TIMEOUT_S", 15.0)
        # Per-learner relay-side bounds (F12). ON without anyone setting anything: at most this many
        # (incarnation, fragment generation) slots and bytes parked by one learner for one round of
        # one fragment (2 slots and 128 MiB under dynamic homes, as before; elsewhere 4 slots and four
        # envelopes' worth of bytes). An honest learner holds one slot per round.
        _default_inc_cap = 2 if self._dynamic_homes_enabled else 4
        _default_bytes_cap = (128 * 1024 * 1024) if self._dynamic_homes_enabled else 4 * int(self.max_envelope_bytes)
        self.max_inc_per_learner_round = max(
            0, _env_int("MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND", _default_inc_cap),
        )
        self.max_bytes_per_learner_round = max(
            0, _env_int("MESH_TRUNK_HOME_MAX_BYTES_PER_LEARNER_ROUND", _default_bytes_cap),
        )
        self._learner_round_lock = threading.Lock()
        self._learner_round_usage: dict[tuple[str, int, int, int], tuple[set, int]] = {}
        self.max_learner_round_entries = 65536
        self._dynamic_home_map: dict[int, str] | None = None
        self._home_map_epoch: int = 0
        self._home_map_poll_t: float = 0.0
        self._home_map_lock = threading.Lock()
        self._home_map_store: Any = None
        self._home_map_run_object: dict[str, Any] | None = None
        self._adopt_peer_sync_needed: set[int] = set()
        self._adopt_peer_synced: set[tuple[str, int, int]] = set()
        raw_nh = str(self._sealed_env.get("MESH_TRUNK_N_HOMES", os.environ.get("MESH_TRUNK_N_HOMES", ""))).strip()
        if raw_nh and not os.environ.get("MESH_TRUNK_HOME_MAP", "").strip():
            nh = int(raw_nh)
            if nh > 0:
                nf = _env_int("MESH_TRUNK_FRAGMENTS", 24)
                from mesh.runtime.trunk_home_map import compute_home_map
                self._dynamic_home_map = compute_home_map(
                    self._ordered_relays or self.relays, n_fragments=nf, n_homes=nh,
                )

    # ------------------------------------------------------------ basics --
    def _record(self, name: str, value: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(value)
        if "refused" in name or "rejected" in name or "dropped" in name: _said_hooks.relay_trunk_counted(self, name, value)
        # Health merges the store's metrics: surface ours there, prefixed.
        try:
            self.store.metrics[f"trunk_home_{name}"] = self.metrics[name]
        except Exception:  # noqa: BLE001 - metrics never raise
            pass

    def home_of(self, fragment_id: int) -> str:
        f = int(fragment_id)
        override = getattr(self, "_dynamic_home_map", None)
        if override is not None and f in override:
            return override[f]
        return home_of(f, self.relays)

    def update_home_map(self, new_map: Mapping[int, str]) -> dict[int, str]:
        """Dynamically update fragment-to-home routing when a home is added or lost."""
        updated = {int(k): str(v) for k, v in new_map.items()}
        self_ep = getattr(self, "self_relay", None)
        if self_ep is not None and hasattr(self, "relays"):
            newly_homed = {f for f, ep in updated.items() if ep == self_ep and not self._home_by_name(f)}
            if newly_homed:
                need = getattr(self, "_adopt_peer_sync_needed", None)
                if need is None:
                    need = self._adopt_peer_sync_needed = set()
                need.update(newly_homed)
        self._dynamic_home_map = updated
        return dict(updated)

    def _load_home_map_run_object(self) -> dict[str, Any] | None:
        if self._home_map_run_object is not None:
            return self._home_map_run_object
        ro_path = (
            str(os.environ.get("MESH_OPEN_ADMISSION_RUN_OBJECT", "") or "").strip()
            or str(os.environ.get("MESH_TRUNK_RUN_OBJECT", "") or "").strip()
        )
        if not ro_path or not os.path.isfile(ro_path):
            return None
        try:
            from mesh.control import trunk_authority as _TA
            self._home_map_run_object = _TA.verify_run_object_file(ro_path)
            return self._home_map_run_object
        except Exception as exc:
            logger.warning("trunk_home: failed to verify/decode RunObject %s for dynamic home map: %s", ro_path, exc)
            return None

    def _maybe_refresh_home_map(self, run_id: str, *, force: bool = False) -> None:
        """Poll and validator-quorum-verify ``/<run_id>/trunk/home_map`` from etcd
        when ``MESH_TRUNK_DYNAMIC_HOMES=1``. Unsigned maps are refused fail-closed."""
        if not getattr(self, "_dynamic_homes_enabled", False) or not run_id:
            return
        now = time.monotonic()
        if not force and now - getattr(self, "_home_map_poll_t", 0.0) < 0.5:
            return
        with self._home_map_lock:
            now = time.monotonic()
            if not force and now - self._home_map_poll_t < 0.5:
                return
            self._home_map_poll_t = now
            if self._home_map_store is None:
                eps_raw = str(os.environ.get("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", "") or "").strip()
                if not eps_raw:
                    return
                eps = [
                    (e if "://" in e else f"http://{e}")
                    for e in (x.strip() for x in eps_raw.split(","))
                    if e
                ]
                try:
                    from mesh.control.client import EtcdControlStore
                    self._home_map_store = EtcdControlStore(eps, timeout=2.0)
                except Exception as exc:
                    logger.warning("trunk_home: dynamic home_map store init failed: %s", exc)
                    self._record("home_map_store_errors")
                    return
            ro = self._load_home_map_run_object()
            if ro is None:
                logger.warning("trunk_home: refusing dynamic home_map refresh without verified RunObject")
                self._record("home_map_verify_failed")
                return
            try:
                from mesh.runtime.trunk_home_map import verify_signed_home_map
                row, _ = self._home_map_store.get(f"/{run_id}/trunk/home_map")
                if row is None:
                    return
                lth_ro = ro.get("legacy_trunk_home") if isinstance(ro, Mapping) else None
                raw_nf = os.environ.get("MESH_TRUNK_FRAGMENTS", "").strip()
                if isinstance(lth_ro, Mapping) and "n_fragments" in lth_ro:
                    nf: int | None = int(lth_ro["n_fragments"])
                elif raw_nf:
                    nf = int(raw_nf)
                else:
                    nf = None
                verified = verify_signed_home_map(
                    bytes(row.value),
                    run_object=ro,
                    min_epoch=self._home_map_epoch + 1,
                    n_fragments=nf,
                )
                self.update_home_map(verified["home_map"])
                self._home_map_epoch = int(verified["epoch"])
                self._record("home_map_updates")
                if getattr(self, "_seats", None) is not None:
                    self._seats.adopt(verified)
            except Exception as exc:
                msg = str(exc)
                if "epoch" in msg and "min_epoch" in msg:
                    return
                logger.warning("trunk_home: rejected dynamic home_map update: %s", exc)
                self._record("home_map_verify_failed")
                return

    def _mirror_page_with_proofs(self) -> int:
        """Records asked of a peer in one mirror pull. With a trunk auth verifier the peer answers with
        one signed proof per record in the trailer, and a page of them must stay under the size a gRPC
        peer accepts for certain; without one the page is as before."""
        page = int(self.mirror_page)
        if getattr(self, "_auth_verifier", None) is None:
            return page
        from mesh.runtime.backbone.trunk_auth import RECORD_PROOF_PAGE_MAX
        cap = getattr(self._auth_verifier, "record_page_max", lambda: RECORD_PROOF_PAGE_MAX)()   # fewer with term grants
        return min(page, cap) if page > 0 else cap

    def attach_seats(self, directory, self_relay_id: str) -> None:
        """Sealed ``legacy_trunk_home.relay_ids`` (mesh.runtime.trunk_seats): this relay is the home
        of its seat's fragments only while the signed record names its key as the seat's holder, and
        lease terms come from the control store."""
        self._seats = directory
        self._seat_relay_id = str(self_relay_id)
        # the signed record is read with the directory's store client and the relay's own sealed run
        # object, so the refresh does not depend on two more environment variables being set
        if getattr(self, "_home_map_store", None) is None:
            self._home_map_store = directory._store
        if getattr(self, "_home_map_run_object", None) is None:
            self._home_map_run_object = dict(directory.run_object)
        # An accepted envelope is on at least one other relay before it is acknowledged (the same
        # replication dynamic homes use), so the offers in a lost relay's mailbox are replayed to the
        # relay that takes its seat (sync_fragment_from_peers). Only a SEALED relay_offer_copies of no
        # keeps it off: seats are sealed, and no environment variable turns off what they imply.
        if str(getattr(self, "_sealed_env", {}).get("MESH_TRUNK_ENVELOPE_REPLICATE", "") or "").strip().lower() not in (
                "0", "false", "no", "off"):
            self._envelope_repl_enabled = True

    def holds_seat(self) -> bool:
        """True without seats (the legacy rule: the name is the relay). With seats: the newest
        quorum-signed record names this relay's key for the seat it was started as."""
        seats = getattr(self, "_seats", None)
        if seats is None:
            return True
        return bool(self._seat_relay_id) and seats.holder(self.self_relay) == self._seat_relay_id

    def _home_by_name(self, fragment_id: int) -> bool:
        return self.home_of(fragment_id) == self.self_relay and self.holds_seat()

    def is_home(self, fragment_id: int) -> bool:
        if not self._home_by_name(fragment_id):
            return False
        if getattr(self, "_seats", None) is not None and not self._seat_ready(int(fragment_id)):
            raise SeatNotReady(f"fragment {int(fragment_id)}: seat taken over, still being brought up from the other relays")
        return True

    def _seat_ready(self, f: int) -> bool:
        """Seats: may this relay answer as the home of ``f``? Yes when no lease was ever granted for the
        fragment, or the last one was granted through this relay's own key; otherwise only after the
        takeover sync from the other relays (tried here at most once a second)."""
        done = getattr(self, "_seat_synced", None)
        if done is None:
            done = self._seat_synced = set()
        if f in done:
            return True
        run_id = str(getattr(self._seats, "run_id", "") or "")
        if not run_id:
            done.add(f)
            return True
        from mesh.runtime import trunk_seats as _trunk_seats
        try:
            before = _trunk_seats.granted_through(self._seats._store, run_id, [f])
        except Exception:  # noqa: BLE001 - the authority does not answer: not ready, ask again
            return False
        # The term rows are not signed: every relay can write or delete them. They may ADD a takeover
        # sync (a row naming another relay key), never spare one: a relay skips the sync only on what
        # it knows itself. Either the seats are still as the run seals them (no signed seat record was
        # ever published: nobody took a seat over), or THIS relay's own store shows it granted the
        # run's lease before. A relay whose store is empty and whose seat a signed record gave it
        # brings the fragment up from the other relays first, whatever the rows say.
        if (not before or before == {self._seat_relay_id}) and self._seat_was_ours_before(run_id):
            done.add(f)
            return True
        key = ("seat_takeover_retry", run_id, int(f))
        if self._single_flight(key, 1.0):
            try:
                self._seat_takeover_sync(run_id, f)
            finally:
                self._single_flight_done(key)
        return f in done

    def _seat_was_ours_before(self, run_id: str) -> bool:
        """What this relay knows WITHOUT the unsigned term rows about whether its seat needs no
        takeover sync: no signed seat record exists (epoch 0: the seats are as sealed), or its own
        store holds a lease it granted for the run."""
        seats = self._seats
        try:
            if int(getattr(seats, "epoch", 1)) == 0:
                return True
        except (TypeError, ValueError):
            pass
        ids_ = {str(run_id)}
        lth = (getattr(seats, "run_object", None) or {}).get("legacy_trunk_home")
        if isinstance(lth, Mapping) and lth.get("run_id"):
            ids_.add(str(lth["run_id"]))
        for rid in sorted(ids_):
            try:
                if self.store.trunk_lease_load(rid) is not None:
                    return True
            except Exception:  # noqa: BLE001 - an unreadable store is not a store that was ours
                continue
        return False

    def home_fragments(self, n_fragments: int) -> list[int]:
        return homes_of(self.relays, n_fragments)[self.self_relay]

    @property
    def peers(self) -> list[str]:
        return [r for r in self.relays if r != self.self_relay]

    def _stub(self, relay: str):
        if self._peer_stub is None:
            raise TrunkHomeError("no peer stub factory: cannot reach the home")
        return self._peer_stub(relay)

    def _frag_lock(self, run_id: str, fragment_id: int) -> threading.RLock:
        key = (str(run_id), int(fragment_id))
        with self._locks_lock:
            lock = self._frag_locks.get(key)
            if lock is None:
                lock = self._frag_locks[key] = threading.RLock()
            return lock

    def _require_home(self, fragment_id: int) -> None:
        if not self.is_home(fragment_id):
            raise NotHome(fragment_id, self.home_of(fragment_id))

    def _plane(self, run_id: str) -> StaticPlane | None:
        if not self.static_dir:
            return None
        plane = self._planes.get(run_id)
        if plane is None:
            try:
                plane = self._planes[run_id] = StaticPlane(self.static_dir, run_id)
            except TrunkStateError as exc:
                logger.warning("trunk home: static plane unavailable for %s: %s", run_id, exc)
                return None
        return plane

    def close(self) -> None:
        """Stop the push / replication workers (servicer shutdown)."""
        self._stop.set()
        for thread in (self._push_thread, self._repl_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=5.0)

    # ------------------------------------------------------------- terms --
    def current_term(self, run_id: str, fragment_id: int) -> int:
        """The term this relay fences at: the head's term everywhere, plus
        the lease term at the home (terms only ever increase)."""
        head = self.store.trunk_head(run_id, int(fragment_id))
        term = int(head["term"]) if head is not None else 0
        if self.is_home(fragment_id):
            lease = self.store.trunk_lease_load(run_id)
            if lease is not None:
                term = max(term, int(lease["term"]))
        return term

    def _lease_refusal(self, run_id: str, holder_id: int, term: int, token: str) -> str | None:
        """None when (holder, term, token) is THE unexpired lease of this
        home; "lease_lost" otherwise (no lease, foreign, lapsed, or a term
        the lease never minted)."""
        if self.store.trunk_lease_valid(run_id, int(holder_id), int(term), str(token), self._clock()):
            return None
        self._record("refused_lease_lost")
        return "lease_lost"

    def _sealed(self, run_id: str, f: int) -> bool:
        head = self.store.trunk_head(run_id, f)
        return bool(head is not None and head["sealed"])

    def home_round_periods(self, run_id: str, fragment_ids=None) -> dict:
        """Per-home median/p90 committed-version gap + versions/hour from the
        store's write-time stamp cache (no version-row scan, no store lock on
        the Health path; review I5)."""
        fragments = list(self.store.trunk_heads(run_id)) if fragment_ids is None else list(fragment_ids)
        rows = []
        for f in fragments:
            rows.extend((f, v, t) for v, t in self.store.trunk_recent_stamps(run_id, f))
        return round_periods(rows, {f: self.home_of(f) for f in fragments})

    def status(self, run_id: str) -> dict:
        heads = self.store.trunk_heads(run_id)
        return {
            "self": self.self_relay, "relays": list(self.relays),
            "home_fragments": sorted(f for f in heads if self._home_by_name(f)),
            "heads": heads, "lease": self.store.trunk_lease_load(run_id),
            "metrics": dict(self.metrics),
            "home_round_periods": self.home_round_periods(run_id, heads),
        }

    def _replicate_envelope_to_peers(
        self,
        run_id: str,
        env: Mapping[str, Any],
        packets: Sequence[tuple[str, str, bytes]],
        *,
        metadata: Sequence[tuple[str, str]] | None = None,
    ) -> int:
        """Synchronously replicate an envelope + packets to peer relays BEFORE acking
        the learner so a surviving home can adopt the fragment past its last checkpoint
        without losing any acknowledged offer."""
        peers = list(self.peers)
        if not peers or self._peer_stub is None:
            return 0
        rep_md = list(metadata or ())
        if not any(str(k).lower() == "x-mesh-trunk-env-replica" for k, _v in rep_md):
            rep_md.append(("x-mesh-trunk-env-replica", "1"))
        # The header only asks the peer for its replica path. What proves this relay
        # to the peer is the signed per-call statement that the relay-to-relay
        # channel (``_peer_stub``) adds under a sealed relay policy.
        timeout = max(1.0, min(float(self.peer_timeout_s), float(self.env_replicate_timeout_s)))

        def _send_one(peer: str) -> bool:
            try:
                ack = self._stub(peer).TrunkSubmitEnvelope(
                    envelope_frames(run_id, env, packets),
                    timeout=timeout,
                    metadata=rep_md,
                )
                if bool(getattr(ack, "accepted", False)):
                    self._record("env_replicas_written")
                    return True
                self._record("env_replica_refused")
                return False
            except Exception as exc:  # noqa: BLE001
                self._record("env_replica_errors")
                logger.warning("trunk home: envelope replica to %s failed: %s", peer, rpc_status(exc))
                return False

        if len(peers) == 1:
            return 1 if _send_one(peers[0]) else 0
        # Bounded O(1) replication fanout for M > 3 relays: replicate to 2 deterministic
        # peers rotated by fragment_id (3-copy durability: primary + 2 replicas), falling
        # back to remaining peers if fewer than envelope_min_replicas succeeded.
        sorted_peers = sorted(peers)
        frag_i = int(env.get("fragment_id", 0))
        start_i = frag_i % len(sorted_peers)
        rotated = sorted_peers[start_i:] + sorted_peers[:start_i]
        min_req = max(1, int(getattr(self, "min_env_replicas", 1)))
        fanout = max(2, min_req + 1)
        primary_targets = rotated[:fanout]
        fallback_targets = rotated[fanout:]
        from concurrent.futures import ThreadPoolExecutor
        ok = 0
        with ThreadPoolExecutor(max_workers=min(4, len(primary_targets)), thread_name_prefix="trunk-env-repl") as pool:
            for res in pool.map(_send_one, primary_targets):
                if res:
                    ok += 1
        if ok < min_req and fallback_targets:
            for fb_peer in fallback_targets:
                if _send_one(fb_peer):
                    ok += 1
                    if ok >= min_req:
                        break
        return ok

    def _check_and_note_learner_limit(
        self, run_id: str, f: int, version: int, node_id: int, incarnation: int, nbytes: int, *,
        fragment_generation: int = 0, headless: bool = False,
    ) -> bool:
        """Return True iff within per-learner (slot & byte) round bounds. A slot is an
        (incarnation, fragment generation) pair: the store treats each generation as a fresh slot, so
        each one counts.

        ``headless``: this relay has no head row for the fragment (never leased, never registered: also
        every fragment id the run does not have), so the offer's version cannot be judged and no round
        of it will ever retire the rows. All such offers of one learner share ONE allowance, whatever
        fragment ids and versions they name; otherwise each (fragment, version) pair of the caller's
        choosing would be a fresh one."""
        inc_cap = int(getattr(self, "max_inc_per_learner_round", 0))
        byte_cap = int(getattr(self, "max_bytes_per_learner_round", 0))
        if inc_cap <= 0 and byte_cap <= 0:
            return True
        key, slot = self._learner_limit_key(run_id, f, version, node_id, incarnation, fragment_generation, headless)
        with self._learner_round_lock:
            usage = self._learner_round_usage
            incs, used_bytes = usage.get(key, (set(), 0))
            new_incs = incs | {slot}
            if inc_cap > 0 and len(new_incs) > inc_cap:
                return False
            if byte_cap > 0 and (used_bytes + int(nbytes)) > byte_cap:
                return False
            usage.pop(key, None)
            usage[key] = (new_incs, used_bytes + int(nbytes))
            # Hard bound on the table: rounds that are over first (older versions of this fragment),
            # then the least recently used entries.
            cap = max(1, int(getattr(self, "max_learner_round_entries", 65536)))
            if len(usage) > cap:
                for sk in [k for k in usage if k[0] == str(run_id) and k[1] == int(f) and k[2] < int(version)]:
                    del usage[sk]
                while len(usage) > cap:
                    del usage[next(iter(usage))]
            return True

    @staticmethod
    def _learner_limit_key(run_id, f, version, node_id, incarnation, fragment_generation, headless):
        if headless:
            return ((str(run_id), -1, -1, int(node_id)),
                    (int(f), int(version), int(incarnation), int(fragment_generation)))
        return (str(run_id), int(f), int(version), int(node_id)), (int(incarnation), int(fragment_generation))

    def _revert_learner_limit(
        self, run_id: str, f: int, version: int, node_id: int, incarnation: int, nbytes: int, *,
        fragment_generation: int = 0, headless: bool = False,
    ) -> None:
        if int(getattr(self, "max_inc_per_learner_round", 0)) <= 0 and int(getattr(self, "max_bytes_per_learner_round", 0)) <= 0:
            return
        key, slot = self._learner_limit_key(run_id, f, version, node_id, incarnation, fragment_generation, headless)
        with self._learner_round_lock:
            cur = self._learner_round_usage.get(key)
            if cur is None:
                return
            incs, used_bytes = cur
            incs.discard(slot)
            rem = max(0, used_bytes - int(nbytes))
            if not incs and rem == 0:
                self._learner_round_usage.pop(key, None)
            else:
                self._learner_round_usage[key] = (incs, rem)

    # --------------------------------------------------------- envelopes --
    @fenced_trunk_write('trunk_offer')
    def submit_envelope(
        self, run_id: str, env: Any, packets: Sequence[tuple[str, str, bytes]], *,
        from_peer: bool = False, auth_md: Sequence[tuple[str, str]] | None = None,
        learner_tier_enabled: bool = False, refuse_closed_round: bool = False,
        wire_packets: Sequence[tuple[str, str, bytes]] | None = None,
    ) -> dict:
        """HOME intake of one envelope + its packets ``[(cls, kind, bytes)]``.
        Packets land under their CID (durable) before the row names them.
        Dedup by offer id (idempotent resend: accepted + duplicate) and by
        slot (node, incarnation, fragment, version) (refused
        ``duplicate_version``; a new incarnation is a new slot). Each CSRC
        packet's header must name this envelope's fragment, box and version
        (``packet_identity``). A sealed fragment refuses everything.
        When ``from_peer=True``, stores a verified peer replica locally without
        re-replicating.

        ``wire_packets`` (sealed offers_stay_compact): the same packets as the
        relay received them, some in the compact coding, ``packets`` being
        their expansion. Every check here reads ``packets``, and every size
        counted against a limit is the expanded one, exactly as without the
        key; what is put in the store and copied to the other relays is
        ``wire_packets``."""
        self._maybe_refresh_home_map(run_id)
        e = check_envelope(env)
        f = e["fragment_id"]
        if not from_peer:
            if not self.is_home(f) and getattr(self, "_dynamic_homes_enabled", False):
                self._maybe_refresh_home_map(run_id, force=True)
            self._require_home(f)
        now = self._clock()
        total = sum(len(b) for _c, _k, b in packets)
        if total > self.max_envelope_bytes:
            _said_hooks.who_env(e)
            self._record("env_refused_too_large")
            return self._env_ack(False, "too_large")
        manifest = self._packet_manifest(e, packets)
        if manifest is None:
            _said_hooks.who_env(e)
            self._record("env_refused_packet_mismatch")
            return self._env_ack(False, "packet_mismatch")
        if not self._packet_identity_ok(e, packets):
            _said_hooks.who_env(e)
            self._record("env_refused_packet_identity")
            return self._env_ack(False, "packet_identity")
        kept = packets
        if wire_packets is not None:
            kept = [(str(c), str(k), bytes(b)) for c, k, b in wire_packets]
            manifest = self._kept_manifest(manifest, packets, kept)
        head = self.store.trunk_head(run_id, f)
        if head is not None and head["sealed"]:
            _said_hooks.who_env(e)
            self._record("env_refused_sealed")
            return self._env_ack(False, "sealed")
        if not from_peer and e["term"] < self.current_term(run_id, f):
            _said_hooks.who_env(e)
            self._record("env_refused_stale_term")
            return self._env_ack(False, "stale_term")
        if head is not None and e["version"] < int(head["retain_until"]):
            _said_hooks.who_env(e)
            self._record("env_refused_stale_version")
            return self._env_ack(False, "stale_version")
        if not from_peer and head is not None and e["version"] > max(
                int(head["version"]), int(head["retain_until"])) + 1:
            # An offer is built for the version its author holds, and nobody holds a version this
            # relay has not committed (one of slack for a commit in flight; the retention floor
            # counts as committed). Offers for versions further ahead can never be merged before
            # they are refused as stale; stored, each would be a fresh slot in the pending queue.
            # A relay with no head row at all for the fragment (nothing registered, nothing
            # published) cannot judge and does not.
            _said_hooks.who_env(e)
            self._record("env_refused_future_version")
            return self._env_ack(False, "future_version")
        if refuse_closed_round and not from_peer and head is not None and e["version"] < int(head["version"]):
            # Sealed skip_stale_pull: this relay already holds the committed record of the round the
            # offer was built for, so no home can merge it. It is refused here (the learner is told
            # stale_version at once) instead of being acknowledged, stored, copied to the other
            # relays and refused by the home later. A copy from another relay is never judged here:
            # that relay acknowledged it on its own view of the head.
            _said_hooks.who_env(e)
            self._record("env_refused_closed_round")
            return self._env_ack(False, "stale_version")
        # Cheap pre-check before paying the writes or peer replication; the append re-checks
        # atomically.
        standing = self.store.trunk_env_lookup(run_id, offer_id=e["offer_id"])
        if standing is not None:
            self._record("env_duplicates")
            return self._env_ack(True, "duplicate", duplicate=True, seq=standing["seq"])
        standing_slot = self.store.trunk_env_lookup(
            run_id, fragment_id=f, version=e["version"], node_id=e["node_id"], incarnation=e["incarnation"],
        )
        # The slot includes the fragment generation, as in the store's own check at append: an
        # offer re-sent for a later generation of the fragment is a new slot.
        if standing_slot is not None and int(
            (standing_slot.get("envelope") or {}).get("fragment_generation", 0) or 0
        ) == int(e.get("fragment_generation", 0) or 0):
            _said_hooks.who_env(e)
            self._record("env_refused_duplicate_version")
            return self._env_ack(False, "duplicate_version", seq=standing_slot["seq"])
        # Back-pressure gate: retryable home_busy when uningested backlog exceeds cap.
        if not from_peer and (self.max_pending_envelopes > 0 or self.max_pending_bytes > 0):
            pkey = (str(run_id), int(f))
            with self._pending_lock:
                cur_cnt = self._pending_count.get(pkey, 0)
                cur_bytes = self._pending_bytes.get(pkey, 0)
            if (self.max_pending_envelopes > 0 and cur_cnt >= self.max_pending_envelopes) or (
                self.max_pending_bytes > 0 and cur_bytes + total > self.max_pending_bytes
            ):
                _said_hooks.who_env(e)
                self._record("env_refused_home_busy")
                return self._env_ack(False, "home_busy")
        if not from_peer and not self._check_and_note_learner_limit(
            run_id, f, int(e["version"]), int(e["node_id"]), int(e["incarnation"]), total,
            fragment_generation=int(e.get("fragment_generation", 0) or 0), headless=head is None,
        ):
            _said_hooks.who_env(e)
            self._record("env_refused_learner_limit")
            return self._env_ack(False, "learner_limit_exceeded")
        need_repl = (
            not from_peer
            and getattr(self, "_envelope_repl_enabled", False)
            and self.min_env_replicas > 0
            and bool(self.peers)
            and self._peer_stub is not None
        )
        # Held until the row naming them commits: a concurrent blob
        # collect must not retire a packet between its put and the append.
        # Peer replication MUST complete BEFORE trunk_env_append exposes the row
        # to TrunkPullEnvelopes; otherwise a concurrent pull can ingest an
        # un-replicated offer that is then dropped on replica_unavailable,
        # causing stage_record to refuse commit with packets_missing (Item 3 / F3).
        repl_failed = False
        seq = 0
        reason = "replica_unavailable"
        with contextlib.ExitStack() as held:
            cids = [
                held.enter_context(self.store.blobs.hold(bytes(data), durable=True))
                for _cls, _kind, data in kept
            ]
            if need_repl:
                replicas = self._replicate_envelope_to_peers(run_id, e, kept, metadata=auth_md)
                if replicas < self.min_env_replicas:
                    repl_failed = True
            if not repl_failed:
                e_store = dict(e)
                if auth_md:
                    # Relays are trusted for availability, NOT for authorship: the author's signed
                    # statement (x-mesh-trunk-node-auth) travels with the stored envelope so the trunk
                    # home can verify it itself, for a founding owner (no relay vouch) exactly as for a
                    # learner of the learner tier (vouch as well). A submit that carried no such
                    # statement stores the envelope as before.
                    md_map = {str(k).lower(): str(v) for k, v in auth_md}
                    if "x-mesh-trunk-node-auth" in md_map or (
                            learner_tier_enabled and "x-mesh-learner-vouch-proof" in md_map):
                        e_store["_learner_auth"] = md_map
                seq, reason = self.store.trunk_env_append(
                    run_id, fragment_id=f, version=e["version"], node_id=e["node_id"],
                    incarnation=e["incarnation"], offer_id=e["offer_id"], term=e["term"],
                    envelope_json=canonical_json(e_store).decode("utf-8"), packets=manifest,
                    nbytes=total, now=now,
                )
        if repl_failed:
            self.store.trunk_collect_cids(cids)
            self._revert_learner_limit(
                run_id, f, int(e["version"]), int(e["node_id"]), int(e["incarnation"]), total,
                fragment_generation=int(e.get("fragment_generation", 0) or 0), headless=head is None,
            )
            _said_hooks.who_env(e)
            self._record("env_refused_replica_unavailable")
            return self._env_ack(False, "replica_unavailable")
        if reason == "accepted":
            self._record("env_replicas_stored" if from_peer else "env_accepted")
            self._record("env_bytes", float(total))
            if wire_packets is not None:
                self._record("env_kept_compact")
                self._record("env_kept_bytes", float(sum(len(b) for _c, _k, b in kept)))
            if not from_peer and (self.max_pending_envelopes > 0 or self.max_pending_bytes > 0):
                pkey = (str(run_id), int(f))
                with self._pending_lock:
                    self._pending_count[pkey] = self._pending_count.get(pkey, 0) + 1
                    self._pending_bytes[pkey] = self._pending_bytes.get(pkey, 0) + int(total)
            return self._env_ack(True, "accepted", seq=seq)
        # The bytes we just put belong to nobody: collect orphans.
        if not from_peer:
            self._revert_learner_limit(
                run_id, f, int(e["version"]), int(e["node_id"]), int(e["incarnation"]), total,
                fragment_generation=int(e.get("fragment_generation", 0) or 0), headless=head is None,
            )
        self.store.trunk_collect_cids(cids)
        if reason == "duplicate":
            self._record("env_duplicates")
            return self._env_ack(True, "duplicate", duplicate=True, seq=seq)
        _said_hooks.who_env(e)
        self._record("env_refused_duplicate_version")
        return self._env_ack(False, reason, seq=seq)

    def _env_ack(self, accepted: bool, reason: str, *, duplicate: bool = False, seq: int = 0) -> dict:
        return {
            "accepted": bool(accepted), "reason": str(reason), "duplicate": bool(duplicate),
            "seq": int(seq), "home": self.self_relay,
        }

    @staticmethod
    def _packet_manifest(e: Mapping, packets: Sequence[tuple[str, str, bytes]]) -> list[dict] | None:
        """[{cls, kind, cid, nbytes}] iff the packets are exactly what the
        envelope's lanes name (every fresh cid, every non-empty debt cid,
        nothing else), each verified by content id and length."""
        expected: dict[tuple[str, str], tuple[str, int]] = {}
        for lane in e["lanes"]:
            expected[(lane["cls"], "fresh")] = (lane["fresh_cid"], int(lane["fresh_bytes"]))
            if lane["debt_cid"]:
                expected[(lane["cls"], "debt")] = (lane["debt_cid"], int(lane["debt_bytes"]))
        manifest: list[dict] = []
        seen = set()
        for cls, kind, data in packets:
            key = (str(cls), str(kind))
            if key not in expected or key in seen or kind not in PACKET_KINDS:
                return None
            cid, nbytes = expected[key]
            data = bytes(data)
            if not data or len(data) != nbytes or BlobStore.cid_of(data) != cid:
                return None
            seen.add(key)
            manifest.append({"cls": key[0], "kind": key[1], "cid": cid, "nbytes": len(data)})
        if seen != set(expected):
            return None
        return manifest

    @staticmethod
    def _kept_manifest(manifest: list[dict], packets: Sequence[tuple[str, str, bytes]],
                       kept: Sequence[tuple[str, str, bytes]]) -> list[dict]:
        """The stored row's manifest when the packets are kept as uploaded (sealed
        offers_stay_compact). ``manifest`` is the verified manifest of the expanded
        ``packets``. A packet kept in another form than its frame is named by the
        content id and length of the bytes KEPT (what the blob store holds and what
        retention collects), with the frame's own id and length beside them."""
        if len(kept) != len(packets) or any(
                (str(a[0]), str(a[1])) != (str(b[0]), str(b[1])) for a, b in zip(kept, packets)):
            raise TrunkHomeError("malformed envelope: the kept packets are not the checked ones")
        out: list[dict] = []
        for row, (_c, _k, frame), (_c2, _k2, data) in zip(manifest, packets, kept):
            if bytes(data) == bytes(frame):
                out.append(row)
                continue
            out.append({"cls": row["cls"], "kind": row["kind"], "cid": BlobStore.cid_of(data), "nbytes": len(data),
                        "frame_cid": row["cid"], "frame_nbytes": int(row["nbytes"])})
        return out

    def _packet_identity_ok(self, e: Mapping, packets: Sequence[tuple[str, str, bytes]]) -> bool:
        """Every packet is a CSRC frame whose header names THIS envelope's
        fragment, box (node) and version (boundary_index = version + 1,
        applied_seq = version, as the learner stamps them)."""
        if not self.verify_csrc:
            return True
        for _cls, _kind, data in packets:
            if _cls == "router_avg":
                from mesh.runtime.trunk_syncer.router_avg import decode, enabled
                if not enabled() or _kind != "fresh":
                    return False
                try:
                    meta, _ = decode(data)
                    if any(meta.get(k) != e[k] for k in (
                        "run_epoch", "term", "fragment_id", "version", "node_id", "incarnation", "offer_id"
                    )):
                        return False
                except (ValueError, KeyError, TypeError):
                    return False
                continue
            try:
                meta = csrda_wire.peek_contribution(bytes(data))
            except csrda_wire.CsrdaWireError:
                return False
            if meta["fragment_id"] != int(e["fragment_id"]) or meta["box_id"] != int(e["node_id"]):
                return False
            if meta["boundary_index"] != int(e["version"]) + 1 or meta["applied_seq"] != int(e["version"]):
                return False
        return True

    def _verified_mirror_records(self, run_id: str, call: Any, records: list, peer: str) -> list:
        """The records of one page fetched from another relay that this relay may install.

        A relay is trusted to be available, not to say who wrote something, and that holds between
        relays too. Every record that comes with a proof is checked (``verify_and_store_record_proof``:
        a registered holder's key, both signatures, the term); a bad proof refuses the whole page (it
        raises). Where trunk signatures are REQUIRED a record that comes with NO proof is not
        installed either: the page is cut before it, so this relay keeps the chain it could verify
        and serves nothing a registered home did not sign. Without a verifier, or with signatures
        not required (the legacy default), there is nothing to demand and the page passes as it came."""
        verifier = getattr(self, "_auth_verifier", None)
        if verifier is None:
            return records
        from mesh.runtime.backbone.trunk_auth import RECORD_PROOFS_TRAILER, RECORD_SIG_HEADER

        proofs_map: dict = {}
        if hasattr(call, "trailing_metadata"):
            for mk, mv in (call.trailing_metadata() or ()):
                if str(mk).lower() == RECORD_PROOFS_TRAILER:
                    loaded = json.loads(str(mv))
                    proofs_map = loaded if isinstance(loaded, dict) else {}
                    break
        from mesh.runtime.backbone.trunk_auth import TERM_GRANTS_KEY, proofs_with_grants
        if getattr(verifier, "_term_grant_book", lambda: None)() is not None:
            proofs_map = proofs_with_grants(proofs_map)     # signed_terms: each proof gets its term's grant back
        else:
            # the key is not sealed: a page's grants entry is nothing to this relay, and never reaches a proof
            proofs_map = {k: v for k, v in proofs_map.items() if k != TERM_GRANTS_KEY}
        required = bool(getattr(verifier, "require_auth", False))
        out: list = []
        for item in records:
            rec_d = item["record"]
            pkey = f"{int(rec_d['fragment_id'])}:{int(rec_d['version'])}"
            pobj = proofs_map.get(pkey)
            if isinstance(pobj, dict):
                fake_ctx = type(
                    "_MetaCtx", (),
                    {"invocation_metadata": lambda _s, _p=pobj: [(RECORD_SIG_HEADER, json.dumps(_p))]},
                )()
                verifier.verify_and_store_record_proof(
                    fake_ctx, run_id=run_id, rec=rec_d, holder_id=int(pobj["holder_id"]),
                )
            elif required:
                self._record("mirror_records_refused_unsigned")
                logger.error(
                    "trunk home %s: relay %s served record %s of run %s with no home signature; not installed "
                    "(nor any record after it)", self.self_relay, peer, pkey, run_id)
                break
            out.append(item)
        return out

    def sync_fragment_from_peers(self, run_id: str, fragment_id: int) -> dict[str, int]:
        """Pull any missing committed records, newer checkpoints, and retained
        envelopes for ``fragment_id`` from reachable peer relays. Used on home
        takeover and when a brand-new home joins with an empty store."""
        f = int(fragment_id)
        out = {"records": 0, "checkpoints": 0, "envelopes": 0}
        if not self.peers or self._peer_stub is None:
            return out
        key = ("peer_adopt_sync", run_id, f)
        if not self._single_flight(key, 0.0):
            return out
        # the header asks for the peer mode; the relay-to-relay channel signs the call
        peer_sync_md: list[tuple[str, str]] = [("x-mesh-trunk-peer-sync", "1")]

        try:
            for peer in self.peers:
                # 1. Committed records above local head
                try:
                    local_head = self.store.trunk_head(run_id, f)
                    local_v = int(local_head["version"]) if local_head is not None else 0
                    call = self._stub(peer).TrunkFetchVersion(
                        pb.TrunkVersionRequest(
                            run_id=run_id, fragment_id=f, since_version=local_v,
                            max_records=self._mirror_page_with_proofs(), include_blobs=False,
                        ),
                        timeout=min(float(self.peer_timeout_s), 20.0),
                        metadata=peer_sync_md,
                    )
                    recs, _auth = parse_version_stream(call)
                    _tls = getattr(self, "_sync_tls", None)      # set by _seat_takeover_sync (this thread's count)
                    if _tls is not None:
                        _tls.answered = int(getattr(_tls, "answered", 0)) + 1
                    recs = self._verified_mirror_records(run_id, call, recs, peer)
                    for item in recs:
                        rec = item["record"]
                        res = self.store.trunk_version_install(
                            run_id, f, int(item["version"]), term=int(rec["term"]), kind=str(rec["kind"]),
                            digest=str(rec["digest"]), prev_digest=str(rec["prev_digest"]),
                            blob_cid=str(rec["blob_cid"]), blob_bytes=int(item["blob_bytes"]),
                            record_json=canonical_json(rec).decode("utf-8"), record_hash=item["record_hash"],
                            now=self._clock(), seal=bool(rec.get("final", False)),
                        )
                        if res == "installed":
                            out["records"] += 1
                except Exception as exc:  # noqa: BLE001
                    (logger.warning if getattr(self, "_seats", None) is not None else logger.debug)(
                        "trunk home: peer adopt records sync from %s f=%d failed: %s", peer, f, rpc_status(exc))

                # 2. Newer checkpoint (if peer holds one newer than local)
                try:
                    local_ckpt = self.store.trunk_checkpoint_get(run_id, f, None)
                    local_cv = int(local_ckpt["version"]) if local_ckpt is not None else -1
                    meta_stream = self._stub(peer).TrunkGetCheckpoint(
                        pb.TrunkCheckpointRequest(run_id=run_id, fragment_id=f, version=-1, metadata_only=True),
                        timeout=min(float(self.peer_timeout_s), 20.0),
                        metadata=peer_sync_md,
                    )
                    # A metadata-only answer is one header frame and no payload frames. (It used to be
                    # read with the parser of a full stream, which refuses a header whose payloads did
                    # not arrive: the copy below was then never reached for a checkpoint with payloads.)
                    meta_hdr = next((fr.header for fr in meta_stream if fr.HasField("header") and fr.found), None)
                    if meta_hdr is not None and meta_hdr.checkpoint_json:
                        p_ckpt = json.loads(meta_hdr.checkpoint_json)
                        if int(p_ckpt.get("version", -1)) > local_cv:
                            full_stream = self._stub(peer).TrunkGetCheckpoint(
                                pb.TrunkCheckpointRequest(run_id=run_id, fragment_id=f, version=-1, metadata_only=False),
                                timeout=self.replicate_timeout_s,
                                metadata=peer_sync_md,
                            )
                            res = stream_checkpoint_to_blobs(
                                full_stream, self.store.blobs, max_bytes=self.max_checkpoint_bytes, durable=True,
                            )
                            if res is not None:
                                hdr, manifest, held = res
                                try:
                                    if hdr.checkpoint_json:
                                        ck = json.loads(hdr.checkpoint_json)
                                        ack = self.put_checkpoint_from_blobs(
                                            run_id, ck, manifest, replicate=False, from_peer=True,
                                            auth_md=[(CHECKPOINT_STATEMENT_HEADER, checkpoint_statement_of_header(hdr))],
                                        )
                                        if ack.get("accepted"):
                                            out["checkpoints"] += 1
                                finally:
                                    held.close()
                except Exception as exc:  # noqa: BLE001
                    (logger.warning if getattr(self, "_seats", None) is not None else logger.debug)(
                        "trunk home: peer adopt checkpoint sync from %s f=%d failed: %s", peer, f, rpc_status(exc))

                # 3. Retained envelopes for f from peer (for post-checkpoint replay & open round)
                try:
                    cursor = 0
                    for _page in range(16):
                        req = pb.TrunkPullRequest(
                            run_id=run_id,
                            cursors=[pb.TrunkEnvelopeCursor(fragment_id=f, since_seq=cursor)],
                            max_envelopes=64,
                            max_bytes=64 * 1024 * 1024,
                        )
                        parsed_envs = list(parse_envelope_stream(
                            self._stub(peer).TrunkPullEnvelopes(
                                req,
                                timeout=min(float(self.peer_timeout_s), 30.0),
                                metadata=peer_sync_md,
                            )
                        ))
                        if not parsed_envs:
                            break
                        max_seq = cursor
                        for hdr, pkts_bytes in parsed_envs:
                            max_seq = max(max_seq, int(hdr.seq))
                            raw_env = json.loads(hdr.envelope_json)
                            learner_auth = raw_env.pop("_learner_auth", None) if isinstance(raw_env, dict) else None
                            env_d = check_envelope(raw_env)
                            if self.store.trunk_env_lookup(run_id, offer_id=env_d["offer_id"]) is not None:
                                continue
                            pkts_tuples = [(str(m.cls), str(m.kind), data) for m, data in zip(hdr.packets, pkts_bytes)]
                            auth_md_items = (
                                tuple((str(k), str(v)) for k, v in learner_auth.items())
                                if isinstance(learner_auth, dict) and learner_auth
                                else None
                            )
                            kept_kw: dict = {}
                            stay = getattr(self, "_offers_stay_compact", None)
                            if callable(stay) and stay(run_id):
                                # sealed offers_stay_compact: the other relay holds the offer as uploaded;
                                # it is checked here on its expansion and kept as it came
                                from mesh.runtime.backbone import csrc_compact as _cc
                                if any(_cc.is_compact(d) for _c, _k, d in pkts_tuples):
                                    kept_kw = {"wire_packets": pkts_tuples}
                                    pkts_tuples, _n, _w = _cc.expand_offer_packets(
                                        pkts_tuples, max_total=int(self.max_envelope_bytes))
                            ack = self.submit_envelope(
                                run_id,
                                env_d,
                                pkts_tuples,
                                from_peer=True,
                                auth_md=auth_md_items,
                                learner_tier_enabled=bool(auth_md_items),
                                **kept_kw,
                            )
                            if ack.get("accepted") and not ack.get("duplicate"):
                                out["envelopes"] += 1
                        if max_seq <= cursor:
                            break
                        cursor = max_seq
                except Exception as exc:  # noqa: BLE001
                    (logger.warning if getattr(self, "_seats", None) is not None else logger.debug)(
                        "trunk home: peer adopt envelope sync from %s f=%d failed: %s", peer, f, rpc_status(exc))

            if any(out.values()):
                self._record("peer_adopt_syncs")
                logger.info("trunk home %s synced adopted fragment %d from peers: %s", self.self_relay, f, out)
            return out
        finally:
            self._single_flight_done(key)

    def _seat_takeover_sync(self, run_id: str, f: int, *, wait_s: float = 0.0) -> bool:
        """Seats: bring fragment ``f`` up from the other relays after this relay took its seat over
        (the committed records they mirror, a newer checkpoint, the envelopes they hold as replicas).
        Done when EVERY other relay answered, or, 20 s after the first try, when at least one did (a
        peer that is itself lost must not hold the seat back for ever). Until then this relay answers
        nothing for the fragment (``is_home`` raises ``SeatNotReady``)."""
        done = getattr(self, "_seat_synced", None)
        if done is None:
            done = self._seat_synced = set()
        first = getattr(self, "_seat_first_try", None)
        if first is None:
            first = self._seat_first_try = {}
        first.setdefault(int(f), self._clock())
        got = {"records": 0, "checkpoints": 0, "envelopes": 0}
        most = 0
        deadline = self._clock() + max(0.0, float(wait_s))
        while True:
            for _round in range(64):                  # one page of records per peer per call
                if getattr(self, "_sync_tls", None) is None:
                    self._sync_tls = threading.local()
                self._sync_tls.answered = 0           # peers that answered THIS thread's call
                step = self.sync_fragment_from_peers(run_id, f)
                most = max(most, int(getattr(self._sync_tls, "answered", 0)))
                for _k, _v in step.items():
                    got[_k] = got.get(_k, 0) + int(_v)
                if not step.get("records"):
                    break
            complete = most >= len(self.peers) or (most >= 1 and self._clock() - first[int(f)] >= 20.0)
            if complete or self._clock() >= deadline or self._stop.wait(1.0):
                break
        if complete:
            done.add(int(f))
            self._adopt_peer_sync_needed.discard(f)
            self._record("seat_takeover_synced")
            logger.info("trunk home %s seat taken over: fragment %d brought up from %d of %d other relays: %s",
                        self.self_relay, f, most, len(self.peers), got)
        else:
            self._record("seat_takeover_sync_pending")
            now = self._clock()
            if now - float(getattr(self, "_seat_pending_logged", 0.0)) >= 5.0:
                self._seat_pending_logged = now
                logger.warning("trunk home %s seat taken over: %d of %d other relays answered for fragment %d; this relay "
                               "answers nothing for it until they do", self.self_relay, most, len(self.peers), f)
        return complete

    def _maybe_sync_adopted_fragment(self, run_id: str, f: int) -> None:
        if not getattr(self, "_dynamic_homes_enabled", False) or not self.peers or self._peer_stub is None:
            return
        if not self.is_home(f):
            return
        if getattr(self, "_seats", None) is not None:
            return                  # seats: the takeover sync is the gate in is_home, nothing to do here
        sync_key = (str(run_id), int(f), int(self._home_map_epoch))
        if f in self._adopt_peer_sync_needed or (
            sync_key not in self._adopt_peer_synced and self.store.trunk_head(run_id, f) is None
        ):
            self._adopt_peer_sync_needed.discard(f)
            self._adopt_peer_synced.add(sync_key)
            self.sync_fragment_from_peers(run_id, f)

    def pull_envelopes(
        self, run_id: str, cursors: Mapping[int, int], *, max_envelopes: int = 0,
        max_bytes: int = 0, allow_peer_sync: bool = False, live_only: bool = False,
    ) -> list[dict]:
        """HOME read for the syncer: ONE page in global seq order over the
        given fragments, each row above its own fragment's cursor, packets
        inline ``[(cls, kind, cid, bytes)]``. Bounded by ``max_envelopes``
        / ``max_bytes``; the caller advances its cursor(s) to the last seq
        it received."""
        self._maybe_refresh_home_map(run_id)
        max_envelopes = int(max_envelopes) or DEFAULT_PULL_MAX_ENVELOPES
        max_bytes = int(max_bytes) or DEFAULT_PULL_MAX_BYTES
        cursors = {int(f): int(c) for f, c in cursors.items()}
        if not (allow_peer_sync and getattr(self, "_dynamic_homes_enabled", False)):
            if getattr(self, "_dynamic_homes_enabled", False) and any(not self.is_home(f) for f in cursors):
                self._maybe_refresh_home_map(run_id, force=True)
            for f in sorted(cursors):
                self._require_home(f)
                self._maybe_sync_adopted_fragment(run_id, f)
        out: list[dict] = []
        used = 0
        head_version: dict[int, int] = {}
        for row in self.store.trunk_env_since_cursors(run_id, cursors, limit=max_envelopes):
            if live_only:
                # The home's live loop (sealed skip_stale_pull): an envelope built for a version below
                # the fragment's COMMITTED head can no longer be merged (that round's record exists).
                # It is returned without its packets, so the home can count it and move its cursor
                # without reading megabytes it would refuse. A replay asks without this flag.
                rf = int(row["fragment_id"])
                if rf not in head_version:
                    hd = self.store.trunk_head(run_id, rf)
                    head_version[rf] = int(hd["version"]) if hd is not None else 0
                if int(row["version"]) < head_version[rf]:
                    self._record("env_pull_stale_headers")
                    self._record("env_pull_stale_bytes_withheld", float(row["nbytes"]))
                    out.append({
                        "seq": row["seq"], "fragment_id": row["fragment_id"], "envelope": row["envelope"],
                        "packets": [], "withheld_bytes": int(row["nbytes"]),
                    })
                    continue
            if out and used + row["nbytes"] > max_bytes:
                break
            packets = []
            complete = True
            for pkt in row["packets"]:
                try:
                    data = self.store.blobs.get(pkt["cid"])
                except (OSError, CorruptBlob):
                    complete = False
                    break
                packets.append((pkt["cls"], pkt["kind"], pkt["cid"], data))
            if not complete:
                # A row whose packets cannot be read: the page STOPS in front
                # of it so the caller's cursor never passes a hole (Review
                # final review #13). Under retention the row is going anyway;
                # otherwise its bytes are gone for good: drop it, loudly, so
                # the next pull moves on instead of stalling forever.
                self._record("env_pull_incomplete")
                head = self.store.trunk_head(run_id, int(row["fragment_id"]))
                retain = int(head["retain_until"]) if head is not None else 0
                if int(row["version"]) >= retain:
                    self.store.trunk_env_drop(run_id, int(row["fragment_id"]), int(row["seq"]))
                    self._record("env_dropped_missing_packets")
                    logger.error(
                        "trunk home %s: envelope seq=%d f=%d node=%d lost its packets (dropped; the box sees late)",
                        self.self_relay, int(row["seq"]), int(row["fragment_id"]), int(row["node_id"]),
                    )
                break
            used += int(row["nbytes"])
            out.append({
                "seq": row["seq"], "fragment_id": row["fragment_id"], "envelope": row["envelope"],
                "packets": packets,
            })
            if any("frame_nbytes" in pkt for pkt in row["packets"]):
                # kept as uploaded (sealed offers_stay_compact): the backlog counted the frames' sizes
                out[-1]["counted_bytes"] = sum(int(pkt.get("frame_nbytes", pkt["nbytes"])) for pkt in row["packets"])
        if out and (self.max_pending_envelopes > 0 or self.max_pending_bytes > 0):
            with self._pending_lock:
                for row in out:
                    pkey = (str(run_id), int(row["fragment_id"]))
                    self._pending_count[pkey] = max(0, self._pending_count.get(pkey, 0) - 1)
                    # a row whose packets were withheld leaves the backlog with the bytes it was counted for
                    nbytes = sum(len(p[3]) for p in row["packets"]) + int(row.get("withheld_bytes", 0))
                    if "counted_bytes" in row:
                        nbytes = int(row["counted_bytes"])
                    self._pending_bytes[pkey] = max(0, self._pending_bytes.get(pkey, 0) - nbytes)
        self._record("env_pulled", float(len(out)))
        return out

    def _collect_offers(self, run_id: str, f: int, below_version: int) -> int:
        """Offers a replicated checkpoint has covered leave the offer table. With the sealed
        ``relay_offer_hold_s`` they are kept that long for the independent checker's copy (bounded by
        ``relay_offer_hold_max_mib``), out of the home's and the learners' sight; without it they are
        deleted at once, as before."""
        hold_s = float(getattr(self, "offer_hold_s", 0) or 0)
        if hold_s <= 0:
            return self.store.trunk_env_collect(run_id, f, below_version)
        out = self.store.trunk_env_collect_held(
            run_id, f, below_version, now=self._clock(), hold_s=hold_s,
            max_bytes=int(getattr(self, "offer_hold_max_bytes", 0) or 0))
        if out["released_over_cap"]:
            self._record("offer_hold_released_over_cap", float(out["released_over_cap"]))
            logger.warning("TRUNK_OFFER_HOLD_OVER_CAP run=%s released=%d held=%d held_bytes=%d cap_bytes=%d: held offers "
                        "were released before relay_offer_hold_s; the independent check cannot replay them unless "
                        "it copied them already", run_id, out["released_over_cap"], out["held"], out["held_bytes"],
                        int(getattr(self, "offer_hold_max_bytes", 0) or 0))
        self.metrics["offer_hold_held"] = float(out["held"])
        self.metrics["offer_hold_held_bytes"] = float(out["held_bytes"])
        return int(out["collected"])

    def retain_until(
        self, run_id: str, fragment_id: int, version: int, *, holder_id: int = 0, term: int = 0,
        token: str = "",
    ) -> dict:
        """HOME retention, gated: only the lease holder, and never past the
        newest checkpoint acknowledged by ``min_replicas`` peers
        (``clamped`` when asked for more, ``checkpoint_required`` when
        there is none). Envelopes with version < the value in force are
        collected; monotone."""
        self._maybe_refresh_home_map(run_id)
        f = int(fragment_id)
        self._require_home(f)
        if int(version) < 0:
            raise TrunkHomeError("malformed retain_until: negative version")
        head = self.store.trunk_head(run_id, f)
        current = int(head["retain_until"]) if head is not None else 0
        refusal = self._lease_refusal(run_id, holder_id, term, token)
        if refusal is not None:
            return {"accepted": False, "reason": refusal, "retain_until": current, "collected": 0,
                    "covered": 0}
        newest = self.store.trunk_checkpoint_newest_replicated(run_id, f, self.min_replicas)
        if newest is None:
            self._record("retain_refused_checkpoint_required")
            return {"accepted": False, "reason": "checkpoint_required", "retain_until": current,
                    "collected": 0, "covered": 0}
        covered = int(newest["version"])
        effective = min(int(version), covered)
        with self._frag_lock(run_id, f):
            value = self.store.trunk_head_retain(run_id, f, effective, self._clock())
            collected = self._collect_offers(run_id, f, value)
        self._record("env_retention_calls")
        reason = "accepted" if effective == int(version) else "clamped"
        if reason == "clamped":
            self._record("retain_clamped")
        return {"accepted": True, "reason": reason, "retain_until": value, "collected": collected,
                "covered": covered}

    # ----------------------------------------------------------- publish --
    @fenced_trunk_write('trunk_commit')
    def publish(
        self, run_id: str, record: Any, blob: bytes | None, *, holder_id: int = 0, token: str = "",
    ) -> dict:
        """HOME commit of version ``record.version`` in one call: the three
        phases below in order under the fragment lock (module docstring).
        Ack: accepted | duplicate | lease_lost | sealed | stale_term |
        version_gap | version_conflict | prev_digest_mismatch |
        blob_mismatch | packets_missing | too_large, with ``outcome`` =
        the durable state of (fragment, version) after the call."""
        self._maybe_refresh_home_map(run_id)
        rec = check_record(record)
        f, v = rec["fragment_id"], rec["version"]
        self._require_home(f)
        blob = bytes(blob or b"")
        if rec["kind"] == UPDATE:
            if not blob or BlobStore.cid_of(blob) != rec["blob_cid"]:
                self._record("publish_refused_blob_mismatch")
                return self._pub_ack(run_id, f, v, False, "blob_mismatch")
        elif blob:
            self._record("publish_refused_blob_mismatch")
            return self._pub_ack(run_id, f, v, False, "blob_mismatch")
        with self._frag_lock(run_id, f):
            refusal = self._placement_refusal(run_id, f, v, rec, holder_id, token)
            if refusal is not None:
                return refusal
            if blob:
                ack = self.put_version_blob(
                    run_id, f, v, rec["blob_cid"], blob, term=rec["term"], holder_id=holder_id,
                    token=token,
                )
                if not ack["accepted"]:
                    return ack
            ack = self.stage_record(run_id, rec, holder_id=holder_id, token=token)
            if not ack["accepted"] or ack["reason"] == "duplicate":
                return ack
            return self.commit_record(run_id, rec, holder_id=holder_id, token=token)

    def put_version_blob(
        self, run_id: str, fragment_id: int, version: int, cid: str, blob: bytes, *, term: int,
        holder_id: int = 0, token: str = "",
    ) -> dict:
        """Phase (1): the version blob durable (fsync) under ``cid``, verified
        by content id. Idempotent. Nothing names it until the record row."""
        self._maybe_refresh_home_map(run_id)
        f, v = int(fragment_id), int(version)
        self._require_home(f)
        blob = bytes(blob)
        if len(blob) > self.max_blob_bytes:
            self._record("publish_refused_too_large")
            return self._pub_ack(run_id, f, v, False, "too_large")
        if not blob or BlobStore.cid_of(blob) != str(cid):
            self._record("publish_refused_blob_mismatch")
            return self._pub_ack(run_id, f, v, False, "blob_mismatch")
        if self._sealed(run_id, f):
            self._record("publish_refused_sealed")
            return self._pub_ack(run_id, f, v, False, "sealed")
        refusal = self._lease_refusal(run_id, holder_id, term, token)
        if refusal is not None:
            return self._pub_ack(run_id, f, v, False, refusal)
        stored = self.store.blobs.put(blob, durable=True)
        if stored != str(cid) or not self.store.blobs.has(stored):
            raise TrunkHomeError("blob did not land under its cid")
        self._record("publish_blobs_put")
        self._record("publish_blob_bytes", float(len(blob)))
        return self._pub_ack(run_id, f, v, True, "accepted")

    def stage_record(self, run_id: str, record: Any, *, holder_id: int = 0, token: str = "") -> dict:
        """Phase (2): the record row fsync'd UNCOMMITTED and invisible. The
        blob (UPDATE) and every contributor's packets must already be at
        the home (``blob_missing`` / ``packets_missing``); placement is
        checked against the head (lease, seal, term, version = head + 1,
        prev_digest). Reason ``staged`` (new row), ``duplicate`` (already
        committed with this hash)."""
        self._maybe_refresh_home_map(run_id)
        rec = check_record(record)
        f, v = rec["fragment_id"], rec["version"]
        self._require_home(f)
        record_json = canonical_json(rec).decode("utf-8")
        record_hash = blake(record_json.encode("utf-8"))
        with self._frag_lock(run_id, f):
            refusal = self._placement_refusal(run_id, f, v, rec, holder_id, token)
            if refusal is not None:
                return refusal
            blob_bytes = 0
            if rec["kind"] == UPDATE:
                try:
                    blob_bytes = len(self.store.blobs.get(rec["blob_cid"]))
                except (OSError, CorruptBlob):
                    self._record("publish_refused_blob_missing")
                    return self._pub_ack(run_id, f, v, False, "blob_missing")
            missing = self._missing_packets(run_id, f, v, rec)
            if missing:
                self._record("publish_refused_packets_missing")
                logger.warning(
                    "trunk home stage refused run=%s f=%d v=%d: packets missing for %s",
                    run_id, f, v, missing,
                )
                return self._pub_ack(run_id, f, v, False, "packets_missing")
            staged = self.store.trunk_version_stage(
                run_id, f, v, term=rec["term"], kind=rec["kind"], digest=rec["digest"],
                prev_digest=rec["prev_digest"], blob_cid=rec["blob_cid"], blob_bytes=blob_bytes,
                record_json=record_json, record_hash=record_hash, now=self._clock(),
            )
        if staged == "staged":
            self._record("publish_staged")
            return self._pub_ack(run_id, f, v, True, "staged")
        self._record(f"publish_{staged}")
        return self._pub_ack(run_id, f, v, staged == "duplicate", staged)

    @fenced_trunk_write('trunk_commit')
    def commit_record(self, run_id: str, record: Any, *, holder_id: int = 0, token: str = "") -> dict:
        """Phase (3): compare-and-swap on (fragment, prev_version = version - 1,
        prev_digest, term) AND the exact unexpired lease (holder, term,
        token), all read in the ONE durable transaction that flips the
        committed flag and swaps the head (and seals a FINAL record). A
        lower or forged term, a lapsed or foreign lease, a moved head, a
        missing or different staged row cannot commit. Idempotent."""
        self._maybe_refresh_home_map(run_id)
        rec = check_record(record)
        f, v = rec["fragment_id"], rec["version"]
        self._require_home(f)
        record_hash = record_hash_of(rec)
        seal = bool(rec.get("final", False))
        with self._frag_lock(run_id, f):
            result = self.store.trunk_version_commit(
                run_id, f, v, digest=rec["digest"], term=rec["term"], now=self._clock(),
                record_hash=record_hash, prev_digest=rec["prev_digest"],
                lease=(int(holder_id), int(rec["term"]), str(token)), seal=seal,
            )
            evicted = 0
            if result == "committed":
                # sealed relay_mirror_evict: the home relay too releases nothing above the newest absolute it
                # holds (without the key: the base commit's release, by keep_blobs alone)
                evicted = self.store.trunk_version_evict_blobs(
                    run_id, f, self.keep_blobs, not_past_absolute=bool(getattr(self, "mirror_evict", False)))
        if result == "committed":
            self._record("publish_committed")
            if seal:
                self._record("fragments_sealed")
                logger.info("trunk home %s: run=%s fragment=%d SEALED at version %d", self.self_relay, run_id, f, v)
            if evicted:
                self._record("publish_blobs_evicted", float(evicted))
            self._enqueue_push(run_id, rec)
            return self._pub_ack(run_id, f, v, True, "accepted")
        self._record(f"publish_{result}")
        return self._pub_ack(run_id, f, v, result == "duplicate", result)

    def stage_and_commit(self, run_id: str, record: Any, *, holder_id: int = 0, token: str = "") -> dict:
        """Phases (2) + (3) under one fragment lock: ``put_record(record,
        committed=True)`` when the blob is already at the home."""
        rec = check_record(record)
        f = rec["fragment_id"]
        self._require_home(f)
        with self._frag_lock(run_id, f):
            ack = self.stage_record(run_id, rec, holder_id=holder_id, token=token)
            if not ack["accepted"] or ack["reason"] == "duplicate":
                return ack
            return self.commit_record(run_id, rec, holder_id=holder_id, token=token)

    def version_state(self, run_id: str, fragment_id: int, version: int) -> dict:
        """Reconcile after a lost reply: the durable outcome of (fragment,
        version) -- absent | uncommitted | committed -- plus the head."""
        state = self._response_state(run_id, int(fragment_id), int(version))
        return {key: state[key] for key in (
            "outcome", "record_hash", "term", "blob_present",
            "head_version", "head_digest", "sealed",
        )}

    def _response_state(self, run_id: str, f: int, v: int) -> dict:
        state = self.store.trunk_public_version_state(run_id, f, v)
        cid = state.pop("blob_cid")
        state["blob_present"] = state["outcome"] != "absent" and (
            not cid or self.store.blobs.has(cid))
        state["current_term"] = max(state.pop("head_term"),
            state.pop("lease_term") if self.is_home(f) else 0)
        return state

    def _placement_refusal(
        self, run_id: str, f: int, v: int, rec: Mapping, holder_id: int, token: str,
    ) -> dict | None:
        """The head-relative checks shared by publish / stage (lock held):
        seal, an already committed row, the lease, version = head + 1,
        prev_digest."""
        head = self.store.trunk_head(run_id, f)
        head_v = int(head["version"]) if head is not None else 0
        existing = self.store.trunk_version_row(run_id, f, v)
        if existing is not None and existing["committed"]:
            if existing["record_hash"] == record_hash_of(rec):
                self._record("publish_duplicates")
                return self._pub_ack(run_id, f, v, True, "duplicate")
            self._record("publish_refused_version_conflict")
            return self._pub_ack(run_id, f, v, False, "version_conflict")
        if head is not None and head["sealed"]:
            self._record("publish_refused_sealed")
            return self._pub_ack(run_id, f, v, False, "sealed")
        refusal = self._lease_refusal(run_id, holder_id, rec["term"], token)
        if refusal is not None:
            return self._pub_ack(run_id, f, v, False, refusal)
        if v != head_v + 1:
            self._record("publish_refused_version_gap")
            return self._pub_ack(run_id, f, v, False, "version_gap")
        if head is not None and head_v > 0 and rec["prev_digest"] != head["digest"]:
            self._record("publish_refused_prev_digest")
            return self._pub_ack(run_id, f, v, False, "prev_digest_mismatch")
        return None

    def _missing_packets(self, run_id: str, f: int, v: int, rec: Mapping) -> list[str]:
        """Contributors whose envelope (for THIS fragment at version v-1) or
        packet bytes are not at the home."""
        missing: list[str] = []
        for c in rec["contributors"]:
            row = self.store.trunk_env_lookup(run_id, offer_id=c["offer_id"])
            router_lag = (row is not None and set(c.get("per_class", {})) == {"router_avg"}
                          and {p["cls"] for p in row["packets"]} == {"router_avg"}
                          and row["version"] == v - 2)
            if (
                row is None or row["fragment_id"] != f or (row["version"] != v - 1 and not router_lag)
                or row["node_id"] != c["node_id"]
            ):
                missing.append(c["offer_id"])
                continue
            for pkt in row["packets"]:
                if not self.store.blobs.has(pkt["cid"]):
                    missing.append(c["offer_id"])
                    break
        return missing

    def _pub_ack(self, run_id: str, f: int, v: int, accepted: bool, reason: str) -> dict:
        state = self._response_state(run_id, f, v)
        return {
            "accepted": bool(accepted), "reason": str(reason),
            "head_version": state["head_version"], "head_digest": state["head_digest"],
            "term": state["current_term"], "outcome": state["outcome"],
            "sealed": state["sealed"],
        }

    # ---------------------------------------------- record push to peers --
    def _enqueue_push(self, run_id: str, rec: Mapping) -> None:
        if not self.push_records or not self.peers or self._peer_stub is None:
            return
        try:
            self._push_queue.put_nowait((run_id, dict(rec)))
        except queue.Full:
            self._record("push_dropped")
            return
        thread = self._push_thread
        if thread is None or not thread.is_alive():
            self._push_thread = _mesh_threads.Thread(
                target=self._push_loop, name="trunk-home-push", daemon=True,
            )
            self._push_thread.start()

    def _push_loop(self) -> None:
        while not self._stop.is_set():
            try:
                run_id, rec = self._push_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            blob = b""
            if rec["blob_cid"]:
                try:
                    blob = self.store.blobs.get(rec["blob_cid"])
                except (OSError, CorruptBlob):
                    blob = b""
            for peer in self.peers:
                try:
                    md = None
                    verifier = getattr(self, "_auth_verifier", None)
                    if verifier is not None:
                        from mesh.runtime.backbone.trunk_auth import RECORD_SIG_HEADER, proofs_with_grants
                        proofs = proofs_with_grants(verifier.proofs_for_records(run_id, [rec]))
                        pkey = f"{int(rec['fragment_id'])}:{int(rec['version'])}"
                        if pkey in proofs:
                            md = [(RECORD_SIG_HEADER, json.dumps(proofs[pkey], sort_keys=True, separators=(",", ":")))]
                    ack = self._stub(peer).TrunkPublishVersion(
                        publish_frames(run_id, rec, blob, phase="mirror"), timeout=self.peer_timeout_s,
                        **({"metadata": md} if md else {}),
                    )
                    if ack.accepted:
                        self._record("push_ok")
                    else:
                        self._record(f"push_refused:{ack.reason}")
                except Exception as exc:  # noqa: BLE001 - pull-through is the safety net
                    self._record("push_failures")
                    logger.warning("trunk home: record push to %s failed: %s", peer, rpc_status(exc))

    def install_mirror_record(self, run_id: str, record: Any, blob: bytes | None) -> dict:
        """A MIRROR installs a record the home committed (push leg or a
        pull): the blob (when carried) under its cid, then the row + head
        in one transaction, only as the next link of the local chain."""
        rec = check_record(record)
        f, v = rec["fragment_id"], rec["version"]
        if self.is_home(f):
            self._record("push_refused_not_mirror")
            return self._pub_ack(run_id, f, v, False, "not_mirror")
        blob = bytes(blob or b"")
        blob_bytes = 0
        held = contextlib.ExitStack()
        if blob:
            if rec["kind"] != UPDATE or BlobStore.cid_of(blob) != rec["blob_cid"]:
                return self._pub_ack(run_id, f, v, False, "blob_mismatch")
            held.enter_context(self.store.blobs.hold(blob))
            blob_bytes = len(blob)
        with held, self._frag_lock(run_id, f):
            result = self.store.trunk_version_install(
                run_id, f, v, term=rec["term"], kind=rec["kind"], digest=rec["digest"],
                prev_digest=rec["prev_digest"], blob_cid=rec["blob_cid"], blob_bytes=blob_bytes,
                record_json=canonical_json(rec).decode("utf-8"), record_hash=record_hash_of(rec),
                now=self._clock(), seal=bool(rec.get("final", False)),
            )
        if result in ("installed", "duplicate"):
            auth = self._auth.get((run_id, f))
            if auth is None or int(auth["version"]) <= v:
                self._auth[(run_id, f)] = {"version": v, "digest": rec["digest"], "synced_at": self._clock(), "ok": True}
        if result == "installed":
            self._record("mirror_records_installed")
            if getattr(self, "mirror_evict", False):
                # sealed relay_mirror_evict: the home relay's own retention, on a mirror's own head
                with self._frag_lock(run_id, f):
                    evicted = self.store.trunk_version_evict_blobs(run_id, f, self.keep_blobs, not_past_absolute=True)
                if evicted:
                    self._record("mirror_blobs_evicted", float(evicted))
            return self._pub_ack(run_id, f, v, True, "installed")
        self._record(f"mirror_install_{result}")
        return self._pub_ack(run_id, f, v, result == "duplicate", result)

    # ------------------------------------------------------------- reads --
    def batch_head(
        self,
        run_id: str,
        fragment_ids: Sequence[int],
        *,
        protocol_revision: int = 0,
        successor_config_sha256: str = "",
    ) -> dict[int, dict]:
        """Return head metadata for many fragments in one call with per-home fault isolation.

        Local fragments are served directly; remote fragments are grouped by home endpoint
        and fetched concurrently (one batched peer RPC per peer home under successor
        protocol_revision, with fallback to per-fragment TrunkHead on UNIMPLEMENTED).
        An unreachable peer home never fails the batch for local or healthy-peer fragments."""
        from concurrent.futures import ThreadPoolExecutor

        out: dict[int, dict] = {}
        local_fids: list[int] = []
        by_peer: dict[str, list[int]] = {}
        for fid in fragment_ids:
            f = int(fid)
            if self.is_home(f):
                local_fids.append(f)
            else:
                by_peer.setdefault(self.home_of(f), []).append(f)

        for f in local_fids:
            try:
                out[f] = self._guarded_head(run_id, f)
            except Exception:
                self._record("batch_head_local_errors")

        def _query_peer(peer_ep: str, fids: list[int]) -> dict[int, dict]:
            peer_out: dict[int, dict] = {}
            if protocol_revision:
                stub = self._stub(peer_ep)
                try:
                    resp = stub.TrunkBatchHead(
                        pb.TrunkBatchHeadRequest(
                            run_id=run_id,
                            fragment_ids=fids,
                            protocol_revision=int(protocol_revision),
                            successor_config_sha256=str(successor_config_sha256),
                        ),
                        timeout=self.peer_timeout_s,
                    )
                    for entry in resp.entries:
                        r = entry.head
                        peer_out[int(entry.fragment_id)] = {
                            field.name: getattr(r, field.name) for field in r.DESCRIPTOR.fields
                        }
                    return peer_out
                except Exception as exc:
                    code = exc.code() if hasattr(exc, "code") else None
                    if code == grpc.StatusCode.UNIMPLEMENTED:
                        for f in fids:
                            try:
                                resp = stub.TrunkHead(
                                    pb.TrunkHeadRequest(
                                        run_id=run_id,
                                        fragment_id=f,
                                        protocol_revision=int(protocol_revision),
                                        successor_config_sha256=str(successor_config_sha256),
                                    ),
                                    timeout=self.peer_timeout_s,
                                )
                                peer_out[f] = {
                                    field.name: getattr(resp, field.name) for field in resp.DESCRIPTOR.fields
                                }
                            except Exception:
                                self._record("batch_head_peer_errors")
                        return peer_out
                    self._record("batch_head_peer_errors")
                    return peer_out
            for f in fids:
                try:
                    self._mirror_sync(run_id, f)
                    peer_out[f] = self._guarded_head(run_id, f)
                except Exception:
                    self._record("batch_head_peer_errors")
            return peer_out

        if by_peer:
            if len(by_peer) == 1:
                peer_ep, fids = next(iter(by_peer.items()))
                out.update(_query_peer(peer_ep, fids))
            else:
                workers = min(len(by_peer), 8)
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="trunk-batch-head") as pool:
                    futs = {pool.submit(_query_peer, ep, fids): ep for ep, fids in by_peer.items()}
                    for fut in futs:
                        try:
                            out.update(fut.result())
                        except Exception:
                            self._record("batch_head_peer_errors")
        self._record("batch_head_calls")
        return out

    def head(self, run_id: str, fragment_id: int, *, protocol_revision: int = 0,
             successor_config_sha256: str = "", stale_if_home_silent: bool = False) -> dict:
        self._maybe_refresh_home_map(run_id)
        f = int(fragment_id)
        if protocol_revision and not self.is_home(f):
            # Profile identity belongs to the active syncer lease, never the
            # mirror's environment or a cached version record.
            if self.stale_head_when_home_silent and stale_if_home_silent:
                # the run seals the rule AND this caller asked for it (a learner whose start check ran
                # by the majority rule): every other caller gets what it always got
                return self._head_through_home_or_stale(run_id, f, protocol_revision, successor_config_sha256)
            response = self._stub(self.home_of(f)).TrunkHead(pb.TrunkHeadRequest(
                run_id=run_id, fragment_id=f, protocol_revision=protocol_revision,
                successor_config_sha256=successor_config_sha256), timeout=self.peer_timeout_s)
            return {field.name: getattr(response, field.name) for field in response.DESCRIPTOR.fields}
        if not self.is_home(f):
            self._mirror_sync(run_id, f)
        else:
            self._maybe_sync_adopted_fragment(run_id, f)
        return self._guarded_head(run_id, f)

    # Set by the relay when the run seals legacy_trunk_home.outage.start_relay_majority. False (every
    # other run): a head asked with a protocol revision for a fragment whose home is another relay is
    # forwarded to that relay with the peer timeout and its failure leaves the handler as an exception.
    stale_head_when_home_silent = False
    # The call metadata key by which a reader asks for such an answer (mesh/runtime/backbone/trunk_transport.py
    # sends it on a transport whose start check ran by the majority rule). A reader that does not send it
    # (a trunk home, a learner of another run, any older client) is answered as before, key or no key.
    STALE_HEAD_OK_METADATA = "x-mesh-trunk-stale-head-ok"
    # With the key: what the forward may cost, and for how long a relay that did not answer it is not
    # asked again by head requests (each of them is then answered at once from what this relay holds).
    HOME_SILENT_FORWARD_BOUND_S = 3.0
    HOME_SILENT_REMEMBER_S = 5.0

    def _head_through_home_or_stale(self, run_id: str, f: int, protocol_revision: int,
                                    successor_config_sha256: str) -> dict:
        """Sealed outage.start_relay_majority. The head of a fragment whose home is another relay, asked
        with a protocol revision: the home relay's own answer when it gives one within a short bound.
        When it does not ANSWER (UNAVAILABLE or DEADLINE_EXCEEDED, nothing else): what this relay holds
        as a mirror, marked ``stale`` and with NO profile identity (``successor_config_sha256`` empty,
        ``is_home`` false): this relay cannot vouch for the home's lease, and a reader must never take
        such an answer as fresh. Any other failure of the forward leaves as before."""
        home = self.home_of(f)
        silent = self.__dict__.setdefault("_home_silent_until", {})
        now = time.monotonic()
        if now >= float(silent.get(home, 0.0)):
            try:
                response = self._stub(home).TrunkHead(pb.TrunkHeadRequest(
                    run_id=run_id, fragment_id=f, protocol_revision=protocol_revision,
                    successor_config_sha256=successor_config_sha256),
                    timeout=max(.01, min(float(self.peer_timeout_s), self.HOME_SILENT_FORWARD_BOUND_S)))
                silent.pop(home, None)
                return {field.name: getattr(response, field.name) for field in response.DESCRIPTOR.fields}
            except grpc.RpcError as exc:
                code = exc.code() if hasattr(exc, "code") else None
                if code not in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                    raise
                if home not in silent:
                    logger.warning("trunk home: TRUNK_HEAD_HOME_SILENT %s did not answer a head read (%s); "
                                   "its fragments are answered stale from this mirror until it answers",
                                   home, rpc_status(exc))
                silent[home] = time.monotonic() + self.HOME_SILENT_REMEMBER_S
        self._record("head_home_silent_stale_answers")
        head = dict(self._guarded_head(run_id, f))
        head["stale"] = True
        head["is_home"] = False
        head["successor_config_sha256"] = ""
        return head

    def _head_dict(self, run_id: str, f: int) -> dict:
        row, lease = self.store.trunk_public_head(run_id, f)
        if not self.is_home(f):
            lease = None
        version = int(row["version"]) if row is not None else 0
        term = max(int(row["term"]) if row is not None else 0,
                   int(lease["term"]) if lease is not None else 0)
        out = {
            "known": row is not None and version > 0,
            "version": version,
            "digest": str(row["digest"]) if row is not None else "",
            "term": term,
            "retain_until": int(row["retain_until"]) if row is not None else 0,
            "home": self.home_of(f), "is_home": self.is_home(f),
            "sealed": bool(row["sealed"]) if row is not None else False,
            "stale": False, "authoritative_version": version, "synced_age_s": 0.0,
        }
        # Expiry is a liveness event, not a protocol downgrade. Keep the last
        # lease-holder-declared identity until its replacement lease is granted.
        active = lease is not None
        out['protocol_revision'] = 2
        out['successor_config_sha256'] = (str(lease.get('successor_config_sha256', ''))
            if active and int(lease.get('protocol_revision', 0)) == 2 else '')
        if not self.is_home(f):
            auth = self._auth.get((run_id, f))
            if auth is None:
                out["stale"] = True
                out["authoritative_version"] = version
            else:
                out["stale"] = not bool(auth["ok"])
                out["authoritative_version"] = max(version, int(auth["version"]))
                out["synced_age_s"] = max(0.0, self._clock() - float(auth["synced_at"]))
        return out

    def _guarded_head(self, run_id: str, f: int) -> dict:
        """The head a MIRROR may answer: monotone per fragment unless the
        home confirmed a rollback (a fresh sync). A stale answer below the
        highest head this relay already served is refused."""
        head = self._head_dict(run_id, f)
        if self.is_home(f):
            return head
        key = (run_id, f)
        high = self._served_high.get(key, 0)
        if head["version"] < high and head["stale"]:
            self._record("mirror_regression_refusals")
            raise MirrorRegressed(
                f"mirror holds fragment {f} at {head['version']} below the {high} it served and "
                "the home is unreachable"
            )
        self._served_high[key] = max(high, int(head["version"])) if head["version"] >= high else int(head["version"])
        return head

    # Set by the relay under a sealed relay tier policy; False keeps both head reads of a fetch.
    single_head_check = False

    def records_since(
        self, run_id: str, fragment_id: int, since_version: int, *, limit: int = 0,
        include_blobs: bool = False, allow_peer_sync: bool = False,
    ) -> tuple[list[dict], dict]:
        """(records, head) -- committed records with version > since, each
        ``{record, record_hash, version, kind, blob_cid, blob_available,
        blob_bytes, blob}`` (``blob`` None unless include_blobs and
        available). Mirrors sync from the home first (rate-limited)."""
        f = int(fragment_id)
        limit = int(limit) or DEFAULT_FETCH_MAX_RECORDS
        if not allow_peer_sync:
            if not self.is_home(f):
                self._mirror_sync(run_id, f)
                if not self.single_head_check:
                    self._guarded_head(run_id, f)      # refuse a regressed stale chain before serving rows
                # single_head_check: the same refusal comes from the head read after the rows, below,
                # before anything is returned; a mirror then reads the head once per fetch, not twice.
            else:
                self._maybe_sync_adopted_fragment(run_id, f)
        rows = self.store.trunk_public_versions_since(run_id, f, int(since_version), limit=limit)
        out: list[dict] = []
        for row in rows:
            blob = None
            available = bool(row["blob_cid"]) and row["blob_retained"]
            if available and include_blobs:
                blob = self._blob_bytes(run_id, f, row["blob_cid"])
                available = blob is not None
            elif available:
                available = self.store.blobs.has(row["blob_cid"]) or not self.is_home(f)
            out.append({
                "record": json.loads(row["record_json"]), "record_hash": row["record_hash"],
                "version": row["version"], "kind": row["kind"], "blob_cid": row["blob_cid"],
                "blob_available": bool(available), "blob_bytes": int(row["blob_bytes"]),
                "blob": blob,
            })
        self._record("records_served", float(len(out)))
        return out, self._guarded_head(run_id, f)

    def get_blob(self, run_id: str, cid: str) -> bytes | None:
        """Bytes of a CID a trunk-home row of this run names (a retained
        version blob, an absolute, a checkpoint payload; packets at the home
        only). Mirrors pull version blobs / absolutes / checkpoint payloads
        through from the fragment's home on a local miss."""
        named = self.store.trunk_home_names_cid(run_id, cid)
        if named is None:
            return None
        f = int(named["fragment_id"])
        if named["kind"] == "packet" and not self.is_home(f):
            return None
        return self._blob_bytes(run_id, f, cid)

    def _blob_bytes(self, run_id: str, f: int, cid: str) -> bytes | None:
        try:
            return self.store.blobs.get(cid)
        except (OSError, CorruptBlob):
            pass
        if self.is_home(f):
            if getattr(self, "_dynamic_homes_enabled", False) and self.peers and self._peer_stub is not None:
                for peer in self.peers:
                    try:
                        data = collect_blob_chunks(
                            self._stub(peer).TrunkHomeFetchBlob(
                                pb.TrunkBlobRequest(run_id=run_id, cid=cid),
                                timeout=min(float(self.peer_timeout_s), 20.0),
                            ),
                            cid,
                        )
                        self.store.blobs.put(data)
                        return data
                    except Exception:  # noqa: BLE001
                        continue
            self._record("blob_misses")
            return None
        return self._pull_blob(run_id, f, cid)

    # --------------------------------------------------------- absolutes --
    def put_absolute(
        self, run_id: str, fragment_id: int, version: int, digest: str, blob: bytes,
        *, term: int, replicate: bool = True, from_peer: bool = False, holder_id: int = 0,
        token: str = "", auth_md: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        """An absolute ``Pub_p(version)`` (bf16 bytes) from the home syncer
        (or a replica leg from the home). Stored under its cid (durable),
        in the static plane too when configured, then fanned out to the
        peers when ``replicate``. ``auth_md`` is the home syncer's verified
        signed header; it rides every replica leg so a peer authenticates
        the copy against the registered home key."""
        f = int(fragment_id)
        if not from_peer:
            self._require_home(f)
        blob = bytes(blob)
        if not blob or not str(digest):
            raise TrunkHomeError("malformed absolute: empty blob or digest")
        if len(blob) > self.max_blob_bytes:
            self._record("absolute_refused_too_large")
            return {"accepted": False, "reason": "too_large", "cid": "", "replicas": 0}
        if not from_peer:
            refusal = self._lease_refusal(run_id, holder_id, term, token)
            if refusal is not None:
                return {"accepted": False, "reason": refusal, "cid": "", "replicas": 0}
        elif int(term) < self.current_term(run_id, f):
            self._record("absolute_refused_stale_term")
            return {"accepted": False, "reason": "stale_term", "cid": "", "replicas": 0}
        cid = self._store_absolute(run_id, f, int(version), str(digest), blob, int(term))
        if replicate and not from_peer and self.peers:
            self._enqueue_replication((
                "absolute", run_id, f, int(version), str(digest), cid, int(term),
                int(holder_id), list(auth_md or ()),
            ))
        return {"accepted": True, "reason": "accepted", "cid": cid, "replicas": 0}

    def _store_absolute(self, run_id: str, f: int, version: int, digest: str, blob: bytes, term: int) -> str:
        with self.store.blobs.hold(blob, durable=True) as cid:
            plane = self._plane(run_id)
            if plane is not None:
                try:
                    plane.put(blob)
                except (OSError, TrunkStateError) as exc:
                    logger.warning("trunk home: static plane write failed: %s", exc)
                    self._record("absolute_static_failures")
            with self._frag_lock(run_id, f):
                self.store.trunk_absolute_put(
                    run_id, f, version, digest=digest, cid=cid, term=term, nbytes=len(blob),
                    now=self._clock(),
                )
                self.store.trunk_absolute_evict(run_id, f, self.keep_absolutes)
        self._record("absolutes_stored")
        self._record("absolute_bytes", float(len(blob)))
        return cid

    def _store_absolute_from_cid(
        self, run_id: str, f: int, version: int, digest: str, cid: str, nbytes: int, term: int
    ) -> str:
        """Register an already-durable BlobStore ``cid`` as the fragment's absolute
        without materializing the full blob into RAM."""
        with self.store.blobs.hold_cid(cid):
            plane = self._plane(run_id)
            if plane is not None and not plane.has(cid):
                try:
                    plane.put(self.store.blobs.get(cid))
                except (OSError, CorruptBlob, TrunkStateError) as exc:
                    logger.warning("trunk home: static plane write failed: %s", exc)
                    self._record("absolute_static_failures")
            with self._frag_lock(run_id, f):
                self.store.trunk_absolute_put(
                    run_id, f, version, digest=digest, cid=cid, term=term, nbytes=int(nbytes),
                    now=self._clock(),
                )
                self.store.trunk_absolute_evict(run_id, f, self.keep_absolutes)
        self._record("absolutes_stored")
        self._record("absolute_bytes", float(nbytes))
        return cid

    def absolute(
        self, run_id: str, fragment_id: int, version: int | None, *, want_payload: bool = True,
        compose: bool = False,
    ) -> dict | None:
        """The newest absolute with version <= ``version`` (None = newest):
        ``{version, digest, cid, term, nbytes, url, blob}``; mirrors ask the
        home whether it holds a newer one and pull it through. With
        ``compose`` (the sealed ``install_on_turn``) and a named ``version``
        the relay brings that absolute forward to exactly ``version`` with
        the published blobs it still holds, stores the result as the
        fragment's absolute of that version, and serves it."""
        f = int(fragment_id)
        if not self.is_home(f):
            self._pull_absolute(run_id, f, version)
        row = self.store.trunk_absolute_newest(run_id, f, version)
        if compose and version is not None and row is not None and int(row["version"]) < int(version):
            composed = self._compose_absolute(run_id, f, int(version))
            if composed is not None:
                row = composed
        if row is None:
            return None
        blob = None
        if want_payload:
            blob = self._absolute_bytes(run_id, f, row["cid"])
            if blob is None:
                self._record("absolute_blob_missing")
                return None
        url = ""
        plane = self._plane(run_id)
        if plane is not None and plane.has(row["cid"]):
            try:
                url = plane.url_for(row["cid"], base_url=trunk_base_url())
            except TrunkStateError:
                url = ""
        self._record("absolutes_served")
        return {**row, "url": url, "blob": blob}

    def _compose_absolute(self, run_id: str, f: int, version: int) -> dict | None:
        """``Pub(version)`` from the newest absolute at or below it and the
        blobs of the versions in between, applied with the SAME install
        contract the homes and the learners run (``trunk_syncer.install``),
        so the bytes are the sequential result. One composition per
        (fragment, version) at a time; the result is stored like any other
        absolute, so later requests are plain reads and the next composition
        starts from it. None (the caller serves the older absolute, as
        without this) when a blob in between is no longer held, the gap
        exceeds the blob retention, or the base is not a single bf16 vector.
        A learner recomputes the digest of what it installs against the
        signed record, so a wrong composition can only be refused, never
        installed."""
        key = ("compose_absolute", run_id, int(f), int(version))
        t_compose0 = time.monotonic()
        if not self._single_flight(key, 0.0):
            row = self.store.trunk_absolute_newest(run_id, f, version)
            return row if row is not None and int(row["version"]) == int(version) else None
        try:
            row = self.store.trunk_absolute_newest(run_id, f, version)
            if row is None:
                return None
            base_v = int(row["version"])
            if base_v == int(version):
                return row
            gap = int(version) - base_v
            if gap > max(1, int(self.keep_blobs)):
                self._record("absolute_compose_gap_too_large")
                return None
            items, _head = self.records_since(run_id, f, base_v, limit=gap, include_blobs=True)
            if len(items) != gap or any(int(it["version"]) != base_v + i + 1 for i, it in enumerate(items)):
                self._record("absolute_compose_records_missing")
                return None
            if any(str(it["blob_cid"] or "") and it["blob"] is None for it in items):
                self._record("absolute_compose_blob_missing")
                return None
            base = self._absolute_bytes(run_id, f, row["cid"])
            if base is None:
                self._record("absolute_compose_base_missing")
                return None
            import torch
            from mesh.runtime.trunk_client import STATE_MAGIC, decode_state_blob, encode_state_blob
            from mesh.runtime.trunk_syncer.install import install

            if base[:4] == STATE_MAGIC:
                _fid, tensors = decode_state_blob(base)
                if len(tensors) != 1:
                    self._record("absolute_compose_unsupported_layout")
                    return None
                name, pub = next(iter(tensors.items()))
                pub = pub.reshape(-1)
            else:
                name = ""                      # raw bf16 bytes of the flat vector: answered in the same form
                pub = torch.frombuffer(bytearray(base), dtype=torch.bfloat16)
            for it in items:
                if it["blob"]:
                    pub = install(pub, bytes(it["blob"]))
            last = items[-1]["record"]
            if name:
                out = encode_state_blob(int(f), {str(name): pub})
            else:
                out = pub.contiguous().reshape(-1).view(torch.int16).numpy().astype("<i2").tobytes()
            self._store_absolute(
                run_id, f, int(version), str(last["digest"]), out, int(last.get("term", row["term"]) or row["term"]),
            )
            self._record("absolutes_composed")
            self._record("absolute_compose_blobs", float(sum(1 for it in items if it["blob"])))
            self._record("absolute_compose_seconds", float(time.monotonic() - t_compose0))
            self._record("absolute_compose_bytes", float(len(out)))
            composed = self.store.trunk_absolute_newest(run_id, f, version)
            return composed if composed is not None and int(composed["version"]) == int(version) else None
        except Exception as exc:  # noqa: BLE001 - never worse than serving the older absolute
            self._record("absolute_compose_failures")
            logger.warning("trunk home: composing absolute f=%d v=%d failed: %s", int(f), int(version), exc)
            return None
        finally:
            self._single_flight_done(key)

    def _absolute_bytes(self, run_id: str, f: int, cid: str) -> bytes | None:
        try:
            return self.store.blobs.get(cid)
        except (OSError, CorruptBlob):
            pass
        plane = self._plane(run_id)
        if plane is not None and plane.has(cid):
            try:
                return plane.get(cid)
            except (OSError, TrunkStateError):
                pass
        if self.is_home(f):
            return None
        return self._pull_blob(run_id, f, cid)

    # ------------------------------------------------------- checkpoints --
    def _peer_copy_fence_term(self, run_id: str, fragment_id: int) -> int:
        """The term a checkpoint handed over by ANOTHER RELAY is compared with: what ``current_term``
        answers (the head's term, and at the relay the fragment is homed on the lease term too), read
        without asking whether this relay's seat is ready. The copy from peers IS the step that makes
        a taken-over seat ready (``_seat_ready`` -> ``_seat_takeover_sync`` ->
        ``sync_fragment_from_peers``): asking the seat gate from inside it made the thread wait on
        its own flight. A checkpoint of a lower term than this is refused exactly as before."""
        head = self.store.trunk_head(run_id, int(fragment_id))
        term = int(head["term"]) if head is not None else 0
        if self._home_by_name(int(fragment_id)):
            lease = self.store.trunk_lease_load(run_id)
            if lease is not None:
                term = max(term, int(lease["term"]))
        return term

    def _peer_checkpoint_not_authentic(
        self, run_id: str, c: Mapping[str, Any], manifest: Sequence[Mapping[str, Any]],
        auth_md: Sequence[tuple[str, str]] | None,
    ) -> str:
        """Why a checkpoint that came from ANOTHER RELAY (pushed as a replica, copied at takeover,
        pulled through by a mirror) is not stored, or "" when it may be.

        A relay is trusted to be available, not to say who wrote something, and that holds between
        relays. Where trunk signatures are required, the statement that travels with the checkpoint
        must verify against the registered home keys over exactly this row and these payload ids,
        by the function a home uses on what it reads back
        (``trunk_auth.verify_stored_checkpoint_statement``: no second check, so what this relay
        stores is what a home will load). A checkpoint that fails is not stored: the authentic one
        this relay already holds stays its newest, instead of every honest relay holding what one
        compromised relay made up. Without a verifier, or with signatures not required (the legacy
        default), nothing is demanded."""
        verifier = getattr(self, "_auth_verifier", None)
        if verifier is None or not bool(getattr(verifier, "require_auth", False)):
            return ""
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError, verify_stored_checkpoint_statement

        try:
            verify_stored_checkpoint_statement(
                checkpoint_statement(auth_md), run_id=str(run_id),
                home_pubkeys=getattr(verifier, "home_pubkeys", None) or {}, ckpt=c,
                payload_cids={str(item["name"]): str(item["cid"]) for item in manifest},
            )
        except TrunkAuthError as exc:
            self._record("checkpoint_refused_not_authentic")
            logger.error(
                "trunk home %s: a relay handed over a checkpoint of run %s fragment %s version %s that no "
                "registered home signed; not stored: %s", self.self_relay, run_id, c.get("fragment_id"),
                c.get("version"), exc)
            return str(exc) or "not_authentic"
        return ""

    def put_checkpoint(
        self, run_id: str, ckpt: Any, payloads: Mapping[str, bytes], *, replicate: bool = True,
        from_peer: bool = False, holder_id: int = 0, token: str = "",
        auth_md: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        """Replicated checkpoint (section 4.6): payloads ``{pub, u, [r],
        controller}`` verified against the checkpoint's cids, stored
        durable; the ``pub`` payload is registered as the fragment's
        absolute at ``ckpt.version`` with ``ckpt.digest``. At the home only
        the lease holder may put one; the home fans the same frames out to
        every peer and records how many acknowledged (``replicas`` -- the
        retention ceiling is the newest checkpoint with enough of them)."""
        self._maybe_refresh_home_map(run_id)
        c = check_checkpoint(ckpt)
        f = c["fragment_id"]
        if not from_peer:
            self._require_home(f)
            refusal = self._lease_refusal(run_id, holder_id, c["term"], token)
            if refusal is not None:
                return self._ckpt_ack(False, refusal)
        elif c["term"] < self._peer_copy_fence_term(run_id, f):
            self._record("checkpoint_refused_stale_term")
            return self._ckpt_ack(False, "stale_term")
        manifest: list[dict] = []
        total = 0
        for name in PAYLOAD_NAMES:
            cid = c[f"{name}_cid"]
            data = payloads.get(name)
            if not cid:
                if data:
                    return self._ckpt_ack(False, "payload_mismatch")
                continue
            if data is None:
                self._record("checkpoint_refused_payload_missing")
                return self._ckpt_ack(False, "payload_missing")
            data = bytes(data)
            if BlobStore.cid_of(data) != cid:
                self._record("checkpoint_refused_payload_mismatch")
                return self._ckpt_ack(False, "payload_mismatch")
            total += len(data)
            manifest.append({"name": name, "cid": cid, "nbytes": len(data)})
        if set(payloads) - set(PAYLOAD_NAMES):
            return self._ckpt_ack(False, "payload_mismatch")
        if total > self.max_blob_bytes:
            return self._ckpt_ack(False, "too_large")
        if total > self.max_checkpoint_bytes:
            return self._ckpt_ack(False, "too_large")
        if from_peer and self._peer_checkpoint_not_authentic(run_id, c, manifest, auth_md):
            return self._ckpt_ack(False, "not_authentic")
        with contextlib.ExitStack() as held:
            # Held until the row naming them commits (no collect in between).
            for item in manifest:
                held.enter_context(self.store.blobs.hold(bytes(payloads[item["name"]]), durable=True))
            with self._frag_lock(run_id, f):
                self.store.trunk_checkpoint_put(
                    run_id, f, c["version"], term=c["term"],
                    checkpoint_json=canonical_json(c).decode("utf-8"), payloads=manifest,
                    now=self._clock(), content_auth=checkpoint_statement(auth_md),
                )
                held.close()
                if c["pub_cid"]:
                    self._store_absolute(run_id, f, c["version"], c["digest"], bytes(payloads["pub"]), c["term"])
                self.store.trunk_checkpoint_evict(run_id, f, self.keep_checkpoints)
                if from_peer:
                    self._collect_offers(run_id, f, int(c["version"]))
        self._record("checkpoints_stored")
        self._record("checkpoint_bytes", float(total))
        # Replication is asynchronous: the ack never waits on a peer; the
        # syncer polls TrunkCheckpointState for replicas >= required.
        key = (run_id, f, int(c["version"]))
        repl_budget = _cb.cache_budget_bytes("trunk_repl_state")
        if replicate and not from_peer and self.peers:
            st = {"replicas": 0, "required": self.min_replicas, "replication": "pending",
                  "errors": []}
            with self._repl_lock:
                self._repl_state.put_sized(key, st, _cb.estimate_bytes(key) + _cb.estimate_bytes(st), max_bytes=repl_budget)
            self._enqueue_replication(("ckpt", run_id, c, manifest, int(holder_id), list(auth_md or ())))
            return self._ckpt_ack(True, "accepted", replicas=0, errors=(), replication="pending",
                                  required=self.min_replicas)
        st = {"replicas": 0, "required": self.min_replicas, "replication": "none",
              "errors": []}
        with self._repl_lock:
            self._repl_state.put_sized(key, st, _cb.estimate_bytes(key) + _cb.estimate_bytes(st), max_bytes=repl_budget)
        return self._ckpt_ack(True, "accepted", replicas=0, errors=(),
                              replication="none" if not self.peers or from_peer else "done",
                              required=self.min_replicas)

    def put_checkpoint_from_blobs(
        self,
        run_id: str,
        ckpt: Any,
        manifest: Sequence[Mapping[str, Any]],
        *,
        replicate: bool = True,
        from_peer: bool = False,
        holder_id: int = 0,
        token: str = "",
        auth_md: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        """Commit a replicated checkpoint whose verified payloads are already stored
        durable in ``self.store.blobs`` (streamed straight to disk without buffering
        multi-hundred-MiB bytes in RAM).
        """
        self._maybe_refresh_home_map(run_id)
        c = check_checkpoint(ckpt)
        f = c["fragment_id"]
        if not from_peer:
            self._require_home(f)
            refusal = self._lease_refusal(run_id, holder_id, c["term"], token)
            if refusal is not None:
                return self._ckpt_ack(False, refusal)
        elif c["term"] < self._peer_copy_fence_term(run_id, f):
            self._record("checkpoint_refused_stale_term")
            return self._ckpt_ack(False, "stale_term")
        by_name: dict[str, dict[str, Any]] = {}
        for item in manifest:
            nm = str(item["name"])
            if nm in by_name or nm not in PAYLOAD_NAMES:
                return self._ckpt_ack(False, "payload_mismatch")
            by_name[nm] = {"name": nm, "cid": str(item["cid"]), "nbytes": int(item["nbytes"])}
        ordered_manifest: list[dict[str, Any]] = []
        total = 0
        for name in PAYLOAD_NAMES:
            cid = c[f"{name}_cid"]
            item = by_name.get(name)
            if not cid:
                if item is not None:
                    return self._ckpt_ack(False, "payload_mismatch")
                continue
            if item is None:
                self._record("checkpoint_refused_payload_missing")
                return self._ckpt_ack(False, "payload_missing")
            if item["cid"] != cid:
                self._record("checkpoint_refused_payload_mismatch")
                return self._ckpt_ack(False, "payload_mismatch")
            if not self.store.blobs.has(cid):
                self._record("checkpoint_refused_payload_missing")
                return self._ckpt_ack(False, "payload_missing")
            total += int(item["nbytes"])
            ordered_manifest.append(item)
        if total > self.max_blob_bytes or total > self.max_checkpoint_bytes:
            return self._ckpt_ack(False, "too_large")
        if from_peer and self._peer_checkpoint_not_authentic(run_id, c, ordered_manifest, auth_md):
            return self._ckpt_ack(False, "not_authentic")
        with contextlib.ExitStack() as held:
            for item in ordered_manifest:
                held.enter_context(self.store.blobs.hold_cid(item["cid"]))
            with self._frag_lock(run_id, f):
                self.store.trunk_checkpoint_put(
                    run_id, f, c["version"], term=c["term"],
                    checkpoint_json=canonical_json(c).decode("utf-8"), payloads=ordered_manifest,
                    now=self._clock(), content_auth=checkpoint_statement(auth_md),
                )
                held.close()
                if c["pub_cid"]:
                    pub_item = by_name["pub"]
                    self._store_absolute_from_cid(
                        run_id, f, c["version"], c["digest"], pub_item["cid"], pub_item["nbytes"], c["term"],
                    )
                self.store.trunk_checkpoint_evict(run_id, f, self.keep_checkpoints)
                if from_peer:
                    self._collect_offers(run_id, f, int(c["version"]))
        self._record("checkpoints_stored")
        self._record("checkpoint_bytes", float(total))
        key = (run_id, f, int(c["version"]))
        repl_budget = _cb.cache_budget_bytes("trunk_repl_state")
        if replicate and not from_peer and self.peers:
            st = {"replicas": 0, "required": self.min_replicas, "replication": "pending",
                  "errors": []}
            with self._repl_lock:
                self._repl_state.put_sized(key, st, _cb.estimate_bytes(key) + _cb.estimate_bytes(st), max_bytes=repl_budget)
            self._enqueue_replication((
                "ckpt", run_id, c, ordered_manifest, int(holder_id), list(auth_md or ()),
            ))
            return self._ckpt_ack(True, "accepted", replicas=0, errors=(), replication="pending",
                                  required=self.min_replicas)
        st = {"replicas": 0, "required": self.min_replicas, "replication": "none",
              "errors": []}
        with self._repl_lock:
            self._repl_state.put_sized(key, st, _cb.estimate_bytes(key) + _cb.estimate_bytes(st), max_bytes=repl_budget)
        return self._ckpt_ack(True, "accepted", replicas=0, errors=(),
                              replication="none" if not self.peers or from_peer else "done",
                              required=self.min_replicas)

    @staticmethod
    def _ckpt_ack(accepted: bool, reason: str, *, replicas: int = 0, errors: Sequence[str] = (),
                  replication: str = "none", required: int = 0) -> dict:
        return {
            "accepted": bool(accepted), "reason": str(reason), "replicas": int(replicas),
            "replica_errors": list(errors), "replication": str(replication), "required": int(required),
        }

    def checkpoint_state(self, run_id: str, fragment_id: int, version: int | None) -> dict:
        """Replication state of a checkpoint (the newest when version is
        None): ``{stored, version, replicas, required, replication, errors}``
        with replication pending | done | partial | none | absent."""
        f = int(fragment_id)
        if self.is_home(f):
            self._maybe_sync_adopted_fragment(run_id, f)
        row = self.store.trunk_checkpoint_get(run_id, f, version)
        if row is None:
            return {"stored": False, "version": -1 if version is None else int(version), "replicas": 0,
                    "required": self.min_replicas, "replication": "absent", "replica_errors": []}
        v = int(row["version"])
        with self._repl_lock:
            state = dict(self._repl_state.get((run_id, f, v), {}))
        replicas = max(int(row.get("replicas", 0)), int(state.get("replicas", 0)))
        required = int(state.get("required", self.min_replicas))
        replication = str(state.get("replication", "done" if replicas >= required else "partial"))
        if replication == "pending" and replicas >= required and required > 0:
            replication = "done"
        return {"stored": True, "version": v, "replicas": replicas, "required": required,
                "replication": replication, "replica_errors": list(state.get("errors", []))}

    # -------------------------------------------- async replication worker --
    def _enqueue_replication(self, item: tuple) -> None:
        try:
            self._repl_queue.put_nowait(item)
        except queue.Full:
            self._record("replication_dropped")
            return
        thread = self._repl_thread
        if thread is None or not thread.is_alive():
            self._repl_thread = _mesh_threads.Thread(
                target=self._replication_loop, name="trunk-home-replicate", daemon=True,
            )
            self._repl_thread.start()

    def _replication_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._repl_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                if item[0] == "ckpt":
                    _kind, run_id, c, manifest, holder_id, auth_md = item
                    with contextlib.ExitStack() as held:
                        missing = False
                        for m in manifest:
                            held.enter_context(self.store.blobs.hold_cid(m["cid"]))
                            if not self.store.blobs.has(m["cid"]):
                                missing = True
                                break
                        if missing:
                            self._record("replication_payload_missing")
                            continue
                        if "_replicate_checkpoint" in self.__dict__:
                            payloads = {m["name"]: self.store.blobs.get(m["cid"]) for m in manifest}
                            ok, errors = self._replicate_checkpoint(run_id, c, payloads)
                        else:
                            ok, errors = self._replicate_checkpoint_from_blobs(
                                run_id, c, manifest, holder_id=holder_id, metadata=auth_md,
                            )
                    f, v = int(c["fragment_id"]), int(c["version"])
                    self.store.trunk_checkpoint_set_replicas(run_id, f, v, ok)
                    with self._repl_lock:
                        required = self._repl_state.get((run_id, f, v), {}).get("required", self.min_replicas)
                        st = {
                            "replicas": ok, "required": required,
                            "replication": "done" if ok >= required else "partial", "errors": errors,
                        }
                        self._repl_state.put_sized(
                            (run_id, f, v),
                            st,
                            _cb.estimate_bytes((run_id, f, v)) + _cb.estimate_bytes(st),
                            max_bytes=_cb.cache_budget_bytes("trunk_repl_state"),
                        )
                elif item[0] == "absolute":
                    _kind, run_id, f, version, digest, cid, term, holder_id, auth_md = item
                    with self.store.blobs.hold_cid(cid):
                        if not self.store.blobs.has(cid):
                            self._record("replication_payload_missing")
                            continue
                        if "_replicate_absolute" in self.__dict__:
                            blob = self.store.blobs.get(cid)
                            self._replicate_absolute(run_id, int(f), int(version), str(digest), blob, int(term))
                        else:
                            self._replicate_absolute_from_blob(
                                run_id, int(f), int(version), str(digest), cid, int(term),
                                holder_id=holder_id, metadata=auth_md,
                            )
            except Exception:  # noqa: BLE001 - the worker never dies
                logger.exception("trunk home: replication item failed")
                self._record("replication_errors")

    def get_checkpoint_manifest(
        self, run_id: str, fragment_id: int, version: int | None, *, ensure_blobs: bool = True,
        allow_peer_sync: bool = False,
    ) -> dict | None:
        """Return checkpoint metadata + manifest with blobs guaranteed present on
        disk (streaming mirror pull-through if missing) without loading full
        payloads into RAM.
        """
        f = int(fragment_id)
        if not allow_peer_sync and self.is_home(f):
            self._maybe_sync_adopted_fragment(run_id, f)
        row = self.store.trunk_checkpoint_get(run_id, f, version)
        if row is None and not allow_peer_sync and not self.is_home(f):
            row = self._pull_checkpoint(run_id, f, version)
        if row is None:
            return None
        if ensure_blobs:
            for item in row["payloads"]:
                cid = item["cid"]
                if not self.store.blobs.has(cid):
                    if self.is_home(f):
                        self._record("checkpoint_payload_missing")
                        return None
                    if self._pull_blob(run_id, f, cid) is None:
                        self._record("checkpoint_payload_missing")
                        return None
        self._record("checkpoints_served")
        return {
            "checkpoint": row["checkpoint"], "version": row["version"], "term": row["term"],
            "manifest": row["payloads"], "replicas": int(row.get("replicas", 0)),
            "content_auth": str(row.get("content_auth", "") or ""),
        }

    def get_checkpoint(
        self, run_id: str, fragment_id: int, version: int | None, *, want_payloads: bool = True,
        allow_peer_sync: bool = False,
    ) -> dict | None:
        """``{checkpoint, version, term, payloads: {name: bytes}}`` for the
        newest (None) or exact version; a mirror without it pulls through."""
        f = int(fragment_id)
        if not allow_peer_sync and self.is_home(f):
            self._maybe_sync_adopted_fragment(run_id, f)
        row = self.store.trunk_checkpoint_get(run_id, f, version)
        if row is None and not allow_peer_sync and not self.is_home(f):
            row = self._pull_checkpoint(run_id, f, version)
        if row is None:
            return None
        payloads: dict[str, bytes] = {}
        if want_payloads:
            for item in row["payloads"]:
                data = self._blob_bytes(run_id, f, item["cid"])
                if data is None:
                    self._record("checkpoint_payload_missing")
                    return None
                payloads[item["name"]] = data
        self._record("checkpoints_served")
        return {
            "checkpoint": row["checkpoint"], "version": row["version"], "term": row["term"],
            "manifest": row["payloads"], "payloads": payloads, "replicas": int(row.get("replicas", 0)),
            "content_auth": str(row.get("content_auth", "") or ""),
        }

    # ------------------------------------------------------------- lease --
    def register_genesis(self, run_id: str, genesis: Mapping[int, str]) -> dict[int, str]:
        """Record the genesis digests (version 0) of home fragments so a
        learner can verify version 0 before anything is published (head:
        known=False, digest=genesis). Idempotent; a fragment with a
        published version is left alone."""
        binding = home_map_binding(self.run_epoch, relays=self.relays)
        self.store.trunk_bind_home_map(run_id, self.run_epoch, binding.get("home_map_digest", ""))
        out: dict[int, str] = {}
        for f, digest in dict(genesis).items():
            f = int(f)
            if not self.is_home(f) or not str(digest):
                continue
            out[f] = self.store.trunk_head_genesis(run_id, f, str(digest), self._clock())
        if out:
            self._record("genesis_registered", float(len(out)))
        return out

    def lease(
        self, run_id: str, fragment_ids: Sequence[int], holder_id: int, ttl_s: float = 0.0, *,
        token: str = "", genesis: Mapping[int, str] | None = None,
        protocol_revision: int = 0, successor_config_sha256: str = "", granted_term: int = 0,
    ) -> dict:
        """``granted_term`` (sealed ``legacy_trunk_home.signed_terms`` only; the caller has verified
        the validators' grants of that term to this holder for every fragment): the lease runs at
        exactly that term, whatever this relay's own counter, its disk or the unsigned term rows say.

        Term lease for THIS home: a vacant or expired lease goes to the
        claimant with term + 1 and a fresh opaque token; the holder renews
        by presenting its token (same term, extended expiry); a claim from
        the SAME holder id without (or with a stale) token is a RE-CLAIM --
        same term, a fresh token, logged -- so a restarted syncer resumes
        at once and the old token stops committing; a DIFFERENT holder on a
        live lease is refused ``held``. Terms are minted HERE only.
        ``genesis`` ({fragment: digest}) is registered on a grant/renewal."""
        self._maybe_refresh_home_map(run_id)
        frags = sorted({int(f) for f in fragment_ids})
        if not frags:
            raise TrunkHomeError("malformed lease: no fragments")
        homes = {self.home_of(f) for f in frags}
        if (len(homes) != 1 or next(iter(homes)) != self.self_relay) and getattr(self, "_dynamic_homes_enabled", False):
            self._maybe_refresh_home_map(run_id, force=True)
            homes = {self.home_of(f) for f in frags}
        if len(homes) != 1:
            self._record("lease_refused_mixed_homes")
            return {"granted": False, "reason": "mixed_homes", "term": 0, "holder_id": 0,
                    "expires_in_s": 0.0, "home": "", "token": "", "expires_at": 0.0, "ttl_s": 0.0}
        home = homes.pop()
        if home != self.self_relay or not self.holds_seat():
            # (seats: a relay the signed record no longer names for this seat grants nothing)
            raise NotHome(frags[0], home)
        holder = int(holder_id)
        ttl = float(ttl_s) if float(ttl_s) > 0 else self.lease_ttl_s
        if getattr(self, "_seats", None) is not None:
            # A relay that took this seat over from another key (its own store may be empty) first brings
            # the seat's fragments up from the other relays: the committed records they mirror and the
            # envelopes they hold as replicas. No lease, and no term claimed, through a store that is
            # behind theirs: the home is told to ask again.
            from mesh.runtime import trunk_seats as _trunk_seats
            try:
                _trunk_seats.granted_through(self._seats._store, str(getattr(self._seats, "run_id", "") or run_id), frags)
            except Exception as exc:  # noqa: BLE001 - no term without the authority
                self._record("lease_refused_term_authority")
                logger.warning("trunk home %s lease run=%s refused: term authority: %s", self.self_relay, run_id, exc)
                return {"granted": False, "reason": "term_authority_unavailable", "term": 0, "holder_id": 0,
                        "expires_in_s": 0.0, "home": home, "token": "", "expires_at": 0.0, "ttl_s": 0.0}
            budget = self._clock() + float(getattr(self, "seat_takeover_wait_s", 12.0))
            pending = []
            for f in frags:
                if not self._seat_ready(f) and not self._seat_takeover_sync(
                        str(getattr(self._seats, "run_id", "") or run_id), f, wait_s=max(0.0, budget - self._clock())):
                    pending.append(f)
            if pending:
                self._record("lease_refused_seat_takeover_pending")
                return {"granted": False, "reason": "seat_takeover_pending", "term": 0, "holder_id": holder,
                        "expires_in_s": 0.0, "home": home, "token": "", "expires_at": 0.0, "ttl_s": 0.0}
        now = self._clock()
        with self._lease_lock:
            cur = self.store.trunk_lease_load(run_id)
            if cur is not None and token and int(cur["holder_id"]) == holder and str(cur["token"]) == str(token):
                rec = dict(cur, expires_at=now + ttl)
                reason = "renewed"
            elif cur is not None and int(cur["holder_id"]) == holder and now < float(cur["expires_at"]):
                # The same holder without its token (a restart): same term,
                # fresh token; whatever still holds the old token is fenced.
                rec = dict(cur, token=secrets.token_hex(16), granted_at=now, expires_at=now + ttl)
                reason = "reclaimed"
                logger.warning(
                    "trunk home %s lease run=%s RE-CLAIMED by holder=%d at term=%d (old token retired)",
                    self.self_relay, run_id, holder, int(cur["term"]),
                )
            elif cur is not None and now < float(cur["expires_at"]):
                self._record("lease_refused_held")
                return {
                    "granted": False, "reason": "held", "term": int(cur["term"]),
                    "holder_id": int(cur["holder_id"]),
                    "expires_in_s": max(0.0, float(cur["expires_at"]) - now), "home": home,
                    "token": "", "expires_at": float(cur["expires_at"]), "ttl_s": 0.0,
                }
            else:
                rec = {
                    "holder_id": holder, "term": (int(cur["term"]) + 1) if cur is not None else 1,
                    "token": secrets.token_hex(16), "granted_at": now, "expires_at": now + ttl,
                }
                reason = "granted"
            # When adopting a fragment migrated from another home whose committed head has a
            # higher term, advance this home's lease term so commits never fail stale_term.
            max_frag_term = max(
                (int((self.store.trunk_head(run_id, f) or {}).get("term", 0)) for f in frags),
                default=0,
            )
            from mesh.runtime.trunk_term_grant import MAX_TERM as _MAX_TERM
            if int(granted_term):
                if not 1 <= int(granted_term) <= _MAX_TERM or int(granted_term) < max_frag_term:
                    # a grant below a record this relay has committed for one of the fragments is not the
                    # fragment's term any more
                    self._record("lease_refused_stale_granted_term")
                    return {"granted": False, "reason": "stale_granted_term", "term": 0, "holder_id": holder,
                            "expires_in_s": 0.0, "home": home, "token": "", "expires_at": 0.0, "ttl_s": 0.0}
                rec = dict(rec, term=int(granted_term))
            elif int(rec["term"]) < max_frag_term:
                rec = dict(rec, term=max_frag_term)
            if not 1 <= int(rec["term"]) <= _MAX_TERM:
                # no reader takes a term outside the range the term authority and the record signatures use
                self._record("lease_refused_term_out_of_range")
                logger.error("trunk home %s lease run=%s refused: term %r out of range", self.self_relay, run_id, rec["term"])
                return {"granted": False, "reason": "term_out_of_range", "term": 0, "holder_id": holder,
                        "expires_in_s": 0.0, "home": home, "token": "", "expires_at": 0.0, "ttl_s": 0.0}
            if getattr(self, "_seats", None) is not None and (
                    reason != "renewed" or (int(granted_term) and (cur is None or int(cur["term"]) != int(granted_term)))):
                # The control store decides the term (compare-and-swap on one row per fragment): a relay
                # with an empty or rolled-back disk cannot reuse a term, and a new (relay key, holder)
                # pair is always strictly above every term granted before. A renewal keeps its term.
                from mesh.runtime import trunk_seats as _trunk_seats
                try:
                    authority_term = _trunk_seats.claim_terms(
                        self._seats._store, run_id, frags, holder_id=holder,
                        relay_id=self._seat_relay_id, local_term=int(rec["term"]),
                        # under signed terms the rows only record through which relay key the lease went
                        # (the takeover gate reads that); the term is the validators' grant
                        **({"authoritative_term": int(granted_term)} if int(granted_term) else {}),
                    )
                except Exception as exc:  # noqa: BLE001 - no term without the authority
                    self._record("lease_refused_term_authority")
                    logger.warning("trunk home %s lease run=%s refused: term authority: %s", self.self_relay, run_id, exc)
                    return {"granted": False, "reason": "term_authority_unavailable", "term": 0, "holder_id": 0,
                            "expires_in_s": 0.0, "home": home, "token": "", "expires_at": 0.0, "ttl_s": 0.0}
                if not int(granted_term):
                    rec = dict(rec, term=int(authority_term))
            self.store.trunk_lease_put(
                run_id, holder_id=holder, term=int(rec["term"]), token=str(rec["token"]),
                granted_at=float(rec["granted_at"]), expires_at=float(rec["expires_at"]),
                protocol_revision=protocol_revision, successor_config_sha256=successor_config_sha256,
            )
        self._record(f"lease_{reason}")
        if reason == "granted":
            logger.info(
                "trunk home %s lease run=%s granted to holder=%d term=%d ttl=%.0fs",
                self.self_relay, run_id, holder, int(rec["term"]), ttl,
            )
        if genesis:
            self.register_genesis(run_id, {f: d for f, d in dict(genesis).items() if int(f) in frags})
        return {
            "granted": True, "reason": reason, "term": int(rec["term"]), "holder_id": holder,
            "expires_in_s": ttl, "home": home, "token": str(rec["token"]),
            "expires_at": float(rec["expires_at"]), "ttl_s": ttl,
        }

    def release_lease(self, run_id: str, fragment_ids: Sequence[int], holder_id: int, token: str) -> dict:
        """The holder gives the lease up: the next claimant mints term + 1
        at once. ``released`` | ``not_holder``."""
        frags = sorted({int(f) for f in fragment_ids}) or [0]
        if any(not self.is_home(f) for f in frags):
            raise NotHome(frags[0], self.home_of(frags[0]))
        with self._lease_lock:
            cur = self.store.trunk_lease_load(run_id)
            ok = self.store.trunk_lease_release(run_id, int(holder_id), str(token), self._clock())
        self._record("lease_released" if ok else "lease_release_refused")
        if ok:
            logger.info("trunk home %s lease run=%s RELEASED by holder=%d term=%d", self.self_relay, run_id,
                        int(holder_id), int(cur["term"]) if cur else 0)
        return {
            "granted": bool(ok), "reason": "released" if ok else "not_holder",
            "term": int(cur["term"]) if cur else 0, "holder_id": int(holder_id), "expires_in_s": 0.0,
            "home": self.self_relay, "token": "", "expires_at": 0.0, "ttl_s": 0.0,
        }

    # -------------------------------------------------------- forwarding --
    def forward_submit(
        self, run_id: str, env: Mapping, packets: Sequence[tuple[str, str, bytes]], *,
        metadata: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        f = int(env["fragment_id"])
        home = self.home_of(f)
        try:
            ack = self._stub(home).TrunkSubmitEnvelope(
                envelope_frames(run_id, env, packets), timeout=self.peer_timeout_s,
                **({"metadata": list(metadata)} if metadata else {}),
            )
        except Exception as exc:  # noqa: BLE001 - one reason for the box
            self._record("forward_submit_failures")
            logger.warning("trunk home: envelope forward to %s failed: %s", home, rpc_status(exc))
            return self._env_ack(False, "home_unreachable")
        self._record("forward_submits")
        return {
            "accepted": bool(ack.accepted), "reason": str(ack.reason), "duplicate": bool(ack.duplicate),
            "seq": int(ack.seq), "home": str(ack.home or home),
        }

    def forward_publish(
        self, run_id: str, rec: Mapping | None, blob: bytes, *, phase: str = "",
        fragment_id: int = 0, version: int = 0, blob_cid: str = "", term: int = 0,
        holder_id: int = 0, token: str = "", metadata: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        f = int(rec["fragment_id"]) if rec is not None else int(fragment_id)
        home = self.home_of(f)
        try:
            ack = self._stub(home).TrunkPublishVersion(
                publish_frames(run_id, rec, blob, phase=phase, fragment_id=f, version=version,
                               blob_cid=blob_cid, term=term, holder_id=holder_id, lease_token=token),
                timeout=self.peer_timeout_s,
                **({"metadata": list(metadata)} if metadata else {}),
            )
        except Exception as exc:  # noqa: BLE001
            self._record("forward_publish_failures")
            logger.warning("trunk home: publish forward to %s failed: %s", home, rpc_status(exc))
            return {"accepted": False, "reason": "home_unreachable", "head_version": 0,
                    "head_digest": "", "term": 0, "outcome": "", "sealed": False}
        self._record("forward_publishes")
        return {
            "accepted": bool(ack.accepted), "reason": str(ack.reason),
            "head_version": int(ack.head_version), "head_digest": str(ack.head_digest),
            "term": int(ack.term), "outcome": str(ack.outcome), "sealed": bool(ack.sealed),
        }

    def forward_version_state(self, run_id: str, fragment_id: int, version: int) -> dict:
        home = self.home_of(int(fragment_id))
        resp = self._stub(home).TrunkVersionState(
            pb.TrunkVersionStateRequest(run_id=run_id, fragment_id=int(fragment_id), version=int(version)),
            timeout=self.peer_timeout_s,
        )
        return {
            "outcome": str(resp.outcome), "record_hash": str(resp.record_hash), "term": int(resp.term),
            "blob_present": bool(resp.blob_present), "head_version": int(resp.head_version),
            "head_digest": str(resp.head_digest), "sealed": bool(resp.sealed),
        }

    def forward_retain(
        self, run_id: str, fragment_id: int, version: int, *, holder_id: int = 0, term: int = 0,
        token: str = "", metadata: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        home = self.home_of(fragment_id)
        try:
            ack = self._stub(home).TrunkRetainUntil(
                pb.TrunkRetainRequest(
                    run_id=run_id, fragment_id=int(fragment_id), version=int(version),
                    holder_id=int(holder_id), term=int(term), lease_token=str(token),
                ),
                timeout=self.peer_timeout_s,
                **({"metadata": list(metadata)} if metadata else {}),
            )
        except Exception as exc:  # noqa: BLE001
            self._record("forward_retain_failures")
            logger.warning("trunk home: retain forward to %s failed: %s", home, rpc_status(exc))
            return {"accepted": False, "reason": "home_unreachable", "retain_until": 0, "collected": 0,
                    "covered": 0}
        return {"accepted": bool(ack.accepted), "reason": str(ack.reason),
                "retain_until": int(ack.retain_until), "collected": int(ack.collected),
                "covered": int(ack.covered)}

    def forward_lease(
        self, run_id: str, fragment_ids: Sequence[int], holder_id: int, ttl_s: float, *, token: str = "",
        genesis: Mapping[int, str] | None = None,
        protocol_revision: int = 0, successor_config_sha256: str = "",
        metadata: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        home = self.home_of(sorted(int(f) for f in fragment_ids)[0])
        genesis_json = json.dumps({str(int(f)): str(d) for f, d in dict(genesis or {}).items()}, sort_keys=True)
        try:
            grant = self._stub(home).TrunkLease(
                pb.TrunkLeaseClaim(run_id=run_id, fragment_ids=[int(f) for f in fragment_ids],
                                   holder_id=int(holder_id), ttl_s=float(ttl_s), token=str(token),
                                   genesis_json=genesis_json if genesis else "",
                                   protocol_revision=protocol_revision, successor_config_sha256=successor_config_sha256),
                timeout=self.peer_timeout_s,
                **({"metadata": list(metadata)} if metadata else {}),
            )
        except Exception as exc:  # noqa: BLE001
            self._record("forward_lease_failures")
            logger.warning("trunk home: lease forward to %s failed: %s", home, rpc_status(exc))
            return {"granted": False, "reason": "home_unreachable", "term": 0, "holder_id": 0,
                    "expires_in_s": 0.0, "home": home, "token": "", "expires_at": 0.0, "ttl_s": 0.0}
        return {"granted": bool(grant.granted), "reason": str(grant.reason), "term": int(grant.term),
                "holder_id": int(grant.holder_id), "expires_in_s": float(grant.expires_in_s),
                "home": str(grant.home or home), "token": str(grant.token),
                "expires_at": float(grant.expires_at), "ttl_s": float(grant.ttl_s)}

    def forward_checkpoint_from_blobs(
        self,
        run_id: str,
        ckpt: Mapping,
        manifest: Sequence[Mapping[str, Any]],
        *,
        holder_id: int = 0,
        token: str = "",
        metadata: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        home = self.home_of(int(ckpt["fragment_id"]))
        try:
            ack = self._stub(home).TrunkPutCheckpoint(
                checkpoint_frames_from_blobs(
                    run_id, ckpt, manifest, self.store.blobs,
                    replicate=True, holder_id=holder_id, lease_token=token,
                ),
                timeout=self.replicate_timeout_s,
                **({"metadata": list(metadata)} if metadata else {}),
            )
        except Exception as exc:  # noqa: BLE001
            self._record("forward_checkpoint_failures")
            logger.warning("trunk home: checkpoint forward to %s failed: %s", home, rpc_status(exc))
            return self._ckpt_ack(False, "home_unreachable")
        return self._ckpt_ack(bool(ack.accepted), str(ack.reason), replicas=int(ack.replicas),
                              errors=list(ack.replica_errors))

    def forward_checkpoint(
        self, run_id: str, ckpt: Mapping, payloads: Mapping[str, bytes], *, holder_id: int = 0,
        token: str = "", metadata: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        home = self.home_of(int(ckpt["fragment_id"]))
        try:
            ack = self._stub(home).TrunkPutCheckpoint(
                checkpoint_frames(run_id, ckpt, payloads, replicate=True, holder_id=holder_id,
                                  lease_token=token),
                timeout=self.replicate_timeout_s,
                **({"metadata": list(metadata)} if metadata else {}),
            )
        except Exception as exc:  # noqa: BLE001
            self._record("forward_checkpoint_failures")
            logger.warning("trunk home: checkpoint forward to %s failed: %s", home, rpc_status(exc))
            return self._ckpt_ack(False, "home_unreachable")
        return self._ckpt_ack(bool(ack.accepted), str(ack.reason), replicas=int(ack.replicas),
                              errors=list(ack.replica_errors))

    def forward_absolute(
        self, run_id: str, fragment_id: int, version: int, digest: str, blob: bytes, term: int, *,
        holder_id: int = 0, token: str = "", metadata: Sequence[tuple[str, str]] | None = None,
    ) -> dict:
        home = self.home_of(int(fragment_id))
        try:
            ack = self._stub(home).TrunkPutAbsolute(
                absolute_put_frames(run_id, int(fragment_id), int(version), str(digest), blob,
                                    term=int(term), replicate=True, holder_id=holder_id,
                                    lease_token=token),
                timeout=self.replicate_timeout_s,
                **({"metadata": list(metadata)} if metadata else {}),
            )
        except Exception as exc:  # noqa: BLE001
            self._record("forward_absolute_failures")
            logger.warning("trunk home: absolute forward to %s failed: %s", home, rpc_status(exc))
            return {"accepted": False, "reason": "home_unreachable", "cid": "", "replicas": 0}
        return {"accepted": bool(ack.accepted), "reason": str(ack.reason), "cid": str(ack.cid),
                "replicas": int(ack.replicas)}

    # ------------------------------------------------------- replication --
    def _replicate_checkpoint_from_blobs(
        self, run_id: str, c: Mapping, manifest: Sequence[Mapping[str, Any]], *,
        holder_id: int = 0, metadata: Sequence[tuple[str, str]] | None = None,
    ) -> tuple[int, list[str]]:
        """Replica legs carry the home syncer's signed header (``metadata``)
        and its holder id: the receiving relay verifies them exactly as the
        home relay did (TrunkPutCheckpoint never trusts ``replicate``)."""
        ok = 0
        errors: list[str] = []
        for peer in self.peers:
            try:
                ack = self._stub(peer).TrunkPutCheckpoint(
                    checkpoint_frames_from_blobs(
                        run_id, c, manifest, self.store.blobs, replicate=False,
                        holder_id=int(holder_id),
                    ),
                    timeout=self.replicate_timeout_s,
                    **({"metadata": list(metadata)} if metadata else {}),
                )
                if ack.accepted:
                    ok += 1
                else:
                    errors.append(f"{peer}:{ack.reason}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{peer}:{rpc_status(exc)}")
        self._record("checkpoint_replicas", float(ok))
        if errors:
            self._record("checkpoint_replica_failures", float(len(errors)))
            logger.warning("trunk home: checkpoint replication incomplete: %s", errors)
        return ok, errors

    def _replicate_absolute_from_blob(
        self, run_id: str, f: int, version: int, digest: str, cid: str, term: int, *,
        holder_id: int = 0, metadata: Sequence[tuple[str, str]] | None = None,
    ) -> int:
        ok = 0
        for peer in self.peers:
            try:
                ack = self._stub(peer).TrunkPutAbsolute(
                    absolute_put_frames_from_blob(
                        run_id, f, version, digest, cid, self.store.blobs, term=term, replicate=False,
                        holder_id=int(holder_id),
                    ),
                    timeout=self.replicate_timeout_s,
                    **({"metadata": list(metadata)} if metadata else {}),
                )
                ok += 1 if ack.accepted else 0
            except Exception as exc:  # noqa: BLE001
                self._record("absolute_replica_failures")
                logger.warning("trunk home: absolute replication to %s failed: %s", peer, rpc_status(exc))
        self._record("absolute_replicas", float(ok))
        return ok

    def _replicate_checkpoint(
        self, run_id: str, c: Mapping, payloads: Mapping[str, bytes], *,
        holder_id: int = 0, metadata: Sequence[tuple[str, str]] | None = None,
    ) -> tuple[int, list[str]]:
        ok = 0
        errors: list[str] = []
        for peer in self.peers:
            try:
                ack = self._stub(peer).TrunkPutCheckpoint(
                    checkpoint_frames(run_id, c, payloads, replicate=False, holder_id=int(holder_id)),
                    timeout=self.replicate_timeout_s,
                    **({"metadata": list(metadata)} if metadata else {}),
                )
                if ack.accepted:
                    ok += 1
                else:
                    errors.append(f"{peer}:{ack.reason}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{peer}:{rpc_status(exc)}")
        self._record("checkpoint_replicas", float(ok))
        if errors:
            self._record("checkpoint_replica_failures", float(len(errors)))
            logger.warning("trunk home: checkpoint replication incomplete: %s", errors)
        return ok, errors

    def _replicate_absolute(
        self, run_id: str, f: int, version: int, digest: str, blob: bytes, term: int, *,
        holder_id: int = 0, metadata: Sequence[tuple[str, str]] | None = None,
    ) -> int:
        ok = 0
        for peer in self.peers:
            try:
                ack = self._stub(peer).TrunkPutAbsolute(
                    absolute_put_frames(run_id, f, version, digest, blob, term=term, replicate=False,
                                        holder_id=int(holder_id)),
                    timeout=self.replicate_timeout_s,
                    **({"metadata": list(metadata)} if metadata else {}),
                )
                ok += 1 if ack.accepted else 0
            except Exception as exc:  # noqa: BLE001
                self._record("absolute_replica_failures")
                logger.warning("trunk home: absolute replication to %s failed: %s", peer, rpc_status(exc))
        self._record("absolute_replicas", float(ok))
        return ok

    # ------------------------------------------------- mirror pull-through --
    def _single_flight(self, key: tuple, min_interval: float) -> bool:
        """True when the caller should perform the pull for ``key`` now;
        False when one just ran (within min_interval) or another thread's
        pull for the same key completed while we waited."""
        with self._pull_cv:
            now = self._clock()
            last = self._pull_last.get(key, 0.0)
            if min_interval > 0 and now - last < min_interval:
                return False
            while key in self._pull_inflight:
                self._pull_cv.wait(timeout=self.peer_timeout_s)
                if self._pull_last.get(key, 0.0) > last:
                    return False
            self._pull_inflight.add(key)
            return True

    # The memo of finished pulls answers one question: did a pull of this key finish within min_interval
    # (at most a few seconds) or while this caller waited. An entry older than _PULL_MEMO_KEEP_S can change
    # no answer, and the memo had one entry for every blob and absolute a relay ever pulled.
    _PULL_MEMO_KEEP_S = 900.0
    _PULL_MEMO_SWEEP_AT = 4096

    def _single_flight_done(self, key: tuple) -> None:
        with self._pull_cv:
            self._pull_inflight.discard(key)
            now = self._clock()
            self._pull_last[key] = now
            if len(self._pull_last) > self._PULL_MEMO_SWEEP_AT:
                floor = now - max(self._PULL_MEMO_KEEP_S, 4.0 * float(self.peer_timeout_s), 4.0 * float(self.mirror_pull_min_s))
                for k in [k for k, t in self._pull_last.items() if t < floor and k not in self._pull_inflight]:
                    del self._pull_last[k]
            self._pull_cv.notify_all()

    def _mirror_rebuild(self, run_id: str, f: int, reason: str) -> None:
        """The mirror's chain does not continue the home's (a rollback, a
        same-version digest disagreement, a fork): drop it and re-pull
        from genesis. Loud: this is never expected in a healthy fleet."""
        if self.is_home(f):
            raise TrunkHomeError("a home never rebuilds its own chain")
        dropped = self.store.trunk_mirror_reset(run_id, f)
        self._served_high[(run_id, f)] = 0          # the home confirmed the rollback: the floor moves
        self._record("mirror_rebuilds")
        logger.error(
            "trunk home %s: MIRROR REBUILD run=%s fragment=%d reason=%s dropped=%d records",
            self.self_relay, run_id, f, reason, dropped,
        )

    def _mirror_sync(self, run_id: str, f: int) -> None:
        """Install the home's committed records above our head (no blobs),
        page after page until the authoritative head the trailer carries is
        reached; a rollback or a same-version digest disagreement rebuilds
        the mirror's chain first."""
        key = ("records", run_id, f)
        if not self._single_flight(key, self.mirror_pull_min_s):
            return
        try:
            home = self.home_of(f)
            rebuilt = False
            for _page in range(max(1, int(self.max_sync_pages))):
                head = self.store.trunk_head(run_id, f)
                local_v = int(head["version"]) if head is not None else 0
                local_d = str(head["digest"]) if head is not None else ""
                try:
                    _pull_call = self._stub(home).TrunkFetchVersion(
                        pb.TrunkVersionRequest(run_id=run_id, fragment_id=f, since_version=local_v,
                                               max_records=self._mirror_page_with_proofs(), include_blobs=False),
                        timeout=self.peer_timeout_s,
                    )
                    records, auth = parse_version_stream(_pull_call)
                    records = self._verified_mirror_records(run_id, _pull_call, records, home)
                except Exception as exc:  # noqa: BLE001 - serve what we have, marked stale
                    self._record("mirror_pull_failures")
                    prev = self._auth.get((run_id, f))
                    self._auth[(run_id, f)] = {
                        "version": int(prev["version"]) if prev else local_v,
                        "digest": str(prev["digest"]) if prev else local_d,
                        "synced_at": float(prev["synced_at"]) if prev else 0.0, "ok": False,
                    }
                    logger.warning("trunk home: mirror pull from %s failed: %s", home, rpc_status(exc))
                    return
                auth_v, auth_d = int(auth["version"]), str(auth["digest"])
                self._auth[(run_id, f)] = {"version": auth_v, "digest": auth_d, "synced_at": self._clock(), "ok": True}
                if local_v > 0 and (auth_v < local_v or (auth_v == local_v and auth_d != local_d)):
                    if rebuilt:
                        self._record("mirror_fork_persists")
                        logger.error("trunk home: mirror fork persists after rebuild run=%s f=%d", run_id, f)
                        return
                    self._mirror_rebuild(run_id, f, "rollback" if auth_v < local_v else "digest_disagreement")
                    rebuilt = True
                    continue
                broken = False
                for item in records:
                    rec = item["record"]
                    result = self.store.trunk_version_install(
                        run_id, f, item["version"], term=int(rec["term"]), kind=str(rec["kind"]),
                        digest=str(rec["digest"]), prev_digest=str(rec["prev_digest"]),
                        blob_cid=str(rec["blob_cid"]), blob_bytes=int(item["blob_bytes"]),
                        record_json=canonical_json(rec).decode("utf-8"), record_hash=item["record_hash"],
                        now=self._clock(), seal=bool(rec.get("final", False)),
                    )
                    if result == "installed":
                        self._record("mirror_records_installed")
                        if getattr(self, "mirror_evict", False):     # sealed relay_mirror_evict (the pull leg)
                            _ev = self.store.trunk_version_evict_blobs(run_id, f, self.keep_blobs, not_past_absolute=True)
                            if _ev:
                                self._record("mirror_blobs_evicted", float(_ev))
                    elif result != "duplicate":
                        broken = True
                        self._record(f"mirror_install_{result}")
                        break
                if broken:
                    if rebuilt:
                        self._record("mirror_fork_persists")
                        return
                    self._mirror_rebuild(run_id, f, result)
                    rebuilt = True
                    continue
                now_head = self.store.trunk_head(run_id, f)
                now_v = int(now_head["version"]) if now_head is not None else 0
                if now_v >= auth_v or not records:
                    break
            self._record("mirror_pulls")
        finally:
            self._single_flight_done(key)

    def _pull_blob(self, run_id: str, f: int, cid: str) -> bytes | None:
        key = ("blob", run_id, cid)
        if not self._single_flight(key, 0.0):
            try:
                return self.store.blobs.get(cid)
            except (OSError, CorruptBlob):
                return None
        try:
            home = self.home_of(f)
            try:
                data = collect_blob_chunks(self._stub(home).TrunkHomeFetchBlob(
                    pb.TrunkBlobRequest(run_id=run_id, cid=cid), timeout=self.peer_timeout_s,
                ), cid)
            except Exception as exc:  # noqa: BLE001
                self._record("mirror_blob_pull_failures")
                logger.warning("trunk home: blob pull %s from %s failed: %s", cid[:16], home, rpc_status(exc))
                return None
            self.store.blobs.put(data)
            self._record("mirror_blob_pulls")
            self._record("mirror_blob_bytes", float(len(data)))
            return data
        finally:
            self._single_flight_done(key)

    def _pull_absolute(self, run_id: str, f: int, version: int | None) -> None:
        key = ("absolute", run_id, f, -1 if version is None else int(version))
        if not self._single_flight(key, self.mirror_pull_min_s):
            return
        try:
            home = self.home_of(f)
            local = self.store.trunk_absolute_newest(run_id, f, version)
            want = -1 if version is None else int(version)
            try:
                meta, _blob = parse_absolute_stream(self._stub(home).TrunkFetchAbsolute(
                    pb.TrunkAbsoluteRequest(run_id=run_id, fragment_id=f, version=want, metadata_only=True),
                    timeout=self.peer_timeout_s,
                ))
                if meta is None or (local is not None and int(meta["version"]) <= int(local["version"])):
                    return
                meta, blob = parse_absolute_stream(self._stub(home).TrunkFetchAbsolute(
                    pb.TrunkAbsoluteRequest(run_id=run_id, fragment_id=f, version=want, metadata_only=False),
                    timeout=self.replicate_timeout_s,
                ))
            except Exception as exc:  # noqa: BLE001
                self._record("mirror_absolute_pull_failures")
                logger.warning("trunk home: absolute pull from %s failed: %s", home, rpc_status(exc))
                return
            if meta is None or blob is None:
                return
            self._store_absolute(run_id, f, int(meta["version"]), str(meta["digest"]), blob, int(meta["term"]))
            self._record("mirror_absolute_pulls")
        finally:
            self._single_flight_done(key)

    def _pull_checkpoint(self, run_id: str, f: int, version: int | None) -> dict | None:
        home = self.home_of(f)
        want = -1 if version is None else int(version)
        held = contextlib.ExitStack()
        try:
            stream = self._stub(home).TrunkGetCheckpoint(
                pb.TrunkCheckpointRequest(run_id=run_id, fragment_id=f, version=want, metadata_only=False),
                timeout=self.replicate_timeout_s,
            )
            res = stream_checkpoint_to_blobs(
                stream, self.store.blobs, max_bytes=self.max_checkpoint_bytes, durable=True,
            )
        except Exception as exc:  # noqa: BLE001
            self._record("mirror_checkpoint_pull_failures")
            logger.warning("trunk home: checkpoint pull from %s failed: %s", home, rpc_status(exc))
            return None
        if res is None:
            return None
        header, manifest, held = res
        try:
            if not header.checkpoint_json:
                return None
            ckpt = json.loads(header.checkpoint_json)
            ack = self.put_checkpoint_from_blobs(
                run_id, ckpt, manifest, replicate=False, from_peer=True,
                auth_md=[(CHECKPOINT_STATEMENT_HEADER, checkpoint_statement_of_header(header))],
            )
            if not ack["accepted"]:
                return None
            self._record("mirror_checkpoint_pulls")
            return self.store.trunk_checkpoint_get(run_id, f, version)
        finally:
            held.close()


# --------------------------------------------------------------------------
# wire helpers (client AND relay side; torch-free)
# --------------------------------------------------------------------------

def _chunks(data: bytes, chunk: int = _CHUNK) -> Iterator[tuple[int, bytes, bool]]:
    total = len(data)
    if total == 0:
        yield 0, b"", True
        return
    for offset in range(0, total, chunk):
        piece = data[offset:offset + chunk]
        yield offset, piece, offset + chunk >= total


def pull_auth_detail(cursors: Mapping[int, int], max_envelopes: int, max_bytes: int) -> dict:
    """The signed detail of a TrunkPullEnvelopes call (client and relay)."""
    return {
        "cursors": [[int(f), int(s)] for f, s in sorted(cursors.items())],
        "max_envelopes": int(max_envelopes), "max_bytes": int(max_bytes),
    }


def envelope_frames(
    run_id: str, env: Mapping, packets: Sequence[tuple[str, str, bytes]], *, seq: int = 0,
    chunk: int = _CHUNK,
) -> Iterator[pb.TrunkEnvelopeFrame]:
    """One envelope on the wire: a header frame (manifest, no payload),
    payload frames per packet, ``last`` on the final one."""
    metas = [
        pb.TrunkPacketMeta(cls=str(c), kind=str(k), cid=BlobStore.cid_of(bytes(b)), nbytes=len(b))
        for c, k, b in packets
    ]
    header = pb.TrunkEnvelopeHeader(
        run_id=str(run_id), envelope_json=canonical_json(to_plain(env)).decode("utf-8"),
        packets=metas, seq=int(seq),
    )
    if not packets:
        yield pb.TrunkEnvelopeFrame(header=header, packet_index=-1, last=True)
        return
    yield pb.TrunkEnvelopeFrame(header=header, packet_index=-1)
    n = len(packets)
    for index, (_c, _k, data) in enumerate(packets):
        for _offset, piece, last_piece in _chunks(bytes(data), chunk):
            yield pb.TrunkEnvelopeFrame(
                packet_index=index, payload=piece, last=(index == n - 1 and last_piece),
            )


def parse_envelope_stream(frames: Iterable[pb.TrunkEnvelopeFrame]) -> Iterator[tuple[Any, list[bytes]]]:
    """Yields (TrunkEnvelopeHeader, [packet bytes in manifest order]) per
    envelope; lengths AND content ids are verified against the manifest
    (TrunkHomeError on mismatch)."""
    header = None
    buffers: list[list[bytes]] = []
    for frame in frames:
        if frame.HasField("header"):
            if header is not None:
                raise TrunkHomeError("malformed envelope stream: header inside an open envelope")
            header = frame.header
            buffers = [[] for _ in header.packets]
        if header is None:
            raise TrunkHomeError("malformed envelope stream: payload before header")
        if frame.payload:
            index = int(frame.packet_index)
            if not 0 <= index < len(buffers):
                raise TrunkHomeError("malformed envelope stream: packet index")
            buffers[index].append(bytes(frame.payload))
        if frame.last:
            packets = [b"".join(parts) for parts in buffers]
            for meta, data in zip(header.packets, packets):
                if len(data) != int(meta.nbytes) or BlobStore.cid_of(data) != str(meta.cid):
                    raise TrunkHomeError("envelope packet does not match its manifest")
            yield header, packets
            header = None
            buffers = []
    if header is not None:
        raise TrunkHomeError("malformed envelope stream: truncated envelope")


def publish_frames(
    run_id: str, rec: Mapping | None, blob: bytes | None, *, chunk: int = _CHUNK, phase: str = "",
    fragment_id: int = 0, version: int = 0, blob_cid: str = "", term: int = 0,
    holder_id: int = 0, lease_token: str = "",
) -> Iterator[pb.TrunkPublishFrame]:
    """Publish stream: phase "" (full order), "record", "commit",
    "stage_commit", "mirror" carry the record; phase "blob" carries
    (fragment, version, cid, term) + the blob. (holder, token) identify the
    lease on every home-bound phase."""
    if rec is not None:
        plain = to_plain(rec)
        record_json = canonical_json(plain).decode("utf-8")
        record_hash = blake(record_json.encode("utf-8"))
    else:
        record_json, record_hash = "", ""
    header = pb.TrunkPublishHeader(
        run_id=str(run_id), record_json=record_json, record_hash=record_hash,
        total_bytes=len(blob or b""), phase=str(phase or ""), fragment_id=int(fragment_id),
        version=int(version), blob_cid=str(blob_cid or ""), term=int(term),
        holder_id=int(holder_id), lease_token=str(lease_token or ""),
    )
    first = True
    for _offset, piece, _last in _chunks(bytes(blob or b""), chunk):
        if first:
            yield pb.TrunkPublishFrame(header=header, payload=piece)
            first = False
        else:
            yield pb.TrunkPublishFrame(payload=piece)


def parse_publish_stream(frames: Iterable[pb.TrunkPublishFrame], *, max_bytes: int) -> tuple[Any, bytes]:
    header = None
    parts: list[bytes] = []
    received = 0
    for frame in frames:
        if frame.HasField("header"):
            if header is not None:
                raise TrunkHomeError("malformed publish stream: two headers")
            header = frame.header
            if int(header.total_bytes) > max_bytes:
                raise TrunkHomeError("too_large")
        if header is None:
            raise TrunkHomeError("malformed publish stream: payload before header")
        if frame.payload:
            received += len(frame.payload)
            if received > max_bytes:
                raise TrunkHomeError("too_large")
            parts.append(bytes(frame.payload))
    if header is None:
        raise TrunkHomeError("malformed publish stream: no header")
    blob = b"".join(parts)
    if len(blob) != int(header.total_bytes):
        raise TrunkHomeError("malformed publish stream: truncated blob")
    if header.record_json and blake(header.record_json.encode("utf-8")) != str(header.record_hash):
        raise TrunkHomeError("malformed publish stream: record hash")
    if not header.record_json and str(header.phase) != "blob":
        raise TrunkHomeError("malformed publish stream: no record")
    return header, blob


def absolute_put_frames(
    run_id: str, fragment_id: int, version: int, digest: str, blob: bytes, *, term: int,
    replicate: bool, chunk: int = _CHUNK, holder_id: int = 0, lease_token: str = "",
) -> Iterator[pb.TrunkAbsolutePutFrame]:
    header = pb.TrunkAbsoluteHeader(
        run_id=str(run_id), fragment_id=int(fragment_id), version=int(version), digest=str(digest),
        term=int(term), total_bytes=len(blob), replicate=bool(replicate), holder_id=int(holder_id),
        lease_token=str(lease_token or ""),
    )
    first = True
    for _offset, piece, _last in _chunks(bytes(blob), chunk):
        if first:
            yield pb.TrunkAbsolutePutFrame(header=header, payload=piece)
            first = False
        else:
            yield pb.TrunkAbsolutePutFrame(payload=piece)


def parse_absolute_put_stream(frames: Iterable[pb.TrunkAbsolutePutFrame], *, max_bytes: int) -> tuple[Any, bytes]:
    header = None
    parts: list[bytes] = []
    received = 0
    for frame in frames:
        if frame.HasField("header"):
            if header is not None:
                raise TrunkHomeError("malformed absolute stream: two headers")
            header = frame.header
            if int(header.total_bytes) > max_bytes:
                raise TrunkHomeError("too_large")
        if header is None:
            raise TrunkHomeError("malformed absolute stream: payload before header")
        if frame.payload:
            received += len(frame.payload)
            if received > max_bytes:
                raise TrunkHomeError("too_large")
            parts.append(bytes(frame.payload))
    if header is None:
        raise TrunkHomeError("malformed absolute stream: no header")
    blob = b"".join(parts)
    if len(blob) != int(header.total_bytes):
        raise TrunkHomeError("malformed absolute stream: truncated")
    return header, blob


_STREAM_CHUNK = 1 << 20


def absolute_put_frames_from_blob(
    run_id: str,
    fragment_id: int,
    version: int,
    digest: str,
    cid: str,
    blobs: BlobStore,
    *,
    term: int,
    replicate: bool,
    chunk: int = _STREAM_CHUNK,
    holder_id: int = 0,
    lease_token: str = "",
) -> Iterator[pb.TrunkAbsolutePutFrame]:
    total = blobs.size_of(cid)
    header = pb.TrunkAbsoluteHeader(
        run_id=str(run_id), fragment_id=int(fragment_id), version=int(version), digest=str(digest),
        term=int(term), total_bytes=int(total), replicate=bool(replicate), holder_id=int(holder_id),
        lease_token=str(lease_token or ""),
    )
    first = True
    for piece in blobs.iter_chunks(cid, chunk_size=chunk, verify=True):
        if first:
            yield pb.TrunkAbsolutePutFrame(header=header, payload=piece)
            first = False
        else:
            yield pb.TrunkAbsolutePutFrame(payload=piece)


def checkpoint_frames_from_blobs(
    run_id: str,
    ckpt: Mapping,
    manifest: Sequence[Mapping[str, Any]],
    blobs: BlobStore,
    *,
    replicate: bool,
    chunk: int = _STREAM_CHUNK,
    found: bool = True,
    holder_id: int = 0,
    lease_token: str = "",
    stored_statement: str = "",
) -> Iterator[pb.TrunkCheckpointFrame]:
    """Stream TrunkCheckpointFrame chunks directly from ``BlobStore`` files on disk.
    ``stored_statement`` (a get RESPONSE only): the writing home's signed
    statement kept with the row; see ``checkpoint_statement_of_header``."""
    if stored_statement:
        if lease_token:
            raise TrunkHomeError("a checkpoint response carries a stored statement, never a lease token")
        lease_token = str(stored_statement)
    by_name = {str(m["name"]): m for m in manifest}
    ordered = [by_name[n] for n in PAYLOAD_NAMES if n in by_name]
    metas = [
        pb.TrunkPayloadMeta(name=str(m["name"]), cid=str(m["cid"]), nbytes=int(m["nbytes"]))
        for m in ordered
    ]
    header = pb.TrunkCheckpointHeader(
        run_id=str(run_id), checkpoint_json=canonical_json(to_plain(ckpt)).decode("utf-8"),
        payloads=metas, replicate=bool(replicate), holder_id=int(holder_id),
        lease_token=str(lease_token or ""),
    )
    if not ordered:
        yield pb.TrunkCheckpointFrame(header=header, payload_index=-1, last=True, found=found)
        return
    yield pb.TrunkCheckpointFrame(header=header, payload_index=-1, found=found)
    n_items = len(ordered)
    for index, item in enumerate(ordered):
        cid = str(item["cid"])
        expected_nbytes = int(item["nbytes"])
        sent = 0
        for piece in blobs.iter_chunks(cid, chunk_size=chunk, verify=True):
            sent += len(piece)
            is_last = (index == n_items - 1) and (sent >= expected_nbytes)
            yield pb.TrunkCheckpointFrame(
                payload_index=index,
                payload=piece,
                last=is_last,
                found=found,
            )


def stream_checkpoint_to_blobs(
    frames: Iterable[pb.TrunkCheckpointFrame],
    blobs: BlobStore,
    *,
    max_bytes: int | None = None,
    durable: bool = True,
) -> tuple[Any, list[dict[str, Any]], contextlib.ExitStack] | None:
    """Stream one checkpoint from ``frames`` directly into ``BlobStore`` temp files
    with O(chunk_size) peak RAM instead of buffering + joining full payloads.

    Returns ``(header, manifest, held_exit_stack)`` where ``held_exit_stack`` keeps
    every streamed CID pinned in ``blobs`` until the caller commits or aborts.
    Returns ``None`` on a ``found=False`` miss frame.
    """
    header = None
    writers: list[Any] = []
    received = 0
    held = contextlib.ExitStack()
    try:
        for frame in frames:
            if frame.HasField("header"):
                if header is not None:
                    raise TrunkHomeError("malformed checkpoint stream: header inside an open checkpoint")
                header = frame.header
                if not frame.found and not header.checkpoint_json and not header.payloads:
                    return None
                if max_bytes is not None and sum(int(m.nbytes) for m in header.payloads) > max_bytes:
                    raise TrunkHomeError("too_large")
                # Pin every named cid BEFORE its bytes are published. Collection of an earlier
                # refused put of the same content is deferred to a worker thread: pinned only
                # after the commit, the bytes could be retired between a writer finding the
                # path already present and the pin, and the checkpoint refused payload_missing.
                for m in header.payloads:
                    held.enter_context(blobs.hold_cid(str(m.cid)))
                writers = [
                    blobs.open_stream_writer(
                        expected_cid=str(m.cid),
                        expected_nbytes=int(m.nbytes),
                        max_bytes=int(m.nbytes),
                        durable=durable,
                    )
                    for m in header.payloads
                ]
            if header is None:
                raise TrunkHomeError("malformed checkpoint stream: payload before header")
            if frame.payload:
                index = int(frame.payload_index)
                if not 0 <= index < len(writers):
                    raise TrunkHomeError("malformed checkpoint stream: payload index")
                received += len(frame.payload)
                if max_bytes is not None and received > max_bytes:
                    raise TrunkHomeError("too_large")
                try:
                    writers[index].write(bytes(frame.payload))
                except ValueError as exc:
                    if str(exc) == "too_large":
                        raise TrunkHomeError("too_large") from exc
                    raise TrunkHomeError("checkpoint payload does not match its manifest") from exc
            if frame.last:
                manifest: list[dict[str, Any]] = []
                for meta, writer in zip(header.payloads, writers):
                    try:
                        cid, nbytes = writer.commit()
                    except ValueError as exc:
                        raise TrunkHomeError("checkpoint payload does not match its manifest") from exc
                    manifest.append({"name": str(meta.name), "cid": cid, "nbytes": int(nbytes)})
                writers = []
                return header, manifest, held
        if header is not None:
            raise TrunkHomeError("malformed checkpoint stream: truncated")
        return None
    except Exception:
        for w in writers:
            try:
                w.abort()
            except Exception:
                pass
        held.close()
        raise


def checkpoint_frames(
    run_id: str, ckpt: Mapping, payloads: Mapping[str, bytes], *, replicate: bool,
    chunk: int = _CHUNK, found: bool = True, holder_id: int = 0, lease_token: str = "",
) -> Iterator[pb.TrunkCheckpointFrame]:
    names = [n for n in PAYLOAD_NAMES if n in payloads]
    metas = [
        pb.TrunkPayloadMeta(name=n, cid=BlobStore.cid_of(bytes(payloads[n])), nbytes=len(payloads[n]))
        for n in names
    ]
    header = pb.TrunkCheckpointHeader(
        run_id=str(run_id), checkpoint_json=canonical_json(to_plain(ckpt)).decode("utf-8"),
        payloads=metas, replicate=bool(replicate), holder_id=int(holder_id),
        lease_token=str(lease_token or ""),
    )
    if not names:
        yield pb.TrunkCheckpointFrame(header=header, payload_index=-1, last=True, found=found)
        return
    yield pb.TrunkCheckpointFrame(header=header, payload_index=-1, found=found)
    for index, name in enumerate(names):
        for _offset, piece, last_piece in _chunks(bytes(payloads[name]), chunk):
            yield pb.TrunkCheckpointFrame(
                payload_index=index, payload=piece, last=(index == len(names) - 1 and last_piece),
                found=found,
            )


def parse_checkpoint_stream(
    frames: Iterable[pb.TrunkCheckpointFrame], *, max_bytes: int | None = None, single: bool = False,
) -> list[tuple[Any, dict[str, bytes]]]:
    """[(TrunkCheckpointHeader, {name: bytes})], payloads verified against
    the manifest. A GetCheckpoint miss is a header-only frame with
    found=false -> returned as (header, {}) with an empty checkpoint_json."""
    out: list[tuple[Any, dict[str, bytes]]] = []
    header = None
    buffers: list[list[bytes]] = []
    received = 0
    for frame in frames:
        if frame.HasField("header"):
            if header is not None:
                raise TrunkHomeError("malformed checkpoint stream: header inside an open checkpoint")
            header = frame.header
            buffers = [[] for _ in header.payloads]
            if max_bytes is not None and sum(int(m.nbytes) for m in header.payloads) > max_bytes:
                raise TrunkHomeError("too_large")
        if header is None:
            raise TrunkHomeError("malformed checkpoint stream: payload before header")
        if frame.payload:
            index = int(frame.payload_index)
            if not 0 <= index < len(buffers):
                raise TrunkHomeError("malformed checkpoint stream: payload index")
            received += len(frame.payload)
            if max_bytes is not None and received > max_bytes:
                raise TrunkHomeError("too_large")
            buffers[index].append(bytes(frame.payload))
        if frame.last:
            payloads: dict[str, bytes] = {}
            for meta, parts in zip(header.payloads, buffers):
                data = b"".join(parts)
                if len(data) != int(meta.nbytes) or BlobStore.cid_of(data) != str(meta.cid):
                    raise TrunkHomeError("checkpoint payload does not match its manifest")
                payloads[str(meta.name)] = data
            out.append((header, payloads))
            header = None
            buffers = []
            if single:
                break
    if header is not None:
        raise TrunkHomeError("malformed checkpoint stream: truncated")
    return out


def version_items(records: Sequence[dict], head: Mapping, *, chunk: int = _CHUNK) -> Iterator[pb.TrunkVersionItem]:
    """Relay side of FetchVersion: per record a header item, payload items
    (when the blob was loaded), ``last``; then exactly one head trailer
    (authoritative version, digest, sealed)."""
    for item in records:
        blob = item.get("blob")
        head_item = pb.TrunkVersionItem(
            header=True, record_json=canonical_json(item["record"]).decode("utf-8"),
            record_hash=str(item["record_hash"]), version=int(item["version"]), kind=str(item["kind"]),
            blob_cid=str(item["blob_cid"]), blob_available=bool(item["blob_available"]),
            blob_bytes=int(item["blob_bytes"]), last=blob is None,
        )
        yield head_item
        if blob is not None:
            for _offset, piece, last_piece in _chunks(blob, chunk):
                yield pb.TrunkVersionItem(payload=piece, last=last_piece, version=int(item["version"]))
    yield pb.TrunkVersionItem(
        trailer=True, last=True, head_version=int(head.get("version", 0)),
        head_digest=str(head.get("digest", "")), sealed=bool(head.get("sealed", False)),
        stale=bool(head.get("stale", False)),
        authoritative_version=int(head.get("authoritative_version", head.get("version", 0))),
    )


def parse_version_stream(items: Iterable[pb.TrunkVersionItem]) -> tuple[list[dict], dict]:
    """(records, head) from a FetchVersion stream. Each record: ``{record,
    record_hash, version, kind, blob_cid, blob_available, blob_bytes,
    blob}`` with the record hash re-derived locally and a delivered blob
    verified against ``blob_cid``. Exactly one trailer, last in the stream,
    carries the authoritative head ``{version, digest, sealed}``; a stream
    without one, with two, or with anything after it is malformed."""
    out: list[dict] = []
    head: dict | None = None
    current: dict | None = None
    parts: list[bytes] = []
    for item in items:
        if head is not None:
            raise TrunkHomeError("malformed version stream: item after the trailer")
        if item.trailer:
            if current is not None:
                raise TrunkHomeError("malformed version stream: trailer inside an open record")
            head = {"version": int(item.head_version), "digest": str(item.head_digest),
                    "sealed": bool(item.sealed), "stale": bool(item.stale),
                    "authoritative_version": int(item.authoritative_version or item.head_version)}
            continue
        if item.header:
            if current is not None:
                raise TrunkHomeError("malformed version stream: header inside an open record")
            record = json.loads(item.record_json)
            if blake(item.record_json.encode("utf-8")) != str(item.record_hash):
                raise TrunkHomeError(f"version {item.version}: record hash mismatch")
            if int(record.get("version", -1)) != int(item.version):
                raise TrunkHomeError(f"version {item.version}: record names another version")
            current = {
                "record": record, "record_hash": str(item.record_hash), "version": int(item.version),
                "kind": str(item.kind), "blob_cid": str(item.blob_cid),
                "blob_available": bool(item.blob_available), "blob_bytes": int(item.blob_bytes),
                "blob": None,
            }
            parts = []
        if current is None:
            raise TrunkHomeError("malformed version stream: payload before header")
        if item.payload:
            parts.append(bytes(item.payload))
        if item.last:
            if parts:
                blob = b"".join(parts)
                if BlobStore.cid_of(blob) != current["blob_cid"]:
                    raise TrunkHomeError(f"version {current['version']}: blob failed verification")
                current["blob"] = blob
            out.append(current)
            current = None
            parts = []
    if current is not None:
        raise TrunkHomeError("malformed version stream: truncated record")
    if head is None:
        raise TrunkHomeError("malformed version stream: no trailer")
    return out, head


def absolute_frames(meta: Mapping | None, blob: bytes | None, *, chunk: int = _CHUNK) -> Iterator[pb.TrunkAbsoluteFrame]:
    """Relay side of FetchAbsolute."""
    if meta is None:
        yield pb.TrunkAbsoluteFrame(header=True, found=False, last=True)
        return
    header = pb.TrunkAbsoluteFrame(
        header=True, found=True, fragment_id=int(meta.get("fragment_id", 0)), version=int(meta["version"]),
        digest=str(meta["digest"]), cid=str(meta["cid"]), term=int(meta["term"]),
        total_bytes=int(meta["nbytes"]), url=str(meta.get("url", "")), last=blob is None,
    )
    yield header
    if blob is None:
        return
    for _offset, piece, last_piece in _chunks(blob, chunk):
        yield pb.TrunkAbsoluteFrame(payload=piece, last=last_piece)


def parse_absolute_stream(frames: Iterable[pb.TrunkAbsoluteFrame]) -> tuple[dict | None, bytes | None]:
    """(meta, blob) -- meta None when not found; blob None when the stream
    was metadata-only; a delivered blob is verified against its cid."""
    meta: dict | None = None
    parts: list[bytes] = []
    seen_header = False
    payload_seen = False
    for frame in frames:
        if frame.header:
            seen_header = True
            if not frame.found:
                return None, None
            meta = {
                "fragment_id": int(frame.fragment_id), "version": int(frame.version),
                "digest": str(frame.digest), "cid": str(frame.cid), "term": int(frame.term),
                "nbytes": int(frame.total_bytes), "url": str(frame.url),
            }
        if frame.payload:
            payload_seen = True
            parts.append(bytes(frame.payload))
    if not seen_header:
        raise TrunkHomeError("malformed absolute stream: no header")
    if meta is None:
        return None, None
    if not payload_seen:
        return meta, None
    blob = b"".join(parts)
    if len(blob) != int(meta["nbytes"]) or BlobStore.cid_of(blob) != meta["cid"]:
        raise TrunkHomeError("absolute failed verification")
    return meta, blob


def blob_chunks(blob: bytes, *, chunk: int = _CHUNK) -> Iterator[pb.BlobChunk]:
    total = len(blob)
    for _offset, piece, last_piece in _chunks(blob, chunk):
        yield pb.BlobChunk(payload=piece, last_chunk=last_piece, total_bytes=total)


def collect_blob_chunks(chunks: Iterable[pb.BlobChunk], cid: str) -> bytes:
    parts: list[bytes] = []
    total = None
    for c in chunks:
        parts.append(bytes(c.payload))
        total = int(c.total_bytes)
    data = b"".join(parts)
    if total is not None and len(data) != total:
        raise TrunkHomeError(f"truncated blob {cid}: {len(data)} != {total}")
    if BlobStore.cid_of(data) != str(cid):
        raise TrunkHomeError(f"blob {cid} failed verification")
    return data


def rpc_status(exc: BaseException) -> str:
    """A short, log-safe status for a failed peer RPC."""
    if isinstance(exc, grpc.RpcError):
        try:
            return f"{exc.code().name}:{exc.details()}"  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            return type(exc).__name__
    return f"{type(exc).__name__}:{exc}"
