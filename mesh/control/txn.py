"""Partition-local transaction engine (CONTRACTS.md Part A A0-07..A0-25, A7-04).

One logical effect = one etcd Txn under one partition prefix P, a single conjunction
of compares (never OR), a success set that writes the effect plus its create-only
OperationReceipt ``op/<q>`` in the same transaction, and an EMPTY failure set
(A0-11: failure has zero operations; diagnosis is a separate linearizable read).

``commit`` implements the receipt protocol of A0-15..A0-17:

1. Linearizably read ``op/q`` and the effect's input rows at one revision. A stored
   receipt with the same payload hash is SUCCESS_EQUIVALENT with the original result;
   a different hash is REFUSED_CONFLICT. Nothing executes again.
2. Build the conjunction from those rows (every mutable input guarded by C-09).
3. Submit. On a failed compare, re-read the receipt and the guarded keys at one
   revision: a receipt wins; otherwise the caller's classifier reports the specific
   rejection, or (when the inputs merely moved) the effect is rebuilt and retried.
4. A lost reply is UNKNOWN_COMMIT unless a receipt query proves the commit. It is
   never reported as a rejection and no other operation is substituted for ``q``.
"""

from __future__ import annotations

import hashlib
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus, RefusalReason, parse_refusal_reason

from . import schema as S
from .client import AmbiguousCommit, Cmp, Compacted, Delete, EtcdControlStore, Put, Row, StoreError, StoreUnavailable

DEFAULT_MAX_TXN_OPS = 100          # A0-11 / B3.4.5 limits.max_txn_ops
MAX_REQUEST_BYTES = 1 << 20        # A0-11
MAX_VALUE_BYTES = 64 * 1024        # A0-11 control value cap
EMPTY_ARCHIVE_CID = ids.cid(cbor.encode([]))   # G15


_SEALED_MAX_OPS: dict[str, int] = {}
_SEALED_REPLAY_WINDOW: dict[str, int] = {}
_SEALED_BYTES: dict[str, tuple[int, int]] = {}      # run_id -> (max_request_bytes, max_value_bytes)


_SEALED_HEAD_WINDOW: dict[str, int] = {}


def sealed_head_window(run_id: str) -> int | None:
    """The verified RunObject's retained_head_window for this run, once sealed (B3.3.5)."""
    return _SEALED_HEAD_WINDOW.get(run_id)


def seal_limits(run_id: str, *, max_txn_ops: int, replay_window_keys: int | None = None,
                max_request_bytes: int | None = None, max_value_bytes: int | None = None,
                retained_head_window: int | None = None) -> None:
    """Install a run's sealed ``limits.max_txn_ops`` (B3.4.5) for every Txn built in that run.

    Called when a verified RunObject is loaded (genesis, relay boot). A sealed value can only
    be lowered within a process, never raised above the contract cap of 100.
    """
    if isinstance(max_txn_ops, bool) or not isinstance(max_txn_ops, int) or not 1 <= max_txn_ops <= DEFAULT_MAX_TXN_OPS:
        raise ValueError("max_txn_ops must be 1..100")
    # Check immutable seals before changing ANY process state.
    if retained_head_window is not None and _SEALED_HEAD_WINDOW.get(run_id, retained_head_window) != retained_head_window:
        raise ValueError("retained_head_window seal cannot change within a run")
    if replay_window_keys is not None and _SEALED_REPLAY_WINDOW.get(run_id, replay_window_keys) != replay_window_keys:
        raise ValueError("replay window seal cannot change within a run")
    cur = _SEALED_MAX_OPS.get(run_id)
    _SEALED_MAX_OPS[run_id] = max_txn_ops if cur is None else min(cur, max_txn_ops)
    if max_request_bytes is not None or max_value_bytes is not None:
        req = min(max_request_bytes or MAX_REQUEST_BYTES, MAX_REQUEST_BYTES)
        val = min(max_value_bytes or MAX_VALUE_BYTES, MAX_VALUE_BYTES)
        cur_b = _SEALED_BYTES.get(run_id)
        _SEALED_BYTES[run_id] = (req, val) if cur_b is None else (min(cur_b[0], req), min(cur_b[1], val))
    if retained_head_window is not None:
        prev_w = _SEALED_HEAD_WINDOW.setdefault(run_id, retained_head_window)
        if prev_w != retained_head_window:
            raise ValueError("retained_head_window seal cannot change within a run")
    if replay_window_keys is not None:
        prev = _SEALED_REPLAY_WINDOW.setdefault(run_id, replay_window_keys)
        if prev != replay_window_keys:
            raise ValueError("replay window seal cannot change within a run")


def value_cap(run_id: str) -> int:
    """The effective per-value byte cap (sealed limit, never above the contract ceiling)."""
    return _SEALED_BYTES.get(run_id, (MAX_REQUEST_BYTES, MAX_VALUE_BYTES))[1]


def request_cap(run_id: str) -> int:
    """Effective sealed request cap, including every original guard and write."""
    return _SEALED_BYTES.get(run_id, (MAX_REQUEST_BYTES, MAX_VALUE_BYTES))[0]


def _varint_len(n: int) -> int:
    n = int(n)
    out = 1
    while n >= 0x80:
        n >>= 7
        out += 1
    return out


def _ld(n: int) -> int:
    """Bytes of one length-delimited protobuf field carrying n payload bytes (1-byte tag)."""
    return 1 + _varint_len(n) + n


class LimitExceeded(DynError):
    def __init__(self, msg: str):
        super().__init__(DynStatus.REFUSED_LIMIT, msg)


def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def payload_hash(payload: dict) -> bytes:
    """``payload_hash`` of a signed semantic payload map (A0-14): SHA-256 of canonical bytes."""
    return sha256(cbor.encode(payload))


def q_key(*parts) -> str:
    """Path-safe idempotency key ``q`` from its logical components (A0-14).

    Components are joined with ``.``; any component that is not a safe ASCII token is
    replaced by the hex SHA-256 prefix of its canonical encoding so ``q`` stays one
    path component and remains injective for distinct component tuples.
    """
    out = []
    for p in parts:
        if isinstance(p, bool):
            raise ValueError("bool in q")
        s = p.hex() if isinstance(p, (bytes, bytearray)) else str(p)
        if not s or len(s) > 64 or not all(c.isalnum() or c in "-_:" for c in s):
            s = "h" + sha256(cbor.encode(p if not isinstance(p, bytearray) else bytes(p))).hex()[:40]
        out.append(s)
    q = ".".join(out)
    S.component(q)
    return q


@dataclass(frozen=True)
class ElectionGuard:
    """C-04 E(s): the lease-attached LeaderRecord as read when the leader was elected."""

    suffix: str
    leader_revision: int
    value: bytes
    lease_id: int


def require_service(g: ElectionGuard, partition: S.Partition, service: str) -> None:
    """A transaction may only use the election of the service the contract names (E(<service>))."""
    if g.suffix != S.svc_key(service, partition) or not g.lease_id:
        raise Refuse(DynStatus.RETRY_NOT_LEADER, f"guard is not E({service}) in {partition.label}")
    rec = S.LEADER_RECORD.decode(g.value)
    if rec["service"] != service or rec["partition"] != partition.partition or rec["lease_id"] != str(g.lease_id):
        raise Refuse(DynStatus.RETRY_NOT_LEADER, f"LeaderRecord is not E({service})")


@dataclass
class Outcome:
    status: DynStatus
    revision: int = 0
    result: str = ""
    receipt: dict | None = None
    detail: str = ""
    refusal_reason: RefusalReason = RefusalReason.UNSPECIFIED

    @property
    def ok(self) -> bool:
        return self.status in (DynStatus.OK, DynStatus.IDEMPOTENT_REPLAY)


class Txn:
    """Conjunctive compare/write builder for one partition."""

    def __init__(self, partition: S.Partition, *, max_ops: int = DEFAULT_MAX_TXN_OPS):
        self.p = partition
        self.max_ops = min(int(max_ops), DEFAULT_MAX_TXN_OPS, _SEALED_MAX_OPS.get(partition.run_id, DEFAULT_MAX_TXN_OPS))
        self.compares: list[Cmp] = []
        self.success: list[Put | Delete] = []
        self.guarded: list[str] = []      # suffixes whose rows the failure diagnosis re-reads
        self.has_policy = False           # a Q compare marks a policy-governed new effect (A0-09)
        self.value_len_floor: dict[str, int] = {}   # budgeting only: key -> largest value length it may hold
        self.written: list[str] = []
        self._seen_writes: set[str] = set()

    # -- compares (A0-07) ------------------------------------------------------
    def _guard(self, suffix: str) -> None:
        if suffix not in self.guarded:
            self.guarded.append(suffix)

    def absent(self, suffix: str) -> "Txn":                         # C-01 Z(k)
        self.compares.append(Cmp(self.p.key(suffix), "VERSION", "EQUAL", 0))
        self._guard(suffix)
        return self

    def value(self, suffix: str, value: bytes) -> "Txn":            # C-02 V(k,v)
        self.compares.append(Cmp(self.p.key(suffix), "VALUE", "EQUAL", bytes(value)))
        self._guard(suffix)
        return self

    def mod(self, suffix: str, revision: int) -> "Txn":             # C-03 M(k,r)
        self.compares.append(Cmp(self.p.key(suffix), "MOD", "EQUAL", int(revision)))
        self._guard(suffix)
        return self

    def row(self, suffix: str, row: Row | None) -> "Txn":           # C-09 R(k) (Z when absent)
        if row is None:
            return self.absent(suffix)
        if self.p.key(suffix) != row.key:
            raise ValueError(f"row {row.key} is not {self.p.key(suffix)}")
        self.mod(suffix, row.mod_revision)
        self.compares.append(Cmp(row.key, "VALUE", "EQUAL", row.value))
        return self

    def present(self, suffix: str, *, lease_id: int | None = None) -> "Txn":
        # etcd gives an absent key lease zero. Exact NONZERO lease equality
        # therefore proves both presence and attachment in the same predicate:
        # (version > 0 AND lease == id) iff (lease == id), for id != 0.
        # lease() retains its mandatory zero rejection and guarded-key tracking.
        if lease_id is not None:
            if type(lease_id) is not int or lease_id == 0:
                raise ValueError("presence with lease requires a nonzero integer lease id")
            return self.lease(suffix, lease_id)
        self.compares.append(Cmp(self.p.key(suffix), "VERSION", "GREATER", 0))
        self._guard(suffix)
        return self

    def lease(self, suffix: str, lease_id: int) -> "Txn":
        if not lease_id:
            raise ValueError("lease compare requires a nonzero lease id (A0-25)")
        self.compares.append(Cmp(self.p.key(suffix), "LEASE", "EQUAL", int(lease_id)))
        self._guard(suffix)
        return self

    def lineage(self, binding: dict) -> "Txn":                      # C-07 L
        return self.value("lineage", S.LINEAGE_BINDING.encode(binding))

    def leader(self, g: ElectionGuard, *, service: str | None = None) -> "Txn":   # C-04 E(s)
        if service is not None:
            require_service(g, self.p, service)
        self.present(g.suffix)
        self.mod(g.suffix, g.leader_revision)
        self.compares.append(Cmp(self.p.key(g.suffix), "VALUE", "EQUAL", g.value))
        self.compares.append(Cmp(self.p.key(g.suffix), "LEASE", "EQUAL", g.lease_id))
        return self

    def policy(self, row: Row | None, *, refuse_closed: bool = True,
               supported_versions=(1,)) -> "Txn":   # C-06 Q(pv)
        # FIN-SCHEMA-1/R1-P1: unported actors retain their v1-only boundary.
        # Merely encountering a committed v2 copy must not enable old semantics.
        if row is None:
            raise Refuse(DynStatus.REFUSED_POLICY, "no committed policy in this partition")
        supported_versions = S.supported_versions(supported_versions)
        decoder = S.POLICY_COPIES if 2 in supported_versions else S.POLICY_COPY
        policy = decoder.decode(row.value)
        if policy["v"] not in supported_versions:
            raise Refuse(DynStatus.UNKNOWN_FIELD, "unsupported policy version at this actor")
        if refuse_closed and policy["run_status"] == "CLOSED":
            raise Refuse(DynStatus.REFUSED_POLICY, "run is CLOSED")
        self.compares.append(Cmp(row.key, "VERSION", "EQUAL", row.version))
        self.has_policy = True
        from .native_source_clock import configure
        configure(self, policy)
        return self.row(S.Partition.suffix_of(self.p, row.key), row)

    def enabled(self, route: Row | None) -> "Txn":
        """A0-09 / B3.4.4: a policy-governed new effect requires the partition's locally committed
        RouteRecord with ``enabled=true``, compared with C-09 so a concurrent disable aborts it."""
        if route is None:
            raise Refuse(DynStatus.REFUSED_POLICY, "partition has no committed route record")
        rec = S.ROUTE_RECORD.decode(route.value)
        if not rec["enabled"]:
            raise Refuse(DynStatus.REFUSED_POLICY, f"partition {self.p.label} is disabled")
        if rec["domain"] != self.p.domain or rec["partition"] != self.p.partition:
            raise Refuse(DynStatus.REFUSED_STATE, "route record names another partition")
        if "route" not in self.guarded:
            self.row("route", route)
        return self

    # -- writes ------------------------------------------------------------------
    def _write(self, suffix: str) -> None:
        if suffix in self._seen_writes:
            raise ValueError(f"duplicate write to {suffix} in one transaction")
        self._seen_writes.add(suffix)
        self.written.append(suffix)

    def put(self, suffix: str, value: bytes, *, lease: int = 0) -> "Txn":
        top = suffix.split("/", 1)[0]
        if top in ("sess", "auth", "svc") and not lease:
            raise ValueError(f"{top}/ keys must attach a nonzero lease (A0-25)")
        cap = _SEALED_BYTES.get(self.p.run_id, (MAX_REQUEST_BYTES, MAX_VALUE_BYTES))[1]
        if len(value) > cap:
            raise LimitExceeded(f"value for {suffix} is {len(value)} bytes > {cap}")
        self._write(suffix)
        self.success.append(Put(self.p.key(suffix), bytes(value), lease))
        return self

    def delete(self, suffix: str) -> "Txn":
        self._write(suffix)
        self.success.append(Delete(self.p.key(suffix)))
        return self

    # -- receipts and replay windows ----------------------------------------------
    def receipt(self, q: str, phash: bytes, result: str, binding: dict, *, extra_affected: Sequence[str] = ()) -> dict:
        """C-08 D(q): Z(op/q) and write the OperationReceipt (A0-15). Call after all effect writes."""
        affected = list(self.written) + [k for k in extra_affected if k not in self.written]
        dd = sha256(cbor.encode({"q": q, "payload_hash": phash, "result": result, "affected_keys": affected}))
        rec = {"v": 1, "q": q, "payload_hash": phash, "result": result, "affected_keys": affected,
               "decision_digest": dd, "term": 1, **S.binding_of(binding)}
        self.absent(S.rest("op", q))
        self.put(S.rest("op", q), S.OPERATION_RECEIPT.encode(rec))
        return rec

    def charge_replay(self, scope: str, index: Row | None, *, slots: int = 1, live_window: int,
                      source_lineage: str, reserved: bool = False, reserve: int = 0) -> None:
        """Consume ``slots`` (from the reserved pool when ``reserved``) and optionally reserve ``reserve``
        more for the SAME workflow's later receipts, so it can never be stranded mid-way (A0-18)."""
        """A0-18: compare R(replay/index/<scope>) and consume ``slots`` live-window slots atomically."""
        suffix = S.rest("replay", "index", scope)
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            raise ValueError("slots must be a positive integer")
        sealed = _SEALED_REPLAY_WINDOW.get(self.p.run_id)
        if sealed is not None and live_window != sealed:
            raise Refuse(DynStatus.REFUSED_STATE, f"replay window {live_window} != sealed {sealed} (B3.10.7)")
        if index is None:
            cur = {"v": 1, "term": 1, "scope": scope, "retired_sequence_floor": 0, "live_window": live_window,
                   "occupancy": 0, "reserved_slots": 0, "archive_cid": EMPTY_ARCHIVE_CID,
                   "source_lineage": source_lineage}
        else:
            cur = S.REPLAY_INDEX.decode(index.value)
            if cur["scope"] != scope or cur["source_lineage"] != source_lineage or cur["live_window"] != live_window:
                raise Refuse(DynStatus.REFUSED_STATE, f"replay index {scope} does not match the sealed scope/lineage/window")
        free = cur["live_window"] - cur["occupancy"] - cur["reserved_slots"]
        if reserved:
            if cur["reserved_slots"] < slots:
                raise LimitExceeded(f"replay scope {scope}: not enough reserved slots")
            new = dict(cur, occupancy=cur["occupancy"] + slots, reserved_slots=cur["reserved_slots"] - slots,
                       term=cur["term"] + 1 if index is not None else cur["term"])
        else:
            if free < slots + reserve:
                raise LimitExceeded(f"replay scope {scope}: window full ({cur['occupancy']}/{cur['live_window']})")
            new = dict(cur, occupancy=cur["occupancy"] + slots, reserved_slots=cur["reserved_slots"] + reserve,
                       term=cur["term"] + 1 if index is not None else cur["term"])   # A0-05
        self.row(suffix, index)
        self.put(suffix, S.REPLAY_INDEX.encode(new))

    # -- size / budget (A0-11) ------------------------------------------------------
    @property
    def op_count(self) -> int:
        return len(self.compares) + len(self.success)

    def check_budget(self) -> None:
        from .native_source_clock import finalize
        finalize(self)
        if self.op_count > self.max_ops:
            raise LimitExceeded(f"transaction needs {self.op_count} operations > cap {self.max_ops}")
        size = self.request_bytes()
        cap = request_cap(self.p.run_id)
        if size > cap:
            raise LimitExceeded(f"transaction request {size} bytes > {cap}")


    def request_bytes(self) -> int:
        """Exact upper bound of the etcdserverpb.TxnRequest protobuf size of this transaction."""
        total = 0
        for c in self.compares:
            k = len(c.key.encode())
            body = 2 + 2 + _ld(k)                     # result + target enums, key
            if c.range_end is not None:
                body += 1 + _ld(len(c.range_end.encode()))  # Compare.range_end is protobuf field 64
            if isinstance(c.value, (bytes, bytearray)):
                body += _ld(max(len(c.value), self.value_len_floor.get(c.key, 0)))
            else:
                body += 1 + _varint_len(max(0, int(c.value)))
            total += _ld(body)
        for o in self.success:
            k = len(o.key.encode())
            if isinstance(o, Put):
                inner = _ld(k) + _ld(max(len(o.value), self.value_len_floor.get(o.key, 0))) + \
                    (1 + _varint_len(o.lease) if o.lease else 0)
            else:
                inner = _ld(k)
            total += _ld(_ld(inner))                  # RequestOp{request_put|request_delete_range}
        return total


@dataclass
class Reads:
    """Rows read linearizably at one revision; ``get(suffix)`` returns Row or None."""

    partition: S.Partition
    revision: int
    rows: dict[str, Row | None] = field(default_factory=dict)

    def get(self, suffix: str) -> Row | None:
        return self.rows.get(self.partition.key(suffix))

    def decoded(self, suffix: str, schema: S.Schema) -> dict | None:
        r = self.get(suffix)
        return None if r is None else schema.decode(r.value)


def read(store: EtcdControlStore, partition: S.Partition, suffixes: Iterable[str]) -> Reads:
    keys = list(dict.fromkeys(partition.key(s) for s in suffixes))
    rows, rev = store.get_many(keys)
    return Reads(partition, rev, rows)


class Refuse(Exception):
    """Raised by a builder to refuse without submitting (local predicate failed)."""

    def __init__(self, status: DynStatus, detail: str = "", *, refusal_reason: RefusalReason | int = RefusalReason.UNSPECIFIED):
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.refusal_reason = parse_refusal_reason(int(refusal_reason))


def _receipt_outcome(rec_row: Row, phash: bytes, revision: int) -> Outcome:
    """Receipt-backed outcome; its revision is the receipt's COMMIT revision (mod_revision), A0-23."""
    rec = S.OPERATION_RECEIPT.decode(rec_row.value)
    if rec["payload_hash"] == phash:
        return Outcome(DynStatus.IDEMPOTENT_REPLAY, rec_row.mod_revision, rec["result"], rec)
    return Outcome(DynStatus.PAYLOAD_FORK, rec_row.mod_revision, rec["result"], rec, "same q, different payload hash")


# -- T-63 S1 replay archive lookups (C-RC2-16) --------------------------------------------------------
ARCHIVE_PAGE_BYTES = 16 * 1024


def archive_bucket(q: str) -> str:
    """Archive pages for ``q`` live under ``replay/archive/<bucket>/`` (2-byte SHA-256 prefix)."""
    return hashlib.sha256(q.encode()).hexdigest()[:4]


def decode_archive_page(value: bytes) -> list[dict]:
    page = cbor.decode(value)
    if not isinstance(page, list) or cbor.sorted_iarray(page, ("q",)) != page \
            or any(not isinstance(e, dict) or set(e) != {"q", "receipt", "revision"} for e in page):
        raise DynError(DynStatus.RECORD_REJECTED, "replay archive page is not a canonical iarray(q)")
    return page


def archived_receipt(store: EtcdControlStore, partition: S.Partition, q: str, revision: int) -> Row | None:
    """The archived OperationReceipt of ``q`` as of ``revision`` (one linearizable range at that revision),
    presented as the original op row: value = the original receipt bytes, mod_revision = its commit revision."""
    rows, _ = store.range_prefix(partition.key(S.rest("replay", "archive", archive_bucket(q))) + "/", revision=revision)
    for row in rows:
        for e in decode_archive_page(row.value):
            if e["q"] == q:
                rec = S.OPERATION_RECEIPT.decode(e["receipt"])
                if rec["q"] != q:
                    raise DynError(DynStatus.RECORD_REJECTED, "archived receipt names another q")
                return Row(partition.key(S.rest("op", q)), e["receipt"], e["revision"], e["revision"], 1, 0)
    return None


def get_receipt(store: EtcdControlStore, partition: S.Partition, q: str, *, attempts: int = 3) -> tuple[Row | None, int]:
    """Live ``op/q`` or, if absent, its archived receipt at the SAME revision (A0-15 survives T-63).
    A compaction between the two reads restarts the whole lookup at a fresh revision; if it never
    completes, StoreUnavailable (callers map it to RETRY_UNAVAILABLE), never a partial answer."""
    for _ in range(max(1, attempts)):
        row, rev = store.get(partition.key(S.rest("op", q)))
        if row is not None:
            return row, rev
        try:
            return archived_receipt(store, partition, q, rev), rev
        except Compacted:
            continue
        except (StoreError, DynError) as exc:
            raise StoreUnavailable(f"receipt archive for {q} unreadable: {exc}") from None
    raise StoreUnavailable(f"receipt lookup for {q} kept racing compaction")


Builder = Callable[[Reads], Txn]
Classifier = Callable[[Reads], "DynStatus | None"]


def apply_enablement(txn: "Txn", reads: Reads) -> "Txn":
    """Every policy-governed effect built from ``reads`` is also gated on the route row (A0-09)."""
    if txn.has_policy:
        txn.enabled(reads.get("route"))
    return txn


def commit(store: EtcdControlStore, partition: S.Partition, *, q: str, phash: bytes,
           read_suffixes: Sequence[str], build: Builder, classify: Classifier | None = None,
           attempts: int = 8, query_attempts: int = 5,
           retry_min_ms: int = 100, retry_max_ms: int = 5000, deadline: float | None = None) -> Outcome:
    """Execute one idempotent effect ``q`` under the A0-15..A0-17 receipt protocol."""
    op_suffix = S.rest("op", q)
    suffixes = [op_suffix, *read_suffixes, "route"]
    delay = retry_min_ms / 1000.0
    last_detail = ""
    for _ in range(max(1, attempts)):
        if deadline is not None and time.monotonic() >= deadline:
            return Outcome(DynStatus.REFUSED_DEADLINE)
        try:
            reads = read(store, partition, suffixes)
        except StoreUnavailable as exc:
            return Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
        rec = reads.get(op_suffix)
        if rec is None:
            try:
                rec = archived_receipt(store, partition, q, reads.revision)
            except Compacted:
                last_detail = "archive lookup raced compaction; re-read"
                continue                   # restart the whole live+archive lookup at a fresh revision
            except (StoreUnavailable, StoreError, DynError) as exc:
                # an unreadable archive proves nothing: never build a new effect from an incomplete lookup
                return Outcome(DynStatus.RETRY_UNAVAILABLE, detail=f"receipt archive unavailable: {exc}")
        if rec is not None:
            return _receipt_outcome(rec, phash, reads.revision)
        try:
            txn = apply_enablement(build(reads), reads)
        except Refuse as r:
            return Outcome(r.status, reads.revision, detail=r.detail, refusal_reason=r.refusal_reason)
        except DynError as e:
            return Outcome(e.status, reads.revision, detail=str(e), refusal_reason=e.refusal_reason)
        if not any(c.key == partition.key(op_suffix) for c in txn.compares):
            raise ValueError("builder must call Txn.receipt(q, ...) (A0-15)")
        txn.check_budget()
        if deadline is not None and time.monotonic() >= deadline:
            return Outcome(DynStatus.REFUSED_DEADLINE)
        try:
            res = store.txn(txn.compares, txn.success)
        except StoreUnavailable as exc:
            return Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
        except StoreError as exc:
            # Definite server refusals: too many ops / oversize -> LIMIT; an expired attached
            # lease -> STATE (the guarded authority is gone). Nothing was applied.
            st = {3: DynStatus.REFUSED_LIMIT, 5: DynStatus.REFUSED_STATE}.get(exc.code, DynStatus.RETRY_UNAVAILABLE)
            return Outcome(st, detail=str(exc))
        except AmbiguousCommit as exc:
            return resolve_unknown(store, partition, q, phash, attempts=query_attempts,
                                   detail=str(exc), deadline=deadline)
        if res.succeeded:
            stored = [o for o in txn.success if isinstance(o, Put) and o.key == partition.key(op_suffix)][0]
            rec = S.OPERATION_RECEIPT.decode(stored.value)
            return Outcome(DynStatus.OK, res.revision, rec["result"], rec)
        # Failed conjunction: receipt and guarded keys at one revision (A0-16).
        try:
            after = read(store, partition, [op_suffix, *txn.guarded])
            rec = after.get(op_suffix) or archived_receipt(store, partition, q, after.revision)
        except (StoreUnavailable, StoreError, DynError) as exc:
            return Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
        if rec is not None:
            return _receipt_outcome(rec, phash, after.revision)
        if classify is not None:
            st = classify(after)
            if st is not None:
                return Outcome(st, after.revision, detail="compare failed")
        last_detail = "guarded rows changed; rebuilt"
        pause = delay * (0.5 + random.random())
        if deadline is not None:
            pause = min(pause, max(0, deadline - time.monotonic()))
        time.sleep(pause)
        delay = min(delay * 2, retry_max_ms / 1000.0)
    return Outcome(DynStatus.RETRY_UNAVAILABLE, detail=f"contention after {attempts} attempts: {last_detail}")


def resolve_unknown(store: EtcdControlStore, partition: S.Partition, q: str, phash: bytes, *,
                    attempts: int = 5, detail: str = "", deadline: float | None = None) -> Outcome:
    """A7-04: query op/q linearizably; only a matching receipt proves commit."""
    delay = 0.1
    for attempt in range(max(1, attempts)):
        if attempt:
            if deadline is not None and time.monotonic() + delay >= deadline:
                break
            time.sleep(delay)
            delay = min(delay * 2, 2.0)
        if deadline is not None and time.monotonic() >= deadline:
            break
        try:
            with store.request_deadline(deadline) if deadline is not None else nullcontext():
                row, rev = get_receipt(store, partition, q)
        except (StoreUnavailable, StoreError, DynError):
            continue  # An unreadable receipt leaves the original mutation unresolved.
        if row is not None:
            out = _receipt_outcome(row, phash, rev)
            if out.status == DynStatus.IDEMPOTENT_REPLAY:
                return Outcome(DynStatus.OK, row.mod_revision, out.result, out.receipt, "resolved after lost reply")
            return out
        # Absence through rev also leaves the original request ambiguous (A0-17).
    return Outcome(DynStatus.UNKNOWN_COMMIT, detail=detail or "reply lost; resubmit the identical q")


def submit_raw(store: EtcdControlStore, txn: Txn) -> tuple[bool | None, int, str]:
    """Submit a transaction with no op receipt (T-09-style in-place idempotency).

    Returns (True, rev) on commit, (False, rev) on a failed compare, (None, 0) when the
    outcome is unknown; the caller resolves unknown outcomes from its own in-place rows.
    """
    txn.check_budget()
    try:
        res = store.txn(txn.compares, txn.success)
    except AmbiguousCommit as exc:
        return None, 0, str(exc)
    return res.succeeded, res.revision, ""


@dataclass(frozen=True)
class CandidateRows:
    """Partition-local accepted inputs, not proof-body fields or read hints."""
    parent: str
    assignment: str
    assignment_source: str
    evidence: str
    consumed_vector: str
    filtered_set: str
    cut: str
    proof: str

    def keys(self):
        keys = tuple(vars(self).values())
        if (any(type(k) is not str or not k or k.startswith('/') or '..' in k.split('/') for k in keys)
                or len(set(keys)) != len(keys)):
            raise Refuse(DynStatus.REFUSED_BINDING, 'distinct local candidate source keys required')
        return keys


@dataclass(frozen=True)
class CandidateGuard:
    """Exact reviewed full-proof inputs plus the complete local source read set.

    policy_authority is OwnerPolicy.authenticate's immutable signed-plan result.
    Its blob reader returns CID-checked immutable closure, never mutable sources.
    Both pure input authenticators must depend only on source_rows and the
    declared input rows at this revision. Servicefinish owns those readers;
    there is no default authenticator or production activation switch here.
    """
    inputs: object
    rows: CandidateRows
    signed_proof: bytes
    source_rows: tuple[tuple[str, Row | None], ...]
    policy_authority: object
    fetch_blob: Callable

    @property
    def source_keys(self):
        if (type(self.source_rows) is not tuple or not self.source_rows
                or any(type(entry) is not tuple or len(entry) != 2 for entry in self.source_rows)):
            raise Refuse(DynStatus.REFUSED_RECEIPT, 'authenticated source snapshots required')
        return tuple(key for key, _ in self.source_rows)

    def read_keys(self):
        from mesh.runtime.fleet_proofs import CandidateInputs
        if type(self.inputs) is not CandidateInputs or type(self.rows) is not CandidateRows:
            raise Refuse(DynStatus.REFUSED_POLICY, 'full candidate inputs/rows required')
        if (not self.source_keys or type(self.source_keys) is not tuple
                or len(set(self.source_keys)) != len(self.source_keys)
                or any(type(k) is not str or not k or k.startswith('/') for k in self.source_keys)
                or any(row is not None and type(row) is not Row for _, row in self.source_rows)):
            raise Refuse(DynStatus.REFUSED_RECEIPT, 'complete authenticated source keys required')
        a = S.ASSIGNMENT_EVIDENCE.decode(self.inputs.assignment_bytes)
        keys = ['lineage', 'policy', 'route', 'genesis', *self.rows.keys(), *self.source_keys]
        if self.inputs.kind != 'faa':
            keys.append('own/' + self.inputs.object_id)
        for role in ('owner', 'verifier'):
            pid, inc = a[role+'_pid'], a[role+'_inc']
            keys += [f'auth/{pid}/{inc}', f'pterm/{pid}', f'fence/{pid}/{inc}']
        return tuple(dict.fromkeys(keys))

    def identity(self):
        """Include this in the original operation hash; retries cannot swap proof."""
        self.read_keys()
        # Receipt lookup must not re-run authority/qualification callbacks.
        # Hash original immutable inputs here; authorize them only in the CAS
        # builder, after the existing receipt-first protocol has run.
        i = self.inputs
        identity = dict(kind=i.kind, object_id=i.object_id, term=i.term,
            sequence=i.sequence, generation=i.generation, verifier_pubkey=i.verifier_pubkey,
            state=ids.sha256(i.prepared.raw))
        for name in ('run_object_bytes', 'parent_bytes', 'evidence_bytes', 'consumed_vector_bytes',
                     'filtered_set_bytes', 'assignment_bytes', 'assignment_source_bytes'):
            identity[name] = ids.sha256(getattr(i, name))
        return dict(proof=self.signed_proof, inputs=identity, rows=vars(self.rows),
            sources=[dict(key=key, absent=True) if row is None else dict(key=key,
                row=dict(value=row.value, revision=row.mod_revision, version=row.version, lease=row.lease))
                for key, row in self.source_rows])

    def preimage(self):
        from mesh.runtime.fleet_proofs import candidate_preimage
        return candidate_preimage(self.inputs)

    def effect_candidate(self, *, verifier_digest):
        """Caller supplies the output's independently retained verifier identity."""
        S._check_scalar('verifier_digest', S.DIGEST, verifier_digest)
        body = S.CANDIDATE_PREIMAGE.decode(self.preimage())
        return dict(state_digest=body['state_digest'], rank_digests=body['rank_digests'],
                    verifier_digest=verifier_digest)

    def cut_bytes(self):
        from mesh.runtime.fleet_proofs import FaaSnapshot
        from mesh.runtime.fleet_formats.identity import complete_state_identity
        i = self.inputs
        geometry = (ids.sha256(cbor.encode(dict(v=1, name=i.object_id, rank_count=1)))
                    if type(i.prepared) is FaaSnapshot else complete_state_identity(i.prepared).geometry)
        cut = dict(v=1, **S.binding_of(cbor.decode(i.run_object_bytes)), kind=i.kind,
            object_id=i.object_id, term=i.term, sequence=i.sequence, generation=i.generation,
            geometry_digest=geometry)
        if i.kind != 'faa':
            cut['block'] = i.prepared.block
        for prefix, raw in (('parent', i.parent_bytes), ('assignment', i.assignment_bytes),
            ('evidence', i.evidence_bytes), ('consumed_vector', i.consumed_vector_bytes),
            ('filtered_set', i.filtered_set_bytes)):
            cut[prefix+'_cid'], cut[prefix+'_digest'] = ids.cid(raw), ids.sha256(raw)
        return S.CANDIDATE_CUT.encode(cut)


def candidate_effect(tx, reads, *, run_object, candidate, kind, object_id, term,
                     sequence, parent_key, proof=None, verifier_key=None, owner_lost=False):
    """E/I/A1/N conjunct. Caller retains its authority, durability and receipts.

    parent_key is the ORIGINAL effect's authoritative parent key, independently
    supplied by E/I/N, never selected by a proof. Candidate state/rank fields
    come from the actual measured output or validated manifest/READY, never
    from decoding signed_proof. This function stages compares only.
    For owner_lost activation, read xfer/<object_id> with the original cut:
    its from identity is the assignment owner; its to identity is the holder
    whose live authorization the adoption caller checks in this same CAS.
    """
    from mesh.runtime.fleet_proofs import candidate_proof_conjunct, disabled_conjunct, policy_mode
    from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
    from mesh.control import members as M
    from mesh.runtime.owner_assignment import OWN_ROW

    def require(ok, status=DynStatus.REFUSED_DIGEST, detail='candidate effect differs'):
        if not ok:
            raise Refuse(status, detail)

    S.RUN_OBJECTS.validate(run_object)
    require(type(candidate) is dict and type(term) is int and term > 0
        and type(sequence) is int and sequence >= 0, DynStatus.RECORD_REJECTED)
    require(tx.p == reads.partition and tx.p.run_id == run_object['run_id'], DynStatus.REFUSED_BINDING)
    if not policy_mode(run_object):
        require(proof is None, DynStatus.REFUSED_RECEIPT, 'proof supplied under absent policy')
        require(verifier_key is not None and tx.p.key(verifier_key) in reads.rows,
                DynStatus.REFUSED_RECEIPT, 'disabled verifier absence was not read')
        disabled_conjunct(run_object, candidate, reads.get(verifier_key))
        tx.absent(verifier_key)
        return None
    require(type(proof) is CandidateGuard, DynStatus.REFUSED_RECEIPT, 'full proof guard required')
    keys = proof.read_keys()
    if owner_lost:
        require(kind == 'activation', DynStatus.REFUSED_BINDING, 'owner loss requires adoption activation')
        keys = (*keys, 'xfer/' + object_id)
    require(all(tx.p.key(k) in reads.rows for k in keys), DynStatus.REFUSED_RECEIPT,
            'complete same-revision candidate/source cut required')
    require(any(row is not None for _, row in proof.source_rows), DynStatus.REFUSED_RECEIPT,
            'authenticated assignment/execution sources are absent')
    for key, expected_row in proof.source_rows:
        require((expected_row is None or type(expected_row) is Row and expected_row.key == tx.p.key(key))
            and reads.get(key) == expected_row, DynStatus.REFUSED_PREDECESSOR,
            'authenticated assignment/execution source changed: ' + key)
    i = proof.inputs
    require(i.run_object_bytes == S.RUN_OBJECTS.encode(run_object), DynStatus.REFUSED_POLICY)
    require((i.kind, i.object_id, i.term, i.sequence, proof.rows.parent)
            == (kind, object_id, term, sequence, parent_key), DynStatus.REFUSED_BINDING)
    require(type(proof.policy_authority) is OwnerPolicy and callable(proof.fetch_blob),
            DynStatus.REFUSED_POLICY, 'authenticated signed plan/closure required')
    proof.policy_authority.check(run_object, reads.get('policy'), proof.fetch_blob)
    tx.lineage(dict(v=1, **S.binding_of(run_object))).policy(reads.get('policy'), supported_versions=(2,))
    route = reads.decoded('route', S.ROUTE_RECORD)
    genesis = reads.decoded('genesis', S.GENESIS_INSTALL)
    policy = reads.decoded('policy', S.POLICY_COPIES)
    require(route is not None and genesis is not None and genesis['state'] == 'COMPLETE'
        and S.binding_of(genesis) == S.binding_of(run_object)
        and genesis['run_object_cid'] == route['run_object_cid'] == policy['run_object_cid']
        and genesis['route_generation'] == route['route_generation'] == run_object['route_generation'],
        DynStatus.REFUSED_BINDING, 'candidate genesis/route differs')
    tx.enabled(reads.get('route'))
    preimage = proof.preimage()
    body = S.CANDIDATE_PREIMAGE.decode(preimage)
    require(candidate.get('state_digest') == body['state_digest']
        and candidate.get('rank_digests') == body['rank_digests'], DynStatus.REFUSED_DIGEST,
        'actual effect full state/ranks differ from proof')
    cut = proof.cut_bytes()
    require(ids.cid(cut) == body['cut_cid'], DynStatus.REFUSED_DIGEST, 'canonical cut differs from reviewed proof')
    S.ASSIGNMENT_CUT.decode(i.assignment_source_bytes)
    for key, raw in ((proof.rows.parent, i.parent_bytes), (proof.rows.assignment, i.assignment_bytes),
        (proof.rows.assignment_source, i.assignment_source_bytes), (proof.rows.evidence, i.evidence_bytes),
        (proof.rows.consumed_vector, i.consumed_vector_bytes), (proof.rows.filtered_set, i.filtered_set_bytes),
        (proof.rows.cut, cut), (proof.rows.proof, proof.signed_proof)):
        require(reads.get(key) is not None and reads.get(key).value == raw,
                DynStatus.REFUSED_PREDECESSOR, 'accepted candidate input changed: ' + key)
    a = S.ASSIGNMENT_EVIDENCE.decode(i.assignment_bytes)
    if kind != 'faa':
        own = reads.decoded('own/' + object_id, OWN_ROW)
        require(own is not None and (own.get('block'), own.get('term')) == (i.prepared.block, term)
            and own.get('state') not in ('FROZEN', 'UNOWNED'), DynStatus.REFUSED_TERM, 'owner term/assignment differs')
        if owner_lost:
            XFER_RECORD = S.ownership_schema('xfer', run_object)
            xfer = reads.decoded('xfer/' + object_id, XFER_RECORD)
            require(xfer is not None and own['state'] == 'ADOPTING'
                and (xfer['from_pid'], xfer['from_inc']) == (a['owner_pid'], a['owner_inc'])
                and (own['holder_pid'], own['holder_inc']) == (xfer['to_pid'], xfer['to_inc']),
                DynStatus.REFUSED_TERM, 'adoption previous owner/target assignment differs')
        else:
            require((own.get('holder_pid'), own.get('holder_inc')) == (a['owner_pid'], a['owner_inc']),
                DynStatus.REFUSED_TERM, 'owner term/assignment differs')
    for role in ('owner', 'verifier'):
        pid, inc = a[role+'_pid'], a[role+'_inc']
        ak, pk, fk = f'auth/{pid}/{inc}', f'pterm/{pid}', f'fence/{pid}/{inc}'
        auth, pt = reads.decoded(ak, M.AUTH_KEY), reads.decoded(pk, M.PARTICIPANT_TERM)
        if role == 'owner' and owner_lost:
            require(auth is None or reads.get(fk) is not None, DynStatus.REFUSED_AUTH, 'owner loss/fence required')
            continue
        require(auth is not None and pt is not None and reads.get(fk) is None and reads.get(ak).lease > 0,
                DynStatus.REFUSED_AUTH, 'proof participant absent/fenced')
        require((auth['participant_id'], auth['incarnation'], auth['participant_term'], auth['lease_id'])
            == (pid, inc, pt['participant_term'], str(reads.get(ak).lease))
            and (pt['participant_id'], pt['incarnation'], pt['status'], pt['role'], pt['effect_scope'])
            == (pid, inc, 'live', 'trainer', 'participant'), DynStatus.REFUSED_AUTH)
        tx.lease(ak, reads.get(ak).lease)
    original = candidate_proof_conjunct(preimage, proof.signed_proof, inputs=i,
                                       verifier_digest=candidate.get('verifier_digest'))
    for key in keys:
        tx.row(key, reads.get(key))
    tx.compares = list(dict.fromkeys(tx.compares))
    return original


def effect_policy(tx, reads, run_object, authority=None, fetch_blob=None):
    """Explicit authenticated v2 opt-in shared by the schema participant builders."""
    if run_object['v'] == 2:
        from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
        if type(authority) is not OwnerPolicy or not callable(fetch_blob):
            raise Refuse(DynStatus.REFUSED_POLICY, 'authenticated v2 policy required')
        authority.check(run_object, reads.get('policy'), fetch_blob)
    tx.policy(reads.get('policy'), supported_versions=(run_object['v'],))
    S.validate_policy_context(S.POLICY_COPIES.decode(reads.get('policy').value), run_object)
    return tx


def participant_home(store, partition, run_object, authority, fetch_blob):
    """Authenticate the physical partition home before any v2 participant read."""
    if run_object['v'] != 2:
        return
    from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
    if type(authority) is not OwnerPolicy or not callable(fetch_blob):
        raise DynError(DynStatus.REFUSED_POLICY, 'signed participant policy required')
    raw = fetch_blob(run_object['cluster_map_cid'])
    if type(raw) is not bytes or ids.cid(raw) != run_object['cluster_map_cid']:
        raise DynError(DynStatus.REFUSED_DIGEST, 'participant cluster map missing/corrupt')
    mapping = cbor.decode(raw)
    homes = [e['cluster_id'] for e in mapping['routes']
             if (e['domain'], e['partition']) == (partition.domain, partition.partition)]
    store.revision()
    if len(homes) != 1 or store.cluster_id != homes[0]:
        raise DynError(DynStatus.REFUSED_BINDING, 'participant is outside signed partition home')


def _handoff_require(ok, detail, status=DynStatus.RECORD_REJECTED):
    if not ok:
        raise DynError(status, detail)


class HandoffParticipant:
    """Verified B participant identity, immutable blob reader, sealed RunObject.

    seal(block, attempt_id, manifest_bytes, *, receipt_set) -> Outcome
    activate(block, attempt_id, ready_bytes, *, receipt_set) -> Outcome
    Unknown replies must be retried with the identical request/op identity.
    """

    def __init__(self, store, partition, binding, run_object, *, participant_pubkey,
                 incarnation, geometry, read_blob, clock=None, owner_policy=None):
        from mesh.runtime.backbone.dyn_handlers.publication import owner_run_object
        _handoff_require(partition.domain == 'ownership' and partition.run_id == binding['run_id'],
                'wrong handoff partition', DynStatus.REFUSED_BINDING)
        self.store, self.p, self.binding = store, partition, S.binding_of(binding)
        self.ro = owner_run_object(run_object, owner_policy)
        self.owner_policy = owner_policy
        _handoff_require(S.binding_of(self.ro) == self.binding, 'wrong RunObject binding', DynStatus.REFUSED_BINDING)
        self.pubkey, self.pid, self.inc = participant_pubkey, ids.participant_id(participant_pubkey), incarnation
        self.geometry, self.read_blob = geometry, read_blob
        self.cpu_ownership = None
        if 'cpu_ownership' in self.ro:
            from mesh.control.services.cpu_ownership import CpuOwnership
            self.cpu_ownership = CpuOwnership(self.ro, owner_policy=owner_policy, read_blob=read_blob)
        participant_home(store, partition, self.ro, owner_policy, read_blob)
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)

    def _auth_keys(self):
        return [S.rest('auth', self.pid, self.inc), S.rest('pterm', self.pid),
                S.rest('fence', self.pid, self.inc)]

    def _additional_auth_keys(self):
        return ()

    def _before_handoff_commit(self, reads):
        pass

    def _authorize(self, tx, r, expected_term):
        from mesh.control import members as M
        ak, pk, fk = self._auth_keys()
        auth, pt = r.decoded(ak, M.AUTH_KEY), r.decoded(pk, M.PARTICIPANT_TERM)
        _handoff_require(auth is not None and pt is not None and r.get(fk) is None, 'participant auth absent/fenced', DynStatus.REFUSED_AUTH)
        _handoff_require(r.get(ak).lease > 0 and auth['lease_id'] == str(r.get(ak).lease)
                and (auth['participant_id'], auth['incarnation'], auth['participant_term']) == (self.pid, self.inc, expected_term)
                and (pt['participant_id'], pt['incarnation'], pt['participant_term'], pt['status'])
                == (self.pid, self.inc, expected_term, 'live'), 'stale participant auth', DynStatus.REFUSED_AUTH)
        _handoff_require(pt['role'] == 'trainer' and pt['effect_scope'] == 'participant',
                'handoff actor lacks trainer participant scope', DynStatus.REFUSED_ROLE)
        tx.row(pk, r.get(pk)).row(ak, r.get(ak)).lease(ak, r.get(ak).lease).absent(fk)
        if self.cpu_ownership is not None:
            self.cpu_ownership.authorize(tx, r, self.ro, self.pid, self.inc, now_ms=self.clock())

    def _release_slots(self, tx, r, x):
        from mesh.control import members as M
        from mesh.control.services.planner import SLOT
        for kind, pid, inc in [('donor', x['from_pid'], x['from_inc']), ('target', x['to_pid'], x['to_inc'])]:
            key = S.rest(kind + '-slot', pid)
            row = r.get(key)
            tx.row(key, row)
            if row is None:
                continue  # explicit Z(slot) branch, A2-09a
            slot = SLOT.decode(row.value)
            _handoff_require((slot['participant_id'], slot['incarnation'], slot['block'], slot['attempt_id'])
                    == (pid, inc, x['block'], x['attempt_id']), 'slot belongs to another workflow', DynStatus.REFUSED_ATTEMPT)
            terminal = dict(v=1, term=1, participant_id=pid, incarnation=inc,
                            reservation_id=slot['reservation_id'], workflow_id=slot['workflow_id'],
                            attempt_id=x['attempt_id'], state='RELEASED')
            terminal['decision_digest'] = ids.sha256(cbor.encode(terminal))
            tk = S.rest('terminal-slot', slot['reservation_id'])
            tx.absent(tk).put(tk, M.TERMINAL_SLOT.encode(terminal)).delete(key)

    def _execute(self, block, attempt_id, kind, raw, receipt_set, proof, verifier_digest, *, expected_own_term=None):
        from mesh.runtime.promotion_adoption import (HEAD_RECORD, HANDOFF_MANIFEST,
            READY_RECORD, XFER_RECORD, BlockInstallState)
        from mesh.runtime.dyn_ownership.handoff import validate_exact_state
        from mesh.runtime.dyn_ownership.receipts import replica_keys, verify_set
        from mesh.runtime.owner_assignment import OWN_ROW
        if self.ro['v'] == 2:
            XFER_RECORD = S.ownership_schema('xfer', self.ro)
            READY_RECORD = S.ownership_schema('ready', self.ro)
            HANDOFF_MANIFEST = S.ownership_schema('handoff-manifest', self.ro)
        _handoff_require(proof is None or type(proof) is CandidateGuard,
                         'full candidate guard required', DynStatus.REFUSED_RECEIPT)
        if proof is not None:
            S._check_scalar('verifier_digest', S.DIGEST, verifier_digest)
        # The exact caller request pins op identity even across unknown replies.
        q = q_key('handoff', block, attempt_id, kind)
        phash = payload_hash(dict(block=block, attempt_id=attempt_id, effect=kind,
                                   participant_id=self.pid, incarnation=self.inc, envelope=raw,
                                   receipt_set=receipt_set))
        if proof is not None:
            phash = payload_hash(dict(block=block, attempt_id=attempt_id, effect=kind,
                participant_id=self.pid, incarnation=self.inc, envelope=raw, receipt_set=receipt_set,
                authorization=proof.identity(), verifier_digest=verifier_digest))
        scope = q_key('handoff', block)
        index = S.rest('replay', 'index', scope)
        rk = S.rest('receipt', 'manifest' if kind == 'seal' else 'ready', block, attempt_id)
        keys = ['policy', 'lineage', f'own/{block}', f'xfer/{block}', f'head/{block}', rk,
                f'verifier/{block}', index, *self._auth_keys(),
                f'root/xfer/{block}', f'root/last-manifest/{block}']
        if self.cpu_ownership is not None:
            keys += [*self.cpu_ownership.keys(self.pid, self.inc), f'safe-point/{block}']
        keys += list(self._additional_auth_keys())
        if proof is not None:
            keys += list(proof.read_keys())
        # Discovery is a read hint; the final read/C-09 pins the set and copies.
        hint = read(self.store, self.p, [f'xfer/{block}'])
        keys += replica_keys(receipt_set)
        xhint = hint.decoded(f'xfer/{block}', XFER_RECORD)
        if xhint:
            keys += [S.rest('donor-slot', xhint['from_pid']), S.rest('target-slot', xhint['to_pid'])]

        def build(r):
            tx = Txn(self.p).lineage(dict(v=1, **self.binding))
            effect_policy(tx, r, self.ro, self.owner_policy, self.read_blob)
            own, x = r.decoded(f'own/{block}', OWN_ROW), r.decoded(f'xfer/{block}', XFER_RECORD)
            headrow = r.get(f'head/{block}')
            _handoff_require(own is not None and x is not None and headrow is not None, 'handoff rows absent', DynStatus.REFUSED_STATE)
            head = HEAD_RECORD.decode(headrow.value)
            if self.cpu_ownership is not None:
                # The RPC preflight cannot pin a row for this transaction.
                # Authenticate the SAME original CPU point from these actual
                # reads, then compare its bytes/MOD in the owning I CAS.
                from mesh.runtime.cpu_handoff import require_recipe_boundary, subject
                point_key = f'safe-point/{block}'
                point_row = r.get(point_key)
                _handoff_require(point_row is not None, 'original CPU handoff point absent', DynStatus.REFUSED_RECEIPT)
                point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point',
                    point_row.value, subject(self.ro, x['from_pid'])['node_pubkey']).body_bytes)
                _handoff_require(S.binding_of(point) == self.binding
                    and ids.sha256(point_row.value)[:16].hex() == attempt_id
                    and (point['block'], point['participant_id'], point['incarnation'],
                        point['target_pid'], point['target_inc'], point['own_term']) ==
                        (block, x['from_pid'], x['from_inc'], x['to_pid'], x['to_inc'], x['source_term']),
                    'original CPU handoff point changed', DynStatus.REFUSED_ATTEMPT)
                require_recipe_boundary(self.ro, point['optimizer_steps'])
                _handoff_require((raw if kind == 'seal' else x.get('manifest_cid')) ==
                    (point['manifest'] if kind == 'seal' else ids.cid(point['manifest'])),
                    'CPU handoff manifest differs from original point', DynStatus.REFUSED_DIGEST)
                tx.row(point_key, point_row)
            _handoff_require(own['state'] == ('HANDOFF' if kind == 'seal' else 'SEALED'), 'wrong handoff state', DynStatus.REFUSED_STATE)
            _handoff_require(x['status'] == 'OPEN' and x['attempt_active'] and x['kind'] == 'handoff'
                    and x['attempt_id'] == attempt_id == own.get('xfer_attempt'), 'not the live handoff attempt', DynStatus.REFUSED_ATTEMPT)
            _handoff_require(own['term'] == x['expected_own_term'], 'handoff own term changed', DynStatus.REFUSED_TERM)
            _handoff_require(expected_own_term is None or own['term'] == expected_own_term,
                'handoff request expected another own term', DynStatus.REFUSED_TERM)
            _handoff_require(own['block'] == x['block'] == head['block'] == block and head['fold_seq'] == x['cut_fold_seq'],
                    'committed handoff cut changed', DynStatus.REFUSED_DIGEST)
            _handoff_require(x['rank_count'] == self.ro['rank_count'] == self.geometry.rank_count,
                    'handoff N differs from seal', DynStatus.REFUSED_BINDING)
            _handoff_require(x['retry_count'] < self.ro['limits']['target_retries']
                    and x['elapsed_budget_ms'] < self.ro['limits']['active_workflow_budget_ms'],
                    'handoff exhausted its budget', DynStatus.REFUSED_DEADLINE)
            # C-RC2-55.4: only sealed RunObject key presence enables this seam.
            # Bind the head to the exact verifier bytes compared in this CAS.
            verifier_key = f'verifier/{block}'
            verifier = r.get(verifier_key)
            if 'verification_policy' in self.ro:
                _handoff_require(verifier is not None and head.get('verifier_digest') == ids.sha256(verifier.value),
                        'head does not bind the verifier row', DynStatus.REFUSED_DIGEST)
                tx.row(verifier_key, verifier)
            else:
                _handoff_require(verifier is None and 'verifier_digest' not in head,
                        'disabled verification requires absent verifier binding', DynStatus.REFUSED_RECEIPT)
                tx.absent(verifier_key)
            for key in (f'own/{block}', f'xfer/{block}', f'head/{block}'):
                tx.row(key, r.get(key))
            if kind == 'seal':
                _handoff_require((x['from_pid'], x['from_inc']) == (self.pid, self.inc)
                        == (own['holder_pid'], own['holder_inc']), 'seal actor is not donor', DynStatus.REFUSED_AUTH)
                self._authorize(tx, r, x['source_term'])
                _handoff_require(x.get('head_digest') == ids.sha256(headrow.value) and 'manifest_cid' not in x,
                        'head bytes changed since HANDOFF', DynStatus.REFUSED_DIGEST)
                body, loaded = S.load_ownership_manifest(raw, self.pubkey, run_object=self.ro,
                    binding=self.binding, geometry=self.geometry, block=block, term=head['term'],
                    cut_fold_seq=head['fold_seq'], consumed_vector_cid=head['consumed_vector_cid'], read_blob=self.read_blob)
                state = validate_exact_state(loaded, head_bytes=headrow.value, binding=self.binding, run_object=self.ro)
                verify_set(r, tx, key=rk, receipt_set=receipt_set, binding=self.binding, kind='manifest', block=block, attempt_id=attempt_id,
                           raw=raw, body=body, read_blob=self.read_blob)
                now = self.clock()
                newx = dict(x, term=x['term'] + 1, expected_own_term=own['term'] + 1,
                            manifest_cid=ids.cid(raw), state_digest=state.state_digest,
                            ready_digest=ids.sha256(cbor.encode(list(state.rank_digests()))),
                            started_at_unix_ms=now, deadline_unix_ms=now + min(self.ro['timing']['T_ready'],
                                self.ro['limits']['active_workflow_budget_ms'] - x['elapsed_budget_ms']))
                newx.pop('head_digest')
                newown = dict(own, state='SEALED', term=own['term'] + 1, retained_manifest_cid=ids.cid(raw))
                # A0-24: roots name the guarded outcome, not their own bytes.
                decision = ids.sha256(OWN_ROW.encode(newown))
                for root_kind in ('xfer', 'last-manifest'):
                    root_key = S.rest('root', root_kind, block)
                    old = r.decoded(root_key, S.RETENTION_ROOT)
                    tx.row(root_key, r.get(root_key)).put(root_key, S.RETENTION_ROOT.encode(dict(
                        v=1, term=old['term'] + 1 if old else 1, object=str(block), root_kind=root_kind,
                        cid=ids.cid(raw), source_decision=decision, pin_generation=newown['term'])))
            else:
                _handoff_require((x['to_pid'], x['to_inc']) == (self.pid, self.inc), 'activation actor is not target', DynStatus.REFUSED_AUTH)
                self._authorize(tx, r, x['destination_term'])
                _handoff_require('manifest_cid' in x and own.get('retained_manifest_cid') == x['manifest_cid'],
                        'sealed manifest no longer pinned', DynStatus.REFUSED_RECEIPT)
                mr = self.read_blob(x['manifest_cid'])
                _handoff_require(ids.cid(mr) == x['manifest_cid'], 'manifest CID mismatch', DynStatus.REFUSED_DIGEST)
                mb = HANDOFF_MANIFEST.decode(envelope.open_envelope(mr)['body'])
                # Donor signature and state were verified at T-14. T-16 pins the
                # immutable envelope CID, unchanged head cut and exact READY.
                _handoff_require(mb['cut_fold_seq'] == head['fold_seq']
                        and mb['consumed_vector_cid'] == head['consumed_vector_cid'] and S.binding_of(mb) == self.binding,
                        'sealed manifest cut changed', DynStatus.REFUSED_DIGEST)
                # The block-wide publication component pins the ENTIRE head,
                # including frame/chain/vector bytes, even after xfer drops its
                # reconstruction head_digest at seal.
                component = next(c for c in mb['components'] if c['name'] == 'publication_lineage')
                if mb['v'] == 3:
                    from mesh.runtime.fleet_native_manifest import load
                    state, _ = load(mb, self.read_blob, run_object=self.ro, geometry=self.geometry)
                    state = validate_exact_state(state, head_bytes=headrow.value,
                        binding=self.binding, run_object=self.ro)
                    lineage_raw = state.component('publication_lineage')
                else:
                    lineage_raw = self.read_blob(component['cid'])
                _handoff_require(ids.cid(lineage_raw) == component['cid'], 'publication component CID mismatch', DynStatus.REFUSED_DIGEST)
                lineage = next((data for l, e, data in BlockInstallState._rows(lineage_raw) if l is None), None)
                _handoff_require(lineage == cbor.encode(dict(**self.binding, block=block,
                    head_digest=ids.sha256(headrow.value), term=head['term'], fold_seq=head['fold_seq'])),
                    'head bytes changed since sealed cut', DynStatus.REFUSED_DIGEST)
                ready = READY_RECORD.validate(envelope.verify('ready', raw, self.pubkey).body)
                expected = dict(self.binding, block=block, attempt_id=attempt_id, target_pid=self.pid,
                    target_inc=self.inc, expected_own_term=own['term'], manifest_cid=x['manifest_cid'],
                    cut_fold_seq=x['cut_fold_seq'], rank_count=x['rank_count'], state_digest=x.get('state_digest'))
                _handoff_require(all(ready.get(k) == v for k, v in expected.items()) and 'head_digest' not in ready
                        and ids.sha256(cbor.encode(ready['rank_digests'])) == x.get('ready_digest')
                        and ready['rank_digests'] == mb['expected_by_n'][0]['digests'],
                        'READY differs from live transfer tuple', DynStatus.REFUSED_RECEIPT)
                ready_key = S.rest('ready', block, attempt_id)
                _handoff_require(r.get(ready_key) is None, 'READY row already exists', DynStatus.REFUSED_RECEIPT)
                tx.absent(ready_key).put(ready_key, raw)
                verify_set(r, tx, key=rk, receipt_set=receipt_set, binding=self.binding, kind='ready', block=block, attempt_id=attempt_id,
                           raw=raw, body=ready, read_blob=self.read_blob)
                self._release_slots(tx, r, x)
                newown = dict(own, state='ACTIVE', holder_pid=self.pid, holder_inc=self.inc, term=own['term'] + 1)
                newown.pop('xfer_attempt', None)
                newx = dict(x, term=x['term'] + 1, status='DONE', attempt_active=False)
            if 'verification_policy' in self.ro:
                if kind == 'activate' and mb['v'] != 3:
                    components = tuple(self.read_blob(c['cid']) for c in mb['components'])
                    state = validate_exact_state(BlockInstallState(self.geometry, block, components),
                        head_bytes=headrow.value, binding=self.binding, run_object=self.ro)
                _handoff_require(type(proof) is CandidateGuard, 'full candidate guard required', DynStatus.REFUSED_RECEIPT)
                measured = dict(state_digest=state.state_digest, rank_digests=list(state.rank_digests()),
                    verifier_digest=verifier_digest)
                candidate_effect(tx, r, run_object=self.ro, candidate=measured,
                    kind='handoff' if kind == 'seal' else 'activation', object_id=str(block),
                    term=own['term'], sequence=head['fold_seq'], parent_key=f'head/{block}', proof=proof)
            else:
                _handoff_require(proof is None, 'proof supplied while disabled', DynStatus.REFUSED_RECEIPT)
            S.validate_terminal_transition(x, newx)
            tx.put(f'own/{block}', OWN_ROW.encode(newown)).put(f'xfer/{block}', XFER_RECORD.encode(newx))
            tx.charge_replay(scope, r.get(index), live_window=self.ro['limits']['replay_window_keys'],
                             source_lineage=self.binding['lineage_id'])
            tx.receipt(q, phash, 'OK', self.binding)
            self._before_handoff_commit(r)
            return tx

        if kind == 'activate':
            keys.append(S.rest('ready', block, attempt_id))
        return commit(self.store, self.p, q=q, phash=phash, read_suffixes=keys, build=build, attempts=1,
                        retry_min_ms=self.ro['limits']['cas_retry_min_ms'], retry_max_ms=self.ro['limits']['cas_retry_max_ms'])

    def _call(self, *args, **kwargs):
        try:
            return self._execute(*args, **kwargs)
        except (DynError, Refuse) as exc:
            return Outcome(exc.status, detail=str(exc), refusal_reason=getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED))

    def seal(self, block, attempt_id, manifest_bytes, *, receipt_set, proof=None, verifier_digest=None, expected_own_term=None):
        return self._call(block, attempt_id, 'seal', manifest_bytes, receipt_set, proof, verifier_digest,
            expected_own_term=expected_own_term)

    def seal_from_relays(self, block, attempt_id, manifest_bytes, *, relays):
        from mesh.runtime.dyn_ownership.receipts import collect_manifest_receipts
        receipt_set = collect_manifest_receipts(self.binding, attempt_id, manifest_bytes, relays=relays)
        return self.seal(block, attempt_id, manifest_bytes, receipt_set=receipt_set)

    def activate(self, block, attempt_id, ready_bytes, *, receipt_set, proof=None, verifier_digest=None, expected_own_term=None):
        return self._call(block, attempt_id, 'activate', ready_bytes, receipt_set, proof, verifier_digest,
            expected_own_term=expected_own_term)


class AdoptionParticipant:
    """T-21 / C-RC2-47(b), relay-local builder for a verified target identity.

    ``activate(block, attempt_id, ready_bytes, activation, *, floor_head,
    reset_receipt=None, verify_reset=None) -> Outcome`` commits through this
    module's receipt protocol. READY and its ReceiptSet must already be committed.
    ``floor_head`` is the canonical HeadRecord floor carried in the adopter's
    authenticated request, not a cached replacement for the current quorum head.
    The RPC owner authenticates the request and resolves certified participant
    keys; this library verifies the target signature and all effect-time rows.

    Head reset requires a partition-local Row and a verifier returning exactly
    True for (complete request, receipt Row). That verifier must authenticate the
    reset receipt, verify committed-head reconstruction, installed state digest,
    reset flags and watermarks. C-RC2-47 allocates no reset-receipt wire encoding;
    there is no inferred receipt, optional-verification arm or new wire type here.
    I's existing public manifest/state and two-replica verifiers are reused.
    """

    def __init__(self, store, partition, binding, run_object, *, participant_pubkey,
                 incarnation, geometry, read_blob, participant_key, owner_policy=None):
        if partition.domain != "ownership" or partition.partition != "0" or partition.run_id != binding['run_id']:
            raise ValueError("Stage 1 ownership/0 partition required")
        self.store, self.p, self.binding = store, partition, S.binding_of(binding)
        from mesh.runtime.backbone.dyn_handlers.publication import owner_run_object
        self.ro = owner_run_object(run_object, owner_policy)
        self.owner_policy = owner_policy
        if S.binding_of(self.ro) != self.binding or geometry.rank_count != self.ro['rank_count']:
            raise ValueError("adoption geometry/RunObject binding differs")
        self.pubkey, self.pid, self.inc = participant_pubkey, ids.participant_id(participant_pubkey), incarnation
        self.geometry, self.participant_key = geometry, participant_key

        def exact_blob(cid):
            try:
                raw = read_blob(cid)
            except (FileNotFoundError, KeyError) as exc:
                raise DynError(DynStatus.RETRY_UNAVAILABLE, 'adoption blob unavailable') from exc
            if raw is None:
                raise DynError(DynStatus.RETRY_UNAVAILABLE, 'adoption blob unavailable')
            if not isinstance(raw, bytes) or ids.cid(raw) != cid:
                raise DynError(DynStatus.REFUSED_DIGEST, 'adoption blob CID mismatch')
            return raw

        self.read_blob = exact_blob
        participant_home(store, partition, self.ro, owner_policy, self.read_blob)
        seal_limits(partition.run_id, max_txn_ops=self.ro['limits']['max_txn_ops'],
                    replay_window_keys=self.ro['limits']['replay_window_keys'])

    def activate(self, block, attempt_id, ready_bytes, activation, *, floor_head,
                 reset_receipt=None, verify_reset=None, proof=None, verifier_digest=None):
        try:
            return self._activate(block, attempt_id, ready_bytes, activation, floor_head,
                                  reset_receipt, verify_reset, proof, verifier_digest)
        except (DynError, Refuse) as exc:
            return Outcome(exc.status, detail=str(exc), refusal_reason=getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED))
        except (StoreUnavailable, StoreError) as exc:
            return Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))

    def _activate(self, block, attempt_id, ready_bytes, activation, floor_head, reset_receipt, verify_reset, proof, verifier_digest):
        from mesh.control import members as M
        from mesh.control.services.planner import SLOT
        from mesh.runtime.owner_assignment import OWN_ROW
        from mesh.runtime.promotion_adoption import HEAD_RECORD, READY_RECORD, XFER_RECORD
        from mesh.discovery.records import XFER as TERMINAL_XFER
        from mesh.runtime.dyn_ownership.handoff import validate_exact_state
        from mesh.runtime.dyn_ownership.receipts import replica_keys, verify_set
        if self.ro['v'] == 2:
            XFER_RECORD = TERMINAL_XFER = S.ownership_schema('xfer', self.ro)
            READY_RECORD = S.ownership_schema('ready', self.ro)
        if proof is not None and type(proof) is not CandidateGuard:
            raise DynError(DynStatus.REFUSED_RECEIPT, 'full candidate guard required')
        if proof is not None:
            S._check_scalar('verifier_digest', S.DIGEST, verifier_digest)

        def require(ok, status, detail):
            if not ok:
                raise Refuse(status, detail)

        activation = S.ACTIVATION_RECORD.decode(S.ACTIVATION_RECORD.encode(activation))
        floor = HEAD_RECORD.decode(floor_head)
        ready_body = READY_RECORD.validate(envelope.verify('ready', ready_bytes, self.pubkey).body)
        ak, pk, fk = S.rest('auth', self.pid, self.inc), S.rest('pterm', self.pid), S.rest('fence', self.pid, self.inc)
        ok, xk, relay_b, vk = f'own/{block}', f'xfer/{block}', f'head/{block}', f'activation/{block}'
        rk, sk = S.rest('ready', block, attempt_id), S.rest('receipt', 'ready', block, attempt_id)
        scope = q_key('adoption', block)
        # T-21 K = block, attempt, ready_digest (B3.5.5: rank_digests array).
        ready_digest = ids.sha256(cbor.encode(ready_body['rank_digests']))
        index, q = S.rest('replay', 'index', scope), q_key('adoption', block, attempt_id, ready_digest)
        try:
            reset_key = None if reset_receipt is None else self.p.suffix_of(reset_receipt.key)
        except ValueError:
            raise DynError(DynStatus.REFUSED_BINDING, 'reset receipt belongs to another partition') from None
        semantic = dict(**self.binding, block=block, attempt_id=attempt_id, participant_id=self.pid,
            incarnation=self.inc, ready=ready_bytes, activation=activation, floor_head=floor_head)
        if reset_receipt is not None:
            semantic['reset_receipt'] = dict(key=reset_key, value=reset_receipt.value)
        if proof is not None:
            semantic['authorization'] = proof.identity()
            semantic['verifier_digest'] = verifier_digest
        phash = payload_hash(semantic)
        receipt, revision = get_receipt(self.store, self.p, q)
        if receipt is not None:
            return _receipt_outcome(receipt, phash, revision)
        # Discovery hints do not authorize anything. The build pins these exact
        # rows and refuses if a transfer changed to keys outside this read set.
        hints = read(self.store, self.p, [xk, sk])
        xhint = hints.decoded(xk, XFER_RECORD)
        keys = ['policy', ok, xk, relay_b, vk, rk, sk, index, ak, pk, fk, f'verifier/{block}']
        if proof is not None:
            keys += list(proof.read_keys())
        if xhint is not None:
            keys += [S.rest('donor-slot', xhint['from_pid']), S.rest('target-slot', xhint['to_pid'])]
        if hints.get(sk) is not None:
            keys += replica_keys(hints.get(sk).value)
        if reset_key is not None:
            keys.append(reset_key)

        def build(r):
            tx = Txn(self.p).lineage(dict(v=1, **self.binding))
            effect_policy(tx, r, self.ro, self.owner_policy, self.read_blob)
            policy, route = r.decoded('policy', S.POLICY_COPIES), r.decoded('route', S.ROUTE_RECORD)
            require(policy['run_object_digest'] == ids.sha256(S.RUN_OBJECTS.encode(self.ro))
                and route is not None and route['route_generation'] == self.ro['route_generation']
                and route['ranges'] == [0] and route['run_object_cid'] == policy['run_object_cid']
                and type(block) is int and 0 <= block < self.ro['geometry']['B'],
                DynStatus.REFUSED_BINDING, 'sealed ownership range/RunObject differs')
            own, x, head = r.decoded(ok, OWN_ROW), r.decoded(xk, XFER_RECORD), r.decoded(relay_b, HEAD_RECORD)
            require(own is not None and x is not None and head is not None and own['state'] == 'ADOPTING',
                    DynStatus.REFUSED_STATE, 'T-21 requires ADOPTING with a current head')
            require(x['status'] == 'OPEN' and x['attempt_active'] and 'parked_reason' not in x
                and x['attempt_id'] == attempt_id == own.get('xfer_attempt'),
                DynStatus.REFUSED_ATTEMPT, 'not the live adoption attempt')
            require(own['term'] == x['expected_own_term'], DynStatus.REFUSED_TERM, 'adoption term changed')
            require(own['block'] == x['block'] == head['block'] == floor['block'] == activation['block'] == block
                and x['cut_fold_seq'] == head['fold_seq'] and x['rank_count'] == self.ro['rank_count'],
                DynStatus.REFUSED_BINDING, 'adoption block/cut/N differs')
            require((x['to_pid'], x['to_inc']) == (self.pid, self.inc),
                    DynStatus.REFUSED_AUTH, 'adoption actor is not target')
            require(x['retry_count'] < self.ro['limits']['target_retries']
                and x['elapsed_budget_ms'] < self.ro['limits']['active_workflow_budget_ms'],
                DynStatus.REFUSED_DEADLINE, 'adoption budget exhausted')
            auth, pt = r.decoded(ak, M.AUTH_KEY), r.decoded(pk, M.PARTICIPANT_TERM)
            require(auth is not None and pt is not None and r.get(fk) is None
                and r.get(ak).lease > 0 and auth['lease_id'] == str(r.get(ak).lease)
                and (auth['participant_id'], auth['incarnation'], auth['participant_term']) ==
                    (self.pid, self.inc, x['destination_term'])
                and (pt['participant_id'], pt['incarnation'], pt['participant_term'], pt['status']) ==
                    (self.pid, self.inc, x['destination_term'], 'live'),
                DynStatus.REFUSED_AUTH, 'target authorization is absent/fenced/stale')
            require(pt['role'] == 'trainer' and pt['effect_scope'] == 'participant',
                    DynStatus.REFUSED_ROLE, 'target lacks trainer participant scope')
            tx.row(ak, r.get(ak)).lease(ak, r.get(ak).lease).row(pk, r.get(pk)).absent(fk)
            for key in (ok, xk, relay_b, vk, rk, sk):
                tx.row(key, r.get(key))
            require(r.get(rk) is not None and r.get(rk).value == ready_bytes and r.get(sk) is not None,
                    DynStatus.REFUSED_RECEIPT, 'exact READY envelope/ReceiptSet absent')
            ready = ready_body
            expected = dict(self.binding, block=block, attempt_id=attempt_id, target_pid=self.pid,
                target_inc=self.inc, expected_own_term=own['term'], cut_fold_seq=x['cut_fold_seq'],
                rank_count=x['rank_count'], state_digest=x.get('state_digest'))
            require(all(ready.get(k) == v for k, v in expected.items())
                and all(ready.get(k) == x.get(k) for k in ('manifest_cid', 'head_digest'))
                and ids.sha256(cbor.encode(ready['rank_digests'])) == x.get('ready_digest'),
                DynStatus.REFUSED_RECEIPT, 'READY differs from the pinned transfer')
            # Reuse I's public verifier without rewriting the committed set:
            # its create-only candidate row is verified in a scratch builder;
            # carry every replica compare into the actual transaction instead.
            candidate = Reads(self.p, r.revision, dict(r.rows, **{self.p.key(sk): None}))
            receipt_tx = Txn(self.p)
            verify_set(candidate, receipt_tx, key=sk, receipt_set=r.get(sk).value, binding=self.binding,
                kind='ready', block=block, attempt_id=attempt_id, raw=ready_bytes, body=ready, read_blob=self.read_blob)
            tx.compares.extend(c for c in receipt_tx.compares if c.key != self.p.key(sk))
            for key in receipt_tx.guarded:
                if key != sk:
                    tx._guard(key)
            # The actual transaction already carries R(receipt); only replica
            # compares are taken from the create-only scratch verification.
            verifier_key = f'verifier/{block}'
            verifier = r.get(verifier_key)
            if 'verification_policy' in self.ro:
                require(verifier is not None and head.get('verifier_digest') == ids.sha256(verifier.value),
                        DynStatus.REFUSED_DIGEST, 'head differs from the required verifier row')
                tx.row(verifier_key, verifier)
            else:
                require(verifier is None and 'verifier_digest' not in head,
                        DynStatus.REFUSED_RECEIPT, 'T3 verifier is not enabled')
                tx.absent(verifier_key)
            require((head['term'], head['fold_seq']) >= (floor['term'], floor['fold_seq']),
                    DynStatus.REFUSED_PREDECESSOR, 'activated head is below adopter floor')
            vector = {entry['stream_id']: entry['seq'] for entry in head['consumed_vector']}
            require(all(vector.get(e['stream_id'], -1) >= e['seq'] for e in floor['consumed_vector']),
                    DynStatus.REFUSED_PREDECESSOR, 'consumed watermark would decrease')
            require(activation['head_digest'] == ids.sha256(r.get(relay_b).value)
                and all(activation[k] == head[k] for k in ('fold_seq', 'consumed_vector_cid', 'consumed_vector_digest'))
                and activation['state_digest'] == ready['state_digest'],
                DynStatus.REFUSED_DIGEST, 'activation differs from committed head/installed state')
            previous = r.decoded(vk, S.ACTIVATION_RECORD)
            require(activation['term'] == (1 if previous is None else previous['term'] + 1)
                and (previous is None or previous['block'] == block),
                DynStatus.REFUSED_TERM, 'activation term is not the successor')
            if activation['mode'] == 'exact':
                require('manifest_cid' in x and own.get('retained_manifest_cid') in (None, x['manifest_cid']),
                        DynStatus.REFUSED_RECEIPT, 'eligible exact manifest required')
                raw = self.read_blob(x['manifest_cid'])
                require(isinstance(raw, bytes) and ids.cid(raw) == x['manifest_cid'],
                        DynStatus.REFUSED_DIGEST, 'manifest bytes missing or corrupt')
                donor = self.participant_key(x['from_pid'])
                require(donor is not None and ids.participant_id(donor) == x['from_pid'],
                        DynStatus.REFUSED_AUTH, 'donor key is not certified identity')
                _, loaded = S.load_ownership_manifest(raw, donor, run_object=self.ro,
                    binding=self.binding, geometry=self.geometry, block=block, term=head['term'],
                    cut_fold_seq=head['fold_seq'], consumed_vector_cid=head['consumed_vector_cid'], read_blob=self.read_blob)
                state = validate_exact_state(loaded, head_bytes=r.get(relay_b).value, binding=self.binding, run_object=self.ro)
                require(state.state_digest == ready['state_digest']
                    and list(state.rank_digests()) == ready['rank_digests'],
                    DynStatus.REFUSED_DIGEST, 'exact installed state differs from manifest')
            else:
                require('manifest_cid' not in x and 'retained_manifest_cid' not in own
                    and x.get('head_digest') == activation['head_digest'],
                    DynStatus.REFUSED_RECEIPT, 'eligible manifest wins over head reconstruction')
                require(reset_key is not None and verify_reset is not None and r.get(reset_key) == reset_receipt,
                        DynStatus.REFUSED_RECEIPT, 'head reset needs its current reset receipt')
                require(verify_reset(cbor.decode(cbor.encode(semantic)), reset_receipt) is True,
                        DynStatus.REFUSED_RECEIPT, 'reset receipt/reconstruction not verified')
                tx.row(reset_key, r.get(reset_key))
            if 'verification_policy' in self.ro:
                require(type(proof) is CandidateGuard, DynStatus.REFUSED_RECEIPT, 'full activation proof required')
                candidate_effect(tx, r, run_object=self.ro, candidate=dict(
                    state_digest=activation['state_digest'], rank_digests=ready['rank_digests'],
                    verifier_digest=verifier_digest), kind='activation', object_id=str(block),
                    term=own['term'], sequence=head['fold_seq'], parent_key=relay_b, proof=proof, owner_lost=True)
            else:
                require(proof is None, DynStatus.REFUSED_RECEIPT, 'proof supplied while disabled')
            # A2-09a: terminalize each held capacity slot in the SAME CAS.
            for kind, pid, inc in [('donor', x['from_pid'], x['from_inc']), ('target', x['to_pid'], x['to_inc'])]:
                key = S.rest(kind + '-slot', pid)
                require(self.p.key(key) in r.rows, DynStatus.REFUSED_ATTEMPT, 'slot keys changed since discovery')
                tx.row(key, r.get(key))
                if r.get(key) is None:
                    continue
                slot = SLOT.decode(r.get(key).value)
                require((slot['participant_id'], slot['incarnation'], slot['block'], slot['attempt_id']) ==
                    (pid, inc, block, attempt_id), DynStatus.REFUSED_ATTEMPT, 'slot belongs to another attempt')
                terminal = dict(v=1, term=1, participant_id=pid, incarnation=inc, reservation_id=slot['reservation_id'],
                    workflow_id=slot['workflow_id'], attempt_id=attempt_id, state='RELEASED')
                terminal['decision_digest'] = ids.sha256(cbor.encode(terminal))
                tk = S.rest('terminal-slot', slot['reservation_id'])
                tx.absent(tk).put(tk, M.TERMINAL_SLOT.encode(terminal)).delete(key)
            newown = dict(own, state='ACTIVE', holder_pid=self.pid, holder_inc=self.inc, term=own['term'] + 1)
            newown.pop('xfer_attempt', None)
            newx = dict(x, status='DONE', attempt_active=False, term=x['term'] + 1)
            S.validate_terminal_transition(x, newx)
            tx.put(ok, OWN_ROW.encode(newown)).put(xk, TERMINAL_XFER.encode(newx))
            tx.put(vk, S.ACTIVATION_RECORD.encode(activation))
            tx.charge_replay(scope, r.get(index), live_window=self.ro['limits']['replay_window_keys'],
                             source_lineage=self.binding['lineage_id'])
            tx.receipt(q, phash, 'OK', self.binding)
            return tx

        return commit(self.store, self.p, q=q, phash=phash, read_suffixes=keys, build=build, attempts=1,
            retry_min_ms=self.ro['limits']['cas_retry_min_ms'], retry_max_ms=self.ro['limits']['cas_retry_max_ms'])


def faa_replay(tx, reads, name, *, admission_delta, operation_slots, run_object, binding,
               queue_delta=None, queue_entries=None):
    """N-A1-4: one CAS charges pending admissions plus retained operations.

    Queue and root are compared in the same services transaction; removing an
    admission cannot refund an unrelated operation or an archived identity.
    """
    def require(ok, status, detail):
        if not ok:
            raise Refuse(status, detail)
    require(name in S.FAA_NAMES and tx.p == reads.partition and tx.p.domain == 'services',
            DynStatus.REFUSED_BINDING, 'FAA replay destination')
    require(S.binding_of(run_object) == S.binding_of(binding) and tx.p.run_id == binding['run_id'],
            DynStatus.REFUSED_BINDING, 'FAA replay run')
    require(type(admission_delta) is int and type(operation_slots) is int and operation_slots > 0,
            DynStatus.RECORD_REJECTED, 'FAA replay delta/slots')
    queue_delta = admission_delta if queue_delta is None else queue_delta
    require(type(queue_delta) is int and (run_object['v'] == 2 or queue_delta == admission_delta),
            DynStatus.RECORD_REJECTED, 'separate queue accounting requires v2')
    require(queue_delta == admission_delta or queue_delta < admission_delta <= 0,
            DynStatus.REFUSED_RECEIPT, 'only excluded retained admissions may leave the queue without a refund')
    pending_key, root_key = 'faa-pending/' + name, 'root/faa/' + name
    pending_schema = S.FAA_PENDING_V2 if run_object['v'] == 2 else S.FAA_PENDING
    admission_schema = S.FAA_ADMISSION_V2 if run_object['v'] == 2 else S.FAA_ADMISSION
    before = reads.decoded(pending_key, pending_schema)
    writes = [o for o in tx.success if isinstance(o, Put) and o.key == tx.p.key(pending_key)]
    require(len(writes) == 1, DynStatus.REFUSED_RECEIPT, 'FAA pending update absent')
    after = pending_schema.decode(writes[0].value)
    if run_object['v'] == 2:
        for value in (before, after):
            require(value is None or S.binding_of(value) == S.binding_of(binding),
                    DynStatus.REFUSED_BINDING, 'FAA queue binding differs')
    require(after['name'] == name and (before is None or before['name'] == name)
        and after['count'] == (0 if before is None else before['count']) + queue_delta,
        DynStatus.REFUSED_BINDING, 'FAA queue delta differs')
    admission_prefix = tx.p.key('faa-admit/' + name + '/')
    puts = [o for o in tx.success if isinstance(o, Put) and o.key.startswith(admission_prefix)]
    deletes = [o for o in tx.success if isinstance(o, Delete) and o.key.startswith(admission_prefix)]
    require(len(puts) - len(deletes) == admission_delta, DynStatus.REFUSED_BINDING, 'FAA admission writes differ from delta')
    for op in puts:
        row = admission_schema.decode(op.value)
        require(run_object['v'] == 1 or S.binding_of(row) == S.binding_of(binding),
                DynStatus.REFUSED_BINDING, 'FAA admission binding differs')
        require(op.key == tx.p.key(S.rest('faa-admit', name, row['contributor_pid'], row['contributor_inc'], row['seq']))
            and row['name'] == name, DynStatus.REFUSED_BINDING, 'FAA admission path differs')
        require(op.key in reads.rows and reads.rows[op.key] is None, DynStatus.REFUSED_RECEIPT, 'FAA admission is not create-only')
        tx.row(tx.p.suffix_of(op.key), None)
    for op in deletes:
        require(op.range_end is None and op.key in reads.rows and reads.rows[op.key] is not None,
                DynStatus.REFUSED_RECEIPT, 'FAA refunded admission absent')
        row = admission_schema.decode(reads.rows[op.key].value)
        require(run_object['v'] == 1 or S.binding_of(row) == S.binding_of(binding),
                DynStatus.REFUSED_BINDING, 'FAA refunded admission binding differs')
        require(row['name'] == name and op.key == tx.p.key(S.rest('faa-admit', name,
            row['contributor_pid'], row['contributor_inc'], row['seq'])), DynStatus.REFUSED_BINDING, 'FAA refunded admission path differs')
        tx.row(tx.p.suffix_of(op.key), reads.rows[op.key])
    if run_object['v'] == 2:
        require(type(queue_entries) is tuple
            and len(queue_entries) == 2 and all(type(raw) is bytes for raw in queue_entries),
            DynStatus.REFUSED_RECEIPT, 'v2 queue accounting requires both original entry lists')
        entries_before, entries_after = (cbor.decode(raw) for raw in queue_entries)
        for value, raw, entries in ((before, queue_entries[0], entries_before), (after, queue_entries[1], entries_after)):
            require(type(entries) is list and all(type(k) is str and k.startswith('faa-admit/' + name + '/') for k in entries)
                and entries == sorted(set(entries)) and (entries == [] if value is None else
                    value['entries_cid'] == ids.cid(raw) and value['entries_digest'] == ids.sha256(raw)
                    and value['count'] == len(entries)),
                DynStatus.REFUSED_RECEIPT, 'FAA queue list identity/extent differs')
        removed = set(entries_before) - set(entries_after)
        added = set(entries_after) - set(entries_before)
        created = {tx.p.suffix_of(op.key) for op in puts}
        deleted = {tx.p.suffix_of(op.key) for op in deletes}
        require(added == created and deleted <= removed
            and len(removed - deleted) == admission_delta - queue_delta,
            DynStatus.REFUSED_RECEIPT, 'FAA included/excluded queue removal differs')
        for key in removed - deleted:
            require(tx.p.key(key) in reads.rows and reads.get(key) is not None and key not in tx.written,
                    DynStatus.REFUSED_RECEIPT, 'excluded admission must be retained and compared')
            row = admission_schema.decode(reads.get(key).value)
            require(S.binding_of(row) == S.binding_of(binding) and row['name'] == name and key ==
                S.rest('faa-admit', name, row['contributor_pid'], row['contributor_inc'], row['seq']),
                DynStatus.REFUSED_BINDING, 'excluded admission identity differs')
            tx.row(key, reads.get(key))
    # Existing callers already pin admissions; duplicate conjunctions must not
    # consume the cohort's fixed operation budget a second time.
    tx.compares = list(dict.fromkeys(tx.compares))
    tx.row(pending_key, reads.get(pending_key))
    if queue_delta < 0:
        require(tx.p.key(root_key) in reads.rows and root_key in tx.written,
                DynStatus.REFUSED_RECEIPT, 'FAA settlement root not read/written')
        tx.row(root_key, reads.get(root_key))
    scope, key = 'faa.' + name, 'replay/index/faa.' + name
    old = reads.decoded(key, S.REPLAY_INDEX)
    window = run_object['limits']['replay_window_keys']
    sealed = _SEALED_REPLAY_WINDOW.get(tx.p.run_id)
    require(sealed is None or sealed == window, DynStatus.REFUSED_STATE, 'FAA replay window differs from process seal')
    old = old or dict(v=1, term=0, scope=scope, retired_sequence_floor=0, live_window=window,
        occupancy=0, reserved_slots=0, archive_cid=EMPTY_ARCHIVE_CID, source_lineage=binding['lineage_id'])
    require(old['scope'] == scope and old['live_window'] == window and old['source_lineage'] == binding['lineage_id'],
            DynStatus.REFUSED_BINDING, 'FAA replay source/window differs')
    require(old['occupancy'] >= (0 if before is None else before['count']), DynStatus.REFUSED_RECEIPT,
            'FAA replay index does not account for existing admissions')
    count = old['occupancy'] + admission_delta + operation_slots
    require(0 <= count and count + old['reserved_slots'] <= window, DynStatus.REFUSED_LIMIT, 'FAA replay occupancy')
    tx.row(key, reads.get(key)).put(key, S.REPLAY_INDEX.encode(dict(old, term=old['term'] + 1, occupancy=count)))
