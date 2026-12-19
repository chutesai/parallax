"""T-44 runtime-control write, T-45 participant-order write, and pull bytes.

Built only on the A1 engine (``txn`` + ``schema``). This module does not open
its own etcd connection and does not register a gRPC handler.

[DECISION] T-44.C (Z control/name) and T-44.U (R control/name) are separate
conjunctions chosen from the linearizable read. The same split is T-45.C / T-45.U.
[DECISION] ``term`` equals ``control_seq`` (and ``order_seq``). Both start at 1
and advance together, so the caller's sequence is in ``payload_hash`` without a
leader-revision race. A stored row whose term and sequence differ is REFUSED_STATE.
[DECISION] ``values_cid`` is the CID of the canonical control map. The map is a
create-only blob at ``control-blob/<cid hex>`` (equal bytes are a C-02 compare;
different bytes are REFUSED_DIGEST). ``document_cid`` is the CID of
``document_bytes`` when the caller passes them, otherwise ``values_cid``.
[DECISION] ControlHistory (no Part B table; the T-44 write says "CID/index") is
create-only ``control-history/<name>/<control_seq>`` with ``term`` fixed at 1.
[DECISION] payload_hash covers the binding ids and the effect fields the caller
named, including the order's effective token (not an Order field). It does not
cover policy_seq, the supervisor leader revision, or a retry clock. Receipt
resolution runs before policy, token-floor, predecessor, and deadline checks
(A0-15 / A0-16). The same q and hash returns the original result after those move.
[DECISION] ORDER.action is not a schema choice. B3.3.3 requires a decoder to
accept an unknown action. ``write_order`` still refuses anything outside
drain/stop/rejoin with REFUSED_STATE before it touches the store.
[DECISION] ``orders_snapshot`` / ``controls_snapshot`` are the canonical
iarrays whose CIDs are PolicyCopy.orders_cid and PolicyCopy.controls_cid.
T-46 non-release refresh (``refresh_policy``) writes those two fields.
``refresh_if_stale`` is the supervisor tick: it compares those CIDs with the
current rows and runs that refresh when they differ.
T-46.G (any edge into TRAINING) and T-47 projection are not this package.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus

from . import schema as S
from . import txn as T
from .client import AmbiguousCommit, StoreError, StoreUnavailable

DOCUMENT_NAME = "document"
SUPERVISOR = "supervisor"
KNOWN_ORDER_ACTIONS = ("drain", "stop", "rejoin", "upgrade")
_UINT64 = 1 << 64


def _min_uint(n: int):
    def check(value: int) -> None:
        if value < n:
            raise DynError(DynStatus.RECORD_REJECTED, f"expected uint >= {n}")

    return check


def _control_name(value: object) -> None:
    try:
        if not isinstance(value, str) or S.component(value) != value:
            raise DynError(DynStatus.RECORD_REJECTED, "control name is not one path component")
    except ValueError as exc:
        raise DynError(DynStatus.RECORD_REJECTED, "control name is not one path component") from exc


def _participant_id(value: object) -> None:
    if value == "*":
        return
    if not ids.is_hex64(value):
        raise DynError(DynStatus.RECORD_REJECTED, "participant_id must be 64 lowercase hex or *")


def _order_id(value: object) -> None:
    if not isinstance(value, str) or len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
        raise DynError(DynStatus.RECORD_REJECTED, "order_id must be 32 lowercase hex")


def _reason(value: object) -> None:
    if not isinstance(value, str) or not value.isascii() or len(value.encode("ascii")) > 256:
        raise DynError(DynStatus.RECORD_REJECTED, "reason must be ASCII and at most 256 bytes")


def _history_term(value: int) -> None:
    if value != 1:
        raise DynError(DynStatus.RECORD_REJECTED, "control-history term is 1")


def _order_cross(row: dict) -> None:
    star = row["participant_id"] == "*"
    if star and row["incarnation"] != 0:
        raise DynError(DynStatus.RECORD_REJECTED, "wildcard order incarnation must be 0")
    if not star and row["incarnation"] == 0:
        raise DynError(DynStatus.RECORD_REJECTED, "incarnation 0 is only valid when participant_id is *")


def _run_state_cross(row: dict) -> None:
    open_barrier = row["barrier"] == "open"
    has_proof = "ready_proof_cid" in row or "ready_proof_digest" in row
    if open_barrier and ("ready_proof_cid" not in row or "ready_proof_digest" not in row):
        raise DynError(DynStatus.RECORD_REJECTED, "open run-state requires ready_proof_cid and ready_proof_digest")
    if not open_barrier and has_proof:
        raise DynError(DynStatus.RECORD_REJECTED, "closed run-state has no readiness proof")


RUNTIME_CONTROL = S.Schema("runtime-control", (
    S.F("v", S.UINT),
    S.F("term", S.UINT, check=_min_uint(1)),
    S.F("name", S.TSTR, check=_control_name),
    S.F("document_cid", S.CID),
    S.F("control_seq", S.UINT, check=_min_uint(1)),
    S.F("effective_tokens", S.UINT),
    S.F("values_cid", S.CID),
))

# [DECISION] Local copy of B3.10.2. schema.py does not own this record yet.
PARTICIPANT_TERM = S.Schema("participant-term", (
    S.F("v", S.UINT),
    S.F("participant_id", S.TSTR, check=_participant_id),
    S.F("incarnation", S.UINT),
    S.F("participant_term", S.UINT),
    S.F("term", S.UINT, check=_min_uint(1)),
    S.F("status", S.TSTR, choices=("live", "revoked")),
    S.F("source_generation", S.UINT),
    S.F("source_revision", S.UINT),
    S.F("source_digest", S.DIGEST),
    S.F("role", S.TSTR),
    S.F("effect_scope", S.TSTR),
))

ORDER_V1 = S.Schema("order", (
    S.F("v", S.UINT),
    S.F("order_id", S.TSTR, check=_order_id),
    S.F("participant_id", S.TSTR, check=_participant_id),
    S.F("incarnation", S.UINT),
    S.F("participant_term", S.UINT),
    S.F("action", S.TSTR),
    S.F("order_seq", S.UINT, check=_min_uint(1)),
    S.F("reason", S.TSTR, check=_reason),
    S.F("term", S.UINT, check=_min_uint(1)),
    S.F("expiry_unix_ms", S.UNIX_MS),
), validator=_order_cross)


def _upgrade_body(body):
    S._flat_record(body, (S.F("target_digest", S.DIGEST), S.F("boundary_token", S.UINT),
        S.F("protocol_version_min", S.UINT), S.F("protocol_version_max", S.UINT)))
    if not 0 <= body["protocol_version_max"] - body["protocol_version_min"] <= 1:
        raise DynError(DynStatus.RECORD_REJECTED, "upgrade protocol interval")


def _upgrade_cross(row):
    _order_cross(row)
    if row["participant_id"] == "*" or row['action'] not in KNOWN_ORDER_ACTIONS:
        raise DynError(DynStatus.REFUSED_STATE, "v2 order requires an exact participant and known action")
    if (row['action'] == 'upgrade') != ('upgrade' in row):
        raise DynError(DynStatus.RECORD_REJECTED, 'upgrade extent differs from action')
    if 'upgrade' in row:
        _upgrade_body(row["upgrade"])


ORDER_V2 = S.Schema("order", ORDER_V1.fields + S.context_fields() + (
    S.F("upgrade", S.MAP, required=False),), version=2, validator=_upgrade_cross)
ORDER = S.VersionedSchemas(ORDER_V1, ORDER_V2)

# [DECISION] Local copy of B3.10 RunState. schema.py does not own this record yet.
# Key suffix is Part B's ``run-state`` (A's ``run/state`` names the same row).
RUN_STATE = S.Schema("run-state", (
    S.F("v", S.UINT),
    S.F("term", S.UINT, check=_min_uint(1)),
    S.F("barrier", S.TSTR, choices=("closed", "open")),
    S.F("ready_proof_cid", S.CID, required=False),
    S.F("ready_proof_digest", S.DIGEST, required=False),
), validator=_run_state_cross)

CONTROL_HISTORY = S.Schema("control-history", (
    S.F("v", S.UINT),
    S.F("name", S.TSTR, check=_control_name),
    S.F("control_seq", S.UINT, check=_min_uint(1)),
    S.F("document_cid", S.CID),
    S.F("values_cid", S.CID),
    S.F("term", S.UINT, check=_history_term),
))

_VIEW_CONTROL = S.Schema("control-view", (
    S.F("v", S.UINT),
    S.F("name", S.TSTR, check=_control_name),
    S.F("term", S.UINT),
    S.F("control_seq", S.UINT),
    S.F("effective_tokens", S.UINT),
    S.F("document_cid", S.CID),
    S.F("values_cid", S.CID),
    S.F("row", S.BSTR),
    S.F("values", S.BSTR),
))

CONTROLS_VIEW = S.Schema("controls-view", (
    S.F("v", S.UINT),
    S.F("run_id", S.HEX32),
    S.F("participant_id", S.TSTR, check=_participant_id),
    S.F("controls", S.ARRAY, elem=_VIEW_CONTROL, iarray=("name",)),
    S.F("order", S.BSTR, required=False),
    S.F("wildcard_order", S.BSTR, required=False),
))


@dataclass(frozen=True)
class ParsedControl:
    name: str
    term: int
    control_seq: int
    effective_tokens: int
    document_cid: bytes
    values_cid: bytes
    row: dict
    values: dict
    row_bytes: bytes
    values_bytes: bytes


@dataclass(frozen=True)
class ParsedView:
    run_id: str
    participant_id: str
    controls: tuple[ParsedControl, ...]
    order: dict | None
    wildcard_order: dict | None


def document_values_map(issued_at: str, note: str, entries_json: bytes) -> dict:
    """Trainer-document control map. The JSON object is bytes because B1.2 has no float or null."""
    if not isinstance(issued_at, str) or not isinstance(note, str) or not isinstance(entries_json, (bytes, bytearray)):
        raise DynError(DynStatus.RECORD_REJECTED, "document values map fields")
    if len(note) > 1024:
        raise DynError(DynStatus.RECORD_REJECTED, "note exceeds 1024 characters")
    return {"entries_json": bytes(entries_json), "issued_at": issued_at, "note": note}


def _partition(run_id: str) -> S.Partition:
    try:
        return S.Partition(run_id, "services")
    except ValueError as exc:
        raise DynError(DynStatus.REFUSED_BINDING, str(exc)) from None


def _as_store_status(exc: Exception) -> DynError:
    return DynError(DynStatus.RETRY_UNAVAILABLE, str(exc))


def _one(store, key: str, *, revision: int = 0):
    try:
        return store.get(key, revision=revision)
    except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
        raise _as_store_status(exc) from None


def _prefix(store, prefix: str, *, revision: int = 0):
    try:
        return store.range_prefix(prefix, revision=revision)
    except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
        raise _as_store_status(exc) from None


def _binding(binding: dict, run_id: str) -> dict:
    try:
        checked = S.LINEAGE_BINDING.validate(dict(binding))
    except DynError:
        raise
    if checked["run_id"] != run_id:
        raise DynError(DynStatus.REFUSED_BINDING, "binding run_id does not match the partition")
    return checked


def _uint(value: object, what: str) -> int | DynError:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= _UINT64:
        return DynError(DynStatus.RECORD_REJECTED, f"{what} must be a uint")
    return int(value)


def _guard_precheck(guard: T.ElectionGuard, partition: S.Partition) -> DynError | None:
    if not isinstance(guard, T.ElectionGuard) or not guard.lease_id:
        return DynError(DynStatus.REFUSED_ROLE, "supervisor election guard has no lease")
    expect = S.svc_key(SUPERVISOR, partition)
    if guard.suffix != expect:
        return DynError(DynStatus.REFUSED_ROLE, "guard is not the supervisor election")
    try:
        record = S.LEADER_RECORD.decode(guard.value)
    except DynError as exc:
        return exc
    if record["service"] != SUPERVISOR:
        return DynError(DynStatus.REFUSED_ROLE, "leader record is not supervisor")
    return None


def _outcome_from(exc: DynError, revision: int = 0) -> T.Outcome:
    return T.Outcome(exc.status, revision, detail=str(exc))


def _decode_or_none(schema: S.Schema, row):
    if row is None:
        return None
    try:
        return schema.decode(row.value)
    except DynError:
        return None


def _classify_common(after: T.Reads, *, guard: T.ElectionGuard, binding: dict,
                     effective_token: int, guard_term: int, supported_versions=(1,)) -> DynStatus | None:
    leader = after.get(guard.suffix)
    if leader is None:
        return DynStatus.RETRY_NOT_LEADER
    record = _decode_or_none(S.LEADER_RECORD, leader)
    if record is None or record["service"] != SUPERVISOR:
        return DynStatus.REFUSED_ROLE
    if int(record["term"]) != int(guard_term):
        return DynStatus.REFUSED_TERM
    if leader.value != guard.value or leader.lease != guard.lease_id or leader.mod_revision != guard.leader_revision:
        return DynStatus.RETRY_NOT_LEADER
    lineage = after.get("lineage")
    try:
        expect = S.LINEAGE_BINDING.encode(binding)
    except DynError:
        return DynStatus.REFUSED_BINDING
    if lineage is None or lineage.value != expect:
        return DynStatus.REFUSED_BINDING
    policy = _decode_or_none(S.POLICY_COPIES if 2 in supported_versions else S.POLICY_COPY, after.get("policy"))
    if policy is None or policy["run_status"] == "CLOSED":
        return DynStatus.REFUSED_POLICY
    if int(effective_token) < int(policy["valid_from_tokens"]):
        return DynStatus.REFUSED_POLICY
    return None


def runtime_control_ids(binding: dict, name: str, control_seq: int, effective_token: int,
                        values_cid: bytes, document_cid: bytes) -> tuple[str, bytes]:
    """Stable ``q`` and payload hash for one T-44 request (A0-14). No policy_seq."""
    payload = {
        "binding": S.binding_of(binding),
        "name": name,
        "control_seq": int(control_seq),
        "term": int(control_seq),
        "effective_tokens": int(effective_token),
        "values_cid": bytes(values_cid),
        "document_cid": bytes(document_cid),
    }
    return T.q_key("control", name, int(control_seq)), T.payload_hash(payload)


def order_ids(binding: dict, participant_id: str, incarnation: int, participant_term: int, action: str,
              reason: str, expiry_unix_ms: int, effective_token: int, order_seq: int, order_id: str,
              *, upgrade=None) -> tuple[str, bytes]:
    """Stable ``q`` and payload hash for one T-45 request (A0-14). No policy_seq."""
    payload = {
        "action": action,
        "binding": S.binding_of(binding),
        "effective_token": int(effective_token),
        "expiry_unix_ms": int(expiry_unix_ms),
        "incarnation": int(incarnation),
        "order_id": order_id,
        "order_seq": int(order_seq),
        "participant_id": participant_id,
        "participant_term": int(participant_term),
        "reason": reason,
        "term": int(order_seq),
    }
    if upgrade is not None:
        payload["upgrade"] = upgrade
    return T.q_key("order", participant_id, int(incarnation), int(order_seq)), T.payload_hash(payload)


def _read_receipt(store, partition: S.Partition, q: str, phash: bytes) -> T.Outcome | None:
    """A0-16. Live ``op/q``, else the archived receipt at the same revision (C-RC2-16).

    None means neither is present. The outcome revision is the receipt's commit
    revision, which archiving does not change.
    """
    try:
        row, revision = T.get_receipt(store, partition, q)
    except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
        return _outcome_from(_as_store_status(exc))
    except DynError as exc:
        return _outcome_from(exc)
    if row is None:
        return None
    try:
        rec = S.OPERATION_RECEIPT.decode(row.value)
    except DynError as exc:
        return _outcome_from(exc, revision)
    commit_rev = int(row.mod_revision)
    if rec["payload_hash"] != phash:
        return T.Outcome(DynStatus.PAYLOAD_FORK, commit_rev, rec["result"], rec, "same q, different payload hash")
    return T.Outcome(DynStatus.IDEMPOTENT_REPLAY, commit_rev, rec["result"], rec)


def query_receipt(store, run_id: str, q: str, payload_hash: bytes) -> T.Outcome:
    """Linearizable read of ``op/q``. Absence is not a commit and not a rejection (A0-17)."""
    try:
        partition = _partition(run_id)
        if not isinstance(q, str):
            raise DynError(DynStatus.RECORD_REJECTED, "q must be a path component")
        S.component(q)
    except DynError as exc:
        return _outcome_from(exc)
    except ValueError:
        return T.Outcome(DynStatus.RECORD_REJECTED, detail="q is not one path component")
    if not isinstance(payload_hash, (bytes, bytearray)) or len(payload_hash) != 32:
        return T.Outcome(DynStatus.REFUSED_DIGEST, detail="payload_hash must be 32 bytes")
    found = _read_receipt(store, partition, q, bytes(payload_hash))
    if found is None:
        return T.Outcome(DynStatus.UNKNOWN_COMMIT, detail="no receipt through this revision")
    return found


def _load_policy_and_seq(store, partition: S.Partition, *, supported_versions=(1,)):
    try:
        row, _ = store.get(partition.key("policy"))
    except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
        return None, _outcome_from(_as_store_status(exc))
    if row is None:
        return None, T.Outcome(DynStatus.REFUSED_POLICY, detail="no committed policy")
    try:
        policy = (S.POLICY_COPIES if 2 in supported_versions else S.POLICY_COPY).decode(row.value)
    except DynError as exc:
        return None, _outcome_from(exc)
    if policy["run_status"] == "CLOSED":
        return None, T.Outcome(DynStatus.REFUSED_POLICY, detail="run is CLOSED")
    return policy, None


def write_runtime_control(store, run_id, binding, guard, name, values_map, effective_token, *,
                          document_bytes: bytes | None = None, control_seq: int | None = None,
                          live_window: int = 256, run_object=None) -> T.Outcome:
    """T-44. One conjunction under E(supervisor), L, Q, D(q). Create and update are separate."""
    try:
        partition = _partition(run_id)
        binding = _binding(binding, run_id)
        _control_name(name)
        run_object = None if run_object is None else S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(run_object))
    except DynError as exc:
        return _outcome_from(exc)
    token = _uint(effective_token, "effective_token")
    versions = (1,) if run_object is None else (run_object['v'],)
    if isinstance(token, DynError):
        return _outcome_from(token)
    if not isinstance(values_map, dict) or any(not isinstance(k, str) for k in values_map):
        return T.Outcome(DynStatus.RECORD_REJECTED, detail="values map must be a string-keyed map")
    try:
        values_bytes = cbor.encode(values_map)
    except cbor.CanonicalError as exc:
        return T.Outcome(DynStatus[exc.status], detail=str(exc))
    values_cid = ids.cid(values_bytes)
    if document_bytes is None:
        document_cid = values_cid
    elif isinstance(document_bytes, (bytes, bytearray)):
        document_cid = ids.cid(bytes(document_bytes))
    else:
        return T.Outcome(DynStatus.RECORD_REJECTED, detail="document_bytes must be bytes")
    # An explicit sequence is a replay key. Resolve it before any mutable-row read (A0-16).
    if control_seq is not None:
        parsed = _uint(control_seq, "control_seq")
        if isinstance(parsed, DynError):
            return _outcome_from(parsed)
        if parsed < 1:
            return T.Outcome(DynStatus.REFUSED_PREDECESSOR, detail="control_seq starts at 1")
        seq = parsed
        q, phash = runtime_control_ids(binding, name, seq, token, values_cid, document_cid)
        replay = _read_receipt(store, partition, q, phash)
        if replay is not None:
            return replay
    try:
        existing, _ = store.get(partition.key(S.rest("control", name)))
    except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
        return _outcome_from(_as_store_status(exc))
    if control_seq is None:
        if existing is None:
            seq = 1
        else:
            try:
                prev = RUNTIME_CONTROL.decode(existing.value)
            except DynError as exc:
                return _outcome_from(exc)
            if int(prev["control_seq"]) >= _UINT64 - 1:
                return T.Outcome(DynStatus.REFUSED_LIMIT, detail="control_seq overflow")
            seq = int(prev["control_seq"]) + 1
        q, phash = runtime_control_ids(binding, name, seq, token, values_cid, document_cid)
        replay = _read_receipt(store, partition, q, phash)
        if replay is not None:
            return replay
    bad_guard = _guard_precheck(guard, partition)
    if bad_guard is not None:
        return _outcome_from(bad_guard)
    guard_term = int(S.LEADER_RECORD.decode(guard.value)["term"])
    policy, failure = _load_policy_and_seq(store, partition, supported_versions=versions)
    if failure is not None:
        return failure
    assert policy is not None
    if token < int(policy["valid_from_tokens"]):
        return T.Outcome(DynStatus.REFUSED_POLICY, detail="effective token is below policy.valid_from_tokens")
    if existing is not None:
        try:
            prev = RUNTIME_CONTROL.decode(existing.value)
        except DynError as exc:
            return _outcome_from(exc)
        if token < int(prev["effective_tokens"]) and seq == int(prev["control_seq"]) + 1:
            return T.Outcome(DynStatus.REFUSED_POLICY, detail="effective token regressed")
    control_suffix = S.rest("control", name)
    history_suffix = S.rest("control-history", name, seq)
    blob_suffix = S.rest("control-blob", values_cid.hex())
    scope = f"control.{name}"
    replay_suffix = S.rest("replay", "index", scope)

    def build(reads: T.Reads) -> T.Txn:
        fresh = _decode_or_none(S.POLICY_COPIES if 2 in versions else S.POLICY_COPY, reads.get("policy"))
        if fresh is None:
            raise T.Refuse(DynStatus.REFUSED_POLICY, "no committed policy")
        if run_object is not None and (fresh['v'] != run_object['v']
                or S.binding_of(run_object) != S.binding_of(binding)
                or fresh['run_object_digest'] != ids.sha256(S.RUN_OBJECTS.encode(run_object))):
            raise T.Refuse(DynStatus.REFUSED_POLICY, 'control signed run/policy differs')
        if token < int(fresh["valid_from_tokens"]):
            raise T.Refuse(DynStatus.REFUSED_POLICY, "effective token is below policy.valid_from_tokens")
        current = reads.get(control_suffix)
        if current is None:
            if seq != 1:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "create requires control_seq 1")
        else:
            cur = RUNTIME_CONTROL.decode(current.value)
            if cur["name"] != name:
                raise T.Refuse(DynStatus.RECORD_REJECTED, "control name does not match the path")
            if int(cur["term"]) != int(cur["control_seq"]):
                raise T.Refuse(DynStatus.REFUSED_STATE, "stored control term != control_seq")
            if seq != int(cur["control_seq"]) + 1:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "control_seq must be the stored sequence + 1")
            if token < int(cur["effective_tokens"]):
                raise T.Refuse(DynStatus.REFUSED_POLICY, "effective token regressed")
            if int(cur["term"]) >= _UINT64 - 1:
                raise T.Refuse(DynStatus.REFUSED_LIMIT, "control term overflow")
        if reads.get(history_suffix) is not None:
            raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "control-history row already exists")
        blob = reads.get(blob_suffix)
        if blob is not None and blob.value != values_bytes:
            raise T.Refuse(DynStatus.REFUSED_DIGEST, "control-blob bytes do not match values_cid")
        row = {
            "v": 1, "term": seq, "name": name, "document_cid": document_cid,
            "control_seq": seq, "effective_tokens": token, "values_cid": values_cid,
        }
        history = {
            "v": 1, "name": name, "control_seq": seq, "document_cid": document_cid,
            "values_cid": values_cid, "term": 1,
        }
        tx = T.Txn(partition)
        tx.lineage(binding)
        tx.policy(reads.get("policy"), supported_versions=versions)
        tx.leader(guard, service=SUPERVISOR)
        if current is None:
            tx.absent(control_suffix)
        else:
            tx.row(control_suffix, current)
        tx.absent(history_suffix)
        if blob is None:
            tx.absent(blob_suffix)
            tx.put(blob_suffix, values_bytes)
        else:
            tx.value(blob_suffix, values_bytes)
        tx.put(control_suffix, RUNTIME_CONTROL.encode(row))
        tx.put(history_suffix, CONTROL_HISTORY.encode(history))
        tx.charge_replay(scope, reads.get(replay_suffix), live_window=int(live_window),
                         source_lineage=binding["lineage_id"])
        tx.receipt(q, phash, "OK", binding)
        return tx

    def classify(after: T.Reads) -> DynStatus | None:
        common = _classify_common(after, guard=guard, binding=binding,
                                  effective_token=token, guard_term=guard_term, supported_versions=versions)
        if common is not None:
            return common
        current = after.get(control_suffix)
        if seq == 1 and current is not None and _decode_or_none(RUNTIME_CONTROL, current) is None:
            return DynStatus.RECORD_REJECTED
        if current is None:
            if seq != 1:
                return DynStatus.REFUSED_PREDECESSOR
        else:
            cur = _decode_or_none(RUNTIME_CONTROL, current)
            if cur is None:
                return DynStatus.RECORD_REJECTED
            if seq != int(cur["control_seq"]) + 1:
                return DynStatus.REFUSED_PREDECESSOR
        if after.get(history_suffix) is not None:
            return DynStatus.REFUSED_PREDECESSOR
        blob = after.get(blob_suffix)
        if blob is not None and blob.value != values_bytes:
            return DynStatus.REFUSED_DIGEST
        return None

    return T.commit(
        store, partition, q=q, phash=phash,
        read_suffixes=[control_suffix, history_suffix, blob_suffix, "policy", "lineage", replay_suffix, guard.suffix],
        build=build, classify=classify,
    )


def _order_id_for(participant_id: str, incarnation: int, order_seq: int, action: str, reason: str,
                  expiry_unix_ms: int) -> str:
    body = cbor.encode({
        "action": action, "expiry": expiry_unix_ms, "inc": incarnation, "order_seq": order_seq,
        "pid": participant_id, "reason": reason,
    })
    return hashlib.sha256(body).hexdigest()[:32]


def write_order(store, run_id, binding, guard, participant_id, incarnation, participant_term, action, reason,
                expiry_unix_ms, effective_token, *, order_seq: int | None = None, order_id: str | None = None,
                now_ms: int, live_window: int = 256, upgrade=None, run_object=None,
                rollout_guard=None, source_guard=None) -> T.Outcome:
    """T-45. R(pterm/pid) is never weakened, including for participant ``*``."""
    if action not in KNOWN_ORDER_ACTIONS:
        return T.Outcome(DynStatus.REFUSED_STATE, detail="order action is not drain, stop, or rejoin")
    if (action == "upgrade") != (upgrade is not None) or (action == "upgrade" and
            (run_object is None or participant_id == "*")):
        return T.Outcome(DynStatus.REFUSED_STATE, detail="upgrade requires a versioned body and signed run context")
    if upgrade is not None:
        try:
            _upgrade_body(upgrade)
            S.RUN_OBJECTS.validate(run_object)
            if run_object["v"] != 2:
                raise DynError(DynStatus.REFUSED_POLICY, "upgrade requires v2")
            if (type(rollout_guard) is not T.ElectionGuard or not rollout_guard.lease_id
                    or rollout_guard.suffix != S.svc_key("rollout", _partition(run_id))
                    or S.LEADER_RECORD.decode(rollout_guard.value)["service"] != "rollout"):
                raise DynError(DynStatus.REFUSED_ROLE, "existing rollout election guard required")
        except DynError as exc:
            return _outcome_from(exc)
    try:
        run_object = None if run_object is None else S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(run_object))
    except DynError as exc:
        return _outcome_from(exc)
    versions = (1,) if run_object is None else (run_object['v'],)
    if source_guard is not None:
        from mesh.runtime.cpu_drain_order import CpuDrainOrderGuard
        if type(source_guard) is not CpuDrainOrderGuard or run_object is None or source_guard.r.ro != run_object:
            return T.Outcome(DynStatus.REFUSED_BINDING, detail='CPU drain requires its authenticated source guard')
    # [DECISION] A reason that is not ASCII or is longer than 256 bytes is REFUSED_STATE
    # before any store read. The schema still rejects a stored row that breaks the same rule.
    if not isinstance(reason, str) or not reason.isascii() or len(reason.encode("ascii")) > 256:
        return T.Outcome(DynStatus.REFUSED_STATE, detail="reason must be ASCII and at most 256 bytes")
    try:
        _participant_id(participant_id)
    except DynError as exc:
        return _outcome_from(exc)
    now = _uint(now_ms, "now_ms")
    expiry = _uint(expiry_unix_ms, "expiry_unix_ms")
    inc = _uint(incarnation, "incarnation")
    pterm = _uint(participant_term, "participant_term")
    token = _uint(effective_token, "effective_token")
    for item in (now, expiry, inc, pterm, token):
        if isinstance(item, DynError):
            return _outcome_from(item)
    assert isinstance(now, int) and isinstance(expiry, int) and isinstance(inc, int)
    assert isinstance(pterm, int) and isinstance(token, int)
    if participant_id == "*" and inc != 0:
        return T.Outcome(DynStatus.RECORD_REJECTED, detail="wildcard order incarnation must be 0")
    if participant_id != "*" and inc == 0:
        return T.Outcome(DynStatus.RECORD_REJECTED, detail="incarnation 0 is only valid when participant_id is *")
    try:
        partition = _partition(run_id)
        binding = _binding(binding, run_id)
    except DynError as exc:
        return _outcome_from(exc)
    order_suffix = S.rest("order", participant_id)
    pterm_suffix = S.rest("pterm", participant_id)
    if order_id is not None:
        try:
            _order_id(order_id)
        except DynError as exc:
            return _outcome_from(exc)
    # An explicit sequence is a replay key. Resolve it before deadline or policy checks (A0-16).
    if order_seq is not None:
        parsed = _uint(order_seq, "order_seq")
        if isinstance(parsed, DynError):
            return _outcome_from(parsed)
        if parsed < 1:
            return T.Outcome(DynStatus.REFUSED_PREDECESSOR, detail="order_seq starts at 1")
        seq = parsed
        chosen_id = order_id if order_id is not None else _order_id_for(participant_id, inc, seq, action, reason, expiry)
        q, phash = order_ids(binding, participant_id, inc, pterm, action, reason, expiry, token, seq, chosen_id, upgrade=upgrade)
        replay = _read_receipt(store, partition, q, phash)
        if replay is not None:
            return replay
    try:
        existing, _ = store.get(partition.key(order_suffix))
    except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
        return _outcome_from(_as_store_status(exc))
    if order_seq is None:
        if existing is None:
            seq = 1
        else:
            try:
                prev = ORDER.decode(existing.value)
            except DynError as exc:
                return _outcome_from(exc)
            if int(prev["order_seq"]) >= _UINT64 - 1:
                return T.Outcome(DynStatus.REFUSED_LIMIT, detail="order_seq overflow")
            seq = int(prev["order_seq"]) + 1
        chosen_id = order_id if order_id is not None else _order_id_for(participant_id, inc, seq, action, reason, expiry)
        q, phash = order_ids(binding, participant_id, inc, pterm, action, reason, expiry, token, seq, chosen_id, upgrade=upgrade)
        replay = _read_receipt(store, partition, q, phash)
        if replay is not None:
            return replay
    if expiry <= now:
        return T.Outcome(DynStatus.REFUSED_DEADLINE, detail="expiry_unix_ms must be greater than now_ms")
    bad_guard = _guard_precheck(guard, partition)
    if bad_guard is not None:
        return _outcome_from(bad_guard)
    guard_term = int(S.LEADER_RECORD.decode(guard.value)["term"])
    policy, failure = _load_policy_and_seq(store, partition, supported_versions=versions)
    if failure is not None:
        return failure
    assert policy is not None
    if token < int(policy["valid_from_tokens"]):
        return T.Outcome(DynStatus.REFUSED_POLICY, detail="effective token is below policy.valid_from_tokens")
    scope = f"order.{participant_id}"
    replay_suffix = S.rest("replay", "index", scope)

    def build(reads: T.Reads) -> T.Txn:
        if expiry <= now:
            raise T.Refuse(DynStatus.REFUSED_DEADLINE, "expiry_unix_ms must be greater than now_ms")
        fresh = _decode_or_none(S.POLICY_COPIES if 2 in versions else S.POLICY_COPY, reads.get("policy"))
        if fresh is None:
            raise T.Refuse(DynStatus.REFUSED_POLICY, "no committed policy")
        if token < int(fresh["valid_from_tokens"]):
            raise T.Refuse(DynStatus.REFUSED_POLICY, "effective token is below policy.valid_from_tokens")
        if run_object is not None:
            if (fresh["v"] != run_object["v"] or S.binding_of(run_object) != S.binding_of(binding)
                    or fresh["run_object_digest"] != ids.sha256(S.RUN_OBJECTS.encode(run_object))):
                raise T.Refuse(DynStatus.REFUSED_BINDING, "upgrade run/policy binding differs")
        if upgrade is not None:
            target = upgrade["target_digest"]
            packages = {p["digest"]: p["valid_from_token"] for p in fresh["packages"]}
            if target in fresh["packages_revoked"]:
                raise T.Refuse(DynStatus.PACKAGE_REVOKED, "upgrade package revoked")
            if target not in packages or upgrade["boundary_token"] < packages[target]:
                raise T.Refuse(DynStatus.REFUSED_PACKAGE, "upgrade package/boundary not published")
            if any(upgrade[k] != fresh[k] for k in ("protocol_version_min", "protocol_version_max")):
                raise T.Refuse(DynStatus.REFUSED_POLICY, "upgrade interval differs")
        term_row = reads.get(pterm_suffix)
        if term_row is None:
            raise T.Refuse(DynStatus.REFUSED_STATE, "participant term row is absent")
        term = PARTICIPANT_TERM.decode(term_row.value)
        if term["participant_id"] != participant_id:
            raise T.Refuse(DynStatus.RECORD_REJECTED, "participant term path mismatch")
        if term["status"] != "live":
            raise T.Refuse(DynStatus.REFUSED_STATE, "participant term is not live")
        if int(term["incarnation"]) != inc or int(term["participant_term"]) != pterm:
            raise T.Refuse(DynStatus.REFUSED_TERM, "target incarnation or participant_term mismatch")
        current = reads.get(order_suffix)
        if current is None:
            if seq != 1:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "create requires order_seq 1")
        else:
            cur = ORDER.decode(current.value)
            if cur["participant_id"] != participant_id:
                raise T.Refuse(DynStatus.RECORD_REJECTED, "order path mismatch")
            if int(cur["term"]) != int(cur["order_seq"]):
                raise T.Refuse(DynStatus.REFUSED_STATE, "stored order term != order_seq")
            if seq != int(cur["order_seq"]) + 1:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "order_seq must be the stored sequence + 1")
            if int(cur["term"]) >= _UINT64 - 1:
                raise T.Refuse(DynStatus.REFUSED_LIMIT, "order term overflow")
        row = {
            "v": 1, "order_id": chosen_id, "participant_id": participant_id, "incarnation": inc,
            "participant_term": pterm, "action": action, "order_seq": seq, "reason": reason,
            "term": seq, "expiry_unix_ms": expiry,
        }
        if run_object is not None and run_object['v'] == 2:
            row.update(v=2, **S.binding_of(binding))
            if upgrade is not None:
                row['upgrade'] = upgrade
        tx = T.Txn(partition)
        tx.lineage(binding)
        tx.policy(reads.get("policy"), supported_versions=versions)
        tx.leader(guard, service=SUPERVISOR)
        if upgrade is not None:
            tx.leader(rollout_guard, service="rollout")
        tx.row(pterm_suffix, term_row)
        if current is None:
            tx.absent(order_suffix)
        else:
            tx.row(order_suffix, current)
        tx.put(order_suffix, ORDER.encode(row))
        tx.charge_replay(scope, reads.get(replay_suffix), live_window=int(live_window),
                         source_lineage=binding["lineage_id"])
        tx.receipt(q, phash, "OK", binding)
        if source_guard is not None:
            source_guard.conjoin(tx,reads)
        return tx

    def classify(after: T.Reads) -> DynStatus | None:
        common = _classify_common(after, guard=guard, binding=binding,
                                  effective_token=token, guard_term=guard_term, supported_versions=versions)
        if common is not None:
            return common
        if upgrade is not None:
            leader = after.get(rollout_guard.suffix)
            if leader is None or (leader.value, leader.mod_revision, leader.lease) != (
                    rollout_guard.value, rollout_guard.leader_revision, rollout_guard.lease_id):
                return DynStatus.RETRY_NOT_LEADER
        if expiry <= now:
            return DynStatus.REFUSED_DEADLINE
        term_row = after.get(pterm_suffix)
        if term_row is None:
            return DynStatus.REFUSED_STATE
        term = _decode_or_none(PARTICIPANT_TERM, term_row)
        if term is None:
            return DynStatus.RECORD_REJECTED
        if term["status"] != "live":
            return DynStatus.REFUSED_STATE
        if int(term["incarnation"]) != inc or int(term["participant_term"]) != pterm:
            return DynStatus.REFUSED_TERM
        current = after.get(order_suffix)
        if current is None:
            if seq != 1:
                return DynStatus.REFUSED_PREDECESSOR
        else:
            cur = _decode_or_none(ORDER, current)
            if cur is None:
                return DynStatus.RECORD_REJECTED
            if seq != int(cur["order_seq"]) + 1:
                return DynStatus.REFUSED_PREDECESSOR
        return None

    return T.commit(
        store, partition, q=q, phash=phash,
        read_suffixes=[order_suffix, pterm_suffix, "policy", "lineage", replay_suffix, guard.suffix,
                       *([rollout_guard.suffix] if upgrade is not None else [])],
        build=build, classify=classify,
    )


def _named_array(elements: list, field: str) -> bytes:
    """Canonical ``iarray(field)`` bytes. An empty set is canonical ``[]``."""
    try:
        ordered = cbor.sorted_iarray(elements, (field,)) if elements else []
    except cbor.CanonicalError as exc:
        raise DynError(DynStatus[exc.status], str(exc)) from None
    return cbor.encode(ordered)


def _order_rows(store, run_id: str) -> tuple[S.Partition, list, int]:
    partition = _partition(run_id)
    rows, revision = _prefix(store, partition.key("order/"))
    return partition, rows, revision


def _decoded_children(partition: S.Partition, rows, head: str, schema: S.Schema, field: str) -> list:
    elements = []
    for row in rows:
        suffix = partition.suffix_of(row.key)
        parts = suffix.split("/")
        if len(parts) != 2 or parts[0] != head:
            raise DynError(DynStatus.RECORD_REJECTED, f"unexpected {head} key {suffix}")
        decoded = schema.decode(row.value)
        if decoded[field] != parts[1]:
            raise DynError(DynStatus.RECORD_REJECTED, f"{head} {field} does not match the path")
        if schema.encode(decoded) != row.value:
            raise DynError(DynStatus.RECORD_REJECTED, f"{head} row is not canonical")
        elements.append(decoded)
    return elements


def orders_snapshot(store, run_id: str) -> bytes:
    """Canonical iarray(participant_id) of every live Order. Empty encodes as ``[]``."""
    partition, rows, _revision = _order_rows(store, run_id)
    return _named_array(_decoded_children(partition, rows, "order", ORDER, "participant_id"), "participant_id")


def orders_cid(store, run_id: str) -> bytes:
    return ids.cid(orders_snapshot(store, run_id))


def controls_snapshot(store, run_id: str) -> bytes:
    """Canonical iarray(name) of every RuntimeControl at ``services/0/control/<name>``.

    Empty encodes as ``[]`` (genesis ``controls_cid``). Value blobs are not part of this array.
    """
    partition = _partition(run_id)
    rows, _revision = _prefix(store, partition.key("control/"))
    return _named_array(_decoded_children(partition, rows, "control", RUNTIME_CONTROL, "name"), "name")


def controls_cid(store, run_id: str) -> bytes:
    return ids.cid(controls_snapshot(store, run_id))


@dataclass(frozen=True)
class _Cited:
    suffix: str
    row: object
    decoded: dict


@dataclass(frozen=True)
class _Catalog:
    """One linearizable snapshot: control/ establishes the revision; every other row is read at it."""

    revision: int
    policy_row: object
    policy: dict
    run_state: object
    lineage: object
    replay_index: object
    controls: tuple
    orders: tuple
    controls_bytes: bytes
    orders_bytes: bytes

    @property
    def controls_cid(self) -> bytes:
        return ids.cid(self.controls_bytes)

    @property
    def orders_cid(self) -> bytes:
        return ids.cid(self.orders_bytes)


def _get_at(store, key: str, revision: int):
    try:
        return store.get(key, revision=revision)
    except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
        raise _as_store_status(exc) from None


def _catalog(store, partition: S.Partition, *, supported_versions=(1,)) -> _Catalog:
    """Policy, run-state, and every control/order row at one revision.

    [DECISION] etcd has no single-RPC multi-prefix read. The control prefix range
    takes the revision; order/, policy, run-state, lineage, and the policy replay
    index are then read at that revision. A row created after it is not in this
    catalog. Z of every name that was not listed is impossible, so the refresh
    compares R of each cited row only.
    """
    control_rows, revision = _prefix(store, partition.key("control/"))
    order_rows, _ = _prefix(store, partition.key("order/"), revision=revision)
    policy_row, _ = _get_at(store, partition.key("policy"), revision)
    run_state, _ = _get_at(store, partition.key("run-state"), revision)
    lineage, _ = _get_at(store, partition.key("lineage"), revision)
    replay_index, _ = _get_at(store, partition.key(S.rest("replay", "index", "policy")), revision)
    if policy_row is None:
        raise DynError(DynStatus.REFUSED_POLICY, "no committed policy")
    try:
        policy = (S.POLICY_COPIES if 2 in supported_versions else S.POLICY_COPY).decode(policy_row.value)
        if policy["v"] not in supported_versions:
            raise DynError(DynStatus.UNKNOWN_FIELD, "unsupported catalog policy version")
    except DynError:
        raise
    if run_state is not None:
        RUN_STATE.decode(run_state.value)
    controls = []
    for row in control_rows:
        suffix = partition.suffix_of(row.key)
        parts = suffix.split("/")
        if len(parts) != 2 or parts[0] != "control":
            raise DynError(DynStatus.RECORD_REJECTED, f"unexpected control key {suffix}")
        decoded = RUNTIME_CONTROL.decode(row.value)
        if decoded["name"] != parts[1] or RUNTIME_CONTROL.encode(decoded) != row.value:
            raise DynError(DynStatus.RECORD_REJECTED, "control row does not match its path")
        controls.append(_Cited(suffix, row, decoded))
    orders = []
    for row in order_rows:
        suffix = partition.suffix_of(row.key)
        parts = suffix.split("/")
        if len(parts) != 2 or parts[0] != "order":
            raise DynError(DynStatus.RECORD_REJECTED, f"unexpected order key {suffix}")
        decoded = ORDER.decode(row.value)
        if decoded["participant_id"] != parts[1] or ORDER.encode(decoded) != row.value:
            raise DynError(DynStatus.RECORD_REJECTED, "order row does not match its path")
        orders.append(_Cited(suffix, row, decoded))
    controls_bytes = _named_array([item.decoded for item in controls], "name")
    orders_bytes = _named_array([item.decoded for item in orders], "participant_id")
    return _Catalog(
        revision, policy_row, policy, run_state, lineage, replay_index,
        tuple(controls), tuple(orders), controls_bytes, orders_bytes,
    )


def _catalog_matches_policy(catalog: _Catalog) -> bool:
    return (
        catalog.orders_cid == catalog.policy["orders_cid"]
        and catalog.controls_cid == catalog.policy["controls_cid"]
    )


def _publication_current(store, run_id: str) -> bool:
    """True when PolicyCopy.orders_cid and controls_cid equal the current rows.

    One catalog snapshot. A DynError from a bad or unreadable row propagates.
    """
    return _catalog_matches_policy(_catalog(store, _partition(run_id)))


def _refresh_hash(binding: dict, policy_seq: int, term: int, orders: bytes, controls: bytes,
                  source_revision: int, run_status: str) -> bytes:
    return T.payload_hash({
        "binding": S.binding_of(binding),
        "controls_cid": bytes(controls),
        "orders_cid": bytes(orders),
        "policy_seq": int(policy_seq),
        "run_status": run_status,
        "source_revision": int(source_revision),
        "term": int(term),
    })


def refresh_policy(store, run_id, guard, binding, *, run_status: str | None = None,
                   live_window: int = 256, supported_versions=(1,), signer=None) -> T.Outcome:
    """T-46 non-release policy refresh. Supervisor leader only. Does not enter TRAINING.

    One snapshot supplies ``orders_cid`` and ``controls_cid``. The new PolicyCopy is the
    previous row with those CIDs, ``policy_seq+1``, ``term+1``, and ``source_revision``
    equal to that snapshot's revision. The conjunction is E(supervisor), L, Q (R(policy)),
    R(run-state) (Z when genesis has not written it), and R of every control and order
    row the snapshot cited. Receipt ``q`` is ``("policy-refresh", policy_seq+1)``.

    [DECISION] A control or order row created after the snapshot is not cited. The
    committed CID matches the rows at ``source_revision``; the next refresh picks the
    new row up. Re-deriving inside the commit from the cited row bytes refuses the
    write when those bytes are not the snapshot's. RunState is compared and not
    rewritten: T-46.G's barrier write is S2. ``run_status`` other than the committed
    value is REFUSED_STATE and is not a refresh. Both CIDs unchanged is NOOP (no write).
    Replay is one slot on scope ``policy`` so T-63 ``replay.archive`` can retire it.
    """
    try:
        partition = _partition(run_id)
        binding = _binding(binding, run_id)
        supported_versions = S.supported_versions(supported_versions)
    except DynError as exc:
        return _outcome_from(exc)
    if run_status is not None and run_status not in S.RUN_STATUSES:
        return T.Outcome(DynStatus.RECORD_REJECTED, detail="run_status is not a policy status")
    if isinstance(live_window, bool) or not isinstance(live_window, int) or live_window < 1:
        return T.Outcome(DynStatus.RECORD_REJECTED, detail="live_window must be a positive int")
    scope = "policy"
    replay_suffix = S.rest("replay", "index", scope)
    last = T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail="policy refresh did not commit")
    for _ in range(8):
        try:
            catalog = _catalog(store, partition, supported_versions=supported_versions)
        except DynError as exc:
            return _outcome_from(exc)
        policy = catalog.policy
        if run_status is not None and run_status != policy["run_status"]:
            return T.Outcome(
                DynStatus.REFUSED_STATE, catalog.revision,
                detail="T-46 refresh does not change run_status; genesis release is T-46.G",
            )
        if int(policy["policy_seq"]) >= _UINT64 - 1 or int(policy["term"]) >= _UINT64 - 1:
            return T.Outcome(DynStatus.REFUSED_LIMIT, catalog.revision, detail="policy_seq or term overflow")
        new_seq = int(policy["policy_seq"]) + 1
        new_term = int(policy["term"]) + 1
        q = T.q_key("policy-refresh", new_seq)
        phash = _refresh_hash(
            binding, new_seq, new_term, catalog.orders_cid, catalog.controls_cid,
            catalog.revision, policy["run_status"],
        )
        replay = _read_receipt(store, partition, q, phash)
        if replay is not None:
            if replay.status == DynStatus.PAYLOAD_FORK:
                last = replay
                continue
            return replay
        if catalog.orders_cid == policy["orders_cid"] and catalog.controls_cid == policy["controls_cid"]:
            return T.Outcome(
                DynStatus.OK, catalog.revision, "NOOP",
                detail="orders_cid and controls_cid unchanged",
            )
        if policy["run_status"] == "CLOSED":
            return T.Outcome(DynStatus.REFUSED_POLICY, catalog.revision, detail="run is CLOSED")
        bad_guard = _guard_precheck(guard, partition)
        if bad_guard is not None:
            return _outcome_from(bad_guard, catalog.revision)
        if catalog.lineage is None or catalog.lineage.value != S.LINEAGE_BINDING.encode(binding):
            return T.Outcome(DynStatus.REFUSED_BINDING, catalog.revision, detail="lineage does not match the binding")
        guard_term = int(S.LEADER_RECORD.decode(guard.value)["term"])
        new_policy = dict(policy)
        new_policy["policy_seq"] = new_seq
        new_policy["term"] = new_term
        new_policy["orders_cid"] = catalog.orders_cid
        new_policy["controls_cid"] = catalog.controls_cid
        new_policy["source_revision"] = int(catalog.revision)
        if new_policy["run_status"] != policy["run_status"]:
            return T.Outcome(DynStatus.REFUSED_STATE, catalog.revision, detail="run_status would change")
        try:
            encoded = (S.POLICY_COPIES if 2 in supported_versions else S.POLICY_COPY).encode(new_policy)
        except DynError as exc:
            return _outcome_from(exc, catalog.revision)
        cited = (*catalog.controls, *catalog.orders)
        read_suffixes = [
            "policy", "lineage", "run-state", replay_suffix, guard.suffix,
            *[item.suffix for item in cited],
        ]

        def build(reads: T.Reads, catalog=catalog, encoded=encoded, cited=cited,
                  new_policy=new_policy, policy=policy, q=q, phash=phash) -> T.Txn:
            # Re-derive from the cited rows. A byte that is not the snapshot's is not what we write;
            # R of the snapshot row makes the conjunction fail and the caller re-enumerates.
            control_rows = [item.decoded for item in catalog.controls]
            order_rows = [item.decoded for item in catalog.orders]
            fresh_controls = _named_array(control_rows, "name")
            fresh_orders = _named_array(order_rows, "participant_id")
            if ids.cid(fresh_controls) != catalog.controls_cid or ids.cid(fresh_orders) != catalog.orders_cid:
                raise T.Refuse(DynStatus.REFUSED_DIGEST, "re-derived cid does not match the read")
            if new_policy["run_status"] != policy["run_status"]:
                raise T.Refuse(DynStatus.REFUSED_STATE, "run_status would change")
            tx = T.Txn(partition)
            tx.lineage(binding)
            tx.policy(catalog.policy_row, supported_versions=supported_versions)
            tx.leader(guard, service=SUPERVISOR)
            tx.row("run-state", catalog.run_state)
            for item in cited:
                # R is the snapshot row. A later rewrite fails this compare; a row created
                # after the snapshot is not in `cited` and stays out of the CID.
                tx.row(item.suffix, item.row)
            tx.put("policy", encoded)
            if new_policy['v'] == 2 and signer is not None:
                from mesh.control.policy_decision import put_decision
                put_decision(tx,catalog.policy_row.value,encoded,q=q,phash=phash,
                    signer=signer,binding=binding)
            tx.charge_replay(
                scope, catalog.replay_index, live_window=int(live_window),
                source_lineage=binding["lineage_id"],
            )
            tx.receipt(q, phash, "OK", binding)
            return tx

        def classify(after: T.Reads, policy=policy, guard=guard, guard_term=guard_term) -> DynStatus | None:
            leader = after.get(guard.suffix)
            if leader is None:
                return DynStatus.RETRY_NOT_LEADER
            record = _decode_or_none(S.LEADER_RECORD, leader)
            if record is None or record["service"] != SUPERVISOR:
                return DynStatus.REFUSED_ROLE
            if int(record["term"]) != guard_term:
                return DynStatus.REFUSED_TERM
            if leader.value != guard.value or leader.lease != guard.lease_id or leader.mod_revision != guard.leader_revision:
                return DynStatus.RETRY_NOT_LEADER
            current = _decode_or_none(S.POLICY_COPIES if 2 in supported_versions else S.POLICY_COPY, after.get("policy"))
            if current is not None and current["run_status"] != policy["run_status"]:
                return DynStatus.REFUSED_STATE
            if current is not None and current["run_status"] == "CLOSED":
                return DynStatus.REFUSED_POLICY
            return None

        try:
            outcome = T.commit(
                store, partition, q=q, phash=phash, read_suffixes=read_suffixes,
                build=build, classify=classify, attempts=1,
            )
        except T.LimitExceeded as exc:
            # [DECISION] A cited set that does not fit the sealed op budget is
            # REFUSED_LIMIT. The refresh does not write a partial CID.
            return T.Outcome(exc.status, detail=str(exc))
        if outcome.status == DynStatus.PAYLOAD_FORK or (
            outcome.status == DynStatus.RETRY_UNAVAILABLE and str(outcome.detail).startswith("contention")
        ):
            last = outcome
            continue
        if outcome.ok:
            return T.Outcome(
                outcome.status, outcome.revision, outcome.result, outcome.receipt,
                detail=(
                    f"policy_seq={new_seq} source_revision={catalog.revision} "
                    f"orders_cid={catalog.orders_cid.hex()} controls_cid={catalog.controls_cid.hex()}"
                ),
            )
        return outcome
    return last


def refresh_if_stale(store, run_id, guard, binding, *, run_status: str | None = None,
                     live_window: int = 256) -> T.Outcome:
    """Supervisor tick (C-RC2-13). Compare PolicyCopy CIDs; run T-46 when they differ.

    The relay runtime's supervisor loop calls this every tick while it holds
    E(supervisor). A match is NOOP and writes nothing, so a current policy is
    left alone. A difference delegates to ``refresh_policy``. A crashed CLI
    cannot leave a committed control or order unpublished: the next tick
    publishes it.

    [DECISION] The compare uses one catalog snapshot. ``refresh_policy`` reads
    again. A row created between those reads is published on the next tick.
    """
    try:
        partition = _partition(run_id)
        binding = _binding(binding, run_id)
        catalog = _catalog(store, partition)
    except DynError as exc:
        return _outcome_from(exc)
    if _catalog_matches_policy(catalog):
        return T.Outcome(
            DynStatus.OK, catalog.revision, "NOOP",
            detail="orders_cid and controls_cid unchanged",
        )
    return refresh_policy(
        store, run_id, guard, binding, run_status=run_status, live_window=live_window,
    )


def read_control(store, run_id: str, name: str) -> tuple[dict, dict] | None:
    """The committed RuntimeControl and its values map, or None when the name is absent."""
    _control_name(name)
    partition = _partition(run_id)
    row, revision = _one(store, partition.key(S.rest("control", name)))
    if row is None:
        return None
    decoded = RUNTIME_CONTROL.decode(row.value)
    if decoded["name"] != name:
        raise DynError(DynStatus.RECORD_REJECTED, "control name does not match the path")
    blob, _ = _one(store, partition.key(S.rest("control-blob", decoded["values_cid"].hex())), revision=revision)
    if blob is None or ids.cid(blob.value) != decoded["values_cid"]:
        raise DynError(DynStatus.REFUSED_DIGEST, "control values blob does not match values_cid")
    try:
        values = cbor.decode(blob.value)
    except cbor.CanonicalError as exc:
        raise DynError(DynStatus[exc.status], str(exc)) from None
    if not isinstance(values, dict):
        raise DynError(DynStatus.RECORD_REJECTED, "control values are not a map")
    return decoded, values


def _child(partition: S.Partition, row, head: str) -> tuple[str, bytes]:
    suffix = partition.suffix_of(row.key)
    parts = suffix.split("/")
    if len(parts) != 2 or parts[0] != head:
        raise DynError(DynStatus.RECORD_REJECTED, f"unexpected {head} key {suffix}")
    return parts[1], row.value


def encode_accepted_view(run_id: str, participant_id: str, controls: list, *,
                         order: bytes | None = None, wildcard_order: bytes | None = None) -> bytes:
    """Canonical bytes of one controls view.

    [DECISION] Rank 0 broadcasts this encoding of the components it has accepted.
    The last incoming view is not the broadcast when that view is only partly newer.
    """
    _participant_id(participant_id)
    _partition(run_id)
    body: dict = {
        "v": 1, "run_id": run_id, "participant_id": participant_id,
        "controls": cbor.sorted_iarray(list(controls), ("name",)) if controls else [],
    }
    if order is not None:
        body["order"] = bytes(order)
    if wildcard_order is not None:
        body["wildcard_order"] = bytes(wildcard_order)
    return CONTROLS_VIEW.encode(body)


def control_view_element(row_bytes: bytes, values_bytes: bytes) -> dict:
    """One controls-view element. The row bytes and the values bytes are the stored canonical forms."""
    decoded = RUNTIME_CONTROL.decode(row_bytes)
    if ids.cid(values_bytes) != decoded["values_cid"] or RUNTIME_CONTROL.encode(decoded) != bytes(row_bytes):
        raise DynError(DynStatus.REFUSED_DIGEST, "control view element does not match its row")
    return {
        "v": 1, "name": decoded["name"], "term": int(decoded["term"]), "control_seq": int(decoded["control_seq"]),
        "effective_tokens": int(decoded["effective_tokens"]), "document_cid": decoded["document_cid"],
        "values_cid": decoded["values_cid"], "row": bytes(row_bytes), "values": bytes(values_bytes),
    }


def controls_view(store, run_id: str, participant_id: str) -> bytes:
    """Canonical bytes a session handler embeds. No gRPC registration lives here.

    [DECISION] One prefix read, then every blob and order get at that revision.
    The view carries every committed RuntimeControl plus this participant's Order
    and the ``*`` order when that row exists. Unknown order actions are included.
    """
    _participant_id(participant_id)
    partition = _partition(run_id)
    control_rows, revision = _prefix(store, partition.key("control/"))
    order_rows, _ = _prefix(store, partition.key("order/"), revision=revision)
    elements = []
    for row in control_rows:
        name, raw = _child(partition, row, "control")
        decoded = RUNTIME_CONTROL.decode(raw)
        if decoded["name"] != name or RUNTIME_CONTROL.encode(decoded) != raw:
            raise DynError(DynStatus.RECORD_REJECTED, "control row does not match its path")
        blob, _ = _one(store, partition.key(S.rest("control-blob", decoded["values_cid"].hex())), revision=revision)
        if blob is None or ids.cid(blob.value) != decoded["values_cid"]:
            raise DynError(DynStatus.REFUSED_DIGEST, f"control {name} values blob does not match values_cid")
        elements.append({
            "v": 1, "name": name, "term": int(decoded["term"]), "control_seq": int(decoded["control_seq"]),
            "effective_tokens": int(decoded["effective_tokens"]), "document_cid": decoded["document_cid"],
            "values_cid": decoded["values_cid"], "row": raw, "values": blob.value,
        })
    orders: dict[str, bytes] = {}
    for row in order_rows:
        pid, raw = _child(partition, row, "order")
        decoded = ORDER.decode(raw)
        if decoded["participant_id"] != pid or ORDER.encode(decoded) != raw:
            raise DynError(DynStatus.RECORD_REJECTED, "order row does not match its path")
        orders[pid] = raw
    specific = orders.get(participant_id) if participant_id != "*" else None
    wildcard = orders.get("*")
    return encode_accepted_view(run_id, participant_id, elements, order=specific, wildcard_order=wildcard)


def _parsed_order(raw: bytes, *, expect: str | None) -> dict:
    try:
        decoded = ORDER.decode(raw)
    except DynError:
        raise
    if ORDER.encode(decoded) != raw:
        raise DynError(DynStatus.RECORD_REJECTED, "order bytes are not canonical")
    if expect is not None and decoded["participant_id"] != expect:
        raise DynError(DynStatus.RECORD_REJECTED, "order participant_id does not match the view")
    return decoded


def parse_controls_view(data: bytes) -> ParsedView:
    """Validate a controls view. Unknown order actions stay in the decoded order."""
    try:
        body = CONTROLS_VIEW.decode(data)
    except DynError:
        raise
    except cbor.CanonicalError as exc:
        raise DynError(DynStatus[exc.status], str(exc)) from None
    controls = []
    for element in body["controls"]:
        raw = element["row"]
        values_bytes = element["values"]
        try:
            row = RUNTIME_CONTROL.decode(raw)
        except DynError:
            raise
        if RUNTIME_CONTROL.encode(row) != raw:
            raise DynError(DynStatus.RECORD_REJECTED, "control row bytes are not canonical")
        for field in ("name", "term", "control_seq", "effective_tokens", "document_cid", "values_cid"):
            if element[field] != row[field]:
                raise DynError(DynStatus.RECORD_REJECTED, f"control view field {field} does not match the row")
        if ids.cid(values_bytes) != row["values_cid"]:
            raise DynError(DynStatus.REFUSED_DIGEST, "control values bytes do not match values_cid")
        try:
            values = cbor.decode(values_bytes)
        except cbor.CanonicalError as exc:
            raise DynError(DynStatus[exc.status], str(exc)) from None
        if not isinstance(values, dict):
            raise DynError(DynStatus.RECORD_REJECTED, "control values are not a map")
        controls.append(ParsedControl(
            name=row["name"], term=int(row["term"]), control_seq=int(row["control_seq"]),
            effective_tokens=int(row["effective_tokens"]), document_cid=bytes(row["document_cid"]),
            values_cid=bytes(row["values_cid"]), row=row, values=values, row_bytes=bytes(raw),
            values_bytes=bytes(values_bytes),
        ))
    order = _parsed_order(body["order"], expect=body["participant_id"]) if "order" in body else None
    wildcard = _parsed_order(body["wildcard_order"], expect="*") if "wildcard_order" in body else None
    return ParsedView(body["run_id"], body["participant_id"], tuple(controls), order, wildcard)


def _blobs_by_cid(value_blobs) -> dict:
    """Map ``values_cid`` to the canonical control-map bytes. A list is indexed by each blob's CID."""
    if isinstance(value_blobs, dict):
        out = {}
        for key, val in value_blobs.items():
            if isinstance(key, bytearray):
                key = bytes(key)
            if not isinstance(key, bytes) or not isinstance(val, (bytes, bytearray)):
                raise DynError(DynStatus.RECORD_REJECTED, "value blobs must map cid bytes to bytes")
            raw = bytes(val)
            if ids.cid(raw) != key:
                raise DynError(DynStatus.RECORD_REJECTED, "value blob does not match its cid")
            out[key] = raw
        return out
    if isinstance(value_blobs, (list, tuple)):
        out = {}
        for val in value_blobs:
            if not isinstance(val, (bytes, bytearray)):
                raise DynError(DynStatus.RECORD_REJECTED, "value blob must be bytes")
            raw = bytes(val)
            out[ids.cid(raw)] = raw
        return out
    raise DynError(DynStatus.RECORD_REJECTED, "value blobs must be a map or a list of bytes")


def trainer_view_controls(policy_bytes: bytes, control_rows, value_blobs) -> tuple[list, list]:
    """Pure TrainerView ``controls`` and ``control_values`` for one policy (C-RC2-13).

    ``control_rows`` are the canonical RuntimeControl bytes at ``services/0/control/<name>``.
    ``value_blobs`` is a map of ``values_cid`` to the canonical control map, or a list of those
    maps. The returned controls are that set in ``iarray(name)`` order. ``cid(canonical(controls))``
    equals ``policy.controls_cid``, and each value's CID equals the matching row's ``values_cid``.
    Any other set is RECORD_REJECTED. Schema and canonical-encoding failures are
    RECORD_REJECTED too, the same normalization ``verify_view_controls`` applies.
    The relay signs these two arrays into a TrainerView; this function does not
    sign and does not read etcd.
    """
    try:
        return _trainer_view_controls(policy_bytes, control_rows, value_blobs)
    except DynError as exc:
        if exc.status == DynStatus.RECORD_REJECTED:
            raise
        raise DynError(DynStatus.RECORD_REJECTED, str(exc)) from None


def _trainer_view_controls(policy_bytes: bytes, control_rows, value_blobs) -> tuple[list, list]:
    if not isinstance(policy_bytes, (bytes, bytearray)):
        raise DynError(DynStatus.RECORD_REJECTED, "policy bytes are required")
    try:
        policy = S.POLICY_COPIES.decode(bytes(policy_bytes))
    except DynError:
        raise
    except cbor.CanonicalError as exc:
        raise DynError(DynStatus[exc.status], str(exc)) from None
    decoded = []
    for raw in control_rows:
        if not isinstance(raw, (bytes, bytearray)):
            raise DynError(DynStatus.RECORD_REJECTED, "control row must be bytes")
        row = RUNTIME_CONTROL.decode(bytes(raw))
        if RUNTIME_CONTROL.encode(row) != bytes(raw):
            raise DynError(DynStatus.RECORD_REJECTED, "control row is not canonical")
        decoded.append(row)
    try:
        ordered = cbor.sorted_iarray(decoded, ("name",)) if decoded else []
    except cbor.CanonicalError as exc:
        raise DynError(DynStatus[exc.status], str(exc)) from None
    if ids.cid(cbor.encode(ordered)) != policy["controls_cid"]:
        raise DynError(DynStatus.RECORD_REJECTED, "controls do not hash to policy.controls_cid")
    blobs = _blobs_by_cid(value_blobs)
    values: list[bytes] = []
    for row in ordered:
        blob = blobs.get(row["values_cid"])
        if blob is None or ids.cid(blob) != row["values_cid"]:
            raise DynError(DynStatus.RECORD_REJECTED, f"control {row['name']} value does not match values_cid")
        try:
            values_map = cbor.decode(blob)
        except cbor.CanonicalError as exc:
            raise DynError(DynStatus.RECORD_REJECTED, str(exc)) from None
        if not isinstance(values_map, dict):
            raise DynError(DynStatus.RECORD_REJECTED, f"control {row['name']} values are not a map")
        values.append(blob)
    return ordered, values


def open_trainer_view(data: object) -> dict | None:
    """TrainerView body when ``data`` carries policy, controls, and control_values.

    A signed envelope is unwrapped without checking the signature. The session that
    accepted the relay already verified it. Anything else returns None so a controls
    view stays on its own parser.
    """
    if isinstance(data, (bytes, bytearray)):
        try:
            decoded = cbor.decode(bytes(data))
        except cbor.CanonicalError:
            return None
    elif isinstance(data, dict):
        decoded = data
    else:
        return None
    if not isinstance(decoded, dict):
        return None
    if isinstance(decoded.get("body"), (bytes, bytearray)) and "sig" in decoded:
        try:
            decoded = cbor.decode(bytes(decoded["body"]))
        except cbor.CanonicalError:
            return None
        if not isinstance(decoded, dict):
            return None
    if "policy" in decoded and "controls" in decoded and "control_values" in decoded:
        return decoded
    return None


def verify_view_controls(view_body) -> dict:
    """Rank 0 check (C-RC2-13). Returns ``name -> values map``.

    ``cid(canonical(controls))`` must equal ``policy.controls_cid``, and each
    ``control_values`` blob's CID must equal that row's ``values_cid``, in the
    same order. Every failure is RECORD_REJECTED.
    """
    try:
        return _verify_view_controls(view_body)
    except DynError as exc:
        if exc.status == DynStatus.RECORD_REJECTED:
            raise
        raise DynError(DynStatus.RECORD_REJECTED, str(exc)) from None


def _verify_view_controls(view_body) -> dict:
    body = open_trainer_view(view_body)
    if body is None:
        raise DynError(DynStatus.RECORD_REJECTED, "trainer view has no controls")
    policy = body["policy"]
    if isinstance(policy, (bytes, bytearray)):
        policy = S.POLICY_COPIES.decode(bytes(policy))
    else:
        try:
            policy = S.POLICY_COPIES.validate(policy)
        except DynError:
            raise
    controls = body["controls"]
    control_values = body["control_values"]
    if not isinstance(controls, list) or not isinstance(control_values, list):
        raise DynError(DynStatus.RECORD_REJECTED, "controls and control_values must be arrays")
    if len(controls) != len(control_values):
        raise DynError(DynStatus.RECORD_REJECTED, "control_values length does not match controls")
    if controls:
        try:
            cbor.check_iarray(controls, ("name",))
        except cbor.CanonicalError as exc:
            raise DynError(DynStatus.RECORD_REJECTED, str(exc)) from None
    encoded_rows = []
    for element in controls:
        if not isinstance(element, dict):
            raise DynError(DynStatus.RECORD_REJECTED, "control element is not a map")
        try:
            row = RUNTIME_CONTROL.validate(element)
        except DynError as exc:
            raise DynError(DynStatus.RECORD_REJECTED, str(exc)) from None
        encoded_rows.append(row)
    if ids.cid(cbor.encode(encoded_rows)) != policy["controls_cid"]:
        raise DynError(DynStatus.RECORD_REJECTED, "controls do not hash to policy.controls_cid")
    out: dict = {}
    for row, raw in zip(encoded_rows, control_values):
        if not isinstance(raw, (bytes, bytearray)):
            raise DynError(DynStatus.RECORD_REJECTED, "control value is not bytes")
        blob = bytes(raw)
        if ids.cid(blob) != row["values_cid"]:
            raise DynError(DynStatus.RECORD_REJECTED, f"control {row['name']} value does not match values_cid")
        try:
            values = cbor.decode(blob)
        except cbor.CanonicalError as exc:
            raise DynError(DynStatus.RECORD_REJECTED, str(exc)) from None
        if not isinstance(values, dict):
            raise DynError(DynStatus.RECORD_REJECTED, "control values are not a map")
        if row["name"] in out:
            raise DynError(DynStatus.RECORD_REJECTED, "duplicate control name")
        out[row["name"]] = values
    return out


def parsed_view_from_trainer(view_body) -> ParsedView:
    """The controls view rank 0 installs from a TrainerView body. Orders are the subject's."""
    body = open_trainer_view(view_body)
    if body is None:
        raise DynError(DynStatus.RECORD_REJECTED, "not a trainer view")
    values_by_name = verify_view_controls(body)
    if "run_id" not in body or "participant_id" not in body or "orders" not in body:
        raise DynError(DynStatus.RECORD_REJECTED, "trainer view is missing run_id, participant_id, or orders")
    try:
        _participant_id(body["participant_id"])
        partition_run = body["run_id"]
        _partition(partition_run)
    except DynError:
        raise
    except (TypeError, ValueError) as exc:
        raise DynError(DynStatus.RECORD_REJECTED, "trainer view run_id or participant_id") from exc
    if not isinstance(body["orders"], list):
        raise DynError(DynStatus.RECORD_REJECTED, "trainer view orders must be an array")
    controls = []
    for element, raw in zip(body["controls"], body["control_values"]):
        row = RUNTIME_CONTROL.validate(element)
        row_bytes = RUNTIME_CONTROL.encode(row)
        values_bytes = bytes(raw)
        controls.append(ParsedControl(
            name=row["name"], term=int(row["term"]), control_seq=int(row["control_seq"]),
            effective_tokens=int(row["effective_tokens"]), document_cid=bytes(row["document_cid"]),
            values_cid=bytes(row["values_cid"]), row=row, values=values_by_name[row["name"]],
            row_bytes=row_bytes, values_bytes=values_bytes,
        ))
    specific = None
    wildcard = None
    subject = body["participant_id"]
    for item in body["orders"]:
        if not isinstance(item, dict):
            raise DynError(DynStatus.RECORD_REJECTED, "order is not a map")
        try:
            order = ORDER.validate(item)
        except DynError as exc:
            raise DynError(DynStatus.RECORD_REJECTED, str(exc)) from None
        pid = order["participant_id"]
        if pid == "*":
            if wildcard is not None:
                raise DynError(DynStatus.RECORD_REJECTED, "trainer view has two wildcard orders")
            wildcard = order
        elif pid == subject:
            if specific is not None:
                raise DynError(DynStatus.RECORD_REJECTED, "trainer view has two orders for the subject")
            specific = order
        else:
            raise DynError(DynStatus.RECORD_REJECTED, "trainer view order is for another participant")
    return ParsedView(partition_run, subject, tuple(controls), specific, wildcard)
