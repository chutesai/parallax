"""Q placement transitions. E(placement) on placement/0.

One shard move covers mailbox, trunk-home, tile, and blob (T-33..T-37, T-39).
T-38 and T-61 are each one ``txn.py`` conjunction: relay-copy on this partition
(active, or gone with gone_reason death), the failure or loss proof, move
supersession, the degraded or quarantine row, and the alarm. Join/leave calls R0. Voter
replacement calls A's QuorumWorkflow and does not edit it.

``prepare`` writes replica bytes and local blobs inside the builder, before
the etcd CAS. ``_effect`` uses ``attempts=1``, so a guarded-row race returns
RETRY_UNAVAILABLE instead of rebuilding those bytes. The caller submits the
same request again.

``obligations`` scans four placement prefixes with ``range_prefix``. That is
not a bounded N-37 scan; the deadline is named in the work summary.

Schemas that A has not folded into the records closure live here and match
B3.6.3, B3.6.4, B3.7, and B3.10.9. A missing contract field is not invented
under another name. N-14's 900 s / 60 s deadlines are not RunObject keys
(``TIMING_KEYS`` is closed; Q-A-2). Q cannot read keys A has not added.

F's T-26 compares ``move/<frag>`` absent and does not decode a terminal gate.
This service never writes ``move/<frag>``. Moves are ``move/<move_id>`` plus
``current-move/<kind>/<object_id>``. ``serving_gate`` is computed here and is
not compared inside F's transaction (Q-F-1, Q-F-2).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from mesh.control import projection as P
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.relay_sessions import no_obligation_proof, probe_accepts
from mesh.discovery import records as discovery
from mesh.runtime.backbone.dyn_handlers import trunk as trunk_api
from mesh.runtime.backbone.dyn_handlers.publication import MAIL_ROW, STREAM_CATALOG
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

# [DECISION] N-14 is not in TIMING_KEYS or LIMIT_KEYS. These constants are the
# contract's copy and final-cut bounds until A adds copy_deadline_ms and
# cut_deadline_ms. N-33/N-35/N-37/N-32 read the sealed RunObject limits.
COPY_DEADLINE_MS = 900_000
CUT_DEADLINE_MS = 60_000

KINDS = ("mailbox", "trunk-home", "tile", "blob")
TERMINAL = ("DONE", "ABORTED")
CUT_STAGES = ("CUT", "READY", "ACTIVATED", "DONE")
READY_STAGES = ("READY", "ACTIVATED", "DONE")

# [DECISION] Attested move bytes are snapshot || delta. bytes_cid is the CID of
# that concatenation and readback_digest is its SHA-256. snapshot_digest and
# delta_digest stay the separate A4-14 digests. B has not named this preimage.
# [DECISION] ReceiptSet.state_digest for cut, catchup, and activate is
# SHA-256 of the canonical cut-vector bytes.


def _sha(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def failure_proof_digest(incident_id: str, peer: bytes, kind: str, object_id: str, epoch: int) -> bytes:
    """Canonical preimage of FAILURE_PROOF.decision_digest. Q-R0-4."""
    return _sha(cbor.encode({
        "epoch": int(epoch),
        "incident_id": incident_id,
        "object_id": object_id,
        "object_kind": kind,
        "peer_id": bytes(peer),
        "reason": "death",
    }))


def loss_proof_digest(incident_id: str, kind: str, object_id: str, epoch: int, missing) -> bytes:
    """Canonical preimage of LOSS_PROOF.decision_digest. Q-R0-4."""
    return _sha(cbor.encode({
        "epoch": int(epoch),
        "incident_id": incident_id,
        "missing": cbor.sorted_set([bytes(peer) for peer in missing]),
        "object_id": object_id,
        "object_kind": kind,
        "reason": "double-loss",
    }))


def _cut_entry(value) -> None:
    if not isinstance(value, dict) or set(value) != {"stream_id", "seq"}:
        raise DynError(D.RECORD_REJECTED, "cut entry keys")
    if not isinstance(value["stream_id"], str) or not value["stream_id"]:
        raise DynError(D.RECORD_REJECTED, "cut stream_id")
    seq = value["seq"]
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise DynError(D.RECORD_REJECTED, "cut seq")


_CUT_ENTRY = S.Field("cut_entry", S.MAP, check=_cut_entry)


def _move_valid(m: dict) -> None:
    if m["new_epoch"] != m["old_epoch"] + 1 or m["attempt"] < 1:
        raise DynError(D.RECORD_REJECTED, "move epoch or attempt")
    cut_keys = ("cut_vector", "cut_vector_cid", "cut_vector_digest")
    if m["stage"] in CUT_STAGES and any(k not in m for k in cut_keys):
        raise DynError(D.MISSING_FIELD, "cut vector required")
    if any(k in m for k in cut_keys) and any(k not in m for k in cut_keys):
        raise DynError(D.MISSING_FIELD, "partial cut vector")
    if "cut_vector" in m:
        raw = cbor.encode(m["cut_vector"])
        if ids.cid(raw) != m["cut_vector_cid"] or _sha(raw) != m["cut_vector_digest"]:
            raise DynError(D.RECORD_REJECTED, "cut vector binding")
    rec = ("receipt_set_cid", "receipt_set_digest", "receipt_set_count")
    if m["stage"] in READY_STAGES and any(k not in m for k in rec):
        raise DynError(D.MISSING_FIELD, "receipt set required")
    if any(k in m for k in rec) and any(k not in m for k in rec):
        raise DynError(D.MISSING_FIELD, "partial receipt set")


MOVE = S.Schema(
    "shard-move",
    (
        S.F("v", S.UINT),
        S.F("move_id", S.HEX32),
        S.F("kind", S.TSTR, choices=KINDS),
        S.F("object_id", S.TSTR),
        S.F("attempt", S.UINT),
        S.F("stage", S.TSTR, choices=("COPYING", "CUT", "READY", "ACTIVATED", "DONE", "ABORTED")),
        S.F("old_epoch", S.UINT),
        S.F("new_epoch", S.UINT),
        S.F("source_set", S.ARRAY, elem=S.PEER_ID, order="set"),
        S.F("target_set", S.ARRAY, elem=S.PEER_ID, order="set"),
        S.F("cut_vector", S.ARRAY, required=False, elem=_CUT_ENTRY, iarray=("stream_id",)),
        S.F("cut_vector_cid", S.CID, required=False),
        S.F("cut_vector_digest", S.DIGEST, required=False),
        S.F("snapshot_cid", S.CID),
        S.F("delta_digest", S.DIGEST),
        S.F("cursor_digest", S.DIGEST),
        S.F("dedup_digest", S.DIGEST),
        S.F("catalog_digest", S.DIGEST),
        S.F("receipt_set_cid", S.CID, required=False),
        S.F("receipt_set_digest", S.DIGEST, required=False),
        S.F("receipt_set_count", S.UINT, required=False),
        S.F("deadline_unix_ms", S.UNIX_MS),
        S.F("gate_generation", S.UINT),
        S.F("root_catalog_generation", S.UINT),
        S.F("single_copy", S.BOOL),
        S.F("term", S.UINT),
    ),
    validator=_move_valid,
)

CURRENT = S.Schema(
    "current-move",
    (
        S.F("v", S.UINT),
        S.F("term", S.UINT),
        S.F("kind", S.TSTR, choices=KINDS),
        S.F("object_id", S.TSTR),
        S.F("move_id", S.HEX32),
    ),
)

CATCHUP = S.Schema(
    "catchup-receipt",
    (
        S.F("v", S.UINT),
        *S.context_fields(),
        S.F("move_id", S.HEX32),
        S.F("attempt", S.UINT),
        S.F("replica", S.PEER_ID),
        S.F("old_epoch", S.UINT),
        S.F("new_epoch", S.UINT),
        S.F("cut_vector_digest", S.DIGEST),
        S.F("catalog_digest", S.DIGEST),
        S.F("snapshot_digest", S.DIGEST),
        S.F("delta_digest", S.DIGEST),
        S.F("cursor_digest", S.DIGEST),
        S.F("dedup_digest", S.DIGEST),
        S.F("readback_digest", S.DIGEST),
    ),
)

DURABILITY = S.Schema(
    "durability-receipt",
    (
        S.F("v", S.UINT),
        *S.context_fields(),
        S.F("object_kind", S.TSTR, choices=("cut", "activate")),
        S.F("object_id", S.TSTR),
        S.F("attempt_id", S.TSTR),
        S.F("replica", S.PEER_ID),
        S.F("failure_domain", S.TSTR),
        S.F("fsync", S.BOOL),
        S.F("bytes_cid", S.CID),
        S.F("readback_digest", S.DIGEST),
        S.F("effect", S.MAP),
    ),
)

RECEIPT_SET = S.Schema(
    "receipt-set",
    (
        S.F("v", S.UINT),
        *S.context_fields(),
        S.F("object_kind", S.TSTR, choices=("cut", "catchup", "activate")),
        S.F("object_id", S.TSTR),
        S.F("attempt_id", S.TSTR),
        S.F("effect_input_digest", S.DIGEST),
        S.F("receipt_bytes", S.ARRAY, elem=S.BSTR),
        S.F("replica_ids", S.ARRAY, elem=S.PEER_ID),
        S.F("failure_domains", S.ARRAY, elem=S.TSTR),
        S.F("count", S.UINT),
        S.F("cid", S.CID),
        S.F("state_digest", S.DIGEST),
        S.F("single_copy", S.BOOL),
        S.F("degraded_decision_digest", S.DIGEST, required=False),
        S.F("term", S.UINT),
    ),
)

DEATH = S.Schema(
    "death-proof",
    (
        S.F("v", S.UINT),
        S.F("frag", S.UINT),
        S.F("epoch", S.UINT),
        S.F("incident_id", S.HEX32),
        S.F("decision_digest", S.DIGEST),
        S.F("term", S.UINT),
    ),
)

# [DECISION] T-38 reads failure/<id> and T-61 reads loss/<id>. Neither has a
# B3 field table. These local schemas are the compare Q performs. Q-R0-4 asks
# R0 to adopt them. schema.py is not widened.
FAILURE_PROOF = S.Schema(
    "failure-proof",
    (
        S.F("v", S.UINT),
        S.F("incident_id", S.HEX32),
        S.F("peer_id", S.PEER_ID),
        S.F("object_kind", S.TSTR, choices=KINDS),
        S.F("object_id", S.TSTR),
        S.F("epoch", S.UINT),
        S.F("reason", S.TSTR, choices=("death",)),
        S.F("source", S.TSTR, choices=("relay-fence",)),
        S.F("decision_digest", S.DIGEST),
    ),
)

LOSS_PROOF = S.Schema(
    "loss-proof",
    (
        S.F("v", S.UINT),
        S.F("incident_id", S.HEX32),
        S.F("object_kind", S.TSTR, choices=KINDS),
        S.F("object_id", S.TSTR),
        S.F("epoch", S.UINT),
        S.F("missing", S.ARRAY, elem=S.PEER_ID, order="set"),
        S.F("reason", S.TSTR, choices=("double-loss",)),
        S.F("decision_digest", S.DIGEST),
    ),
)

ALARM = S.Schema(
    "alarm",
    (
        S.F("v", S.UINT),
        S.F("term", S.UINT),
        S.F("scope", S.TSTR),
        S.F("reason", S.TSTR, choices=("durability-gap", "verify-mismatch", "double-loss", "degraded")),
        S.F("missing_cids", S.ARRAY, elem=S.CID, order="set"),
        S.F("incident_id", S.HEX32),
        S.F("state", S.TSTR, choices=("OPEN", "RESOLVED")),
        S.F("first_evidence", S.DIGEST),
        S.F("decision_binding", S.DIGEST),
        S.F("committed_head_digest", S.DIGEST),
    ),
)

REMOVAL = S.Schema(
    "removal-certificate",
    (
        S.F("v", S.UINT),
        S.F("term", S.UINT),
        S.F("decision_id", S.TSTR),
        S.F("object", S.TSTR),
        S.F("source_generation", S.UINT),
        S.F("root_generation", S.UINT),
        S.F("exact_cid_set_cid", S.CID),
        S.F("retained_replica_coverage", S.UINT),
        S.F("epoch", S.UINT),
        S.F("pin_index_digest", S.DIGEST),
        S.F("move_id", S.HEX32),
    ),
)

# [DECISION] N-35 cannot scan moves inside one transaction. This counter is
# placement-local until A names a record for it.
LOAD = S.Schema(
    "placement-load",
    (
        S.F("v", S.UINT),
        S.F("peer_id", S.PEER_ID),
        S.F("active", S.UINT),
        S.F("term", S.UINT),
    ),
)


def _blob_valid(row: dict) -> None:
    if row["root_kind"] not in ("manifest", "evl-frame"):
        raise DynError(D.RECORD_REJECTED, "root_kind")
    replicas = row["replicas"]
    if len(replicas) != len(set(replicas)) or len(row["failure_domains"]) != len(replicas):
        raise DynError(D.RECORD_REJECTED, "replicas/failure_domains")
    if replicas:
        if row.get("primary") not in replicas or "loss_incident_id" in row:
            raise DynError(D.RECORD_REJECTED, "primary/loss_incident_id")
        if len(replicas) == 1 and not (row["degraded"] and row["single_copy"]):
            raise DynError(D.RECORD_REJECTED, "single replica requires degraded and single_copy")
    elif "primary" in row or not row.get("loss_incident_id"):
        raise DynError(D.RECORD_REJECTED, "quarantined double loss")


BLOB = S.Schema(
    "blob-placement",
    (
        S.F("v", S.UINT),
        S.F("cid", S.CID),
        S.F("root_kind", S.TSTR),
        S.F("epoch", S.UINT),
        S.F("replicas", S.ARRAY, elem=S.PEER_ID, max_len=3),
        S.F("failure_domains", S.ARRAY, elem=S.TSTR, max_len=3),
        S.F("primary", S.PEER_ID, required=False),
        S.F("degraded", S.BOOL),
        S.F("single_copy", S.BOOL),
        S.F("loss_incident_id", S.TSTR, required=False),
        S.F("referenced", S.BOOL),
    ),
    validator=_blob_valid,
)


def object_suffix(kind: str, object_id: str) -> str:
    if kind == "mailbox":
        return S.rest("mbox", object_id)
    if kind == "trunk-home":
        return S.rest("home", int(object_id))
    if kind in ("tile", "blob"):
        return S.rest(kind, object_id)
    raise ValueError(f"unknown kind {kind}")


def encode_object(kind: str, row: dict) -> bytes:
    """Encode a placement row. Trunk homes use F's schema so F can decode them."""
    if kind == "trunk-home":
        discovery.HOME.validate(row)
        return trunk_api.HOME.encode(row)
    if kind == "mailbox":
        return discovery.MBOX.encode(row)
    if kind == "tile":
        return discovery.TILE.encode(row)
    if kind == "blob":
        return BLOB.encode(row)
    raise ValueError(kind)


def decode_object(kind: str, raw: bytes) -> dict:
    if kind == "trunk-home":
        return trunk_api.HOME.decode(raw)
    if kind == "mailbox":
        return discovery.MBOX.decode(raw)
    if kind == "tile":
        return discovery.TILE.decode(raw)
    if kind == "blob":
        return BLOB.decode(raw)
    raise ValueError(kind)


def attested_bytes(snapshot: bytes, delta: bytes) -> bytes:
    return bytes(snapshot) + bytes(delta)


def cut_effect(move: dict, *, snapshot_digest: bytes) -> dict:
    return {
        "move_id": move["move_id"],
        "attempt": move["attempt"],
        "old_epoch": move["old_epoch"],
        "cut_vector_digest": move["cut_vector_digest"],
        "snapshot_digest": snapshot_digest,
        "delta_digest": move["delta_digest"],
        "cursor_digest": move["cursor_digest"],
        "dedup_digest": move["dedup_digest"],
    }


def catchup_effect(body: dict) -> dict:
    keys = (
        "move_id",
        "attempt",
        "old_epoch",
        "new_epoch",
        "cut_vector_digest",
        "catalog_digest",
        "snapshot_digest",
        "delta_digest",
        "cursor_digest",
        "dedup_digest",
    )
    return {k: body[k] for k in keys}


def activate_effect(move: dict, *, snapshot_digest: bytes) -> dict:
    return {
        "move_id": move["move_id"],
        "attempt": move["attempt"],
        "kind": move["kind"],
        "object_id": move["object_id"],
        "old_epoch": move["old_epoch"],
        "new_epoch": move["new_epoch"],
        "cut_vector_digest": move["cut_vector_digest"],
        "catalog_digest": move["catalog_digest"],
        "snapshot_digest": snapshot_digest,
        "delta_digest": move["delta_digest"],
        "cursor_digest": move["cursor_digest"],
        "dedup_digest": move["dedup_digest"],
        "root_catalog_generation": move["root_catalog_generation"],
    }


def sign_durability(binding, *, object_kind, object_id, attempt, replica, failure_domain, effect, payload, seed):
    body = {
        "v": 1,
        **S.binding_of(binding),
        "object_kind": object_kind,
        "object_id": object_id,
        "attempt_id": str(attempt),
        "replica": bytes(replica),
        "failure_domain": failure_domain,
        "fsync": True,
        "bytes_cid": ids.cid(payload),
        "readback_digest": _sha(payload),
        "effect": effect,
    }
    return envelope.sign("durability-receipt", DURABILITY.encode(body), seed)


def sign_catchup(binding, body: dict, seed) -> bytes:
    full = {"v": 1, **S.binding_of(binding), **body}
    return envelope.sign("catchup-receipt", CATCHUP.encode(full), seed)


def build_receipt_set(binding, *, object_kind, object_id, attempt, envelopes, replica_ids, domains, state_digest, effects, single_copy=False, degraded_decision_digest=None):
    raw_list = cbor.encode(list(envelopes))
    row = {
        "v": 1,
        **S.binding_of(binding),
        "object_kind": object_kind,
        "object_id": object_id,
        "attempt_id": str(attempt),
        "effect_input_digest": _sha(cbor.encode(list(effects))),
        "receipt_bytes": list(envelopes),
        "replica_ids": list(replica_ids),
        "failure_domains": list(domains),
        "count": len(envelopes),
        "cid": ids.cid(raw_list),
        "state_digest": state_digest,
        "single_copy": bool(single_copy),
        "term": 1,
    }
    if single_copy:
        row["degraded_decision_digest"] = degraded_decision_digest
    return RECEIPT_SET.encode(row)


def source_copy_digest(copy: dict) -> bytes:
    """E's subset digest. R0's decision_digest is a different preimage. Q asks."""
    keys = (
        "copy_kind",
        "source_domain",
        "source_partition",
        "source_lineage",
        "source_generation",
        "source_revision",
        "payload_cid",
    )
    return _sha(cbor.encode({k: copy[k] for k in keys}))


def install_relay_copy(store, partition, binding, relay_record, blobs: dict):
    """Place a relay SourceCopy on the placement partition for T-33's compare."""
    raw = S.RELAY_RECORD.encode(relay_record)
    cid = ids.cid(raw)
    blobs[cid] = raw
    copy = {
        "v": 1,
        "term": 1,
        "copy_kind": "relay",
        "source_domain": "relays",
        "source_partition": "0",
        "source_lineage": binding["lineage_id"],
        "source_generation": relay_record["term"],
        "source_revision": 1,
        "payload_cid": cid,
        "payload_digest": _sha(raw),
        "dependencies": ids.cid(cbor.encode([])),
    }
    copy["decision_digest"] = source_copy_digest(copy)
    from mesh.control.client import Put

    store.txn([], [Put(partition.key(S.rest("relay-copy", relay_record["peer_id"])), P.SOURCE_COPY.encode(copy))])
    return copy


@runtime_checkable
class Replicas(Protocol):
    """Byte plane a placement leader reads and writes.

    Production holds this protocol only. It does not open a directory, bind a
    socket, or kill a process. The directory implementation lives in
    ``tests/dyn/q/support.py`` and is fixture-only. Relay join, leave, restart,
    and mailbox ACK run against real relay processes.
    """

    def read_live(self, peer: bytes, name: str): ...

    def write_move(self, peer: bytes, move_id: str, snapshot: bytes, delta: bytes, rows, catalog: bytes = b"", cursors: bytes = b""): ...

    def read_move(self, peer: bytes, move_id: str): ...

    def read_named(self, peer: bytes, move_id: str, name: str) -> bytes: ...

    def publish(self, peer: bytes, move_id: str, name: str, *, replace: bool = False) -> None: ...

    def absorb_live(self, peer: bytes, move_id: str, name: str) -> None: ...

    def union_move_rows(self, move_id: str, peers) -> None: ...

    def delete_live(self, peer: bytes, name: str) -> None: ...

    def put_blob(self, cid: bytes, raw: bytes) -> None: ...

    def get_blob(self, cid: bytes): ...


@dataclass
class ServingView:
    """What the L4 trainer reads. CurrentMove is not a serving input."""

    status: DynStatus
    epoch: int | None = None
    row: dict | None = None
    single_copy: bool = False
    degraded: bool = False
    detail: str = ""


class Placement:
    """Placement leader effects. Every method is one idempotent transaction."""

    def __init__(self, store, binding, leader, run_object, *, replicas, single_region, identity_ok, pubkeys=(), now_ms=None, read_blob=None):
        self.p = S.Partition(binding["run_id"], "placement")
        T.require_service(leader, self.p, "placement")
        if not callable(identity_ok):
            raise ValueError("identity_ok is required")
        if not isinstance(single_region, bool):
            raise ValueError("single_region must be explicit")
        self.store, self.binding, self.leader, self.ro = store, binding, leader, run_object
        self.replicas = replicas
        self.single_region = single_region
        self.identity_ok = identity_ok
        self.now_ms = now_ms or (lambda: time.time_ns() // 1_000_000)
        self.read_blob = read_blob
        self.local_blobs = {}
        self.limits = run_object["limits"]
        self._kids = {ids.kid(bytes(pub)): bytes(pub) for pub in pubkeys}
        self._repairs = []
        self._voter_wf = None
        self._removed = {}

    def active_epoch_block_owners(self, *, revision: int | None = None) -> dict[int, tuple[str, int, int]] | None:
        """Read active block -> (writer_pid, writer_inc, term) from verified ownership epoch when sealed."""
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled, read_live_own_rows

        if not dynamic_ownership_epochs_enabled(self.ro):
            return None
        live = read_live_own_rows(self.store, self.ro, revision=revision)
        if live is None:
            return {}
        _rows, ep, _rev = live
        out: dict[int, tuple[str, int, int]] = {}
        for brow in ep.blocks:
            if brow["state"] == "ACTIVE":
                out[int(brow["block"])] = (
                    str(brow["writer_pid"]),
                    int(brow["writer_inc"]),
                    int(brow["term"]),
                )
        return out

    def reconcile(self):
        """Retry priority repairs that hit N-35. ElectedService.tick calls this."""
        done = []
        results = []
        for item in list(self._repairs):
            out = self.prepare(**item)
            results.append(out)
            if out.status in (D.OK, D.IDEMPOTENT_REPLAY):
                done.append(item)
        for item in done:
            self._repairs.remove(item)
        return results

    def read_serving(self, kind: str, object_id: str, caller_epoch: int) -> ServingView:
        """Trainer seam: row epoch is the fence. Stale epoch is REFUSED_EPOCH.

        ``single_copy`` and ``degraded`` are on the row. A loss id cannot serve
        (REFUSED_FROZEN). Degraded, single-copy, and a length outside 2..3 are
        REFUSED_STATE until E's ``_home`` accepts them. CurrentMove is not read.
        """
        row, _rev = self.store.get(self.p.key(object_suffix(kind, object_id)))
        if row is None:
            return ServingView(D.REFUSED_STATE, detail="no placement row")
        body = decode_object(kind, row.value)
        view = ServingView(D.OK, body["epoch"], body, body["single_copy"], body["degraded"])
        if body.get("loss_incident_id"):
            view.status = D.REFUSED_FROZEN
            view.detail = "double loss"
            return view
        if caller_epoch != body["epoch"]:
            view.status = D.REFUSED_EPOCH
            return view
        # E's mailbox _home still rejects overlap 3 and a degraded row. Until that
        # ask lands, a trainer refresh treats degraded / single-copy / length
        # outside 2..3 as not servable. Length 3 is the legal post-activation overlap.
        if body["degraded"] or body["single_copy"] or len(body["replicas"]) not in (2, 3):
            view.status = D.REFUSED_STATE
            view.detail = "length or degraded"
            return view
        return view

    def serving_gate(self, kind: str, object_id: str) -> dict:
        """Closed while a move is in COPYING, CUT, READY, or ACTIVATED.

        [DECISION] The schema has one gate_generation. Prepare stores prior+1.
        Abort stores that value minus one, the exact pre-move generation.
        DONE keeps the closed generation and serving treats a terminal stage
        as open at the new epoch. The next prepare uses the terminal value as
        its prior. F does not compare this field yet (T-26.U).
        """
        index_key = S.rest("current-move", kind, object_id)
        read = T.read(self.store, self.p, [index_key, object_suffix(kind, object_id)])
        index = read.decoded(index_key, CURRENT)
        obj = read.get(object_suffix(kind, object_id))
        epoch = decode_object(kind, obj.value)["epoch"] if obj else None
        if index is None:
            return {"open": True, "generation": 0, "epoch": epoch, "stage": None, "move_id": None}
        move = T.read(self.store, self.p, [S.rest("move", index["move_id"])]).decoded(
            S.rest("move", index["move_id"]), MOVE
        )
        stage = None if move is None else move["stage"]
        return {
            "open": stage in TERMINAL,
            "generation": 0 if move is None else move["gate_generation"],
            "epoch": epoch,
            "stage": stage,
            "move_id": index["move_id"],
        }

    def prepare(self, *, kind, object_id, attempt, move_id, targets, snapshot, delta=b"", rows=(), catalog=b"", cursors=b"", root_catalog_generation=1):
        snapshot, delta = bytes(snapshot), bytes(delta)
        if kind not in KINDS or not ids.is_hex32(move_id) or attempt < 1:
            return T.Outcome(D.RECORD_REJECTED, detail="move identity")
        if kind == "trunk-home" and delta != b"":
            return T.Outcome(D.REFUSED_STATE, detail="partial sums are not copied")
        catalog = cbor.encode([]) if catalog in (b"", None) else bytes(catalog)
        cursors = bytes(cursors)
        pairs = [(bytes(peer), domain) for peer, domain in targets]
        if not pairs or len({p for p, _d in pairs}) != len(pairs):
            return T.Outcome(D.REFUSED_STATE, detail="target replicas")
        added = [p for p, _d in pairs]
        index_key, old_key, peers = self._prefetch_index(kind, object_id, added)
        name = object_suffix(kind, object_id)
        suffixes = [name, index_key, *([old_key] if old_key else []), *[S.rest("load", p) for p in peers], *[S.rest("relay-copy", p) for p in peers], S.rest("root", "move", move_id)]
        if kind == "trunk-home":
            suffixes.append(S.rest("trunk-head", int(object_id)))
        payload = {
            "kind": kind,
            "object_id": object_id,
            "attempt": attempt,
            "move_id": move_id,
            "targets": [p.hex() for p, _d in pairs],
            "domains": [d for _p, d in pairs],
            "snapshot_digest": _sha(snapshot),
            "delta_digest": _sha(delta),
            "catalog_digest": _sha(catalog),
            "cursor_digest": _sha(cursors),
            "rows_digest": _sha(cbor.encode(list(rows))),
            "root_catalog_generation": root_catalog_generation,
        }
        copied = {}

        def build(tx, r):
            row = self._object(r, kind, object_id)
            if kind == "trunk-home" and "open_round" in row:
                raise T.Refuse(D.REFUSED_STATE, "terminalize the open round before T-33")
            if kind == "trunk-home":
                head_key = S.rest("trunk-head", int(object_id))
                if self.p.key(head_key) not in r.rows:
                    raise T.Refuse(D.RETRY_UNAVAILABLE, "trunk head was not read")
                head = r.decoded(head_key, trunk_api.HEAD)
                if head is None:
                    tx.absent(head_key)
                else:
                    tx.row(head_key, r.get(head_key))
                    if _sha(snapshot) != head["model_digest"]:
                        raise T.Refuse(D.REFUSED_DIGEST, "trunk snapshot is not the committed model")
            if row.get("loss_incident_id"):
                raise T.Refuse(D.REFUSED_FROZEN, "quarantined")
            sources = list(row["replicas"])
            if any(p in sources for p in added):
                raise T.Refuse(D.REFUSED_STATE, "target already serves")
            union = cbor.sorted_set(sources + added)
            if len(union) > self.limits["copy_overlap_max"]:
                raise T.Refuse(D.REFUSED_CAPACITY, "N-33 overlap")
            domains = list(row["failure_domains"]) + [d for _p, d in pairs]
            if not self.single_region and len(set(domains)) != len(domains):
                raise T.Refuse(D.REFUSED_STATE, "failure domains")
            wanted = {p: d for p, d in pairs}
            for peer in union:
                rec = self._check_copy(tx, r, peer)
                if peer in added and rec["status"] != "active":
                    raise T.Refuse(D.REFUSED_STATE, "target is not active")
                if peer in wanted and rec["failure_domain"] != wanted[peer]:
                    raise T.Refuse(D.REFUSED_STATE, "target domain")
                if peer in sources and rec["failure_domain"] != row["failure_domains"][sources.index(peer)]:
                    raise T.Refuse(D.REFUSED_STATE, "source domain drifted")
            prior, index_term = self._pin_index(tx, r, kind, object_id, move_id, attempt, old_key)
            for peer in sources:
                live_snap, live_delta, _live_rows = self.replicas.read_live(peer, name)
                if live_snap != snapshot or live_delta != delta:
                    raise T.Refuse(D.REFUSED_DIGEST, "source snapshot differs")
            forks = []
            for peer in union:
                _payload, peer_forks = self.replicas.write_move(
                    peer, move_id, snapshot, delta, rows, catalog, cursors
                )
                forks = peer_forks or forks
                copied[peer] = _payload
            if not self._catalog_respects_forks(catalog, forks):
                raise T.Refuse(D.REFUSED_STATE, "catalog advances a PAYLOAD_FORK")
            self._loads(tx, r, union, +1)
            dedup = self._dedup_digest(rows)
            move = {
                "v": 1,
                "move_id": move_id,
                "kind": kind,
                "object_id": object_id,
                "attempt": attempt,
                "stage": "COPYING",
                "old_epoch": row["epoch"],
                "new_epoch": row["epoch"] + 1,
                "source_set": cbor.sorted_set(list(sources)),
                "target_set": cbor.sorted_set(list(added)),
                "snapshot_cid": ids.cid(snapshot),
                "delta_digest": _sha(delta),
                "cursor_digest": _sha(cursors),
                "dedup_digest": dedup,
                "catalog_digest": _sha(catalog),
                "deadline_unix_ms": self.now_ms() + COPY_DEADLINE_MS,
                "gate_generation": prior + 1,
                "root_catalog_generation": root_catalog_generation,
                "single_copy": bool(row["single_copy"]),
                "term": 1,
            }
            self.local_blobs[ids.cid(snapshot)] = snapshot
            self.local_blobs[ids.cid(catalog)] = catalog
            tx.row(name, r.get(name))
            move_bytes = MOVE.encode(move)
            root_key = S.rest("root", "move", move_id)
            tx.absent(S.rest("move", move_id))
            tx.absent(root_key)
            tx.put(S.rest("move", move_id), move_bytes)
            tx.put(index_key, CURRENT.encode({
                "v": 1, "term": index_term, "kind": kind, "object_id": object_id, "move_id": move_id,
            }))
            # T-33 root/move/<id>. RETENTION_ROOT is the existing schema. The pin
            # is the move bytes; epoch-floor has no schema (Q-A-5).
            tx.put(root_key, S.RETENTION_ROOT.encode({
                "v": 1,
                "term": 1,
                "object": f"move/{move_id}",
                "root_kind": "move",
                "cid": ids.cid(snapshot),
                "source_decision": _sha(move_bytes),
                "pin_generation": 1,
            }))

        return self._effect(self._scope(kind, object_id), T.q_key("move", kind, object_id, attempt, "prepare"), payload, suffixes, build)

    def cut(self, move_id, *, cut_vector, receipt_digest, incident_id=None):
        move, obj = self._prefetch_move(move_id)
        if move is None:
            return T.Outcome(D.REFUSED_STATE, detail="no move")
        try:
            vector = cbor.sorted_iarray(list(cut_vector), ("stream_id",))
        except cbor.CanonicalError as exc:
            return T.Outcome(D.RECORD_REJECTED, detail=str(exc))
        if move["kind"] in ("tile", "blob") and vector != []:
            return T.Outcome(D.REFUSED_STATE, detail="tile and blob cuts are empty")
        raw = cbor.encode(vector)
        peers = list(self._source_order(obj, move))
        domains = [obj["failure_domains"][obj["replicas"].index(p)] for p in peers]
        key = S.rest("receipt", "cut", move_id, move["attempt"])
        suffixes = [S.rest("move", move_id), S.rest("current-move", move["kind"], move["object_id"]), object_suffix(move["kind"], move["object_id"]), key]
        if move["single_copy"]:
            if not incident_id:
                return T.Outcome(D.REFUSED_RECEIPT, detail="degraded cut needs the T-38 alarm")
            suffixes.append(S.rest("alarm", incident_id))
        payload = {"move_id": move_id, "cut_vector": vector, "receipt_digest": receipt_digest}
        if incident_id is not None:
            payload["incident_id"] = incident_id

        def build(tx, r):
            current = self._pin_move(tx, r, move_id, "COPYING")
            if self.now_ms() > current["deadline_unix_ms"]:
                raise T.Refuse(D.REFUSED_DEADLINE, "copy deadline")
            row = self._object(r, current["kind"], current["object_id"])
            if row["epoch"] != current["old_epoch"]:
                raise T.Refuse(D.REFUSED_EPOCH, "row epoch moved")
            object_name = object_suffix(current["kind"], current["object_id"])
            tx.row(object_name, r.get(object_name))
            if current["kind"] == "mailbox":
                sources = list(self._source_order(row, current))
                for peer in sources:
                    self.replicas.absorb_live(peer, move_id, object_name)
                staged = list(dict.fromkeys([*sources, *current["target_set"]]))
                self.replicas.union_move_rows(move_id, staged)
            self._check_vector(current, vector)
            snap_d = self._snapshot_digest(current, peers[0] if peers else None)
            expected = cut_effect(dict(current, cut_vector_digest=_sha(raw)), snapshot_digest=snap_d)
            degraded = None
            if current["single_copy"]:
                alarm = r.decoded(S.rest("alarm", incident_id), ALARM)
                if alarm is None or alarm["reason"] != "degraded":
                    raise T.Refuse(D.REFUSED_RECEIPT, "degraded proof")
                tx.row(S.rest("alarm", incident_id), r.get(S.rest("alarm", incident_id)))
                degraded = alarm["decision_binding"]
            self._check_receipt_set(
                tx, r, key, receipt_digest, kind="cut", move=current, peers=peers, domains=domains,
                expected_effect=expected, state_digest=_sha(raw), record="durability-receipt",
                single_copy=current["single_copy"], degraded=degraded,
            )
            updated = dict(current)
            updated.update(
                stage="CUT",
                term=current["term"] + 1,
                cut_vector=vector,
                cut_vector_cid=ids.cid(raw),
                cut_vector_digest=_sha(raw),
                deadline_unix_ms=self.now_ms() + CUT_DEADLINE_MS,
            )
            if current["kind"] == "mailbox":
                # The prepare-time digest predates rows absorbed during the copy.
                # Later stages compare each peer against this post-absorb digest.
                updated["dedup_digest"] = self._staged_dedup(move_id, list(current["source_set"]) + list(current["target_set"]))
            tx.put(S.rest("move", move_id), MOVE.encode(updated))

        return self._effect(self._scope(move["kind"], move["object_id"]), T.q_key("move", move_id, "cut"), payload, suffixes, build)

    def ready(self, move_id, *, receipt_digest):
        return self._advance_receipt(move_id, "CUT", "READY", "catchup", "catchup-receipt", receipt_digest, T.q_key("move", move_id, "ready"))

    def activate(self, move_id, *, receipt_digest):
        move, obj = self._prefetch_move(move_id)
        if move is None:
            return T.Outcome(D.REFUSED_STATE, detail="no move")
        del obj
        # An open round is refused inside the transaction. Checking it here
        # would turn a later T-26 into REFUSED_STATE for the same activate q (A7).
        return self._advance_receipt(
            move_id, "READY", "ACTIVATED", "activate", "durability-receipt", receipt_digest,
            T.q_key("move", move_id, "activate"), activate=True,
        )

    def coverage(self, move_id, kind):
        """Peer and failure-domain order a cut, catchup, or activate receipt must use."""
        move, obj = self._prefetch_move(move_id)
        if move is None:
            return []
        peers = self._peer_order(obj, move, kind)
        return [(peer, self._domain_now(obj, peer)) for peer in peers]

    def remove(self, move_id, *, source_peer):
        source_peer = bytes(source_peer)
        move, obj = self._prefetch_move(move_id)
        if move is None:
            return T.Outcome(D.REFUSED_STATE, detail="no move")
        name = object_suffix(move["kind"], move["object_id"])
        union = cbor.sorted_set(list(move["source_set"]) + list(move["target_set"]))
        suffixes = [S.rest("move", move_id), S.rest("current-move", move["kind"], move["object_id"]), name, S.rest("removal", move_id), *[S.rest("load", p) for p in union]]
        payload = {"move_id": move_id, "source_peer": source_peer.hex()}

        def build(tx, r):
            current = self._pin_move(tx, r, move_id, "ACTIVATED")
            row = self._object(r, current["kind"], current["object_id"])
            if row["epoch"] != current["new_epoch"] or source_peer not in row["replicas"]:
                raise T.Refuse(D.REFUSED_STATE, "source is not in the activated set")
            kept = [(p, d) for p, d in zip(row["replicas"], row["failure_domains"]) if p != source_peer]
            floor = self.limits["normal_replicas_min"]
            if len(kept) < floor:
                raise T.Refuse(D.REFUSED_STATE, "re-replicate before removal")
            if not self.single_region and len({d for _p, d in kept}) != len(kept):
                raise T.Refuse(D.REFUSED_STATE, "removal domains")
            for peer, _domain in kept:
                snap, _delta, _rows = self.replicas.read_live(peer, name)
                if ids.cid(snap) != current["snapshot_cid"]:
                    raise T.Refuse(D.REFUSED_DIGEST, "retained replica lost the snapshot")
            primary = row.get("primary") if row.get("primary") in [p for p, _d in kept] else kept[0][0]
            updated_row = dict(row)
            updated_row.update(
                epoch=row["epoch"] + 1,
                replicas=[p for p, _d in kept],
                failure_domains=[d for _p, d in kept],
                primary=primary,
                degraded=False,
                single_copy=False,
            )
            updated_row.pop("loss_incident_id", None)
            released = cbor.encode([current["snapshot_cid"]])
            # [DECISION] No RootIndex is compared in this transaction. The pin
            # digest is SHA-256 of {move_id, snapshot_cid} until B names the
            # RootIndex bytes a removal must bind.
            cert = {
                "v": 1,
                "term": 1,
                "decision_id": move_id,
                "object": current["object_id"],
                "source_generation": current["old_epoch"],
                "root_generation": current["root_catalog_generation"],
                "exact_cid_set_cid": ids.cid(released),
                "retained_replica_coverage": len(kept),
                "epoch": updated_row["epoch"],
                "pin_index_digest": _sha(cbor.encode({"move_id": move_id, "snapshot_cid": current["snapshot_cid"]})),
                "move_id": move_id,
            }
            self._loads(tx, r, union, -1)
            done = dict(current, stage="DONE", term=current["term"] + 1)
            tx.row(name, r.get(name))
            tx.absent(S.rest("removal", move_id))
            tx.put(name, encode_object(current["kind"], updated_row))
            tx.put(S.rest("move", move_id), MOVE.encode(done))
            tx.put(S.rest("removal", move_id), REMOVAL.encode(cert))
            self._removed[move_id] = source_peer

        return self._effect(self._scope(move["kind"], move["object_id"]), T.q_key("move", move_id, "remove", source_peer), payload, suffixes, build)

    def finish_gc(self, move_id):
        """Source bytes disappear only after the removal certificate is visible."""
        key = S.rest("removal", move_id)
        row, _rev = self.store.get(self.p.key(key))
        if row is None:
            return T.Outcome(D.REFUSED_STATE, detail="no removal certificate")
        REMOVAL.decode(row.value)
        move_row, _ = self.store.get(self.p.key(S.rest("move", move_id)))
        move = MOVE.decode(move_row.value) if move_row else None
        if move is not None:
            name = object_suffix(move["kind"], move["object_id"])
            obj_row, _ = self.store.get(self.p.key(name))
            obj = decode_object(move["kind"], obj_row.value) if obj_row else {"replicas": []}
            for peer in move["source_set"]:
                if peer not in obj["replicas"]:
                    self.replicas.delete_live(peer, name)
        payload = {"move_id": move_id, "certificate": _sha(row.value)}
        suffixes = [key]

        def build(tx, r):
            current = r.get(key)
            if current is None or _sha(current.value) != payload["certificate"]:
                raise T.Refuse(D.REFUSED_STATE, "certificate changed")
            tx.row(key, current)

        if move is None:
            return T.Outcome(D.REFUSED_STATE, detail="move missing")
        return self._effect(self._scope(move["kind"], move["object_id"]), T.q_key("move", move_id, "gc"), payload, suffixes, build)

    def abort(self, move_id):
        move, _obj = self._prefetch_move(move_id)
        if move is None:
            return T.Outcome(D.REFUSED_STATE, detail="no move")
        union = cbor.sorted_set(list(move["source_set"]) + list(move["target_set"]))
        object_name = object_suffix(move["kind"], move["object_id"])
        suffixes = [S.rest("move", move_id), S.rest("current-move", move["kind"], move["object_id"]), object_name, *[S.rest("load", p) for p in union]]
        # The caller's intent is the move id. The prefetched stage changes once
        # the abort commits, so it must not enter the payload hash (A7).
        payload = {"move_id": move_id}

        def build(tx, r):
            current = r.decoded(S.rest("move", move_id), MOVE)
            if current is None or current["stage"] not in ("COPYING", "CUT", "READY"):
                raise T.Refuse(D.REFUSED_STATE, "abort is only before activation")
            self._pin_move(tx, r, move_id, current["stage"])
            row = self._object(r, current["kind"], current["object_id"])
            if row["epoch"] != current["old_epoch"]:
                raise T.Refuse(D.REFUSED_EPOCH, "row epoch moved")
            tx.row(object_suffix(current["kind"], current["object_id"]), r.get(object_suffix(current["kind"], current["object_id"])))
            if current["gate_generation"] < 1:
                raise T.Refuse(D.REFUSED_STATE, "gate has no prior generation")
            self._loads(tx, r, cbor.sorted_set(list(current["source_set"]) + list(current["target_set"])), -1)
            aborted = dict(current, stage="ABORTED", term=current["term"] + 1, gate_generation=current["gate_generation"] - 1)
            tx.put(S.rest("move", move_id), MOVE.encode(aborted))

        return self._effect(self._scope(move["kind"], move["object_id"]), T.q_key("move", move_id, "abort"), payload, suffixes, build)

    def note_death(self, *, kind, object_id, dead_peer, incident_id, head_bytes=None, old_epoch=None):
        """T-38. One conjunction: relay-copy, failure/<id>, move supersession, degraded row, alarm."""
        dead_peer = bytes(dead_peer)
        if kind not in KINDS:
            return T.Outcome(D.RECORD_REJECTED, detail="kind")
        if not ids.is_hex32(incident_id):
            return T.Outcome(D.RECORD_REJECTED, detail="incident id")
        name = object_suffix(kind, object_id)
        pre = T.read(self.store, self.p, [name])
        raw = pre.get(name)
        if raw is None:
            return T.Outcome(D.REFUSED_STATE, detail="object absent")
        row = decode_object(kind, raw.value)
        if old_epoch is None:
            # A repair can put the dead peer back. The original incident still
            # replays from its proof epoch, before this call is treated as new.
            proven = self._replay_proven(
                kind, object_id, incident_id, empty=False, dead_peer=dead_peer,
            )
            if proven is not None:
                return proven
            if dead_peer not in row["replicas"]:
                settled = self._replay_settled(kind, object_id, row, incident_id, empty=False, dead_peer=dead_peer)
                if settled is not None:
                    return settled
                return T.Outcome(D.REFUSED_STATE, detail="peer is not a replica")
            if len(row["replicas"]) == 1:
                return T.Outcome(D.REFUSED_STATE, detail="the survivor is already alone; T-61")
            old_epoch = row["epoch"]
        return self._loss(
            kind, object_id, dead_peer, incident_id,
            empty=False, head_bytes=head_bytes, old_epoch=int(old_epoch),
        )

    def note_double_loss(self, *, kind, object_id, incident_id, head_bytes=None, old_epoch=None):
        """T-61. One conjunction: relay-copies, loss/<id>, move supersession, quarantine, alarm."""
        if kind not in KINDS:
            return T.Outcome(D.RECORD_REJECTED, detail="kind")
        if not ids.is_hex32(incident_id):
            return T.Outcome(D.RECORD_REJECTED, detail="incident id")
        name = object_suffix(kind, object_id)
        pre = T.read(self.store, self.p, [name])
        raw = pre.get(name)
        if raw is None:
            return T.Outcome(D.REFUSED_STATE, detail="object absent")
        row = decode_object(kind, raw.value)
        if old_epoch is None:
            proven = self._replay_proven(
                kind, object_id, incident_id, empty=True, dead_peer=None,
            )
            if proven is not None:
                return proven
            if row.get("loss_incident_id") == incident_id:
                settled = self._replay_settled(kind, object_id, row, incident_id, empty=True, dead_peer=None)
                if settled is not None:
                    return settled
                return T.Outcome(D.REFUSED_STATE, detail="already quarantined")
            old_epoch = row["epoch"]
        return self._loss(
            kind, object_id, None, incident_id,
            empty=True, head_bytes=head_bytes, old_epoch=int(old_epoch),
        )

    def queue_repair(self, **prepare_kwargs):
        """N-32: a death repair waits here when prepare returns REFUSED_CAPACITY."""
        self._repairs.append(prepare_kwargs)

    def join(self, registry, record, *, admission_seq, evidence):
        if not probe_accepts(record, evidence, now_ms=self.now_ms()):
            return T.Outcome(D.REFUSED_RECEIPT, detail="probe evidence")
        if not self.identity_ok(record):
            return T.Outcome(D.REFUSED_AUTH, detail="certified identity")
        return registry.admit(record, admission_seq=admission_seq, evidence=evidence.canonical_bytes())

    def leave(self, registry, peer, *, leave_id):
        return registry.drain(bytes(peer), leave_id=leave_id)

    def obligations(self, peer: bytes) -> list:
        peer = bytes(peer)
        found = []
        specs = (
            ("home/", "trunk-home", trunk_api.HOME, "frag"),
            ("tile/", "tile", discovery.TILE, "cid"),
            ("mbox/", "mailbox", discovery.MBOX, "owner_pid"),
            ("blob/", "blob", BLOB, "cid"),
        )
        for prefix, kind, schema, field in specs:
            rows, _rev = self.store.range_prefix(self.p.key(prefix))
            for row in rows:
                try:
                    body = schema.decode(row.value)
                except DynError:
                    continue
                if peer in body["replicas"]:
                    ident = body[field]
                    found.append({"kind": kind, "object_id": ident.hex() if isinstance(ident, bytes) else str(ident)})
        rows, _rev = self.store.range_prefix(self.p.key("move/"))
        for row in rows:
            try:
                body = MOVE.decode(row.value)
            except DynError:
                continue
            if body["stage"] not in TERMINAL and (peer in body["source_set"] or peer in body["target_set"]):
                found.append({"kind": "move", "object_id": body["move_id"]})
        return found

    def finish_leave(self, registry, peer, *, leave_id):
        peer = bytes(peer)
        if self.obligations(peer):
            return T.Outcome(D.REFUSED_STATE, detail="obligations remain")
        return registry.gone(peer, leave_id=leave_id, proof=no_obligation_proof(peer), reason="leave")

    def fail_relay(self, peer, *, incident_for, repair=None):
        """T-38 for every object on a dead relay, then a repair move when given.

        ``repair`` is a callable ``(kind, object_id, row) -> prepare kwargs``
        or None. Capacity refusals stay on the degraded row and queue.
        """
        peer = bytes(peer)
        outs = []
        for item in self.obligations(peer):
            if item["kind"] == "move":
                continue
            incident = incident_for(item["kind"], item["object_id"])
            out = self.note_death(kind=item["kind"], object_id=item["object_id"], dead_peer=peer, incident_id=incident)
            outs.append(out)
            if repair is None or out.status not in (D.OK, D.IDEMPOTENT_REPLAY):
                continue
            kwargs = repair(item["kind"], item["object_id"])
            prepared = self.prepare(**kwargs)
            outs.append(prepared)
            if prepared.status == D.REFUSED_CAPACITY:
                self.queue_repair(**kwargs)
        return outs

    def start_voter_replacement(self, workflow, guard, *, intent_env, add_peer_id, remove_peer_id):
        """C-RC2-5/6/10. One workflow id at a time. QuorumWorkflow is A's."""
        try:
            wf = S.QUORUM_CHANGE.decode(envelope.open_envelope(intent_env)["body"])["workflow_id"]
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        if self._voter_wf and self._voter_wf != wf:
            return T.Outcome(D.REFUSED_STATE, detail="one quorum workflow at a time")
        out = workflow.start(guard, intent_env=intent_env, add_peer_id=add_peer_id, remove_peer_id=remove_peer_id)
        if out.ok:
            self._voter_wf = wf
        return out

    def add_voter_learner(self, workflow, guard, *, workflow_id):
        if self._voter_wf != workflow_id:
            return T.Outcome(D.REFUSED_STATE, detail="workflow is not open")
        return workflow.add_learner(guard, workflow_id=workflow_id)

    def promote_voter(self, workflow, guard, **kwargs):
        if self._voter_wf != kwargs.get("workflow_id"):
            return T.Outcome(D.REFUSED_STATE, detail="workflow is not open")
        return workflow.promote(guard, **kwargs)

    def remove_voter(self, workflow, guard, **kwargs):
        # A successful removal clears the local id. The same id must still reach
        # QuorumWorkflow so its receipt can replay. A different open id refuses.
        wf_id = kwargs.get("workflow_id")
        if self._voter_wf not in (None, wf_id):
            return T.Outcome(D.REFUSED_STATE, detail="workflow is not open")
        out = workflow.remove(guard, **kwargs)
        if out.ok:
            self._voter_wf = None
        return out

    # -- internals -----------------------------------------------------------------

    def _window(self):
        if "replay_window_keys" in self.ro:
            return self.ro["replay_window_keys"]
        return self.limits["replay_window_keys"]

    def _scope(self, kind, object_id):
        return T.q_key("placement", kind, object_id)

    def _resolve(self, kid):
        return self._kids.get(kid)

    def _remember(self, cid, raw):
        self.local_blobs[cid] = raw
        if hasattr(self.replicas, "put_blob"):
            self.replicas.put_blob(cid, raw)

    def _read_blob(self, cid):
        raw = self.read_blob(cid) if self.read_blob else None
        if raw is None:
            raw = self.local_blobs.get(cid)
        if raw is None and hasattr(self.replicas, "get_blob"):
            raw = self.replicas.get_blob(cid)
        if raw is None:
            raise T.Refuse(D.REFUSED_RECEIPT, "blob unavailable")
        return raw

    def _committed(self, q, payload):
        """Receipt for ``q`` when one already exists. ``None`` when the q is new."""
        row, _rev = T.get_receipt(self.store, self.p, q)
        if row is None:
            return None
        rec = S.OPERATION_RECEIPT.decode(row.value)
        if rec["payload_hash"] == T.payload_hash(payload):
            return T.Outcome(D.IDEMPOTENT_REPLAY, row.mod_revision, rec["result"], rec)
        return T.Outcome(D.PAYLOAD_FORK, row.mod_revision, rec["result"], rec, "same q, different payload hash")

    def _effect(self, scope, q, payload, suffixes, build):
        phash = T.payload_hash(payload)
        index = S.rest("replay", "index", scope)

        def wrapped(r):
            tx = T.Txn(self.p).lineage(self.binding).policy(r.get("policy")).leader(self.leader, service="placement")
            build(tx, r)
            tx.charge_replay(scope, r.get(index), live_window=self._window(), source_lineage=self.binding["lineage_id"])
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        try:
            return T.commit(
                self.store,
                self.p,
                q=q,
                phash=phash,
                read_suffixes=[*suffixes, index, "policy"],
                build=wrapped,
                attempts=1,
                retry_min_ms=self.limits["cas_retry_min_ms"],
                retry_max_ms=self.limits["cas_retry_max_ms"],
            )
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))

    def _object(self, r, kind, object_id):
        key = object_suffix(kind, object_id)
        if self.p.key(key) not in r.rows:
            raise T.Refuse(D.RETRY_UNAVAILABLE, "object was not read")
        row = r.get(key)
        if row is None:
            raise T.Refuse(D.REFUSED_STATE, "object absent")
        body = decode_object(kind, row.value)
        self._length(body)
        return body

    def _length(self, row):
        n = len(row["replicas"])
        if n == 0:
            if "primary" in row or not row.get("loss_incident_id"):
                raise T.Refuse(D.RECORD_REJECTED, "quarantine shape")
        elif n == 1:
            if not (row["degraded"] and row["single_copy"]) or row.get("loss_incident_id"):
                raise T.Refuse(D.RECORD_REJECTED, "single replica shape")
        elif n in (2, 3):
            if row["degraded"] or row["single_copy"] or row.get("loss_incident_id"):
                raise T.Refuse(D.RECORD_REJECTED, "healthy replica shape")
            if not self.single_region and len(set(row["failure_domains"])) != n:
                raise T.Refuse(D.RECORD_REJECTED, "failure domains")
        else:
            raise T.Refuse(D.RECORD_REJECTED, "replica length")
        if row.get("primary") is not None and row.get("primary") not in row["replicas"]:
            raise T.Refuse(D.RECORD_REJECTED, "primary")

    def _prefetch_index(self, kind, object_id, added):
        index_key = S.rest("current-move", kind, object_id)
        name = object_suffix(kind, object_id)
        read = T.read(self.store, self.p, [index_key, name])
        index = read.decoded(index_key, CURRENT)
        old = None if index is None else S.rest("move", index["move_id"])
        body = decode_object(kind, read.get(name).value) if read.get(name) else {"replicas": []}
        peers = cbor.sorted_set(list(body["replicas"]) + list(added))
        return index_key, old, peers

    def _pin_index(self, tx, r, kind, object_id, move_id, attempt, old_key):
        index_key = S.rest("current-move", kind, object_id)
        index = r.decoded(index_key, CURRENT)
        if index is None:
            tx.absent(index_key)
            if attempt != 1:
                raise T.Refuse(D.REFUSED_ATTEMPT, "first attempt is 1")
            return 0, 1
        tx.row(index_key, r.get(index_key))
        if old_key is None or self.p.key(old_key) not in r.rows:
            raise T.Refuse(D.RETRY_UNAVAILABLE, "prior move was not read")
        prior = r.decoded(old_key, MOVE)
        tx.row(old_key, r.get(old_key))
        if prior is None or prior["stage"] not in TERMINAL:
            raise T.Refuse(D.REFUSED_STATE, "object already has a move")
        if attempt != prior["attempt"] + 1:
            raise T.Refuse(D.REFUSED_ATTEMPT, "attempt must follow the terminal move")
        if prior["move_id"] == move_id:
            raise T.Refuse(D.REFUSED_STATE, "move id is already terminal")
        return prior["gate_generation"], index["term"] + 1

    def _prefetch_move(self, move_id):
        key = S.rest("move", move_id)
        read = T.read(self.store, self.p, [key])
        move = read.decoded(key, MOVE)
        if move is None:
            return None, None
        obj_read = T.read(self.store, self.p, [object_suffix(move["kind"], move["object_id"])])
        obj = decode_object(move["kind"], obj_read.get(object_suffix(move["kind"], move["object_id"])).value)
        return move, obj

    def _pin_move(self, tx, r, move_id, stage):
        key = S.rest("move", move_id)
        move = r.decoded(key, MOVE)
        if move is None or move["stage"] != stage:
            raise T.Refuse(D.REFUSED_STATE, f"move is not {stage}")
        index_key = S.rest("current-move", move["kind"], move["object_id"])
        index = r.decoded(index_key, CURRENT)
        if index is None or index["move_id"] != move_id:
            raise T.Refuse(D.REFUSED_STATE, "current-move does not name this move")
        tx.row(key, r.get(key)).row(index_key, r.get(index_key))
        return move

    def _source_order(self, obj, move):
        return [p for p in obj["replicas"] if p in move["source_set"]]

    def _activation_peers(self, obj, move):
        added = [p for p in move["target_set"] if p not in obj["replicas"]]
        added = cbor.sorted_set(added)
        peers = list(obj["replicas"]) + list(added)
        domains = list(obj["failure_domains"]) + [self._domain_of(p, move, obj) for p in added]
        return peers, domains

    def _domain_of(self, peer, move, obj):
        if peer in obj["replicas"]:
            return obj["failure_domains"][obj["replicas"].index(peer)]
        # The target domain is not on the move row. Callers put it on the
        # receipt, and activation checks the receipt's failure_domains.
        return None

    def _loads(self, tx, r, peers, delta):
        cap = self.limits["placement_moves_per_relay"]
        for peer in cbor.sorted_set(list(peers)):
            key = S.rest("load", peer)
            if self.p.key(key) not in r.rows:
                raise T.Refuse(D.RETRY_UNAVAILABLE, "load row was not read")
            cur = r.decoded(key, LOAD)
            tx.row(key, r.get(key))
            active = (0 if cur is None else cur["active"]) + delta
            if active < 0:
                raise T.Refuse(D.REFUSED_STATE, "load underflow")
            if active > cap:
                raise T.Refuse(D.REFUSED_CAPACITY, "N-35")
            term = 1 if cur is None else cur["term"] + 1
            tx.put(key, LOAD.encode({"v": 1, "peer_id": peer, "active": active, "term": term}))

    def _check_copy(self, tx, r, peer):
        key = S.rest("relay-copy", peer)
        if self.p.key(key) not in r.rows or r.get(key) is None:
            raise T.Refuse(D.REFUSED_RECEIPT, "relay-copy missing")
        copy = P.SOURCE_COPY.decode(r.get(key).value)
        if copy["copy_kind"] != "relay" or copy["source_domain"] != "relays" or copy["source_partition"] != "0":
            raise T.Refuse(D.REFUSED_RECEIPT, "relay-copy")
        if copy["source_lineage"] != self.binding["lineage_id"]:
            raise T.Refuse(D.REFUSED_BINDING, "relay-copy lineage")
        raw = self._read_blob(copy["payload_cid"])
        if _sha(raw) != copy["payload_digest"] or ids.cid(raw) != copy["payload_cid"]:
            raise T.Refuse(D.REFUSED_DIGEST, "relay-copy payload")
        # E and R0 hash decision_digest differently. Payload bytes are the check.
        rec = cbor.decode(raw)
        if rec.get("peer_id") != peer:
            raise T.Refuse(D.REFUSED_RECEIPT, "relay-copy peer")
        tx.row(key, r.get(key))
        return rec

    def _check_vector(self, move, vector):
        streams = {}
        for peer in list(move["source_set"]) + list(move["target_set"]):
            _s, _d, rows = self.replicas.read_move(peer, move["move_id"])
            for raw, _fork in rows:
                parsed = MAIL_ROW.decode(raw)
                streams.setdefault(parsed["stream_id"], set()).add(parsed["seq"])
        named = {e["stream_id"]: e["seq"] for e in vector}
        for stream, seqs in streams.items():
            if stream not in named or named[stream] < max(seqs):
                raise T.Refuse(D.REFUSED_STATE, "cut omits a copied stream")
        for entry in vector:
            if entry["stream_id"] not in streams and entry["seq"] != 0:
                raise T.Refuse(D.REFUSED_STATE, "empty stream must be seq 0")

    def _snapshot_digest(self, move, peer):
        if peer is None:
            raise T.Refuse(D.REFUSED_STATE, "no replica")
        snap, delta, _rows = self.replicas.read_move(peer, move["move_id"])
        if ids.cid(snap) != move["snapshot_cid"] or _sha(delta) != move["delta_digest"]:
            raise T.Refuse(D.REFUSED_DIGEST, "copied bytes drifted")
        return _sha(snap)

    def _check_receipt_set(self, tx, r, key, receipt_digest, *, kind, move, peers, domains, expected_effect, state_digest, record, single_copy, degraded):
        if self.p.key(key) not in r.rows or r.get(key) is None:
            raise T.Refuse(D.REFUSED_RECEIPT, "receipt set missing")
        raw = r.get(key).value
        if _sha(raw) != bytes(receipt_digest):
            raise T.Refuse(D.REFUSED_DIGEST, "receipt digest")
        body = RECEIPT_SET.decode(raw)
        if S.binding_of(body) != S.binding_of(self.binding):
            raise T.Refuse(D.REFUSED_BINDING, "receipt binding")
        if body["object_kind"] != kind or body["object_id"] != move["move_id"] or body["attempt_id"] != str(move["attempt"]):
            raise T.Refuse(D.REFUSED_RECEIPT, "receipt names another move")
        signed_n = len(body["receipt_bytes"])
        if (
            body["count"] != signed_n
            or len(body["replica_ids"]) != signed_n
            or len(body["failure_domains"]) != signed_n
            or signed_n != len(peers)
            or list(body["replica_ids"]) != list(peers)
            or list(body["failure_domains"]) != list(domains)
        ):
            raise T.Refuse(D.REFUSED_RECEIPT, "receipt coverage")
        if body["single_copy"] != bool(single_copy):
            raise T.Refuse(D.REFUSED_RECEIPT, "single_copy flag")
        if single_copy:
            if body.get("degraded_decision_digest") != degraded or len(peers) != 1:
                raise T.Refuse(D.REFUSED_RECEIPT, "degraded receipt")
        elif body["count"] < 2 or len(set(domains)) < 2 and not self.single_region:
            raise T.Refuse(D.REFUSED_RECEIPT, "two domains required")
        if body["cid"] != ids.cid(cbor.encode(body["receipt_bytes"])) or body["state_digest"] != state_digest:
            raise T.Refuse(D.REFUSED_DIGEST, "receipt cid or state digest")
        effects = []
        for env, peer, domain in zip(body["receipt_bytes"], peers, domains):
            try:
                verified = envelope.verify(record, env, self._resolve)
            except DynError as exc:
                raise T.Refuse(D.REFUSED_RECEIPT, str(exc)) from None
            if ids.peer_id(verified.signer_pubkey) != peer:
                raise T.Refuse(D.REFUSED_RECEIPT, "signer")
            if S.binding_of(verified.body) != S.binding_of(self.binding):
                raise T.Refuse(D.REFUSED_BINDING, "receipt signer context")
            if record == "catchup-receipt":
                signed = CATCHUP.validate(verified.body)
                if signed["replica"] != peer or catchup_effect(signed) != expected_effect:
                    raise T.Refuse(D.REFUSED_DIGEST, "catchup effect")
                self._check_readback(move, peer, signed["readback_digest"], signed)
                effects.append(catchup_effect(signed))
            else:
                signed = DURABILITY.validate(verified.body)
                if signed["object_id"] != move["move_id"] or signed["attempt_id"] != str(move["attempt"]):
                    raise T.Refuse(D.REFUSED_RECEIPT, "durability names another move")
                if signed["replica"] != peer or signed["failure_domain"] != domain or signed["fsync"] is not True:
                    raise T.Refuse(D.REFUSED_RECEIPT, "durability body")
                if signed["effect"] != expected_effect:
                    raise T.Refuse(D.REFUSED_DIGEST, "durability effect")
                payload = attested_bytes(*self.replicas.read_move(peer, move["move_id"])[:2])
                if signed["bytes_cid"] != ids.cid(payload) or signed["readback_digest"] != _sha(payload):
                    raise T.Refuse(D.REFUSED_DIGEST, "durability readback")
                self._staged_rows_cover(move, peer)
                effects.append(signed["effect"])
        if body["effect_input_digest"] != _sha(cbor.encode(effects)):
            raise T.Refuse(D.REFUSED_DIGEST, "effect input")
        tx.row(key, r.get(key))
        return body

    def _check_readback(self, move, peer, readback, signed):
        snap, delta, _rows = self.replicas.read_move(peer, move["move_id"])
        if signed["snapshot_digest"] != _sha(snap) or signed["delta_digest"] != _sha(delta):
            raise T.Refuse(D.REFUSED_DIGEST, "catchup digests")
        if readback != _sha(attested_bytes(snap, delta)):
            raise T.Refuse(D.REFUSED_DIGEST, "catchup readback")
        if signed["cut_vector_digest"] != move["cut_vector_digest"] or signed["catalog_digest"] != move["catalog_digest"]:
            raise T.Refuse(D.REFUSED_DIGEST, "catchup catalog")
        if signed["cursor_digest"] != move["cursor_digest"] or signed["dedup_digest"] != move["dedup_digest"]:
            raise T.Refuse(D.REFUSED_DIGEST, "catchup cursor")
        self._staged_rows_cover(move, peer)

    def _staged_rows_cover(self, move, peer):
        """A mailbox cut is not met by snapshot bytes alone."""
        if move["kind"] != "mailbox" or "cut_vector" not in move:
            return
        _snap, _delta, rows = self.replicas.read_move(peer, move["move_id"])
        raws = [raw for raw, _fork in rows]
        if self._dedup_digest(raws) != move["dedup_digest"]:
            raise T.Refuse(D.REFUSED_DIGEST, "staged rows lost the cut")

    def _peer_order(self, obj, move, kind):
        if kind == "cut":
            return [p for p in obj["replicas"] if p in set(move["source_set"])]
        added = [p for p in cbor.sorted_set(list(move["target_set"])) if p not in obj["replicas"]]
        return list(obj["replicas"]) + added

    def _domain_now(self, obj, peer):
        if peer in obj["replicas"]:
            return obj["failure_domains"][obj["replicas"].index(peer)]
        rec = self._relay_record(peer)
        if rec is None:
            raise T.Refuse(D.REFUSED_RECEIPT, "target relay-copy missing")
        return rec["failure_domain"]

    def _domains_for(self, tx, r, peers, obj):
        domains = []
        for peer in peers:
            if peer in obj["replicas"]:
                domains.append(obj["failure_domains"][obj["replicas"].index(peer)])
            else:
                domains.append(self._check_copy(tx, r, peer)["failure_domain"])
        return domains

    def _relay_record(self, peer):
        row, _rev = self.store.get(self.p.key(S.rest("relay-copy", peer)))
        if row is None:
            return None
        copy = P.SOURCE_COPY.decode(row.value)
        raw = self._read_blob(copy["payload_cid"])
        return cbor.decode(raw)

    def _advance_receipt(self, move_id, stage, nxt, kind, record, receipt_digest, q, activate=False):
        move, obj = self._prefetch_move(move_id)
        if move is None:
            return T.Outcome(D.REFUSED_STATE, detail="no move")
        peers = self._peer_order(obj, move, kind)
        key = S.rest("receipt", kind, move_id, move["attempt"])
        suffixes = [
            S.rest("move", move_id),
            S.rest("current-move", move["kind"], move["object_id"]),
            object_suffix(move["kind"], move["object_id"]),
            key,
            *[S.rest("relay-copy", p) for p in peers],
        ]
        if activate and move["kind"] == "mailbox":
            suffixes.append(S.rest("mcatalog", move["object_id"]))
        payload = {"move_id": move_id, "receipt_digest": receipt_digest, "stage": nxt}

        def build(tx, r):
            current = self._pin_move(tx, r, move_id, stage)
            if self.now_ms() > current["deadline_unix_ms"]:
                raise T.Refuse(D.REFUSED_DEADLINE, "cut deadline")
            row = self._object(r, current["kind"], current["object_id"])
            use_peers = self._peer_order(row, current, kind)
            use_domains = self._domains_for(tx, r, use_peers, row)
            snap_d = self._snapshot_digest(current, use_peers[0])
            state = _sha(cbor.encode(current["cut_vector"]))
            if activate:
                expected = activate_effect(current, snapshot_digest=snap_d)
            else:
                expected = {
                    "move_id": current["move_id"],
                    "attempt": current["attempt"],
                    "old_epoch": current["old_epoch"],
                    "new_epoch": current["new_epoch"],
                    "cut_vector_digest": current["cut_vector_digest"],
                    "catalog_digest": current["catalog_digest"],
                    "snapshot_digest": snap_d,
                    "delta_digest": current["delta_digest"],
                    "cursor_digest": current["cursor_digest"],
                    "dedup_digest": current["dedup_digest"],
                }
            body = self._check_receipt_set(
                tx, r, key, receipt_digest, kind=kind, move=current, peers=use_peers, domains=use_domains,
                expected_effect=expected, state_digest=state, record=record, single_copy=False, degraded=None,
            )
            updated = dict(
                current, stage=nxt, term=current["term"] + 1,
                receipt_set_cid=ids.cid(r.get(key).value),
                receipt_set_digest=_sha(r.get(key).value),
                receipt_set_count=body["count"],
            )
            tx.put(S.rest("move", move_id), MOVE.encode(updated))
            if activate:
                self._activate_row(tx, r, current, use_peers)
            else:
                tx.row(object_suffix(current["kind"], current["object_id"]), r.get(object_suffix(current["kind"], current["object_id"])))

        out = self._effect(self._scope(move["kind"], move["object_id"]), q, payload, suffixes, build)
        # Live bytes change only after the activation receipt exists. A refused
        # CAS must not replace a tail that arrived during the copy.
        if activate and out.ok:
            # The committing call may replace a leftover snapshot. A replay must not.
            self._publish_move(move_id, replace=out.status == D.OK)
        return out

    def _activate_row(self, tx, r, move, peers):
        key = S.rest("receipt", "activate", move["move_id"], move["attempt"])
        receipt = RECEIPT_SET.decode(r.get(key).value)
        domains = list(receipt["failure_domains"])
        if domains != self._domains_for(tx, r, peers, self._object(r, move["kind"], move["object_id"])):
            raise T.Refuse(D.REFUSED_RECEIPT, "activation domains")
        if len(peers) > self.limits["copy_overlap_max"] or len(peers) < self.limits["normal_replicas_min"]:
            raise T.Refuse(D.REFUSED_CAPACITY, "activation width")
        row = self._object(r, move["kind"], move["object_id"])
        if row["epoch"] != move["old_epoch"]:
            raise T.Refuse(D.REFUSED_EPOCH, "row epoch moved")
        primary = row.get("primary") if row.get("primary") in peers else peers[0]
        # [DECISION] A4-13 clears degraded and single_copy when the activated
        # set has at least two verified replicas. That outranks copying the
        # move's single_copy flag onto the row.
        updated = dict(row)
        updated.update(
            epoch=move["new_epoch"],
            replicas=list(peers),
            failure_domains=domains,
            primary=primary,
            degraded=False,
            single_copy=False,
        )
        updated.pop("loss_incident_id", None)
        if move["kind"] == "trunk-home" and "open_round" in row:
            # Do not clear the round. F's freeze would stay OPEN with no home pointer.
            raise T.Refuse(D.REFUSED_STATE, "activation requires no open round")
        name = object_suffix(move["kind"], move["object_id"])
        tx.row(name, r.get(name))
        tx.put(name, encode_object(move["kind"], updated))
        if move["kind"] == "mailbox":
            catalog = self.replicas.read_named(peers[0], move["move_id"], "catalog")
            if _sha(catalog) != move["catalog_digest"]:
                raise T.Refuse(D.REFUSED_DIGEST, "catalog readback")
            cat_key = S.rest("mcatalog", move["object_id"])
            prior_cat = r.decoded(cat_key, STREAM_CATALOG)
            # E's rule is term + 1 when the catalog changes. The first row is 1.
            # Q-E-3: publication.py is not edited; this is the placement write.
            tx.row(cat_key, r.get(cat_key))
            tx.put(cat_key, STREAM_CATALOG.encode({
                "v": 1,
                "term": 1 if prior_cat is None else prior_cat["term"] + 1,
                "owner_pid": move["object_id"],
                "epoch": move["new_epoch"],
                "catalog_cid": ids.cid(catalog),
                "catalog_digest": _sha(catalog),
                "stream_count": len(cbor.decode(catalog)),
            }))

    def _publish_move(self, move_id, *, replace):
        move, obj = self._prefetch_move(move_id)
        if move is None or obj is None:
            return
        name = object_suffix(move["kind"], move["object_id"])
        for peer in obj["replicas"]:
            self.replicas.publish(peer, move_id, name, replace=replace)

    def _replay_proven(self, kind, object_id, incident_id, *, empty, dead_peer):
        """Receipt at the epoch named by a matching failure or loss proof.

        ``None`` when the proof is absent, does not match, or has no receipt yet.
        A proof written ahead of a refused attempt must not hide the live call.
        """
        old_epoch = self._proof_epoch(
            kind, object_id, incident_id, empty=empty, dead_peer=dead_peer,
        )
        if old_epoch is None:
            return None
        payload = self._loss_payload(
            kind, object_id, incident_id, old_epoch, empty=empty, dead_peer=dead_peer,
        )
        q = self._loss_q(kind, object_id, old_epoch, incident_id, empty=empty, dead_peer=dead_peer)
        return self._committed(q, payload)

    def _replay_settled(self, kind, object_id, row, incident_id, *, empty, dead_peer):
        """Receipt for an effect whose row no longer shows the pre-image.

        The matching proof wins. When that proof is gone, the immediate retry
        probes ``row.epoch - 1``. A later epoch bump without the proof cannot
        be recovered from this fallback.
        """
        proven = self._replay_proven(
            kind, object_id, incident_id, empty=empty, dead_peer=dead_peer,
        )
        if proven is not None:
            return proven
        if row["epoch"] < 1:
            return None
        old_epoch = row["epoch"] - 1
        payload = self._loss_payload(
            kind, object_id, incident_id, old_epoch, empty=empty, dead_peer=dead_peer,
        )
        q = self._loss_q(kind, object_id, old_epoch, incident_id, empty=empty, dead_peer=dead_peer)
        return self._committed(q, payload)

    def _proof_epoch(self, kind, object_id, incident_id, *, empty, dead_peer):
        """Epoch field of the matching failure or loss proof, or ``None``."""
        key = S.rest("loss" if empty else "failure", incident_id)
        row, _rev = self.store.get(self.p.key(key))
        if row is None:
            return None
        try:
            if empty:
                body = LOSS_PROOF.decode(row.value)
                missing = list(body["missing"])
                digest = loss_proof_digest(incident_id, kind, object_id, body["epoch"], missing)
                matched = (
                    body["object_kind"] == kind
                    and body["object_id"] == object_id
                    and body["incident_id"] == incident_id
                    and body["reason"] == "double-loss"
                    and body["decision_digest"] == digest
                )
            else:
                body = FAILURE_PROOF.decode(row.value)
                digest = failure_proof_digest(
                    incident_id, dead_peer, kind, object_id, body["epoch"],
                )
                matched = (
                    dead_peer is not None
                    and body["peer_id"] == bytes(dead_peer)
                    and body["object_kind"] == kind
                    and body["object_id"] == object_id
                    and body["incident_id"] == incident_id
                    and body["reason"] == "death"
                    and body["source"] == "relay-fence"
                    and body["decision_digest"] == digest
                )
        except (DynError, TypeError, ValueError, KeyError):
            return None
        if not matched:
            return None
        return int(body["epoch"])

    def _loss_payload(self, kind, object_id, incident_id, old_epoch, *, empty, dead_peer):
        payload = {
            "kind": kind,
            "object_id": object_id,
            "incident_id": incident_id,
            "empty": bool(empty),
            "old_epoch": int(old_epoch),
        }
        if dead_peer is not None:
            payload["dead"] = bytes(dead_peer).hex()
        return payload

    def _loss_q(self, kind, object_id, old_epoch, incident_id, *, empty, dead_peer):
        if empty:
            return T.q_key("double-loss", kind, object_id, int(old_epoch), incident_id)
        return T.q_key("death", kind, object_id, int(old_epoch), bytes(dead_peer).hex(), incident_id)

    def _loss_suffixes(self, kind, object_id, incident_id, old_epoch, *, empty):
        name = object_suffix(kind, object_id)
        index_key = S.rest("current-move", kind, object_id)
        proof_key = S.rest("loss" if empty else "failure", incident_id)
        pre = T.read(self.store, self.p, [name, index_key])
        raw = pre.get(name)
        if raw is None:
            return None
        row = decode_object(kind, raw.value)
        index = pre.decoded(index_key, CURRENT)
        suffixes = [name, S.rest("alarm", incident_id), index_key, proof_key]
        suffixes.extend(S.rest("relay-copy", peer) for peer in row["replicas"])
        if index is not None:
            move_key = S.rest("move", index["move_id"])
            suffixes.append(move_key)
            move = T.read(self.store, self.p, [move_key]).decoded(move_key, MOVE)
            if move is not None and move["stage"] not in TERMINAL:
                union = cbor.sorted_set(list(move["source_set"]) + list(move["target_set"]))
                suffixes.extend(S.rest("load", peer) for peer in union)
        if kind == "trunk-home":
            frag = int(object_id)
            suffixes.append(S.rest("trunk-head", frag))
            suffixes.append(S.rest("double-loss-proof" if empty else "death-proof", frag, old_epoch))
            if "open_round" in row:
                version = row["open_round"]
                suffixes.extend([
                    S.rest("freeze", frag, version),
                    S.rest("round", frag, version),
                    S.rest("root", "round", frag, version),
                ])
            else:
                head_key = S.rest("trunk-head", frag)
                head = T.read(self.store, self.p, [head_key]).decoded(head_key, trunk_api.HEAD)
                if head is not None:
                    suffixes.extend([
                        S.rest("freeze", frag, head["version"]),
                        S.rest("round", frag, head["version"]),
                    ])
        seen = []
        for item in suffixes:
            if item not in seen:
                seen.append(item)
        return seen

    def _loss(self, kind, object_id, dead_peer, incident_id, *, empty, head_bytes, old_epoch):
        suffixes = self._loss_suffixes(kind, object_id, incident_id, old_epoch, empty=empty)
        if suffixes is None:
            return T.Outcome(D.REFUSED_STATE, detail="object absent")
        payload = self._loss_payload(
            kind, object_id, incident_id, old_epoch, empty=empty, dead_peer=dead_peer,
        )
        name = object_suffix(kind, object_id)

        def build(tx, r):
            row = self._object(r, kind, object_id)
            if row["epoch"] != old_epoch:
                raise T.Refuse(D.REFUSED_EPOCH, "row epoch moved")
            if empty:
                if row.get("loss_incident_id"):
                    raise T.Refuse(D.REFUSED_FROZEN, "already quarantined")
                self._fence_copies(tx, r, list(row["replicas"]), double=True)
                self._check_loss_proof(tx, r, incident_id, kind, object_id, old_epoch, list(row["replicas"]))
                updated = dict(
                    row, epoch=row["epoch"] + 1, replicas=[], failure_domains=[],
                    degraded=False, single_copy=False, loss_incident_id=incident_id,
                )
                updated.pop("primary", None)
                updated.pop("open_round", None)
            else:
                if dead_peer not in row["replicas"]:
                    raise T.Refuse(D.REFUSED_STATE, "peer is not a replica")
                if len(row["replicas"]) == 1:
                    raise T.Refuse(D.REFUSED_STATE, "the survivor is already alone; T-61")
                dead = self._check_copy(tx, r, dead_peer)
                self._dead_projection(dead)
                kept = [(peer, domain) for peer, domain in zip(row["replicas"], row["failure_domains"]) if peer != dead_peer]
                for peer, _domain in kept:
                    survivor = self._check_copy(tx, r, peer)
                    if survivor.get("status") != "active":
                        raise T.Refuse(D.REFUSED_STATE, "survivor projection is not active")
                self._check_failure_proof(tx, r, incident_id, dead_peer, kind, object_id, old_epoch)
                alone = len(kept) == 1
                primary = row.get("primary")
                if primary not in [peer for peer, _domain in kept]:
                    primary = kept[0][0]
                updated = dict(
                    row, epoch=row["epoch"] + 1,
                    replicas=[peer for peer, _domain in kept],
                    failure_domains=[domain for _peer, domain in kept],
                    primary=primary, degraded=alone, single_copy=alone,
                )
                updated.pop("loss_incident_id", None)
            self._supersede_open_move(tx, r, kind, object_id)
            proof_body = None
            head_digest = _sha(head_bytes if head_bytes is not None else r.get(name).value)
            if kind == "trunk-home":
                proof_body, head_digest = self._trunk_arm(tx, r, row, updated, incident_id, empty)
            self._length(updated)
            alarm = self._alarm(incident_id, "double-loss" if empty else "degraded", head_digest, kind, object_id)
            tx.row(name, r.get(name))
            tx.absent(S.rest("alarm", incident_id))
            tx.put(name, encode_object(kind, updated))
            tx.put(S.rest("alarm", incident_id), ALARM.encode(alarm))
            if proof_body is not None:
                tx.put(proof_body[0], proof_body[1])

        q = self._loss_q(kind, object_id, old_epoch, incident_id, empty=empty, dead_peer=dead_peer)
        return self._effect(self._scope(kind, object_id), q, payload, suffixes, build)

    def _dead_projection(self, rec):
        """T-38's dead peer and every replica T-61 fences.

        [DECISION] The T-38 row names F(deadrelay). C-10 defines only
        F(pid, inc), on the members partition. ``fence/relay/<hex>`` lives
        on relays/0, and a placement transaction cannot compare it (A0-01).
        RelayRecord carries no fence reason while status is draining, so a
        draining copy is still a planned removal. The fenced state this
        partition can see is status ``gone`` and ``gone_reason`` ``death``,
        which ``Registry.gone`` writes onto the record the runtime projects.
        Ask Q-R0-5 to stamp ``death`` at drain time, and Q-C-1 for a
        placement-local death fence. Survivors are not passed here.
        """
        status = rec.get("status")
        reason = rec.get("gone_reason")
        if status == "active":
            if reason is not None:
                raise T.Refuse(D.REFUSED_STATE, "active relay carries a removal reason")
            return
        if status == "gone" and reason == "death":
            return
        if status == "draining" or reason in ("drain", "leave"):
            raise T.Refuse(D.REFUSED_STATE, "planned removal does not enter degraded")
        raise T.Refuse(D.REFUSED_STATE, "dead relay projection is not a death fence")

    def _fence_copies(self, tx, r, peers, *, double):
        for peer in peers:
            self._dead_projection(self._check_copy(tx, r, peer))
        del double

    def _check_failure_proof(self, tx, r, incident_id, peer, kind, object_id, epoch):
        key = S.rest("failure", incident_id)
        if self.p.key(key) not in r.rows:
            raise T.Refuse(D.RETRY_UNAVAILABLE, "failure proof was not read")
        row = r.get(key)
        if row is None:
            raise T.Refuse(D.REFUSED_RECEIPT, "failure proof missing")
        body = FAILURE_PROOF.decode(row.value)
        tx.row(key, row)
        digest = failure_proof_digest(incident_id, peer, kind, object_id, epoch)
        if (
            body["peer_id"] != bytes(peer)
            or body["object_kind"] != kind
            or body["object_id"] != object_id
            or body["epoch"] != epoch
            or body["incident_id"] != incident_id
            or body["reason"] != "death"
            or body["source"] != "relay-fence"
            or body["decision_digest"] != digest
        ):
            raise T.Refuse(D.REFUSED_RECEIPT, "failure proof")

    def _check_loss_proof(self, tx, r, incident_id, kind, object_id, epoch, missing):
        key = S.rest("loss", incident_id)
        if self.p.key(key) not in r.rows:
            raise T.Refuse(D.RETRY_UNAVAILABLE, "loss proof was not read")
        row = r.get(key)
        if row is None:
            raise T.Refuse(D.REFUSED_RECEIPT, "loss proof missing")
        body = LOSS_PROOF.decode(row.value)
        tx.row(key, row)
        wanted = cbor.sorted_set([bytes(peer) for peer in missing])
        digest = loss_proof_digest(incident_id, kind, object_id, epoch, wanted)
        if (
            body["object_kind"] != kind
            or body["object_id"] != object_id
            or body["epoch"] != epoch
            or body["incident_id"] != incident_id
            or body["reason"] != "double-loss"
            or list(body["missing"]) != list(wanted)
            or body["decision_digest"] != digest
        ):
            raise T.Refuse(D.REFUSED_RECEIPT, "loss proof")

    def _supersede_open_move(self, tx, r, kind, object_id):
        """Abort or close the open move in this same success set. No second receipt."""
        index_key = S.rest("current-move", kind, object_id)
        index = r.decoded(index_key, CURRENT)
        tx.row(index_key, r.get(index_key))
        if index is None:
            return None
        move_key = S.rest("move", index["move_id"])
        if self.p.key(move_key) not in r.rows:
            raise T.Refuse(D.RETRY_UNAVAILABLE, "move was not read")
        named = r.decoded(move_key, MOVE)
        tx.row(move_key, r.get(move_key))
        if named is None:
            raise T.Refuse(D.REFUSED_STATE, "current-move names nothing")
        if named["stage"] in TERMINAL:
            return named
        union = cbor.sorted_set(list(named["source_set"]) + list(named["target_set"]))
        self._loads(tx, r, union, -1)
        if named["stage"] == "ACTIVATED":
            updated = dict(named, stage="DONE", term=named["term"] + 1)
        elif named["stage"] in ("COPYING", "CUT", "READY"):
            if named["gate_generation"] < 1:
                raise T.Refuse(D.REFUSED_STATE, "gate has no prior generation")
            updated = dict(
                named, stage="ABORTED", term=named["term"] + 1,
                gate_generation=named["gate_generation"] - 1,
            )
        else:
            raise T.Refuse(D.REFUSED_STATE, "open move")
        tx.put(move_key, MOVE.encode(updated))
        return updated

    def _trunk_arm(self, tx, r, home, updated, incident_id, empty):
        frag = home["frag"]
        old_epoch = home["epoch"]
        proof_key = S.rest("double-loss-proof" if empty else "death-proof", frag, old_epoch)
        if self.p.key(proof_key) not in r.rows:
            raise T.Refuse(D.RETRY_UNAVAILABLE, "proof key was not read")
        tx.absent(proof_key)
        decision = _sha(cbor.encode({"epoch": old_epoch, "frag": frag, "incident_id": incident_id}))
        proof = DEATH.encode({"v": 1, "frag": frag, "epoch": old_epoch, "incident_id": incident_id, "decision_digest": decision, "term": 1})
        head_key = S.rest("trunk-head", frag)
        head = r.decoded(head_key, trunk_api.HEAD) if self.p.key(head_key) in r.rows else None
        if "open_round" in home:
            version = home["open_round"]
            freeze_key, round_key = S.rest("freeze", frag, version), S.rest("round", frag, version)
            freeze = r.decoded(freeze_key, trunk_api.FREEZE)
            if freeze is None or freeze["status"] != "OPEN" or r.get(round_key) is not None:
                raise T.Refuse(D.REFUSED_STATE, "open arm needs an OPEN freeze and no outcome")
            if head is None or head["version"] + 1 != version or head["model_digest"] != freeze["base_digest"]:
                raise T.Refuse(D.REFUSED_PREDECESSOR, "head is not the freeze base")
            outcome = {
                "v": 1,
                "frag": frag,
                "version": version,
                "freeze_digest": _sha(r.get(freeze_key).value),
                "status": "NOOP",
                "reason": "death",
                "accepted_set_cid": trunk_api.EMPTY_CID,
                "accepted_set_digest": _sha(trunk_api.EMPTY),
                "accepted_count": 0,
                "excluded_set_cid": trunk_api.EMPTY_CID,
                "excluded_set_digest": _sha(trunk_api.EMPTY),
                "excluded_count": 0,
                "quorum_weight": 0,
                "actual_tokens": 0,
                "base_digest": head["model_digest"],
                "new_digest": head["model_digest"],
                "durability": "single-copy",
                "terminal": True,
                "term": 1,
            }
            raw = trunk_api.OUTCOME.encode(outcome)
            new_head = {
                "v": 1,
                "term": head["term"] + 1,
                "frag": frag,
                "version": version,
                "model_digest": head["model_digest"],
                "outcome_digest": _sha(raw),
            }
            root_key = S.rest("root", "round", frag, version)
            tx.row(freeze_key, r.get(freeze_key)).row(head_key, r.get(head_key)).absent(round_key)
            tx.put(round_key, raw)
            tx.put(freeze_key, trunk_api.FREEZE.encode(dict(freeze, status="TERMINAL", term=freeze["term"] + 1)))
            tx.put(head_key, trunk_api.HEAD.encode(new_head))
            if r.get(root_key) is None:
                bundle = cbor.encode({"freeze": r.get(freeze_key).value, "outcome": raw})
                tx.absent(root_key)
                tx.put(root_key, S.RETENTION_ROOT.encode({
                    "v": 1, "term": 1, "object": root_key.removeprefix("root/"), "root_kind": "round",
                    "cid": ids.cid(bundle), "source_decision": _sha(raw), "pin_generation": 1,
                }))
                self._remember(ids.cid(bundle), bundle)
            updated.pop("open_round", None)
            return (proof_key, proof), _sha(trunk_api.HEAD.encode(new_head))
        if head is not None and r.get(S.rest("round", frag, head["version"])) is not None:
            version = head["version"]
            freeze_key, round_key = S.rest("freeze", frag, version), S.rest("round", frag, version)
            freeze = r.decoded(freeze_key, trunk_api.FREEZE)
            outcome = r.decoded(round_key, trunk_api.OUTCOME)
            if freeze is None or freeze["status"] != "TERMINAL" or outcome is None or outcome["terminal"] is not True:
                raise T.Refuse(D.REFUSED_STATE, "terminal arm")
            tx.row(freeze_key, r.get(freeze_key)).row(round_key, r.get(round_key)).row(head_key, r.get(head_key))
            return (proof_key, proof), _sha(r.get(head_key).value)
        if head is not None and self.p.key(head_key) in r.rows and r.get(head_key) is not None:
            tx.row(head_key, r.get(head_key))
            bound = _sha(r.get(head_key).value)
        else:
            bound = _sha(r.get(S.rest("home", frag)).value)
        return (proof_key, proof), bound

    def _alarm(self, incident_id, reason, head_digest, kind, object_id):
        binding = _sha(cbor.encode({"committed_head_digest": head_digest, "incident_id": incident_id, "reason": reason}))
        evidence = _sha(cbor.encode({"incident_id": incident_id, "kind": kind, "object_id": object_id, "reason": reason}))
        return {
            "v": 1,
            "term": 1,
            "scope": f"{kind}/{object_id}",
            "reason": reason,
            "missing_cids": [],
            "incident_id": incident_id,
            "state": "OPEN",
            "first_evidence": evidence,
            "decision_binding": binding,
            "committed_head_digest": head_digest,
        }

    def _staged_dedup(self, move_id, peers):
        """Digest of the staged mailbox rows. Every peer must carry the same set."""
        digest = None
        for peer in peers:
            raws = [raw for raw, _fork in self.replicas.read_move(peer, move_id)[2]]
            one = self._dedup_digest(raws)
            if digest is None:
                digest = one
            elif one != digest:
                raise T.Refuse(D.REFUSED_DIGEST, "staged rows diverge")
        if digest is None:
            raise T.Refuse(D.REFUSED_STATE, "no staged peer")
        return digest

    def _dedup_digest(self, rows):
        items = {}
        for raw in rows:
            if not raw:
                continue
            parsed = MAIL_ROW.decode(raw)
            item = {"digest": _sha(raw), "seq": parsed["seq"], "stream_id": parsed["stream_id"]}
            items[(item["stream_id"], item["seq"], item["digest"])] = item
        ordered = cbor.sorted_iarray(list(items.values()), ("stream_id", "seq", "digest"))
        return _sha(cbor.encode(ordered))

    def _catalog_respects_forks(self, catalog, forks):
        if not forks:
            return True
        try:
            entries = cbor.decode(catalog)
        except Exception:
            return False
        blocked = {}
        for stream, seq in forks:
            blocked[stream] = min(blocked.get(stream, seq), seq)
        for entry in entries:
            if entry.get("stream_id") in blocked and entry.get("durable_seq", 0) >= blocked[entry["stream_id"]]:
                return False
        return True


def elected_service(election, run_object, *, candidate_check=None, **kwargs):
    """T-55/T-56 wrapper. The relay supplies the Election; Q does not edit it."""
    from mesh.control.services import ElectedService

    return ElectedService(
        election,
        run_object,
        lambda guard: Placement(election.store, election.binding, guard, run_object, **kwargs),
        candidate_check=candidate_check,
    )
