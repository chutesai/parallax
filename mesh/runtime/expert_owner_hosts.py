"""Expert owner slots on trusted hosts, assigned by a validator-signed map.

Why this exists.  A run that starts with zero learners has nobody to write
expert state: ownership in the base kit is fixed at genesis to identities
sealed into the run, and the ownership-epoch lane's promotion of untrusted
learners to owners is not proven.  This module is the smallest arrangement
that lets expert training happen in an open fleet: the expert WRITERS run on
hosts the operator runs, public learners only deliver evidence and pull
versions.

What is sealed, and what is not.  The sealed expert profile carries only the
switch and the number of owner slots (``MESH_EVL_OWNER_HOSTING`` =
``trusted_hosts`` and ``MESH_EVL_OWNER_HOST_SLOTS`` in the sealed
``expert_lane_config`` map).  No host key and no participant identity is
sealed.  An owner slot is a stable name for a block of experts: expert ``e``
of any layer belongs to slot ``e % slots`` and the slot's composer id (its
mailbox on the relays) is the slot number.  Which host holds a slot is
written in the OWNER HOST MAP, a record in the control store signed by the
run's sealed validator quorum.  An owner host is not a participant: it is
operator infrastructure, like a relay.

The records (all under the run's ``ownership`` partition):

``owner-hosts/live/<host key hex>``
    A host's liveness record, signed by the host key and attached to a
    control-store lease, so it disappears when the host stops renewing it.
``owner-hosts/map``
    The current map: ``{v, run_id, seq, issued_at_ms, slots: [{slot,
    host_pubkey, term}]}`` inside a validator quorum envelope.  ``term`` of a
    slot rises by one every time the slot moves; a host that lost a slot is
    fenced by its stale term.
``owner-hosts/proposal/<seq>`` and ``owner-hosts/sig/<seq>/<validator id>``
    How validators agree on the next map without any one of them holding
    more than its own key: one proposes, each signs a proposal it finds
    justified from its OWN reading of the liveness records and its OWN allow
    list of host keys, and anyone assembles the envelope once the sealed
    threshold of signatures exists.

The assigner (``python -m mesh.runtime.expert_owner_hosts assign``) runs on
each validator host with that validator's one key.  A slot moves only when
its holder has no live record (or it has no holder) and a live allowed host
exists.  Hosts are kept balanced by slot count.

Relays enforce the map: registration, mailbox polling and state publication
for a slot are accepted only from the key the map names, publication only
at the slot's current term.

What this defers: owners on learner machines (promotion, takeover between
untrusted machines) stay with the ownership-epoch lane.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.wire import cbor

DOMAIN_OWNER_HOST_MAP = b"mesh/expert/owner-host-map/v1\x00"
DOMAIN_OWNER_HOST_LIVE = b"mesh/expert/owner-host-live/v1\x00"
DOMAIN_OWNER_HOST_WRITER = b"mesh/expert/owner-host-writer/v1\x00"
WRITER_AUTH_MAGIC = b"OHW1"
MAX_SLOTS = 4096
EMPTY_HOST = b""

KEY_MAP = "owner-hosts/map"
PREFIX_LIVE = "owner-hosts/live/"
PREFIX_PROPOSAL = "owner-hosts/proposal/"
PREFIX_SIG = "owner-hosts/sig/"


PREFIX_LEASE_ENDED = "owner-hosts/lease-ended/"
ENDED_LEASES_KEPT = 4


class OwnerHostError(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = str(reason)


# --------------------------------------------------------------------- policy

def owner_hosting_policy(run_object_or_policy: Any):
    """Return the sealed expert policy when trusted owner hosting is selected, else None."""
    from mesh.runtime.legacy_expert_profile import (
        OWNER_HOSTING_TRUSTED_HOSTS,
        extract_expert_lane_policy,
    )

    try:
        pol = extract_expert_lane_policy(run_object_or_policy)
    except Exception:  # noqa: BLE001
        return None
    if getattr(pol, "owner_hosting", "") != OWNER_HOSTING_TRUSTED_HOSTS:
        return None
    slots = int(getattr(pol, "owner_host_slots", 0) or 0)
    if not 1 <= slots <= MAX_SLOTS:
        return None
    return pol


def reserved_owner_slot_end(run_object_or_policy: Any) -> int:
    """Exclusive upper bound of composer ids reserved for trusted owner slots
    (``[0, slots)``) as fixed by the sealed run object.

    Returns ``0`` when trusted owner hosting is not sealed (defaults).
    """
    pol = owner_hosting_policy(run_object_or_policy)
    if pol is None:
        return 0
    return int(pol.owner_host_slots)


def slot_of(expert_id: int, slots: int) -> int:
    return int(expert_id) % int(slots)


def slot_of_wire_key(wire_key: str, slots: int) -> int | None:
    import re

    m = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wire_key))
    if m is None:
        return None
    return slot_of(int(m.group(2)), slots)


def _partition(run_id: str):
    from mesh.control import schema as _S

    return _S.Partition(str(run_id), "ownership")


# --------------------------------------------------------------- map records

@dataclass(frozen=True)
class OwnerHostMap:
    run_id: str
    seq: int
    issued_at_ms: int
    holders: tuple[bytes, ...]   # per slot: 32-byte host key or b"" (nobody)
    terms: tuple[int, ...]       # per slot
    mod_revision: int = 0

    @property
    def slots(self) -> int:
        return len(self.holders)

    def holder(self, slot: int) -> tuple[bytes, int]:
        if not 0 <= int(slot) < len(self.holders):
            return EMPTY_HOST, 0
        return self.holders[int(slot)], int(self.terms[int(slot)])

    def slots_of(self, host_pubkey: bytes) -> tuple[int, ...]:
        relay_b = bytes(host_pubkey)
        return tuple(i for i, h in enumerate(self.holders) if h == relay_b)

    def payload(self) -> dict[str, Any]:
        return {
            "v": 1,
            "run_id": self.run_id,
            "seq": int(self.seq),
            "issued_at_ms": int(self.issued_at_ms),
            "slots": [
                {"slot": i, "host_pubkey": bytes(h), "term": int(t)}
                for i, (h, t) in enumerate(zip(self.holders, self.terms))
            ],
        }


def empty_map(run_id: str, slots: int) -> OwnerHostMap:
    return OwnerHostMap(str(run_id), 0, 0, tuple(EMPTY_HOST for _ in range(slots)), tuple(0 for _ in range(slots)))


def map_from_payload(payload: Any, *, run_id: str, slots: int, mod_revision: int = 0) -> OwnerHostMap:
    if type(payload) is not dict or set(payload) != {"v", "run_id", "seq", "issued_at_ms", "slots"}:
        raise OwnerHostError("malformed_map", "fields")
    if payload["v"] != 1 or payload["run_id"] != str(run_id):
        raise OwnerHostError("malformed_map", "version or run")
    if type(payload["seq"]) is not int or payload["seq"] < 1 or type(payload["issued_at_ms"]) is not int:
        raise OwnerHostError("malformed_map", "seq")
    rows = payload["slots"]
    if type(rows) is not list or len(rows) != int(slots):
        raise OwnerHostError("malformed_map", "slot count")
    holders: list[bytes] = []
    terms: list[int] = []
    for i, row in enumerate(rows):
        if (
            type(row) is not dict
            or set(row) != {"slot", "host_pubkey", "term"}
            or row["slot"] != i
            or type(row["host_pubkey"]) is not bytes
            or len(row["host_pubkey"]) not in (0, 32)
            or type(row["term"]) is not int
            or row["term"] < 0
        ):
            raise OwnerHostError("malformed_map", f"slot {i}")
        holders.append(bytes(row["host_pubkey"]))
        terms.append(int(row["term"]))
    return OwnerHostMap(str(run_id), int(payload["seq"]), int(payload["issued_at_ms"]), tuple(holders), tuple(terms), int(mod_revision))


def verify_map_bytes(raw: bytes, *, run_object: Mapping[str, Any], slots: int, mod_revision: int = 0) -> OwnerHostMap:
    """Verify the sealed validator quorum on a stored map and decode it."""
    from mesh.control import open_admission as _OA

    try:
        obj = cbor.decode(bytes(raw))
    except Exception as exc:  # noqa: BLE001
        raise OwnerHostError("malformed_map", repr(exc)) from None
    try:
        payload, _signers = _OA.verify_validator_quorum(dict(run_object), DOMAIN_OWNER_HOST_MAP, obj)
    except Exception as exc:  # noqa: BLE001
        raise OwnerHostError("map_quorum_refused", str(exc)[:200]) from None
    return map_from_payload(payload, run_id=str(run_object["run_id"]), slots=slots, mod_revision=mod_revision)


def read_map(store: Any, run_object: Mapping[str, Any], slots: int) -> OwnerHostMap:
    """Read and verify the current map (the empty map when none was ever written)."""
    part = _partition(str(run_object["run_id"]))
    row, _rev = store.get(part.key(KEY_MAP))
    if row is None:
        return empty_map(str(run_object["run_id"]), slots)
    return verify_map_bytes(row.value, run_object=run_object, slots=slots, mod_revision=int(row.mod_revision))


class OwnerHostMapView:
    """A relay's or learner's cached, verified, never-going-backwards view of the map."""

    def __init__(self, store: Any, run_object: Mapping[str, Any], *, slots: int, max_age_s: float = 0.5) -> None:
        self._store = store
        self._ro = dict(run_object)
        self.slots = int(slots)
        self._max_age = float(max_age_s)
        self._lock = threading.Lock()
        self._map = empty_map(str(run_object["run_id"]), self.slots)
        self._read_at = 0.0
        self._raw = b""
        self.refused = 0

    def raw(self) -> bytes:
        """The stored bytes (validator quorum included) of the map ``current`` last verified;
        ``b""`` while none was read.  A relay serves them to learners, who verify them with
        their run object."""
        with self._lock:
            return self._raw

    def current(self, *, force: bool = False) -> OwnerHostMap:
        now = time.monotonic()
        with self._lock:
            if not force and now - self._read_at < self._max_age:
                return self._map
            try:
                if self._store is None:
                    raise RuntimeError("no control store")
                part = _partition(str(self._ro["run_id"]))
                row, _rev = self._store.get(part.key(KEY_MAP))
                if row is not None and int(row.mod_revision) != int(self._map.mod_revision):
                    m = verify_map_bytes(row.value, run_object=self._ro, slots=self.slots, mod_revision=int(row.mod_revision))
                    if m.seq >= self._map.seq:
                        self._map = m
                        self._raw = bytes(row.value)
                    else:
                        self.refused += 1
            except OwnerHostError:
                self.refused += 1
            except Exception:  # noqa: BLE001 - keep serving the last verified map
                pass
            self._read_at = now
            return self._map


# ---------------------------------------------------------- liveness records

def sign_live_record(*, run_id: str, host_seed: bytes, relay_endpoint: str = "", seq: int = 0) -> bytes:
    sk = SigningKey(bytes(host_seed))
    body = {
        "v": 1,
        "run_id": str(run_id),
        "host_pubkey": bytes(sk.verify_key),
        "relay_endpoint": str(relay_endpoint),
        "seq": int(seq),
        "signed_at_ms": int(time.time() * 1000),
    }
    return cbor.encode({"body": body, "sig": bytes(sk.sign(DOMAIN_OWNER_HOST_LIVE + cbor.encode(body)).signature)})


def verify_live_record(raw: bytes, *, run_id: str) -> dict[str, Any]:
    try:
        obj = cbor.decode(bytes(raw))
        body, sig = obj["body"], obj["sig"]
        if (
            type(body) is not dict
            or set(body) != {"v", "run_id", "host_pubkey", "relay_endpoint", "seq", "signed_at_ms"}
            or body["run_id"] != str(run_id)
            or type(body["host_pubkey"]) is not bytes
            or len(body["host_pubkey"]) != 32
        ):
            raise ValueError("fields")
        VerifyKey(body["host_pubkey"]).verify(DOMAIN_OWNER_HOST_LIVE + cbor.encode(body), sig)
    except (BadSignatureError, Exception) as exc:  # noqa: BLE001
        raise OwnerHostError("bad_live_record", repr(exc)[:120]) from None
    return body


def live_hosts(store: Any, run_id: str) -> dict[bytes, dict[str, Any]]:
    """Hosts with a verified, still-leased liveness record, keyed by host key."""
    part = _partition(run_id)
    rows, _rev = store.range_prefix(part.key(PREFIX_LIVE), page=256)
    out: dict[bytes, dict[str, Any]] = {}
    for row in rows:
        try:
            body = verify_live_record(row.value, run_id=run_id)
        except OwnerHostError:
            continue
        if row.key.rsplit("/", 1)[-1] != bytes(body["host_pubkey"]).hex():
            continue
        if not int(getattr(row, "lease", 0) or 0):
            # A record with no lease never expires: not a liveness proof.
            continue
        out[bytes(body["host_pubkey"])] = body
    return out


class HostLiveness:
    """An owner host's leased liveness record, renewed from a thread."""

    def __init__(self, store: Any, *, run_id: str, host_seed: bytes, lease_s: float, relay_endpoint: str = "") -> None:
        self._store = store
        self._run_id = str(run_id)
        self._seed = bytes(host_seed)
        self._lease_s = max(2, int(round(float(lease_s))))
        self._relay = str(relay_endpoint)
        self.pubkey = bytes(SigningKey(self._seed).verify_key)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lease_id = 0
        self.renewals = 0
        self.failures = 0

    def _put(self) -> None:
        from mesh.control.client import Put

        lease_id, _ttl = self._store.lease_grant(self._lease_s)
        self._lease_id = int(lease_id)
        key = _partition(self._run_id).key(PREFIX_LIVE + self.pubkey.hex())
        raw = sign_live_record(run_id=self._run_id, host_seed=self._seed, relay_endpoint=self._relay, seq=self.renewals)
        self._store.txn([], [Put(key, raw, lease=self._lease_id)])

    def start(self) -> "HostLiveness":
        self._put()
        self._thread = threading.Thread(target=self._loop, name="owner-host-liveness", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        period = max(0.5, self._lease_s / 3.0)
        while not self._stop.wait(period):
            try:
                ttl = int(self._store.lease_keepalive_once(self._lease_id))
                if ttl <= 0:
                    self._put()
                self.renewals += 1
            except Exception:  # noqa: BLE001
                self.failures += 1
                try:
                    self._put()
                except Exception:  # noqa: BLE001
                    pass

    def stop(self, *, revoke: bool = True) -> None:
        self._stop.set()
        if revoke and self._lease_id:
            try:
                self._store.lease_revoke(self._lease_id)
            except Exception:  # noqa: BLE001
                pass


# ------------------------------------------------------- ended learner leases

def note_lease_ending(admission_store: Any, participant_id: str, pointer: Any) -> None:
    """Record the composer id range a learner's session held, just before a relay releases it.

    A learner's evidence names the composer id its session was leased.  The
    lease lives in the learner's session pointer, which the relay deletes when
    the session ends (the learner left, or its heartbeats stopped).  Evidence
    the relay accepted before that can still wait in an owner slot's mailbox,
    through a takeover: the next holder must be able to tell that the signer
    held the id it names, after the pointer is gone.  So the last few ended
    leases of a participant are kept, written by the relay that held the
    session.  Called only from the one place a session pointer is deleted;
    does nothing unless the sealed expert profile selects trusted owner hosts;
    never raises.
    """
    try:
        ro = getattr(admission_store, "ro", None)
        if not isinstance(pointer, Mapping) or owner_hosting_policy(ro) is None:
            return
        base = int(pointer.get("composer_base", 0) or 0)
        count = max(1, int(pointer.get("composer_count", 1) or 1))
        if base <= 0:
            return
        from mesh.control.client import Put

        store = admission_store.store
        key = _partition(str(ro["run_id"])).key(PREFIX_LEASE_ENDED + str(participant_id))
        entry = {
            "incarnation": int(pointer.get("incarnation", 0) or 0),
            "session_epoch": int(pointer.get("session_epoch", 0) or 0),
            "composer_base": base, "composer_count": count,
            "ended_unix_ms": int(time.time() * 1000),
        }
        prior = [
            e for e in read_ended_leases(store, str(ro["run_id"]), str(participant_id))
            if (e["incarnation"], e["session_epoch"]) != (entry["incarnation"], entry["session_epoch"])
        ]
        doc = {"v": 1, "participant_id": str(participant_id), "leases": (prior + [entry])[-ENDED_LEASES_KEPT:]}
        store.txn([], [Put(key, cbor.encode(doc))])
    except Exception:  # noqa: BLE001 - the release of the session must not depend on this record
        return


def read_ended_leases(store: Any, run_id: str, participant_id: str) -> list[dict[str, int]]:
    """The ended leases recorded for a participant (oldest first); empty when none."""
    row, _rev = store.get(_partition(str(run_id)).key(PREFIX_LEASE_ENDED + str(participant_id)))
    if row is None:
        return []
    try:
        doc = cbor.decode(bytes(row.value))
        out = []
        for e in doc.get("leases") or []:
            out.append({k: int(e[k]) for k in ("incarnation", "session_epoch", "composer_base", "composer_count", "ended_unix_ms")})
        return out
    except Exception:  # noqa: BLE001
        return []


# ------------------------------------------------------------------ planning

def plan_next_map(cur: OwnerHostMap, live: Sequence[bytes], *, now_ms: int | None = None,
                  in_sync: Mapping[int, Sequence[bytes]] | None = None) -> OwnerHostMap | None:
    """The next map, or None when nothing has to change.

    A slot moves only if it has no holder or its holder is not live, and only
    to a live host.  Among live hosts the one holding the fewest slots is
    chosen, ties by key, slots visited in order: every validator computes
    the same plan from the same inputs.

    ``in_sync`` (only when the sealed profile replicates owner state,
    expert_owner_host_replica.py): for a slot it names, the hosts that have
    every fold the slot's holders published, or the word ``frozen``.  Such a
    slot moves only to one of those hosts (the live one holding the fewest
    slots); when none of them is live it does not move: a host without the
    state could publish nothing, and the map would keep the slot from the
    host that has it.  It ALSO moves when its holder is live but is not one
    of them (the map gave it to a host that must refuse it).  A frozen slot
    is left as it is.
    """
    live_sorted = sorted({bytes(h) for h in live if isinstance(h, (bytes, bytearray)) and len(h) == 32})
    if not live_sorted:
        return None
    live_set = set(live_sorted)
    holders = list(cur.holders)
    terms = list(cur.terms)
    load = {h: 0 for h in live_sorted}
    for h in holders:
        if h in load:
            load[h] += 1
    changed = False
    for i, h in enumerate(holders):
        candidates = live_sorted
        if in_sync is not None and i in in_sync:
            if isinstance(in_sync[i], str):
                continue
            has_state = {bytes(m) for m in in_sync[i]}
            if h in live_set and h in has_state:
                continue
            candidates = [k for k in live_sorted if k in has_state]
            if not candidates:
                continue
            if h in load:
                load[h] -= 1          # a live holder that must refuse the slot gives it up
        elif h in live_set:
            continue
        target = min(candidates, key=lambda k: (load[k], k))
        holders[i] = target
        terms[i] = int(terms[i]) + 1
        load[target] += 1
        changed = True
    if not changed:
        return None
    return OwnerHostMap(
        cur.run_id, int(cur.seq) + 1,
        int(time.time() * 1000) if now_ms is None else int(now_ms),
        tuple(holders), tuple(terms),
    )


def proposal_is_justified(cur: OwnerHostMap, nxt: OwnerHostMap, live: Sequence[bytes], allowed: Sequence[bytes], *,
                          in_sync: Mapping[int, Sequence[bytes]] | None = None) -> str:
    """'' when a validator may sign ``nxt`` given its own view; else the reason not to.
    ``in_sync``: this validator's own reading of the slots' marks (see ``plan_next_map``)."""
    if nxt.run_id != cur.run_id or nxt.seq != cur.seq + 1 or nxt.slots != cur.slots:
        return "not_the_next_map"
    live_set = {bytes(h) for h in live}
    allowed_set = {bytes(h) for h in allowed}
    moved = 0
    for i in range(cur.slots):
        old_h, old_t = cur.holder(i)
        new_h, new_t = nxt.holder(i)
        if new_h == old_h:
            if new_t != old_t:
                return f"slot {i}: term changed without a move"
            continue
        moved += 1
        if new_t != old_t + 1:
            return f"slot {i}: term must rise by one on a move"
        if new_h not in allowed_set:
            return f"slot {i}: new holder is not an allowed host"
        if new_h not in live_set:
            return f"slot {i}: new holder is not live"
        marked = in_sync is not None and i in in_sync
        if marked and isinstance(in_sync[i], str):
            return f"slot {i}: its mark is not explained by this map"
        if marked and new_h not in {bytes(m) for m in in_sync[i]}:
            return f"slot {i}: new holder does not have the slot's published state"
        if old_h and old_h in live_set and not (marked and old_h not in {bytes(m) for m in in_sync[i]}):
            return f"slot {i}: current holder is live"
    if not moved:
        return "nothing_moves"
    return ""


# ------------------------------------------------------------- writer auth

def sign_writer_auth(*, host_seed: bytes, run_id: str, slot: int, term: int, payload: bytes,
                     version_head: bytes | None = None) -> bytes:
    """A slot holder's statement binding one state publication to (slot, term).

    ``version_head`` (``sign_version_head``) rides beside it, outside the signed body: the
    relay keeps it with the version and serves it to learners, who cannot see this
    publication's bytes when the relay serves them an absolute or a consolidation it built."""
    sk = SigningKey(bytes(host_seed))
    body = {
        "v": 1,
        "run_id": str(run_id),
        "slot": int(slot),
        "term": int(term),
        "payload_digest": hashlib.sha256(bytes(payload)).digest(),
        "host_pubkey": bytes(sk.verify_key),
        "signed_at_ms": int(time.time() * 1000),
    }
    doc = {"body": body, "sig": bytes(sk.sign(DOMAIN_OWNER_HOST_WRITER + cbor.encode(body)).signature)}
    if version_head:
        doc["head"] = bytes(version_head)
    return WRITER_AUTH_MAGIC + cbor.encode(doc)


# ------------------------------------------------- version head statements
#
# A relay is trusted to be available, not to say who wrote something.  The writer statement
# above covers the bytes of ONE publication, and a learner often never sees those bytes: a
# joiner gets an absolute the relay built, a learner several versions behind gets a
# consolidation the relay built.  So the slot's host also signs what a version IS: the expert,
# the version, the checksum of the whole expert state at that version (the receiver recomputes
# it from the tensors it decoded, federated_relora_state.py, so any frame that installs to
# another state is refused there), and a digest of every manifest field a receiver acts on
# (the fold cadence history, the durable part of the fleet fold clock, restart, writer term,
# lineage).  Whatever frame a relay serves for that version, the learner checks it against this.

DOMAIN_OWNER_HOST_VERSION_HEAD = b"mesh/expert/owner-host-version-head/v1\x00"
VERSION_HEAD_MAX_BYTES = 1024
_VERSION_HEAD_FIELDS = frozenset({
    "v", "run_id", "slot", "term", "wire_key", "new_version", "new_checksum", "facts_digest",
    "host_pubkey", "signed_at_ms",
})


def durable_fleet_clock(clock):
    """The part of a publication's fleet fold clock that the version log keeps and re-serves in
    the frames it builds (non-terminal restart drains and versioned head policies); everything
    else in the clock is dropped by the log.  One definition, used by the log, by the host that
    signs and by the learner that verifies."""
    if not clock:
        return None
    kept = {}
    drains = {k: v for k, v in (clock.get("restart_drains") or {}).items()
              if isinstance(v, dict) and v.get("phase") != "RESEEDED"}
    if drains:
        kept["restart_drains"] = drains
    policies = {k: v for k, v in (clock.get("head_policies") or {}).items()
                if isinstance(v, dict) and int(v.get("policy_version", 0)) > 0}
    if policies:
        kept["head_policies"] = policies
    return kept or None


def version_head_facts_digest(manifest: Any) -> bytes:
    """SHA-256 over the manifest fields a receiver acts on, in one canonical form."""
    import json as _json

    facts = {
        "fold_cadence": getattr(manifest, "fold_cadence", None) or None,
        "fleet_fold_clock": durable_fleet_clock(getattr(manifest, "fleet_fold_clock", None)),
        "last_restart_version": int(getattr(manifest, "last_restart_version", 0) or 0),
        "restart_rewarm_steps": int(getattr(manifest, "restart_rewarm_steps", 0) or 0),
        "writer_term": int(getattr(manifest, "writer_term", 0) or 0),
        "lineage_epoch": int(getattr(manifest, "lineage_epoch", 0) or 0),
        "membership_epoch": int(getattr(manifest, "membership_epoch", 0) or 0),
    }
    return hashlib.sha256(
        _json.dumps(facts, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).digest()


def sign_version_head(*, host_seed: bytes, run_id: str, slot: int, term: int, manifest: Any) -> bytes:
    """The slot holder's statement of what one version of one of its experts is."""
    sk = SigningKey(bytes(host_seed))
    body = {
        "v": 1,
        "run_id": str(run_id),
        "slot": int(slot),
        "term": int(term),
        "wire_key": str(manifest.key.wire_key),
        "new_version": int(manifest.new_version),
        "new_checksum": str(manifest.new_checksum),
        "facts_digest": version_head_facts_digest(manifest),
        "host_pubkey": bytes(sk.verify_key),
        "signed_at_ms": int(time.time() * 1000),
    }
    return cbor.encode(
        {"body": body, "sig": bytes(sk.sign(DOMAIN_OWNER_HOST_VERSION_HEAD + cbor.encode(body)).signature)}
    )


def version_head_of_writer_auth(auth_raw: bytes | None) -> bytes:
    """The version head statement a writer statement carries beside its body, or ``b""``."""
    if not isinstance(auth_raw, (bytes, bytearray)) or not bytes(auth_raw).startswith(WRITER_AUTH_MAGIC):
        return b""
    if len(auth_raw) > 4096:
        return b""
    try:
        obj = cbor.decode(bytes(auth_raw)[len(WRITER_AUTH_MAGIC):])
        head = obj.get("head") if type(obj) is dict else None
    except Exception:  # noqa: BLE001
        return b""
    return bytes(head) if isinstance(head, (bytes, bytearray)) and len(head) <= VERSION_HEAD_MAX_BYTES else b""


def verify_version_head(head_raw: bytes | None, *, run_id: str, slots: int, manifest: Any,
                        maps: Any) -> tuple[str, int]:
    """THE check of who wrote a version of expert state: ``("", term)`` when ``head_raw`` is the
    statement of the key that a validator-signed owner host map in ``maps`` names as holder of
    the expert's slot at the statement's term, and the statement names exactly this manifest's
    expert, version, state checksum and acted-on fields; else ``(reason, 0)``.

    ``maps`` are ``OwnerHostMap`` objects the CALLER has verified (``verify_map_bytes``): a
    relay's own view of the control store, or the maps a learner was shown and checked against
    the sealed validator quorum.  Used by the relay before it keeps a statement and by the
    learner before it installs anything: there is no other check of a state's author."""
    if not isinstance(head_raw, (bytes, bytearray)) or not head_raw:
        return "no_writer_statement", 0
    if len(head_raw) > VERSION_HEAD_MAX_BYTES:
        return "malformed_writer_statement", 0
    try:
        obj = cbor.decode(bytes(head_raw))
        body, sig = obj["body"], obj["sig"]
        if type(body) is not dict or set(body) != _VERSION_HEAD_FIELDS:
            return "malformed_writer_statement", 0
        VerifyKey(body["host_pubkey"]).verify(DOMAIN_OWNER_HOST_VERSION_HEAD + cbor.encode(body), sig)
        signer, term, slot = bytes(body["host_pubkey"]), int(body["term"]), int(body["slot"])
    except BadSignatureError:
        return "bad_writer_signature", 0
    except Exception:  # noqa: BLE001
        return "malformed_writer_statement", 0
    try:
        wire_key = str(manifest.key.wire_key)
        expect_slot = slot_of_wire_key(wire_key, int(slots))
        same = (
            body["v"] == 1
            and body["run_id"] == str(run_id) == str(manifest.run_id)
            and body["wire_key"] == wire_key
            and int(body["new_version"]) == int(manifest.new_version)
            and str(body["new_checksum"]) == str(manifest.new_checksum) != ""
        )
    except Exception:  # noqa: BLE001
        return "malformed_writer_statement", 0
    if expect_slot is None or slot != expect_slot:
        return "writer_statement_wrong_slot", 0
    if not same:
        return "writer_statement_other_version", 0
    if bytes(body["facts_digest"]) != version_head_facts_digest(manifest):
        return "writer_statement_other_manifest", 0
    for m in maps or ():
        holder, held_term = m.holder(slot)
        if holder and bytes(holder) == signer and int(held_term) == term:
            return "", term
    return "not_slot_holder", 0


# ------------------------------------------- inherited heads, stated again
#
# A learner installs nothing signed below the slot's term in the newest map it verified (a host
# that lost a slot writes nothing for it any more).  The versions the previous holder wrote while
# it held the slot are still the newest versions of every expert the new holder has not folded
# yet, so without more a joiner could not install them until the new holder's next fold of each.
# The holder that takes a slot over therefore STATES AGAIN, at its own term, each head it
# inherited: the same expert, version, state checksum and acted-on manifest fields, nothing else.
# No fold happens and no state bytes change.  It states only what its own rebuilt state has
# (version and checksum come from its journal replay, never from a relay), and it takes the
# digest of the acted-on fields from the previous holder's statement, which it checks against a
# validator-signed map.  A relay keeps a restatement only from the slot's current holder at its
# current term, only for the version its log has as that expert's newest, and only where the
# digest equals the one of the statement it already keeps.

HEAD_RESTATE_KIND = "state_head_restate"
HEAD_RESTATE_MAX_HEADS = 256
HEAD_RESTATE_MAX_BYTES = HEAD_RESTATE_MAX_HEADS * VERSION_HEAD_MAX_BYTES + 4096
HEAD_RESTATE_CALLS_PER_MINUTE = 64


def version_head_body(head_raw: bytes | None) -> dict[str, Any] | None:
    """The body of a version head statement whose signature verifies under the key it names, or
    None.  Says nothing about whether that key holds anything: the caller checks that."""
    if not isinstance(head_raw, (bytes, bytearray)) or not 0 < len(head_raw) <= VERSION_HEAD_MAX_BYTES:
        return None
    try:
        obj = cbor.decode(bytes(head_raw))
        body, sig = obj["body"], obj["sig"]
        if type(body) is not dict or set(body) != _VERSION_HEAD_FIELDS or body["v"] != 1:
            return None
        VerifyKey(body["host_pubkey"]).verify(DOMAIN_OWNER_HOST_VERSION_HEAD + cbor.encode(body), sig)
        if type(body["term"]) is not int or type(body["slot"]) is not int or type(body["new_version"]) is not int:
            return None
        if len(bytes(body["facts_digest"])) != 32:
            return None
        return body
    except Exception:  # noqa: BLE001
        return None


def restate_version_head(prior_raw: bytes | None, *, host_seed: bytes, run_id: str, slot: int, term: int,
                         slots: int, wire_key: str, new_version: int, new_checksum: str,
                         maps: Any) -> tuple[str, bytes]:
    """``("", statement at ``term``)`` for a head the caller inherited, else ``(reason, b"")``.

    ``wire_key``, ``new_version`` and ``new_checksum`` are the CALLER'S OWN rebuilt state.
    ``prior_raw`` is the statement a relay shows for that version; it is used only for the digest
    of the acted-on manifest fields, and only when it is the statement of a key that a map in
    ``maps`` (validator-signed, verified by the caller) names as the slot's holder at an EARLIER
    term, for exactly this expert, version and checksum."""
    body = version_head_body(prior_raw)
    if body is None:
        return "no_prior_statement", b""
    if slot_of_wire_key(str(wire_key), int(slots)) != int(slot) or int(body["slot"]) != int(slot):
        return "wrong_slot", b""
    if (
        body["run_id"] != str(run_id) or body["wire_key"] != str(wire_key)
        or int(body["new_version"]) != int(new_version) or str(body["new_checksum"]) != str(new_checksum)
        or not str(new_checksum)
    ):
        return "other_version", b""
    prior_term = int(body["term"])
    if prior_term >= int(term):
        return "not_an_earlier_term", b""
    signer = bytes(body["host_pubkey"])
    if not any(
        (lambda h, t: bool(h) and bytes(h) == signer and int(t) == prior_term)(*m.holder(int(slot)))
        for m in (maps or ())
    ):
        return "prior_signer_never_held_the_slot", b""
    sk = SigningKey(bytes(host_seed))
    new_body = {
        "v": 1,
        "run_id": str(run_id),
        "slot": int(slot),
        "term": int(term),
        "wire_key": str(wire_key),
        "new_version": int(new_version),
        "new_checksum": str(new_checksum),
        "facts_digest": bytes(body["facts_digest"]),
        "host_pubkey": bytes(sk.verify_key),
        "signed_at_ms": int(time.time() * 1000),
    }
    return "", cbor.encode(
        {"body": new_body, "sig": bytes(sk.sign(DOMAIN_OWNER_HOST_VERSION_HEAD + cbor.encode(new_body)).signature)}
    )


def verify_head_restatement(new_raw: bytes | None, prior_raw: bytes | None, *, run_id: str, slots: int, slot: int,
                            holder: bytes, term: int) -> str:
    """A relay's check of one restated head: '' when it may replace ``prior_raw`` (the statement
    the relay keeps for that version), ``"same"`` when the relay already keeps the current
    holder's statement of it, else the refusal reason.  The caller has checked that the version
    is its log's newest of the expert."""
    new = version_head_body(new_raw)
    if new is None:
        return "malformed_restatement"
    if not holder or bytes(new["host_pubkey"]) != bytes(holder):
        return "not_slot_holder"
    if int(new["term"]) != int(term):
        return "stale_term"
    if new["run_id"] != str(run_id) or int(new["slot"]) != int(slot) \
            or slot_of_wire_key(str(new["wire_key"]), int(slots)) != int(slot):
        return "wrong_slot"
    prior = version_head_body(prior_raw)
    if prior is None:
        return "no_prior_statement"
    if (
        prior["run_id"] != new["run_id"] or prior["wire_key"] != new["wire_key"]
        or int(prior["new_version"]) != int(new["new_version"])
        or str(prior["new_checksum"]) != str(new["new_checksum"])
    ):
        return "other_version"
    if bytes(prior["facts_digest"]) != bytes(new["facts_digest"]):
        return "other_manifest"
    if int(prior["term"]) == int(term) and bytes(prior["host_pubkey"]) == bytes(holder):
        return "same"
    if int(prior["term"]) >= int(term):
        return "not_an_earlier_term"
    return ""


def pack_head_restatements(heads: Sequence[bytes]) -> bytes:
    return cbor.encode({"v": 1, "heads": [bytes(h) for h in heads]})


def unpack_head_restatements(payload: bytes) -> list[bytes] | None:
    """The statements of one restatement call, or None when it is not one (or too large)."""
    if not isinstance(payload, (bytes, bytearray)) or not 0 < len(payload) <= HEAD_RESTATE_MAX_BYTES:
        return None
    try:
        obj = cbor.decode(bytes(payload))
        if type(obj) is not dict or set(obj) != {"v", "heads"} or obj["v"] != 1 or type(obj["heads"]) is not list:
            return None
        heads = obj["heads"]
        if not 0 < len(heads) <= HEAD_RESTATE_MAX_HEADS:
            return None
        if any(type(h) is not bytes or not 0 < len(h) <= VERSION_HEAD_MAX_BYTES for h in heads):
            return None
        return [bytes(h) for h in heads]
    except Exception:  # noqa: BLE001
        return None


def verify_writer_auth(auth_raw: bytes | None, *, run_id: str, slot: int, payload: bytes, holder: bytes, term: int) -> str:
    """'' when ``auth_raw`` is the current holder's statement for this payload; else the refusal reason."""
    if not holder:
        return "slot_unassigned"
    if not isinstance(auth_raw, (bytes, bytearray)) or not bytes(auth_raw).startswith(WRITER_AUTH_MAGIC):
        return "missing_writer_auth"
    try:
        obj = cbor.decode(bytes(auth_raw)[len(WRITER_AUTH_MAGIC):])
        body, sig = obj["body"], obj["sig"]
        if type(body) is not dict or set(body) != {
            "v", "run_id", "slot", "term", "payload_digest", "host_pubkey", "signed_at_ms"
        }:
            return "malformed_writer_auth"
        VerifyKey(body["host_pubkey"]).verify(DOMAIN_OWNER_HOST_WRITER + cbor.encode(body), sig)
    except BadSignatureError:
        return "bad_writer_signature"
    except Exception:  # noqa: BLE001
        return "malformed_writer_auth"
    if body["run_id"] != str(run_id) or body["slot"] != int(slot):
        return "writer_auth_wrong_slot"
    if bytes(body["host_pubkey"]) != bytes(holder):
        return "not_slot_holder"
    if int(body["term"]) != int(term):
        return "stale_term"
    if bytes(body["payload_digest"]) != hashlib.sha256(bytes(payload)).digest():
        return "writer_auth_wrong_payload"
    return ""


def verify_writer_auth_before_body(auth_raw: bytes | None, *, run_id: str, slot: int, holder: bytes, term: int) -> tuple[str, bytes]:
    """Everything of ``verify_writer_auth`` that needs no body: ``("", digest the statement claims)``
    when ``auth_raw`` is the current holder's signed statement for this slot and term, else
    ``(refusal reason, b"")``.  A relay checks this on the first header of a publication, before it
    buffers the body, and compares the body's digest with the claimed one when the body is there
    (``verify_writer_auth`` then repeats the whole check)."""
    if not holder:
        return "slot_unassigned", b""
    if not isinstance(auth_raw, (bytes, bytearray)) or not bytes(auth_raw).startswith(WRITER_AUTH_MAGIC):
        return "missing_writer_auth", b""
    if len(auth_raw) > 4096:
        return "malformed_writer_auth", b""
    try:
        obj = cbor.decode(bytes(auth_raw)[len(WRITER_AUTH_MAGIC):])
        body, sig = obj["body"], obj["sig"]
        if type(body) is not dict or set(body) != {
            "v", "run_id", "slot", "term", "payload_digest", "host_pubkey", "signed_at_ms"
        }:
            return "malformed_writer_auth", b""
        VerifyKey(body["host_pubkey"]).verify(DOMAIN_OWNER_HOST_WRITER + cbor.encode(body), sig)
        digest = bytes(body["payload_digest"])
    except BadSignatureError:
        return "bad_writer_signature", b""
    except Exception:  # noqa: BLE001
        return "malformed_writer_auth", b""
    if body["run_id"] != str(run_id) or body["slot"] != int(slot):
        return "writer_auth_wrong_slot", b""
    if bytes(body["host_pubkey"]) != bytes(holder):
        return "not_slot_holder", b""
    if int(body["term"]) != int(term):
        return "stale_term", b""
    if len(digest) != 32:
        return "malformed_writer_auth", b""
    return "", digest


# ------------------------------------------------------------------ assigner

def load_allowed_hosts(path: Path) -> list[bytes]:
    """Host keys the operator allows, one hex key per line ('#' comments)."""
    out: list[bytes] = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if len(line) == 64:
            try:
                out.append(bytes.fromhex(line))
            except ValueError:
                continue
    return out


class OwnerHostAssigner:
    """One validator's part in keeping the owner host map current. Holds ONE validator key."""

    def __init__(
        self,
        store: Any,
        run_object: Mapping[str, Any],
        *,
        validator_id: str,
        validator_seed: bytes,
        allowed_hosts_path: Path,
        proposal_timeout_s: float = 6.0,
    ) -> None:
        pol = owner_hosting_policy(run_object)
        if pol is None:
            raise OwnerHostError("not_selected", "the sealed expert profile does not select trusted owner hosts")
        from mesh.control import open_admission as _OA
        from mesh.control import validator_set as _VS

        # sealed validator rotation: read the signed validator chain from the store BEFORE asking who
        # the validators are (a validator that was rotated in is in no run object), and follow it
        _VS.follow_if_sealed(store, dict(run_object))
        vmap, threshold, _policy = _OA.validator_map(dict(run_object))
        if validator_id not in vmap or bytes(SigningKey(bytes(validator_seed)).verify_key) != vmap[validator_id]:
            # (the name is of before rotation existed: not a validator of the sealed set nor, under
            #  sealed rotation, of the newest set of the chain)
            raise OwnerHostError("not_a_sealed_validator", validator_id)
        self._store = store
        self._ro = dict(run_object)
        self.run_id = str(run_object["run_id"])
        self.slots = int(pol.owner_host_slots)
        self.validator_id = str(validator_id)
        self._seed = bytes(validator_seed)
        self._threshold = int(threshold)
        self._allowed_path = Path(allowed_hosts_path)
        self._proposal_timeout_s = float(proposal_timeout_s)
        self._proposal_seen: dict[int, float] = {}
        self.maps_published = 0
        self.proposals_made = 0
        self.proposals_signed = 0
        self.proposals_refused: dict[str, int] = {}
        self.last_refusal = ""
        from mesh.runtime import expert_owner_host_replica as _replica

        # Sealed owner state replication: a slot with a mark moves only to a host the mark names.
        self._replica = _replica if _replica.replica_policy_of_run_object(self._ro) is not None else None

    def _in_sync(self, cur: OwnerHostMap) -> dict[int, list[bytes]] | None:
        if self._replica is None:
            return None
        return self._replica.marks_in_sync(self._store, self.run_id, cur)

    def _part(self):
        return _partition(self.run_id)

    def tick(self) -> str:
        """One round: propose, sign or publish.  Returns what was done."""
        from mesh.control import open_admission as _OA
        from mesh.control.client import Cmp, Delete, Put

        part = self._part()
        cur = read_map(self._store, self._ro, self.slots)
        allowed = load_allowed_hosts(self._allowed_path)
        allowed_set = set(allowed)
        live = [h for h in live_hosts(self._store, self.run_id) if h in allowed_set]
        nseq = cur.seq + 1
        pkey = part.key(f"{PREFIX_PROPOSAL}{nseq}")
        prow, _rev = self._store.get(pkey)
        in_sync = self._in_sync(cur)
        if prow is None:
            plan = plan_next_map(cur, live, in_sync=in_sync)
            if plan is None:
                return "idle"
            res = self._store.txn(
                [Cmp(pkey, "CREATE", "EQUAL", 0)],
                [Put(pkey, cbor.encode(plan.payload()))],
            )
            if getattr(res, "succeeded", False):
                self.proposals_made += 1
                return "proposed"
            return "lost_proposal_race"
        try:
            nxt = map_from_payload(cbor.decode(prow.value), run_id=self.run_id, slots=self.slots)
            why = proposal_is_justified(cur, nxt, live, allowed, in_sync=in_sync)
        except OwnerHostError as exc:
            nxt = None
            why = exc.reason
        if why:
            self.last_refusal = why
            self.proposals_refused[why.split(":")[0]] = self.proposals_refused.get(why.split(":")[0], 0) + 1
            first = self._proposal_seen.setdefault(int(prow.mod_revision), time.monotonic())
            if time.monotonic() - first >= self._proposal_timeout_s:
                # A proposal this validator will not sign must not block the
                # next one for ever: remove it (only if it is still the same).
                self._store.txn([Cmp(pkey, "MOD", "EQUAL", int(prow.mod_revision))], [Delete(pkey)])
                return "removed_unjustified_proposal"
            return "refused_proposal"
        payload = nxt.payload()
        skey = part.key(f"{PREFIX_SIG}{nseq}/{self.validator_id}")
        sig = _OA.sign_partial(DOMAIN_OWNER_HOST_MAP, payload, validator_seed=self._seed)
        srow, _rev = self._store.get(skey)
        if srow is None or bytes(srow.value) != sig:
            self._store.txn([], [Put(skey, sig)])
            self.proposals_signed += 1
        rows, _rev = self._store.range_prefix(part.key(f"{PREFIX_SIG}{nseq}/"), page=64)
        partial: dict[str, bytes] = {}
        vmap, _threshold, _policy = _OA.validator_map(self._ro)
        msg = DOMAIN_OWNER_HOST_MAP + cbor.encode(payload)
        for row in rows:
            vid = row.key.rsplit("/", 1)[-1]
            if vid not in vmap or len(row.value) != 64:
                continue
            try:
                VerifyKey(vmap[vid]).verify(msg, bytes(row.value))
            except Exception:  # noqa: BLE001
                continue
            partial[vid] = bytes(row.value)
        if len(partial) < self._threshold:
            return "signed_waiting_for_quorum"
        envelope = _OA.assemble_quorum_envelope(self._ro, DOMAIN_OWNER_HOST_MAP, payload, partial)
        mkey = part.key(KEY_MAP)
        compare = (
            Cmp(mkey, "MOD", "EQUAL", int(cur.mod_revision))
            if cur.mod_revision
            else Cmp(mkey, "CREATE", "EQUAL", 0)
        )
        res = self._store.txn(
            [compare],
            [Put(mkey, envelope), Delete(pkey), Delete(part.key(f"{PREFIX_SIG}{nseq}/"), range_end=part.key(f"{PREFIX_SIG}{nseq}0"))],
        )
        if getattr(res, "succeeded", False):
            self.maps_published += 1
            return "published"
        return "lost_publish_race"


def _infer_cluster_work_dir(run_object_path: Path, work_dir: Path | str | None = None) -> Path | None:
    if work_dir:
        return Path(work_dir).resolve()
    rp = Path(run_object_path).resolve()
    cand = rp.parent.parent if rp.parent.name == "run" else rp.parent
    if (cand / "prep_info.json").is_file() or (cand / "cluster_info.json").is_file():
        return cand
    return None


def _load_run_object(
    path: Path,
    *,
    root_pub_path: str = "",
    trust_root_sha256: str = "",
    work_dir: Path | str | None = None,
    where: str = "expert_owner_hosts",
) -> dict[str, Any]:
    rp = Path(path).resolve()
    if (rp.parent / "cluster-genesis.cbor").is_file():
        from mesh.control import production_policy as _PP

        eff_work = _infer_cluster_work_dir(rp, work_dir)
        return _PP.verify_and_enforce_run_object_file(
            rp,
            root_pub_path=(str(root_pub_path).strip() or None),
            trust_root_sha256=(str(trust_root_sha256).strip() or None),
            env=os.environ,
            work_dir=eff_work,
            where=where,
        )
    from mesh.wire import envelope

    return cbor.decode(envelope.open_envelope(rp.read_bytes())["body"])


def first_sealed_relay_endpoint(run_object: Mapping[str, Any] | None) -> str:
    """``host:port`` of the first relay the run object seals (``legacy_trunk_home.relays``), or ``""``."""
    lth = (run_object or {}).get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    for raw in ((lth or {}).get("relays") or ()) if isinstance(lth, Mapping) else ():
        ep = str(raw).strip()
        host, _, port = ep.rpartition(":")
        if host and port.isdigit() and int(port) > 0:
            return ep
    return ""


def first_relay_endpoint_of_work_dir(work_dir: Path | str | None, run_object_path: Path | str | None = None) -> str:
    """``host:port`` of the first relay the ceremony recorded in ``cluster_info.json`` (``relays_meta``), or
    ``""``. An owner host started without ``--relay`` uses the sealed relay list (``first_sealed_relay_endpoint``)
    and this only when the run object lists none, so that no operator computes the address by hand (a
    rehearsal's hand-written line gave an empty address and the host then looked ready without a relay)."""
    eff = Path(work_dir).resolve() if work_dir else (
        _infer_cluster_work_dir(Path(run_object_path)) if run_object_path else None)
    if eff is None:
        return ""
    try:
        meta = (json.loads((eff / "cluster_info.json").read_text(encoding="utf-8")).get("relays_meta") or [])[0]
        host, port = str(meta["public_ip"]).strip(), int(meta["backbone_port"])
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return ""
    return f"{host}:{port}" if host and port > 0 else ""


def configure_tls_from_run_object(
    ro: Mapping[str, Any],
    *,
    work_dir: Path | str | None = None,
    run_object_path: Path | str | None = None,
) -> bool:
    """Install sealed transport_security on this process and load Run-CA TLS cert paths
    from ``prep_info.json`` / ``cluster_info.json`` so trusted owner hosts and assigners
    speak TLS/mTLS automatically without requiring manual MESH_GRPC_TLS=1 or MESH_ETCD_TLS_*."""
    from mesh.runtime.backbone import tls as btls

    tls_on = bool(btls.set_sealed_transport_security(ro))
    eff_work = Path(work_dir).resolve() if work_dir else (
        _infer_cluster_work_dir(Path(run_object_path)) if run_object_path else None
    )
    if not tls_on or eff_work is None:
        return tls_on

    ca_path = ""
    etcd_cert = ""
    etcd_key = ""
    grpc_cert = ""
    grpc_key = ""
    rgi_hex = str(ro.get("run_genesis_id") or "").strip()

    prep_path = eff_work / "prep_info.json"
    if prep_path.is_file():
        try:
            prep = json.loads(prep_path.read_text(encoding="utf-8"))
            pki = prep.get("pki") or {}
            ca_path = str(pki.get("ca_cert_path") or "").strip()
            cc = pki.get("control_client") or {}
            etcd_cert = str(cc.get("cert_path") or "").strip()
            etcd_key = str(cc.get("key_path") or "").strip()
        except Exception:
            pass
    ci_path = eff_work / "cluster_info.json"
    if ci_path.is_file():
        try:
            ci = json.loads(ci_path.read_text(encoding="utf-8"))
            tpki = ci.get("tls_pki") or {}
            if not ca_path:
                ca_path = str(tpki.get("ca_cert_path") or "").strip()
            if not rgi_hex:
                rgi_hex = str(tpki.get("run_genesis_id_hex") or "").strip()
            r0 = (tpki.get("relays") or {}).get("0") or {}
            grpc_cert = str(r0.get("cert_path") or "").strip()
            grpc_key = str(r0.get("key_path") or "").strip()
        except Exception:
            pass
    if not ca_path and (eff_work / "pki" / "tls_ca.crt").is_file():
        ca_path = str(eff_work / "pki" / "tls_ca.crt")
    if not grpc_cert and etcd_cert:
        grpc_cert, grpc_key = etcd_cert, etcd_key

    if ca_path and Path(ca_path).is_file():
        os.environ.setdefault("MESH_ETCD_TLS_CA", ca_path)
        os.environ.setdefault("MESH_GRPC_TLS_CA", ca_path)
    if etcd_cert and etcd_key and Path(etcd_cert).is_file() and Path(etcd_key).is_file():
        os.environ.setdefault("MESH_ETCD_TLS_CERT", etcd_cert)
        os.environ.setdefault("MESH_ETCD_TLS_KEY", etcd_key)
    if grpc_cert and grpc_key and Path(grpc_cert).is_file() and Path(grpc_key).is_file():
        os.environ.setdefault("MESH_GRPC_TLS_CERT", grpc_cert)
        os.environ.setdefault("MESH_GRPC_TLS_KEY", grpc_key)
    if rgi_hex:
        # the sealed run genesis id, whatever the process was started with (a value already in the
        # environment used to win over the run object's)
        os.environ["MESH_GRPC_TLS_RUN_GENESIS_ID"] = rgi_hex
    return tls_on


def _load_single_seed(key_dir: Path) -> tuple[str, bytes]:
    """One validator key per directory: ``<validator id>.seed`` (32 raw bytes)."""
    seeds = sorted(Path(key_dir).glob("*.seed"))
    if len(seeds) != 1:
        raise SystemExit(f"expected exactly one validator seed file in {key_dir}, found {len(seeds)}")
    raw = seeds[0].read_bytes()
    if len(raw) != 32:
        raise SystemExit(f"{seeds[0]} is not a 32-byte seed")
    return seeds[0].stem, raw


def _assign_main(args: argparse.Namespace) -> int:
    from mesh.control.client import EtcdControlStore

    ro_path = Path(args.run_object)
    ro = _load_run_object(
        ro_path,
        root_pub_path=str(getattr(args, "root_pub", "") or ""),
        trust_root_sha256=str(getattr(args, "trust_root_sha256", "") or ""),
        work_dir=(getattr(args, "work_dir", "") or None),
        where="expert_owner_hosts:assign",
    )
    configure_tls_from_run_object(ro, work_dir=(getattr(args, "work_dir", "") or None), run_object_path=ro_path)
    if args.validator_seed_file:
        vid = str(args.validator_id)
        seed = Path(args.validator_seed_file).read_bytes()
        if not vid or len(seed) != 32:
            raise SystemExit("--validator-seed-file needs --validator-id and a 32-byte seed")
    else:
        vid, seed = _load_single_seed(Path(args.validator_key_dir))
    store = EtcdControlStore([e for e in str(args.etcd).split(",") if e])
    assigner = OwnerHostAssigner(
        store, ro, validator_id=vid, validator_seed=seed, allowed_hosts_path=Path(args.allowed_hosts),
    )
    status_path = Path(args.status_out) if args.status_out else None
    stop = threading.Event()
    import signal

    signal.signal(signal.SIGTERM, lambda *_a: stop.set())
    signal.signal(signal.SIGINT, lambda *_a: stop.set())
    print(f"[owner-host-assigner {vid}] started slots={assigner.slots} threshold={assigner._threshold}", flush=True)
    # The learner census (mesh/runtime/expert_census.py) is issued by the same validator process with
    # the same one key, when the sealed expert profile selects it; otherwise nothing here runs.
    from mesh.runtime import expert_census as _census

    census = None
    if _census.census_policy(ro) is not None:
        census = _census.CensusAssigner(store, ro, validator_id=vid, validator_seed=seed)
        print(f"[owner-host-assigner {vid}] census on: epoch_s={census.rule.epoch_s}", flush=True)
    last = ""
    last_census = ""
    while not stop.is_set():
        try:
            did = assigner.tick()
        except Exception as exc:  # noqa: BLE001
            did = f"error:{exc!r}"[:200]
        if did != last and did != "idle":
            print(f"[owner-host-assigner {vid}] {did} {assigner.last_refusal}", flush=True)
        last = did
        if census is not None:
            try:
                cdid = census.tick()
            except Exception as exc:  # noqa: BLE001
                cdid = f"error:{exc!r}"[:200]
            if cdid != last_census and cdid not in ("idle", "proposed", "signed_waiting_for_quorum"):
                c = census.last_census
                print(f"[owner-host-assigner {vid}] census {cdid} epoch={c.epoch} learners={c.learners} "
                      f"counted={census.last_count[0]} relays={census.last_count[1]} {census.last_refusal}", flush=True)
            last_census = cdid
        if status_path is not None:
            doc = {
                "validator_id": vid, "pid": os.getpid(), "last": did, "ts": time.time(),
                "maps_published": assigner.maps_published, "proposals_made": assigner.proposals_made,
                "proposals_signed": assigner.proposals_signed, "proposals_refused": assigner.proposals_refused,
            }
            if census is not None:
                doc.update(census.status(), census_last=last_census)
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc), encoding="utf-8")
            os.replace(tmp, status_path)
        stop.wait(float(args.period_s))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Expert owner host map: validator-side assigner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("assign", help="run one validator's assigner (holds that validator's one key)")
    a.add_argument("--run-object", required=True)
    a.add_argument("--etcd", required=True, help="comma-separated control store endpoints")
    a.add_argument("--validator-key-dir", default="", help="directory holding exactly one <validator id>.seed")
    a.add_argument("--validator-seed-file", default="", help="this validator's one seed file (with --validator-id)")
    a.add_argument("--validator-id", default="")
    a.add_argument("--allowed-hosts", required=True, help="file of allowed owner host keys, one hex key per line")
    a.add_argument("--period-s", type=float, default=1.0)
    a.add_argument("--status-out", default="")
    a.add_argument("--work-dir", default="", help="cluster work directory containing prep_info.json / pki/")
    a.add_argument("--root-pub", default="", help="operator-provisioned root.pub strictly outside the work tree")
    a.add_argument("--trust-root-sha256", default="", help="pinned 64-hex SHA-256 fingerprint of root.pub")
    args = ap.parse_args(argv)
    if args.cmd == "assign":
        return _assign_main(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
