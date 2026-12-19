"""Group aggregation of expert evidence by untrusted peers, exact form (EXPERT_AGG_DESIGN.md 3.2, 5).

Without this every learner delivers its evidence for an owner slot to a trusted relay itself.

With the sealed key ``MESH_EVL_AGG_GROUP_SIZE`` in the expert profile's environment map:

* a learner's delivery for a slot (a **leaf**: the bytes it delivers today, with the signature it
  makes today over their hash, the slot and the delivery's identity) goes to the **aggregator** of
  its group instead: another learner, chosen for (slot, window) by a hash over the trusted roster
  that neither of them can steer, the next one in the same order being the shadow;
* the aggregator checks each leaf (hashes and the sender's signature, nothing it could not check)
  and delivers ONE **aggregate** per group to the slot's relay: the leaves, unchanged, in order.
  This is the group's partial sum written exactly; it saves no bytes and needs no trust;
* the relay verifies the aggregator, then every leaf against the leaf's own signature.  A leaf that
  does not match what its sender signed can only be the aggregator's doing (an honest aggregator
  never forwards one): the aggregate is refused whole and the aggregator is banned, recorded in the
  control store with the evidence.  Leaves that pass are stored as the ordinary mailbox rows they
  would have been, so the owner, its guards, the journal and the independent check see exactly
  what they see today;
* the learner keeps what it handed to an aggregator.  It delivers a sealed share of those leaves
  itself as well (the relay's answer says whether the aggregator had delivered them), and when the
  signed roster shows an aggregator banned it delivers everything that aggregator carried for it.
  The trusted side can therefore always get a group's leaves: a faulty aggregator costs its group
  one round of delay.

The roster and the ban list are kept by the trusted process beside each relay (the expert delta
seed) and signed with its sealed key.  Nothing here is constructed unless the key is sealed.

An aggregator that DROPS or DELAYS what it holds signs nothing that proves it.  With the sealed key
``MESH_EVL_AGG_LEAF_DEADLINE_S`` (absent: none of the following exists):

* a leaf has a deadline: the time its sender signed it (inside the signed statement) plus the sealed
  number of seconds.  A relay stores no leaf out of an aggregate after that time ("late from the
  aggregator": a record against the aggregator, not a ban); an honest aggregator's inbox takes no
  leaf it could not deliver in time, and its hold is sealed to at most half the deadline;
* a learner whose aggregator has not answered by ``MESH_EVL_AGG_COMPLAINT_AFTER_S`` after signing
  (never before the deadline), or was told "late", or finds by its own delivery that a leaf "stored"
  was not, delivers the leaf itself under a statement signed anew, so the row is not lost, and when
  the relay had NOT had the leaf it files a signed COMPLAINT with the relay;
* the trusted side counts a complaint only if the complainer's session is valid, the roster the
  complaint carries is signed by a sealed seed key and by the rule makes the accused the aggregator
  or shadow of the complainer's group for that slot and window, the leaf's statement is the
  complainer's own and past its deadline, the complainer has standing, and no relay holds that leaf
  in an aggregate of the accused received in time (such a complaint is CONTRADICTED and costs the
  complainer a strike).  ``MESH_EVL_AGG_BAN_COMPLAINTS`` complaints from DISTINCT learners in
  DISTINCT groups inside the sealed period ban the aggregator (control store record naming them).

What a relay cannot know is whether the complainer ever sent the leaf to the accused.  Learners that
collude can therefore frame an honest aggregator; see ``COLLUSION`` below for what that takes and
what it gets them.
"""
from __future__ import annotations

import hashlib
import json
import math
import socket
import socketserver
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

SEALED_GROUP_SIZE = "MESH_EVL_AGG_GROUP_SIZE"
SEALED_WINDOW_S = "MESH_EVL_AGG_WINDOW_S"
SEALED_FLUSH_S = "MESH_EVL_AGG_FLUSH_S"
SEALED_AUDIT = "MESH_EVL_AGG_AUDIT_FRACTION"
SEALED_LEAF_DEADLINE_S = "MESH_EVL_AGG_LEAF_DEADLINE_S"
SEALED_COMPLAINT_AFTER_S = "MESH_EVL_AGG_COMPLAINT_AFTER_S"
SEALED_BAN_COMPLAINTS = "MESH_EVL_AGG_BAN_COMPLAINTS"
SEALED_COMPLAINT_PERIOD_S = "MESH_EVL_AGG_COMPLAINT_PERIOD_S"
SEALED_COMPLAINT_SETTLE_S = "MESH_EVL_AGG_COMPLAINT_SETTLE_S"
SEALED_COMPLAINTS_PER_LEARNER = "MESH_EVL_AGG_COMPLAINTS_PER_LEARNER"
SEALED_COMPLAINT_BAN_S = "MESH_EVL_AGG_COMPLAINT_BAN_S"
SEALED_DEADLINE_KEYS = (SEALED_LEAF_DEADLINE_S, SEALED_COMPLAINT_AFTER_S, SEALED_BAN_COMPLAINTS, SEALED_COMPLAINT_PERIOD_S,
                        SEALED_COMPLAINT_SETTLE_S, SEALED_COMPLAINTS_PER_LEARNER, SEALED_COMPLAINT_BAN_S)
SEALED_KEYS = (SEALED_GROUP_SIZE, SEALED_WINDOW_S, SEALED_FLUSH_S, SEALED_AUDIT) + SEALED_DEADLINE_KEYS
KIND = "evidence_agg"
KIND_COMPLAINT = "evidence_agg_complaint"
KINDS = (KIND, KIND_COMPLAINT)
PREFIX_BAN = "owner-hosts/agg-ban/"
PREFIX_COMPLAINT = "owner-hosts/agg-complaint/"
PREFIX_CONTRADICTED = "owner-hosts/agg-complaint-contradicted/"
PREFIX_LATE = "owner-hosts/agg-late/"
STRIKES_WITHOUT_STANDING = 3           # contradicted complaints inside the period after which a learner's complaints do not count
MAX_COMPLAINT_BYTES = 1 << 20

# COLLUSION: what learners that collude can do with complaints, and the bound.
#
# A relay can check that a complaint is from an admitted learner with a valid session, that the
# rule (which nobody steers: a hash over a seed-signed roster, drawn again every window) put that
# learner under the accused for that slot and window, that the leaf is the learner's own and past
# its deadline, and that no relay received that leaf from the accused in time.  It CANNOT check that
# the learner ever sent the leaf to the accused.  So a colluder that is assigned to an honest
# aggregator can keep its leaf, wait for the deadline, deliver it itself and complain, and the
# complaint counts.
#
# What it takes to get one honest aggregator V banned: K = MESH_EVL_AGG_BAN_COMPLAINTS countable
# complaints inside one period, from K DISTINCT admitted identities, in K DISTINCT (slot, window,
# group).  One identity's complaints against V count once whatever it sends, and two colluders in
# the same group count once.  Fewer than K colluding identities can never ban anyone.  A colluder
# cannot choose its group or its aggregator: with a roster of R learners, S slots and W windows in
# the period it is under V (as aggregator or shadow) in about 2*S*W/R of its (slot, window) draws,
# so at launch shape (S = 96, W = 10, R = 1000: 1.9) nearly every colluder gets an opportunity in
# every period and the number of identities, not luck, is the bound.  (A colluder can also leave the
# roster for a window, which redraws the groups; that changes which opportunities it gets, not how
# many identities are needed.)
#
# What c = f*N colluders can do in total: each identity's complaints count against at most
# M = MESH_EVL_AGG_COMPLAINTS_PER_LEARNER aggregators per period, so at most floor(c*M/K) honest
# aggregators are banned per period.  N = 1000, f = 0.05 (c = 50), M = 4, K = 8, period 600 s: at
# most 25 per ten minutes.  With bans for the run (MESH_EVL_AGG_COMPLAINT_BAN_S absent) they can in
# time ban every honest aggregator (950 in about 6.3 hours); with a ban of one period at most 25 of
# 950 (2.6 percent) are out at any time.
#
# What a ban costs: the banned learner is left out of the signed roster, so it is nobody's
# aggregator and is in no group; its OWN evidence goes to the relay directly and is accepted as
# before aggregation existed.  With every aggregator banned the run is where it was without group
# aggregation: every learner delivers for itself.  No row is lost, altered or folded twice by any
# of this; what colluders can take away is the reduction in deliveries at the relays.
ROSTER_DOMAIN = b"mesh/expert-agg/roster/v1\x00"
ANNOUNCE_DEST = 2_000_000_012          # names the directory in a learner's signed announce; never a slot
_MAGIC = b"MEAG1"
_U32 = struct.Struct("<I")
MAX_LEAVES = 1024


class AggError(ValueError):
    pass


@dataclass(frozen=True)
class AggPolicy:
    group_size: int
    window_s: float
    flush_s: float
    audit_fraction: float
    leaf_deadline_s: float = 0.0          # 0: leaves have no deadline, nobody complains (as before)
    complaint_after_s: float = 0.0
    ban_complaints: int = 0               # 0: complaints are recorded and never ban
    complaint_period_s: float = 0.0
    complaint_settle_s: float = 0.0
    complaints_per_learner: int = 0
    complaint_ban_s: float = 0.0          # 0: a ban on complaints lasts for the run


def sealed_agg_policy(env: Mapping[str, Any] | None) -> AggPolicy | None:
    """The aggregation policy the expert profile seals, or None when it seals none."""
    env = env or {}
    raw = str(env.get(SEALED_GROUP_SIZE, "") or "").strip()
    if not raw:
        for name in SEALED_KEYS:
            if str(env.get(name, "") or "").strip():
                raise AggError(f"{name} is sealed without {SEALED_GROUP_SIZE}")
        return None
    group_size = int(raw)
    if group_size < 2:
        raise AggError(f"{SEALED_GROUP_SIZE} must be at least 2")

    def _num(name: str, default: float) -> float:
        text = str(env.get(name, "") or "").strip()
        return float(text) if text else float(default)

    window_s, flush_s, audit = _num(SEALED_WINDOW_S, 60.0), _num(SEALED_FLUSH_S, 5.0), _num(SEALED_AUDIT, 0.05)
    if not window_s > 0 or not flush_s > 0 or not 0.0 <= audit <= 1.0:
        raise AggError("sealed aggregation window and hold must be positive, the audit share within 0..1")
    if not str(env.get(SEALED_LEAF_DEADLINE_S, "") or "").strip():
        for name in SEALED_DEADLINE_KEYS:
            if str(env.get(name, "") or "").strip():
                raise AggError(f"{name} is sealed without {SEALED_LEAF_DEADLINE_S}")
        return AggPolicy(group_size=group_size, window_s=window_s, flush_s=flush_s, audit_fraction=audit)
    deadline = _num(SEALED_LEAF_DEADLINE_S, 0.0)
    after = _num(SEALED_COMPLAINT_AFTER_S, deadline + 1.0)
    ban = int(_num(SEALED_BAN_COMPLAINTS, 0))
    period = _num(SEALED_COMPLAINT_PERIOD_S, 10.0 * window_s)
    settle = _num(SEALED_COMPLAINT_SETTLE_S, 10.0)
    per_learner = int(_num(SEALED_COMPLAINTS_PER_LEARNER, 4))
    ban_s = _num(SEALED_COMPLAINT_BAN_S, 0.0)
    if deadline < 2.0 * flush_s:
        raise AggError(f"{SEALED_LEAF_DEADLINE_S} must be at least twice the aggregator's hold ({SEALED_FLUSH_S})")
    if after < deadline:
        raise AggError(f"{SEALED_COMPLAINT_AFTER_S} must not be before the leaf's deadline")
    if ban == 1 or ban < 0:
        raise AggError(f"{SEALED_BAN_COMPLAINTS} must be 0 (never) or at least 2")
    if not period > 0 or settle < 0 or per_learner < 1 or ban_s < 0:
        raise AggError("the sealed complaint period must be positive, the settle time and ban length not negative, complaints per learner at least 1")
    return AggPolicy(group_size=group_size, window_s=window_s, flush_s=flush_s, audit_fraction=audit,
                     leaf_deadline_s=deadline, complaint_after_s=after, ban_complaints=ban, complaint_period_s=period,
                     complaint_settle_s=settle, complaints_per_learner=per_learner, complaint_ban_s=ban_s)


# ------------------------------------------------------------------ the rule nobody can steer

def window_index(now_s: float, window_s: float) -> int:
    return int(math.floor(float(now_s) / float(window_s)))


def _h(*parts: Any) -> int:
    text = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "big")


def group_of(run_id: str, slot: int, window: int, participant_id: str, groups: int) -> int:
    return _h("mesh/expert-agg/group", run_id, int(slot), int(window), participant_id) % max(1, int(groups))


def aggregators_of(run_id: str, slot: int, window: int, group: int, roster: Sequence[str]) -> list[str]:
    """The roster in the order of this group's aggregators for this window: the first is the
    aggregator, the second its shadow.  ``roster`` is the trusted, signed list of participant ids."""
    return sorted({str(p) for p in roster},
                  key=lambda pid: (_h("mesh/expert-agg/aggregator", run_id, int(slot), int(window), int(group), pid), pid))


def assignment(run_id: str, slot: int, window: int, sender: str, roster: Sequence[str], group_size: int) -> tuple[int, list[str]]:
    """(group, aggregators in order) of ``sender`` for (slot, window)."""
    groups = max(1, math.ceil(len(set(roster)) / max(1, int(group_size))))
    group = group_of(run_id, slot, window, sender, groups)
    return group, aggregators_of(run_id, slot, window, group, roster)


# ------------------------------------------------------------------------- leaves and aggregates

@dataclass(frozen=True)
class Leaf:
    """One learner's delivery for one slot, as it would hand it to a relay."""

    composer_id: int
    idempotency_key: str
    dest_composer: int
    auth: bytes           # the learner's signed delivery statement (mesh.control.learner_tier)
    payload: bytes        # the kit's evidence batch


def pack_aggregate(leaves: Sequence[Leaf]) -> bytes:
    """The leaves, unchanged, in ascending (composer id, delivery identity)."""
    ordered = sorted(leaves, key=lambda l: (int(l.composer_id), str(l.idempotency_key)))
    out = [_MAGIC, _U32.pack(len(ordered))]
    for leaf in ordered:
        head = json.dumps({"cid": int(leaf.composer_id), "idem": str(leaf.idempotency_key), "dest": int(leaf.dest_composer)},
                          sort_keys=True, separators=(",", ":")).encode("utf-8")
        for part in (head, bytes(leaf.auth), bytes(leaf.payload)):
            out.append(_U32.pack(len(part)))
            out.append(part)
    return b"".join(out)


def unpack_aggregate(payload: bytes) -> list[Leaf]:
    data = memoryview(bytes(payload))
    if bytes(data[:5]) != _MAGIC or len(data) < 9:
        raise AggError("not an aggregate")
    (count,) = _U32.unpack_from(data, 5)
    if not 1 <= count <= MAX_LEAVES:
        raise AggError("an aggregate holds 1 to 1024 leaves")
    off = 9
    leaves: list[Leaf] = []

    def _take() -> bytes:
        nonlocal off
        if off + 4 > len(data):
            raise AggError("truncated aggregate")
        (n,) = _U32.unpack_from(data, off)
        off += 4
        if off + n > len(data):
            raise AggError("truncated aggregate")
        part = bytes(data[off:off + n])
        off += n
        return part

    for _ in range(count):
        head = json.loads(_take().decode("utf-8"))
        auth, body = _take(), _take()
        if not isinstance(head, dict) or set(head) != {"cid", "idem", "dest"}:
            raise AggError("malformed leaf header")
        leaves.append(Leaf(int(head["cid"]), str(head["idem"]), int(head["dest"]), auth, body))
    if off != len(data):
        raise AggError("bytes after the last leaf")
    order = [(l.composer_id, l.idempotency_key) for l in leaves]
    if order != sorted(order) or len(set(order)) != len(order):
        raise AggError("leaves are not in the rule's order")
    return leaves


def leaf_fault(leaf: Leaf, *, run_id: str) -> str:
    """Why this leaf is not what its sender signed ("" when it is).  Needs no key but the one the
    leaf itself names, so an aggregator can and must run it before it forwards a leaf: a leaf that
    fails here inside an aggregate is the aggregator's fault.  Whether the sender is admitted and
    its session valid is NOT checked here (the relay's ordinary guard does that, per leaf)."""
    from mesh.control import learner_tier as LT
    from mesh.wire import cbor, ed25519, ids

    try:
        obj = cbor.decode(bytes(leaf.auth))
        body, sig, proof = obj["body"], obj["sig"], obj["learner_proof"]
        if body.get("run_id") != str(run_id):
            return "another run"
        if int(body.get("dest_composer", -1)) != int(leaf.dest_composer):
            return "signed for another slot"
        if str(body.get("idempotency_key")) != str(leaf.idempotency_key):
            return "signed for another delivery"
        if bytes(body.get("payload_digest") or b"") != hashlib.sha256(bytes(leaf.payload)).digest():
            return "the bytes are not the bytes the sender signed"
        if bytes(body.get("proof_digest") or b"") != hashlib.sha256(bytes(proof)).digest():
            return "the session proof is not the one the sender signed"
        pub = bytes(LT.decode_session_proof(bytes(proof))["leaf"]["node_pubkey"])
        if ids.participant_id(pub) != str(body.get("participant_id")):
            return "the proof names another key"
        ed25519.verify(pub, LT.DOMAIN_EXPERT_EVIDENCE + cbor.encode(body), bytes(sig))
    except Exception as exc:  # noqa: BLE001 - anything malformed is a fault of whoever forwarded it
        return f"malformed or badly signed: {type(exc).__name__}"
    return ""


def leaf_signed_at_ms(leaf_or_auth: Any) -> int:
    """The time inside a leaf's signed statement (0 when unreadable)."""
    from mesh.wire import cbor

    try:
        auth = leaf_or_auth.auth if isinstance(leaf_or_auth, Leaf) else leaf_or_auth
        return int(cbor.decode(bytes(auth))["body"]["signed_at_ms"])
    except Exception:  # noqa: BLE001
        return 0


def statement_fault(auth: bytes, *, run_id: str, participant_id: str, dest_composer: int, idempotency_key: str) -> str:
    """Why ``auth`` is not ``participant_id``'s own signed delivery statement for (slot, delivery identity)
    ("" when it is).  The bytes of the delivery are not needed: the statement names their hash."""
    from mesh.control import learner_tier as LT
    from mesh.wire import cbor, ed25519, ids

    try:
        obj = cbor.decode(bytes(auth))
        body, sig, proof = obj["body"], obj["sig"], obj["learner_proof"]
        if body.get("run_id") != str(run_id) or str(body.get("participant_id")) != str(participant_id):
            return "another run or another learner"
        if int(body.get("dest_composer", -1)) != int(dest_composer) or str(body.get("idempotency_key")) != str(idempotency_key):
            return "signed for another slot or delivery"
        pub = bytes(LT.decode_session_proof(bytes(proof))["leaf"]["node_pubkey"])
        if ids.participant_id(pub) != str(participant_id):
            return "the proof names another key"
        ed25519.verify(pub, LT.DOMAIN_EXPERT_EVIDENCE + cbor.encode(body), bytes(sig))
    except Exception as exc:  # noqa: BLE001
        return f"malformed or badly signed: {type(exc).__name__}"
    return ""


def leaf_sender(leaf: Leaf) -> str:
    """The participant id a leaf's signed statement names ("" when unreadable)."""
    from mesh.wire import cbor

    try:
        return str(cbor.decode(bytes(leaf.auth))["body"]["participant_id"])
    except Exception:  # noqa: BLE001
        return ""


# ------------------------------------------------------------------------------ bans (trusted)

def ban_key(run_id: str, participant_id: str) -> str:
    from mesh.runtime.expert_owner_hosts import _partition

    return _partition(str(run_id)).key(PREFIX_BAN + str(participant_id))


def write_ban(store: Any, run_id: str, participant_id: str, evidence: Mapping[str, Any]) -> None:
    """Record that an aggregator forwarded a leaf its sender never signed.  The record keeps the
    aggregate's identity and digest, the aggregator's signed statement and the leaf's, so anyone
    with the aggregate can check the verdict."""
    from mesh.control.client import Put
    from mesh.wire import cbor

    doc = {"v": 1, "participant_id": str(participant_id), "banned_unix_ms": int(time.time() * 1000)}
    doc.update({str(k): v for k, v in dict(evidence).items()})
    store.txn([], [Put(ban_key(run_id, participant_id), cbor.encode(doc))])


def read_bans(store: Any, run_id: str, *, include_ended: bool = False) -> dict[str, dict[str, Any]]:
    """The ban records in force (a ban on complaints can carry an end, ``until_unix_ms``)."""
    from mesh.runtime.expert_owner_hosts import _partition
    from mesh.wire import cbor

    out: dict[str, dict[str, Any]] = {}
    now_ms = int(time.time() * 1000)
    rows, _rev = store.range_prefix(_partition(str(run_id)).key(PREFIX_BAN), page=256)
    for row in rows:
        try:
            doc = cbor.decode(bytes(row.value))
            if not include_ended and int(doc.get("until_unix_ms") or 0) and now_ms > int(doc["until_unix_ms"]):
                continue
            out[str(doc["participant_id"])] = doc
        except Exception:  # noqa: BLE001
            continue
    return out


# ------------------------------------------------------- complaints and their count (trusted)

def _records(store: Any, run_id: str, prefix: str) -> list[dict[str, Any]]:
    from mesh.runtime.expert_owner_hosts import _partition
    from mesh.wire import cbor

    out = []
    rows, _rev = store.range_prefix(_partition(str(run_id)).key(prefix), page=256)
    for row in rows:
        try:
            doc = cbor.decode(bytes(row.value))
            if isinstance(doc, dict):
                out.append(doc)
        except Exception:  # noqa: BLE001
            continue
    return out


def _put_record(store: Any, run_id: str, name: str, doc: Mapping[str, Any]) -> None:
    from mesh.control.client import Put
    from mesh.runtime.expert_owner_hosts import _partition
    from mesh.wire import cbor

    store.txn([], [Put(_partition(str(run_id)).key(name), cbor.encode(dict(doc)))])


def _complaint_name(doc: Mapping[str, Any]) -> str:
    return f"{doc['aggregator']}/{doc['complainer']}/{int(doc['slot'])}.{int(doc['window'])}.{int(doc['group'])}"


def read_complaints(store: Any, run_id: str) -> list[dict[str, Any]]:
    return _records(store, run_id, PREFIX_COMPLAINT)


def read_contradicted(store: Any, run_id: str) -> list[dict[str, Any]]:
    return _records(store, run_id, PREFIX_CONTRADICTED)


def read_late(store: Any, run_id: str) -> list[dict[str, Any]]:
    return _records(store, run_id, PREFIX_LATE)


def count_complaints(policy: AggPolicy, complaints: Sequence[Mapping[str, Any]], contradicted: Sequence[Mapping[str, Any]],
                     *, now_ms: int, since_ms: Mapping[str, int] | None = None) -> dict[str, list[dict[str, Any]]]:
    """aggregator -> the complaints that COUNT against it now: inside the period, settled, not
    contradicted, from a learner with standing, one per learner and one per (slot, window, group)
    (taken in the order they were received; a learner or a group already counted is skipped)."""
    period_ms, settle_ms = int(policy.complaint_period_s * 1000), int(policy.complaint_settle_s * 1000)
    live_contra = [c for c in contradicted if now_ms - int(c.get("received_unix_ms") or 0) <= period_ms]
    refuted = {_complaint_name(c) for c in contradicted}
    strikes: dict[str, int] = {}
    for c in live_contra:
        strikes[str(c["complainer"])] = strikes.get(str(c["complainer"]), 0) + 1
    out: dict[str, list[dict[str, Any]]] = {}
    seen: dict[str, tuple[set, set]] = {}
    for c in sorted(complaints, key=lambda d: (int(d.get("received_unix_ms") or 0), _complaint_name(d))):
        agg, who = str(c["aggregator"]), str(c["complainer"])
        age = now_ms - int(c.get("received_unix_ms") or 0)
        if age > period_ms or age < settle_ms or _complaint_name(c) in refuted:
            continue
        if int(c.get("received_unix_ms") or 0) <= int((since_ms or {}).get(agg, 0)):
            continue          # counted towards a ban that has ended
        if strikes.get(who, 0) >= STRIKES_WITHOUT_STANDING:
            continue
        learners, groups = seen.setdefault(agg, (set(), set()))
        group = (int(c["slot"]), int(c["window"]), int(c["group"]))
        if who in learners or group in groups:
            continue
        learners.add(who)
        groups.add(group)
        out.setdefault(agg, []).append(dict(c))
    return out


def judge_complaints(store: Any, run_id: str, policy: AggPolicy, *, receipts: Mapping[tuple[str, str], int] | None = None,
                     now_ms: int | None = None) -> list[str]:
    """One pass of the trusted side over the complaint records: contradict the complaints this relay
    can refute from the aggregates it received, then ban every aggregator the sealed number of
    countable complaints names.  Returns the aggregators banned by this pass."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    complaints = read_complaints(store, run_id)
    if not complaints:
        return []
    contradicted = read_contradicted(store, run_id)
    refuted = {_complaint_name(c) for c in contradicted}
    for c in complaints:
        got = (receipts or {}).get((str(c["aggregator"]), str(c["leaf_idempotency_key"])))
        if got is None or _complaint_name(c) in refuted:
            continue
        if int(got) <= int(c.get("leaf_signed_at_ms") or 0) + int(policy.leaf_deadline_s * 1000):
            doc = {"v": 1, "aggregator": str(c["aggregator"]), "complainer": str(c["complainer"]), "slot": int(c["slot"]),
                   "window": int(c["window"]), "group": int(c["group"]), "leaf_idempotency_key": str(c["leaf_idempotency_key"]),
                   "aggregate_received_unix_ms": int(got), "received_unix_ms": now_ms}
            _put_record(store, run_id, PREFIX_CONTRADICTED + _complaint_name(c), doc)
            contradicted.append(doc)
            refuted.add(_complaint_name(c))
    if policy.ban_complaints < 2:
        return []
    bans = read_bans(store, run_id, include_ended=True)
    in_force = read_bans(store, run_id)
    since = {pid: int(doc.get("banned_unix_ms") or 0) for pid, doc in bans.items() if pid not in in_force}
    banned: list[str] = []
    for agg, rows in count_complaints(policy, complaints, contradicted, now_ms=now_ms, since_ms=since).items():
        if len(rows) < policy.ban_complaints or agg in in_force:
            continue
        evidence: dict[str, Any] = {
            "why": f"{len(rows)} complaints from distinct learners in distinct groups (sealed number {policy.ban_complaints})",
            "complaints": [_complaint_name(c) for c in rows],
            "complainers": sorted({str(c["complainer"]) for c in rows}),
        }
        if policy.complaint_ban_s > 0:
            evidence["until_unix_ms"] = now_ms + int(policy.complaint_ban_s * 1000)
        write_ban(store, run_id, agg, evidence)
        banned.append(agg)
    return banned


# ------------------------------------------------------------------------------ the relay's part

def _relay_state(servicer: Any) -> dict[str, Any]:
    # kept on the relay object itself (a table by object id would hand a new relay in the same
    # process the state, the control store and the judge of one that is gone)
    st = getattr(servicer, "_expert_agg_state", None)
    if st is None:
        st = servicer._expert_agg_state = {"policy": None, "policy_known": False, "banned": set(), "bans_read": 0.0,
                                           "lock": threading.Lock(), "banned_here": set(), "receipts": {}, "seed_keys": [],
                                           "judge": None}
    return st


def _start_judge(servicer: Any, st: dict[str, Any], store: Any, run_id: str) -> None:
    """The relay's periodic pass over the complaint records (only under a sealed leaf deadline)."""
    import weakref

    policy: AggPolicy = st["policy"]
    ref = weakref.ref(servicer)
    every = min(5.0, max(0.2, policy.complaint_settle_s / 2.0 if policy.complaint_settle_s > 0 else 1.0))

    def loop() -> None:
        failures = 0
        while failures < 30:
            time.sleep(every)
            srv = ref()
            if srv is None:
                return
            try:
                with st["lock"]:
                    receipts = dict(st["receipts"])
                for agg in judge_complaints(store, run_id, policy, receipts=receipts):
                    with st["lock"]:
                        st["banned"].add(agg)
                    srv._record("aggregators_banned_on_complaints")
                    print(f"AGGREGATOR_BANNED_ON_COMPLAINTS aggregator={agg[:12]}", flush=True)
                failures = 0
            except Exception:  # noqa: BLE001 - the control store was away: try again
                failures += 1
            del srv

    st["judge"] = threading.Thread(target=loop, name="agg-complaints", daemon=True)
    st["judge"].start()


def _relay_accept_complaint(servicer: Any, st: dict[str, Any], policy: AggPolicy, store: Any, header: Any, payload: bytes,
                            complainer: str):
    """A learner's signed complaint that an aggregator held its leaf past the deadline."""
    import base64

    from mesh.runtime.backbone import backbone_pb2 as pb

    def refuse(why: str):
        servicer._record("agg_complaints_refused")
        return pb.DeliverAck(accepted=False, error=f"complaint_refused:{why}")

    if policy.leaf_deadline_s <= 0 or store is None:
        return refuse("not_sealed")
    run_id = str(header.run_id)
    now_ms = int(time.time() * 1000)
    try:
        if len(payload) > MAX_COMPLAINT_BYTES:
            raise AggError("too large")
        doc = json.loads(bytes(payload).decode("utf-8"))
        slot, window, group = int(doc["slot"]), int(doc["window"]), int(doc["group"])
        accused, who, leaf_idem = str(doc["aggregator"]), str(doc["complainer"]), str(doc["leaf_idempotency_key"])
        leaf_auth = base64.b64decode(str(doc["leaf_statement"]), validate=True)
        signed_roster = base64.b64decode(str(doc["roster"]), validate=True)
    except Exception:  # noqa: BLE001
        return refuse("malformed")
    if str(doc.get("run_id")) != run_id or slot != int(header.dest_composer) or who != complainer or accused == who:
        return refuse("names_another_run_slot_or_learner")
    # the rule: by a roster a sealed seed key signed in or beside that window, the accused is the
    # aggregator or the shadow of the complainer's group
    try:
        roster, _banned = verify_roster(signed_roster, st["seed_keys"], run_id=run_id,
                                        max_age_s=policy.complaint_period_s + 2.0 * policy.window_s)
        roster_ts = float(json.loads(signed_roster[64:].decode("utf-8")).get("ts_ms", 0)) / 1000.0
    except Exception as exc:  # noqa: BLE001
        return refuse(f"roster_not_verified:{type(exc).__name__}")
    if abs(window_index(roster_ts, policy.window_s) - window) > 1:
        return refuse("roster_of_another_window")
    back = window_index(now_ms / 1000.0, policy.window_s) - window
    if back < -1 or back * policy.window_s > policy.complaint_period_s:
        return refuse("window_outside_the_period")
    if who not in roster or accused not in roster:
        return refuse("not_on_the_roster")
    g, order = assignment(run_id, slot, window, who, list(roster), policy.group_size)
    if g != group or accused not in order[:2]:
        return refuse("the_rule_did_not_assign_this_aggregator")
    # the leaf: the complainer's own signed statement for that slot, past its deadline
    why = statement_fault(leaf_auth, run_id=run_id, participant_id=who, dest_composer=slot, idempotency_key=leaf_idem)
    if why:
        return refuse(f"leaf_statement:{why}")
    signed_ms = leaf_signed_at_ms(leaf_auth)
    if now_ms < signed_ms + int(policy.leaf_deadline_s * 1000):
        return refuse("before_the_leaf_deadline")
    if abs(window_index(signed_ms / 1000.0, policy.window_s) - window) > 1:
        return refuse("leaf_of_another_window")
    record = {"v": 1, "aggregator": accused, "complainer": who, "slot": slot, "window": window, "group": group,
              "leaf_idempotency_key": leaf_idem, "leaf_signed_at_ms": signed_ms, "leaf_statement": bytes(leaf_auth),
              "complaint_statement": bytes(getattr(header, "signed_rpc_auth", b"") or b""),
              "complaint_sha256": hashlib.sha256(bytes(payload)).digest(), "received_unix_ms": now_ms}
    name = _complaint_name(record)
    with st["lock"]:
        receipt = st["receipts"].get((accused, leaf_idem))
        receipts = dict(st["receipts"])
    try:
        complaints = read_complaints(store, run_id)
        contradicted = read_contradicted(store, run_id)
        period_ms = int(policy.complaint_period_s * 1000)
        strikes = sum(1 for c in contradicted if str(c["complainer"]) == who and now_ms - int(c.get("received_unix_ms") or 0) <= period_ms)
        if strikes >= STRIKES_WITHOUT_STANDING:
            return refuse("no_standing")
        mine = {_complaint_name(c): c for c in complaints
                if str(c["complainer"]) == who and now_ms - int(c.get("received_unix_ms") or 0) <= period_ms}
        if name in mine:
            return pb.DeliverAck(accepted=True, duplicate=True, error="agg-complaint:recorded")
        accused_by_me = {str(c["aggregator"]) for c in mine.values()}
        if accused not in accused_by_me and len(accused_by_me) >= policy.complaints_per_learner:
            return refuse("complaint_limit")
        _put_record(store, run_id, PREFIX_COMPLAINT + name, record)
        servicer._record("agg_complaints_recorded")
        if receipt is not None and int(receipt) <= signed_ms + int(policy.leaf_deadline_s * 1000):
            judge_complaints(store, run_id, policy, receipts=receipts, now_ms=now_ms)
            servicer._record("agg_complaints_contradicted")
            return pb.DeliverAck(accepted=False, error="complaint_refused:contradicted")
        banned = judge_complaints(store, run_id, policy, receipts=receipts, now_ms=now_ms)
    except Exception as exc:  # noqa: BLE001
        return refuse(f"control_store:{type(exc).__name__}")
    for agg in banned:
        with st["lock"]:
            st["banned"].add(agg)
        servicer._record("aggregators_banned_on_complaints")
        print(f"AGGREGATOR_BANNED_ON_COMPLAINTS aggregator={agg[:12]}", flush=True)
    return pb.DeliverAck(accepted=True, error="agg-complaint:recorded" + (":banned" if accused in banned else ""))


def relay_accept_aggregate(servicer: Any, header: Any, payload: bytes, *, relayed: bool, context: Any = None):
    """A relay's answer to a delivery of kind ``evidence_agg`` (called from the relay's mailbox intake);
    None when group aggregation is not sealed (the relay then goes on as it would without this module)."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    def refuse(why: str):
        servicer._record("aggregate_refused")
        return pb.DeliverAck(accepted=False, error=f"aggregate_refused:{why}")

    st = _relay_state(servicer)
    if not st["policy_known"]:
        try:
            from mesh.runtime.legacy_expert_profile import extract_sealed_expert_lane_config

            env = (extract_sealed_expert_lane_config(servicer._sealed_run_object()) or {}).get("env") or {}
            st["policy"] = sealed_agg_policy(env)
            if st["policy"] is not None and st["policy"].leaf_deadline_s > 0:
                from mesh.runtime.expert_delta_seed import sealed_expert_swarm

                swarm = sealed_expert_swarm(env)
                st["seed_keys"] = [bytes(k) for k in (swarm.cfg.seed_keys if swarm is not None else [])]
        except Exception:  # noqa: BLE001
            st["policy"] = None
        st["policy_known"] = True
    policy: AggPolicy | None = st["policy"]
    if policy is None:
        return None          # not sealed: the relay treats this kind as it always did
    guard = servicer._evidence_guard()
    if guard is None:
        return refuse("no_learner_verifier")
    run_id = str(header.run_id)
    digest = hashlib.sha256(payload).digest()
    try:
        verified = guard.verify_signed_evidence(
            auth_bytes=bytes(getattr(header, "signed_rpc_auth", b"") or b""), run_id=run_id,
            dest_composer=int(header.dest_composer), idempotency_key=str(header.idempotency_key), payload_digest=digest,
        )
    except Exception as exc:  # noqa: BLE001
        return refuse(f"aggregator_not_verified:{exc}")
    may_name = getattr(guard, "signer_may_name", None)
    if callable(may_name) and not may_name(verified, int(header.composer_id)):
        return refuse("aggregator_names_another_id")
    agg_pid = str(verified.get("participant_id") if isinstance(verified, dict) else getattr(verified, "participant_id", ""))
    store = getattr(getattr(getattr(guard, "_verifier", None), "admission_store", None), "store", None)
    with st["lock"]:
        if store is not None and time.monotonic() - st["bans_read"] > 5.0:
            try:
                st["banned"] = set(read_bans(store, run_id)) | st["banned_here"]
            except Exception:  # noqa: BLE001
                pass
            st["bans_read"] = time.monotonic()
        banned = agg_pid in st["banned"]
        if policy.leaf_deadline_s > 0 and store is not None and st["judge"] is None:
            _start_judge(servicer, st, store, run_id)
    if str(header.kind) == KIND_COMPLAINT:
        return _relay_accept_complaint(servicer, st, policy, store, header, payload, agg_pid)
    if banned:
        return refuse("aggregator_banned")
    try:
        leaves = unpack_aggregate(payload)
    except AggError as exc:
        return refuse(f"malformed:{exc}")
    if len(leaves) > 4 * policy.group_size + 8:
        return refuse("too_many_leaves")
    for leaf in leaves:
        why = "for another slot than the aggregate" if int(leaf.dest_composer) != int(header.dest_composer) else leaf_fault(leaf, run_id=run_id)
        if why:
            # The aggregator signed an aggregate holding a leaf its sender never signed.
            with st["lock"]:
                st["banned"].add(agg_pid)
                st["banned_here"].add(agg_pid)
            servicer._record("aggregate_refused_bad_leaf")
            servicer._record("aggregators_banned")
            if store is not None:
                try:
                    write_ban(store, run_id, agg_pid, {
                        "why": why, "aggregate_idempotency_key": str(header.idempotency_key), "aggregate_sha256": digest,
                        "aggregator_statement": bytes(getattr(header, "signed_rpc_auth", b"") or b""),
                        "leaf_idempotency_key": str(leaf.idempotency_key), "leaf_statement": bytes(leaf.auth),
                        "leaf_payload_sha256": hashlib.sha256(bytes(leaf.payload)).digest(),
                        "leaves_in_aggregate": len(leaves),
                    })
                except Exception:  # noqa: BLE001 - the refusal stands without the record
                    servicer._record("aggregator_ban_record_failed")
            print(f"AGGREGATE_REFUSED aggregator={agg_pid[:12]} leaf={leaf.idempotency_key[:48]} why={why!r}: "
                  f"aggregator banned, {len(leaves)} leaves not stored", flush=True)
            return pb.DeliverAck(accepted=False, error=f"aggregate_refused:bad_leaf:{why}:aggregator_banned")
    # Every leaf is what its sender signed: each becomes the mailbox row it would have been,
    # through the relay's ordinary intake (session, naming, rate and ownership checks included).
    stored: list[str] = []
    duplicate: list[str] = []
    refused: dict[str, str] = {}
    late: list[str] = []
    deadline_ms = int(policy.leaf_deadline_s * 1000)
    for leaf in leaves:
        if deadline_ms > 0:
            # A leaf past its deadline is not stored out of an aggregate: by now its sender has
            # delivered it itself, or will.  The lateness is the aggregator's.
            arrived_ms = int(time.time() * 1000)
            if arrived_ms > leaf_signed_at_ms(leaf) + deadline_ms:
                refused[leaf.idempotency_key] = "late_from_aggregator"
                late.append(leaf.idempotency_key)
                continue
        head = pb.Header(
            run_id=run_id, membership_epoch=int(getattr(header, "membership_epoch", 0) or 0),
            composer_id=int(leaf.composer_id), node_id=int(leaf.composer_id), dest_composer=int(leaf.dest_composer),
            idempotency_key=str(leaf.idempotency_key), kind="evidence_batch", total_bytes=len(leaf.payload),
            dtype="opaque", signed_rpc_auth=bytes(leaf.auth),
        )
        ack = servicer._accept_mailbox(iter([pb.Frame(header=head, payload=bytes(leaf.payload))]), relayed=relayed, context=context)
        if ack.accepted and ack.duplicate:
            duplicate.append(leaf.idempotency_key)
        elif ack.accepted:
            stored.append(leaf.idempotency_key)
        else:
            refused[leaf.idempotency_key] = str(ack.error or "refused")[:120]
        if deadline_ms > 0:
            # what this relay can later hold against a complaint: the accused did deliver this leaf, and
            # when (whether the relay's ordinary rules then took the leaf is its sender's matter)
            with st["lock"]:
                receipts = st["receipts"]
                receipts[(agg_pid, leaf.idempotency_key)] = arrived_ms
                while len(receipts) > 200_000:
                    receipts.pop(next(iter(receipts)))
    if late:
        servicer._record("aggregate_leaves_late", float(len(late)))
        servicer._record("aggregates_with_late_leaves")
        if store is not None:
            try:
                _put_record(store, run_id, PREFIX_LATE + f"{agg_pid}/{hashlib.sha256(str(header.idempotency_key).encode()).hexdigest()[:24]}", {
                    "v": 1, "aggregator": agg_pid, "aggregate_idempotency_key": str(header.idempotency_key),
                    "late_leaves": len(late), "leaves_in_aggregate": len(leaves), "first_late": late[:8],
                    "received_unix_ms": int(time.time() * 1000)})
            except Exception:  # noqa: BLE001
                servicer._record("aggregate_late_record_failed")
    servicer._record("aggregates_accepted")
    servicer._record("aggregate_leaves_stored", float(len(stored)))
    servicer._record("aggregate_leaves_duplicate", float(len(duplicate)))
    servicer._record("aggregate_leaves_refused", float(len(refused)))
    summary = json.dumps({"stored": stored, "duplicate": duplicate, "refused": refused}, sort_keys=True, separators=(",", ":"))
    return pb.DeliverAck(accepted=True, error="agg:" + summary)


def parse_relay_answer(ack: Any) -> dict[str, Any] | None:
    """The per-leaf result in a relay's answer to an aggregate; None when the aggregate was refused."""
    if not getattr(ack, "accepted", False) or not str(getattr(ack, "error", "") or "").startswith("agg:"):
        return None
    try:
        return json.loads(str(ack.error)[4:])
    except ValueError:
        return None


# ------------------------------------------------------------------- the directory (trusted)

class AggDirectory:
    """Who can aggregate right now, and who is banned: kept by the trusted process beside a relay.

    A learner announces the address of its inbox with the signed statement it uses for evidence
    (so only an admitted learner with a valid session is listed, under the id of its own key);
    the answer is the roster of the last two windows without the banned, signed by the seed."""

    def __init__(self, policy: AggPolicy, *, run_id: str, signing_key: Any, guard: Any, store: Any = None,
                 now: Callable[[], float] = time.time) -> None:
        self.policy = policy
        self.run_id = str(run_id)
        self._key = signing_key
        self._guard = guard
        self._store = store
        self._now = now
        self._lock = threading.Lock()
        self._roster: dict[str, tuple[int, str, float]] = {}     # pid -> (composer id, address, announced at)
        self._banned: set[str] = set()
        self._bans_read = 0.0
        self.counters = {"announces": 0, "announces_refused": 0, "rosters_served": 0}

    @staticmethod
    def announce_body(participant_id: str, composer_id: int, addr: str, window: int) -> bytes:
        return json.dumps({"addr": str(addr), "cid": int(composer_id), "pid": str(participant_id), "window": int(window)},
                          sort_keys=True, separators=(",", ":")).encode("utf-8")

    def announce(self, header: Mapping[str, Any], auth: bytes) -> tuple[bool, str]:
        try:
            pid, cid, addr, window = str(header["pid"]), int(header["cid"]), str(header["addr"]), int(header["window"])
        except (KeyError, TypeError, ValueError):
            self.counters["announces_refused"] += 1
            return False, "malformed"
        if abs(window - window_index(self._now(), self.policy.window_s)) > 1:
            self.counters["announces_refused"] += 1
            return False, "another window"
        try:
            verified = self._guard.verify_signed_evidence(
                auth_bytes=bytes(auth), run_id=self.run_id, dest_composer=ANNOUNCE_DEST,
                idempotency_key=f"agg-announce:{window}",
                payload_digest=hashlib.sha256(self.announce_body(pid, cid, addr, window)).digest(),
            )
            v_pid = str(verified.get("participant_id") if isinstance(verified, dict) else getattr(verified, "participant_id", ""))
            may_name = getattr(self._guard, "signer_may_name", None)
            if v_pid != pid or (callable(may_name) and not may_name(verified, cid)):
                raise AggError("the announce names another participant")
        except Exception as exc:  # noqa: BLE001
            self.counters["announces_refused"] += 1
            return False, f"not verified: {type(exc).__name__}"
        with self._lock:
            self._roster[pid] = (cid, addr, self._now())
        self.counters["announces"] += 1
        return True, ""

    def _refresh_bans(self) -> None:
        if self._store is None or time.monotonic() - self._bans_read < 1.0:
            return
        self._bans_read = time.monotonic()
        try:
            self._banned = set(read_bans(self._store, self.run_id))
        except Exception:  # noqa: BLE001
            pass

    def roster(self) -> bytes:
        """The signed roster: signature (64 bytes) then the JSON body."""
        now = self._now()
        with self._lock:
            self._refresh_bans()
            horizon = now - 2.0 * self.policy.window_s
            for pid in [p for p, (_c, _a, t) in self._roster.items() if t < horizon]:
                del self._roster[pid]
            rows = sorted([pid, cid, addr] for pid, (cid, addr, _t) in self._roster.items() if pid not in self._banned)
            banned = sorted(self._banned)
        body = json.dumps({"run_id": self.run_id, "ts_ms": int(now * 1000), "roster": rows, "banned": banned},
                          sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.counters["rosters_served"] += 1
        return bytes(self._key.sign(ROSTER_DOMAIN + body).signature) + body


def verify_roster(signed: bytes, seed_keys: Sequence[bytes], *, run_id: str, max_age_s: float = 300.0) -> tuple[dict[str, tuple[int, str]], set[str]]:
    """(participant id -> (composer id, address), banned ids) of a seed-signed roster."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    if len(signed) < 64:
        raise AggError("short roster")
    sig, body = bytes(signed[:64]), bytes(signed[64:])
    for key in seed_keys:
        try:
            VerifyKey(bytes(key)).verify(ROSTER_DOMAIN + body, sig)
            break
        except BadSignatureError:
            continue
    else:
        raise AggError("the roster is not signed by a sealed seed key")
    doc = json.loads(body.decode("utf-8"))
    if str(doc.get("run_id")) != str(run_id) or abs(time.time() - float(doc.get("ts_ms", 0)) / 1000.0) > max_age_s:
        raise AggError("the roster is for another run or too old")
    return ({str(p): (int(c), str(a)) for p, c, a in doc.get("roster") or []}, {str(p) for p in doc.get("banned") or []})


# ------------------------------------------------------------------------ a learner's part

class _InboxServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256


class _InboxHandler(socketserver.BaseRequestHandler):
    """One sender's connection: it stays open, and several leaves can be in flight on it (each
    request carries an id; the answers come back in the order the aggregates are delivered)."""

    def handle(self) -> None:
        from mesh.runtime.trunk_syncer import swarm as _swarm

        peer: "AggPeer" = self.server.peer  # type: ignore[attr-defined]
        sock = self.request
        wlock = threading.Lock()

        def answer(head: dict, body: bytes) -> None:
            res = dict(peer.serve(head, body), re=head.get("id"))
            try:
                with wlock:
                    _swarm._send_msg(sock, res)
            except OSError:
                peer.stats["inbox_errors"] += 1

        try:
            sock.settimeout(600.0)
            while True:
                head, body = _swarm._recv_msg(sock)
                threading.Thread(target=answer, args=(head, body), name="agg-leaf", daemon=True).start()
        except Exception:  # noqa: BLE001 - the sender went away, or sent something else
            return


class _Link:
    """A sender's persistent connection to one aggregator's inbox."""

    def __init__(self, addr: str) -> None:
        host, _, port = str(addr).rpartition(":")
        self.sock = socket.create_connection((host, int(port)), timeout=5.0)
        self.sock.settimeout(None)
        self.alive = True
        self._wlock = threading.Lock()
        self._plock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, list]] = {}
        self._next = 1
        threading.Thread(target=self._read, name="agg-link", daemon=True).start()

    def _read(self) -> None:
        from mesh.runtime.trunk_syncer import swarm as _swarm

        try:
            while True:
                head, _body = _swarm._recv_msg(self.sock)
                with self._plock:
                    slot = self._pending.pop(head.get("re"), None)
                if slot is not None:
                    slot[1].append(head)
                    slot[0].set()
        except Exception:  # noqa: BLE001
            pass
        self.close()

    def close(self) -> None:
        self.alive = False
        try:
            self.sock.close()
        except OSError:
            pass
        with self._plock:
            waiting = list(self._pending.values())
            self._pending.clear()
        for ev, _box in waiting:
            ev.set()

    def call(self, head: Mapping[str, Any], payload: bytes, timeout_s: float) -> dict[str, Any] | None:
        from mesh.runtime.trunk_syncer import swarm as _swarm

        ev: threading.Event = threading.Event()
        box: list = []
        with self._plock:
            if not self.alive:
                return None
            rid = self._next
            self._next += 1
            self._pending[rid] = (ev, box)
        try:
            with self._wlock:
                _swarm._send_msg(self.sock, dict(head, id=rid), payload)
        except OSError:
            self.close()
            return None
        if not ev.wait(timeout_s) or not box:
            with self._plock:
                self._pending.pop(rid, None)
            return None
        return dict(box[0])


class _Waiting:
    __slots__ = ("leaf", "done", "result")

    def __init__(self, leaf: Leaf) -> None:
        self.leaf = leaf
        self.done = threading.Event()
        self.result: dict[str, Any] = {"ok": False, "why": "not delivered"}


class AggPeer:
    """A learner as a sender of leaves and as an aggregator of other learners' leaves.

    ``sign(dest_composer, idempotency_key, payload_digest) -> bytes`` makes the learner's signed
    delivery statement; ``deliver(kind, composer_id, dest_composer, idempotency_key, auth, payload)
    -> ack`` delivers to the slot's relay; ``composer_id()`` is the id its session holds now."""

    def __init__(self, policy: AggPolicy, *, run_id: str, participant_id: str, seeds: Sequence[str],
                 seed_keys: Sequence[bytes], sign: Callable[[int, str, bytes], bytes],
                 deliver: Callable[[str, int, int, str, bytes, bytes], Any], composer_id: Callable[[], int],
                 bind_host: str = "127.0.0.1",
                 ask_seed: Callable[[Mapping[str, Any]], tuple[dict, bytes] | None] | None = None) -> None:
        self.policy = policy
        self.run_id = str(run_id)
        self.pid = str(participant_id)
        self.seeds = [str(s) for s in seeds if str(s)]
        self.seed_keys = [bytes(k) for k in seed_keys]
        self._sign, self._deliver, self._cid = sign, deliver, composer_id
        self._bind_host = bind_host
        # How this learner asks its seed: on the transport's persistent connection when one is given
        # (``ExpertDeltaClient.seed_call``); a connection per question otherwise (wire 1 only).
        self._ask_seed = ask_seed or self._ask_seed_by_connection
        self._links: dict[str, _Link] = {}
        self._lock = threading.Lock()
        self._buckets: dict[tuple[int, int, int], tuple[float, list[_Waiting]]] = {}
        self._stop = threading.Event()
        self._server: _InboxServer | None = None
        self.addr = ""
        self._roster: dict[str, tuple[int, str]] = {}
        self._banned: set[str] = set()
        self._locally_banned: set[str] = set()
        self._roster_at = 0.0
        self._roster_signed = b""           # the signed roster ``_roster`` was read from (a complaint carries it)
        self._complained: set[str] = set()
        self._announced_window = -1
        self._carried: dict[str, list[tuple[float, Leaf]]] = {}     # aggregator id -> leaves it carried for this learner
        self.stats: dict[str, Any] = {
            "leaves_through_an_aggregator": 0, "leaves_through_the_shadow": 0, "leaves_delivered_directly": 0,
            "leaves_aggregated_for_itself": 0, "aggregator_refused_or_unreachable": 0,
            "audits": 0, "audits_that_found_the_leaf_missing": 0, "aggregators_banned_by_this_learner": 0,
            "leaves_delivered_again_after_a_ban": 0, "banned_aggregators_seen": 0,
            "aggregates_delivered": 0, "aggregates_refused_by_the_relay": 0, "leaves_in_aggregates": 0,
            "leaves_refused_at_the_inbox": 0, "inbox_errors": 0, "rosters": 0, "roster_failures": 0,
            "leaves_per_aggregate": [],
        }
        if policy.leaf_deadline_s > 0:
            self.stats.update({
                "leaves_not_carried_by_their_deadline": 0, "leaves_delivered_by_the_learner_after_the_deadline": 0,
                "of_them_the_relay_already_had": 0, "leaves_the_relay_called_late": 0, "complaints_filed": 0,
                "complaints_recorded": 0, "complaints_refused": 0, "complaint_refusals": [],
                "leaves_refused_too_close_to_their_deadline": 0,
            })

    # -- life cycle ---------------------------------------------------------------------------
    def start(self) -> str:
        server = _InboxServer((self._bind_host, 0), _InboxHandler)
        server.peer = self  # type: ignore[attr-defined]
        self._server = server
        self.addr = f"{self._bind_host}:{server.server_address[1]}"
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="agg-inbox", daemon=True).start()
        threading.Thread(target=self._flush_loop, name="agg-flush", daemon=True).start()
        return self.addr

    def stop(self) -> None:
        self._stop.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        with self._lock:
            links, self._links = list(self._links.values()), {}
        for link in links:
            link.close()

    # -- the roster ---------------------------------------------------------------------------
    def _ask_seed_by_connection(self, header: Mapping[str, Any]) -> tuple[dict, bytes] | None:
        from mesh.runtime.trunk_syncer import swarm as _swarm

        for seed in self.seeds:
            try:
                head, body, _n = _swarm.request(seed, dict(header), timeout_s=5.0)
            except (OSError, ValueError, _swarm.SwarmError):
                continue
            return dict(head), bytes(body)
        return None

    def refresh(self, *, force: bool = False) -> None:
        """Announce this learner's inbox once a window and read the signed roster (at most once a second)."""
        import base64

        now = time.time()
        window = window_index(now, self.policy.window_s)
        if window != self._announced_window and self.addr:
            cid = int(self._cid())
            body = AggDirectory.announce_body(self.pid, cid, self.addr, window)
            try:
                auth = self._sign(ANNOUNCE_DEST, f"agg-announce:{window}", hashlib.sha256(body).digest())
                got = self._ask_seed({"op": "agg_announce", "pid": self.pid, "cid": cid, "addr": self.addr,
                                      "window": window, "auth": base64.b64encode(auth).decode("ascii")})
                if got is not None and got[0].get("ok"):
                    self._announced_window = window
            except Exception:  # noqa: BLE001 - no session proof yet: announce at the next round
                pass
        if not force and time.monotonic() - self._roster_at < 1.0:
            return
        self._roster_at = time.monotonic()
        got = self._ask_seed({"op": "agg_roster"})
        if got is not None and got[0].get("ok"):
            try:
                roster, banned = verify_roster(got[1], self.seed_keys, run_id=self.run_id)
            except ValueError:
                roster = None
            if roster is not None:
                newly = banned - self._banned
                self._roster, self._banned, self._roster_signed = roster, banned, bytes(got[1])
                self.stats["rosters"] += 1
                if newly:
                    self.stats["banned_aggregators_seen"] += len(newly)
                # Not only the newly banned: a leaf can be recorded as carried after the roster that
                # first showed its aggregator banned was read (the aggregator answers late, and the
                # slots of one round are handed over at the same time).
                self.deliver_what_the_banned_carried()
                return
        self.stats["roster_failures"] += 1

    def deliver_what_the_banned_carried(self) -> None:
        with self._lock:
            due = (self._banned | self._locally_banned) & set(self._carried)
        if due:
            self._deliver_again(due)

    def _deliver_again(self, banned: set[str]) -> None:
        """An aggregator was banned: whatever it carried for this learner goes to the relay directly."""
        horizon = time.monotonic() - 4.0 * self.policy.window_s
        for pid in banned:
            with self._lock:
                rows = self._carried.pop(pid, [])
            for t, leaf in rows:
                if t < horizon:
                    continue
                try:
                    if self.policy.leaf_deadline_s > 0:
                        ack = self._deliver_own(leaf)      # under a statement signed now: the old one may have run out
                    else:
                        ack = self._deliver("evidence_batch", leaf.composer_id, leaf.dest_composer, leaf.idempotency_key, leaf.auth, leaf.payload)
                    if getattr(ack, "accepted", False) and not getattr(ack, "duplicate", False):
                        self.stats["leaves_delivered_again_after_a_ban"] += 1
                except Exception:  # noqa: BLE001
                    continue

    # -- sending a leaf -----------------------------------------------------------------------
    def carry(self, leaf: Leaf) -> tuple[bool, str, bool] | None:
        """Hand one leaf to its group's aggregator (then the shadow).  Returns (accepted, error,
        duplicate) as the relay judged the leaf, or None when no aggregator took it (the caller
        then delivers it itself, as before)."""
        from mesh.runtime.trunk_syncer import swarm as _swarm

        self.refresh()
        if self.policy.leaf_deadline_s > 0:
            return self._carry_by_the_deadline(leaf)
        roster = {pid: v for pid, v in self._roster.items() if pid not in self._banned and pid not in self._locally_banned}
        if self.pid not in roster or len(roster) < 2:
            return None
        window = window_index(time.time(), self.policy.window_s)
        group, order = assignment(self.run_id, leaf.dest_composer, window, self.pid, list(roster), self.policy.group_size)
        for place, target in enumerate(order[:2]):
            if target == self.pid:
                res = self._enqueue(leaf.dest_composer, window, group, leaf)
                via = "leaves_aggregated_for_itself"
            else:
                head = {"op": "leaf", "slot": int(leaf.dest_composer), "window": window, "group": group,
                        "cid": int(leaf.composer_id), "idem": str(leaf.idempotency_key), "auth_len": len(leaf.auth)}
                res = self._send_leaf(roster[target][1], head, bytes(leaf.auth) + bytes(leaf.payload))
                via = "leaves_through_an_aggregator" if place == 0 else "leaves_through_the_shadow"
            if not res.get("ok"):
                self.stats["aggregator_refused_or_unreachable"] += 1
                continue
            self.stats[via] += 1
            if target != self.pid:
                with self._lock:
                    kept = self._carried.setdefault(target, [])
                    kept.append((time.monotonic(), leaf))
                    del kept[:-64]
                if target in self._banned:
                    # banned while it held this leaf: the relay refused its aggregate
                    self._deliver_again({target})
                    return None
                if self._audit_due(leaf):
                    self.stats["audits"] += 1
                    ack = self._deliver("evidence_batch", leaf.composer_id, leaf.dest_composer, leaf.idempotency_key, leaf.auth, leaf.payload)
                    if getattr(ack, "accepted", False) and not getattr(ack, "duplicate", False) and res.get("stored"):
                        # The aggregator said the relay had stored this leaf; the relay had not seen it.
                        self.stats["audits_that_found_the_leaf_missing"] += 1
                        self.stats["aggregators_banned_by_this_learner"] += 1
                        self._locally_banned.add(target)
                        self._deliver_again({target})
                        return True, "", False
            return bool(res.get("stored") or res.get("duplicate")), str(res.get("why", "")), bool(res.get("duplicate"))
        return None

    # -- sending a leaf that has a deadline ---------------------------------------------------
    def _carry_by_the_deadline(self, leaf: Leaf) -> tuple[bool, str, bool] | None:
        """``carry`` under a sealed leaf deadline.  The aggregator is waited for until the sealed
        time after the leaf was signed and no longer.  A leaf it held without delivering in time
        (no answer, or the relay called it late, or it said "stored" and this learner's own delivery
        found it missing) is delivered by this learner under a statement signed now, and when the
        relay had not had it a signed complaint names the aggregator."""
        signed_roster = self._roster_signed
        roster_all = dict(self._roster)
        roster = {pid: v for pid, v in roster_all.items() if pid not in self._banned and pid not in self._locally_banned}
        if self.pid not in roster or len(roster) < 2:
            return None
        signed_s = (leaf_signed_at_ms(leaf) / 1000.0) or time.time()
        give_up_at = time.monotonic() + max(0.0, self.policy.complaint_after_s - (time.time() - signed_s))
        window = window_index(time.time(), self.policy.window_s)
        group, order = assignment(self.run_id, leaf.dest_composer, window, self.pid, list(roster), self.policy.group_size)
        # the complaint must show the rule on the SIGNED roster: when this learner has left someone out
        # of it on its own account the two can differ, and then the relay will not count the complaint
        held_by = ""
        for place, target in enumerate(order[:2]):
            left = give_up_at - time.monotonic()
            if left <= 0.05:
                break
            if target == self.pid:
                res = self._enqueue(leaf.dest_composer, window, group, leaf, wait_s=left)
                via = "leaves_aggregated_for_itself"
            else:
                head = {"op": "leaf", "slot": int(leaf.dest_composer), "window": window, "group": group,
                        "cid": int(leaf.composer_id), "idem": str(leaf.idempotency_key), "auth_len": len(leaf.auth)}
                res = self._send_leaf(roster[target][1], head, bytes(leaf.auth) + bytes(leaf.payload), timeout_s=left)
                via = "leaves_through_an_aggregator" if place == 0 else "leaves_through_the_shadow"
            why = str(res.get("why", ""))
            if not res.get("ok"):
                if "late_from_aggregator" in why:
                    self.stats["leaves_the_relay_called_late"] += 1
                if why in ("no answer in time", "not delivered in time") or "late_from_aggregator" in why:
                    held_by = target if target != self.pid else ""
                    self.stats["leaves_not_carried_by_their_deadline"] += 1
                    break                      # it had the leaf and the time is gone: no second aggregator
                self.stats["aggregator_refused_or_unreachable"] += 1
                continue
            self.stats[via] += 1
            if target != self.pid:
                with self._lock:
                    kept = self._carried.setdefault(target, [])
                    kept.append((time.monotonic(), leaf))
                    del kept[:-64]
                if target in self._banned:
                    self._deliver_again({target})
                    return True, "", False
                if self._audit_due(leaf):
                    self.stats["audits"] += 1
                    ack = self._deliver("evidence_batch", leaf.composer_id, leaf.dest_composer, leaf.idempotency_key, leaf.auth, leaf.payload)
                    if getattr(ack, "accepted", False) and not getattr(ack, "duplicate", False) and res.get("stored"):
                        # The aggregator said the relay had stored this leaf; the relay had not seen it.
                        self.stats["audits_that_found_the_leaf_missing"] += 1
                        self.stats["aggregators_banned_by_this_learner"] += 1
                        self._locally_banned.add(target)
                        self._complain_later(target, leaf, window, group, signed_roster)
                        self._deliver_again({target})
                        return True, "", False
            return bool(res.get("stored") or res.get("duplicate")), why, bool(res.get("duplicate"))
        else:
            if time.time() - signed_s <= max(1.0, self.policy.flush_s):
                return None                    # nobody took it: the caller delivers it as it always did
            # nobody took it and time has passed (an aggregator answered with a refusal after its
            # hold): this learner delivers it under a statement signed now
        if not held_by and time.time() - signed_s <= max(1.0, self.policy.flush_s):
            return None
        try:
            ack = self._deliver_own(leaf)
        except Exception as exc:  # noqa: BLE001
            return False, f"rpc:{type(exc).__name__}", False
        self.stats["leaves_delivered_by_the_learner_after_the_deadline"] += 1
        accepted, duplicate = bool(getattr(ack, "accepted", False)), bool(getattr(ack, "duplicate", False))
        if accepted and duplicate:
            self.stats["of_them_the_relay_already_had"] += 1
        if held_by and accepted and not duplicate:
            self._complain_later(held_by, leaf, window, group, signed_roster)
        return accepted, str(getattr(ack, "error", "") or ""), duplicate

    def _deliver_own(self, leaf: Leaf):
        """This learner's own delivery of a leaf it made, under a statement signed now."""
        try:
            auth = self._sign(int(leaf.dest_composer), str(leaf.idempotency_key), hashlib.sha256(bytes(leaf.payload)).digest())
        except Exception:  # noqa: BLE001 - no session right now: the statement it has
            auth = leaf.auth
        return self._deliver("evidence_batch", leaf.composer_id, leaf.dest_composer, leaf.idempotency_key, auth or leaf.auth, leaf.payload)

    def _complain_later(self, accused: str, leaf: Leaf, window: int, group: int, signed_roster: bytes) -> None:
        """File the complaint once the leaf's deadline has passed (a relay refuses it before)."""
        wait = leaf_signed_at_ms(leaf) / 1000.0 + self.policy.leaf_deadline_s + 0.2 - time.time()
        if wait <= 0:
            self.complain(accused, leaf, window, group, signed_roster)
            return
        t = threading.Timer(wait, self.complain, args=(accused, leaf, window, group, signed_roster))
        t.daemon = True
        t.start()

    def complain(self, accused: str, leaf: Leaf, window: int, group: int, signed_roster: bytes) -> str:
        """One signed complaint to the relay: ``accused`` held this learner's leaf for (slot, window,
        group) past its deadline.  Returns the relay's answer ("" when it was recorded)."""
        import base64

        name = f"{accused}/{int(leaf.dest_composer)}.{int(window)}.{int(group)}"
        with self._lock:
            if name in self._complained:
                return "already filed"
            self._complained.add(name)
        body = json.dumps({
            "v": 1, "run_id": self.run_id, "slot": int(leaf.dest_composer), "window": int(window), "group": int(group),
            "aggregator": str(accused), "complainer": self.pid, "leaf_idempotency_key": str(leaf.idempotency_key),
            "leaf_sha256": hashlib.sha256(bytes(leaf.payload)).hexdigest(),
            "leaf_statement": base64.b64encode(bytes(leaf.auth)).decode("ascii"),
            "roster": base64.b64encode(bytes(signed_roster)).decode("ascii"), "ts_ms": int(time.time() * 1000),
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")
        idem = f"agg-complaint:{int(leaf.dest_composer)}:{int(window)}:{int(group)}:{str(accused)[:24]}"
        for key in ("complaints_filed", "complaints_recorded", "complaints_refused"):
            self.stats.setdefault(key, 0)
        self.stats["complaints_filed"] += 1
        try:
            auth = self._sign(int(leaf.dest_composer), idem, hashlib.sha256(body).digest())
            ack = self._deliver(KIND_COMPLAINT, int(self._cid()), int(leaf.dest_composer), idem, auth, body)
            answer = str(getattr(ack, "error", "") or "")
            ok = bool(getattr(ack, "accepted", False)) and answer.startswith("agg-complaint:")
        except Exception as exc:  # noqa: BLE001
            ok, answer = False, f"rpc:{type(exc).__name__}"
        if ok:
            self.stats["complaints_recorded"] += 1
            return ""
        self.stats["complaints_refused"] += 1
        notes = self.stats.setdefault("complaint_refusals", [])
        notes.append(answer[:120])
        del notes[:-16]
        return answer or "refused"

    def _send_leaf(self, addr: str, head: Mapping[str, Any], payload: bytes, timeout_s: float | None = None) -> dict[str, Any]:
        """One leaf to an aggregator's inbox on this learner's persistent connection to it."""
        for _attempt in range(2):
            with self._lock:
                link = self._links.get(addr)
                if link is not None and not link.alive:
                    link = None
            if link is None:
                try:
                    link = _Link(addr)
                except OSError:
                    return {"ok": False, "why": "unreachable"}
                with self._lock:
                    old = self._links.get(addr)
                    if old is not None and old.alive:
                        link.close()
                        link = old
                    else:
                        self._links[addr] = link
                    while len(self._links) > 64:
                        self._links.pop(next(iter(self._links))).close()
            res = link.call(head, payload, self.policy.flush_s + 45.0 if timeout_s is None else max(0.05, float(timeout_s)))
            if res is not None:
                return res
            if link.alive:
                return {"ok": False, "why": "no answer in time"}
        return {"ok": False, "why": "unreachable"}

    def _audit_due(self, leaf: Leaf) -> bool:
        if self.policy.audit_fraction <= 0.0:
            return False
        return (_h("mesh/expert-agg/audit", self.pid, leaf.idempotency_key) / float(1 << 64)) < self.policy.audit_fraction

    # -- aggregating --------------------------------------------------------------------------
    def serve(self, head: Mapping[str, Any], body: bytes) -> dict[str, Any]:
        if head.get("op") != "leaf":
            return {"ok": False, "why": "unknown"}
        try:
            n = int(head["auth_len"])
            leaf = Leaf(int(head["cid"]), str(head["idem"]), int(head["slot"]), bytes(body[:n]), bytes(body[n:]))
            slot, window, group = int(head["slot"]), int(head["window"]), int(head["group"])
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "why": "malformed"}
        if abs(window - window_index(time.time(), self.policy.window_s)) > 1:
            return {"ok": False, "why": "another window"}
        why = self.check_leaf(leaf)
        if why:
            self.stats["leaves_refused_at_the_inbox"] += 1
            return {"ok": False, "why": f"bad leaf: {why}"}
        if self.policy.leaf_deadline_s > 0:
            # never take a leaf that could not reach the relay before its deadline after a full hold
            age = time.time() - leaf_signed_at_ms(leaf) / 1000.0
            if age > self.policy.leaf_deadline_s - self.policy.flush_s - min(1.0, self.policy.flush_s):
                self.stats["leaves_refused_too_close_to_their_deadline"] += 1
                return {"ok": False, "why": "too close to its deadline"}
        return self._enqueue(slot, window, group, leaf)

    def check_leaf(self, leaf: Leaf) -> str:
        return leaf_fault(leaf, run_id=self.run_id)

    def _enqueue(self, slot: int, window: int, group: int, leaf: Leaf, wait_s: float | None = None) -> dict[str, Any]:
        w = _Waiting(leaf)
        with self._lock:
            first, rows = self._buckets.setdefault((slot, window, group), (time.monotonic(), []))
            rows.append(w)
        if not w.done.wait(self.policy.flush_s + 40.0 if wait_s is None else max(0.05, float(wait_s))):
            return {"ok": False, "why": "not delivered in time"}
        return dict(w.result)

    def _flush_loop(self) -> None:
        while not self._stop.wait(0.05):
            now = time.monotonic()
            due: list[tuple[tuple[int, int, int], list[_Waiting]]] = []
            with self._lock:
                for key, (first, rows) in list(self._buckets.items()):
                    if now - first >= self.policy.flush_s or len(rows) >= self.policy.group_size:
                        due.append((key, rows))
                        del self._buckets[key]
            for key, rows in due:
                try:
                    self._flush(key[0], rows)
                except Exception as exc:  # noqa: BLE001
                    for w in rows:
                        w.result = {"ok": False, "why": f"aggregator error: {type(exc).__name__}"}
                        w.done.set()

    def build_aggregate(self, leaves: Sequence[Leaf]) -> bytes:
        return pack_aggregate(leaves)

    def _flush(self, slot: int, rows: list[_Waiting]) -> None:
        by_id: dict[str, _Waiting] = {}
        for w in rows:
            by_id.setdefault(w.leaf.idempotency_key, w)
        leaves = [w.leaf for w in by_id.values()]
        payload = self.build_aggregate(leaves)
        idem = "agg:" + hashlib.blake2b("\n".join(sorted(by_id)).encode("utf-8"), digest_size=12).hexdigest()
        auth = self._sign(int(slot), idem, hashlib.sha256(payload).digest())
        ack = self._deliver(KIND, int(self._cid()), int(slot), idem, auth, payload)
        answer = parse_relay_answer(ack)
        if answer is None:
            self.stats["aggregates_refused_by_the_relay"] += 1
            why = str(getattr(ack, "error", "") or "refused")[:160]
            for w in rows:
                w.result = self.answer_sender(w.leaf, {"ok": False, "why": why})
                w.done.set()
            return
        self.stats["aggregates_delivered"] += 1
        self.stats["leaves_in_aggregates"] += len(leaves)
        sizes = self.stats["leaves_per_aggregate"]
        sizes.append(len(leaves))
        del sizes[:-512]
        stored, duplicate, refused = set(answer.get("stored") or []), set(answer.get("duplicate") or []), dict(answer.get("refused") or {})
        for w in rows:
            ik = w.leaf.idempotency_key
            res = {"ok": ik in stored or ik in duplicate, "stored": ik in stored, "duplicate": ik in duplicate,
                   "why": str(refused.get(ik, ""))}
            w.result = self.answer_sender(w.leaf, res)
            w.done.set()

    def answer_sender(self, leaf: Leaf, result: dict[str, Any]) -> dict[str, Any]:
        return result

    def summary(self) -> dict[str, Any]:
        out = dict(self.stats)
        if "complaint_refusals" in out:
            out["complaint_refusals"] = list(out["complaint_refusals"])
        sizes = sorted(out.pop("leaves_per_aggregate"))
        out["leaves_per_aggregate_p50"] = sizes[len(sizes) // 2] if sizes else 0
        out["leaves_per_aggregate_max"] = sizes[-1] if sizes else 0
        out["roster_size"] = len(self._roster)
        out["banned_in_the_signed_roster"] = sorted(self._banned)
        out["banned_by_this_learner"] = sorted(self._locally_banned)
        return out
