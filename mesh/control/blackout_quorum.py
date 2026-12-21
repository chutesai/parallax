"""Re-entry after a control store stall without the root key: the validators' quorum, or the operator.

WHAT THE STALE-HEAD RULE PROTECTS. A control head is the fleet's signed state at one moment (members,
revocations, fences, policy, relay set). A relay acts only on a head it received within ``timing.T_stale``
of the head's own time, and may publish head N+1 only while it proves its own eligibility from a fresh
head N. Without that rule an old, correctly signed head could be served as the present by whoever stands
between a relay and the rest (a relay cut off from the others, a store put back from an old copy): a fleet
state from before a revocation, a fence or a policy change would live again. After the control store has
stood still for longer than ``T_stale`` the newest committed head is older than the bound for EVERYONE and
no relay can prove anything from it: the rule that stops a replay also stops the honest restart. Someone
who is not a relay must then say three things: (1) the store that answers now is the SAME cluster,
(2) it has NOT GONE BACKWARDS (its revision and its newest head are at or after what was seen before the
stall, and the head seen before is still at its sequence with the same bytes), (3) TIME HAS REALLY MOVED
(the head is old by a clock that is not the asking relay's).

Until now that someone was the root key (``blackout_resume.py``): a person, with the key that should be
offline after the ceremony. With the sealed block ``relay_tier_policy.blackout_reentry`` it is instead:

* THE VALIDATORS, by themselves, for a plain outage. Each validator process keeps a durable WITNESS of the
  store (cluster id, highest revision, newest head sequence and content id, and when by its own clock it
  last saw a fresh head). When the head it reads is stale, each validator INDEPENDENTLY checks (1) to (3)
  against its own witness and its own clock, and that the outage is shorter than the sealed bound
  ``max_outage_s``; only then it signs a re-entry authorization. A relay re-enters on signatures of the
  sealed threshold of validators. A validator without a witness of this run signs nothing.
* THE OPERATOR, for everything else (a longer outage, validators that refuse, a restored store): one record
  signed with the run's operator key (the sealed ``legacy_trunk_home.halt_resume_pubkey``, the key that
  also resumes a halted fragment). The root-signed record is refused in such a run.

WHAT AN AUTHORIZATION IS BOUND TO. Not to a time window that a slow start can miss: to the outage it
resolves. Its payload names the cluster, the stale head (sequence, content id, digest, time) and the store
revision at which ``heads/current`` was last written. The relay's publication of head N+1 is one store
transaction that compares ``heads/current`` and the authorization's own row: when the head moves the
authorization matches nothing, for ever (a store's revisions never repeat). The time fields left are a
replay brake only: a validator signature set older than ``QUORUM_MAX_AGE_MS`` is not used (the validators
sign again every period while the head stays stale, so a relay that looks later finds a newer one), and an
operator record older than ``OPERATOR_MAX_AGE_MS`` is not used (the command can be run again).

WHO CANNOT MAKE OR ABUSE ONE. One relay: it holds no validator key; a row it writes into the store does not
verify, and a real authorization serves only the true newest head. One validator: one signature is below
the threshold. Whoever puts an old store back: the validators' witnesses say the revision and the head went
backwards and they refuse; an old authorization names a ``heads/current`` revision the restored store may
repeat only by being exactly the old state, and then each relay's own durable floor still refuses a head
below what it has seen (``blackout_resume.verify_blackout_reentry``, unchanged).

THE RECORD THAT STAYS. When head N+1 is committed the relay moves the authorization it used to
``blackout-reentry/log/<N>`` (create only): the gap between the times of head N and N+1 is thereby
explained by a record anyone can verify with the sealed keys (``verify_logged``).

Nothing here runs unless the block is sealed.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from mesh.control import schema as S
from mesh.control.client import Cmp, Delete, Put
from mesh.wire import cbor, ed25519, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

log = logging.getLogger(__name__)

POLICY_KEY = "blackout_reentry"
DEFAULT_MAX_PER_DAY = 12
DEFAULT_PERIOD_S = 5.0
DOMAIN_QUORUM = b"mesh.blackout_reentry.quorum.v1\x00"
DOMAIN_OPERATOR = b"mesh.blackout_reentry.operator.v1\x00"
PROPOSAL_KEY = "blackout-reentry/quorum/proposal"
SIG_PREFIX = "blackout-reentry/quorum/sig/"
OPERATOR_KEY = "blackout-reentry/operator"
STORE_RESTORE_AUTHORITY = "operator-store-restore"
LOG_PREFIX = "blackout-reentry/log/"
# A validator signs a proposal whose time is within this of its own clock, and proposes anew past it.
PROPOSAL_FRESH_MS = 45_000
# A relay does not use validator signatures on a proposal older than this (they are renewed while needed).
QUORUM_MAX_AGE_MS = 120_000
# A relay does not use an operator record older than this (the operator runs the command again).
OPERATOR_MAX_AGE_MS = 3_600_000
# How far back a validator walks the head chain from the newest head to the one it witnessed.
MAX_CHAIN_WALK = 256
_MAX_ROW = 16 * 1024
_FIELDS = ("v", "authority", "run_genesis_id", "run_id", "lineage_id", "etcd_cluster_id", "durable_head_seq",
           "durable_head_body_cid", "durable_head_body_digest", "durable_head_time_unix_ms",
           "heads_current_mod_revision", "issued_unix_ms")


def _require(cond: bool, status: D, detail: str = "") -> None:
    if not cond:
        raise DynError(status, detail)


# ---------------------------------------------------------------------------------------------
# the sealed block
# ---------------------------------------------------------------------------------------------

def validate_policy(m: Any) -> None:
    """Schema check of ``relay_tier_policy.blackout_reentry`` (called by ``mesh.control.schema``).

    ``{"v": 1}``: the manual re-entry is the operator's (root-signed records are refused).
    ``max_outage_s`` (60..86400): the validators sign by themselves for an outage up to this long; absent,
    they never do. ``max_per_day`` (1..1000, default 12): re-entries one validator signs in 24 hours.
    """
    if type(m) is not dict:
        raise DynError(D.RECORD_REJECTED, "blackout_reentry must be a map")
    unknown = set(m) - {"v", "max_outage_s", "max_per_day"}
    if unknown:
        raise DynError(D.UNKNOWN_FIELD, f"blackout_reentry has {sorted(unknown)}")
    if m.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "blackout_reentry.v must be 1")
    if "max_outage_s" in m and (type(m["max_outage_s"]) is not int or not 60 <= m["max_outage_s"] <= 86_400):
        raise DynError(D.RECORD_REJECTED, "blackout_reentry.max_outage_s 60..86400")
    if "max_per_day" in m:
        if type(m["max_per_day"]) is not int or not 1 <= m["max_per_day"] <= 1000:
            raise DynError(D.RECORD_REJECTED, "blackout_reentry.max_per_day 1..1000")
        if "max_outage_s" not in m:
            raise DynError(D.RECORD_REJECTED, "blackout_reentry.max_per_day needs max_outage_s")


def policy(run_object: Any) -> dict | None:
    """The sealed block, or None (then nothing of this module is used)."""
    if not isinstance(run_object, Mapping):
        return None
    rtp = run_object.get("relay_tier_policy")
    m = rtp.get(POLICY_KEY) if isinstance(rtp, Mapping) else None
    return dict(m) if isinstance(m, Mapping) and m.get("v") == 1 else None


def automatic(run_object: Any) -> bool:
    """True when the validators may authorize a re-entry by themselves."""
    p = policy(run_object)
    return p is not None and "max_outage_s" in p


def operator_pubkey(run_object: Any) -> bytes | None:
    """The run's ONE operator key: the sealed ``legacy_trunk_home.halt_resume_pubkey`` (the key that resumes a
    halted fragment, mesh/runtime/trunk_syncer/halt_resume.py; no second operator role is made here). None
    when the run seals none, or seals something that is not such a key: then no operator record can be made
    or accepted."""
    if not isinstance(run_object, Mapping) or not isinstance(run_object.get("legacy_trunk_home"), Mapping):
        return None
    from mesh.runtime.trunk_syncer import halt_resume
    try:
        return halt_resume.sealed_pubkey(run_object["legacy_trunk_home"])
    except ValueError:
        return None


# ---------------------------------------------------------------------------------------------
# what the store says about its newest head
# ---------------------------------------------------------------------------------------------

def _sha256(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


def cluster_id_hex(store) -> str | None:
    cid = getattr(store, "cluster_id", None)
    if cid is None:
        store.revision()
        cid = getattr(store, "cluster_id", None)
    return None if cid is None else format(int(cid), "x")


def read_durable_head(store, sp: S.Partition) -> dict | None:
    """``heads/current`` and the body it commits to, checked against each other; None before the first head."""
    cur_row, revision = store.get(sp.key("heads/current"))
    if cur_row is None:
        return None
    cur = S.HEADS_CURRENT.decode(cur_row.value)
    seq = int(cur["seq"])
    head_row, _ = store.get(sp.key(f"heads/{seq}"))
    _require(head_row is not None, D.REFUSED_STATE, f"committed heads/{seq} missing from the store")
    _require(ids.cid(head_row.value) == cur["body_cid"] and _sha256(head_row.value) == cur["body_digest"],
             D.REFUSED_DIGEST, f"heads/{seq} does not match heads/current")
    head = S.CONTROL_HEAD.decode(head_row.value)
    _require(int(head["seq"]) == seq and head["lineage_id"] == cur["lineage_id"], D.REFUSED_BINDING,
             "committed head differs from heads/current")
    return {"cur_row": cur_row, "cur": cur, "head_row": head_row, "head": head, "seq": seq, "revision": int(revision)}


def build_payload(*, authority: str, binding: Mapping, etcd_cluster_id: str, durable: Mapping, issued_unix_ms: int) -> dict:
    return {
        "v": 1, "authority": str(authority),
        "run_genesis_id": str(binding["run_genesis_id"]), "run_id": str(binding["run_id"]),
        "lineage_id": str(binding["lineage_id"]), "etcd_cluster_id": str(etcd_cluster_id),
        "durable_head_seq": int(durable["seq"]),
        "durable_head_body_cid": bytes(durable["cur"]["body_cid"]),
        "durable_head_body_digest": bytes(durable["cur"]["body_digest"]),
        "durable_head_time_unix_ms": int(durable["head"]["time_unix_ms"]),
        "heads_current_mod_revision": int(durable["cur_row"].mod_revision),
        "issued_unix_ms": int(issued_unix_ms),
    }


def _check_payload_shape(payload: Any, authority: str) -> dict:
    _require(type(payload) is dict and set(payload) == set(_FIELDS), D.RECORD_REJECTED, "re-entry payload fields")
    _require(payload["v"] == 1 and payload["authority"] == authority, D.RECORD_REJECTED, "re-entry payload version or authority")
    for k in ("run_genesis_id", "run_id", "lineage_id", "etcd_cluster_id"):
        _require(type(payload[k]) is str and 0 < len(payload[k]) <= 64, D.RECORD_REJECTED, f"re-entry payload {k}")
    for k in ("durable_head_seq", "durable_head_time_unix_ms", "heads_current_mod_revision", "issued_unix_ms"):
        _require(type(payload[k]) is int and payload[k] >= 0, D.RECORD_REJECTED, f"re-entry payload {k}")
    for k in ("durable_head_body_cid", "durable_head_body_digest"):
        _require(type(payload[k]) is bytes and 0 < len(payload[k]) <= 64, D.RECORD_REJECTED, f"re-entry payload {k}")
    return payload


def payload_matches_store(payload: Mapping, *, binding: Mapping, etcd_cluster_id: str | None, durable: Mapping) -> str | None:
    """None when the payload names exactly this run, this cluster and this committed head at this write;
    else what differs (one word for a log line)."""
    if any(payload[k] != binding[k] for k in ("run_genesis_id", "run_id", "lineage_id")):
        return "another_run"
    if etcd_cluster_id is None or payload["etcd_cluster_id"] != etcd_cluster_id:
        return "another_cluster"
    if (payload["durable_head_seq"] != durable["seq"] or payload["durable_head_body_cid"] != durable["cur"]["body_cid"]
            or payload["durable_head_body_digest"] != durable["cur"]["body_digest"]):
        return "another_head"
    if payload["durable_head_time_unix_ms"] != int(durable["head"]["time_unix_ms"]):
        return "another_head_time"
    if payload["heads_current_mod_revision"] != int(durable["cur_row"].mod_revision):
        return "another_store_revision"
    return None


# ---------------------------------------------------------------------------------------------
# the operator's record
# ---------------------------------------------------------------------------------------------

def sign_operator(payload: dict, operator_seed: bytes) -> bytes:
    from mesh.control import open_admission as OA
    _check_payload_shape(payload, "operator")
    return cbor.encode({"payload": payload, "operator": {
        "pubkey": OA.public_from_seed(bytes(operator_seed)),
        "sig": OA.sign_bytes(bytes(operator_seed), DOMAIN_OPERATOR + cbor.encode(payload))}})


def verify_operator(run_object: Mapping, raw: bytes) -> dict:
    """The payload of an operator record signed by the run's sealed operator key; refuses anything else."""
    key = operator_pubkey(run_object)
    _require(key is not None, D.REFUSED_POLICY,
             "this run seals no operator key (legacy_trunk_home.halt_resume_pubkey): no operator re-entry")
    _require(isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= _MAX_ROW, D.RECORD_REJECTED, "operator re-entry size")
    try:
        obj = cbor.decode(bytes(raw))
    except Exception:
        raise DynError(D.RECORD_REJECTED, "operator re-entry is not a record") from None
    _require(type(obj) is dict and set(obj) == {"payload", "operator"}, D.RECORD_REJECTED, "operator re-entry fields")
    op = obj["operator"]
    _require(type(op) is dict and set(op) == {"pubkey", "sig"} and type(op["pubkey"]) is bytes
             and type(op["sig"]) is bytes and len(op["sig"]) == 64, D.REFUSED_SIGNATURE, "operator re-entry signature fields")
    _require(bytes(op["pubkey"]) == key, D.REFUSED_SIGNATURE, "re-entry record is not signed by the sealed operator key")
    payload = _check_payload_shape(obj["payload"], "operator")
    try:
        ed25519.verify(key, DOMAIN_OPERATOR + cbor.encode(payload), bytes(op["sig"]))
    except Exception as exc:
        raise DynError(D.REFUSED_SIGNATURE, f"invalid operator signature on the re-entry record: {exc}") from None
    return payload


def authorize_operator(store, run_object: Mapping, *, operator_seed: bytes, etcd_cluster_id: str,
                       now_ms: int | None = None) -> dict:
    """The operator's command: sign a re-entry for the committed head as it stands and put it in the store.

    Refuses when the run does not seal the block or the operator key, when the seed is not that key, when
    the store is another cluster, and when the head is not stale (nothing to resolve). The relays may be
    running: they take the record at their next look. Holds no root key.
    """
    from mesh.control import open_admission as OA
    _require(policy(run_object) is not None, D.REFUSED_POLICY,
             "this run does not seal relay_tier_policy.blackout_reentry: the operator key authorizes no re-entry")
    key = operator_pubkey(run_object)
    _require(key is not None, D.REFUSED_POLICY, "this run seals no operator key (legacy_trunk_home.halt_resume_pubkey)")
    _require(isinstance(operator_seed, (bytes, bytearray)) and len(operator_seed) == 32
             and OA.public_from_seed(bytes(operator_seed)) == key, D.CERT_INVALID,
             "the key given is not the run's sealed operator key")
    now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    binding = S.binding_of(run_object)
    cid = cluster_id_hex(store)
    _require(cid is not None and cid == str(etcd_cluster_id), D.WRONG_RUN, "the store is not the run's cluster")
    sp = S.Partition(binding["run_id"], "services")
    durable = read_durable_head(store, sp)
    _require(durable is not None, D.REFUSED_STATE, "no committed heads/current in the store")
    _require(durable["cur"]["lineage_id"] == binding["lineage_id"], D.REFUSED_BINDING, "committed head is of another lineage")
    age = now - int(durable["head"]["time_unix_ms"])
    t_stale = int(run_object["timing"]["T_stale"])
    _require(age > t_stale, D.REFUSED_STATE, f"head seq={durable['seq']} is not stale (age={age}ms <= T_stale={t_stale}ms)")
    payload = build_payload(authority="operator", binding=binding, etcd_cluster_id=cid, durable=durable, issued_unix_ms=now)
    raw = sign_operator(payload, bytes(operator_seed))
    res = store.txn([Cmp(sp.key("heads/current"), "MOD", "EQUAL", durable["cur_row"].mod_revision)],
                    [Put(sp.key(OPERATOR_KEY), raw)])
    _require(res.succeeded, D.REFUSED_PREDECESSOR, "heads/current moved while the re-entry was being authorized")
    return {"ok": True, "authority": "operator", "durable_head_seq": durable["seq"], "head_age_s": round(age / 1000.0, 3),
            "heads_current_mod_revision": payload["heads_current_mod_revision"], "issued_unix_ms": now,
            "etcd_cluster_id": cid, "run_id": binding["run_id"]}


# ---------------------------------------------------------------------------------------------
# the validators' signatures
# ---------------------------------------------------------------------------------------------

def _sig_row(payload: dict, sig: bytes) -> bytes:
    return cbor.encode({"digest": _sha256(cbor.encode(payload)), "sig": bytes(sig)})


def read_quorum(store, sp: S.Partition) -> tuple[Any, dict | None, dict[str, bytes]]:
    """``(proposal row, payload or None, {validator_id: sig})`` for the signatures that are over exactly the
    proposal now in the store. Rows that do not parse are skipped: anyone with the store can write one."""
    row, _ = store.get(sp.key(PROPOSAL_KEY))
    if row is None or not row.value or len(row.value) > _MAX_ROW:
        return row, None, {}
    try:
        payload = _check_payload_shape(cbor.decode(row.value), "validators")
    except Exception:
        return row, None, {}
    digest = _sha256(cbor.encode(payload))
    sigs: dict[str, bytes] = {}
    prefix = sp.key(SIG_PREFIX)
    for srow in store.range_prefix(prefix, page=64)[0][:64]:
        vid = str(srow.key)[len(prefix):]
        if not vid or len(vid) > 64 or len(srow.value) > _MAX_ROW:
            continue
        try:
            obj = cbor.decode(srow.value)
        except Exception:
            continue
        if (type(obj) is dict and set(obj) == {"digest", "sig"} and obj["digest"] == digest
                and type(obj["sig"]) is bytes and len(obj["sig"]) == 64):
            sigs[vid] = bytes(obj["sig"])
    return row, payload, sigs


def verify_quorum(run_object: Mapping, payload: dict, sigs: Mapping[str, bytes]) -> tuple[str, ...]:
    """The validators whose signatures stand; refuses below the sealed threshold. Signatures that do not
    verify, and signers that are not validators, are left out (they are not this quorum's fault)."""
    from mesh.control import open_admission as OA
    vmap, _threshold, _ = OA.validator_map(dict(run_object))
    msg = DOMAIN_QUORUM + cbor.encode(payload)
    good = []
    for vid in sorted(sigs):
        pub = vmap.get(vid)
        if pub is None:
            continue
        try:
            ed25519.verify(pub, msg, sigs[vid])
        except Exception:
            continue
        good.append({"validator_id": vid, "sig": bytes(sigs[vid])})
    _require(bool(good), D.REFUSED_SIGNATURE, "no validator signature on the re-entry proposal")
    _payload, signers = OA.verify_validator_quorum(dict(run_object), DOMAIN_QUORUM, {"payload": payload, "signatures": good})
    return signers


# ---------------------------------------------------------------------------------------------
# the relay's side: one authorization for services/heads, or None
# ---------------------------------------------------------------------------------------------

def find_authorization(store, sp: S.Partition, run_object: Mapping, *, binding: Mapping, etcd_cluster_id: str | None,
                       now_ms: int, note: Callable[[str], None] | None = None) -> dict | None:
    """What a relay may re-enter on, in a run that seals the block: the operator's record first, else the
    validators' quorum. ``{"body", "authority", "rows": [(key suffix, Row)], "record": bytes}`` or None.

    A record that is there but does not serve (another head, too old, bad signature, below the threshold)
    is not an error of the relay: it is skipped, and ``note`` gets one line saying why.
    """
    def say(text: str) -> None:
        if note is not None:
            note(text)

    durable = read_durable_head(store, sp)
    if durable is None:
        return None
    max_skew = int(run_object["timing"]["max_skew"])

    def serves(payload: dict, max_age_ms: int, who: str) -> bool:
        why = payload_matches_store(payload, binding=binding, etcd_cluster_id=etcd_cluster_id, durable=durable)
        if why is not None:
            say(f"{who}: {why}")
            return False
        if payload["issued_unix_ms"] > now_ms + max_skew:
            say(f"{who}: issued in the future")
            return False
        if now_ms - payload["issued_unix_ms"] > max_age_ms:
            say(f"{who}: older than {max_age_ms // 1000} s")
            return False
        return True

    def body_of(payload: dict) -> dict:
        return dict(payload)

    # The operator's store restore statement (sealed relay_tier_policy.store_recovery) is also the order to
    # resume on the head it restored: one statement for one event. It serves only while that head is the
    # committed one; it is not taken out when used (validators and homes read it later) and stays logged.
    from mesh.control import store_recovery as SR
    if SR.policy(run_object) is not None:
        if SR.pending(store, sp, run_object) is not None:
            say("the control store was restored and waits for the operator's store restore statement")
            return None
        found = SR.read_statement(store, sp, run_object, etcd_cluster_id=etcd_cluster_id, note=say)
        if found is not None:
            sr = found["payload"]
            if (sr["restored_head_seq"] == durable["seq"] and sr["restored_head_body_cid"] == durable["cur"]["body_cid"]
                    and sr["restored_head_body_digest"] == durable["cur"]["body_digest"]):
                payload = build_payload(authority=STORE_RESTORE_AUTHORITY, binding=binding, etcd_cluster_id=etcd_cluster_id,
                                        durable=durable, issued_unix_ms=sr["issued_unix_ms"])
                return {"body": body_of(payload), "authority": STORE_RESTORE_AUTHORITY, "rows": [(SR.STATEMENT_KEY, found["row"])],
                        "record": found["raw"], "durable": durable, "store_restore": sr}
    op_row, _ = store.get(sp.key(OPERATOR_KEY))
    if op_row is not None:
        try:
            payload = verify_operator(run_object, op_row.value)
        except DynError as exc:
            say(f"operator record refused: {exc.status.name}: {exc}")
        else:
            if serves(payload, OPERATOR_MAX_AGE_MS, "operator record"):
                return {"body": body_of(payload), "authority": "operator", "rows": [(OPERATOR_KEY, op_row)],
                        "record": bytes(op_row.value), "durable": durable}
    if automatic(run_object):
        prow, payload, sigs = read_quorum(store, sp)
        if payload is not None and serves(payload, QUORUM_MAX_AGE_MS, "validators' proposal"):
            try:
                signers = verify_quorum(run_object, payload, sigs)
            except DynError as exc:
                say(f"validators' proposal: {exc}")
            else:
                record = cbor.encode({"payload": payload, "signatures": [
                    {"validator_id": v, "sig": sigs[v]} for v in signers]})
                return {"body": body_of(payload), "authority": "validators", "rows": [(PROPOSAL_KEY, prow)],
                        "record": record, "signers": signers, "durable": durable}
    return None


def log_and_consume(store, sp: S.Partition, *, from_seq: int, new_seq: int, authorization: Mapping) -> bool:
    """After head ``new_seq`` is committed: keep the authorization that was used under ``log/<from_seq>``
    (create only) and take its row out. Best effort; the head is already committed."""
    key_suffix, row = authorization["rows"][0]
    entry = cbor.encode({"v": 1, "authority": authorization["authority"], "from_seq": int(from_seq),
                         "new_seq": int(new_seq), "record": bytes(authorization["record"])})
    log_key = sp.key(f"{LOG_PREFIX}{int(from_seq)}")
    try:
        # the store restore statement stays where it is (others read it); every other record is taken out
        keep = authorization["authority"] == STORE_RESTORE_AUTHORITY
        res = store.txn([Cmp(log_key, "VERSION", "EQUAL", 0), Cmp(sp.key(key_suffix), "MOD", "EQUAL", row.mod_revision)],
                        [Put(log_key, entry), *([] if keep else [Delete(sp.key(key_suffix))])])
        return bool(res.succeeded)
    except Exception:
        return False


def verify_logged(run_object: Mapping, raw: bytes) -> dict:
    """A log entry checked with the sealed keys only: ``{"authority", "from_seq", "new_seq", "payload", "signers"}``."""
    obj = cbor.decode(bytes(raw))
    _require(type(obj) is dict and set(obj) == {"v", "authority", "from_seq", "new_seq", "record"} and obj["v"] == 1,
             D.RECORD_REJECTED, "re-entry log entry fields")
    if obj["authority"] == STORE_RESTORE_AUTHORITY:
        from mesh.control import store_recovery as SR
        sr = SR.verify_statement(run_object, obj["record"])
        _require(sr["restored_head_seq"] == obj["from_seq"] and obj["new_seq"] == SR.resume_seq(sr), D.RECORD_REJECTED,
                 "store restore log entry names another head")
        return {"authority": obj["authority"], "from_seq": obj["from_seq"], "new_seq": obj["new_seq"],
                "payload": sr, "signers": ("operator",)}
    if obj["authority"] == "operator":
        payload, signers = verify_operator(run_object, obj["record"]), ("operator",)
    else:
        env = cbor.decode(obj["record"])
        _require(type(env) is dict and set(env) == {"payload", "signatures"}, D.RECORD_REJECTED, "re-entry log record")
        payload = _check_payload_shape(env["payload"], "validators")
        signers = verify_quorum(run_object, payload, {s["validator_id"]: s["sig"] for s in env["signatures"]})
    _require(payload["durable_head_seq"] == obj["from_seq"] and obj["new_seq"] == obj["from_seq"] + 1,
             D.RECORD_REJECTED, "re-entry log entry names another head")
    return {"authority": obj["authority"], "from_seq": obj["from_seq"], "new_seq": obj["new_seq"],
            "payload": payload, "signers": tuple(signers)}


# ---------------------------------------------------------------------------------------------
# one validator's witness and its decision
# ---------------------------------------------------------------------------------------------

class Witness:
    """One validator's own view of the control store, kept on its own disk, and its own decision to sign.

    ``tick()`` is called every period. While the head is fresh it only records what it sees. When the head
    is stale it checks, with nothing but its own record, its own clock and its own read of the store, the
    rules of the module docstring, and signs or says in one line why not. It never signs for a head below
    its witness, for another cluster, for an outage longer than the sealed bound, or without a witness.
    """

    def __init__(self, *, run_object: Mapping, store, validator_id: str, seed: bytes, state_path: Path,
                 control_pubkey: bytes | None = None, expected_cluster_id: str | None = None,
                 clock_ms: Callable[[], int] | None = None, say: Callable[[str], None] | None = None):
        from mesh.control import open_admission as OA
        self.ro = dict(run_object)
        self.policy = policy(self.ro)
        _require(self.policy is not None and "max_outage_s" in self.policy, D.REFUSED_POLICY,
                 "this run seals no automatic blackout re-entry")
        vmap, _threshold, _ = OA.validator_map(self.ro)
        _require(vmap.get(str(validator_id)) == OA.public_from_seed(bytes(seed)), D.CERT_INVALID,
                 f"{validator_id} with this key is not a validator of the run")
        self.store, self.validator_id, self._seed = store, str(validator_id), bytes(seed)
        self.state_path = Path(state_path)
        self.control_pubkey = control_pubkey
        self.expected_cluster_id = expected_cluster_id
        self.binding = S.binding_of(self.ro)
        self.sp = S.Partition(self.binding["run_id"], "services")
        self.t_stale = int(self.ro["timing"]["T_stale"])
        self.max_skew = int(self.ro["timing"]["max_skew"])
        self.max_outage_ms = int(self.policy["max_outage_s"]) * 1000
        self.max_per_day = int(self.policy.get("max_per_day", DEFAULT_MAX_PER_DAY))
        self._clock = clock_ms or (lambda: int(time.time_ns() // 1_000_000))
        self._say = say or (lambda text: log.info("%s", text))
        self._last_line: tuple[str, float] = ("", 0.0)
        self.state = self._load()

    # -- the durable record ------------------------------------------------------------------
    def _load(self) -> dict | None:
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            # An unreadable record is not "no record": refuse to vouch until a person looks.
            raise DynError(D.REFUSED_STATE, f"blackout witness record {self.state_path} is unreadable: {exc}") from None
        _require(type(st) is dict and st.get("v") == 1 and st.get("run_genesis_id") == self.binding["run_genesis_id"],
                 D.WRONG_RUN, f"blackout witness record {self.state_path} is of another run")
        return st

    def _persist(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(f".{self.state_path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(self.state, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.state_path)
        dfd = os.open(self.state_path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

    def _line(self, text: str, *, every_s: float = 60.0) -> None:
        now = time.monotonic()
        if text != self._last_line[0] or now - self._last_line[1] >= every_s:
            self._last_line = (text, now)
            self._say(text)

    def _refuse(self, reason: str, detail: str = "") -> dict:
        self._line(f"BLACKOUT_WITNESS_REFUSED validator={self.validator_id} reason={reason} {detail}".rstrip())
        return {"signed": False, "reason": reason}

    # -- the checks --------------------------------------------------------------------------
    def _verify_head_signature(self, seq: int, body: bytes, revision: int) -> None:
        if self.control_pubkey is None:
            return
        from mesh.control import head_delivery
        doc = head_delivery.read(self.store, self.sp, int(seq), int(revision))
        signed = envelope.verify("control-head", doc["head"], self.control_pubkey)
        _require(bytes(signed.body_bytes) == bytes(body), D.REFUSED_SIGNATURE,
                 f"the signed head {seq} is not the committed body")

    def _chain_reaches_witness(self, durable: Mapping) -> str | None:
        """None when the committed head is the witnessed head or follows it by an unbroken chain of
        committed bodies (each naming its predecessor's digest); else the reason."""
        st = self.state
        if durable["seq"] < st["head_seq"]:
            return f"head_went_backwards store_seq={durable['seq']} witnessed_seq={st['head_seq']}"
        if durable["seq"] == st["head_seq"]:
            return None if durable["cur"]["body_cid"].hex() == st["head_body_cid"] else \
                f"head_changed_at_witnessed_seq seq={st['head_seq']}"
        if durable["seq"] - st["head_seq"] > MAX_CHAIN_WALK:
            return f"witness_too_far_behind store_seq={durable['seq']} witnessed_seq={st['head_seq']}"
        body = durable["head_row"].value
        seq = durable["seq"]
        while seq > st["head_seq"]:
            below = seq - 1
            prev_row, _ = self.store.get(self.sp.key(f"heads/{below}"))
            if prev_row is None:
                # Sequences an operator's store restore statement declared lost (sealed
                # relay_tier_policy.store_recovery; the statement stays in the store's log): the head that
                # resumed publication names the RESTORED head as its predecessor.
                from mesh.control import store_recovery as SR
                gap = SR.gap_for(self.store, self.sp, self.ro, resumed_seq=seq)
                if gap is None or gap["restored_head_seq"] < st["head_seq"]:
                    return f"head_chain_missing seq={below}"
                below = int(gap["restored_head_seq"])
                prev_row, _ = self.store.get(self.sp.key(f"heads/{below}"))
                if prev_row is None or ids.cid(prev_row.value) != gap["restored_head_body_cid"]:
                    return f"head_chain_missing seq={below}"
            if S.CONTROL_HEAD.decode(body)["predecessor_digest"] != _sha256(prev_row.value):
                return f"head_chain_broken at_seq={seq}"
            body, seq = prev_row.value, below
        return None if ids.cid(body).hex() == st["head_body_cid"] else f"head_changed_at_witnessed_seq seq={st['head_seq']}"

    def _store_restore_accepted(self, cid: str, durable: Mapping, refusal: str) -> bool:
        """True when the store that went backwards is covered by the operator's statement (sealed
        ``relay_tier_policy.store_recovery``): the witness then takes the restored store as its record, once
        per statement, and keeps the statement's id. Unsealed, without a statement, with a statement for
        another store, or with one that does not cover what this validator saw: False, and one line says why."""
        from mesh.control import store_recovery as SR
        if SR.policy(self.ro) is None:
            return False
        st = self.state
        notes: list[str] = []
        try:
            found = SR.read_statement(self.store, self.sp, self.ro, etcd_cluster_id=cid, note=notes.append)
        except Exception as exc:
            notes, found = [f"{type(exc).__name__}: {exc}"], None
        if found is None:
            if notes:
                self._line(f"STORE_RESTORE_STATEMENT_NOT_USED validator={self.validator_id} {notes[0]}")
            return False
        p = found["payload"]
        if durable["seq"] < p["restored_head_seq"]:
            self._line(f"STORE_RESTORE_STATEMENT_NOT_USED validator={self.validator_id} store_head_below_the_statement "
                       f"store_seq={durable['seq']} restored_head_seq={p['restored_head_seq']}")
            return False
        why = SR.covers(p, floor_head_seq=st["head_seq"], floor_revision=st["max_revision"],
                        consumed=st.get("store_restores", []))
        if why is not None:
            self._line(f"STORE_RESTORE_STATEMENT_NOT_USED validator={self.validator_id} {why}")
            return False
        # What this validator saw at or below the restored head must still be there with the same bytes.
        if st["head_seq"] <= p["restored_head_seq"]:
            row, _ = self.store.get(self.sp.key(f"heads/{st['head_seq']}"))
            if row is None or ids.cid(row.value).hex() != st["head_body_cid"]:
                self._line(f"STORE_RESTORE_STATEMENT_NOT_USED validator={self.validator_id} "
                           f"head_changed_at_witnessed_seq seq={st['head_seq']}")
                return False
            seq, body_cid, head_time = st["head_seq"], st["head_body_cid"], st["head_time_unix_ms"]
        else:
            row, _ = self.store.get(self.sp.key(f"heads/{p['restored_head_seq']}"))
            seq, body_cid = int(p["restored_head_seq"]), bytes(p["restored_head_body_cid"]).hex()
            head_time = int(S.CONTROL_HEAD.decode(row.value)["time_unix_ms"])
        self.state = dict(st, max_revision=int(durable["revision"]), head_seq=seq, head_body_cid=body_cid,
                          head_time_unix_ms=head_time, signed_seq=None,
                          store_restores=[*st.get("store_restores", []), found["id"]][-64:])
        self._persist()
        self._line(f"STORE_RESTORE_ACCEPTED validator={self.validator_id} statement={found['id'][:16]} after={refusal} "
                   f"witnessed_revision={st['max_revision']} store_revision={durable['revision']} "
                   f"witnessed_head_seq={st['head_seq']} restored_head_seq={p['restored_head_seq']} "
                   f"last_lost_head_seq={p['last_lost_head_seq']} last_lost_revision={p['last_lost_revision']}", every_s=0.0)
        return True

    def tick(self) -> dict:
        """One look. Returns ``{"signed": bool, "reason": str}`` (``reason`` "fresh" while nothing is wrong)."""
        now = int(self._clock())
        try:
            cid = cluster_id_hex(self.store)
            durable = read_durable_head(self.store, self.sp)
        except DynError as exc:
            return self._refuse("store_state", f"{exc.status.name}: {exc}")
        except Exception as exc:  # the store does not answer: nothing to say, the next look comes
            self._line(f"BLACKOUT_WITNESS_STORE_UNREACHABLE validator={self.validator_id} {type(exc).__name__}")
            return {"signed": False, "reason": "store_unreachable"}
        if durable is None:
            return {"signed": False, "reason": "no_head_yet"}
        st = self.state
        if cid is None or (self.expected_cluster_id is not None and cid != self.expected_cluster_id) \
                or (st is not None and cid != st["etcd_cluster_id"]):
            return self._refuse("another_cluster", f"store={cid} witnessed={None if st is None else st['etcd_cluster_id']}")
        if durable["cur"]["lineage_id"] != self.binding["lineage_id"]:
            return self._refuse("another_lineage")
        from mesh.control import store_recovery as _SR
        if _SR.pending(self.store, self.sp, self.ro) is not None:
            # the restore tool's marker (sealed relay_tier_policy.store_recovery): the store was restored and
            # the operator has not spoken; the validators never vouch for it by themselves
            return self._refuse("store_restored_awaiting_the_operator")
        if st is not None and durable["revision"] < st["max_revision"]:
            # A store that went backwards. Nothing but the operator's signed statement for exactly this
            # store (sealed relay_tier_policy.store_recovery) changes the refusal; the quorum never does.
            if not self._store_restore_accepted(cid, durable, "store_revision_went_backwards"):
                return self._refuse("store_revision_went_backwards",
                                    f"store_revision={durable['revision']} witnessed_revision={st['max_revision']}")
            st = self.state
        if st is not None:
            why = self._chain_reaches_witness(durable)
            # "head_chain_missing": the validator holds a head the statement gave up and looks only after
            # publication has resumed above it (the store's revision was raised, so nothing above caught it)
            if why is not None and why.startswith(("head_went_backwards", "head_chain_missing")) \
                    and self._store_restore_accepted(cid, durable, why.split(" ", 1)[0]):
                st = self.state
                why = self._chain_reaches_witness(durable)
            if why is not None:
                return self._refuse(why.split(" ", 1)[0], why.partition(" ")[2])
        age = now - int(durable["head"]["time_unix_ms"])
        if age <= self.t_stale:
            # A fresh head: record it. (A head in this validator's future is not recorded as seen fresh.)
            if age < -self.max_skew:
                return self._refuse("head_in_the_future", f"by_ms={-age}")
            if st is None or durable["seq"] != st["head_seq"]:
                try:
                    self._verify_head_signature(durable["seq"], durable["head_row"].value, durable["revision"])
                except Exception as exc:
                    return self._refuse("head_signature", f"seq={durable['seq']} {type(exc).__name__}: {exc}")
            keep = [] if st is None else [r for r in st.get("reentries", []) if now - int(r["at"]) < 86_400_000]
            had_sig = bool(st and st.get("signed_seq") is not None)
            self.state = {"v": 1, "run_genesis_id": self.binding["run_genesis_id"], "etcd_cluster_id": cid,
                          "max_revision": durable["revision"], "head_seq": durable["seq"],
                          "head_body_cid": durable["cur"]["body_cid"].hex(),
                          "head_time_unix_ms": int(durable["head"]["time_unix_ms"]), "fresh_seen_unix_ms": now,
                          "reentries": keep, "signed_seq": None,
                          **({"store_restores": st["store_restores"]} if st and st.get("store_restores") else {})}
            self._persist()
            if had_sig:
                try:    # this validator's signature of the outage that is over
                    self.store.txn([], [Delete(self.sp.key(SIG_PREFIX + self.validator_id))])
                except Exception:
                    pass
                self._line(f"BLACKOUT_WITNESS_HEAD_FRESH_AGAIN validator={self.validator_id} seq={durable['seq']}")
            return {"signed": False, "reason": "fresh"}
        # ---- the head is stale by this validator's clock ----
        if st is None:
            return self._refuse("no_witness", "this validator never saw a fresh head of this run: it cannot vouch")
        if age <= self.t_stale + self.max_skew:
            return {"signed": False, "reason": "barely_stale"}
        outage = now - int(st["fresh_seen_unix_ms"])
        if outage > self.max_outage_ms or age > self.max_outage_ms + self.t_stale + self.max_skew:
            return self._refuse("outage_longer_than_sealed_bound",
                                f"outage_s={outage // 1000} head_age_s={age // 1000} max_outage_s={self.max_outage_ms // 1000}: "
                                f"the operator decides")
        if outage < 0:
            return self._refuse("clock_went_backwards", f"by_ms={-outage}")
        try:
            self._verify_head_signature(durable["seq"], durable["head_row"].value, durable["revision"])
        except Exception as exc:
            return self._refuse("head_signature", f"seq={durable['seq']} {type(exc).__name__}: {exc}")
        done = [r for r in st.get("reentries", []) if now - int(r["at"]) < 86_400_000]
        if durable["seq"] not in [int(r["seq"]) for r in done] and len(done) >= self.max_per_day:
            return self._refuse("too_many_reentries_in_24_h", f"signed={len(done)} max_per_day={self.max_per_day}: the operator decides")
        # ---- sign: the proposal in the store when it is exactly what this validator would say, else a new one
        prow, proposal, _sigs = read_quorum(self.store, self.sp)
        mine = build_payload(authority="validators", binding=self.binding, etcd_cluster_id=cid, durable=durable,
                             issued_unix_ms=now)
        if (proposal is not None and abs(now - proposal["issued_unix_ms"]) <= PROPOSAL_FRESH_MS
                and {k: v for k, v in proposal.items() if k != "issued_unix_ms"}
                == {k: v for k, v in mine.items() if k != "issued_unix_ms"}):
            payload = proposal
        else:
            payload = mine
            guard = [Cmp(self.sp.key(PROPOSAL_KEY), "VERSION", "EQUAL", 0)] if prow is None else \
                [Cmp(self.sp.key(PROPOSAL_KEY), "MOD", "EQUAL", prow.mod_revision)]
            guard.append(Cmp(self.sp.key("heads/current"), "MOD", "EQUAL", durable["cur_row"].mod_revision))
            if not self.store.txn(guard, [Put(self.sp.key(PROPOSAL_KEY), cbor.encode(payload))]).succeeded:
                return {"signed": False, "reason": "proposal_moved"}   # another validator wrote one: next look
        from mesh.control import open_admission as OA
        if durable["seq"] not in [int(r["seq"]) for r in done]:
            done.append({"seq": durable["seq"], "at": now})
        self.state = dict(st, reentries=done, signed_seq=durable["seq"], max_revision=max(st["max_revision"], durable["revision"]))
        self._persist()
        sig = OA.sign_partial(DOMAIN_QUORUM, payload, validator_seed=self._seed)
        self.store.txn([Cmp(self.sp.key("heads/current"), "MOD", "EQUAL", durable["cur_row"].mod_revision)],
                       [Put(self.sp.key(SIG_PREFIX + self.validator_id), _sig_row(payload, sig))])
        self._line(f"BLACKOUT_WITNESS_SIGNED validator={self.validator_id} head_seq={durable['seq']} "
                   f"head_age_s={age // 1000} outage_s={outage // 1000} store_revision={durable['revision']} "
                   f"witnessed_seq={st['head_seq']} issued_unix_ms={payload['issued_unix_ms']}", every_s=30.0)
        return {"signed": True, "reason": "signed", "payload": payload}


def run_witness(witness: Witness, stop: threading.Event, *, period_s: float = DEFAULT_PERIOD_S) -> None:
    while not stop.is_set():
        try:
            witness.tick()
        except Exception as exc:  # one bad look never ends the witness
            log.warning("BLACKOUT_WITNESS_LOOK_FAILED validator=%s %s: %s", witness.validator_id, type(exc).__name__, exc)
        stop.wait(period_s)


def start_witness_if_sealed(run_object: Mapping, store, *, validator_id: str, seed: bytes, state_dir: Path,
                            control_pubkey: bytes | None = None, expected_cluster_id: str | None = None,
                            say: Callable[[str], None] | None = None, period_s: float = DEFAULT_PERIOD_S):
    """Called by a validator's signer process, which holds this validator's one key and its own store
    connection: start the witness thread when the run seals the automatic re-entry. Returns
    ``(Witness, stop event)`` or None."""
    if not automatic(run_object):
        return None
    witness = Witness(run_object=run_object, store=store, validator_id=validator_id, seed=seed,
                      state_path=Path(state_dir) / f"{validator_id}.blackout-witness.json",
                      control_pubkey=control_pubkey, expected_cluster_id=expected_cluster_id, say=say)
    stop = threading.Event()
    threading.Thread(target=run_witness, args=(witness, stop), kwargs={"period_s": period_s},
                     name="blackout-witness", daemon=True).start()
    (say or (lambda text: log.info("%s", text)))(
        f"BLACKOUT_WITNESS_STARTED validator={validator_id} max_outage_s={witness.max_outage_ms // 1000} "
        f"max_per_day={witness.max_per_day} head_signature_checked={control_pubkey is not None}")
    return witness, stop


def control_pubkey_of_run_dir(run_dir: Path, run_object: Mapping) -> bytes | None:
    """The control service key that signed the run object the caller has ALREADY verified (the same file,
    the same run): the key the heads are signed with. None when the run directory does not give it."""
    try:
        run_dir = Path(run_dir)
        cert = envelope.open_envelope((run_dir / "control-service-cert.cbor").read_bytes())["_body"]
        pub = bytes(cert["subject_pubkey"])
        body = envelope.verify("run-object", (run_dir / "run-object.cbor").read_bytes(), pub).body
        if len(pub) != 32 or S.binding_of(body) != S.binding_of(run_object):
            return None
        return pub
    except Exception:
        return None


def start_witness_for_signer(run_object: Mapping, store, *, validator_id: str, seed: bytes, state_dir: Path,
                             work_dir: Path | None = None):
    """The one call a validator's signer process makes (``validator_admission_service``): nothing unless
    the run seals the automatic re-entry. A witness that cannot start (an unreadable record, a key that is
    not the validator's) is said in one line and does not stop the signer."""
    if not automatic(run_object):
        return None
    def say(text: str) -> None:
        print(f"[validator-signer] {text} at={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
    try:
        ctrl = control_pubkey_of_run_dir(Path(work_dir) / "run", run_object) if work_dir is not None else None
        expected = getattr(store, "cluster_id", None)
        return start_witness_if_sealed(run_object, store, validator_id=validator_id, seed=seed, state_dir=state_dir,
                                       control_pubkey=ctrl, say=say,
                                       expected_cluster_id=None if expected is None else format(int(expected), "x"))
    except Exception as exc:
        say(f"BLACKOUT_WITNESS_NOT_STARTED validator={validator_id} {type(exc).__name__}: {exc}")
        return None


def main(argv=None) -> int:
    """``python -m mesh.control.blackout_quorum log --work-dir W``: every re-entry this run has made, each
    checked with the sealed keys (who authorized it, for which head, at which store revision), and what is
    waiting now. Reads only; holds no key."""
    import argparse
    ap = argparse.ArgumentParser(description="re-entries after a control store stall: the kept records")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_log = sub.add_parser("log")
    p_log.add_argument("--work-dir", required=True)
    p_log.add_argument("--etcd-endpoints", default="")
    args = ap.parse_args(argv)
    from mesh.control import open_admission_cli as OAC
    from mesh.control import production_policy as PP
    work = Path(args.work_dir).resolve()
    ro = PP.verify_and_enforce_run_object_file(work / "run" / "run-object.cbor", env=os.environ, where="blackout_quorum",
                                               as_system_exit=True)
    from mesh.runtime.backbone.tls import set_sealed_transport_security
    set_sealed_transport_security(ro)
    eps = [e.strip() for e in str(args.etcd_endpoints or "").split(",") if e.strip()]
    store = OAC.open_etcd_store(work_dir=(None if eps else work), etcd_endpoints=(eps or None))
    try:
        sp = S.Partition(S.binding_of(ro)["run_id"], "services")
        rows, _ = store.range_prefix(sp.key(LOG_PREFIX))
        out = []
        for row in sorted(rows, key=lambda r: int(str(r.key).rsplit("/", 1)[-1])):
            try:
                seen = verify_logged(ro, row.value)
                p = seen["payload"]
                out.append({"from_seq": seen["from_seq"], "new_seq": seen["new_seq"], "authority": seen["authority"],
                            "signers": list(seen["signers"]), "verified": True, "issued_unix_ms": p["issued_unix_ms"],
                            "stale_head_time_unix_ms": p["durable_head_time_unix_ms"],
                            "heads_current_mod_revision": p["heads_current_mod_revision"]})
            except Exception as exc:
                out.append({"key": str(row.key), "verified": False, "error": f"{type(exc).__name__}: {exc}"})
        durable = read_durable_head(store, sp)
        now = int(time.time_ns() // 1_000_000)
        pending = [str(r.key)[len(sp.prefix):] for r in store.range_prefix(sp.key("blackout-reentry/"))[0]
                   if not str(r.key).startswith(sp.key(LOG_PREFIX))]
        print(json.dumps({"sealed": policy(ro), "reentries": out, "rows_waiting": pending,
                          "newest_head_seq": None if durable is None else durable["seq"],
                          "newest_head_age_s": None if durable is None else round((now - durable["head"]["time_unix_ms"]) / 1000, 1),
                          "T_stale_s": int(ro["timing"]["T_stale"]) / 1000}, indent=2, sort_keys=True))
        return 0 if all(e.get("verified") for e in out) else 1
    finally:
        store.close()


__all__ = [
    "DOMAIN_OPERATOR", "DOMAIN_QUORUM", "LOG_PREFIX", "OPERATOR_KEY", "POLICY_KEY", "PROPOSAL_KEY", "SIG_PREFIX",
    "Witness", "authorize_operator", "automatic", "find_authorization", "log_and_consume", "operator_pubkey",
    "policy", "read_durable_head", "read_quorum", "start_witness_if_sealed", "validate_policy", "verify_logged",
    "verify_operator", "verify_quorum",
]


if __name__ == "__main__":
    raise SystemExit(main())
