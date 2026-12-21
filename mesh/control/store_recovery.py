"""The control store after the loss of the host that carried all its voters.

Sealed block ``relay_tier_policy.store_recovery``. Without it nothing here runs and every caller behaves as
before: a store member that is not a certified voter stops head publication, and a store that went backwards
is refused by everyone, for ever.

THE LAYOUT IT IS FOR. Three voters on ONE host (the only placement measured to hold with trusted hosts in
four regions: unpublished engineering notes). The loss of that host takes the fleet's one consistent record with it.

1. THE STANDBY. ``standby_peer_urls``: ONE store member on another host that receives every committed entry
   and never votes (the store's own "learner" member; "standby" here because this project's learners are
   something else). The heads leader maps every store member to a certified voter before each publication
   and refuses any other member; with the block sealed it sets aside exactly the member whose peer addresses
   are the sealed ones, AND ONLY WHILE THAT MEMBER DOES NOT VOTE: the same member promoted to a voter is
   refused as before, and any other stranger is refused as before. The standby is not in the signed voter
   list and holds no key. Its copy is behind the voters by what was committed and not yet delivered to it
   when the voters died (measured: unpublished engineering notes); that is the loss window, and it is NOT zero.

2. THE RESTORE (ops/launch/fine3/store_replica.py ``restore``): three new voters built from the standby's
   database with the original member names, peer names and token are the SAME cluster (same cluster id,
   revisions, leases) at the standby's last revision.

   The restore tool raises the restored store's revision past everything the fleet may have seen and marks
   that point compacted (no revision is given twice; a follower of the store reads it again from the start),
   and, BEFORE the fleet can reach the restored voters, writes the row ``store-restore/pending``. While that
   row is there no head is published, no validator signs an automatic re-entry and no relay uses one: a
   restored store waits for the operator even when nothing a head sealed was lost. The row is a marker,
   not an authority (whoever can write the store can remove it; what such a party cannot do is make the
   statement, and every holder's own floor still stands).

3. THE OPERATOR'S STATEMENT. A store that is behind what the fleet has seen is exactly what an attacker with
   an old copy would present, so every check that refuses it stays: the heads leader, each relay's floor,
   each validator's witness (blackout_quorum.py), and the validators' automatic quorum never signs for it.
   What lets the honest restore through is ONE record signed with the run's operator key (the sealed
   ``legacy_trunk_home.halt_resume_pubkey``; never the root key) that names

   * the cluster and the run;
   * ``restored_head_seq`` with its content id and digest: the newest head of the restored store;
   * ``restored_revision``: the store's revision when the operator looked;
   * ``last_lost_head_seq`` (L): the last head the operator accepts losing. Every head with
     ``restored_head_seq < seq <= L + 1`` is DECLARED LOST: no head with such a sequence is ever published
     again. Publication resumes at ``L + 2`` (the body names the restored head as its predecessor). The one
     extra number is burned on purpose: a holder of head L checks the predecessor digest of a head L + 1
     (pxp2p/src/parallax_trust.rs, validate_control_head) and takes any later sequence as it is;
   * ``last_lost_revision`` (M): store revisions ``restored_revision < rev <= M`` are declared lost.

   A relay, a validator, a home or an owner host that holds a floor ABOVE the restored store accepts the
   store only when the statement covers its own floor (head at or below L, revision at or below M), and
   each accepts one statement once (it keeps the statement's id). The sealed ``max_lost_heads`` bounds
   ``L - restored_head_seq``: a statement that gives up more heads than that is refused by everyone, so
   even the operator key cannot take the fleet back by more than that many heads.

WHAT AN ATTACKER WITH AN OLD COPY GETS. Without the statement: what he got before (refused). With a copy
of an earlier statement and an older store: the statement names a head the older store does not have at
that sequence (refused), or the store is the same head with other rows, and then every process that
accepted the statement once refuses it the second time. With the operator key itself: at most
``max_lost_heads`` heads back, once per statement, and the statement stays in the store's log.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Iterable, Mapping, Sequence

from mesh.control import schema as S
from mesh.control.client import Cmp, Put
from mesh.wire import cbor, ed25519
from mesh.wire.status import DynError, DynStatus as D

POLICY_KEY = "store_recovery"
KEYS = ("v", "standby_peer_urls", "max_lost_heads")
DEFAULT_MAX_LOST_HEADS = 2
MAX_URLS = 4
DOMAIN = b"mesh.store_recovery.operator.v1\x00"
STATEMENT_KEY = "store-restore/current"
LOG_PREFIX = "store-restore/log/"
PENDING_KEY = "store-restore/pending"
_MAX_ROW = 16 * 1024
_FIELDS = ("v", "authority", "run_genesis_id", "run_id", "lineage_id", "etcd_cluster_id", "restored_revision",
           "restored_head_seq", "restored_head_body_cid", "restored_head_body_digest", "last_lost_head_seq",
           "last_lost_revision", "issued_unix_ms")


def _require(cond: bool, status: D, detail: str = "") -> None:
    if not cond:
        raise DynError(status, detail)


# ---------------------------------------------------------------------------------------------
# the sealed block
# ---------------------------------------------------------------------------------------------

def validate(m: Any) -> None:
    """Schema check of ``relay_tier_policy.store_recovery`` (called by ``mesh.control.schema``)."""
    if type(m) is not dict:
        raise DynError(D.RECORD_REJECTED, "store_recovery must be a map")
    unknown = set(m) - set(KEYS)
    if unknown:
        raise DynError(D.UNKNOWN_FIELD, f"store_recovery has {sorted(unknown)}")
    if m.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "store_recovery.v must be 1")
    if "standby_peer_urls" in m:
        urls = m["standby_peer_urls"]
        if type(urls) is not list or not 1 <= len(urls) <= MAX_URLS or len(set(urls)) != len(urls) or any(
                type(u) is not str or not 8 <= len(u) <= 255 or not u.startswith(("http://", "https://")) for u in urls):
            raise DynError(D.RECORD_REJECTED, "store_recovery.standby_peer_urls: 1..4 distinct http(s) URLs")
    if "max_lost_heads" in m and (type(m["max_lost_heads"]) is not int or not 0 <= m["max_lost_heads"] <= 64):
        raise DynError(D.RECORD_REJECTED, "store_recovery.max_lost_heads 0..64")


def policy(run_object: Any) -> dict | None:
    """The sealed block, or None (then nothing of this module is used)."""
    if not isinstance(run_object, Mapping):
        return None
    rtp = run_object.get("relay_tier_policy")
    m = rtp.get(POLICY_KEY) if isinstance(rtp, Mapping) else None
    return dict(m) if isinstance(m, Mapping) and m.get("v") == 1 else None


def max_lost_heads(run_object: Any) -> int:
    p = policy(run_object) or {}
    return int(p.get("max_lost_heads", DEFAULT_MAX_LOST_HEADS))


def operator_pubkey(run_object: Any) -> bytes | None:
    from mesh.control import blackout_quorum as BQ
    return BQ.operator_pubkey(run_object)


# ---------------------------------------------------------------------------------------------
# the standby member
# ---------------------------------------------------------------------------------------------

def without_sealed_standby(run_object: Any, members: Sequence[Any]) -> list:
    """The store's members without the sealed standby.

    Unsealed (or no ``standby_peer_urls``): the list as it is. Sealed: a member whose peer addresses are
    exactly the sealed ones is left out WHEN IT DOES NOT VOTE; the same member as a voter is REFUSED_STATE
    (a standby that votes is a fourth voter nobody certified). A member that only shares one of the
    addresses, and every other stranger, stays in the list for the caller's own bijection check to refuse.
    """
    p = policy(run_object)
    urls = None if p is None else p.get("standby_peer_urls")
    if not urls:
        return list(members)
    want = set(urls)
    out = []
    seen = 0
    for m in members:
        if set(getattr(m, "peer_urls", ()) or ()) == want:
            seen += 1
            _require(bool(getattr(m, "is_learner", False)), D.REFUSED_STATE,
                     f"the sealed store standby (member {int(m.id):x}) is a VOTER: a standby never votes")
            _require(seen == 1, D.REFUSED_STATE, "two store members have the sealed standby's addresses")
            continue
        out.append(m)
    return out


# ---------------------------------------------------------------------------------------------
# the operator's statement
# ---------------------------------------------------------------------------------------------

def _sha256(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


def statement_id(payload: Mapping) -> str:
    return _sha256(cbor.encode(dict(payload))).hex()


def resume_seq(payload: Mapping) -> int:
    """The sequence of the first head published after the restore."""
    r, lost = int(payload["restored_head_seq"]), int(payload["last_lost_head_seq"])
    return r + 1 if lost == r else lost + 2


def _check_payload_shape(payload: Any) -> dict:
    _require(type(payload) is dict and set(payload) == set(_FIELDS), D.RECORD_REJECTED, "store restore statement fields")
    _require(payload["v"] == 1 and payload["authority"] == "operator", D.RECORD_REJECTED, "store restore statement version or authority")
    for k in ("run_genesis_id", "run_id", "lineage_id", "etcd_cluster_id"):
        _require(type(payload[k]) is str and 0 < len(payload[k]) <= 64, D.RECORD_REJECTED, f"store restore statement {k}")
    for k in ("restored_revision", "restored_head_seq", "last_lost_head_seq", "last_lost_revision", "issued_unix_ms"):
        _require(type(payload[k]) is int and payload[k] >= 0, D.RECORD_REJECTED, f"store restore statement {k}")
    for k in ("restored_head_body_cid", "restored_head_body_digest"):
        _require(type(payload[k]) is bytes and 0 < len(payload[k]) <= 64, D.RECORD_REJECTED, f"store restore statement {k}")
    _require(payload["restored_head_seq"] >= 1, D.RECORD_REJECTED, "store restore statement names no head")
    _require(payload["last_lost_head_seq"] >= payload["restored_head_seq"], D.RECORD_REJECTED,
             "last_lost_head_seq is below the restored head")
    _require(payload["last_lost_revision"] >= payload["restored_revision"], D.RECORD_REJECTED,
             "last_lost_revision is below the restored revision")
    return payload


def sign_statement(payload: dict, operator_seed: bytes) -> bytes:
    from mesh.control import open_admission as OA
    _check_payload_shape(payload)
    return cbor.encode({"payload": payload, "operator": {
        "pubkey": OA.public_from_seed(bytes(operator_seed)),
        "sig": OA.sign_bytes(bytes(operator_seed), DOMAIN + cbor.encode(payload))}})


def verify_statement(run_object: Mapping, raw: bytes) -> dict:
    """The payload of a statement signed with the run's sealed operator key, inside the sealed bound; refuses
    anything else (a root-signed or validator-signed record is not a statement)."""
    _require(policy(run_object) is not None, D.REFUSED_POLICY,
             "this run does not seal relay_tier_policy.store_recovery: no store restore statement is accepted")
    key = operator_pubkey(run_object)
    _require(key is not None, D.REFUSED_POLICY,
             "this run seals no operator key (legacy_trunk_home.halt_resume_pubkey): no store restore statement")
    _require(isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= _MAX_ROW, D.RECORD_REJECTED, "store restore statement size")
    try:
        obj = cbor.decode(bytes(raw))
    except Exception:
        raise DynError(D.RECORD_REJECTED, "store restore statement is not a record") from None
    _require(type(obj) is dict and set(obj) == {"payload", "operator"}, D.RECORD_REJECTED, "store restore statement record fields")
    op = obj["operator"]
    _require(type(op) is dict and set(op) == {"pubkey", "sig"} and type(op["pubkey"]) is bytes
             and type(op["sig"]) is bytes and len(op["sig"]) == 64, D.REFUSED_SIGNATURE, "store restore statement signature fields")
    _require(bytes(op["pubkey"]) == key, D.REFUSED_SIGNATURE, "store restore statement is not signed by the sealed operator key")
    payload = _check_payload_shape(obj["payload"])
    try:
        ed25519.verify(key, DOMAIN + cbor.encode(payload), bytes(op["sig"]))
    except Exception as exc:
        raise DynError(D.REFUSED_SIGNATURE, f"invalid operator signature on the store restore statement: {exc}") from None
    binding = S.binding_of(run_object)
    _require(all(payload[k] == binding[k] for k in ("run_genesis_id", "run_id", "lineage_id")), D.WRONG_RUN,
             "store restore statement is for another run")
    lost = payload["last_lost_head_seq"] - payload["restored_head_seq"]
    _require(lost <= max_lost_heads(run_object), D.REFUSED_LIMIT,
             f"store restore statement gives up {lost} heads; the run seals at most {max_lost_heads(run_object)}")
    return payload


def _read_head_body(store, sp: S.Partition, seq: int):
    row, _ = store.get(sp.key(f"heads/{int(seq)}"))
    return row


def statement_matches_store(payload: Mapping, store, sp: S.Partition, *, etcd_cluster_id: str | None) -> str | None:
    """None when the store that answers is the one the statement names: the same cluster, and the restored head
    still at its sequence with the same bytes; else what differs (one word for a log line)."""
    if etcd_cluster_id is None or payload["etcd_cluster_id"] != etcd_cluster_id:
        return "another_cluster"
    row = _read_head_body(store, sp, payload["restored_head_seq"])
    if row is None:
        return "restored_head_missing"
    from mesh.wire import ids
    if ids.cid(row.value) != payload["restored_head_body_cid"] or _sha256(row.value) != payload["restored_head_body_digest"]:
        return "another_head_at_the_restored_seq"
    return None


def read_statement(store, sp: S.Partition, run_object: Mapping, *, etcd_cluster_id: str | None,
                   note=None) -> dict | None:
    """The verified statement in the store that names this store, or None. ``{"payload", "id", "row", "raw"}``.
    A row that does not verify or names another store is skipped, and ``note`` gets one line saying why:
    anyone with the store can write one."""
    if policy(run_object) is None:
        return None
    row, _ = store.get(sp.key(STATEMENT_KEY))
    if row is None:
        return None
    try:
        payload = verify_statement(run_object, row.value)
    except DynError as exc:
        if note is not None:
            note(f"store restore statement refused: {exc.status.name}: {exc}")
        return None
    why = statement_matches_store(payload, store, sp, etcd_cluster_id=etcd_cluster_id)
    if why is not None:
        if note is not None:
            note(f"store restore statement does not name this store: {why}")
        return None
    return {"payload": payload, "id": statement_id(payload), "row": row, "raw": bytes(row.value)}


def mark_restored(store, run_object: Mapping, *, content_revision: int, bump_revision: int, now_ms: int | None = None) -> dict:
    """The restore tool's one write, made while only the tool can reach the restored voters: the marker
    ``store-restore/pending``. ``content_revision``: the last revision of the copy the store was built from;
    ``bump_revision``: how far the revision was raised. Refuses when the run does not seal the block."""
    from mesh.control import blackout_quorum as BQ
    _require(policy(run_object) is not None, D.REFUSED_POLICY,
             "this run does not seal relay_tier_policy.store_recovery: a restored store has no way back in")
    binding = S.binding_of(run_object)
    sp = S.Partition(binding["run_id"], "services")
    durable = BQ.read_durable_head(store, sp)
    doc = {"v": 1, "run_id": str(binding["run_id"]), "content_revision": int(content_revision),
           "bump_revision": int(bump_revision), "restored_head_seq": 0 if durable is None else int(durable["seq"]),
           "marked_unix_ms": int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)}
    res = store.txn([], [Put(sp.key(PENDING_KEY), cbor.encode(doc))])
    _require(res.succeeded, D.RETRY_UNAVAILABLE, "the restore marker was not written")
    return doc


def pending(store, sp: S.Partition, run_object: Mapping) -> dict | None:
    """The restore marker when the run seals the block and the row is there; else None. A row that does not
    decode still counts (``{"unreadable": True}``): a restored store waits for the operator."""
    if policy(run_object) is None:
        return None
    row, _ = store.get(sp.key(PENDING_KEY))
    if row is None:
        return None
    try:
        doc = cbor.decode(row.value)
        return doc if isinstance(doc, dict) else {"unreadable": True}
    except Exception:
        return {"unreadable": True}


def covers(payload: Mapping, *, floor_head_seq: int | None, floor_revision: int | None,
           consumed: Iterable[str] = ()) -> str | None:
    """None when the statement covers a holder's own floor; else why not (one word and its numbers).

    ``floor_head_seq``: the newest head the holder has seen (None: it holds none). ``floor_revision``: the
    highest store revision it has seen (None: it keeps none). ``consumed``: ids of statements it accepted
    before."""
    if statement_id(payload) in set(consumed):
        return "statement_already_used_by_this_holder"
    if floor_head_seq is not None and int(floor_head_seq) > int(payload["last_lost_head_seq"]):
        return (f"head_floor_above_the_statement floor_seq={int(floor_head_seq)} "
                f"last_lost_head_seq={int(payload['last_lost_head_seq'])}")
    if floor_revision is not None and int(floor_revision) > int(payload["last_lost_revision"]):
        return (f"revision_floor_above_the_statement floor_revision={int(floor_revision)} "
                f"last_lost_revision={int(payload['last_lost_revision'])}")
    return None


def authorize(store, run_object: Mapping, *, operator_seed: bytes, etcd_cluster_id: str, last_lost_head_seq: int,
              last_lost_revision: int, now_ms: int | None = None) -> dict:
    """The operator's command after a restore: sign the statement for the store as it stands and put it in the
    store (``store-restore/current``, and a copy that stays under ``store-restore/log/<id>``).

    Refuses when the run does not seal the block or the operator key, when the seed is not that key, when the
    store is another cluster, when it has no head, and when the loss named is over the sealed bound. Holds
    no root key and no validator key. The fleet's processes may be running: each takes the statement at its
    next look.
    """
    from mesh.control import blackout_quorum as BQ
    from mesh.control import open_admission as OA
    _require(policy(run_object) is not None, D.REFUSED_POLICY,
             "this run does not seal relay_tier_policy.store_recovery: the operator key restores no store")
    key = operator_pubkey(run_object)
    _require(key is not None, D.REFUSED_POLICY, "this run seals no operator key (legacy_trunk_home.halt_resume_pubkey)")
    _require(isinstance(operator_seed, (bytes, bytearray)) and len(operator_seed) == 32
             and OA.public_from_seed(bytes(operator_seed)) == key, D.CERT_INVALID,
             "the key given is not the run's sealed operator key")
    now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    binding = S.binding_of(run_object)
    cid = BQ.cluster_id_hex(store)
    _require(cid is not None and cid == str(etcd_cluster_id), D.WRONG_RUN, "the store is not the run's cluster")
    sp = S.Partition(binding["run_id"], "services")
    durable = BQ.read_durable_head(store, sp)
    _require(durable is not None, D.REFUSED_STATE, "no committed heads/current in the store")
    _require(durable["cur"]["lineage_id"] == binding["lineage_id"], D.REFUSED_BINDING, "committed head is of another lineage")
    payload = {
        "v": 1, "authority": "operator",
        "run_genesis_id": str(binding["run_genesis_id"]), "run_id": str(binding["run_id"]),
        "lineage_id": str(binding["lineage_id"]), "etcd_cluster_id": cid,
        "restored_revision": int(durable["revision"]),
        "restored_head_seq": int(durable["seq"]),
        "restored_head_body_cid": bytes(durable["cur"]["body_cid"]),
        "restored_head_body_digest": bytes(durable["cur"]["body_digest"]),
        "last_lost_head_seq": max(int(last_lost_head_seq), int(durable["seq"])),
        "last_lost_revision": max(int(last_lost_revision), int(durable["revision"])),
        "issued_unix_ms": now,
    }
    raw = sign_statement(payload, bytes(operator_seed))
    verify_statement(run_object, raw)             # the sealed bound, before anything is written
    sid = statement_id(payload)
    log_key = sp.key(f"{LOG_PREFIX}{sid}")
    from mesh.control.client import Delete
    res = store.txn([Cmp(sp.key("heads/current"), "MOD", "EQUAL", durable["cur_row"].mod_revision),
                     Cmp(log_key, "VERSION", "EQUAL", 0)],
                    [Put(sp.key(STATEMENT_KEY), raw), Put(log_key, raw), Delete(sp.key(PENDING_KEY))])
    _require(res.succeeded, D.REFUSED_PREDECESSOR, "heads/current moved while the store restore was being authorized")
    return {"ok": True, "authority": "operator", "statement_id": sid, "etcd_cluster_id": cid, "run_id": binding["run_id"],
            "restored_revision": payload["restored_revision"], "restored_head_seq": payload["restored_head_seq"],
            "last_lost_head_seq": payload["last_lost_head_seq"], "last_lost_revision": payload["last_lost_revision"],
            "heads_declared_lost": payload["last_lost_head_seq"] - payload["restored_head_seq"],
            "publication_resumes_at_seq": resume_seq(payload), "issued_unix_ms": now}


def read_log(store, sp: S.Partition, run_object: Mapping) -> list[dict]:
    """Every store restore of the run, each verified with the sealed operator key."""
    out = []
    rows, _ = store.range_prefix(sp.key(LOG_PREFIX))
    for row in rows:
        try:
            p = verify_statement(run_object, row.value)
            out.append({"verified": True, "statement_id": statement_id(p), **{k: (v.hex() if isinstance(v, bytes) else v)
                                                                              for k, v in p.items()}})
        except Exception as exc:
            out.append({"verified": False, "key": str(row.key), "error": f"{type(exc).__name__}: {exc}"})
    return sorted(out, key=lambda e: e.get("issued_unix_ms", 0))


def declared_lost(store, sp: S.Partition, run_object: Mapping | None, seq: int) -> bool:
    """True when head sequence ``seq`` is one a logged, verified store restore statement gave up: it was never
    committed in this store and never will be. Unsealed: False."""
    if policy(run_object) is None:
        return False
    rows, _ = store.range_prefix(sp.key(LOG_PREFIX))
    for row in rows:
        try:
            p = verify_statement(run_object, row.value)
        except DynError:
            continue
        if p["restored_head_seq"] < int(seq) < resume_seq(p):
            return True
    return False


def gap_for(store, sp: S.Partition, run_object: Mapping, *, resumed_seq: int) -> dict | None:
    """The verified statement of the log whose publication resumed at ``resumed_seq``, or None: what explains
    a head whose predecessor is not the head one sequence below it."""
    if policy(run_object) is None:
        return None
    rows, _ = store.range_prefix(sp.key(LOG_PREFIX))
    for row in rows:
        try:
            p = verify_statement(run_object, row.value)
        except Exception:
            continue
        if resume_seq(p) == int(resumed_seq) and p["last_lost_head_seq"] > p["restored_head_seq"]:
            return p
    return None


def main(argv=None) -> int:
    """The operator's commands after the voters' host was lost (the restore itself:
    ops/launch/fine3/store_replica.py). All three verify the signed run object under the pinned root PUBLIC
    key and hold no root key and no validator key.

      mark       the restore tool's marker, written while only the tool can reach the restored voters
      authorize  the operator's signed statement (reads the operator key file; nothing else signs one)
      log        every store restore of the run, each verified with the sealed operator key
    """
    import argparse
    import json
    import os
    from pathlib import Path

    ap = argparse.ArgumentParser(description="the control store after the loss of its voters' host")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mark", "authorize", "log"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True, help="the directory with run-object.cbor and the signed cluster genesis")
        p.add_argument("--etcd-endpoints", required=True, help="client addresses of the RESTORED voters, comma separated")
        if name == "mark":
            p.add_argument("--content-revision", type=int, required=True)
            p.add_argument("--bump-revision", type=int, required=True)
        if name == "authorize":
            p.add_argument("--operator-key", required=True,
                           help="file with the operator's 32-byte key (raw or 64 hex): the key sealed in legacy_trunk_home.halt_resume_pubkey")
            p.add_argument("--last-lost-head-seq", type=int, default=-1,
                           help="the last head given up (default: one above the restored head: a head nobody that survived has seen)")
            p.add_argument("--last-lost-revision", type=int, default=-1,
                           help="the last store revision given up (default: the store's revision now, which the restore raised)")
    args = ap.parse_args(argv)
    from mesh.control import open_admission_cli as OAC
    from mesh.control import production_policy as PP
    run_dir = Path(args.run_dir).resolve()
    ro = PP.verify_and_enforce_run_object_file(run_dir / "run-object.cbor", env=os.environ, where="store_recovery",
                                               as_system_exit=True)
    from mesh.runtime.backbone.tls import set_sealed_transport_security
    set_sealed_transport_security(ro)
    root_pub = PP.resolve_pinned_root_pubkey(run_dir, work_dir=run_dir.parent, env=os.environ)
    if root_pub is None:
        raise SystemExit("REFUSED_MISSING_PINNED_ROOT_KEY: store_recovery: the root public key pin is needed to read the "
                         "signed ClusterGenesis (MESH_ROOT_PUBKEY_PATH or MESH_ROOT_PUBKEY_HEX; the PUBLIC key only)")
    genesis = PP._verify_cluster_genesis_under_root(root_pub, run_dir)
    cluster = str(genesis["etcd_cluster_id"])
    eps = [e.strip() for e in str(args.etcd_endpoints).split(",") if e.strip()]
    store = OAC.open_etcd_store(etcd_endpoints=eps, cluster_id_hex=cluster)
    sp = S.Partition(S.binding_of(ro)["run_id"], "services")
    try:
        if args.cmd == "mark":
            out = mark_restored(store, ro, content_revision=args.content_revision, bump_revision=args.bump_revision)
            print(f"STORE_RESTORE_MARKED {json.dumps(out, sort_keys=True)}", flush=True)
        elif args.cmd == "authorize":
            raw = Path(args.operator_key).read_bytes()
            seed = raw if len(raw) == 32 else bytes.fromhex(raw.decode("ascii").strip())
            from mesh.control import blackout_quorum as BQ
            durable = BQ.read_durable_head(store, sp)
            _require(durable is not None, D.REFUSED_STATE, "no committed heads/current in the store")
            lost_head = args.last_lost_head_seq if args.last_lost_head_seq >= 0 else \
                durable["seq"] + min(1, max_lost_heads(ro))
            lost_rev = args.last_lost_revision if args.last_lost_revision >= 0 else durable["revision"]
            out = authorize(store, ro, operator_seed=seed, etcd_cluster_id=cluster, last_lost_head_seq=lost_head,
                            last_lost_revision=lost_rev)
            print(f"STORE_RESTORE_AUTHORIZED {json.dumps(out, sort_keys=True)}", flush=True)
        else:
            mark = pending(store, sp, ro)
            print(json.dumps({"sealed": policy(ro), "restores": read_log(store, sp, ro), "waiting_for_the_operator": mark},
                             indent=2, sort_keys=True, default=lambda b: b.hex() if isinstance(b, bytes) else str(b)))
    except DynError as exc:
        print(f"REFUSED_STORE_RESTORE: {exc.status.name}: {exc}", flush=True)
        return 2
    finally:
        store.close()
    return 0


__all__ = [
    "DEFAULT_MAX_LOST_HEADS", "KEYS", "LOG_PREFIX", "PENDING_KEY", "POLICY_KEY", "STATEMENT_KEY", "authorize", "covers",
    "declared_lost", "gap_for", "mark_restored", "max_lost_heads", "pending", "policy", "read_log", "read_statement", "resume_seq", "sign_statement",
    "statement_id", "statement_matches_store", "validate", "verify_statement", "without_sealed_standby",
]


if __name__ == "__main__":
    raise SystemExit(main())
