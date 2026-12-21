"""Operator-signed address records for control store voters.

A control store voter has an IDENTITY (a relay peer id with a control-member certificate, sealed in
the cluster genesis) and an ADDRESS (the peer URL of its store member). Head publishing maps the
store's live member list onto the voter identities by peer URL (``quorum.map_members``) and refuses
when the two are not a bijection. The peer URLs came from ``voters.cbor``, a file written once at
the ceremony: a voter whose host was lost could never be brought back at another address, because
a member at a new peer URL maps to no identity and every head is refused from then on.

With the sealed key ``relay_tier_policy.voter_url_records`` the peer and client URLs of a voter
identity may be replaced by a record in the control store, signed by the OPERATOR key whose
root-chained certificate certifies that voter (the same key that certified it at the ceremony).
The identity (peer id, operator, control-member certificate) never changes; only where its store
member is. A record names the run, the voter, a sequence that only grows, and at most four URLs of
each kind; during a move it carries both the old and the new peer URL, so the mapping holds before
and after the member is swapped.

The operator's move of one dead voter (``python -m mesh.control.voter_urls``):

    prepare   publish the record with the old and the new URL, remove the dead member, add the
              new peer URL as a learner member, print the ``--initial-cluster`` value for the new
              member's own start (``launch_common.py etcd-voter --initial-cluster-state existing``)
    promote   promote the new member once it has caught up, then publish the record with the new
              URL alone

Nothing here runs, and no record is read, unless the sealed key is present.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.control import schema as S
from mesh.control.client import AmbiguousCommit, Cmp, EtcdControlStore, Put, StoreError, StoreUnavailable
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

DOMAIN = b"parallax/voter-urls/v1\x00"
PARTITION = "services"
KEY_PREFIX = "cluster/voter-urls/"
MAX_URLS = 4
MAX_RECORD_BYTES = 4096
POLICY_KEY = "voter_url_records"


def gate(run_object: Mapping | None) -> bool:
    """True only when the run seals ``relay_tier_policy.voter_url_records``."""
    if not isinstance(run_object, Mapping):
        return False
    policy = run_object.get("relay_tier_policy")
    return isinstance(policy, Mapping) and policy.get(POLICY_KEY) is True


def record_key(run_id: str, peer_id: bytes) -> str:
    return S.Partition(run_id, PARTITION).key(KEY_PREFIX + bytes(peer_id).hex())


def _check_urls(urls, name: str) -> list[str]:
    if type(urls) is not list or not (0 < len(urls) <= MAX_URLS) or len(set(urls)) != len(urls):
        raise DynError(D.RECORD_REJECTED, f"voter url record: {name} must be 1..{MAX_URLS} distinct URLs")
    for u in urls:
        parts = urlsplit(u) if type(u) is str and len(u) <= 256 else None
        if parts is None or parts.scheme not in ("http", "https") or not parts.hostname or not parts.port \
                or parts.path not in ("", "/") or parts.query or parts.fragment or parts.username:
            raise DynError(D.RECORD_REJECTED, f"voter url record: bad {name} entry")
    return list(urls)


def sign_record(binding: Mapping, *, peer_id: bytes, seq: int, peer_urls: list[str], client_urls: list[str],
                issued_unix_ms: int, operator_seed: bytes) -> bytes:
    if type(seq) is not int or seq < 1:
        raise ValueError("seq must be a positive integer")
    body = {
        "v": 1,
        **S.binding_of(dict(binding)),
        "peer_id": bytes(peer_id),
        "seq": int(seq),
        "peer_urls": _check_urls(list(peer_urls), "peer_urls"),
        "client_urls": _check_urls(list(client_urls), "client_urls"),
        "issued_unix_ms": int(issued_unix_ms),
    }
    raw_body = cbor.encode(body)
    sk = SigningKey(bytes(operator_seed))
    sig = bytes(sk.sign(DOMAIN + raw_body).signature)
    return cbor.encode({"v": 1, "body": raw_body, "kid": ids.kid(bytes(sk.verify_key)), "sig": sig})


def verify_record(raw: bytes, *, binding: Mapping, peer_id: bytes, operator_pubkey: bytes) -> dict:
    """The verified body, or DynError. The signer must be the operator key that certifies this voter."""
    if type(raw) is not bytes or len(raw) > MAX_RECORD_BYTES:
        raise DynError(D.RECORD_REJECTED, "voter url record: size")
    try:
        doc = cbor.decode(raw, max_size=MAX_RECORD_BYTES)
        if set(doc) != {"v", "body", "kid", "sig"} or doc["v"] != 1:
            raise ValueError("fields")
        raw_body, kid, sig = bytes(doc["body"]), bytes(doc["kid"]), bytes(doc["sig"])
        body = cbor.decode(raw_body, max_size=MAX_RECORD_BYTES)
    except DynError:
        raise
    except Exception as exc:
        raise DynError(D.RECORD_REJECTED, f"voter url record: malformed ({type(exc).__name__})") from None
    if kid != ids.kid(bytes(operator_pubkey)):
        raise DynError(D.REFUSED_AUTH, "voter url record: not signed by the voter's operator key")
    try:
        VerifyKey(bytes(operator_pubkey)).verify(DOMAIN + raw_body, sig)
    except BadSignatureError:
        raise DynError(D.BAD_SIGNATURE, "voter url record: bad signature") from None
    want = {"v", "run_genesis_id", "run_id", "lineage_id", "peer_id", "seq", "peer_urls", "client_urls", "issued_unix_ms"}
    if not isinstance(body, dict) or set(body) != want or body["v"] != 1:
        raise DynError(D.RECORD_REJECTED, "voter url record: body fields")
    bound = S.binding_of(dict(binding))
    if any(body[k] != bound[k] for k in ("run_genesis_id", "run_id", "lineage_id")):
        raise DynError(D.REFUSED_BINDING, "voter url record: another run")
    if bytes(body["peer_id"]) != bytes(peer_id):
        raise DynError(D.REFUSED_BINDING, "voter url record: another voter")
    if type(body["seq"]) is not int or body["seq"] < 1 or type(body["issued_unix_ms"]) is not int:
        raise DynError(D.RECORD_REJECTED, "voter url record: seq")
    body["peer_urls"] = _check_urls(body["peer_urls"], "peer_urls")
    body["client_urls"] = _check_urls(body["client_urls"], "client_urls")
    return body


class VoterUrlOverlay:
    """Keeps the voter identities' URLs equal to the newest valid record of each voter.

    ``identity_maps``: every dict peer_id -> ``quorum.MemberIdentity`` that maps members (the relay's
    own, shared with the head service, and the quorum workflow's copy). ``operator_pubkeys``: peer_id
    -> the operator public key from that voter's verified operator certificate. Identities are never
    added or removed; a record for an unknown voter, a record that fails any check, or one whose
    sequence is not above the last applied one is ignored and counted.
    """

    def __init__(self, store, binding: Mapping, identity_maps, operator_pubkeys: Mapping[bytes, bytes]) -> None:
        self.store = store
        self.binding = dict(binding)
        self.maps = list(identity_maps)
        self.operator_pubkeys = {bytes(k): bytes(v) for k, v in operator_pubkeys.items()}
        self.applied_seq: dict[bytes, int] = {}
        self.rejected = 0
        self.last_error = ""

    def refresh(self) -> list[bytes]:
        """Read every voter's record and apply the new ones. Returns the peers whose URLs changed."""
        peers = sorted(self.operator_pubkeys)
        keys = [record_key(self.binding["run_id"], p) for p in peers]
        try:
            rows, _ = self.store.get_many(keys)
        except (StoreUnavailable, StoreError) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []
        changed: list[bytes] = []
        for peer, key in zip(peers, keys):
            row = rows.get(key)
            if row is None:
                continue
            try:
                body = verify_record(bytes(row.value), binding=self.binding, peer_id=peer,
                                     operator_pubkey=self.operator_pubkeys[peer])
            except DynError as exc:
                self.rejected += 1
                self.last_error = str(exc)
                continue
            if body["seq"] <= self.applied_seq.get(peer, 0):
                continue
            for m in self.maps:
                if peer in m:
                    m[peer] = replace(m[peer], peer_urls=tuple(body["peer_urls"]), client_urls=tuple(body["client_urls"]))
            self.applied_seq[peer] = int(body["seq"])
            changed.append(peer)
        return changed


def rebind_pending(workflow, accepted_voter_list: Mapping | None) -> bool:
    """True while a voter's live store member differs from the member id in the accepted head's
    VoterList AND the committed membership is still at that head's revision: a head published now
    would carry a changed VoterList at an unchanged revision, which every acceptor refuses
    ("voter membership regressed or forked") and which would stay in the store as the current head.
    The head publisher waits for ``commit_rebind`` instead. Any read or mapping failure returns
    False: the existing checks of head publishing decide as before."""
    try:
        cur, _ = workflow._membership()
        if accepted_voter_list is None or accepted_voter_list["membership_revision"] != cur["membership_revision"]:
            return False
        _voters, _learners, members, _ecid = workflow.readback()
        by_peer = workflow.map_members(members)
    except (DynError, StoreError, StoreUnavailable):
        return False
    listed = {bytes(m["peer_id"]): m["etcd_member_id"]
              for m in list(accepted_voter_list["voters"]) + list(accepted_voter_list["learners"])}
    return any(listed.get(p) != format(m.id, "x") for p, m in by_peer.items())


def commit_rebind(workflow, guard, accepted_voter_list: Mapping | None):
    """Commit ``membership_revision + 1`` when the store member behind a voter identity was replaced.

    A head's VoterList names each voter's store member id. Two heads at the SAME membership
    revision must carry the same VoterList (``head_sources._successor``: "voter membership
    regressed or forked"), so after a member is replaced under an unchanged set of voter
    identities every head is refused until the committed membership moves to a new revision.
    That is what this does, as the quorum service leader, in one transaction: the membership row
    (same voters and learners, term and revision + 1) and the member-added revision of each voter
    whose member changed.

    It acts only when ALL of these hold, and returns None otherwise:
      * a head at the committed revision has been accepted (so this cannot run twice for one move);
      * the store's live member list maps one-to-one onto the voter identities (the address records
        have been applied) and its voters and learners are exactly the committed ones (the
        replacement is complete: the new member is promoted, the old one removed);
      * at least one voter's member id differs from the one in that accepted head's VoterList.
    """
    from mesh.control import txn as T
    cur, mrow = workflow._membership()
    if accepted_voter_list is None or accepted_voter_list["membership_revision"] != cur["membership_revision"]:
        return None
    voters, learners, members, ecid = workflow.readback()
    if voters != cur["voter_ids"] or learners != cur["learner_ids"] or ecid != cur["etcd_cluster_id"]:
        return None
    by_peer = workflow.map_members(members)
    listed = {bytes(m["peer_id"]): m["etcd_member_id"]
              for m in list(accepted_voter_list["voters"]) + list(accepted_voter_list["learners"])}
    moved = sorted(p for p, m in by_peer.items() if listed.get(p) != format(m.id, "x"))
    if not moved:
        return None
    revision = cur["membership_revision"] + 1
    new = workflow.membership_value(cur["term"] + 1, revision, voters, learners, ecid)
    keys = [f"cluster/member-added/{p.hex()}" for p in moved]
    q = T.q_key("voter-rebind", revision)
    phash = T.payload_hash({"rebind": moved, "members": [format(by_peer[p].id, "x") for p in moved],
                            "revision": revision, **S.binding_of(workflow.binding)})

    def build(r):
        if r.get("cluster/membership") != mrow:
            raise T.Refuse(D.REFUSED_PREDECESSOR, "cluster membership moved")
        tx = T.Txn(workflow.p)
        tx.lineage(workflow.binding)
        tx.leader(guard, service="quorum")
        tx.policy(r.get("policy"), supported_versions=workflow.policy_versions)
        tx.row("cluster/membership", mrow)
        tx.put("cluster/membership", S.CLUSTER_MEMBERSHIP.encode(new))
        for k in keys:
            tx.row(k, r.get(k))
            tx.put(k, cbor.encode(revision))
        tx.charge_replay("quorum", r.get("replay/index/quorum"), live_window=workflow.live_window,
                         source_lineage=workflow.binding["lineage_id"])
        tx.receipt(q, phash, "OK", workflow.binding)
        return tx

    return T.commit(workflow.store, workflow.p, q=q, phash=phash,
                    read_suffixes=["cluster/membership", "policy", "replay/index/quorum", *keys], build=build)


def publish(store, binding: Mapping, raw: bytes, *, peer_id: bytes, operator_pubkey: bytes) -> int:
    """Put a record if its sequence is above the stored one. Returns the sequence now stored."""
    body = verify_record(raw, binding=binding, peer_id=peer_id, operator_pubkey=operator_pubkey)
    key = record_key(dict(binding)["run_id"], peer_id)
    for _ in range(8):
        row, _ = store.get(key)
        if row is not None:
            try:
                old = verify_record(bytes(row.value), binding=binding, peer_id=peer_id, operator_pubkey=operator_pubkey)
                if old["seq"] >= body["seq"]:
                    return int(old["seq"])
            except DynError:
                pass                                   # an invalid stored record is replaced
        cmp_ = Cmp(key, "VERSION", "EQUAL", 0) if row is None else Cmp(key, "MOD", "EQUAL", int(row.mod_revision))
        if store.txn([cmp_], [Put(key, raw)]).succeeded:
            return int(body["seq"])
    raise DynError(D.RETRY_UNAVAILABLE, "voter url record: could not commit")


# ---------------------------------------------------------------------------------------------
# The operator's command
# ---------------------------------------------------------------------------------------------
def _load(run_dir: Path):
    from mesh.wire import envelope
    ro = S.RUN_OBJECTS.decode(envelope.open_envelope((run_dir / "run-object.cbor").read_bytes())["body"])
    if not gate(ro):
        raise SystemExit("REFUSED: this run does not seal relay_tier_policy.voter_url_records")
    voters = cbor.decode((run_dir / "voters.cbor").read_bytes())
    return ro, S.binding_of(ro), voters


def _voter(voters, peer_hex: str, old_peer_url: str):
    for v in voters:
        if bytes(v["peer_id"]).hex() == peer_hex or old_peer_url in list(v["peer_urls"]):
            return v
    raise SystemExit("no such voter in voters.cbor")


def _current(store, binding, voter, op_pub) -> tuple[int, list[str], list[str]]:
    row, _ = store.get(record_key(binding["run_id"], bytes(voter["peer_id"])))
    if row is not None:
        body = verify_record(bytes(row.value), binding=binding, peer_id=bytes(voter["peer_id"]), operator_pubkey=op_pub)
        return int(body["seq"]), list(body["peer_urls"]), list(body["client_urls"])
    return 0, [str(u) for u in voter["peer_urls"]], [str(u) for u in voter["client_urls"]]


def _answers_as(store, member) -> bool:
    """Does a store process answer on one of this member's client URLs AS this member?"""
    for url in member.client_urls:
        try:
            got = store.status(url)
        except Exception:  # noqa: BLE001 - nothing answers there
            continue
        if str((got.get("header") or {}).get("member_id", "")) == str(member.id):
            return True
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mesh.control.voter_urls", description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("prepare", "promote", "show"))
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--etcd-endpoints", required=True, help="client URLs of members that still answer")
    ap.add_argument("--etcd-cluster-id", default="", help="the control store's cluster id (hex); pins the client to it")
    ap.add_argument("--operator-seed-file", type=Path)
    ap.add_argument("--voter-peer-hex", default="")
    ap.add_argument("--old-peer-url", default="")
    ap.add_argument("--new-peer-url", default="")
    ap.add_argument("--new-client-url", default="")
    ap.add_argument("--new-name", default="", help="store member name of the replacement")
    ap.add_argument("--timeout-s", type=float, default=120.0)
    args = ap.parse_args(argv)

    ro, binding, voters = _load(args.run_dir)
    store = EtcdControlStore([e.strip() for e in args.etcd_endpoints.split(",") if e.strip()],
                             expected_cluster_id=int(args.etcd_cluster_id, 16) if args.etcd_cluster_id else None,
                             timeout=5.0)
    store.follow_members()
    if args.action == "show":
        print(json.dumps({"members": [{"id": format(m.id, "x"), "name": m.name, "peer_urls": m.peer_urls,
                                       "client_urls": m.client_urls, "learner": m.is_learner}
                                      for m in store.member_list()]}, indent=2))
        return 0
    from mesh.wire import envelope
    voter = _voter(voters, args.voter_peer_hex.lower(), args.old_peer_url)
    peer = bytes(voter["peer_id"])
    op_pub = bytes(envelope.open_envelope(bytes(voter["operator_cert"]))["_body"]["subject_pubkey"])
    seed = args.operator_seed_file.read_bytes()
    if bytes(SigningKey(seed).verify_key) != op_pub:
        raise SystemExit("REFUSED: the seed is not the operator key that certifies this voter")
    seq, peer_urls, client_urls = _current(store, binding, voter, op_pub)
    now_ms = time.time_ns() // 1_000_000
    deadline = time.monotonic() + float(args.timeout_s)
    out: dict = {"action": args.action, "voter": peer.hex()}

    if args.action == "prepare":
        if not (args.old_peer_url and args.new_peer_url and args.new_client_url and args.new_name):
            raise SystemExit("prepare needs --old-peer-url --new-peer-url --new-client-url --new-name")
        both = list(dict.fromkeys([u for u in peer_urls if u != args.new_peer_url] + [args.new_peer_url]))[-MAX_URLS:]
        raw = sign_record(binding, peer_id=peer, seq=seq + 1, peer_urls=both, client_urls=[args.new_client_url],
                          issued_unix_ms=now_ms, operator_seed=seed)
        out["record_seq"] = publish(store, binding, raw, peer_id=peer, operator_pubkey=op_pub)
        same = args.old_peer_url == args.new_peer_url
        while True:                                     # the store refuses a change until it has settled
            members = store.member_list()
            if same:
                # The lost member comes back at its OWN address (the addresses were attached to a new machine):
                # one peer URL names both. The replacement is the member this command adds as a learner; the lost
                # one is a full member at that URL. A full member there that ANSWERS as itself is not lost (the
                # replacement after its promotion, or a host that is not gone): nothing is removed.
                at = [m for m in members if args.new_peer_url in m.peer_urls]
                new = next((m for m in at if m.is_learner), None)
                old = next((m for m in at if not m.is_learner), None) if new is None else None
                if old is not None and _answers_as(store, old):
                    raise SystemExit(f"REFUSED: member {format(old.id, 'x')} at {args.old_peer_url} answers as a full member: "
                                     "it is not lost (or its replacement is already promoted); nothing was removed")
            else:
                old = next((m for m in members if args.old_peer_url in m.peer_urls), None)
                new = next((m for m in members if args.new_peer_url in m.peer_urls), None)
            try:
                if old is not None:
                    store.member_remove(old.id)
                    out["removed_member"] = format(old.id, "x")
                    continue
                if new is None:
                    new = store.member_add([args.new_peer_url], is_learner=True)
                    out["added_member"] = format(new.id, "x")
                    continue
                break
            except (StoreError, StoreUnavailable, AmbiguousCommit) as exc:
                # (AmbiguousCommit: the store answers "unhealthy cluster" to a member change made right after
                #  another one; the member list is read again at the top of the loop, which is the readback)
                if time.monotonic() >= deadline:
                    raise SystemExit(f"prepare did not finish: {exc}")
                time.sleep(0.5)
        members = store.member_list()
        named = [f"{m.name}={m.peer_urls[0]}" for m in members if m.name and args.new_peer_url not in m.peer_urls]
        out["initial_cluster"] = ",".join(named + [f"{args.new_name}={args.new_peer_url}"])
        out["live_client_urls"] = [u for m in members for u in m.client_urls]
    else:
        if not args.new_peer_url:
            raise SystemExit("promote needs --new-peer-url")
        while True:
            members = store.member_list()
            new = next((m for m in members if args.new_peer_url in m.peer_urls), None)
            if new is None:
                raise SystemExit("the new member is not in the store's member list: run prepare first")
            if not new.is_learner:
                break
            try:
                store.member_promote(new.id)
            except (StoreError, StoreUnavailable, AmbiguousCommit) as exc:      # not caught up yet
                if time.monotonic() >= deadline:
                    raise SystemExit(f"promote did not finish: {exc}")
                time.sleep(0.5)
        out["promoted_member"] = format(new.id, "x")
        raw = sign_record(binding, peer_id=peer, seq=seq + 1, peer_urls=[args.new_peer_url],
                          client_urls=client_urls or [args.new_client_url], issued_unix_ms=now_ms, operator_seed=seed)
        out["record_seq"] = publish(store, binding, raw, peer_id=peer, operator_pubkey=op_pub)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
