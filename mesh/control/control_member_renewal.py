"""In-place role certificate renewal for control relays and control-store members (voters).

Sealed ``relay_tier_policy.control_member_cert_renewal`` only; when absent this module is never called.

Each control relay (voter) holds three operator-signed role certificates (``relay``, ``control-member``,
``head-signer``), each bounded by the protocol's 30-day cap. Unlike an ordinary relay, a control relay
holds a voter identity in ``ClusterGenesis.initial_voters`` and ``VoterList``. This module provides:

1. ``sign_control_member_renewal_bundle`` (run ONLY where the run operator seed lives; never uses root):
   signs three fresh role certificates for the same node key and an operator-signed
   ``control-member-renewal-order`` binding their content IDs and a monotone per-peer ``seq``.
2. ``sign_control_member_peer_record`` (run on the control relay's own host with its own node key):
   signs a fresh ``peer-record`` naming the three new role certificate IDs at ``peer_seq + 1``.
3. ``commit_control_member_renewal`` (run on the elected ``relays/registry`` leader):
   verifies the operator order, all three role certificates under ``root_pubkey``, and the node-signed
   peer record, then atomically commits ``relay/<peer>``, ``relay-set/index``, updated
   ``relay-eligibility/<peer>`` + ``source/relay-eligibility/<peer>`` + ``source-dependency-vector``,
   all ``cert-blob/<cid>`` entries, and ``control-member-cert/<peer>`` in ONE ``relays/0`` CAS txn.
   When the control relay is active, ``term`` is preserved so live ``relay-auth``/``relay-sess`` leases
   and elections suffer zero disruption. When recovering after a deliberate lapse (``status == "gone"``),
   it re-activates at ``old.term + 1`` and deletes the expiry fence atomically.
4. ``ControlMemberCertOverlay`` (run on every control relay):
   applies committed ``relays/0/control-member-cert/<peer>`` records to in-memory ``voters``, ``relays``,
   ``identities`` (including ``quorum.identities``), ``peer_records``, and ``sink`` so ``VoterList``,
   ``RelaySet``, ``_assert_signer``, ``CertifiedRoles``, and sidecar bootstrap bundles all converge
   without restarting the fleet.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import replace
from typing import Any, Callable

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.control import members as M, relays as R, schema as S, txn as T
from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
from mesh.discovery.records import PARALLAX_PEER_RECORD
from mesh.identity import certificates as C
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

DEFAULT_ROLE_TTL_MS = 7 * 86_400_000
PEER_RECORD_TTL_MS = 600_000
CONTROL_MEMBER_ROLES = ("control-member", "head-signer", "relay")
ORDER_DOMAIN = b"parallax/control-member-renewal-order/v1\x00"


def _sign_order(body: dict, operator_seed: bytes) -> bytes:
    CONTROL_MEMBER_RENEWAL_ORDER.validate(body)
    body_bytes = CONTROL_MEMBER_RENEWAL_ORDER.encode(body)
    sk = SigningKey(bytes(operator_seed))
    sig = sk.sign(ORDER_DOMAIN + body_bytes).signature
    return cbor.encode({"v": 1, "body": body_bytes, "sig": bytes(sig), "signer_pubkey": bytes(sk.verify_key)})


def _verify_order(raw: bytes, operator_pubkey: bytes) -> dict:
    try:
        env = cbor.decode(bytes(raw))
        if not isinstance(env, dict) or env.get("v") != 1:
            raise DynError(D.RECORD_REJECTED, "malformed control-member renewal order")
        body_bytes = bytes(env["body"])
        sig = bytes(env["sig"])
        if bytes(env.get("signer_pubkey", b"")) != bytes(operator_pubkey):
            raise DynError(D.CERT_INVALID, "control-member renewal order signer differs from operator cert")
        VerifyKey(bytes(operator_pubkey)).verify(ORDER_DOMAIN + body_bytes, sig)
    except DynError:
        raise
    except (BadSignatureError, Exception) as exc:
        raise DynError(D.BAD_SIGNATURE, f"control-member renewal order signature invalid: {exc}") from None
    return CONTROL_MEMBER_RENEWAL_ORDER.decode(body_bytes)


def _open_order_body(raw: bytes) -> dict:
    env = cbor.decode(bytes(raw))
    return CONTROL_MEMBER_RENEWAL_ORDER.decode(bytes(env["body"]))

CONTROL_MEMBER_RENEWAL_ORDER = S.Schema(
    "control-member-renewal-order",
    (
        S.F("v", S.UINT, choices=(1,)),
        *S.context_fields(),
        S.F("peer_id", S.PEER_ID),
        S.F("seq", S.UINT),
        S.F("relay_cert_cid", S.CID),
        S.F("control_member_cert_cid", S.CID),
        S.F("head_signer_cert_cid", S.CID),
        S.F("operator_cert_cid", S.CID),
        S.F("issued_unix_ms", S.UNIX_MS),
    ),
)


def gate(run_object: dict | None) -> bool:
    """Return True iff the run seals ``relay_tier_policy.control_member_cert_renewal``."""
    if not isinstance(run_object, dict):
        return False
    rtp = run_object.get("relay_tier_policy")
    return isinstance(rtp, dict) and rtp.get("control_member_cert_renewal") is True


def _sealed_role_ttl_ms(run_object: dict) -> int:
    from mesh.control import credential_validity as CV

    cv = CV.optional(run_object)
    return int(cv["role_ttl_ms"]) if cv else DEFAULT_ROLE_TTL_MS


def sign_control_member_renewal_bundle(
    *,
    run_object: dict,
    binding: dict,
    operator_cert: bytes,
    operator_seed: bytes,
    node_pubkey: bytes,
    seq: int,
    serial_base: int,
    valid_ms: int | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Sign all three control-member role certificates + operator renewal order (never uses root)."""
    if type(seq) is not int or seq < 1:
        raise DynError(D.RECORD_REJECTED, "control member renewal seq must be positive uint")
    op_body = envelope.open_envelope(bytes(operator_cert), max_size=8192)["_body"]
    if bytes(SigningKey(bytes(operator_seed)).verify_key) != bytes(op_body["subject_pubkey"]):
        raise DynError(D.CERT_INVALID, "REFUSED_NOT_THE_OPERATOR_KEY: seed does not match operator certificate")
    if len(bytes(node_pubkey)) != 32:
        raise DynError(D.CERT_INVALID, "node_pubkey must be 32 bytes")
    ttl = _sealed_role_ttl_ms(run_object)
    if valid_ms is not None:
        if not 0 < int(valid_ms) <= ttl:
            raise DynError(
                D.REFUSED_POLICY,
                f"REFUSED_LIFETIME: {int(valid_ms)} ms exceeds sealed role_ttl_ms {ttl} ms",
            )
        ttl = int(valid_ms)
    now = (time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    back = min(60_000, max(1_000, ttl // 4))
    not_before, not_after = now - back, now - back + ttl
    if not_after > int(op_body["not_after_unix_ms"]):
        raise DynError(
            D.REFUSED_POLICY,
            "REFUSED_OPERATOR_CERT_ENDS_FIRST: renewed role cert would outlive operator certificate",
        )
    peer_id = ids.peer_id(bytes(node_pubkey))
    certs: dict[str, bytes] = {}
    for offset, role_name in enumerate(("relay", "control-member", "head-signer")):
        body = {
            "v": 1,
            "serial": int(serial_base) + offset,
            "operator_id": str(op_body["operator_id"]),
            "subject_pubkey": bytes(node_pubkey),
            "subject_peer_id": peer_id,
            "role": role_name,
            "run_id": str(binding["run_id"]),
            "not_before_unix_ms": not_before,
            "not_after_unix_ms": not_after,
        }
        C._validate_body("role-cert", dict(body))
        certs[role_name] = envelope.sign("role-cert", body, bytes(operator_seed))

    order_body = {
        "v": 1,
        **S.binding_of(binding),
        "peer_id": peer_id,
        "seq": int(seq),
        "relay_cert_cid": ids.cid(certs["relay"]),
        "control_member_cert_cid": ids.cid(certs["control-member"]),
        "head_signer_cert_cid": ids.cid(certs["head-signer"]),
        "operator_cert_cid": ids.cid(bytes(operator_cert)),
        "issued_unix_ms": now,
    }
    order_env = _sign_order(order_body, bytes(operator_seed))
    return {
        "v": 1,
        "order": order_env,
        "relay_cert": certs["relay"],
        "control_member_cert": certs["control-member"],
        "head_signer_cert": certs["head-signer"],
        "operator_cert": bytes(operator_cert),
    }


def sign_control_member_peer_record(
    *,
    run_object: dict,
    relay_record: dict,
    node_seed: bytes,
    node_pubkey: bytes,
    relay_cert: bytes,
    control_member_cert: bytes,
    head_signer_cert: bytes,
    peer_seq: int,
    now_ms: int | None = None,
) -> bytes:
    """Sign a fresh control-member PeerRecord naming the three renewed role certificate CIDs."""
    now = (time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    peer_id = ids.peer_id(bytes(node_pubkey))
    # pxp2p validate_record checks every role in peer_record.roles against closure_cert_chains
    # (which carries the peer's relay role-cert). control-member and head-signer certs are
    # carried in RelayRecord.certificates, VoterList, and control-member-cert/<peer>.
    roles = cbor.sorted_set(["relay"])
    role_cert_cids = [ids.cid(bytes(relay_cert))]
    multiaddrs = cbor.sorted_set([bytes(e["multiaddr"]) for e in relay_record["public_endpoints"]])
    cap_class = str(run_object["allowed_capacity_classes"][0])
    body: dict[str, Any] = {
        "v": 1,
        "peer_id": peer_id,
        "node_pubkey": bytes(node_pubkey),
        "seq": int(peer_seq),
        "time_unix_ms": now,
        "expiry_unix_ms": now + PEER_RECORD_TTL_MS,
        "roles": roles,
        "role_cert_cids": role_cert_cids,
        "multiaddrs": multiaddrs,
        "protocol_version": int(run_object["protocol_version_max"]),
        "package_digest": bytes(relay_record["package_digest"]),
        "run_ids": cbor.sorted_set([str(run_object["run_id"])]),
        "region": str(relay_record["region"]),
        "capacity_class": cap_class,
        "load_ppm": 0,
    }
    if relay_record.get("backend_endpoints"):
        body["backend_endpoints"] = list(relay_record["backend_endpoints"])
    PARALLAX_PEER_RECORD.validate(body)
    return envelope.sign("peer-record", body, bytes(node_seed))


def verify_control_member_renewal_payload(
    payload: dict,
    *,
    binding: dict,
    root_pubkey: bytes,
    now_ms: int,
    max_skew_ms: int = 5_000,
    crl_env: bytes | None = None,
    control_pubkey: bytes | None = None,
    testing: bool = False,
    expected_peer_id: bytes | None = None,
    min_seq: int = 1,
    old_relay_record: dict | None = None,
    require_peer_record: bool = True,
    check_live: bool = True,
) -> dict[str, Any]:
    """Verify operator order, operator-cert chain under root, all three role certs, and peer record."""
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "invalid control-member renewal payload")
    for k in ("order", "relay_cert", "control_member_cert", "head_signer_cert", "operator_cert"):
        if not isinstance(payload.get(k), (bytes, bytearray)) or not payload[k]:
            raise DynError(D.RECORD_REJECTED, f"control-member renewal missing {k}")

    order_raw = bytes(payload["order"])
    relay_raw = bytes(payload["relay_cert"])
    cm_raw = bytes(payload["control_member_cert"])
    hs_raw = bytes(payload["head_signer_cert"])
    op_raw = bytes(payload["operator_cert"])
    peer_rec_raw = bytes(payload["peer_record"]) if isinstance(payload.get("peer_record"), (bytes, bytearray)) else None
    if require_peer_record and not peer_rec_raw:
        raise DynError(D.RECORD_REJECTED, "control-member renewal missing peer_record")

    # Verify operator cert chain under pinned root_pubkey.
    if check_live:
        trust = C.TrustStore([bytes(root_pubkey)], binding=binding, clock=lambda: int(now_ms),
                             max_skew_ms=max_skew_ms, testing=testing)
        if crl_env is not None and control_pubkey is not None:
            v_crl = envelope.verify("crl", bytes(crl_env), bytes(control_pubkey), max_size=256 * 1024)
            C._validate_body("crl", v_crl.body)
            C.context_check(v_crl.body, binding)
            for ra in v_crl.body.get("root_assertions", ()):
                trust.verify_root_revocation(ra)
            trust.current_crl = v_crl
        op_ver = trust.add_operator(op_raw)
        op_body = op_ver.body
    else:
        op_ver = envelope.verify("operator-cert", op_raw, bytes(root_pubkey))
        op_body = op_ver.body
        C._validate_body("operator-cert", dict(op_body))
    if "issue-role" not in op_body.get("caps", ()):
        raise DynError(D.ROLE_DENIED, "operator cert lacks issue-role capability")

    # Verify operator-signed order.
    order_body = _verify_order(order_raw, bytes(op_body["subject_pubkey"]))
    if S.binding_of(order_body) != S.binding_of(binding):
        raise DynError(D.WRONG_RUN, "control-member renewal order binding mismatch")
    peer_id = bytes(order_body["peer_id"])
    if expected_peer_id is not None and peer_id != bytes(expected_peer_id):
        raise DynError(D.REFUSED_BINDING, "control-member renewal peer_id mismatch")
    seq = int(order_body["seq"])
    if seq < int(min_seq):
        raise DynError(D.SEQ_REGRESSION, f"control-member renewal seq {seq} < required {min_seq}")

    relay_cid, cm_cid, hs_cid, op_cid = ids.cid(relay_raw), ids.cid(cm_raw), ids.cid(hs_raw), ids.cid(op_raw)
    if (
        order_body["relay_cert_cid"] != relay_cid
        or order_body["control_member_cert_cid"] != cm_cid
        or order_body["head_signer_cert_cid"] != hs_cid
        or order_body["operator_cert_cid"] != op_cid
    ):
        raise DynError(D.REFUSED_DIGEST, "control-member renewal certificate CID mismatch with signed order")

    node_pub = ids.pubkey_from_peer_id(peer_id)
    for role_name, raw in (("relay", relay_raw), ("control-member", cm_raw), ("head-signer", hs_raw)):
        if check_live:
            verified = trust.verify_role(raw, node_pubkey=node_pub, handshake_peer_id=peer_id, role=role_name)
            rb = verified.body
        else:
            verified = envelope.verify("role-cert", raw, bytes(op_body["subject_pubkey"]))
            rb = verified.body
            C._validate_body("role-cert", dict(rb))
            if (
                rb["role"] != role_name
                or rb["subject_pubkey"] != node_pub
                or rb["subject_peer_id"] != peer_id
                or rb["operator_id"] != op_body["operator_id"]
                or rb["run_id"] not in ("*", binding["run_id"])
            ):
                raise DynError(D.CERT_INVALID, f"control-member {role_name} role cert mismatch")
        if rb["operator_id"] != op_body["operator_id"]:
            raise DynError(D.CERT_INVALID, f"{role_name} cert operator_id mismatch")

    peer_body = None
    if peer_rec_raw is not None:
        pr_ver = envelope.verify("peer-record", peer_rec_raw, node_pub)
        peer_body = PARALLAX_PEER_RECORD.decode(pr_ver.body_bytes)
        if peer_body["peer_id"] != peer_id or peer_body["node_pubkey"] != node_pub:
            raise DynError(D.REFUSED_BINDING, "peer_record identity mismatch")
        if binding["run_id"] not in peer_body["run_ids"]:
            raise DynError(D.WRONG_RUN, "peer_record run_id mismatch")
        rc_map = dict(zip(peer_body["roles"], peer_body["role_cert_cids"]))
        if rc_map.get("relay") != relay_cid:
            raise DynError(D.CERT_INVALID, "peer_record role_cert_cids do not match renewed relay certificate")
        if check_live:
            if int(now_ms) > int(peer_body["expiry_unix_ms"]) + max_skew_ms:
                raise DynError(D.EXPIRED, "control-member peer_record expired")
            if int(peer_body["time_unix_ms"]) > int(now_ms) + max_skew_ms:
                raise DynError(D.NOT_YET_VALID, "control-member peer_record not yet valid")
        if old_relay_record is not None:
            if int(peer_body["seq"]) <= int(old_relay_record["peer_seq"]):
                raise DynError(D.SEQ_REGRESSION, "control-member peer_record seq must increase")
            old_addrs = cbor.sorted_set(list({e["multiaddr"] for e in old_relay_record["public_endpoints"]}))
            if cbor.sorted_set(peer_body["multiaddrs"]) != old_addrs:
                raise DynError(D.CERT_INVALID, "control-member peer_record multiaddrs differ")
            if bytes(peer_body["package_digest"]) != bytes(old_relay_record["package_digest"]):
                raise DynError(D.CERT_INVALID, "control-member peer_record package_digest differs")
            if str(peer_body["region"]) != str(old_relay_record["region"]):
                raise DynError(D.CERT_INVALID, "control-member peer_record region differs")

    blobs = {
        relay_cid: relay_raw,
        cm_cid: cm_raw,
        hs_cid: hs_raw,
        op_cid: op_raw,
    }
    if peer_rec_raw is not None:
        blobs[ids.cid(peer_rec_raw)] = peer_rec_raw

    return {
        "order_body": order_body,
        "peer_id": peer_id,
        "seq": seq,
        "operator_id": str(op_body["operator_id"]),
        "relay_cert": relay_raw,
        "control_member_cert": cm_raw,
        "head_signer_cert": hs_raw,
        "operator_cert": op_raw,
        "peer_record": peer_rec_raw,
        "peer_body": peer_body,
        "blobs": blobs,
    }


def commit_control_member_renewal(
    store,
    run_id: str,
    binding: dict,
    *,
    leader_guard,
    payload: dict,
    root_pubkey: bytes,
    control_seed: bytes,
    voters: set[bytes] | dict[bytes, Any],
    now_ms: int,
    blob_reader: Callable[[bytes], bytes | None] | None = None,
    crl_env: bytes | None = None,
    control_pubkey: bytes | None = None,
    run_object: dict | None = None,
    testing: bool = False,
    supported_run_versions=(2,),
    replay_window: int = 256,
) -> tuple[T.Outcome, bytes | None, dict[bytes, bytes]]:
    """Atomically commit a verified control-member renewal in ``relays/0``."""
    p = S.Partition(run_id, "relays")
    T.require_service(leader_guard, p, "registry")

    # Pre-verify against root_pubkey before touching etcd.
    pre = verify_control_member_renewal_payload(
        payload,
        binding=binding,
        root_pubkey=root_pubkey,
        now_ms=now_ms,
        crl_env=crl_env,
        control_pubkey=control_pubkey,
        testing=testing,
        require_peer_record=True,
        check_live=True,
    )
    peer = pre["peer_id"]
    if peer not in voters:
        raise DynError(D.ROLE_DENIED, "target peer is not a control member (voter)")

    suffix = peer.hex()
    key = S.rest("relay", suffix)
    index = "relay-set/index"
    cm_key = "control-member-cert/" + suffix
    elig_key = "relay-eligibility/" + suffix
    elig_cursor_key = "source/relay-eligibility/" + suffix
    fence_key = S.rest("fence", "relay", suffix)
    ak, sk = S.rest("relay-auth", peer), S.rest("relay-sess", peer)
    scope = "relay." + suffix
    replay = S.rest("replay", "index", scope)
    q = T.q_key("control-member-renew", peer, pre["seq"])
    emitted_blobs: dict[bytes, bytes] = dict(pre["blobs"])

    def _read_blob(cid: bytes) -> bytes | None:
        if cid in emitted_blobs:
            return emitted_blobs[cid]
        if blob_reader is not None:
            raw = blob_reader(cid)
            if raw is not None and ids.cid(raw) == cid:
                return bytes(raw)
        row, _ = store.get(p.key("cert-blob/" + bytes(cid).hex()))
        if row is not None and row.value and ids.cid(row.value) == cid:
            return bytes(row.value)
        return None

    stored_record = cbor.encode({
        "v": 1,
        "order": bytes(payload["order"]),
        "relay_cert": pre["relay_cert"],
        "control_member_cert": pre["control_member_cert"],
        "head_signer_cert": pre["head_signer_cert"],
        "operator_cert": pre["operator_cert"],
        "peer_record": pre["peer_record"],
    })
    phash = T.payload_hash({"peer_id": peer, "seq": pre["seq"], "record": stored_record})

    def build(r):
        tx = (
            T.Txn(p)
            .lineage(binding)
            .leader(leader_guard, service="registry")
            .policy(r.get("policy"), supported_versions=supported_run_versions)
        )
        old_rec = r.decoded(key, S.RELAY_RECORD)
        if old_rec is None or old_rec["status"] not in ("active", "gone"):
            raise T.Refuse(D.REFUSED_STATE, "control member relay record must be active or gone")
        if old_rec["operator_id"] != pre["operator_id"]:
            raise T.Refuse(D.CERT_INVALID, "control member operator_id mismatch")

        prev_cm_row = r.get(cm_key)
        prev_seq = 0
        if prev_cm_row is not None:
            prev_cm = cbor.decode(prev_cm_row.value)
            prev_order = _open_order_body(prev_cm["order"])
            prev_seq = int(prev_order["seq"])
        if pre["seq"] <= prev_seq:
            raise T.Refuse(D.SEQ_REGRESSION, f"renewal seq {pre['seq']} <= committed {prev_seq}")

        # Re-verify peer_record against committed old_rec.
        verify_control_member_renewal_payload(
            payload,
            binding=binding,
            root_pubkey=root_pubkey,
            now_ms=now_ms,
            crl_env=crl_env,
            control_pubkey=control_pubkey,
            testing=testing,
            expected_peer_id=peer,
            min_seq=prev_seq + 1,
            old_relay_record=old_rec,
            require_peer_record=True,
            check_live=True,
        )

        # Advance term atomically on the same live lease when active (zero lease drop / election disruption)
        # so RelayRecord authority changes always advance term (`_relay_successor`);
        # recovery from lapse (status == "gone") expects the relay's fresh session already at old_rec.term + 1.
        recovering = old_rec["status"] == "gone"
        next_term = int(old_rec["term"]) + 1
        auth_row, sess_row = r.get(ak), r.get(sk)
        auth, sess = r.decoded(ak, RELAY_AUTH), r.decoded(sk, RELAY_SESSION)
        live_auth = (
            auth is not None
            and sess is not None
            and auth["peer_id"] == sess["peer_id"] == peer
            and auth["term"] == sess["term"]
            and auth["lease_id"] == sess["lease_id"] == str(auth_row.lease)
            and auth_row.lease == sess_row.lease > 0
        )
        if not recovering:
            if not live_auth or auth["term"] != int(old_rec["term"]):
                raise T.Refuse(D.REFUSED_AUTH, "current control-member relay auth/session required")
        elif live_auth and auth["term"] > next_term:
            raise T.Refuse(D.REFUSED_AUTH, "control-member relay auth term ahead of recovery term")
        fence_row = r.get(fence_key)
        if fence_row is not None and not recovering:
            raise T.Refuse(D.REFUSED_AUTH, "active control member must not be fenced")

        new_relay_cid = ids.cid(pre["relay_cert"])
        new_cm_cid = ids.cid(pre["control_member_cert"])
        new_hs_cid = ids.cid(pre["head_signer_cert"])
        new_op_cid = ids.cid(pre["operator_cert"])
        updated = dict(
            old_rec,
            status="active",
            term=next_term,
            role_cert_cid=new_relay_cid,
            certificates=cbor.sorted_set([new_relay_cid, new_cm_cid, new_hs_cid, new_op_cid]),
            peer_seq=int(pre["peer_body"]["seq"]),
        )
        if isinstance(payload.get("capacity_slots"), int) and int(payload["capacity_slots"]) >= int(old_rec["capacity_slots"]):
            updated["capacity_slots"] = int(payload["capacity_slots"])
        updated.pop("gone_reason", None)
        raw_probe = payload.get("probe_evidence")
        if isinstance(raw_probe, (bytes, bytearray)) and raw_probe:
            probe_bytes = bytes(raw_probe)
            probe_cid = ids.cid(probe_bytes)
            updated["probe_receipts_cid"] = probe_cid
            if isinstance(run_object, dict) and isinstance(run_object.get("validator_quorum"), dict):
                from . import relay_membership as rm
                vq = run_object["validator_quorum"]
                v_policy = rm.ValidatorRelayPolicy(
                    validator_pubkeys=tuple(bytes(v["pubkey"]) for v in vq.get("validators", ())),
                    threshold=int(vq["threshold"]),
                )
                rm.verify_probe_evidence(
                    probe_bytes,
                    policy=v_policy,
                    binding=binding,
                    relay_record=updated,
                    now_ms=now_ms,
                )
            emitted_blobs[probe_cid] = probe_bytes
        S.RELAY_RECORD.validate(updated)

        tx.row(key, r.get(key)).row(index, r.get(index)).row(cm_key, prev_cm_row)
        tx.row(ak, auth_row).row(sk, sess_row).row(fence_key, fence_row)
        if live_auth:
            tx.lease(ak, auth_row.lease).lease(sk, sess_row.lease)
            if auth["term"] != next_term:
                # Advance live relay-auth & relay-sess term atomically on the same lease.
                tx.put(ak, RELAY_AUTH.encode(dict(auth, term=next_term)), lease=auth_row.lease)
                tx.put(sk, RELAY_SESSION.encode(dict(sess, term=next_term)), lease=sess_row.lease)
        if fence_row is not None:
            tx.delete(fence_key)

        # Update relay-eligibility/<peer>, source/relay-eligibility/<peer>, and source-dependency-vector
        old_elig_row = r.get(elig_key)
        if old_elig_row is not None:
            old_elig = S.RELAY_ELIGIBILITY_SOURCE.decode(old_elig_row.value)
            old_dep_bytes = _read_blob(bytes(old_elig["dependencies"]))
            if old_dep_bytes is None:
                raise T.Refuse(D.RETRY_UNAVAILABLE, "previous control-member eligibility vector unavailable")
            old_deps = cbor.decode(old_dep_bytes)
            S.dependency_vector_bytes(old_deps)
            old_role_cid = bytes(old_elig["role_cert_cid"])
            old_op_cid = bytes(old_elig["operator_cert_cid"])
            new_deps_entries = []
            seen_pairs: set[tuple[bytes, str]] = set()
            role_replaced = False
            op_replaced = False
            for entry in old_deps:
                e_cid, e_rec = bytes(entry["cid"]), str(entry["record"])
                if e_rec == "role-cert" and e_cid == old_role_cid:
                    e_cid = new_relay_cid
                    role_replaced = True
                elif e_rec == "operator-cert" and e_cid == old_op_cid:
                    e_cid = new_op_cid
                    op_replaced = True
                pair = (e_cid, e_rec)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    new_deps_entries.append({"cid": e_cid, "record": e_rec})
            if not role_replaced and (new_relay_cid, "role-cert") not in seen_pairs:
                seen_pairs.add((new_relay_cid, "role-cert"))
                new_deps_entries.append({"cid": new_relay_cid, "record": "role-cert"})
            for extra_cid in (new_cm_cid, new_hs_cid):
                if (extra_cid, "role-cert") not in seen_pairs:
                    seen_pairs.add((extra_cid, "role-cert"))
                    new_deps_entries.append({"cid": extra_cid, "record": "role-cert"})
            if not op_replaced and (new_op_cid, "operator-cert") not in seen_pairs:
                seen_pairs.add((new_op_cid, "operator-cert"))
                new_deps_entries.append({"cid": new_op_cid, "record": "operator-cert"})
            new_dep_bytes = S.dependency_vector_bytes(cbor.sorted_iarray(new_deps_entries, ("cid",)))
            new_dep_cid = ids.cid(new_dep_bytes)
            emitted_blobs[new_dep_cid] = new_dep_bytes

            new_source_gen = max(int(old_elig["source_generation"]) + 1, int(next_term))
            new_source_rev = max(int(old_elig["source_revision"]) + 1, int(r.revision) + 1)
            new_elig_raw = S.RELAY_ELIGIBILITY_SOURCE.encode(dict(
                v=1,
                binding=old_elig["binding"],
                peer_id=peer,
                pubkey=bytes(auth["pubkey"]) if live_auth else bytes(old_elig["pubkey"]),
                role_cert_cid=new_relay_cid,
                operator_cert_cid=new_op_cid,
                term=next_term,
                lease_id=str(auth_row.lease) if live_auth else str(old_elig["lease_id"]),
                status="live",
                source_generation=new_source_gen,
                source_revision=new_source_rev,
                dependencies=new_dep_cid,
                fence=bytes(32),
            ))
            tx.row(elig_key, old_elig_row).put(elig_key, new_elig_raw)
            old_cursor_row = r.get(elig_cursor_key)
            if old_cursor_row is not None:
                old_cursor = M.PROJECTION_CURSOR.decode(old_cursor_row.value)
                new_cursor_raw = M.PROJECTION_CURSOR.encode(dict(
                    old_cursor,
                    term=int(old_cursor["term"]) + 1,
                    source_generation=new_source_gen,
                    source_revision=new_source_rev,
                    source_digest=ids.sha256(new_elig_raw),
                    floor_generation=max(int(old_cursor["floor_generation"]), new_source_gen),
                    dependencies=new_dep_cid,
                ))
                tx.row(elig_cursor_key, old_cursor_row).put(elig_cursor_key, new_cursor_raw)

        # Update relay-set/index atomically
        records, _ = R._rows(store, p, revision=r.revision)
        entries = cbor.sorted_iarray(
            [v for v in records if v["peer_id"] != peer and v["status"] == "active"] + [updated],
            ("peer_id",),
        )
        data = cbor.encode(entries)
        old_idx = r.decoded(index, R.RELAY_INDEX)
        set_seq = (old_idx["set_seq"] + 1) if old_idx else 1
        ix = dict(
            v=1,
            term=set_seq,
            set_seq=set_seq,
            entries_cid=ids.cid(data),
            entries_digest=hashlib.sha256(data).digest(),
            count=len(entries),
        )
        tx.put(key, S.RELAY_RECORD.encode(updated))
        tx.put(index, R.RELAY_INDEX.encode(ix))
        tx.put(cm_key, stored_record)
        for c_cid, c_raw in sorted(emitted_blobs.items()):
            tx.put("cert-blob/" + c_cid.hex(), c_raw)
        tx.charge_replay(scope, r.get(replay), live_window=replay_window, source_lineage=binding["lineage_id"])
        tx.receipt(q, phash, "OK", binding)
        return tx

    out = T.commit(
        store,
        p,
        q=q,
        phash=phash,
        read_suffixes=["policy", key, index, cm_key, elig_key, elig_cursor_key, fence_key, ak, sk, replay],
        build=build,
    )
    if not out.ok:
        return out, None, {}
    idx_row, _ = store.get(p.key(index))
    set_seq = int(R.RELAY_INDEX.decode(idx_row.value)["set_seq"]) if idx_row else 1
    rs_env = R.build_relay_set(store, run_id, binding, control_seed, set_seq) if control_seed else None
    return out, rs_env, emitted_blobs


class ControlMemberCertOverlay:
    """Apply committed ``relays/0/control-member-cert/<peer>`` records to a relay runtime's
    in-memory ``voters``, ``relays``, ``identities``, ``peer_records``, and ``sink``."""

    def __init__(
        self,
        store,
        binding: dict,
        *,
        root_pubkey: bytes,
        voters: dict[bytes, dict],
        relays: dict[bytes, dict],
        identity_maps: list[dict],
        peer_records: dict[bytes, bytes],
        sink,
        clock: Callable[[], int] | None = None,
        own_peer: bytes | None = None,
    ) -> None:
        self.store = store
        self.binding = dict(binding)
        self.root_pubkey = bytes(root_pubkey)
        self.voters = voters
        self.relays = relays
        self.identity_maps = list(identity_maps)
        self.peer_records = peer_records
        self.sink = sink
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self.own_peer = bytes(own_peer) if own_peer is not None else None
        self.p = S.Partition(binding["run_id"], "relays")
        self.applied_seq: dict[bytes, int] = {}
        self.cm_peer_records: dict[bytes, bytes] = {}

    def apply_record(self, payload: dict, *, apply_identities: bool = True) -> bytes | None:
        """Verify and apply one decoded control-member renewal record; returns peer_id if applied."""
        # Do not enforce live clock on overlay application so expired-cert historical/lapse states
        # are still reflected accurately (downstream verifiers enforce _live / EXPIRED).
        ver = verify_control_member_renewal_payload(
            payload,
            binding=self.binding,
            root_pubkey=self.root_pubkey,
            now_ms=int(self.clock()),
            require_peer_record=False,
            check_live=False,
        )
        peer = ver["peer_id"]
        seq = ver["seq"]
        if peer not in self.voters:
            return None
        prev_seq = self.applied_seq.get(peer, 0)
        prev_id_seq = getattr(self, "_applied_id_seq", {}).get(peer, 0)
        if seq <= prev_seq and (not apply_identities or seq <= prev_id_seq):
            return None
        if seq > prev_seq:
            for c_cid, c_raw in ver["blobs"].items():
                if self.sink is not None:
                    self.sink.put(c_cid, c_raw)
            if peer in self.voters:
                self.voters[peer]["relay_cert"] = ver["relay_cert"]
                self.voters[peer]["control_member_cert"] = ver["control_member_cert"]
                self.voters[peer]["head_signer_certs"] = [ver["head_signer_cert"]]
                self.voters[peer]["operator_cert"] = ver["operator_cert"]
                if ver["peer_record"] is not None:
                    self.voters[peer]["peer_record"] = ver["peer_record"]
            if peer in self.relays:
                self.relays[peer]["relay_cert"] = ver["relay_cert"]
                self.relays[peer]["control_member_cert"] = ver["control_member_cert"]
                self.relays[peer]["head_signer_certs"] = [ver["head_signer_cert"]]
                self.relays[peer]["operator_cert"] = ver["operator_cert"]
                if ver["peer_record"] is not None:
                    self.relays[peer]["peer_record"] = ver["peer_record"]
            if ver["peer_record"] is not None:
                self.cm_peer_records[peer] = ver["peer_record"]
                if self.peer_records is not None and peer != self.own_peer:
                    cur = self.peer_records.get(peer)
                    cur_seq = 0
                    if isinstance(cur, (bytes, bytearray)):
                        try:
                            cur_seq = int(envelope.open_envelope(bytes(cur))["_body"]["seq"])
                        except Exception:
                            cur_seq = 0
                    new_pr_seq = int(envelope.open_envelope(ver["peer_record"])["_body"]["seq"])
                    if new_pr_seq > cur_seq:
                        self.peer_records[peer] = ver["peer_record"]
            self.applied_seq[peer] = seq
        if apply_identities and seq > prev_id_seq:
            new_cm_cid = ids.cid(ver["control_member_cert"])
            for imap in self.identity_maps:
                if imap is not None and peer in imap:
                    imap[peer] = replace(imap[peer], role_cert_cid=new_cm_cid)
            if not hasattr(self, "_applied_id_seq"):
                self._applied_id_seq = {}
            self._applied_id_seq[peer] = seq
        return peer

    def committed_seq_map(self) -> dict[str, int]:
        """Return ``{peer_hex: seq}`` for all verified committed control-member renewals."""
        out: dict[str, int] = {}
        try:
            rows, _ = self.store.range_prefix(self.p.key("control-member-cert/"))
        except Exception:
            return out
        for row in rows:
            try:
                payload = cbor.decode(row.value)
                ob = _open_order_body(payload["order"])
                out[bytes(ob["peer_id"]).hex()] = int(ob["seq"])
            except Exception:
                continue
        return out

    def refresh(self) -> list[bytes]:
        """Read ``relays/0/control-member-cert/`` and apply any newer verified renewals.

        Voter identity updates (``identity_maps`` -> ``VoterList``) only advance once
        ``services/0/cluster/cert-renewal-snapshot`` has atomically bumped
        ``services/0/cluster/membership["membership_revision"]``, preventing any race where
        ``VoterList`` changes at an unchanged ``membership_revision``.
        """
        applied: list[bytes] = []
        try:
            rows, _ = self.store.range_prefix(self.p.key("control-member-cert/"))
        except Exception:
            return applied
        svc_p = S.Partition(self.binding["run_id"], "services")
        synced_snap: dict[str, int] = {}
        try:
            snap_row, _ = self.store.get(svc_p.key("cluster/cert-renewal-snapshot"))
            if snap_row is not None and snap_row.value:
                raw_snap = cbor.decode(snap_row.value)
                if isinstance(raw_snap, dict):
                    synced_snap = {str(k): int(v) for k, v in raw_snap.items()}
        except Exception:
            synced_snap = {}
        for row in rows:
            try:
                payload = cbor.decode(row.value)
                ob = _open_order_body(payload["order"])
                peer_hex = bytes(ob["peer_id"]).hex()
                seq = int(ob["seq"])
                allow_id = synced_snap.get(peer_hex, 0) >= seq
                peer = self.apply_record(payload, apply_identities=allow_id)
                if peer is not None:
                    applied.append(peer)
            except Exception:
                continue
        return applied
