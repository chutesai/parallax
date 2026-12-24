"""Ordering a NEW head signer during a running fleet (Item 3).

Sealed ``relay_tier_policy.head_signer_replacement`` only; when absent this module is never called.

Owner's rule: orders of this weight MUST be signed by the dedicated operator key
(``legacy_trunk_home.halt_resume_pubkey``, via ``validator_set.run_operator_key``) TOGETHER with
the validators' quorum (live ``validator_set.Chain``), and NEVER by root.

Flow:
1. ``build_head_signer_order``: issues fresh ``relay``, ``control-member``, and ``head-signer``
   role certificates for the replacement relay's node key (signed by the run operator cert key,
   never root) and builds the canonical ``HEAD_SIGNER_ORDER_SCHEMA`` body.
2. ``sign_order_operator``: signs the order with the dedicated operator key (never root).
3. ``sign_order_validator`` / ``collect_quorum_head_signer_signatures``: collects signatures from
   at least ``validator_set.threshold`` active validators (each verifying the dedicated operator
   signature before countersigning via ``/sign-head-signer``).
4. ``commit_head_signer_order`` (on the elected ``relays/registry`` leader): verifies the sealed
   policy, dedicated operator signature (rejecting root), validators' quorum over live
   ``validator_set.Chain``, and role cert chain under ``root_pubkey``, then atomically commits
   updated ``relay/<add_peer>`` (adding ``control-member`` + ``head-signer`` certs and advancing
   ``term`` on the same live lease), updated ``relay-eligibility/<add_peer>`` + dependency vector,
   ``relay-set/index``, ``cert-blob/*``, ``head-signer-order/<seq>``, and
   ``head-signer-member/<add_peer>`` in ONE ``relays/0`` CAS transaction.
5. ``HeadSignerOverlay`` (on every relay): verifies committed ``head-signer-order/*`` records and
   overlays the newly ordered head signer's certs into ``relays``, ``sink``, and
   ``authorized_head_signers`` so the replacement relay passes ``_assert_signer()`` and signs heads.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Mapping, Sequence

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.control import members as M, relays as R, schema as S, txn as T, validator_set as VS
from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
from mesh.identity import certificates as C
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

DEFAULT_ROLE_TTL_MS = 7 * 86_400_000
HEAD_SIGNER_ORDER_DOMAIN = b"parallax/head-signer-order/v1\x00"

HEAD_SIGNER_ORDER_SCHEMA = S.Schema(
    "head-signer-order",
    (
        S.F("v", S.UINT, choices=(1,)),
        *S.context_fields(),
        S.F("seq", S.UINT),
        S.F("add_peer_id", S.PEER_ID),
        S.F("add_node_pubkey", S.DIGEST),
        S.F("replace_peer_id", S.PEER_ID),
        S.F("relay_cert_cid", S.CID),
        S.F("control_member_cert_cid", S.CID),
        S.F("head_signer_cert_cid", S.CID),
        S.F("operator_cert_cid", S.CID),
        S.F("issued_unix_ms", S.UNIX_MS),
    ),
)


def gate(run_object: Mapping[str, Any] | None) -> bool:
    """Return True iff the run seals ``relay_tier_policy.head_signer_replacement``."""
    if not isinstance(run_object, Mapping):
        return False
    rtp = run_object.get("relay_tier_policy")
    return isinstance(rtp, Mapping) and rtp.get("head_signer_replacement") is True


def _sealed_role_ttl_ms(run_object: Mapping[str, Any]) -> int:
    from mesh.control import credential_validity as CV

    cv = CV.optional(run_object)
    return int(cv["role_ttl_ms"]) if cv else DEFAULT_ROLE_TTL_MS


def order_preimage(order_body: Mapping[str, Any]) -> bytes:
    """Domain-separated canonical preimage signed by both the dedicated operator key and validators."""
    HEAD_SIGNER_ORDER_SCHEMA.validate(dict(order_body))
    return HEAD_SIGNER_ORDER_DOMAIN + HEAD_SIGNER_ORDER_SCHEMA.encode(dict(order_body))


def build_head_signer_order(
    *,
    run_object: Mapping[str, Any],
    binding: Mapping[str, Any],
    seq: int,
    add_node_pubkey: bytes,
    replace_peer_id: bytes,
    operator_cert: bytes,
    role_issuer_seed: bytes,
    serial_base: int,
    valid_ms: int | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Build a ``HEAD_SIGNER_ORDER`` payload and its three operator-issued role certificates."""
    if not gate(run_object):
        raise DynError(D.REFUSED_POLICY, "run does not seal relay_tier_policy.head_signer_replacement")
    if type(seq) is not int or seq < 1:
        raise DynError(D.RECORD_REJECTED, "head-signer-order seq must be positive uint")
    if len(bytes(add_node_pubkey)) != 32:
        raise DynError(D.CERT_INVALID, "add_node_pubkey must be 32 bytes")
    op_body = envelope.open_envelope(bytes(operator_cert), max_size=8192)["_body"]
    if bytes(SigningKey(bytes(role_issuer_seed)).verify_key) != bytes(op_body["subject_pubkey"]):
        raise DynError(D.CERT_INVALID, "role_issuer_seed does not match operator certificate")
    ttl = _sealed_role_ttl_ms(run_object)
    if valid_ms is not None:
        if not 0 < int(valid_ms) <= ttl:
            raise DynError(D.REFUSED_POLICY, f"valid_ms {valid_ms} exceeds sealed role_ttl_ms {ttl}")
        ttl = int(valid_ms)
    now = (time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    op_end = int(op_body["not_after_unix_ms"])
    back = min(60_000, max(1_000, ttl // 4))
    not_before = now - back
    if valid_ms is None:
        not_after = min(not_before + ttl, op_end)
        if not_after <= now:
            raise DynError(D.REFUSED_POLICY, "operator certificate expired or too close to expiry")
    else:
        not_after = not_before + ttl
        if not_after > op_end:
            raise DynError(D.REFUSED_POLICY, "role cert lifetime would exceed operator certificate")

    add_peer = ids.peer_id(bytes(add_node_pubkey))
    certs: dict[str, bytes] = {}
    for offset, role_name in enumerate(("relay", "control-member", "head-signer")):
        body = {
            "v": 1,
            "serial": int(serial_base) + offset,
            "operator_id": str(op_body["operator_id"]),
            "subject_pubkey": bytes(add_node_pubkey),
            "subject_peer_id": add_peer,
            "role": role_name,
            "run_id": str(binding["run_id"]),
            "not_before_unix_ms": not_before,
            "not_after_unix_ms": not_after,
        }
        C._validate_body("role-cert", dict(body))
        certs[role_name] = envelope.sign("role-cert", body, bytes(role_issuer_seed))

    order_body = {
        "v": 1,
        **S.binding_of(binding),
        "seq": int(seq),
        "add_peer_id": add_peer,
        "add_node_pubkey": bytes(add_node_pubkey),
        "replace_peer_id": bytes(replace_peer_id),
        "relay_cert_cid": ids.cid(certs["relay"]),
        "control_member_cert_cid": ids.cid(certs["control-member"]),
        "head_signer_cert_cid": ids.cid(certs["head-signer"]),
        "operator_cert_cid": ids.cid(bytes(operator_cert)),
        "issued_unix_ms": now,
    }
    HEAD_SIGNER_ORDER_SCHEMA.validate(order_body)
    return {
        "v": 1,
        "order_body": order_body,
        "relay_cert": certs["relay"],
        "control_member_cert": certs["control-member"],
        "head_signer_cert": certs["head-signer"],
        "operator_cert": bytes(operator_cert),
    }


def sign_order_operator(order_body: Mapping[str, Any], dedicated_operator_seed: bytes) -> dict[str, bytes]:
    """Sign a ``HEAD_SIGNER_ORDER`` with the dedicated operator key (never root)."""
    sk = SigningKey(bytes(dedicated_operator_seed))
    msg = order_preimage(order_body)
    return {"pubkey": bytes(sk.verify_key), "sig": bytes(sk.sign(msg).signature)}


def sign_order_validator(order_body: Mapping[str, Any], validator_seed: bytes) -> bytes:
    """Countersign a ``HEAD_SIGNER_ORDER`` with a validator key."""
    sk = SigningKey(bytes(validator_seed))
    return bytes(sk.sign(order_preimage(order_body)).signature)


def verify_order_operator_sig(
    order_body: Mapping[str, Any],
    operator_sig: Any,
    *,
    run_object: Mapping[str, Any],
    root_pubkey: bytes,
) -> bytes:
    """Verify the dedicated operator signature on ``order_body``; NEVER accepts root."""
    if not gate(run_object):
        raise DynError(D.REFUSED_POLICY, "run does not seal relay_tier_policy.head_signer_replacement")
    op_keys = list(VS.operator_keys(run_object))
    if not op_keys:
        raise DynError(
            D.REFUSED_POLICY,
            "run seals no dedicated operator key (legacy_trunk_home.halt_resume_pubkey / validator_quorum.rotation.operator_pubkeys)",
        )
    if bytes(root_pubkey) in op_keys:
        raise DynError(D.REFUSED_POLICY, "REFUSED_ROOT_OPERATOR: root key may never order a head signer")
    if not isinstance(operator_sig, Mapping):
        raise DynError(D.REFUSED_SIGNATURE, "head-signer-order missing dedicated operator signature")
    claimed_pub = operator_sig.get("pubkey")
    sig = operator_sig.get("sig")
    if not isinstance(claimed_pub, (bytes, bytearray)) or not isinstance(sig, (bytes, bytearray)):
        raise DynError(D.REFUSED_SIGNATURE, "head-signer-order malformed operator signature")
    claimed_pub_b = bytes(claimed_pub)
    if claimed_pub_b == bytes(root_pubkey):
        raise DynError(D.REFUSED_SIGNATURE, "REFUSED_ROOT_SIGNATURE: root key may never order a head signer")
    if claimed_pub_b not in op_keys:
        raise DynError(D.REFUSED_SIGNATURE, "head-signer-order signer is not the sealed dedicated operator key")
    try:
        VerifyKey(claimed_pub_b).verify(order_preimage(order_body), bytes(sig))
    except (BadSignatureError, Exception) as exc:
        raise DynError(D.BAD_SIGNATURE, f"head-signer-order operator signature invalid: {exc}") from None
    return claimed_pub_b


def verify_head_signer_order(
    payload: Mapping[str, Any],
    *,
    run_object: Mapping[str, Any],
    binding: Mapping[str, Any],
    root_pubkey: bytes,
    now_ms: int,
    chain: VS.Chain | None = None,
    max_skew_ms: int = 5_000,
    crl_env: bytes | None = None,
    control_pubkey: bytes | None = None,
    testing: bool = False,
    min_seq: int = 1,
    check_live: bool = True,
) -> dict[str, Any]:
    """Verify sealed policy, dedicated operator signature (never root), validators' quorum,
    and all three operator-signed role certificates under ``root_pubkey``."""
    if not gate(run_object):
        raise DynError(D.REFUSED_POLICY, "run does not seal relay_tier_policy.head_signer_replacement")
    if not isinstance(payload, Mapping) or payload.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "malformed head-signer-order payload")
    order_body = payload.get("order_body")
    if not isinstance(order_body, Mapping):
        raise DynError(D.RECORD_REJECTED, "head-signer-order missing order_body")
    order_body = HEAD_SIGNER_ORDER_SCHEMA.validate(dict(order_body))
    if S.binding_of(order_body) != S.binding_of(binding):
        raise DynError(D.WRONG_RUN, "head-signer-order binding mismatch")
    seq = int(order_body["seq"])
    if seq < int(min_seq):
        raise DynError(D.SEQ_REGRESSION, f"head-signer-order seq {seq} < required {min_seq}")

    add_pub = bytes(order_body["add_node_pubkey"])
    add_peer = bytes(order_body["add_peer_id"])
    if add_peer != ids.peer_id(add_pub):
        raise DynError(D.REFUSED_BINDING, "add_peer_id does not match add_node_pubkey")

    # 1. Dedicated operator key signature (NEVER root!).
    op_pub = verify_order_operator_sig(
        order_body, payload.get("operator_sig"), run_object=run_object, root_pubkey=root_pubkey
    )

    # 2. Validators' quorum signature over the current active validator set.
    if chain is not None:
        cur_vset = chain.current
    elif VS.enabled(run_object):
        cur_vset = VS.Chain(run_object).current
    else:
        cur_vset = VS.sealed_set(run_object)
    val_sigs = payload.get("validator_sigs")
    if not isinstance(val_sigs, Mapping):
        raise DynError(D.REFUSED_QUORUM, "head-signer-order missing validator_sigs")
    msg = order_preimage(order_body)
    signed_validators: list[str] = []
    for vid, sig_raw in sorted(val_sigs.items()):
        vid_s = str(vid)
        if vid_s not in cur_vset.vmap:
            continue
        if not isinstance(sig_raw, (bytes, bytearray)):
            continue
        try:
            VerifyKey(cur_vset.vmap[vid_s]).verify(msg, bytes(sig_raw))
            signed_validators.append(vid_s)
        except Exception:
            continue
    if len(signed_validators) < int(cur_vset.threshold):
        raise DynError(
            D.REFUSED_QUORUM,
            f"head-signer-order has {len(signed_validators)} valid validator signatures, need {cur_vset.threshold}",
        )

    # 3. Verify operator cert under root_pubkey + all 3 role certs for add_peer.
    for k in ("relay_cert", "control_member_cert", "head_signer_cert", "operator_cert"):
        if not isinstance(payload.get(k), (bytes, bytearray)) or not payload[k]:
            raise DynError(D.RECORD_REJECTED, f"head-signer-order missing {k}")
    relay_raw = bytes(payload["relay_cert"])
    cm_raw = bytes(payload["control_member_cert"])
    hs_raw = bytes(payload["head_signer_cert"])
    op_raw = bytes(payload["operator_cert"])
    relay_cid, cm_cid, hs_cid, op_cid = ids.cid(relay_raw), ids.cid(cm_raw), ids.cid(hs_raw), ids.cid(op_raw)
    if (
        order_body["relay_cert_cid"] != relay_cid
        or order_body["control_member_cert_cid"] != cm_cid
        or order_body["head_signer_cert_cid"] != hs_cid
        or order_body["operator_cert_cid"] != op_cid
    ):
        raise DynError(D.REFUSED_DIGEST, "head-signer-order cert CIDs do not match signed order_body")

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
        raise DynError(D.ROLE_DENIED, "operator cert lacks issue-role cap")

    for role_name, raw in (("relay", relay_raw), ("control-member", cm_raw), ("head-signer", hs_raw)):
        if check_live:
            verified = trust.verify_role(raw, node_pubkey=add_pub, handshake_peer_id=add_peer, role=role_name)
            rb = verified.body
        else:
            verified = envelope.verify("role-cert", raw, bytes(op_body["subject_pubkey"]))
            rb = verified.body
            C._validate_body("role-cert", dict(rb))
            if (
                rb["role"] != role_name
                or rb["subject_pubkey"] != add_pub
                or rb["subject_peer_id"] != add_peer
                or rb["operator_id"] != op_body["operator_id"]
                or rb["run_id"] not in ("*", binding["run_id"])
            ):
                raise DynError(D.CERT_INVALID, f"head-signer-order {role_name} role cert mismatch")
        if rb["operator_id"] != op_body["operator_id"]:
            raise DynError(D.CERT_INVALID, f"{role_name} operator_id mismatch")

    return {
        "order_body": order_body,
        "seq": seq,
        "add_peer_id": add_peer,
        "add_node_pubkey": add_pub,
        "replace_peer_id": bytes(order_body["replace_peer_id"]),
        "operator_id": str(op_body["operator_id"]),
        "dedicated_operator_pubkey": op_pub,
        "signed_validators": signed_validators,
        "relay_cert": relay_raw,
        "control_member_cert": cm_raw,
        "head_signer_cert": hs_raw,
        "operator_cert": op_raw,
        "blobs": {relay_cid: relay_raw, cm_cid: cm_raw, hs_cid: hs_raw, op_cid: op_raw},
    }


def commit_head_signer_order(
    store,
    run_id: str,
    binding: dict,
    *,
    leader_guard,
    payload: dict,
    run_object: dict,
    root_pubkey: bytes,
    control_seed: bytes,
    now_ms: int,
    blob_reader: Callable[[bytes], bytes | None] | None = None,
    crl_env: bytes | None = None,
    control_pubkey: bytes | None = None,
    testing: bool = False,
    supported_run_versions=(2,),
    replay_window: int = 256,
) -> tuple[T.Outcome, bytes | None, dict[bytes, bytes]]:
    """Atomically commit a verified operator + validator-quorum ``HEAD_SIGNER_ORDER`` in ``relays/0``."""
    p = S.Partition(run_id, "relays")
    T.require_service(leader_guard, p, "registry")

    chain = None
    if VS.enabled(run_object):
        chain = VS.Chain(run_object)
        try:
            chain.extend_many(VS.read_links(store, run_object))
        except Exception:
            pass
    pre = verify_head_signer_order(
        payload,
        run_object=run_object,
        binding=binding,
        root_pubkey=root_pubkey,
        now_ms=now_ms,
        chain=chain,
        crl_env=crl_env,
        control_pubkey=control_pubkey,
        testing=testing,
        check_live=True,
    )
    peer = pre["add_peer_id"]
    suffix = peer.hex()
    seq = pre["seq"]
    key = S.rest("relay", suffix)
    index = "relay-set/index"
    order_key = f"head-signer-order/{seq}"
    member_key = "head-signer-member/" + suffix
    seq_key = "head-signer-order/current-seq"
    elig_key = "relay-eligibility/" + suffix
    elig_cursor_key = "source/relay-eligibility/" + suffix
    ak, sk = S.rest("relay-auth", peer), S.rest("relay-sess", peer)
    scope = "relay." + suffix
    replay = S.rest("replay", "index", scope)
    q = T.q_key("head-signer-order", peer, seq)
    emitted_blobs: dict[bytes, bytes] = dict(pre["blobs"])
    stored_payload = cbor.encode(dict(payload))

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

    # Locate the run's sealed relay-operator-policy blob from an existing eligibility row in case
    # this replacement relay was admitted at runtime and has no genesis relay-eligibility row yet.
    op_policy_entry: dict[str, Any] | None = None
    try:
        elig_rows, _ = store.range_prefix(p.key("relay-eligibility/"))
        for er in elig_rows:
            try:
                ed = S.RELAY_ELIGIBILITY_SOURCE.decode(er.value)
                dbytes = _read_blob(bytes(ed["dependencies"]))
                if dbytes is None:
                    continue
                for ent in cbor.decode(dbytes):
                    if ent.get("record") == "relay-operator-policy":
                        op_cid = bytes(ent["cid"])
                        op_raw = _read_blob(op_cid)
                        if op_raw is not None:
                            emitted_blobs[op_cid] = op_raw
                            op_policy_entry = {"cid": op_cid, "record": "relay-operator-policy"}
                            break
                if op_policy_entry is not None:
                    break
            except Exception:
                continue
    except Exception:
        pass

    phash = T.payload_hash({"head_signer_order": pre["order_body"], "blobs": sorted(emitted_blobs)})

    def build(r: T.Reads) -> T.Txn:
        tx = (
            T.Txn(p)
            .lineage(binding)
            .leader(leader_guard, service="registry")
            .policy(r.get("policy"), supported_versions=supported_run_versions)
        )
        prev_seq_row = r.get(seq_key)
        prev_seq = int(cbor.decode(prev_seq_row.value)) if prev_seq_row is not None else 0
        if seq != prev_seq + 1:
            raise T.Refuse(D.SEQ_REGRESSION, f"head-signer-order seq {seq} != expected {prev_seq + 1}")
        old_rec = r.decoded(key, S.RELAY_RECORD)
        if old_rec is None or old_rec["status"] != "active":
            raise T.Refuse(D.REFUSED_STATE, "target replacement relay must be active in RelaySet first")
        auth_row, sess_row = r.get(ak), r.get(sk)
        auth, sess = r.decoded(ak, RELAY_AUTH), r.decoded(sk, RELAY_SESSION)
        if (
            auth is None
            or sess is None
            or auth["peer_id"] != peer
            or sess["peer_id"] != peer
            or auth["term"] != sess["term"]
            or auth["term"] != int(old_rec["term"])
            or auth["lease_id"] != str(auth_row.lease)
            or auth_row.lease != sess_row.lease
            or auth_row.lease <= 0
        ):
            raise T.Refuse(D.REFUSED_AUTH, "active relay auth/session required for head-signer promotion")

        next_term = int(old_rec["term"]) + 1
        # Keep the relay's active peer-record-signed relay role cert so peer_record remains valid;
        # add the newly ordered control-member and head-signer role certs into certificates.
        cur_relay_cid = bytes(old_rec["role_cert_cid"])
        new_cm_cid = ids.cid(pre["control_member_cert"])
        new_hs_cid = ids.cid(pre["head_signer_cert"])
        new_op_cid = ids.cid(pre["operator_cert"])
        updated = dict(
            old_rec,
            term=next_term,
            role_cert_cid=cur_relay_cid,
            certificates=cbor.sorted_set([cur_relay_cid, new_cm_cid, new_hs_cid, new_op_cid]),
        )
        S.RELAY_RECORD.validate(updated)

        tx.row(key, r.get(key)).row(index, r.get(index)).row(seq_key, prev_seq_row)
        tx.row(ak, auth_row).row(sk, sess_row).lease(ak, auth_row.lease).lease(sk, sess_row.lease)
        tx.put(ak, RELAY_AUTH.encode(dict(auth, term=next_term)), lease=auth_row.lease)
        tx.put(sk, RELAY_SESSION.encode(dict(sess, term=next_term)), lease=sess_row.lease)

        # Update relay-eligibility/<peer> + cursor to next_term and include new_cm_cid & new_hs_cid
        # in the dependency vector so pxp2p closure_cert_chains finds every CID in RelayRecord.certificates.
        old_elig_row = r.get(elig_key)
        if old_elig_row is not None:
            old_elig = S.RELAY_ELIGIBILITY_SOURCE.decode(old_elig_row.value)
            old_dep_bytes = _read_blob(bytes(old_elig["dependencies"]))
            if old_dep_bytes is None:
                raise T.Refuse(D.RETRY_UNAVAILABLE, "previous eligibility dependency vector unavailable")
            old_deps = cbor.decode(old_dep_bytes)
            S.dependency_vector_bytes(old_deps)
            new_deps_entries = []
            seen_pairs: set[tuple[bytes, str]] = set()
            for entry in old_deps:
                pair = (bytes(entry["cid"]), str(entry["record"]))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    new_deps_entries.append({"cid": pair[0], "record": pair[1]})
            for extra_cid, rec_kind in (
                (cur_relay_cid, "role-cert"),
                (new_cm_cid, "role-cert"),
                (new_hs_cid, "role-cert"),
                (new_op_cid, "operator-cert"),
            ):
                if (extra_cid, rec_kind) not in seen_pairs:
                    seen_pairs.add((extra_cid, rec_kind))
                    new_deps_entries.append({"cid": extra_cid, "record": rec_kind})
            new_dep_bytes = S.dependency_vector_bytes(cbor.sorted_iarray(new_deps_entries, ("cid",)))
            new_dep_cid = ids.cid(new_dep_bytes)
            emitted_blobs[new_dep_cid] = new_dep_bytes
            new_source_gen = max(int(old_elig["source_generation"]) + 1, int(next_term))
            new_source_rev = max(int(old_elig["source_revision"]) + 1, int(r.revision) + 1)
            new_elig_raw = S.RELAY_ELIGIBILITY_SOURCE.encode(dict(
                v=1,
                binding=old_elig["binding"],
                peer_id=peer,
                pubkey=bytes(auth["pubkey"]),
                role_cert_cid=cur_relay_cid,
                operator_cert_cid=new_op_cid,
                term=next_term,
                lease_id=str(auth_row.lease),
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
        elif op_policy_entry is not None:
            # Runtime-admitted replacement relay has no genesis relay-eligibility row yet: create one
            # with the run's relay-operator-policy + role/operator certs so the newly ordered head
            # signer passes T-55 _v2_candidate_guard and can acquire services/heads leadership.
            new_deps_entries = [
                op_policy_entry,
                {"cid": cur_relay_cid, "record": "role-cert"},
                {"cid": new_cm_cid, "record": "role-cert"},
                {"cid": new_hs_cid, "record": "role-cert"},
                {"cid": new_op_cid, "record": "operator-cert"},
            ]
            new_dep_bytes = S.dependency_vector_bytes(cbor.sorted_iarray(new_deps_entries, ("cid",)))
            new_dep_cid = ids.cid(new_dep_bytes)
            emitted_blobs[new_dep_cid] = new_dep_bytes
            new_source_gen = int(next_term)
            new_source_rev = int(r.revision) + 1
            new_elig_raw = S.RELAY_ELIGIBILITY_SOURCE.encode(dict(
                v=1,
                binding=S.binding_of(binding),
                peer_id=peer,
                pubkey=bytes(auth["pubkey"]),
                role_cert_cid=cur_relay_cid,
                operator_cert_cid=new_op_cid,
                term=next_term,
                lease_id=str(auth_row.lease),
                status="live",
                source_generation=new_source_gen,
                source_revision=new_source_rev,
                dependencies=new_dep_cid,
                fence=bytes(32),
            ))
            new_cursor_raw = M.PROJECTION_CURSOR.encode(dict(
                v=1,
                term=1,
                source_partition="0",
                source_lineage=binding["lineage_id"],
                source_generation=new_source_gen,
                source_revision=new_source_rev,
                source_digest=ids.sha256(new_elig_raw),
                floor_generation=new_source_gen,
                heartbeat_seq=0,
                fresh_until=0,
                dependencies=new_dep_cid,
                lease_generation=0,
            ))
            tx.row(elig_key, None).put(elig_key, new_elig_raw)
            tx.row(elig_cursor_key, r.get(elig_cursor_key)).put(elig_cursor_key, new_cursor_raw)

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
        tx.put(seq_key, cbor.encode(seq))
        tx.put(order_key, stored_payload)
        tx.put(member_key, stored_payload)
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
        read_suffixes=["policy", key, index, seq_key, elig_key, elig_cursor_key, ak, sk, replay],
        build=build,
    )
    if not out.ok:
        return out, None, {}
    idx_row, _ = store.get(p.key(index))
    set_seq = int(R.RELAY_INDEX.decode(idx_row.value)["set_seq"]) if idx_row else 1
    rs_env = R.build_relay_set(store, run_id, binding, control_seed, set_seq) if control_seed else None
    return out, rs_env, emitted_blobs


class HeadSignerOverlay:
    """Verify and overlay committed ``relays/0/head-signer-order/*`` records onto a relay runtime."""

    def __init__(
        self,
        store,
        run_object: dict,
        binding: dict,
        *,
        root_pubkey: bytes,
        relays: dict[bytes, dict],
        sink,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self.store = store
        self.run_object = run_object
        self.binding = dict(binding)
        self.root_pubkey = bytes(root_pubkey)
        self.relays = relays
        self.sink = sink
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self.p = S.Partition(binding["run_id"], "relays")
        self.applied_seqs: set[int] = set()
        self.authorized_head_signers: set[bytes] = set()
        self.orders_by_peer: dict[bytes, dict] = {}

    def refresh(self) -> list[bytes]:
        added: list[bytes] = []
        if not gate(self.run_object):
            return added
        try:
            rows, _ = self.store.range_prefix(self.p.key("head-signer-order/"))
        except Exception:
            return added
        chain = None
        if VS.enabled(self.run_object):
            chain = VS.Chain(self.run_object)
            try:
                chain.extend_many(VS.read_links(self.store, self.run_object))
            except Exception:
                pass
        for row in rows:
            suf = row.key.rsplit("/", 1)[-1]
            if not suf.isdigit():
                continue
            seq = int(suf)
            if seq in self.applied_seqs:
                continue
            try:
                payload = cbor.decode(row.value)
                ver = verify_head_signer_order(
                    payload,
                    run_object=self.run_object,
                    binding=self.binding,
                    root_pubkey=self.root_pubkey,
                    now_ms=int(self.clock()),
                    chain=chain,
                    check_live=False,
                )
            except Exception:
                continue
            peer = ver["add_peer_id"]
            for c_cid, c_raw in ver["blobs"].items():
                if self.sink is not None:
                    self.sink.put(c_cid, c_raw)
            entry = dict(self.relays.get(peer) or {})
            entry.setdefault("relay_cert", ver["relay_cert"])
            entry.update({
                "peer_id": peer,
                "node_pubkey": ver["add_node_pubkey"],
                "control_member_cert": ver["control_member_cert"],
                "head_signer_certs": [ver["head_signer_cert"]],
                "operator_cert": ver["operator_cert"],
            })
            self.relays[peer] = entry
            self.authorized_head_signers.add(peer)
            self.orders_by_peer[peer] = ver
            self.applied_seqs.add(seq)
            added.append(peer)
        return added


def collect_quorum_head_signer_signatures(
    order_body: Mapping[str, Any],
    operator_sig: Mapping[str, bytes],
    *,
    run_object: Mapping[str, Any],
    validator_urls: Sequence[str],
    chain: VS.Chain | None = None,
    signer_tls: Any = None,
    timeout_s: float = 10.0,
) -> tuple[dict[str, bytes], dict[str, str]]:
    """Ask each live validator's ``/sign-head-signer`` endpoint to verify the dedicated operator's
    signature and countersign ``order_body``."""
    import base64

    val_chain = chain if chain is not None else VS.Chain(run_object)
    cur = val_chain.current
    body_b64 = base64.b64encode(HEAD_SIGNER_ORDER_SCHEMA.encode(dict(order_body))).decode("ascii")
    req = {
        "order_body_cbor_b64": body_b64,
        "operator": {
            "pubkey_hex": bytes(operator_sig["pubkey"]).hex(),
            "sig_hex": bytes(operator_sig["sig"]).hex(),
        },
    }
    msg = order_preimage(order_body)
    sigs: dict[str, bytes] = {}
    errors: dict[str, str] = {}
    for url in validator_urls:
        try:
            code, doc = VS._pinned_post(
                str(url).rstrip("/") + "/sign-head-signer",
                req,
                tls_sha256=None,
                timeout_s=timeout_s,
                signer_tls=signer_tls,
            )
            if code != 200 or not doc.get("ok"):
                errors[str(url)] = f"{code}: {doc.get('status', '')} {doc.get('error', '')}".strip()
                continue
            vid = str(doc["validator_id"])
            sig = bytes.fromhex(str(doc["sig_hex"]))
            if vid not in cur.vmap:
                errors[str(url)] = f"validator {vid!r} not in active set"
                continue
            VerifyKey(cur.vmap[vid]).verify(msg, sig)
            sigs[vid] = sig
        except Exception as exc:
            errors[str(url)] = f"{type(exc).__name__}: {exc}"
    return sigs, errors
