"""R0 cohort verification through A2's authenticated-source extension point."""

import copy
import time
from contextlib import contextmanager,nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field

from mesh.control import members as M, heads as H
from mesh.control import projection as P
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.client import Get, Compacted, StoreError, StoreUnavailable
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D
from mesh.wire import cbor, envelope, ids
from .head_sources import canonical_endpoints


@dataclass(frozen=True)
class EligibleRelay:
    """Current read evidence; consumers still need a local compare for effects."""

    peer_id: bytes
    pubkey: bytes
    term: int
    lease_id: int
    source_revision: int
    head_cid: bytes
    role_cert_cid: bytes
    # Local provenance for the independent CPU observer. It carries no authority.
    native_transcript: bytes = field(default=b"", compare=False, repr=False)


def _sealed_validator_probes_allowed(run_object) -> bool:
    tier = run_object.get("relay_tier_policy") if isinstance(run_object, dict) else None
    return isinstance(tier, dict) and any(
        tier.get(k) is True
        for k in (
            "relay_cert_renewal",
            "control_member_cert_renewal",
            "head_signer_replacement",
            "genesis_relays_ordinary",
        )
    )


def _is_validator_probe_body(body) -> bool:
    return (
        isinstance(body, dict)
        and body.get("v") == 1
        and type(body.get("v")) is int
        and isinstance(body.get("receipts"), list)
        and isinstance(body.get("target_peer_id"), bytes)
    )


def _verify_validator_probe_evidence(a, record, probe_raw, timing):
    """Cryptographically verify sealed validator-quorum probe_evidence (Item 1/2/3)."""
    from mesh.control import relay_membership as _rm, validator_set as _vs

    vq = a.run_object.get("validator_quorum")
    M.require(isinstance(vq, dict) and isinstance(vq.get("validators"), list) and bool(vq["validators"]), D.REFUSED_RECEIPT)
    vkeys = tuple(bytes(v["pubkey"]) for v in vq["validators"])
    thr = int(vq.get("threshold", len(vkeys)))
    if "rotation" in vq:
        pol = _rm.RotatingValidatorRelayPolicy(validator_pubkeys=vkeys, threshold=thr)
        pol.chain = _vs.chain_for(a.run_object)
    else:
        pol = _rm.ValidatorRelayPolicy(validator_pubkeys=vkeys, threshold=thr)
    body = cbor.decode(probe_raw)
    probed_times = []
    for item in body.get("receipts", ()):
        if isinstance(item, dict) and isinstance(item.get("body"), bytes):
            try:
                rb = cbor.decode(item["body"])
                if isinstance(rb, dict) and type(rb.get("probed_unix_ms")) is int:
                    probed_times.append(rb["probed_unix_ms"])
            except Exception:
                pass
    M.require(bool(probed_times), D.REFUSED_RECEIPT)
    max_t = max(probed_times)
    min_t = min(probed_times)
    M.require(max_t <= int(a.head["time_unix_ms"]) + int(timing["max_skew"]), D.REFUSED_RECEIPT)
    try:
        _rm.verify_probe_evidence(
            probe_raw,
            policy=pol,
            binding=S.binding_of(a.head),
            relay_record=record,
            now_ms=max_t,
            max_age_ms=max(_rm.DEFAULT_PROBE_MAX_AGE_MS, (max_t - min_t) + 60_000),
        )
    except DynError as exc:
        raise T.Refuse(exc.status, exc.detail) from None


class EligibleRelayReader:
    """Authenticated live relay reader for services and liveness.

    Uses one quorum cut of existing relays/0 rows. It deliberately writes no
    projection: the partition-local eligibility schema/CAS belongs to schema.
    Callers must not use a returned dataclass as a transferable entitlement.
    """

    def __init__(self, store, sources, roles, *, peer_record, implemented_versions=(1,)):
        if roles.sources is not sources:
            raise ValueError("role directory and reader must share current-head source")
        self.store, self.sources, self.roles, self.peer_record = store, sources, roles, peer_record
        self.implemented_versions = frozenset(implemented_versions)
        self.p = S.Partition(sources.trust.binding["run_id"], "relays")
        self._request_peers = ContextVar('r1_original_peer_bytes',default=None)

    @contextmanager
    def peer_record_scope(self):
        """Immutable transport bytes only; each use still validates fresh rows."""
        if self._request_peers.get() is not None:
            yield
            return
        token = self._request_peers.set({})
        try: yield
        finally: self._request_peers.reset(token)

    def _original_peer(self,accepted,peer):
        cache = self._request_peers.get()
        key = accepted.head_cid,peer
        if cache is None:
            return self.peer_record(peer)
        if key not in cache:
            M.require(len(cache) < 64,D.REFUSED_LIMIT)
            raw = self.peer_record(peer)
            M.require(type(raw) is bytes,D.RETRY_UNAVAILABLE)
            cache[key] = raw
        return cache[key]

    def read(self, peer, *, expected_term=None, handshake_peer_id=None):
        # Load immutable bytes BEFORE the role cut takes its original pin.
        # Staging grants no authority; the actual cut selects the live head
        # afterward and repeats every original source/signature/lease/floor
        # check. Keep the SAME original budget across both stages.
        from mesh.runtime.committed_reads import ReadBudget
        started = time.monotonic()
        # The live relay's store is configured from its verified RunObject.
        # Bound the first adoption wait before that head can supply its own
        # signed limit. Both limits start at entry into this original proof.
        with ReadBudget(started + self.store.timeout).locked(self.sources._lock):
            initial = self.sources.peek()
        budget = ReadBudget(started + initial.run_object['limits']['rpc_query_deadline_ms'] / 1000)
        with cbor.decoding_scope():
            while True:
                budget.check()
                with self.sources.raw_preparation_scope(initial, budget=budget):
                    with budget.locked(self.sources._lock):
                        current = self.sources.peek()
                        if current.head_cid == initial.head_cid:
                            return self._read_at_head(current, peer, expected_term=expected_term,
                                handshake_peer_id=handshake_peer_id, budget=budget)
                # The previous immutable preparation lost its head before
                # the role read began. Stage the actual successor outside
                # adoption, still within this one original allocation.
                initial = current

    def _read_at_head(self, a, peer, *, expected_term, handshake_peer_id, budget):
        # This unpinned current read may restage once after a genuine adoption
        # advance. A rejected old cut grants nothing: repeat ALL original IO,
        # roles, CRL, live lease/source and closing identity checks on the new
        # cut, within the SAME original budget. Head-bound verify_read below
        # must still refuse rather than silently change its requested head.
        for attempt in range(2):
            budget.check()
            try:
                suffixes = self._staged_keys(a, peer)
                with self.store.request_deadline(budget.deadline):
                    rows, revision = self.store.get_many([self.p.key(k) for k in suffixes])
                    raw = self._original_peer(a,peer)
                with self.sources.cut(expected=a.head_cid) as current:
                    result = self._read(current, peer, rows, revision, raw,
                        expected_term=expected_term, handshake_peer_id=handshake_peer_id)
                budget.check()
                return result
            except (StoreError, StoreUnavailable, Compacted, ConnectionError, TimeoutError) as exc:
                raise DynError(D.RETRY_UNAVAILABLE, "current relay source unavailable") from exc
            except DynError as exc:
                if attempt or exc.status not in (D.REFUSED_PREDECESSOR,D.HEAD_BELOW_FLOOR):
                    raise
                newer = self.sources.peek()
                if newer.head_cid == a.head_cid:
                    raise
                a = newer

    def verify_read(self, peer, *, head_cid, deadline, cancel=None):
        """Participant adapter: exact accepted identities plus current quorum.

        Services installs this as keeper.verify_relay_read. No cached boolean,
        certificate alone, or absent accepted auth/session row can satisfy it.
        """
        try:
            return self._verify_read(peer, head_cid=head_cid, deadline=deadline, cancel=cancel)
        except T.Refuse as exc:
            raise DynError(exc.status, exc.detail) from None

    def _verify_read(self, peer, *, head_cid, deadline, cancel):
        from mesh.runtime.committed_reads import ReadBudget
        budget=ReadBudget(deadline,cancel)
        budget.check()
        # The initial detached identity is part of this SAME original read,
        # including the wait before its immutable closure is staged.
        with budget.locked(self.sources._lock):
            initial=self.sources.peek()
        with cbor.decoding_scope(),self.sources.raw_preparation_scope(initial,budget=budget):
            budget.check()
            with budget.locked(self.sources._lock):
                return self._verify_read_at_head(peer,head_cid=head_cid,deadline=deadline,cancel=cancel)

    def _verify_read_at_head(self, peer, *, head_cid, deadline, cancel):
        from mesh.runtime.committed_reads import ReadBudget
        budget = ReadBudget(deadline, cancel)
        budget.check()
        a = self.sources.peek()
        M.require(a.head_cid == head_cid, D.HEAD_BELOW_FLOOR)
        try:
            with self.store.request_deadline(deadline):
                rows, revision = self.store.get_many([self.p.key(k) for k in self._staged_keys(a, peer)])
                raw = self._original_peer(a,peer)
        except (StoreError, StoreUnavailable, Compacted, ConnectionError, TimeoutError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, "current relay source unavailable") from exc
        budget.check()
        with self.sources.cut(expected=head_cid) as a:
            bundle = S.HEAD_BUNDLE.decode(self.sources.blob(a.head["head_bundle_cid"]))
            combined = cbor.decode(self.sources.blob(bundle["snapshot_cid"]))
            accepted_rows = {e["k"]: e["row"] for e in combined
                if (e["domain"], e["partition"]) == ("relays", "0")}
            _, vector = self._closure(a)
            source = next(e for e in vector if (e["domain"], e["partition"]) == ("relays", "0"))
            fence_key = "fence/relay/" + peer.hex()
            M.require(rows[self.p.key(fence_key)] is None and fence_key not in accepted_rows, D.REFUSED_AUTH)
            for key in self._source_keys(peer)[2:]:
                if key.startswith("fence/"):
                    continue
                row = rows[self.p.key(key)]
                if row is not None and row.mod_revision > source["revision"]:
                    raise T.Refuse(
                        D.HEAD_BELOW_FLOOR,
                        "live relay source/auth/session advanced past adopted head",
                    )
            result = self._read(a, peer, rows, revision, raw)
            for key in self._source_keys(peer)[2:]:
                row = rows[self.p.key(key)]
                if key.startswith("fence/"):
                    M.require(row is None and key not in accepted_rows, D.REFUSED_AUTH)
                else:
                    M.require(row is not None and row.mod_revision <= source["revision"]
                        and accepted_rows.get(key) == row.value, D.REFUSED_RECEIPT,
                        "accepted relay source/auth/session export is incomplete or changed")
            budget.check()
            return EligibleRelay(result.peer_id, result.pubkey, result.term, result.lease_id,
                source["revision"], head_cid, result.role_cert_cid)

    @staticmethod
    def _source_keys(peer):
        return ("lineage", "policy", "relay/" + peer.hex(),
                S.rest("relay-auth", peer), S.rest("relay-sess", peer),
                "fence/relay/" + peer.hex(), "relay-eligibility/" + peer.hex())

    def _staged_keys(self, a, peer):
        keys = set(self._source_keys(peer))
        record = next((r for r in a.relay_set["entries"] if r["peer_id"] == peer), None)
        if record is not None and "probe_receipts_cid" in record:
            body = cbor.decode(self.sources.blob(record["probe_receipts_cid"]))
            if _sealed_validator_probes_allowed(a.run_object) and _is_validator_probe_body(body):
                return sorted(keys)
            witnesses = body.get("witnesses", []) if isinstance(body, dict) else []
            M.require(type(witnesses) is list and len(witnesses) == 2
                and all(type(w) is bytes for w in witnesses), D.REFUSED_RECEIPT)
            for witness in witnesses:
                ids.pubkey_from_peer_id(witness)
                keys.update(self._source_keys(witness))
        return sorted(keys)

    def policy_transition(self, runtime, accepted, *, peer=None):
        """Named T-46/T-47/head protocol only; returns original local CAS rows.

        The CURRENT head still supplies every role, CRL, peer and eligibility
        check. Only the policy source can be its exact signed committed
        successor. Ordinary read/conjoin never calls this protocol.
        """
        from mesh.control.policy_decision import read_source
        value, source = read_source(runtime,accepted)
        peer = runtime.node.peer_id if peer is None else peer
        rows, revision = self.store.get_many([self.p.key(k) for k in self._staged_keys(accepted,peer)])
        evidence = self._read(accepted,peer,rows,revision,self._original_peer(accepted,peer),
            next_policy=value)
        M.require(self.store.lease_ttl(evidence.lease_id) > 0,D.REFUSED_AUTH)
        return value,{**source,**rows}

    def _read(self, a, peer, rows, revision, raw, *, expected_term=None, handshake_peer_id=None,
              next_policy=None):
        from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
        from mesh.discovery.records import PARALLAX_PEER_RECORD
        from mesh.identity.signing import NegotiationPolicy

        # S1's bootstrap-only relay population remains closed (C-RC2-12).
        M.require(a.run_object["v"] != 1 or peer in self.sources.initial_peers,
                  D.REFUSED_ROLE, "non-genesis relay requires versioned admission")
        approved = [r for r in a.relay_set["entries"] if r["peer_id"] == peer]
        M.require(len(approved) == 1, D.NOT_IN_RELAY_SET)
        record = approved[0]
        lineage, policy, relay, auth_row, sess_row, fence, eligibility = [
            rows[self.p.key(k)] for k in self._source_keys(peer)]
        M.require(lineage is not None and S.LINEAGE_BINDING.decode(lineage.value)
                  == self.sources.trust.binding, D.REFUSED_BINDING)
        M.require(policy is not None and (S.POLICY_COPIES.decode(policy.value) == a.policy
                  or next_policy is not None and S.POLICY_COPIES.decode(policy.value) == next_policy)
                  and a.policy["run_status"] != "CLOSED", D.REFUSED_POLICY)
        M.require(relay is not None and relay.value == S.RELAY_RECORD.encode(record)
                  and record["status"] == "active" and fence is None, D.REFUSED_AUTH)
        M.require(auth_row is not None and sess_row is not None, D.REFUSED_AUTH)
        auth, sess = RELAY_AUTH.decode(auth_row.value), RELAY_SESSION.decode(sess_row.value)
        M.require(auth["peer_id"] == sess["peer_id"] == peer and auth["role"] == "relay"
                  and auth["term"] == sess["term"] == record["term"]
                  and (expected_term is None or expected_term == record["term"]), D.REFUSED_TERM)
        M.require(auth["lease_id"] == sess["lease_id"] == str(auth_row.lease)
                  and auth_row.lease == sess_row.lease > 0, D.REFUSED_AUTH)
        handshake = peer if handshake_peer_id is None else handshake_peer_id
        verifier = self.roles._verifier()
        role = self.roles._verify(a, peer, "relay", record["role_cert_cid"], handshake, verifier=verifier)
        M.require(auth["pubkey"] == role.body["subject_pubkey"], D.CERT_INVALID)
        if a.run_object["v"] == 2 or peer not in self.sources.initial_peers:
            M.require(eligibility is not None, D.REFUSED_AUTH, "current eligibility source required")
            self._eligibility(a, record, eligibility.value, auth["pubkey"], auth_row.lease,
                              rows=rows, now_ms=self.sources.trust.clock())
        M.require(raw is not None, D.RETRY_UNAVAILABLE)
        hint = PARALLAX_PEER_RECORD.decode(envelope.open_envelope(raw, max_size=16 * 1024)["body"])
        certs = dict(zip(hint["roles"], hint["role_cert_cids"]))
        M.require("trainer" not in hint["roles"] and certs.get("relay") == record["role_cert_cid"], D.REFUSED_ROLE)
        for name, cid in certs.items():
            self.roles._verify(a, peer, name, cid, handshake, verifier=verifier)
        # Check the signed registry binding before validate_peer can advance its
        # peer sequence cache. An uncommitted endpoint/sequence is never adopted.
        M.require(hint["seq"] >= record["peer_seq"] and hint["package_digest"] == record["package_digest"]
                  and hint["region"] == record["region"]
                  and hint["capacity_class"] in a.run_object["allowed_capacity_classes"]
                  and len(hint["multiaddrs"]) == len(set(hint["multiaddrs"]))
                  and cbor.sorted_set(hint["multiaddrs"]) == cbor.sorted_set(list({e["multiaddr"] for e in record["public_endpoints"]}))
                  and canonical_endpoints(hint.get("backend_endpoints", [])) == canonical_endpoints(record.get("backend_endpoints", [])), D.CERT_INVALID)
        policy_view = NegotiationPolicy(a.policy["protocol_version_min"], a.policy["protocol_version_max"],
            self.implemented_versions,
            {p["digest"]: p["valid_from_token"] for p in a.policy["packages"]},
            frozenset(a.policy["packages_revoked"]))
        verified_peer = verifier.validate_peer(raw, node_pubkey=auth["pubkey"],
            handshake_peer_id=handshake, claimed_roles=set(hint["roles"]),
            role_certificates={r: self.sources.blob(cid) for r, cid in certs.items()},
            join_certificate=None, capacity_classes=set(a.run_object["allowed_capacity_classes"]),
            policy=policy_view, peer_schema_validator=PARALLAX_PEER_RECORD.validate)
        # The enclosing current_head context rolls this back on closing failure.
        self.sources.trust._peers[peer] = verified_peer
        return EligibleRelay(peer, auth["pubkey"], record["term"], auth_row.lease,
                             revision, a.head_cid, record["role_cert_cid"])

    def verify_relay(self, peer):
        try:
            self.read(peer)
            return True
        except (DynError, T.Refuse) as exc:
            if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.REFUSED_PREDECESSOR):
                raise
            return False
        except (ValueError, KeyError, TypeError):
            return False

    def _closure(self, a):
        bundle = S.HEAD_BUNDLE.decode(self.sources.blob(a.head["head_bundle_cid"]))
        return (cbor.decode(self.sources.blob(bundle["dependency_vector_cid"])),
                cbor.decode(self.sources.blob(bundle["source_vector_cid"])))

    def _eligibility(self, a, record, raw, pubkey, lease, *, rows, now_ms):
        """Authenticate the actual schema source and its retained proof bytes.

        Probe bytes are existing Q quorum values, authenticated by the accepted
        source dependency closure, never a new signed wire domain. This verifies
        a producer's committed evidence; it cannot produce probe measurements.
        """
        from mesh.control.relay_sessions import probe_accepts, RELAY_AUTH, RELAY_SESSION
        timing = a.run_object["timing"]
        M.require(-timing["max_skew"] <= now_ms-a.head["time_unix_ms"]
            <= timing["T_stale"]+timing["max_skew"], D.HEAD_STALE)
        value = S.RELAY_ELIGIBILITY_SOURCE.decode(raw)
        peer = record["peer_id"]
        M.require(value["binding"] == S.binding_of(a.head) and value["peer_id"] == peer
            and value["pubkey"] == pubkey and value["role_cert_cid"] == record["role_cert_cid"]
            and value["term"] == record["term"] and value["lease_id"] == str(lease)
            and value["status"] == "live" and value["fence"] == bytes(32), D.REFUSED_AUTH)
        declared, vector = self._closure(a)
        pairs = {(e["cid"], e["record"]) for e in declared}
        M.require((ids.cid(raw), "relay-eligibility-source") in pairs, D.REFUSED_RECEIPT)
        source = next((e for e in vector if (e["domain"], e["partition"]) == ("relays", "0")), None)
        M.require(source is not None and source["lineage_id"] == a.head["lineage_id"]
            and source["revision"] >= value["source_revision"], D.REFUSED_PREDECESSOR)
        deps = cbor.decode(self.sources.blob(value["dependencies"]))
        S.dependency_vector_bytes(deps)
        M.require({(e["cid"], e["record"]) for e in deps} <= pairs, D.REFUSED_RECEIPT)
        operator_policy = H.validate_relay_operator_dependencies(value, deps, self.sources.blob)
        M.require(record["operator_id"] in operator_policy["operator_ids"], D.ROLE_DENIED)
        M.require(value["operator_cert_cid"] in record["certificates"]
            and value["operator_cert_cid"] in {e["cid"] for e in deps}
            and record["role_cert_cid"] in {e["cid"] for e in deps}, D.REFUSED_RECEIPT)
        operator = self.sources.trust.verify_operator(self.sources.blob(value["operator_cert_cid"]))
        M.require(operator.body["operator_id"] == record["operator_id"]
            and self.sources.trust.is_revoked(operator) is False, D.REVOKED)
        if "probe_receipts_cid" in record:
            cid = record["probe_receipts_cid"]
            probe_raw = self.sources.blob(cid)
            body = cbor.decode(probe_raw)
            if _sealed_validator_probes_allowed(a.run_object) and _is_validator_probe_body(body):
                _verify_validator_probe_evidence(a, record, probe_raw, timing)
            else:
                M.require(cid in {e["cid"] for e in deps}, D.REFUSED_RECEIPT)
                M.require(set(body) == {"v", "candidate", "autonat", "witnesses", "endpoint_probes"}
                    and body["v"] == 1 and type(body["v"]) is int, D.REFUSED_RECEIPT)
                probes = [(p["multiaddr"], p["witness"], p["ok"], p["observed_unix_ms"])
                          for p in body["endpoint_probes"]]
                # Decode without coercing bools/times; FixtureProbe is not used as
                # evidence authority. The accessor just exposes these exact bytes.
                class Probe:
                    autonat = lambda _: body["autonat"]
                    witnesses = lambda _: tuple(body["witnesses"])
                    receipts_cid = lambda _: cid
                    canonical_bytes = lambda _: probe_raw
                    endpoint_probes = lambda _: tuple(probes)
                M.require(probe_accepts(record, Probe(), now_ms=now_ms), D.REFUSED_RECEIPT)
                witnesses = body["witnesses"]
                M.require(all(p[1] in witnesses for p in probes), D.REFUSED_RECEIPT)
                for witness in witnesses:
                    row = next((r for r in a.relay_set["entries"] if r["peer_id"] == witness), None)
                    M.require(row is not None and row["status"] == "active"
                        and row["operator_id"] in operator_policy["operator_ids"], D.REFUSED_RECEIPT)
                    role = self.roles._verify(a, witness, "relay", row["role_cert_cid"], witness)
                    ak, sk = S.rest("relay-auth", witness), S.rest("relay-sess", witness)
                    auth_row, sess_row = rows.get(self.p.key(ak)), rows.get(self.p.key(sk))
                    M.require(auth_row is not None and sess_row is not None
                        and auth_row.lease == sess_row.lease > 0
                        and rows.get(self.p.key("fence/relay/" + witness.hex())) is None, D.REFUSED_AUTH)
                    auth, sess = RELAY_AUTH.decode(auth_row.value), RELAY_SESSION.decode(sess_row.value)
                    M.require(auth["peer_id"] == sess["peer_id"] == witness
                        and auth["pubkey"] == role.body["subject_pubkey"] and auth["role"] == "relay"
                        and auth["term"] == sess["term"] == row["term"]
                        and auth["lease_id"] == sess["lease_id"] == str(auth_row.lease)
                        and rows.get(self.p.key("relay/" + witness.hex())) is not None
                        and rows[self.p.key("relay/" + witness.hex())].value == S.RELAY_RECORD.encode(row), D.REFUSED_AUTH)
                # Q's exact original admission/endpoint payload, not CID presence.
                receipts = [S.OPERATION_RECEIPT.decode(self.sources.blob(e["cid"]))
                            for e in deps if e["record"] == "operation-receipt"]
                def matches(receipt):
                    prefix = T.q_key("relay", peer, "admit") + "."
                    if receipt["q"].startswith(prefix):
                        seq = receipt["q"][len(prefix):]
                        if not seq.isdecimal() or str(int(seq)) != seq or int(seq) < 1:
                            return False
                        payload = dict(record=record, evidence=probe_raw, admission_seq=int(seq))
                    elif receipt["q"] == T.q_key("relay", peer, "endpoint", record["peer_seq"]):
                        payload = dict(record=record, evidence=probe_raw)
                    else:
                        return False
                    return (S.binding_of(receipt) == value["binding"] and receipt["result"] == "OK"
                            and receipt["payload_hash"] == T.payload_hash(payload))
                M.require(any(matches(r) for r in receipts), D.REFUSED_RECEIPT, "exact Q receipt required")
        else:
            M.require(peer in self.sources.initial_peers, D.REFUSED_RECEIPT)
        M.require(record["capacity_slots"] > 0 and record["capacity_bps"] > 0, D.REFUSED_CAPACITY)
        return value

    def keys(self, peer):
        """Complete local suffix set, including the compared ABSENCE of fence."""
        return ("lineage", "policy", "relay-eligibility/" + peer.hex(),
                "source/relay-eligibility/" + peer.hex(), "relay-copy/" + peer.hex(),
                "source/relay-copy/" + peer.hex(), S.rest("relay-auth", peer),
                S.rest("relay-sess", peer), "fence/relay/" + peer.hex())

    def conjoin(self, tx, reads, peer, *, now_ms, policy_transition=None):
        with self.sources._lock:
            return self._conjoin_at_head(tx,reads,peer,now_ms=now_ms,policy_transition=policy_transition)

    def _conjoin_at_head(self, tx, reads, peer, *, now_ms, policy_transition=None):
        """Validate current evidence and add local C-09/lease/fence compares only.

        The effect owner supplies E/L/Q/receipt/replay. This method never writes,
        grants a lease, renews a session, or treats EligibleRelay as an entitlement.
        """
        from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
        from mesh.runtime.backbone.dyn_handlers.publication import source_copy_digest
        M.require(type(now_ms) is int and now_ms >= 0 and tx.p == reads.partition
            and tx.p.run_id == self.p.run_id, D.REFUSED_BINDING)
        keys = self.keys(peer)
        M.require(all(tx.p.key(k) in reads.rows for k in keys), D.REFUSED_RECEIPT)
        M.require(all(reads.get(k) is not None for k in keys[:-1]) and reads.get(keys[-1]) is None,
                  D.REFUSED_AUTH)
        # Validate remote source and peer in the SAME final trust cut as local
        # source copies. Remote rows are never used as cross-partition compares.
        a = self.sources.peek()
        try:
            rows, revision = self.store.get_many([self.p.key(k) for k in self._staged_keys(a, peer)])
            peer_raw = self._original_peer(a,peer)
        except (StoreError, StoreUnavailable, Compacted, ConnectionError, TimeoutError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, "current relay source unavailable") from exc
        staged = T.Txn(tx.p)
        with self.sources.cut(expected=a.head_cid) as a:
            next_policy = None
            if policy_transition is not None:
                from mesh.control.policy_decision import read_source, comparisons
                next_policy, source_rows = read_source(policy_transition,a)
                staged.compares.extend(comparisons({**source_rows,**rows}))
            evidence = self._read(a, peer, rows, revision, peer_raw,next_policy=next_policy)
            M.require(a.run_object["v"] == 2, D.REFUSED_POLICY, "v1 effects remain bootstrap-only")
            M.require(reads.decoded("lineage", S.LINEAGE_BINDING) == self.sources.trust.binding
                and reads.decoded("policy", S.POLICY_COPIES) in (a.policy,next_policy), D.REFUSED_POLICY)
            local = reads.get(keys[2])
            record = next(r for r in a.relay_set["entries"] if r["peer_id"] == peer)
            value = self._eligibility(a, record, local.value, evidence.pubkey, evidence.lease_id,
                                      rows=rows, now_ms=now_ms)
            M.require(local.value == rows[self.p.key(keys[2])].value, D.REFUSED_PREDECESSOR)
            copy = reads.decoded(keys[4], P.SOURCE_COPY)
            M.require(copy["copy_kind"] == "relay" and copy["source_domain"] == "relays"
                and copy["source_partition"] == "0" and copy["source_lineage"] == a.head["lineage_id"]
                and copy["source_generation"] == value["source_generation"]
                and copy["source_revision"] == value["source_revision"]
                and copy["dependencies"] == value["dependencies"]
                and copy["decision_digest"] == source_copy_digest(copy)
                and self.sources.blob(copy["payload_cid"]) == S.RELAY_RECORD.encode(record)
                and copy["payload_digest"] == ids.sha256(S.RELAY_RECORD.encode(record)), D.REFUSED_RECEIPT)
            for cursor_key in (keys[3], keys[5]):
                cursor = reads.decoded(cursor_key, M.PROJECTION_CURSOR)
                M.require(cursor["source_partition"] == "0" and cursor["source_lineage"] == a.head["lineage_id"]
                    and cursor["source_generation"] == cursor["floor_generation"] == value["source_generation"]
                    and cursor["source_revision"] == value["source_revision"]
                    and cursor["source_digest"] == copy["decision_digest"]
                    and cursor["dependencies"] == value["dependencies"], D.REFUSED_PREDECESSOR)
            auth, sess = reads.decoded(keys[6], RELAY_AUTH), reads.decoded(keys[7], RELAY_SESSION)
            M.require(auth["peer_id"] == sess["peer_id"] == peer and auth["pubkey"] == evidence.pubkey
                and auth["role"] == "relay" and auth["term"] == sess["term"] == evidence.term
                and auth["lease_id"] == sess["lease_id"] == str(evidence.lease_id)
                and reads.get(keys[6]).lease == reads.get(keys[7]).lease == evidence.lease_id, D.REFUSED_AUTH)
            for key in keys:
                staged.row(key, reads.get(key))
            staged.lease(keys[6], evidence.lease_id).lease(keys[7], evidence.lease_id)
        tx.compares.extend(staged.compares)
        for key in staged.guarded:
            tx._guard(key)


def snapshot(source):
    return (
        S.LINEAGE_BINDING.encode(source.binding),
        M.PARTICIPANT_RECORD.encode(source.member),
        None if source.session is None else M.SESSION_RECORD.encode(source.session),
        None if source.fence is None else M.FENCE_RECORD.encode(source.fence),
        source.revision,
        source.generation,
        source.role,
        source.effect_scope,
        source.dependencies,
    )


class SourceChecks:
    """One current quorum cut per complete verification pass, never a hint cache."""

    def __init__(self, projection, sources):
        self.store, self.binding = projection.store, projection.binding
        self.p = S.Partition(projection.p.run_id, "members")
        self.expected = {
            source.member["participant_id"]: snapshot(source) for source in sources
        }
        M.require(len(self.expected) == len(sources), D.REFUSED_RECEIPT)
        self.seen = set()
        self.current = {}

    def _read(self):
        keys = [self.p.key("lineage")]
        for pid, expected in self.expected.items():
            member = M.PARTICIPANT_RECORD.decode(expected[1])
            keys.extend(
                self.p.key(key)
                for key in (
                    "part/" + pid,
                    "sess/" + pid,
                    f"fence/{pid}/{member['incarnation']}",
                )
            )
        request = T.Txn(self.p)
        request.success = [Get(key) for key in keys]
        request.check_budget()
        rows, _ = self.store.get_many(keys)
        lineage = rows[self.p.key("lineage")]
        M.require(
            lineage is not None
            and S.LINEAGE_BINDING.decode(lineage.value) == self.binding,
            D.REFUSED_BINDING,
        )
        current = {}
        for pid, expected in self.expected.items():
            inc = M.PARTICIPANT_RECORD.decode(expected[1])["incarnation"]
            part, sess, fence = (
                rows[self.p.key(key)]
                for key in (
                    "part/" + pid,
                    "sess/" + pid,
                    f"fence/{pid}/{inc}",
                )
            )
            M.require(part is not None, D.INCARNATION_STALE)
            member = M.PARTICIPANT_RECORD.decode(part.value)
            M.require(member["participant_id"] == pid, D.REFUSED_RECEIPT)
            if sess is not None:
                session = M.SESSION_RECORD.decode(sess.value)
                M.require(sess.lease == int(session["lease_id"]), D.REFUSED_AUTH)
            current[pid] = (
                lineage.value,
                part.value,
                None if sess is None else sess.value,
                None if fence is None else fence.value,
                max(row.mod_revision for row in (part, sess, fence) if row is not None),
                member["term"],
                "trainer",
                "participant",
                P.EMPTY_CID,
            )
        return current

    def __call__(self, source):
        pid = source.member["participant_id"]
        M.require(
            pid in self.expected and snapshot(source) == self.expected[pid],
            D.REFUSED_RECEIPT,
        )
        if not self.seen or pid in self.seen:
            # [DECISION] A2 starts each builder attempt at its first source.
            # Re-read every requested part/session/fence together on each pass,
            # including after a destination CAS failure. Nothing survives a
            # projection operation, and every source must match byte for byte.
            self.current = self._read()
            self.seen.clear()
        self.seen.add(pid)
        M.require(
            self.current[pid] == self.expected[pid],
            D.REFUSED_PREDECESSOR,
            "source snapshot is no longer current",
        )
        return True


class RelayProjection(P.Projection):
    def read_sources(self, pids):
        """A2's member-source read in two coherent cuts for a bounded cohort."""
        pids = list(pids)
        M.require(1 <= len(pids) <= 6 and len(set(pids)) == len(pids), D.REFUSED_LIMIT)
        partition = S.Partition(self.p.run_id, "members")
        first, _ = self.store.get_many(
            [partition.key(S.rest("part", pid)) for pid in pids]
        )
        incarnations = {}
        for pid in pids:
            row = first[partition.key(S.rest("part", pid))]
            M.require(row is not None, D.INCARNATION_STALE)
            incarnations[pid] = M.PARTICIPANT_RECORD.decode(row.value)["incarnation"]
        keys = [partition.key("lineage")]
        for pid, inc in incarnations.items():
            keys.extend(
                partition.key(S.rest(kind, pid, *([inc] if kind == "fence" else [])))
                for kind in ("part", "sess", "fence")
            )
        budget = T.Txn(partition)
        budget.success = [Get(key) for key in keys]
        budget.check_budget()
        rows, _ = self.store.get_many(keys)
        lineage = rows[partition.key("lineage")]
        M.require(
            lineage is not None
            and S.LINEAGE_BINDING.decode(lineage.value) == self.binding,
            D.REFUSED_BINDING,
        )
        result = []
        for pid, inc in incarnations.items():
            part, sess, fence = (
                rows[
                    partition.key(
                        S.rest(kind, pid, *([inc] if kind == "fence" else []))
                    )
                ]
                for kind in ("part", "sess", "fence")
            )
            M.require(part is not None, D.INCARNATION_STALE)
            member = M.PARTICIPANT_RECORD.decode(part.value)
            M.require(
                member["participant_id"] == pid and member["incarnation"] == inc,
                D.REFUSED_TERM,
            )
            session = M.SESSION_RECORD.decode(sess.value) if sess else None
            fenced = M.FENCE_RECORD.decode(fence.value) if fence else None
            M.require(
                (
                    member["status"] == "live"
                    and session is not None
                    and session["incarnation"] == inc
                    and fenced is None
                )
                or fenced is not None,
                D.REFUSED_AUTH,
            )
            if session:
                M.require(sess.lease == int(session["lease_id"]), D.REFUSED_AUTH)
            revision = max(
                row.mod_revision for row in (part, sess, fence) if row is not None
            )
            result.append(
                P.CommittedMember(
                    self.binding, member, session, fenced, revision, member["term"]
                )
            )
        return result

    def _checked(self, name, sources, **kwargs):
        try:
            scoped = copy.copy(self)
            # A mounted R1 reader owns the current delta/owner/fence/admission
            # conjunction. Replacing it with the legacy member-only checker
            # discards that protocol and its source revision semantics.
            # The original freshly committed Join precedes heartbeat one and
            # therefore has no R1 delta yet. Only that actual local quorum
            # source can use the original Join/member checker. A nonzero
            # heartbeat never falls back after its R1 evidence disappears.
            initial_join = all(s._authority is P._LOCAL_SOURCE and s.fence is None
                and s.session is not None and s.session['heartbeat_seq'] == 0 for s in sources)
            scoped.source_validator = (self.source_validator if self.source_validator is not None
                and not initial_join else SourceChecks(self,sources))
            factory=getattr(self,'source_validator_factory',None)
            if not initial_join and callable(factory) and self.source_validator is not None \
                    and getattr(factory,'__self__',None) is getattr(self.source_validator,'__self__',object()):
                scoped.source_validator=factory(sources)
        except (T.Refuse, DynError) as exc:
            return T.Outcome(exc.status, detail=str(exc))
        # A2 builds, compares, budgets, submits and resolves the same effect.
        scope=getattr(self,'source_scope',None)
        with scope() if callable(scope) else nullcontext():
            result = getattr(super(RelayProjection, scoped), name)(
                sources[0] if name == "import_member" else sources, **kwargs
            )
        self.last_op_count = scoped.last_op_count
        return result

    def import_member(self, source):
        return self._checked("import_member", [source])

    def create_cohort(self, sources, *, replace_lease_id=None):
        return self._checked(
            "create_cohort", list(sources), replace_lease_id=replace_lease_id
        )

    def freshness_batch(self, sources):
        return self._checked("freshness_batch", list(sources))
