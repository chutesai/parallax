"""T-48..T-50 registry CAS and B3.2.3 exact active RelaySet.

Admission/finish verifiers are authority seams: callers must verify certified
identity, allow-list, independent live probes/capacity, or all local obligation
proofs respectively. No missing verifier or evidence authorizes a transition.
S1 has no runtime caller of Registry; T-48 remains an S4 library API.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable

from mesh.control import schema as S
from mesh.control import txn as T
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

# [DECISION] Part A names this index without encoding it. It binds the canonical
# active entry array (unsigned); signed RelaySet sequence is the index sequence.
RELAY_INDEX = S.Schema(
    "relay-set-index",
    (
        S.F("v", S.UINT),
        S.F("term", S.UINT),
        S.F("set_seq", S.UINT),
        S.F("entries_cid", S.CID),
        S.F("entries_digest", S.DIGEST),
        S.F("count", S.UINT),
    ),
)
RELAY_FENCE = S.Schema(
    "relay-fence",
    (
        S.F("v", S.UINT),
        S.F("peer_id", S.PEER_ID),
        S.F("term", S.UINT),
        S.F("leave_id", S.TSTR),
        S.F("reason", S.TSTR),
    ),
)


def genesis_rows(
    plan,
    peer_records,
    trust,
    *,
    initial_relay_set_env,
    allow_expired_peer_records=False,
):
    """C-RC2-12: T-57 rows from the control-signed initial RelaySet (seq 1).

    Per-relay artifacts contain peer_record, relay_cert, operator_cert, node_pubkey
    and peer_id. Voters must be a subset; no T-48 admission runs in S1.
    Expired peer records are permitted only when replaying a committed T-57;
    signatures, live RoleCert chains and structural lifetime bounds still apply.
    """
    from mesh.wire.status import DynError

    initial = S.RELAY_SET.decode(
        envelope.verify(
            "relay-set", initial_relay_set_env, plan.control_service_pubkey
        ).body_bytes
    )
    if any(initial[k] != plan.binding[k] for k in S.binding_of(plan.binding)):
        raise DynError(D.WRONG_RUN)
    if initial["set_seq"] != 1:
        raise DynError(D.CERT_INVALID, "initial RelaySet must have set_seq 1")
    entries = {r["peer_id"]: r for r in initial["entries"]}
    by_peer = {v["peer_id"]: v for v in peer_records}
    if (
        len(by_peer) != len(peer_records)
        or set(by_peer) != set(entries)
        or not set(plan.cluster_genesis["initial_voters"]).issubset(entries)
    ):
        raise DynError(
            D.CERT_INVALID, "initial RelaySet artifacts or voter subset differ"
        )
    records = []
    for peer in cbor.sorted_set(list(by_peer)):
        v = by_peer[peer]

        def validate(b):
            envelope.require_fields(
                b,
                {
                    "v": int,
                    "peer_id": bytes,
                    "node_pubkey": bytes,
                    "seq": int,
                    "expiry_unix_ms": int,
                    "time_unix_ms": int,
                    "roles": list,
                    "role_cert_cids": list,
                    "multiaddrs": list,
                    "protocol_version": int,
                    "package_digest": bytes,
                    "run_ids": list,
                    "region": str,
                    "capacity_class": str,
                    "load_ppm": int,
                },
                optional={"backend_endpoints": list, "join_cert_cid": bytes},
            )

        verified = trust.verify_provisional_identity(
            v["peer_record"],
            v["relay_cert"],
            v["operator_cert"],
            node_pubkey=v["node_pubkey"],
            handshake_peer_id=peer,
            peer_schema_validator=validate,
        )
        b = verified.body
        role = envelope.open_envelope(v["relay_cert"])["_body"]
        op = envelope.open_envelope(v["operator_cert"])["_body"]
        if (
            role["role"] != "relay"
            or role["run_id"] not in ("*", plan.binding["run_id"])
            or "relay" not in b["roles"]
            or plan.binding["run_id"] not in b["run_ids"]
        ):
            raise DynError(D.REFUSED_ROLE)
        cbor.check_set(b["roles"])
        cbor.check_set(b["run_ids"])
        if (
            ids.cid(v["relay_cert"]) != b["role_cert_cids"][b["roles"].index("relay")]
            or not 1 <= b["seq"] <= 1_000_000
            or not 0 <= b["load_ppm"] <= 1_000_000
            or not b["time_unix_ms"]
            <= b["expiry_unix_ms"]
            <= b["time_unix_ms"] + 600_000
        ):
            raise DynError(D.CERT_INVALID, "invalid genesis peer record")
        now = trust.clock()
        if b["time_unix_ms"] > now + trust.max_skew_ms:
            raise DynError(D.NOT_YET_VALID, "genesis peer record is not yet valid")
        if (
            not allow_expired_peer_records
            and now > b["expiry_unix_ms"] + trust.max_skew_ms
        ):
            raise DynError(D.EXPIRED, "genesis peer record expired")
        ro = plan.run_object
        if (
            not ro["protocol_version_min"]
            <= b["protocol_version"]
            <= ro["protocol_version_max"]
            or b["package_digest"]
            not in {p["digest"] for p in ro["packages"] if p["valid_from_token"] == 0}
            or b["capacity_class"] not in ro["allowed_capacity_classes"]
        ):
            raise DynError(D.REFUSED_POLICY)
        record = entries[peer]
        # C-RC2-12/25: the peer signs addresses, the control-signed set
        # signs service tags. Preserve both byte-for-byte; never retag bulk.
        public = record["public_endpoints"]
        public_addresses = [e["multiaddr"] for e in public]
        if (
            record["status"] != "active"
            or record["term"] != 1
            or record["relay_id"] != peer.hex()
            or record["role_cert_cid"] != ids.cid(v["relay_cert"])
            or not {ids.cid(v["relay_cert"]), ids.cid(v["operator_cert"])}.issubset(
                record["certificates"]
            )
            or record["operator_id"] != op["operator_id"]
            or set(public_addresses) != set(b["multiaddrs"])
            or record.get("backend_endpoints", []) != b.get("backend_endpoints", [])
            or record["peer_seq"] != b["seq"]
            or record["package_digest"] != b["package_digest"]
            or record["region"] != b["region"]
            or "probe_receipts_cid" in record
        ):
            raise DynError(
                D.CERT_INVALID, "initial relay entry differs from signed identity"
            )
        records.append(record)
    records = cbor.sorted_iarray(records, ("peer_id",))
    data = cbor.encode(records)
    index = dict(
        v=1,
        term=1,
        set_seq=1,
        entries_cid=ids.cid(data),
        entries_digest=hashlib.sha256(data).digest(),
        count=len(records),
    )
    rows = [
        ("relay/" + r["peer_id"].hex(), S.RELAY_RECORD.encode(r)) for r in records
    ] + [("relay-set/index", RELAY_INDEX.encode(index))]
    if isinstance(plan.run_object.get("relay_tier_policy"), dict):
        op_policy = S.RELAY_OPERATOR_POLICY.encode(
            {
                "v": 1,
                **S.binding_of(plan.binding),
                "operator_ids": sorted({r["operator_id"] for r in records}),
                "third_party_relays": bool(
                    plan.run_object["relay_tier_policy"].get("third_party_relays", False)
                ),
            }
        )
        rows.append(("operator-policy", op_policy))
    return rows


def _rows(store, p, *, revision=0):
    rows, rev = store.range_prefix(p.key("relay/"), revision=revision)
    records = []
    for row in rows:
        value = S.RELAY_RECORD.decode(row.value)
        if row.key != p.key("relay/" + value["peer_id"].hex()):
            raise T.Refuse(D.REFUSED_BINDING, "relay identity differs from path")
        records.append(value)
    return records, rev


def build_relay_set(store, run_id, binding, seed, set_seq, *, revision=0):
    """Sign exactly active rows at one revision; optional revision pins head export."""
    p = S.Partition(run_id, "relays")
    rows, rev = _rows(store, p, revision=revision)
    lineage, _ = store.get(p.key("lineage"), revision=rev)
    if lineage is None or S.LINEAGE_BINDING.decode(lineage.value) != binding:
        raise T.Refuse(D.REFUSED_BINDING)
    body = dict(
        v=1,
        **S.binding_of(binding),
        set_seq=set_seq,
        entries=cbor.sorted_iarray(
            [r for r in rows if r["status"] == "active"], ("peer_id",)
        ),
    )
    return envelope.sign("relay-set", S.RELAY_SET.encode(body), seed)


class Registry:
    def __init__(
        self,
        store,
        run_id,
        binding,
        *,
        leader,
        verify_admission: Callable,
        verify_finish: Callable,
        replay_window=256,
        supported_run_versions=(1,),
        eligibility_updater: Callable | None = None,
    ):
        self.store, self.p, self.binding, self.leader = (
            store,
            S.Partition(run_id, "relays"),
            binding,
            leader,
        )
        T.require_service(leader, self.p, "registry")
        self.verify_admission, self.verify_finish = verify_admission, verify_finish
        self.replay_window = replay_window
        self.supported_run_versions = S.supported_versions(supported_run_versions)
        self.eligibility_updater = eligibility_updater

    def _effect(self, peer, q, payload, change, *, extra_puts=()):
        key = S.rest("relay", peer.hex())
        index = "relay-set/index"
        scope = "relay." + peer.hex()
        replay = S.rest("replay", "index", scope)
        fence = S.rest("fence", "relay", peer.hex())
        elig_key = "relay-eligibility/" + peer.hex()
        elig_cursor_key = "source/relay-eligibility/" + peer.hex()
        read_suffixes = ["policy", key, index, "operator-policy", replay, fence,
                         S.rest("relay-auth", peer), S.rest("relay-sess", peer)]
        if self.eligibility_updater is not None:
            read_suffixes.extend([elig_key, elig_cursor_key])
        read_set = set(read_suffixes)

        def build(r):
            tx = (
                T.Txn(self.p)
                .lineage(self.binding)
                .leader(self.leader, service="registry")
                .policy(r.get("policy"), supported_versions=self.supported_run_versions)
            )
            current = r.decoded(key, S.RELAY_RECORD)
            updated, fence_value = change(
                current,
                cbor.decode(r.get("operator-policy").value)
                if r.get("operator-policy")
                else None,
                r.get(fence),
            )
            S.RELAY_RECORD.validate(updated)
            tx.row(key, r.get(key)).row(index, r.get(index)).row(
                "operator-policy", r.get("operator-policy")
            )
            if updated["status"] == "active" and S.POLICY_COPIES.decode(r.get("policy").value)["v"] == 2:
                from .relay_sessions import RELAY_AUTH, RELAY_SESSION
                ak, sk = S.rest("relay-auth", peer), S.rest("relay-sess", peer)
                auth, sess = r.decoded(ak, RELAY_AUTH), r.decoded(sk, RELAY_SESSION)
                if (auth is None or sess is None
                        or auth["peer_id"] != sess["peer_id"] or auth["peer_id"] != peer
                        or auth["term"] != sess["term"] or auth["term"] != updated["term"]
                        or auth["lease_id"] != sess["lease_id"]
                        or auth["lease_id"] != str(r.get(ak).lease)
                        or r.get(ak).lease != r.get(sk).lease or r.get(ak).lease <= 0):
                    raise T.Refuse(D.REFUSED_AUTH, "current relay auth/session required")
                fence_row = r.get(fence)
                if fence_row is not None and (current is None or current["status"] != "gone"):
                    raise T.Refuse(D.REFUSED_AUTH, "active relay requires fence absence")
                tx.row(ak, r.get(ak)).row(sk, r.get(sk)).row(fence, fence_row)
                tx.lease(ak, r.get(ak).lease).lease(sk, r.get(sk).lease)
                if fence_row is not None:
                    # T-48.U consumes the gone predecessor's fence in the
                    # same CAS that activates its newly authorized term.
                    tx.delete(fence)
                if self.eligibility_updater is not None:
                    for elig_suffix, elig_raw in self.eligibility_updater(
                        r, updated, auth, r.get(ak).lease, extra_puts
                    ):
                        if elig_suffix in read_set:
                            tx.row(elig_suffix, r.get(elig_suffix))
                        tx.put(elig_suffix, elig_raw)
            records, _ = _rows(self.store, self.p, revision=r.revision)
            entries = cbor.sorted_iarray(
                [v for v in records if v["peer_id"] != peer and v["status"] == "active"]
                + ([updated] if updated["status"] == "active" else []),
                ("peer_id",),
            )
            data = cbor.encode(entries)
            old = r.decoded(index, RELAY_INDEX)
            seq = (old["set_seq"] + 1) if old else 1
            ix = dict(
                v=1,
                term=seq,
                set_seq=seq,
                entries_cid=ids.cid(data),
                entries_digest=hashlib.sha256(data).digest(),
                count=len(entries),
            )
            tx.put(key, S.RELAY_RECORD.encode(updated)).put(
                index, RELAY_INDEX.encode(ix)
            )
            for extra_suffix, extra_raw in extra_puts:
                tx.put(extra_suffix, extra_raw)
            if fence_value is not None:
                tx.row(fence, r.get(fence)).put(fence, RELAY_FENCE.encode(fence_value))
            tx.charge_replay(
                scope,
                r.get(replay),
                live_window=self.replay_window,
                source_lineage=self.binding["lineage_id"],
            )
            tx.receipt(q, T.payload_hash(payload), "OK", self.binding)
            return tx

        return T.commit(
            self.store,
            self.p,
            q=q,
            phash=T.payload_hash(payload),
            read_suffixes=read_suffixes,
            build=build,
        )

    def admit(self, record, *, admission_seq, evidence, extra_puts=()):
        record = S.RELAY_RECORD.validate(record)
        peer = record["peer_id"]
        if type(admission_seq) is not int or admission_seq < 1:
            raise ValueError("positive admission sequence required")

        def change(old, policy, fence):
            if "probe_receipts_cid" not in record:
                raise T.Refuse(
                    D.REFUSED_RECEIPT,
                    "T-48 requires probe receipts; only T-57 genesis omits them",
                )
            if old is not None and old["status"] != "gone":
                raise T.Refuse(D.REFUSED_STATE)
            if (
                policy is None
                or record["status"] != "active"
                or self.verify_admission(record, evidence, policy) is not True
            ):
                raise T.Refuse(D.ROLE_DENIED)
            if old and record["peer_seq"] <= old["peer_seq"]:
                raise T.Refuse(D.SEQ_REGRESSION)
            return dict(record, term=old["term"] + 1 if old else 1), None

        return self._effect(
            peer,
            T.q_key("relay", peer, "admit", admission_seq),
            dict(record=record, evidence=evidence, admission_seq=admission_seq),
            change,
            extra_puts=extra_puts,
        )

    def update(self, record, *, evidence):
        record = S.RELAY_RECORD.validate(record)

        def change(old, policy, fence):
            if old is None or old["status"] != "active" or record["status"] != "active":
                raise T.Refuse(D.REFUSED_STATE)
            if record["peer_seq"] <= old["peer_seq"]:
                raise T.Refuse(D.SEQ_REGRESSION)
            mutable = {
                "public_endpoints",
                "backend_endpoints",
                "configured_backend_network_ids",
                "probe_receipts_cid",
                "peer_seq",
                "term",
            }
            if any(
                record.get(k) != old.get(k)
                for k in set(record) | set(old)
                if k not in mutable
            ):
                raise T.Refuse(D.REFUSED_STATE)
            if policy is None or self.verify_admission(record, evidence, policy) is not True:
                raise T.Refuse(D.ROLE_DENIED)
            return dict(record, term=old["term"] + 1), None

        return self._effect(
            record["peer_id"],
            T.q_key("relay", record["peer_id"], "endpoint", record["peer_seq"]),
            dict(record=record, evidence=evidence),
            change,
        )

    def drain(self, peer, *, leave_id):
        S.component(leave_id)

        def change(old, policy, fence):
            if old is None or old["status"] != "active":
                raise T.Refuse(D.REFUSED_STATE)
            new = dict(old, status="draining", term=old["term"] + 1)
            return new, dict(
                v=1, peer_id=peer, term=new["term"], leave_id=leave_id, reason="drain"
            )

        return self._effect(
            peer,
            T.q_key("relay", peer, leave_id, "drain"),
            dict(leave_id=leave_id),
            change,
        )

    def gone(self, peer, *, leave_id, proof, reason="leave"):
        if reason not in ("leave", "death"):
            raise ValueError("gone reason must be leave or death")

        def change(old, policy, fence):
            if old is None or old["status"] != "draining" or fence is None:
                raise T.Refuse(D.REFUSED_STATE)
            f = RELAY_FENCE.decode(fence.value)
            if f["leave_id"] != leave_id or not self.verify_finish(old, proof):
                raise T.Refuse(D.REFUSED_STATE)
            new = dict(old, status="gone", gone_reason=reason, term=old["term"] + 1)
            return new, dict(f, term=new["term"], reason=reason)

        return self._effect(
            peer,
            T.q_key("relay", peer, leave_id, "gone"),
            dict(leave_id=leave_id, proof=proof, reason=reason),
            change,
        )
