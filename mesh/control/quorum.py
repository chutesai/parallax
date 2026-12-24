"""Quorum voter replacement workflow: learner add -> promote -> remove (T-51..T-53, A7-10, B3.3.4).

One workflow at a time, serialized in services/0 under the ``quorum`` election (row
``quorum-active``). Every phase is two transactions: an INTENT row committed before the
etcd member API call, and a RESULT row written from an authoritative member-list READBACK
(A7-10: the API cluster id + member list are membership authority). Every phase compares
the ClusterMembership row it was derived from (R), and a result is accepted only when the
readback shows exactly the expected single-member transition.

Operator authority (T-51/T-53): the workflow starts from an operator-signed
``membership-change`` envelope whose body is the ADD_INTENT QuorumChangeRecord. Its
``operator_decision_digest`` is SHA-256 of the canonical decision map
``{workflow_id, add_peer_id, remove_peer_id, steady_cardinality}`` ([DECISION], C-RC2-5), which
binds the voter that REMOVE may later remove. The signer must hold an operator cert with the
``change-membership`` capability (verified by the injected ``verify_operator``).

Crash recovery: ``resume(workflow_id)`` continues from the durable phase; every phase method
is idempotent (receipts) and re-reads API state before repeating an API call.
"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from functools import wraps
from dataclasses import dataclass
from typing import Callable, Sequence

from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus

from . import schema as S
from . import txn as T
from .client import AmbiguousCommit, EtcdControlStore, Member, Row, StoreError, StoreUnavailable


def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


STEADY_CARDINALITIES = (3, 5)
TRANSITION_PHASES = ("PROMOTED", "REMOVE_INTENT")


def max_policy_bytes(policy: dict, cap: int) -> bytes:
    """A valid PolicyCopy encoding as close to ``cap`` bytes as the schema allows (<= cap), grown by
    revoked-package digests; used to budget transactions that compare a mutable policy row."""
    pol = dict(policy, policy_seq=1 << 62, source_revision=1 << 62, valid_from_tokens=1 << 62, term=1 << 62)
    live = {p["digest"] for p in pol["packages"]}
    base = len(S.POLICY_COPIES.encode(pol))
    n = max(0, (cap - base) // 34 - 4)
    while True:
        extra = [hashlib.sha256(b"pad%d" % i).digest() for i in range(n)]
        cand = dict(pol, packages_revoked=cbor.sorted_set(
            [d for d in set(pol["packages_revoked"]) | set(extra) if d not in live]))
        enc = S.POLICY_COPIES.encode(cand)
        if len(enc) > cap:
            if n == 0:
                return enc          # the policy alone exceeds the cap: budget checks then refuse
            n -= 1
            continue
        nxt = dict(cand, packages_revoked=cbor.sorted_set(cand["packages_revoked"] + [hashlib.sha256(b"pad%d" % n).digest()]))
        if len(S.POLICY_COPIES.encode(nxt)) <= cap:
            n += 1
            continue
        return enc


def check_voter_cardinality(n_voters: int, active_row: Row | None, change_row: Row | None) -> None:
    """B3.3.4: 3 or 5 voters at steady state; 4 or 6 only inside the matching unfinished replacement
    workflow (promoted learner, old voter not yet removed). Raises DynError(REFUSED_QUORUM)."""
    if n_voters in STEADY_CARDINALITIES:
        return
    if n_voters - 1 not in STEADY_CARDINALITIES:
        raise DynError(DynStatus.REFUSED_QUORUM, f"{n_voters} voters is not a permitted cardinality")
    if active_row is None or change_row is None:
        raise DynError(DynStatus.REFUSED_QUORUM, f"{n_voters} voters without an active replacement workflow")
    rec = S.QUORUM_CHANGE.decode(change_row.value)
    if rec["workflow_id"].encode() != active_row.value:
        raise DynError(DynStatus.REFUSED_QUORUM, "transition record is not the active workflow")
    if rec["steady_cardinality"] != n_voters - 1 or rec["phase"] not in TRANSITION_PHASES:
        raise DynError(DynStatus.REFUSED_QUORUM,
                       f"{n_voters} voters but the active workflow is {rec['phase']} at steady "
                       f"{rec['steady_cardinality']}")


def decision_digest(workflow_id: str, add_peer_id: bytes, remove_peer_id: bytes, steady: int) -> bytes:
    return sha256(cbor.encode({"workflow_id": workflow_id, "add_peer_id": add_peer_id,
                               "remove_peer_id": remove_peer_id, "steady_cardinality": steady}))


def quorum_proof(old: Sequence[bytes], new: Sequence[bytes]) -> bytes:
    survivors = sorted(set(new) & set(old), key=cbor.encode)
    return sha256(cbor.encode({"prev_voter_ids": cbor.sorted_set(list(old)), "survivors": survivors}))


@dataclass(frozen=True)
class MemberIdentity:
    """How an etcd member maps to a relay identity (B3.3 VoterList member map)."""

    peer_id: bytes
    operator_id: str
    role_cert_cid: bytes
    peer_urls: tuple[str, ...]
    endpoints: tuple[dict, ...]
    client_urls: tuple[str, ...] = ()


OperatorVerifier = Callable[[bytes], dict]   # Signed<membership-change> -> verified body (cap change-membership)


def map_members(identities: dict, members: list[Member]) -> dict[bytes, Member]:
    """Exact bijection etcd member <-> certified peer id; ambiguity or duplicates refuse."""
    out: dict[bytes, Member] = {}
    ids_seen = set()
    for m in members:
        hits = [pid for pid, ident in identities.items() if set(m.peer_urls) & set(ident.peer_urls)]
        if len(hits) != 1:
            raise DynError(DynStatus.REFUSED_STATE, f"etcd member {m.id:x} maps to {len(hits)} certified identities")
        if hits[0] in out or m.id in ids_seen:
            raise DynError(DynStatus.REFUSED_STATE, "etcd members and certified identities are not a bijection")
        out[hits[0]] = m
        ids_seen.add(m.id)
    return out


WORKFLOW_LATER_RECEIPTS = 5   # LEARNER_ADDED, PROMOTE_INTENT, PROMOTED, REMOVE_INTENT, DONE
# Upper bound on the operations of ANY workflow phase transaction (create/update branches, extra/update rows,
# receipt, replay charge, E/L/Q). A workflow never starts under a sealed cap below it (A0-11), so it can always
# finish; tests assert every real phase stays within it.
WORKFLOW_MAX_PHASE_OPS = 30
API_RESULTS = ("applied", "already-applied", "ambiguous")   # the only recorded api_result values
LONGEST_API_RESULT = max(API_RESULTS, key=len)              # preflight budgets the largest encoding
MAX_PHASE_OPS_SEEN = 0
PHASE_BYTES_SEEN: dict[str, int] = {}     # phase -> largest committed request (test instrumentation)

# One member-API executor per process (C-RC2-10): fence and dispatch happen under it, back to back.
_MEMBER_API_LOCK = threading.Lock()


def _bounded_phase(method):
    """N-31/N-37: all transport, including fence/preflight/result CAS, shares the phase budget."""
    @wraps(method)
    def run(self, *args, **kwargs):
        # Callers recovering the same workflow phase can retain its original
        # absolute deadline through this boundary and the member proxy.
        original = kwargs.pop('deadline', None)
        deadline = time.monotonic() + self.member_api_deadline_ms / 1000
        if original is not None:
            deadline = min(deadline, original)
        with self.store.request_deadline(deadline):
            try:
                return method(self, *args, _deadline=deadline, **kwargs)
            except (StoreUnavailable, StoreError) as exc:
                return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
            except T.Refuse as exc:
                return T.Outcome(exc.status, detail=exc.detail)
            except DynError as exc:
                return T.Outcome(exc.status, detail=str(exc))
    return run


class QuorumWorkflow:
    def __init__(self, store: EtcdControlStore, run_id: str, binding: dict, *, cluster_id: str,
                 identities: dict[bytes, MemberIdentity], verify_operator: OperatorVerifier,
                 role_cert_live: Callable[[bytes, bytes], bool], live_window: int = 256,
                 member_api_deadline_ms: int = 60_000, rpc_query_deadline_ms: int = 5_000,
                 rpc_submit_deadline_ms: int = 5_000, max_skew_ms: int = 5_000,
                 store_retry_min_ms: int = 250, store_retry_max_ms: int = 10_000,
                 supported_policy_versions=(1,)):
        if any(type(n) is not int or n <= 0 for n in
               (member_api_deadline_ms, rpc_query_deadline_ms, rpc_submit_deadline_ms, max_skew_ms,
                store_retry_min_ms, store_retry_max_ms)):
            raise ValueError("positive sealed member API/query deadlines and store retry bounds required")
        if store_retry_min_ms > store_retry_max_ms:
            raise ValueError("sealed store retry min exceeds max")
        self.store = store
        if not supported_policy_versions or not set(supported_policy_versions) <= {1, 2}:
            raise ValueError('unsupported quorum policy versions')
        self.policy_versions = tuple(supported_policy_versions)
        self.p = S.Partition(run_id, "services")
        self.binding = S.LINEAGE_BINDING.validate(dict(binding, v=1))
        self.cluster_id = cluster_id
        self.identities = dict(identities)       # peer_id -> identity (from RelaySet / role certs)
        self.verify_operator = verify_operator
        self.live_window = live_window
        self.member_api_deadline_ms = member_api_deadline_ms   # B3.4.5 limits.member_api_deadline_ms
        self.rpc_query_deadline_ms = rpc_query_deadline_ms
        self.rpc_submit_deadline_ms = rpc_submit_deadline_ms
        self.max_skew_ms = max_skew_ms
        self.store_retry_min_ms = store_retry_min_ms
        self.store_retry_max_ms = store_retry_max_ms
        self.role_cert_live = role_cert_live
        self._pending_catchup: dict[str, dict] = {}    # workflow -> {env, lease} of an unresolved PROMOTE_INTENT
        # One serialized executor per process for member-API mutations (A7-10). An external API call
        # cannot be made conditional; see C-RC2-10 for the residual window and its reconciliation.
   # (role_cert_cid, peer_id) -> live, unrevoked relay RoleCert (package B)

    # -- observation -------------------------------------------------------------------
    def _peer_of(self, m: Member) -> bytes | None:
        hits = [pid for pid, ident in self.identities.items() if set(m.peer_urls) & set(ident.peer_urls)]
        return hits[0] if len(hits) == 1 else None

    # The verified run object when it seals relay_tier_policy.store_recovery (set by from_run_object), else
    # None: with it the one sealed non-voting standby member is set aside before the bijection (refused if it
    # votes); see mesh/control/store_recovery.py. A membership CHANGE is not made easier by it: a workflow
    # still compares the whole member list with the committed membership.
    store_recovery = None

    def map_members(self, members: list[Member]) -> dict[bytes, Member]:
        if self.store_recovery is not None:
            from . import store_recovery as _SR
            members = _SR.without_sealed_standby(self.store_recovery, members)
        return map_members(self.identities, members)

    @classmethod
    def from_run_object(cls, store, run_object, *, supported_run_versions=(1,), **kwargs):
        """Construct with N-24/N-30/N-31/N-37 and C-RC2-47 from the verified seal."""
        ro = S.RUN_OBJECTS.validate(run_object)
        if ro['v'] not in supported_run_versions:
            raise DynError(DynStatus.REFUSED_POLICY, 'unsupported quorum RunObject version')
        from .member_proxy import MemberAPIProxy
        if not isinstance(store, MemberAPIProxy):
            # Legacy single-cluster composition still uses the same token
            # boundary; a raw store cannot bypass the per-target executor.
            store.revision()
            store = MemberAPIProxy(store, store, S.Partition(ro['run_id'], 'services'),
                S.lineage_binding(**S.binding_of(ro)), run_object=ro,
                supported_run_versions=(ro['v'],), identities=kwargs['identities'],
                role_cert_live=kwargs['role_cert_live'])
        from . import store_recovery as _SR
        if _SR.policy(ro) is not None:
            kwargs = dict(kwargs)
            sealed_store_recovery = ro
        else:
            sealed_store_recovery = None
        return cls._with_store_recovery(sealed_store_recovery, store, ro["run_id"], S.lineage_binding(*[ro[k] for k in
                   ("run_genesis_id", "run_id", "lineage_id")]),
                   live_window=ro["limits"]["replay_window_keys"],
                   member_api_deadline_ms=ro["limits"]["member_api_deadline_ms"],
                   rpc_query_deadline_ms=ro["limits"]["rpc_query_deadline_ms"],
                   rpc_submit_deadline_ms=ro["limits"]["rpc_submit_deadline_ms"],
                   store_retry_min_ms=ro["limits"]["store_retry_min_ms"],
                   store_retry_max_ms=ro["limits"]["store_retry_max_ms"],
                   max_skew_ms=ro["timing"]["max_skew"], supported_policy_versions=(ro['v'],), **kwargs)

    @classmethod
    def _with_store_recovery(cls, sealed_run_object, *args, **kwargs):
        obj = cls(*args, **kwargs)
        obj.store_recovery = sealed_run_object
        return obj

    @classmethod
    def from_router(cls, router, target_cluster_id, **kwargs):
        """One services/0 fleet authority, with physical calls through the proxy."""
        proxy = router.member_proxy(target_cluster_id, identities=kwargs['identities'],
                                    role_cert_live=kwargs['role_cert_live'])
        return cls.from_run_object(proxy, router.ro, supported_run_versions=(router.ro['v'],), **kwargs)

    def readback(self, *, deadline: float | None = None) -> tuple[list[bytes], list[bytes], list[Member], str]:
        """Retry transient elections within one sealed query/remaining-phase budget.

        A0-19 / T-51..53: unavailable authority is RETRY_UNAVAILABLE; it
        cannot resolve an external effect or authorize a RESULT transaction.
        """
        query_deadline = time.monotonic() + self.rpc_query_deadline_ms / 1000
        if deadline is not None:
            query_deadline = min(query_deadline, deadline)
        last = None
        retry_ms = self.store_retry_min_ms
        while time.monotonic() < query_deadline:
            try:
                members = self.store.member_list(linearizable=True, deadline=query_deadline)
                break
            except StoreUnavailable as exc:
                last = exc
                remaining = query_deadline - time.monotonic()
                if remaining > 0:
                    # N-30 jitter, floored at the sealed minimum; the deadline caps the final sleep.
                    time.sleep(min(max(self.store_retry_min_ms, random.uniform(0, retry_ms)) / 1000,
                                   remaining))
                    retry_ms = min(self.store_retry_max_ms, retry_ms * 2)
        else:
            raise DynError(DynStatus.RETRY_UNAVAILABLE,
                           f"authoritative member readback deadline exhausted: {last}") from last
        mapping = self.map_members(members)
        voters = [p for p, m in mapping.items() if not m.is_learner]
        learners = [p for p, m in mapping.items() if m.is_learner]
        return (sorted(voters, key=cbor.encode), sorted(learners, key=cbor.encode), members,
                format(self.store.cluster_id or 0, "x"))

    def membership_value(self, term: int, revision: int, voters: list[bytes], learners: list[bytes],
                         etcd_cluster_id: str) -> dict:
        m = {"v": 1, "term": term, "cluster_id": self.cluster_id, "etcd_cluster_id": etcd_cluster_id,
             "membership_revision": revision, "voter_ids": cbor.sorted_set(list(voters)),
             "learner_ids": cbor.sorted_set(list(learners))}
        m["member_list_digest"] = S.membership_digest(m)
        return S.CLUSTER_MEMBERSHIP.validate(m)

    def _membership(self) -> tuple[dict, Row]:
        row, _ = self.store.get(self.p.key("cluster/membership"))
        if row is None:
            raise DynError(DynStatus.REFUSED_STATE, "cluster/membership not initialized")
        return S.CLUSTER_MEMBERSHIP.decode(row.value), row

    def init_membership(self, guard: T.ElectionGuard) -> T.Outcome:
        """Record the observed genesis member list (membership_revision 1). Receipt first (A0-15)."""
        q = T.q_key("membership-init", self.cluster_id)
        phash = T.payload_hash({"init": self.cluster_id, **S.binding_of(self.binding)})   # immutable request
        prior, rev = T.get_receipt(self.store, self.p, q)
        if prior is not None:
            return T._receipt_outcome(prior, phash, rev)
        voters, learners, _, ecid = self.readback()
        if len(voters) not in STEADY_CARDINALITIES:
            return T.Outcome(DynStatus.REFUSED_QUORUM, detail="genesis membership must have 3 or 5 voters (B3.3.4)")
        m = self.membership_value(1, 1, voters, learners, ecid)

        def build(r: T.Reads) -> T.Txn:
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            tx.leader(guard, service="quorum")
            tx.policy(r.get("policy"), supported_versions=self.policy_versions)
            tx.absent("cluster/membership")
            tx.put("cluster/membership", S.CLUSTER_MEMBERSHIP.encode(m))
            for pid in m["voter_ids"] + m["learner_ids"]:      # B3.3: revision that added each member
                tx.absent(f"cluster/member-added/{pid.hex()}")
                tx.put(f"cluster/member-added/{pid.hex()}", cbor.encode(1))
            tx.charge_replay("quorum", r.get("replay/index/quorum"), live_window=self.live_window,
                             source_lineage=self.binding["lineage_id"])
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        return T.commit(self.store, self.p, q=q, phash=phash,
                        read_suffixes=["cluster/membership", "policy", "replay/index/quorum"], build=build)

    def sync_cert_renewal_revision(self, guard: T.ElectionGuard, cert_snapshot: dict[str, int]) -> T.Outcome:
        """Advance ``services/0/cluster/membership["membership_revision"]`` atomically when
        committed ``relays/0/control-member-cert/*`` renewals change any voter's role certificate,
        keeping ``VoterList["membership_revision"]`` strictly monotone and synchronized with
        ``cluster/membership`` across all head acceptors."""
        norm = {str(k): int(v) for k, v in sorted(cert_snapshot.items()) if int(v) > 0}
        if not norm:
            return T.Outcome(DynStatus.OK, 0)
        snap_bytes = cbor.encode(norm)
        digest = hashlib.sha256(snap_bytes).digest()
        snap_key = "cluster/cert-renewal-snapshot"
        existing, _ = self.store.get(self.p.key(snap_key))
        if existing is not None and existing.value == snap_bytes:
            return T.Outcome(DynStatus.OK, int(existing.mod_revision))
        q = T.q_key("membership-cert-renew", digest.hex()[:32])
        phash = T.payload_hash({"cert_snapshot_digest": digest, **S.binding_of(self.binding)})
        prior, rev = T.get_receipt(self.store, self.p, q)
        if prior is not None:
            return T._receipt_outcome(prior, phash, rev)

        def build(r: T.Reads) -> T.Txn:
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            tx.leader(guard, service="quorum")
            tx.policy(r.get("policy"), supported_versions=self.policy_versions)
            cur_row = r.get("cluster/membership")
            if cur_row is None:
                raise T.Refuse(DynStatus.REFUSED_STATE, "cluster/membership not initialized")
            cur = S.CLUSTER_MEMBERSHIP.decode(cur_row.value)
            prev_snap = r.get(snap_key)
            if prev_snap is not None and prev_snap.value == snap_bytes:
                raise T.Refuse(DynStatus.OK, "already synchronized")
            nxt = self.membership_value(
                int(cur["term"]),
                int(cur["membership_revision"]) + 1,
                list(cur["voter_ids"]),
                list(cur["learner_ids"]),
                str(cur["etcd_cluster_id"]),
            )
            tx.row("cluster/membership", cur_row).row(snap_key, prev_snap)
            tx.put("cluster/membership", S.CLUSTER_MEMBERSHIP.encode(nxt))
            tx.put(snap_key, snap_bytes)
            tx.charge_replay("quorum", r.get("replay/index/quorum"), live_window=self.live_window,
                             source_lineage=self.binding["lineage_id"])
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        return T.commit(self.store, self.p, q=q, phash=phash,
                        read_suffixes=["cluster/membership", snap_key, "policy", "replay/index/quorum"],
                        build=build)

    # -- records -----------------------------------------------------------------------
    def _record(self, *, workflow_id: str, phase: str, steady: int, target: bytes, role: str, old: list[bytes],
                new: list[bytes], endpoints: Sequence[dict], api_intent: str, member_list_digest: bytes,
                membership_revision: int, decision: bytes, term: int, api_result: str | None = None,
                catchup_cid: bytes | None = None) -> dict:
        rec = {"v": 1, **S.binding_of(self.binding), "cluster_id": self.cluster_id,
               "etcd_cluster_id": format(self.store.cluster_id or 0, "x"), "workflow_id": workflow_id,
               "operator_decision_digest": decision, "phase": phase, "steady_cardinality": steady,
               "target_peer_id": target, "role": role, "old_member_ids": cbor.sorted_set(list(old)),
               "new_member_ids": cbor.sorted_set(list(new)), "prev_voter_ids": cbor.sorted_set(list(old)),
               "endpoints": list(endpoints), "api_intent": api_intent, "member_list_digest": member_list_digest,
               "quorum_proof": quorum_proof(old, new), "membership_revision": membership_revision, "term": term}
        if api_result is not None:
            rec["api_result"] = api_result
        if catchup_cid is not None:
            rec["catchup_receipt"] = catchup_cid
        rec["decision_digest"] = sha256(cbor.encode(rec))
        return S.QUORUM_CHANGE.validate(rec)

    def _preflight(self, guard: T.ElectionGuard, workflow_id: str, rec: dict, *, expect_phase: str,
                   membership_row: Row, new_membership: dict | None = None,
                   extra_puts: Sequence[tuple[str, bytes]] = (),
                   update_rows: Sequence[tuple[str, bytes]] = ()) -> "T.Outcome | None":
        """Build the concrete RESULT transaction against current rows and check its op/value/request
        budget BEFORE any member-API mutation (A0-11/A0-18): a mutation is never stranded by a limit."""
        captured: dict = {}
        self._commit_phase(guard, workflow_id, rec, expect_phase=expect_phase, membership_row=membership_row,
                           new_membership=new_membership, extra_puts=extra_puts, update_rows=update_rows,
                           dry_run=captured)
        tx = captured.get("tx")
        if tx is None:
            return T.Outcome(DynStatus.REFUSED_STATE, detail=captured.get("refusal", "result phase not buildable"))
        try:
            tx.check_budget()
        except T.LimitExceeded as e:
            return T.Outcome(DynStatus.REFUSED_LIMIT, detail=f"result phase would exceed limits: {e}")
        return None

    def _commit_phase(self, guard: T.ElectionGuard, workflow_id: str, rec: dict, *, expect_phase: str | None,
                      membership_row: Row, new_membership: dict | None = None,
                      extra_puts: Sequence[tuple[str, bytes]] = (),
                      update_rows: Sequence[tuple[str, bytes]] = (), phash: bytes | None = None,
                      dry_run: dict | None = None, synthetic: "T.Reads | None" = None) -> T.Outcome:
        key = f"quorum-change/{workflow_id}"
        q = T.q_key("quorum", workflow_id, rec["phase"])
        # Semantic request only: dispatch diagnostics (api_result) never change the payload hash.
        # Every semantic input of the phase is bound (A0-14): effect binding, membership transition, the
        # catch-up receipt and every row the phase creates/updates (by CID). Dispatch diagnostics
        # (api_result) are not semantic and stay outside the hash.
        sem = {"workflow_id": workflow_id, "phase": rec["phase"], "target": rec["target_peer_id"],
               "prior": S.CLUSTER_MEMBERSHIP.decode(membership_row.value)["member_list_digest"],
               "next": new_membership["member_list_digest"] if new_membership else b"",
               "catchup": rec.get("catchup_receipt", b""), **S.binding_of(self.binding),
               "rows": [[k, ids.cid(v)] for k, v in sorted([*extra_puts, *update_rows])]}
        phash = phash or T.payload_hash(sem)

        def build(r: T.Reads) -> T.Txn:
            cur = r.decoded(key, S.QUORUM_CHANGE)
            active = r.get("quorum-active")
            if expect_phase is None:
                if cur is not None:
                    raise T.Refuse(DynStatus.REFUSED_STATE, "workflow id already used")
                if active is not None:
                    raise T.Refuse(DynStatus.REFUSED_STATE, "another quorum workflow is in flight (A7-10)")
            else:
                if cur is None or cur["phase"] != expect_phase:
                    raise T.Refuse(DynStatus.REFUSED_STATE, f"workflow is not at {expect_phase}")
                if active is None or active.value != workflow_id.encode():
                    raise T.Refuse(DynStatus.REFUSED_STATE, "workflow is not the active one")
            if r.get("cluster/membership") != membership_row:
                raise T.Refuse(DynStatus.REFUSED_PREDECESSOR, "cluster membership moved; resume the workflow")
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            tx.leader(guard, service="quorum")
            tx.policy(r.get("policy"), supported_versions=self.policy_versions)
            tx.row(key, r.get(key))
            tx.put(key, S.QUORUM_CHANGE.encode(rec))
            tx.row("quorum-active", active)
            if rec["phase"] == "DONE":
                tx.delete("quorum-active")
            elif expect_phase is None:
                tx.put("quorum-active", workflow_id.encode())
            tx.row("cluster/membership", membership_row)
            if new_membership is not None:
                tx.put("cluster/membership", S.CLUSTER_MEMBERSHIP.encode(new_membership))
            for k, v in extra_puts:
                tx.absent(k)
                tx.put(k, v)
            for k, v in update_rows:              # create-or-update under C-09 (Z on first creation)
                tx.row(k, r.get(k))
                tx.put(k, v)
            # A0-18: the start reserves the workflow's 5 later receipts; later phases consume them, so no
            # member-API mutation can be stranded behind a full replay window.
            if expect_phase is None:
                tx.charge_replay("quorum", r.get("replay/index/quorum"), live_window=self.live_window,
                                 source_lineage=self.binding["lineage_id"], reserve=WORKFLOW_LATER_RECEIPTS)
            else:
                tx.charge_replay("quorum", r.get("replay/index/quorum"), live_window=self.live_window,
                                 source_lineage=self.binding["lineage_id"], reserved=True)
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        reads = [key, "quorum-active", "cluster/membership", "policy", "replay/index/quorum",
                 *[k for k, _ in extra_puts], *[k for k, _ in update_rows]]
        if dry_run is not None:
            r = synthetic if synthetic is not None else T.read(self.store, self.p, [*reads, "route"])
            try:
                dry_run["tx"] = T.apply_enablement(build(r), r)
            except T.Refuse as ref:
                dry_run["refusal"] = ref.detail
            except T.LimitExceeded as e:
                dry_run["refusal"] = f"limit: {e}"
            return T.Outcome(DynStatus.PENDING, detail="dry run")
        def build_measured(r):
            tx = build(r)
            global MAX_PHASE_OPS_SEEN
            MAX_PHASE_OPS_SEEN = max(MAX_PHASE_OPS_SEEN, tx.op_count)
            PHASE_BYTES_SEEN[rec["phase"]] = max(PHASE_BYTES_SEEN.get(rec["phase"], 0), tx.request_bytes())
            if tx.op_count > WORKFLOW_MAX_PHASE_OPS:
                raise T.Refuse(DynStatus.REFUSED_LIMIT, "phase exceeds WORKFLOW_MAX_PHASE_OPS")
            return tx
        return T.commit(self.store, self.p, q=q, phash=phash, read_suffixes=reads,
                        build=build_measured, classify=lambda r: DynStatus.RETRY_NOT_LEADER)

    def _fence(self, guard: T.ElectionGuard, workflow_id: str, phase: str, membership_row: Row,
               *, deadline: float | None = None) -> T.Outcome | float:
        """Linearizable pre-dispatch fence for an etcd member API call (no writes).

        An external API call cannot be made conditional, so immediately before it we prove, in one
        read-only conjunction, that this process is still the quorum leader (E), the lineage/policy
        hold (L, Q), the workflow is the active one at ``phase``, and the membership row is the one the
        phase was derived from. C-RC2-47(a) bounds the individual call by the
        remaining phase budget and lease minus sealed skew. Returns its absolute
        deadline, or an Outcome on refusal. Fence time consumes that same budget.
        """
        try:
            observed_at = time.monotonic()  # include the TTL query's transport time
            ttl = self.store.lease_ttl(guard.lease_id)
        except (StoreUnavailable, StoreError):
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail="cannot read leader lease")
        # etcd reports whole TTL seconds. Reserve one tick before handing the
        # deadline to the proxy, whose independent TTL sample can cross that
        # tick even while this lease remains live. Keep its final fence intact.
        call_deadline = min(deadline if deadline is not None else observed_at + self.member_api_deadline_ms / 1000,
                            observed_at + ttl - self.max_skew_ms / 1000 - 1)
        if call_deadline - time.monotonic() < self.rpc_submit_deadline_ms / 1000:
            return T.Outcome(DynStatus.RETRY_NOT_LEADER, detail="leader lease too short for a member API call")
        rows = T.read(self.store, self.p, ["policy", "route", "quorum-active", f"quorum-change/{workflow_id}"])
        rec = rows.decoded(f"quorum-change/{workflow_id}", S.QUORUM_CHANGE)
        if rec is None or rec["phase"] != phase:
            return T.Outcome(DynStatus.REFUSED_STATE, detail=f"workflow not at {phase}")
        tx = T.Txn(self.p)
        tx.lineage(self.binding)
        tx.leader(guard, service="quorum")
        tx.policy(rows.get("policy"), supported_versions=self.policy_versions)
        tx.row("quorum-active", rows.get("quorum-active"))
        tx.row(f"quorum-change/{workflow_id}", rows.get(f"quorum-change/{workflow_id}"))
        tx.row("cluster/membership", membership_row)
        if rows.get("quorum-active") is None or rows.get("quorum-active").value != workflow_id.encode():
            return T.Outcome(DynStatus.REFUSED_STATE, detail="workflow is not active")
        try:
            T.apply_enablement(tx, rows)              # A0-09: a disabled partition dispatches nothing
        except T.Refuse as ref:
            return T.Outcome(ref.status, rows.revision, detail=ref.detail)
        ok, _, _ = T.submit_raw(self.store, tx)
        if ok is not True:
            return T.Outcome(DynStatus.RETRY_NOT_LEADER, detail="pre-dispatch fence failed")
        return call_deadline

    def _dispatch(self, guard: T.ElectionGuard, workflow_id: str, phase: str, mrow: Row, cur: dict, kind: str,
                  target: bytes, call: Callable[[float, list], object],
                  precheck: Callable[[], "T.Outcome | None"] | None = None,
                  *, deadline: float | None = None) -> "str | T.Outcome":
        """Serialize under the process-wide executor with ONE monotonic deadline: authoritative readback
        must equal the pinned committed membership (or already show exactly the expected transition),
        then precheck, fence and dispatch back to back. Returns the api_result or a refusal Outcome."""
        from .member_proxy import MemberAPIProxy
        if not isinstance(self.store, MemberAPIProxy):
            return T.Outcome(DynStatus.REFUSED_AUTH,
                detail='member mutation requires from_router/from_run_object proxy composition')
        import time as _time
        deadline = min(deadline if deadline is not None else float("inf"),
                       _time.monotonic() + self.member_api_deadline_ms / 1000.0)
        if not _MEMBER_API_LOCK.acquire(timeout=max(0, deadline - _time.monotonic())):
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail="member-API executor deadline")
        try:
            try:
                _, _, members, ecid = self.readback(deadline=deadline)
            except (StoreUnavailable, StoreError) as exc:
                return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
            except DynError as exc:
                return T.Outcome(exc.status, detail=str(exc))
            if ecid != cur["etcd_cluster_id"]:
                return T.Outcome(DynStatus.REFUSED_BINDING, detail="member-list cluster differs")
            try:
                mapping = self.map_members(members)
            except DynError as e:
                return T.Outcome(e.status, detail=str(e))
            voters = [p for p, m in mapping.items() if not m.is_learner]
            learners = [p for p, m in mapping.items() if m.is_learner]
            obs = {"voter_ids": voters, "learner_ids": learners}
            if self._transition_ok(cur, obs, kind, target):
                return "already-applied"
            if sorted(voters) != sorted(cur["voter_ids"]) or sorted(learners) != sorted(cur["learner_ids"]) \
                    or len(members) != len(cur["voter_ids"]) + len(cur["learner_ids"]):
                return T.Outcome(DynStatus.REFUSED_STATE,
                                 detail="API membership diverges from the committed membership; not dispatching")
            if precheck is not None:
                bad = precheck()
                if bad is not None:
                    return bad
            call_deadline = self._fence(guard, workflow_id, phase, mrow, deadline=deadline)
            if isinstance(call_deadline, T.Outcome):
                return call_deadline
            if call_deadline - _time.monotonic() < self.rpc_submit_deadline_ms / 1000:
                return T.Outcome(DynStatus.RETRY_NOT_LEADER, detail="per-call budget below rpc_submit_deadline_ms")
            try:
                with self.store.request_deadline(call_deadline):
                    token = self.store.capture(guard, workflow_id)
                    with self.store.carry(token):
                        call(call_deadline, members)
                return "applied"
            except (AmbiguousCommit, StoreUnavailable):
                return "ambiguous"     # bounded canonical result (resolved by the readback); diagnostics are logged
            except StoreError as exc:
                return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=f"member API refused: {exc}")
        finally:
            _MEMBER_API_LOCK.release()

    def _expected(self, cur: dict, kind: str, target: bytes) -> dict:
        v, l = set(cur["voter_ids"]), set(cur["learner_ids"])
        if kind == "add":
            l = l | {target}
        elif kind == "promote":
            v, l = v | {target}, l - {target}
        else:
            v = v - {target}
        return self.membership_value(cur["term"] + 1, cur["membership_revision"] + 1, list(v), list(l),
                                     cur["etcd_cluster_id"])

    def _lease_dead(self, lease_id: int) -> bool:
        """A lease that no longer exists can never satisfy the E(quorum) compare of a request bound to it."""
        try:
            # etcd reports -1 for a lease that does not exist (expired or revoked); 0 can be a live lease
            # whose remaining time truncated to zero seconds, so it is NOT proof.
            return self.store.lease_ttl(lease_id) == -1
        except (StoreUnavailable, StoreError):
            return False

    def _phase_receipt(self, workflow_id: str, phase: str) -> T.Outcome:
        """Original result of an already committed phase (A0-15)."""
        row, rev = T.get_receipt(self.store, self.p, T.q_key("quorum", workflow_id, phase))
        if row is None:
            # never infer success from advanced state (A0-15): only the committed receipt answers
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, rev, detail=f"receipt of phase {phase} not found")
        rec = S.OPERATION_RECEIPT.decode(row.value)
        return T.Outcome(DynStatus.IDEMPOTENT_REPLAY, row.mod_revision, rec["result"], rec)

    def _verify_catchup(self, workflow_id: str, target: bytes, catchup_env: bytes, learner_pubkey: bytes | None,
                        cur: dict, lead_idx: int | None, *, deadline=None) -> T.Outcome | None:
        """Every C-RC2-6 binding, re-run on entry AND on recovery, immediately before promotion."""
        ident = self.identities[target]
        pub = learner_pubkey if learner_pubkey is not None else ids.pubkey_from_peer_id(target)
        if ids.peer_id(pub) != target:
            return T.Outcome(DynStatus.REFUSED_SIGNATURE, detail="catch-up signer is not the learner")
        ver = envelope.verify("membership-catchup", catchup_env, pub)
        cu = S.MEMBERSHIP_CATCHUP.validate(ver.body)
        member = next((m for m in self.readback(deadline=deadline)[2] if self._peer_of(m) == target), None)
        if member is None:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="target is not in the readback")
        if any(cu[k] != self.binding[k] for k in ("run_genesis_id", "run_id", "lineage_id")) \
                or cu["cluster_id"] != self.cluster_id or cu["etcd_cluster_id"] != cur["etcd_cluster_id"] \
                or cu["workflow_id"] != workflow_id or cu["peer_id"] != target \
                or cu["etcd_member_id"] != format(member.id, "x") or cu["role_cert_cid"] != ident.role_cert_cid:
            return T.Outcome(DynStatus.REFUSED_RECEIPT, detail="catch-up receipt does not bind this learner/workflow")
        if cu["membership_revision"] != cur["membership_revision"]:
            return T.Outcome(DynStatus.REFUSED_RECEIPT, detail="catch-up receipt for another membership revision")
        if self.role_cert_live(cu["role_cert_cid"], target) is not True:
            return T.Outcome(DynStatus.REFUSED_ROLE, detail="learner RoleCert is not live")
        if lead_idx is not None and cu["applied_index"] < lead_idx:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="learner not caught up")
        return None

    def _state(self, workflow_id: str) -> tuple[dict | None, dict | None]:
        rows, _ = self.store.get_many([self.p.key(f"quorum-change/{workflow_id}"),
                                       self.p.key(f"quorum-intent/{workflow_id}")])
        rec = rows[self.p.key(f"quorum-change/{workflow_id}")]
        intent = rows[self.p.key(f"quorum-intent/{workflow_id}")]
        return (S.QUORUM_CHANGE.decode(rec.value) if rec else None,
                cbor.decode(intent.value) if intent else None)

    def _transition_ok(self, cur: dict, obs: dict, kind: str, target: bytes) -> bool:
        """The readback differs from the committed membership by exactly the expected change."""
        v0, l0 = set(cur["voter_ids"]), set(cur["learner_ids"])
        v1, l1 = set(obs["voter_ids"]), set(obs["learner_ids"])
        if kind == "add":
            return v1 == v0 and l1 == l0 | {target} and target not in l0
        if kind == "promote":
            return v1 == v0 | {target} and l1 == l0 - {target} and target in l0
        if kind == "remove":
            return v1 == v0 - {target} and l1 == l0 and target in v0 and 2 * len(v1) > len(v0)
        return False

    def _observe(self, cur: dict, kind: str, target: bytes, *, deadline=None) -> dict | T.Outcome:
        try:
            voters, learners, _, ecid = self.readback(deadline=deadline)
            obs = self.membership_value(cur["term"] + 1, cur["membership_revision"] + 1, voters, learners, ecid)
        except (StoreUnavailable, StoreError) as exc:
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=f"post-dispatch readback unavailable: {exc}")
        except DynError as exc:
            if exc.status == DynStatus.RETRY_UNAVAILABLE:
                return T.Outcome(exc.status, detail=f"post-dispatch readback unavailable: {exc}")
            return T.Outcome(DynStatus.UNKNOWN_COMMIT, detail=f"post-dispatch readback unavailable: {exc}")
        if ecid != cur["etcd_cluster_id"]:
            return T.Outcome(DynStatus.UNKNOWN_COMMIT, detail="post-dispatch cluster differs")
        if self._transition_ok(cur, obs, kind, target):
            return obs
        return T.Outcome(DynStatus.UNKNOWN_COMMIT, detail="exact member transition not visible")

    # -- T-51 ----------------------------------------------------------------------------
    def start(self, guard: T.ElectionGuard, *, intent_env: bytes, add_peer_id: bytes, remove_peer_id: bytes) -> T.Outcome:
        """Verify the operator-signed ADD_INTENT and commit it with the bound decision (T-51.C)."""
        # Receipt first (A0-15..17): the workflow id comes from the (not yet authenticated) envelope body;
        # a committed identical start returns its original result even if the operator's authority has
        # since expired or been revoked. Authority is checked only before a NEW effect.
        try:
            wf = S.QUORUM_CHANGE.decode(envelope.open_envelope(intent_env)["body"])["workflow_id"]
        except DynError as e:
            return T.Outcome(e.status, detail=f"operator intent: {e}")
        q = T.q_key("quorum", wf, "ADD_INTENT")
        try:
            prior, rev = T.get_receipt(self.store, self.p, q)
        except StoreUnavailable as exc:
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
        if prior is not None:
            return T._receipt_outcome(prior, self._start_hash(intent_env, add_peer_id, remove_peer_id), rev)
        body = self.verify_operator(intent_env)
        rec = S.QUORUM_CHANGE.validate(body)
        if rec["workflow_id"] != wf:
            return T.Outcome(DynStatus.REFUSED_DIGEST, detail="verified intent names another workflow")
        steady = rec["steady_cardinality"]
        if rec["phase"] != "ADD_INTENT" or rec["target_peer_id"] != add_peer_id or rec["cluster_id"] != self.cluster_id:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="operator intent is not an ADD_INTENT for this target")
        if any(rec[k] != self.binding[k] for k in ("run_genesis_id", "run_id", "lineage_id")):
            return T.Outcome(DynStatus.REFUSED_BINDING, detail="operator intent for another run/lineage")
        if rec["operator_decision_digest"] != decision_digest(wf, add_peer_id, remove_peer_id, steady):
            return T.Outcome(DynStatus.REFUSED_DIGEST, detail="decision digest does not bind add/remove targets")
        if add_peer_id not in self.identities or remove_peer_id not in self.identities:
            return T.Outcome(DynStatus.REFUSED_ROLE, detail="target has no certified identity")
        cur, mrow = self._membership()
        if rec["etcd_cluster_id"] != cur["etcd_cluster_id"] or rec["term"] != 1:
            return T.Outcome(DynStatus.REFUSED_BINDING, detail="intent names another etcd cluster or term")
        if rec["old_member_ids"] != cur["voter_ids"] or rec["member_list_digest"] != cur["member_list_digest"] \
                or rec["membership_revision"] != cur["membership_revision"] + 1:
            return T.Outcome(DynStatus.REFUSED_PREDECESSOR, detail="intent was built against another membership")
        if add_peer_id in cur["voter_ids"] or add_peer_id in cur["learner_ids"]:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="target already a member")
        if remove_peer_id not in cur["voter_ids"]:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="removal target is not a voter")
        if len(cur["voter_ids"]) != steady:
            return T.Outcome(DynStatus.REFUSED_QUORUM, detail="cluster is not at steady cardinality")
        if T.Txn(self.p).max_ops < WORKFLOW_MAX_PHASE_OPS:
            return T.Outcome(DynStatus.REFUSED_LIMIT, detail="sealed max_txn_ops cannot finish a quorum workflow")
        unfinishable = self._finishability(guard, rec, add_peer_id, remove_peer_id, cur, mrow)
        if unfinishable is not None:
            return T.Outcome(DynStatus.REFUSED_LIMIT, detail=f"workflow cannot finish under sealed limits: {unfinishable}")
        intent = cbor.encode({"intent_env": intent_env, "add_peer_id": add_peer_id, "remove_peer_id": remove_peer_id})
        return self._commit_phase(guard, wf, rec, expect_phase=None, membership_row=mrow,
                                  extra_puts=[(f"quorum-intent/{wf}", intent)],
                                  phash=self._start_hash(intent_env, add_peer_id, remove_peer_id))

    def _finishability(self, guard: T.ElectionGuard, rec: dict, add_peer: bytes, old_peer: bytes, m0: dict,
                       mrow0: Row) -> str | None:
        """Build EVERY remaining intent/result transaction of the workflow (LEARNER_ADDED, PROMOTE_INTENT,
        PROMOTED, REMOVE_INTENT, DONE) against projected worst-case rows and check each against the sealed
        op/value/request limits BEFORE ADD_INTENT commits (A0-11/A0-18): a started workflow can always
        record its results, including recovery encodings. Returns the first failure, or None.

        Worst case per phase: the longest api_result, a maximal-field catch-up receipt, every compared
        row present at a 2^62 revision, a replay index with maximal counters. Same builder as the real
        phases (``_commit_phase``), so the measured shape is the committed shape."""
        wf, steady = rec["workflow_id"], rec["steady_cardinality"]
        big = 1 << 62
        pol_row, _ = self.store.get(self.p.key("policy"))
        if pol_row is not None:
            # PolicyCopy is externally mutable during the workflow (T-46): budget its largest
            # permitted encoding, the sealed value cap, not today's bytes (independent of any read).
            pol_row = Row(pol_row.key, max_policy_bytes(S.POLICY_COPIES.decode(pol_row.value), T.value_cap(self.p.run_id)),
                          big, big, big, 0)
        route_row, _ = self.store.get(self.p.key("route"))
        if route_row is not None:
            route_row = Row(route_row.key, route_row.value, big, big, big, 0)
        idx = S.REPLAY_INDEX.encode({"v": 1, "term": big, "scope": "quorum", "retired_sequence_floor": big,
                                     "live_window": self.live_window,
                                     "occupancy": self.live_window - WORKFLOW_LATER_RECEIPTS,
                                     "reserved_slots": WORKFLOW_LATER_RECEIPTS,
                                     "archive_cid": T.EMPTY_ARCHIVE_CID, "source_lineage": self.binding["lineage_id"]})

        def row(suffix: str, value: bytes) -> Row:
            return Row(self.p.key(suffix), value, big, big, big, 0)

        def reads(prev: dict, mrow: Row, extra: Sequence[tuple[str, bytes]], upd: Sequence[tuple[str, bytes]]):
            rows = {self.p.key(f"quorum-change/{wf}"): row(f"quorum-change/{wf}", S.QUORUM_CHANGE.encode(prev)),
                    self.p.key("quorum-active"): row("quorum-active", wf.encode()),
                    self.p.key("cluster/membership"): mrow, self.p.key("policy"): pol_row,
                    self.p.key("route"): route_row,
                    self.p.key("replay/index/quorum"): row("replay/index/quorum", idx)}
            for k, _ in extra:
                rows[self.p.key(k)] = None
            for k, v in upd:
                rows[self.p.key(k)] = row(k, v)
            return T.Reads(self.p, big, rows)

        ident_add, ident_old = self.identities[add_peer], self.identities[old_peer]
        catch_env = envelope.sign("membership-catchup", S.MEMBERSHIP_CATCHUP.encode({
            "v": 1, **S.binding_of(self.binding), "cluster_id": self.cluster_id,
            "etcd_cluster_id": m0["etcd_cluster_id"], "workflow_id": wf, "peer_id": add_peer,
            "etcd_member_id": "f" * 16, "role_cert_cid": ident_add.role_cert_cid, "membership_revision": big,
            "applied_index": big}), bytes(32))
        catch_cid = ids.cid(catch_env)
        dec, term = rec["operator_decision_digest"], rec["term"] + 1
        m1 = self._expected(m0, "add", add_peer)
        m2 = self._expected(m1, "promote", add_peer)
        m3 = self._expected(m2, "remove", old_peer)
        r1, r2 = row("cluster/membership", S.CLUSTER_MEMBERSHIP.encode(m1)), row("cluster/membership",
                                                                              S.CLUSTER_MEMBERSHIP.encode(m2))
        r0 = row("cluster/membership", mrow0.value)
        m2b = S.CLUSTER_MEMBERSHIP.encode(m2)
        root = S.RETENTION_ROOT.encode({"v": 1, "term": 1, "object": str(m2["membership_revision"]),
                                        "root_kind": "member-list", "cid": ids.cid(m2b), "source_decision": sha256(m2b),
                                        "pin_generation": m2["membership_revision"]})
        tomb = cbor.encode({"v": 1, "workflow_id": wf, "membership_revision": m3["membership_revision"]})
        rec_ = self._record
        phases = []
        learner = rec_(workflow_id=wf, phase="LEARNER_ADDED", steady=steady, target=add_peer, role="learner",
                       old=m0["voter_ids"], new=m1["voter_ids"], endpoints=ident_add.endpoints, api_intent="none",
                       member_list_digest=m1["member_list_digest"], membership_revision=m1["membership_revision"],
                       decision=dec, term=term, api_result=LONGEST_API_RESULT)
        phases.append((learner, "ADD_INTENT", rec, r0, m1, (),
                       [(f"cluster/member-added/{add_peer.hex()}", cbor.encode(big))]))
        p_int = rec_(workflow_id=wf, phase="PROMOTE_INTENT", steady=steady, target=add_peer, role="voter",
                     old=m1["voter_ids"], new=m1["voter_ids"], endpoints=ident_add.endpoints, api_intent="member_promote",
                     member_list_digest=m1["member_list_digest"], membership_revision=m1["membership_revision"] + 1,
                     decision=dec, term=term)
        phases.append((p_int, "LEARNER_ADDED", learner, r1, None,
                       [(f"member-catchup/{wf}/{add_peer.hex()}", catch_env)], ()))
        promoted = rec_(workflow_id=wf, phase="PROMOTED", steady=steady, target=add_peer, role="voter",
                        old=m1["voter_ids"], new=m2["voter_ids"], endpoints=ident_add.endpoints, api_intent="none",
                        member_list_digest=m2["member_list_digest"], membership_revision=m2["membership_revision"],
                        decision=dec, term=term, api_result=LONGEST_API_RESULT, catchup_cid=catch_cid)
        phases.append((promoted, "PROMOTE_INTENT", p_int, r1, m2,
                       [(f"root/member-list/{m2['membership_revision']}", root)], ()))
        r_int = rec_(workflow_id=wf, phase="REMOVE_INTENT", steady=steady, target=old_peer, role="voter",
                     old=m2["voter_ids"], new=m2["voter_ids"], endpoints=ident_old.endpoints, api_intent="member_remove",
                     member_list_digest=m2["member_list_digest"], membership_revision=m2["membership_revision"] + 1,
                     decision=dec, term=term, catchup_cid=catch_cid)
        phases.append((r_int, "PROMOTED", promoted, r2, None, (), ()))
        done = rec_(workflow_id=wf, phase="DONE", steady=steady, target=old_peer, role="voter",
                    old=m2["voter_ids"], new=m3["voter_ids"], endpoints=ident_old.endpoints, api_intent="none",
                    member_list_digest=m3["member_list_digest"], membership_revision=m3["membership_revision"],
                    decision=dec, term=term, api_result=LONGEST_API_RESULT, catchup_cid=catch_cid)
        phases.append((done, "REMOVE_INTENT", r_int, r2, m3, (), [(f"removed-member/{old_peer.hex()}", tomb)]))
        self.last_finishability: dict[str, tuple[int, int]] = {}
        for new_rec, expect, prev, mrow, new_m, extra, upd in phases:
            captured: dict = {}
            self._commit_phase(guard, wf, new_rec, expect_phase=expect, membership_row=mrow, new_membership=new_m,
                               extra_puts=extra, update_rows=upd, dry_run=captured,
                               synthetic=reads(prev, mrow, extra, upd))
            tx = captured.get("tx")
            if tx is None:
                return f"{new_rec['phase']}: {captured.get('refusal', 'not buildable')}"
            # the compared PolicyCopy may grow to the full sealed value cap before this phase runs
            tx.value_len_floor[self.p.key("policy")] = T.value_cap(self.p.run_id)
            self.last_finishability[new_rec["phase"]] = (tx.op_count, tx.request_bytes())
            try:
                tx.check_budget()
            except T.LimitExceeded as e:
                return f"{new_rec['phase']}: {e}"
            if tx.op_count > WORKFLOW_MAX_PHASE_OPS:
                return f"{new_rec['phase']}: {tx.op_count} ops > WORKFLOW_MAX_PHASE_OPS"
        return None

    @staticmethod
    def _start_hash(intent_env: bytes, add_peer_id: bytes, remove_peer_id: bytes) -> bytes:
        """The start request is the immutable signed intent plus its bound targets (A0-14)."""
        return T.payload_hash({"intent_env": intent_env, "add_peer_id": add_peer_id, "remove_peer_id": remove_peer_id})

    @_bounded_phase
    def add_learner(self, guard: T.ElectionGuard, *, workflow_id: str, _deadline=None) -> T.Outcome:
        """ADD_INTENT -> member add (learner) -> LEARNER_ADDED from readback."""
        rec, intent = self._state(workflow_id)
        if rec is None or intent is None:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="unknown workflow (call start)")
        if rec["phase"] != "ADD_INTENT":
            return self._phase_receipt(workflow_id, "LEARNER_ADDED")
        target = intent["add_peer_id"]
        ident = self.identities[target]
        cur, mrow = self._membership()
        exp = self._expected(cur, "add", target)

        def preflight():
            res0 = self._record(workflow_id=workflow_id, phase="LEARNER_ADDED", steady=rec["steady_cardinality"],
                                target=target, role="learner", old=cur["voter_ids"], new=exp["voter_ids"],
                                endpoints=ident.endpoints, api_intent="none",
                                member_list_digest=exp["member_list_digest"],
                                membership_revision=exp["membership_revision"],
                                decision=rec["operator_decision_digest"], term=rec["term"] + 1, api_result=LONGEST_API_RESULT)
            return self._preflight(guard, workflow_id, res0, expect_phase="ADD_INTENT", membership_row=mrow,
                                   new_membership=exp, update_rows=[(f"cluster/member-added/{target.hex()}",
                                                                     cbor.encode(exp["membership_revision"]))])

        api = self._dispatch(guard, workflow_id, "ADD_INTENT", mrow, cur, "add", target,
                             lambda d, ms: self.store.member_add(list(ident.peer_urls), is_learner=True, deadline=d),
                             precheck=preflight, deadline=_deadline)
        if isinstance(api, T.Outcome):
            return api
        obs = self._observe(cur, "add", target, deadline=_deadline)
        if isinstance(obs, T.Outcome):
            return obs
        res = self._record(workflow_id=workflow_id, phase="LEARNER_ADDED", steady=rec["steady_cardinality"],
                           target=target, role="learner", old=cur["voter_ids"], new=obs["voter_ids"],
                           endpoints=ident.endpoints, api_intent="none", member_list_digest=obs["member_list_digest"],
                           membership_revision=obs["membership_revision"], decision=rec["operator_decision_digest"],
                           term=rec["term"] + 1, api_result=api)
        return self._commit_phase(guard, workflow_id, res, expect_phase="ADD_INTENT", membership_row=mrow,
                                  new_membership=obs,
                                  update_rows=[(f"cluster/member-added/{target.hex()}",
                                                cbor.encode(obs["membership_revision"]))])

    # -- T-52 ----------------------------------------------------------------------------
    @_bounded_phase
    def promote(self, guard: T.ElectionGuard, *, workflow_id: str, request_catchup: Callable[[int], bytes],
                learner_pubkey: bytes, leader_status: Callable[[], dict], _deadline=None) -> T.Outcome:
        """T-52. ``request_catchup(target_index)`` asks the learner for a signed MembershipCatchup once its
        raft applied index has reached ``target_index`` (the leader's committed index sampled first)."""
        rec, intent = self._state(workflow_id)
        if rec is None or intent is None:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="unknown workflow")
        if rec["phase"] in ("PROMOTED", "REMOVE_INTENT", "DONE"):
            return self._phase_receipt(workflow_id, "PROMOTED")
        if rec["phase"] not in ("LEARNER_ADDED", "PROMOTE_INTENT"):
            return T.Outcome(DynStatus.REFUSED_STATE, detail="workflow is not LEARNER_ADDED")
        target = intent["add_peer_id"]
        ident = self.identities[target]
        cur, mrow = self._membership()
        steady = rec["steady_cardinality"]
        if rec["phase"] == "LEARNER_ADDED":
            # A0-17: while a PROMOTE_INTENT carrying a catch-up receipt is unresolved, retry with the SAME
            # receipt (identical request); obtain a new one only after definitive resolution.
            pending = self._pending_catchup.get(workflow_id)
            if pending is not None:
                # Resolve the unresolved request FIRST (live or archived receipt).
                try:
                    done, _ = T.get_receipt(self.store, self.p, T.q_key("quorum", workflow_id, "PROMOTE_INTENT"))
                except StoreUnavailable as exc:
                    return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
                if done is not None:
                    self._pending_catchup.pop(workflow_id, None)
                    return self.promote(guard, workflow_id=workflow_id, request_catchup=request_catchup,
                                        learner_pubkey=learner_pubkey, leader_status=leader_status)
                catchup_env = pending["env"]
                bad = self._verify_catchup(workflow_id, target, catchup_env, learner_pubkey, cur, None, deadline=_deadline)
                if bad is not None:
                    # Local validation failure does not resolve the in-flight request: keep its identity unless
                    # the lease it was submitted under no longer exists (its E compare can then never pass).
                    if self._lease_dead(pending["lease"]):
                        # Lease death is permanent and the request's E compare needs that lease, so a receipt
                        # absent AFTER the death proves the original can never commit; a receipt wins.
                        try:
                            done, _ = T.get_receipt(self.store, self.p,
                                                    T.q_key("quorum", workflow_id, "PROMOTE_INTENT"))
                        except StoreUnavailable as exc:
                            return T.Outcome(DynStatus.UNKNOWN_COMMIT, detail=f"unresolved: {exc}")
                        self._pending_catchup.pop(workflow_id, None)
                        if done is not None:
                            return self.promote(guard, workflow_id=workflow_id, request_catchup=request_catchup,
                                                learner_pubkey=learner_pubkey, leader_status=leader_status)
                        return bad
                    return T.Outcome(DynStatus.UNKNOWN_COMMIT,
                                     detail=f"earlier PROMOTE_INTENT unresolved; current proof invalid: {bad.detail or bad.status.name}")
            else:
                lead_idx = int(leader_status().get("raftIndex", 0))
                catchup_env = request_catchup(lead_idx)
                bad = self._verify_catchup(workflow_id, target, catchup_env, learner_pubkey, cur, lead_idx, deadline=_deadline)
                if bad is not None:
                    return bad
            if len(cur["voter_ids"]) != steady:
                return T.Outcome(DynStatus.REFUSED_QUORUM, detail="promotion must start at steady cardinality")
            intent_rec = self._record(workflow_id=workflow_id, phase="PROMOTE_INTENT", steady=steady, target=target,
                                      role="voter", old=cur["voter_ids"], new=cur["voter_ids"],
                                      endpoints=ident.endpoints, api_intent="member_promote",
                                      member_list_digest=cur["member_list_digest"],
                                      membership_revision=cur["membership_revision"] + 1,
                                      decision=rec["operator_decision_digest"], term=rec["term"] + 1)
            self._pending_catchup[workflow_id] = {"env": catchup_env, "lease": guard.lease_id}
            out = self._commit_phase(guard, workflow_id, intent_rec, expect_phase="LEARNER_ADDED", membership_row=mrow,
                                     extra_puts=[(f"member-catchup/{workflow_id}/{target.hex()}", catchup_env)])
            if out.status not in (DynStatus.UNKNOWN_COMMIT, DynStatus.RETRY_UNAVAILABLE, DynStatus.RETRY_NOT_LEADER):
                self._pending_catchup.pop(workflow_id, None)       # definitively resolved either way
            if not out.ok:
                return out
            rec = intent_rec
        crow, _ = self.store.get(self.p.key(f"member-catchup/{workflow_id}/{target.hex()}"))
        catch_cid = ids.cid(crow.value)
        # Recovery and first attempt alike: re-verify the stored receipt and RoleCert liveness right
        # before dispatch, under the executor.

        def promote_call(d, members):
            member = next(m for m in members if self._peer_of(m) == target)
            return self.store.member_promote(member.id, deadline=d)

        exp = self._expected(cur, "promote", target)

        def promote_pre():
            bad = self._verify_catchup(workflow_id, target, crow.value, None, cur, None, deadline=_deadline)
            if bad is not None:
                return bad
            res0 = self._record(workflow_id=workflow_id, phase="PROMOTED", steady=steady, target=target, role="voter",
                                old=cur["voter_ids"], new=exp["voter_ids"], endpoints=ident.endpoints,
                                api_intent="none", member_list_digest=exp["member_list_digest"],
                                membership_revision=exp["membership_revision"],
                                decision=rec["operator_decision_digest"], term=rec["term"] + 1, api_result=LONGEST_API_RESULT,
                                catchup_cid=catch_cid)
            mb = S.CLUSTER_MEMBERSHIP.encode(exp)
            root = S.RETENTION_ROOT.encode({"v": 1, "term": 1, "object": str(exp["membership_revision"]),
                                            "root_kind": "member-list", "cid": ids.cid(mb), "source_decision": sha256(mb),
                                            "pin_generation": exp["membership_revision"]})
            return self._preflight(guard, workflow_id, res0, expect_phase="PROMOTE_INTENT", membership_row=mrow,
                                   new_membership=exp,
                                   extra_puts=[(f"root/member-list/{exp['membership_revision']}", root)])

        api = self._dispatch(guard, workflow_id, "PROMOTE_INTENT", mrow, cur, "promote", target, promote_call,
                             precheck=promote_pre, deadline=_deadline)
        if isinstance(api, T.Outcome):
            return api
        obs = self._observe(cur, "promote", target, deadline=_deadline)
        if isinstance(obs, T.Outcome):
            return obs
        res = self._record(workflow_id=workflow_id, phase="PROMOTED", steady=steady, target=target, role="voter",
                           old=cur["voter_ids"], new=obs["voter_ids"], endpoints=ident.endpoints, api_intent="none",
                           member_list_digest=obs["member_list_digest"], membership_revision=obs["membership_revision"],
                           decision=rec["operator_decision_digest"], term=rec["term"] + 1, api_result=api,
                           catchup_cid=catch_cid)
        mbytes = S.CLUSTER_MEMBERSHIP.encode(obs)
        root = S.RETENTION_ROOT.encode({"v": 1, "term": 1, "object": str(obs["membership_revision"]),
                                        "root_kind": "member-list", "cid": ids.cid(mbytes),
                                        "source_decision": sha256(mbytes), "pin_generation": obs["membership_revision"]})
        return self._commit_phase(guard, workflow_id, res, expect_phase="PROMOTE_INTENT", membership_row=mrow,
                                  new_membership=obs,
                                  extra_puts=[(f"root/member-list/{obs['membership_revision']}", root)])

    # -- T-53 ----------------------------------------------------------------------------
    @_bounded_phase
    def remove(self, guard: T.ElectionGuard, *, workflow_id: str, voter_healthy: Callable[[bytes], bool], _deadline=None) -> T.Outcome:
        rec, intent = self._state(workflow_id)
        if rec is None or intent is None:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="unknown workflow")
        if rec["phase"] == "DONE":
            return self._phase_receipt(workflow_id, "DONE")
        if rec["phase"] not in ("PROMOTED", "REMOVE_INTENT"):
            return T.Outcome(DynStatus.REFUSED_STATE, detail="workflow is not PROMOTED")
        old_peer, new_peer = intent["remove_peer_id"], intent["add_peer_id"]
        steady = rec["steady_cardinality"]
        cur, mrow = self._membership()
        catch_cid = rec.get("catchup_receipt")
        if rec["phase"] == "PROMOTED":
            if not voter_healthy(new_peer):
                return T.Outcome(DynStatus.REFUSED_QUORUM, detail="new voter is not healthy; removal deferred")
            if old_peer not in cur["voter_ids"] or len(cur["voter_ids"]) != steady + 1:
                return T.Outcome(DynStatus.REFUSED_QUORUM, detail="removal must run at steady+1 on the approved voter")
            intent_rec = self._record(workflow_id=workflow_id, phase="REMOVE_INTENT", steady=steady, target=old_peer,
                                      role="voter", old=cur["voter_ids"], new=cur["voter_ids"],
                                      endpoints=self.identities[old_peer].endpoints, api_intent="member_remove",
                                      member_list_digest=cur["member_list_digest"],
                                      membership_revision=cur["membership_revision"] + 1,
                                      decision=rec["operator_decision_digest"], term=rec["term"] + 1,
                                      catchup_cid=catch_cid)
            out = self._commit_phase(guard, workflow_id, intent_rec, expect_phase="PROMOTED", membership_row=mrow)
            if not out.ok:
                return out
            rec = intent_rec
        def remove_call(d, members):
            member = next(m for m in members if self._peer_of(m) == old_peer)
            return self.store.member_remove(member.id, deadline=d)

        # Revalidate the replacement voter before EVERY removal attempt, including recovery.
        exp = self._expected(cur, "remove", old_peer)

        def remove_pre():
            if not voter_healthy(new_peer):
                return T.Outcome(DynStatus.REFUSED_QUORUM, detail="new voter is not healthy; removal deferred")
            res0 = self._record(workflow_id=workflow_id, phase="DONE", steady=steady, target=old_peer, role="voter",
                                old=cur["voter_ids"], new=exp["voter_ids"],
                                endpoints=self.identities[old_peer].endpoints, api_intent="none",
                                member_list_digest=exp["member_list_digest"],
                                membership_revision=exp["membership_revision"],
                                decision=rec["operator_decision_digest"], term=rec["term"] + 1, api_result=LONGEST_API_RESULT,
                                catchup_cid=catch_cid)
            return self._preflight(guard, workflow_id, res0, expect_phase="REMOVE_INTENT", membership_row=mrow,
                                   new_membership=exp, update_rows=[(f"removed-member/{old_peer.hex()}", cbor.encode(
                                       {"v": 1, "workflow_id": workflow_id,
                                        "membership_revision": exp["membership_revision"]}))])

        api = self._dispatch(guard, workflow_id, "REMOVE_INTENT", mrow, cur, "remove", old_peer, remove_call,
                             precheck=remove_pre, deadline=_deadline)
        if isinstance(api, T.Outcome):
            return api
        obs = self._observe(cur, "remove", old_peer, deadline=_deadline)
        if isinstance(obs, T.Outcome):
            return obs
        res = self._record(workflow_id=workflow_id, phase="DONE", steady=steady, target=old_peer, role="voter",
                           old=cur["voter_ids"], new=obs["voter_ids"], endpoints=self.identities[old_peer].endpoints,
                           api_intent="none", member_list_digest=obs["member_list_digest"],
                           membership_revision=obs["membership_revision"], decision=rec["operator_decision_digest"],
                           term=rec["term"] + 1, api_result=api, catchup_cid=catch_cid)
        return self._commit_phase(guard, workflow_id, res, expect_phase="REMOVE_INTENT", membership_row=mrow,
                                  new_membership=obs,
                                  update_rows=[(f"removed-member/{old_peer.hex()}", cbor.encode(
                                      {"v": 1, "workflow_id": workflow_id,
                                       "membership_revision": obs["membership_revision"]}))])

    def resume(self, guard: T.ElectionGuard, workflow_id: str, *,
               catchup: Callable[[], tuple[Callable[[int], bytes], bytes]] | None = None,
               leader_status: Callable[[], dict] | None = None,
               voter_healthy: Callable[[bytes], bool] | None = None) -> T.Outcome:
        """Continue a workflow from its durable phase (crash recovery)."""
        rec, _ = self._state(workflow_id)
        if rec is None:
            return T.Outcome(DynStatus.REFUSED_STATE, detail="unknown workflow")
        phase = rec["phase"]
        if phase == "ADD_INTENT":
            return self.add_learner(guard, workflow_id=workflow_id)
        if phase in ("LEARNER_ADDED", "PROMOTE_INTENT"):
            if catchup is None or leader_status is None:
                return T.Outcome(DynStatus.PENDING, detail="needs a learner catch-up receipt")
            req, pub = catchup()
            return self.promote(guard, workflow_id=workflow_id, request_catchup=req, learner_pubkey=pub,
                                leader_status=leader_status)
        if phase in ("PROMOTED", "REMOVE_INTENT"):
            if voter_healthy is None:
                return T.Outcome(DynStatus.PENDING, detail="needs a voter health check")
            return self.remove(guard, workflow_id=workflow_id, voter_healthy=voter_healthy)
        return self._phase_receipt(workflow_id, "DONE")

    # -- VoterList for heads ----------------------------------------------------------------
    def voter_list_env(self, *, seq: int, control_seed: bytes) -> bytes:
        """Signed VoterList from the committed membership, refused unless the readback agrees."""
        cur, _ = self._membership()
        voters, learners, members, ecid = self.readback()
        if voters != cur["voter_ids"] or learners != cur["learner_ids"] or ecid != cur["etcd_cluster_id"]:
            raise DynError(DynStatus.REFUSED_STATE, "etcd member list differs from the committed membership")
        by_peer = self.map_members(members)
        active, _ = self.store.get(self.p.key("quorum-active"))
        change = None
        if active is not None:
            change, _ = self.store.get(self.p.key(f"quorum-change/{active.value.decode()}"))
        check_voter_cardinality(len(cur["voter_ids"]), active, change)
        added_rows, _ = self.store.get_many([self.p.key(f"cluster/member-added/{p.hex()}")
                                             for p in cur["voter_ids"] + cur["learner_ids"]])

        def added(pid: bytes) -> int:
            row = added_rows.get(self.p.key(f"cluster/member-added/{pid.hex()}"))
            if row is None:
                raise DynError(DynStatus.REFUSED_STATE, "member addition revision missing")
            return cbor.decode(row.value)

        def entry(pid: bytes, role: str) -> dict:
            ident = self.identities[pid]
            return {"peer_id": pid, "etcd_member_id": format(by_peer[pid].id, "x"), "operator_id": ident.operator_id,
                    "role": role, "role_cert_cid": ident.role_cert_cid,
                    "membership_revision": added(pid), "endpoints": list(ident.endpoints)}

        vl = {"v": 1, **{k: self.binding[k] for k in ("run_genesis_id", "run_id", "lineage_id")},
              "cluster_id": self.cluster_id, "etcd_cluster_id": ecid, "membership_revision": cur["membership_revision"],
              "seq": seq, "voters": cbor.sorted_iarray([entry(p, "voter") for p in cur["voter_ids"]], ("peer_id",)),
              "learners": cbor.sorted_iarray([entry(p, "learner") for p in cur["learner_ids"]], ("peer_id",))}
        return envelope.sign("voter-list", S.VOTER_LIST.encode(vl), control_seed)


def build_operator_intent(wf: QuorumWorkflow, *, workflow_id: str, add_peer_id: bytes, remove_peer_id: bytes,
                          steady: int) -> dict:
    """Operator tooling helper: the ADD_INTENT QuorumChangeRecord body to be signed."""
    cur, _ = wf._membership()
    return wf._record(workflow_id=workflow_id, phase="ADD_INTENT", steady=steady, target=add_peer_id, role="learner",
                      old=cur["voter_ids"], new=cur["voter_ids"], endpoints=wf.identities[add_peer_id].endpoints,
                      api_intent="member_add_learner", member_list_digest=cur["member_list_digest"],
                      membership_revision=cur["membership_revision"] + 1,
                      decision=decision_digest(workflow_id, add_peer_id, remove_peer_id, steady), term=1)
