"""Relay-hosted members leader loop and B's linearizable KeyDirectory seam."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from contextlib import contextmanager,ExitStack
import threading
from typing import Protocol

from mesh.control import members as M
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control import liveness as L
from mesh.control.client import prefix_end
from mesh.wire.status import DynError, DynStatus as D
from mesh.wire import ids


class R1Members(M.Members):
    """Explicit v2 members boundary; legacy Members remains strict v1.

    Admission still owns Join/ledger/T-03 mutations in Members. This adapter
    supplies the authenticated versioned base and binds R1's initial renewal
    owner atomically to the original new session. T-10 owns later transfers.
    """
    def __init__(self, *args, plan, **kwargs):
        self.renewal_selection = L.RenewalSelection(plan)
        M.require(self.renewal_selection.mode == "r1", D.REFUSED_POLICY)
        super().__init__(*args, **kwargs)
        M.require(S.binding_of(self.binding) == S.binding_of(self.renewal_selection.ro)
                  and self.timing == self.renewal_selection.ro["timing"], D.REFUSED_BINDING)

    def base(self, reads):
        policy = self.renewal_selection.policy(reads.get("policy"))
        M.require(policy["valid_from_tokens"] == 0, D.REFUSED_POLICY)
        gen = reads.decoded("genesis", S.GENESIS_INSTALL)
        route = reads.decoded("route", S.ROUTE_RECORD)
        selection = self.renewal_selection
        M.require(gen is not None and route is not None and gen["state"] == "COMPLETE"
            and S.binding_of(gen) == S.binding_of(self.binding)
            and gen["run_object_cid"] == route["run_object_cid"] == ids.cid(selection.env)
            and gen["route_generation"] == route["route_generation"] == selection.ro["route_generation"],
            D.REFUSED_BINDING, "current genesis/route differs from selected signed RunObject")
        sealed = next((r for r in selection.routes
                       if (r["domain"], r["partition"]) == (self.p.domain, self.p.partition)), None)
        M.require(sealed is not None and all(route[k] == sealed[k] for k in
            ("v", "term", "enabled", "domain", "partition", "route_generation", "ranges", "complete_cover_digest")),
            D.REFUSED_BINDING, "current route differs from sealed partition cover")
        tx = T.Txn(self.p, max_ops=self.renewal_selection.ro["limits"]["max_txn_ops"])
        return (tx.leader(self.leader, service="members").lineage(self.binding)
                .policy(reads.get("policy"), supported_versions=(2,))
                .row("genesis", reads.get("genesis")).enabled(reads.get("route")), policy)

    def effect(self, q, payload, keys, builder, *, pid, initial_reads=None):
        extra = ['genesis',S.rest('liveness',pid)]
        if initial_reads is not None:
            missing = [self.p.key(key) for key in extra if self.p.key(key) not in initial_reads.rows]
            if missing:
                rows = {key:self.store.get(key,revision=initial_reads.revision)[0] for key in missing}
                initial_reads = replace(initial_reads,rows={**initial_reads.rows,**rows})
        return super().effect(q, payload, [*keys, *extra], builder,
                              pid=pid, initial_reads=initial_reads)

    def _put_initial_session(self,tx,reads,session):
        # T-01 supplies R1's ORIGINAL owner in the same membership/lease CAS.
        # Later owner transfers remain exclusively T-10; observing a session or
        # receiving its first heartbeat must never invent the missing row.
        pid,inc = session['participant_id'],session['incarnation']
        key = S.rest('liveness',pid)
        old = reads.decoded(key,L.LIVENESS_OWNER)
        M.require(old is None or old['incarnation'] < inc,D.REFUSED_PREDECESSOR)
        M.require(session['heartbeat_seq'] == 0 and session['liveness_owner_term'] == 1
            and session['liveness_owner'] == S.LEADER_RECORD.decode(self.leader.value)['principal_peer_id'],
            D.REFUSED_AUTH)
        tx.row(key,reads.get(key))
        tx.put(key,L.LIVENESS_OWNER.encode(dict(v=1,term=1,participant_id=pid,incarnation=inc,
            owner_peer_id=session['liveness_owner'],heartbeat_seq=0,fresh_until=session['fresh_until'],
            lease_id=session['lease_id'])))
        super()._put_initial_session(tx,reads,session)

    def heartbeat_batch(self, *args, **kwargs):
        raise T.Refuse(D.REFUSED_STATE, "R1 excludes S1 heartbeat/KeepAlive")

    def claim_renewals(self, *args, **kwargs):
        raise T.Refuse(D.REFUSED_STATE, "R1 excludes S1 renewal claims")

    def keepalive_claimed(self, *args, **kwargs):
        raise T.Refuse(D.REFUSED_STATE, "R1 excludes S1 session KeepAlive")


class R1ProjectionReader:
    """Read current R1 evidence without hosting the members election/leases.

    The original aggregator's read/validation path owns every predicate. Each
    read binds its observation-only instances to the actual quorum leader and
    relay registration rows. No registration, recovery, tick, FIFO mutation or
    KeepAlive is performed, and this object owns no lease to revoke.
    """
    def __init__(self, store, partition, *, plan, clock, read_blob, verify_heartbeat,
                 relay_peer_ids, head_acceptor, fetch, partitions, relay_eligibility_reader):
        self.selection = L.RenewalSelection(plan)
        M.require(self.selection.mode == 'r1' and partition.domain == 'members'
            and partition.partition == '0' and partition.run_id == plan.binding['run_id'], D.REFUSED_BINDING)
        M.require(callable(read_blob) and callable(verify_heartbeat) and callable(clock), D.REFUSED_AUTH)
        self.store, self.p, self.plan, self.clock = store, partition, plan, clock
        self.read_blob, self.verify_heartbeat = read_blob, verify_heartbeat
        self.peers, self.partitions = tuple(relay_peer_ids), tuple(partitions)
        self.acceptor, self.fetch, self.eligibility = head_acceptor, fetch, relay_eligibility_reader
        self._authority = object()

    def _reader(self):
        from mesh.control.services.admission_queue import DurableAdmissionQueue, CurrentAdmissionReader
        from mesh.identity.admission_policy import AdmissionSettings
        from mesh.wire import cbor
        key = S.svc_key('members', self.p)
        reads = T.read(self.store, self.p, [key, 'policy'])
        row = reads.get(key)
        M.require(row is not None, D.RETRY_NOT_LEADER, 'current members leader unavailable')
        guard = T.ElectionGuard(key, row.mod_revision, row.value, row.lease)
        T.require_service(guard, self.p, 'members')
        elected = S.LEADER_RECORD.decode(row.value)
        leader = self.eligibility.read(elected['principal_peer_id'])
        certificate = self.fetch(leader.role_cert_cid)
        M.require(type(certificate) is bytes and ids.cid(certificate) == leader.role_cert_cid
            and ids.sha256(certificate) == elected['certificate_digest'], D.REFUSED_AUTH,
            'members leader lacks its current certified relay authority')
        policy = self.selection.policy(reads.get('policy'))
        raw = self.read_blob(policy['rate_limits'])
        M.require(type(raw) is bytes and ids.cid(raw) == policy['rate_limits'], D.REFUSED_DIGEST)
        settings = AdmissionSettings.from_policy(self.selection.ro, policy, cbor.decode(raw))
        members = R1Members(self.store, self.p, binding=self.plan.binding, leader=guard,
            timing=self.selection.ro['timing'], replay_window=self.selection.ro['replay_window_keys'],
            clock=self.clock, plan=self.plan, admission_settings=settings, admission_plan=self.plan)
        # This mounts only the existing committed FIFO decoder. Recovery and
        # queue transitions remain exclusively on the real members leader.
        members.admission_queue = DurableAdmissionQueue(members, settings)
        admission = CurrentAdmissionReader(members)
        service = MembersService.r1(members, plan=self.plan, verify_heartbeat=self.verify_heartbeat,
            relay_peer_ids=self.peers, head_acceptor=self.acceptor, fetch=self.fetch,
            partitions=self.partitions, relay_eligibility_reader=self.eligibility, admission_reader=admission)
        registrations = T.read(self.store, self.p, [L._relay_key(peer) for peer in self.peers])
        for peer, aggregator in service.aggregators.items():
            row = registrations.get(L._relay_key(peer))
            if row is not None:
                registration = L.RELAY_LEASE.decode(row.value)
                M.require(registration['peer_id'] == peer and row.lease == int(registration['lease_id']), D.REFUSED_AUTH)
                # Only observations of original stored bytes, never a local
                # lease grant or a replacement registration. read_sources
                # rechecks the exact row/revision/lease before using its delta.
                aggregator._registration, aggregator.lease_id = row, row.lease
        return service

    def read_sources(self, pids):
        sources = self._reader().read_sources(pids)
        return [replace(source, _authority=self._authority) for source in sources]

    def validate_source(self, source):
        return self.validate_sources((source,))

    def validate_sources(self,sources):
        from mesh.wire import cbor
        for source in sources:
            M.require(source._authority is self._authority and source.role == 'trainer'
                and source.effect_scope == 'participant' and source.dependencies == ids.cid(cbor.encode([]))
                and S.binding_of(source.binding) == S.binding_of(self.plan.binding), D.REFUSED_RECEIPT)
        current=self.read_sources([s.member['participant_id'] for s in sources])
        for source,now in zip(sources,current,strict=True):
            snapshot=(cbor.encode(source.member),None if source.session is None else cbor.encode(source.session),
                None if source.fence is None else cbor.encode(source.fence),source.revision)
            if source.session is None and source.fence is not None:
                # Without a session, MembersService reads the committed fence
                # directly. Its witness also binds lineage and projection metadata.
                snapshot = (S.LINEAGE_BINDING.encode(source.binding), *snapshot,
                    source.generation, source.role, source.effect_scope, source.dependencies)
            M.require(snapshot == source._snapshot == now._snapshot and source.generation == now.generation,
                D.REFUSED_PREDECESSOR)
        return True

    def head_status(self):
        accepted = getattr(self.acceptor, "adopted", None)
        if accepted is None:
            return None
        timing = accepted.run_object["timing"]
        return (
            accepted.head_cid,
            self.clock() - accepted.head["time_unix_ms"],
            timing["T_hb_max"],
            timing["T_stale"],
        )

    def mount_projection(self, projection):
        M.require(S.binding_of(projection.binding) == S.binding_of(self.plan.binding), D.REFUSED_BINDING)
        projection.read_sources, projection.source_validator = self.read_sources, self.validate_source
        projection.source_scope = self.projection_scope
        projection.source_validator_factory = self.projection_checks
        projection.head_status = self.head_status

    def projection_checks(self,sources):return _R1SourceChecks(self,sources)

    @contextmanager
    def projection_scope(self):
        with ExitStack() as scope:
            _projection_read_scope(scope,self.eligibility)
            yield


@dataclass(frozen=True)
class KeyEntry:
    node_pubkey: bytes
    live: bool
    fenced: bool


def _projection_read_scope(scope,reader):
    # Only immutable verified head closure / native peer bytes are shared.
    # Every R1 reader still revalidates current member/session/delta/fence,
    # source identity, clock, lease, admission and the final cut/CAS.
    for owner,name in ((reader,'peer_record_scope'),(getattr(reader,'sources',None),'verification_scope')):
        factory=getattr(owner,name,None)
        if callable(factory):scope.enter_context(factory())
    # The projection's original R1 read, its source validation and its guarded
    # freshness effect must consume one accepted cut, just like R1-LD batches.
    # A head rollover between those phases otherwise invalidates every cohort
    # before its unchanged AuthKey TTL can be renewed. The source's existing
    # cut rechecks its clock/floor at entry and exit; etcd rows and leases remain
    # independently read/compared by the original authority transactions.
    cut=getattr(getattr(reader,'sources',None),'cut',None)
    if callable(cut):scope.enter_context(cut())


class _R1SourceChecks:
    """One complete original R1 cohort read per synchronous validation pass."""
    def __init__(self,owner,sources):
        from mesh.wire import cbor
        self.owner,self.seen=owner,set()
        def clone(value):return None if value is None else cbor.decode(cbor.encode(value))
        self.sources=tuple(replace(s,binding=clone(s.binding),member=clone(s.member),
            session=clone(s.session),fence=clone(s.fence)) for s in sources)
        self.expected={s.member['participant_id']:s for s in self.sources}
        M.require(len(self.expected) == len(sources) and 0 < len(sources) <= 6,D.REFUSED_LIMIT)

    def __call__(self,source):
        pid=source.member['participant_id']
        expected=self.expected.get(pid)
        fields=('binding','member','session','fence','revision','generation','role','effect_scope','dependencies','_snapshot')
        M.require(expected is not None and source._authority is expected._authority
            and all(getattr(source,k) == getattr(expected,k) for k in fields),D.REFUSED_RECEIPT)
        if not self.seen or pid in self.seen:
            M.require(self.owner.validate_sources(self.sources) is True,D.REFUSED_RECEIPT)
            self.seen.clear()
        self.seen.add(pid)
        return True


@dataclass(frozen=True)
class LossScanCursor:
    """Local scheduling hint, scoped to a partition and one read revision."""

    prefix: str
    revision: int
    next_key: str


class KeyDirectory(Protocol):
    def lookup(self, participant_id: str, incarnation: int) -> KeyEntry | None: ...


class ControlKeyDirectory:
    """A7-02: every answer uses a linearizable read, including absent/stale keys."""

    def __init__(
        self,
        store,
        partition,
        *,
        binding,
        key_entry_factory: Callable = KeyEntry,
        run_object=None,
        watch_cache=None,
        hwm_path=None,
        head_log_head_provider=None,
    ):
        self.store, self.p, self.binding = store, partition, binding
        self.key_entry_factory = key_entry_factory
        self.run_object = run_object
        self.watch_cache = watch_cache
        self.hwm_path = hwm_path
        self.head_log_head_provider = head_log_head_provider
        self._oa_reader = None
        try:
            self._expected_lineage = S.LINEAGE_BINDING.encode(binding)
        except Exception:
            self._expected_lineage = None
        self._admit_cache_lock = threading.Lock()
        self._admit_cache: dict[tuple[str, int, bytes], bytes] = {}
        self.hwm_path = hwm_path
        self.head_log_head_provider = head_log_head_provider
        self._oa_reader = None

    def _get_oa_reader(self):
        if self._oa_reader is None and self.run_object is not None:
            from mesh.control import open_admission as OA
            self._oa_reader = OA.OpenAdmissionStoreReader(
                self.store,
                self.run_object,
                partition=self.p,
                hwm_path=self.hwm_path,
                head_log_head_provider=self.head_log_head_provider,
            )
        return self._oa_reader

    def _get_oa_reader(self):
        if self._oa_reader is None and self.run_object is not None:
            from mesh.control import open_admission as OA
            self._oa_reader = OA.OpenAdmissionStoreReader(
                self.store,
                self.run_object,
                partition=self.p,
                hwm_path=self.hwm_path,
                head_log_head_provider=self.head_log_head_provider,
            )
        return self._oa_reader

    def _verify_admit_pubkey_cached(self, OA, pid: str, incarnation: int, raw: bytes) -> bytes | None:
        ck = (pid, int(incarnation), raw)
        with self._admit_cache_lock:
            cached = self._admit_cache.get(ck)
        if cached is not None:
            return cached
        try:
            admit = OA.verify_admission_record(
                raw,
                run_object=self.run_object,
                participant_id=pid,
                incarnation=incarnation,
            )
        except DynError:
            return None
        pub = bytes(admit["node_pubkey"])
        with self._admit_cache_lock:
            if len(self._admit_cache) >= 8192:
                self._admit_cache.clear()
            self._admit_cache[ck] = pub
        return pub

    def lookup(self, participant_id, incarnation):
        pid = S.component(participant_id)
        inc = S.component(incarnation)
        from mesh.control import learner_tier as LT, open_admission as OA
        oa_active = self.run_object is not None and OA.is_enabled(self.run_object)
        lt_active = self.run_object is not None and LT.is_enabled(self.run_object)

        # Watch-cached fast path for Tier-2 learners (0 etcd RPCs under runtime._head_lock).
        # Revocations and fences are read live from the watch cache on every call; any missing
        # open-admit row or unready watch cache falls back to linearizable T.read below.
        wcache = self.watch_cache
        if lt_active and wcache is not None and wcache.ready.is_set():
            lk = self.p.key("lineage")
            pk = self.p.key(S.rest("part", pid))
            ak = self.p.key(S.rest(OA.PREFIX_ADMIT, pid))
            rk = self.p.key(S.rest(OA.PREFIX_REVOKE, pid))
            fk = self.p.key(S.rest("fence", pid, inc))
            lfk = self.p.key(S.rest(LT.PREFIX_LEARNER_FENCE, pid, inc))
            with wcache._lock:
                rows = wcache.rows
                line_row = rows.get(lk)
                part_row = rows.get(pk)
                admit_row = rows.get(ak)
                rev_row = rows.get(rk)
                fence_row = rows.get(fk)
                lfence_row = rows.get(lfk)
            if line_row is not None and part_row is None and admit_row is not None and self._expected_lineage is not None:
                if line_row.value != self._expected_lineage:
                    raise T.Refuse(D.REFUSED_BINDING)
                pub = self._verify_admit_pubkey_cached(OA, pid, incarnation, admit_row.value)
                if pub is None:
                    return None
                fenced = fence_row is not None or lfence_row is not None
                if rev_row is not None:
                    try:
                        rev_doc = OA.verify_revocation_record(
                            rev_row.value, run_object=self.run_object, participant_id=pid
                        )
                        if incarnation >= int(rev_doc["min_incarnation"]):
                            fenced = True
                    except DynError:
                        fenced = True
                return self.key_entry_factory(
                    node_pubkey=pub,
                    live=not fenced,
                    fenced=fenced,
                )

        keys = [
            "lineage",
            S.rest("part", pid),
            S.rest("pterm", pid),
            S.rest("fence", pid, inc),
        ]
        if oa_active or lt_active:
            keys.extend([S.rest(OA.PREFIX_ADMIT, pid), S.rest(OA.PREFIX_REVOKE, pid)])
        if lt_active:
            keys.append(S.rest(LT.PREFIX_LEARNER_FENCE, pid, inc))
        r = T.read(self.store, self.p, keys)
        if r.decoded("lineage", S.LINEAGE_BINDING) != self.binding:
            raise T.Refuse(D.REFUSED_BINDING)
        part = r.decoded(S.rest("part", pid), M.PARTICIPANT_RECORD)
        term = r.decoded(S.rest("pterm", pid), M.PARTICIPANT_TERM)
        if part is None:
            if not lt_active:
                return None
            # Two-tier learner: has no part/ or pterm/ row in etcd; authenticate via
            # validator-signed open-admit/<pid> record and fail-closed log + revocation/fence checks.
            oa_reader = self._get_oa_reader()
            fenced = (
                r.get(S.rest("fence", pid, inc)) is not None
                or r.get(S.rest(LT.PREFIX_LEARNER_FENCE, pid, inc)) is not None
            )
            try:
                admit, _ = oa_reader.verify_participant(pid, incarnation, revision=r.revision)
            except DynError as exc:
                if exc.status in (D.RETRY_UNAVAILABLE, D.REFUSED_DIGEST):
                    raise
                if exc.status == D.REVOKED and ("tamper" in str(exc).lower() or "deleted" in str(exc).lower()):
                    raise
                if exc.status == D.REVOKED:
                    admit_row = r.get(S.rest(OA.PREFIX_ADMIT, pid))
                    if admit_row is None:
                        return None
                    try:
                        admit_raw_doc = OA.verify_admission_record(
                            admit_row.value,
                            run_object=self.run_object,
                            participant_id=pid,
                            check_expiry=False,
                        )
                        return self.key_entry_factory(
                            node_pubkey=bytes(admit_raw_doc["node_pubkey"]),
                            live=False,
                            fenced=True,
                        )
                    except DynError:
                        return None
                return None
            return self.key_entry_factory(
                node_pubkey=bytes(admit["node_pubkey"]),
                live=not fenced,
                fenced=fenced,
            )
        fenced = r.get(S.rest("fence", pid, inc)) is not None
        if oa_active:
            from mesh.wire.status import DynError as _DynError
            oa_reader = self._get_oa_reader()
            try:
                if not fenced:
                    # verify_participant already runs verify_log_integrity + revocation check + admission check
                    oa_reader.verify_participant(
                        pid,
                        incarnation,
                        node_pubkey=part["node_pubkey"],
                        capacity_class=part["capacity_class"],
                        revision=r.revision,
                    )
            except _DynError as exc:
                if exc.status in (D.RETRY_UNAVAILABLE, D.REFUSED_DIGEST):
                    raise
                if exc.status == D.REVOKED and ("tamper" in str(exc).lower() or "deleted" in str(exc).lower()):
                    raise
                fenced = True
        live = (
            part["status"] == "live"
            and part["incarnation"] == incarnation
            and not fenced
            and term is not None
            and term["status"] == "live"
            and term["incarnation"] == incarnation
            and term["participant_term"] == part["term"]
        )
        return self.key_entry_factory(
            node_pubkey=part["node_pubkey"], live=live, fenced=fenced
        )


class MembersService:
    """Tick-driven service; callers own scheduling and election campaign lifecycle.

    The service verifies reports at ingress via B, then submits bounded batches
    per relay tick. It never starts an unattended KeepAlive loop. Restart recovers
    pending decisions through the same one-shot claim protocol.
    """

    def __init__(
        self, members: M.Members, *, verify_heartbeat: Callable[[bytes], dict], plan=None,
        aggregators=()
    ):
        self.members = members
        self.verify_heartbeat = verify_heartbeat
        self._pending = defaultdict(list)
        self._last_tick = None
        self._idle_tick = False
        selection = L.RenewalSelection(plan) if plan is not None else None
        self.selection = selection
        self._stopped = False
        self.renewal_mode = "s1" if selection is None else selection.mode
        policy = T.read(members.store, members.p, ["policy"]).get("policy")
        if selection is None:
            M.require(policy is not None and S.POLICY_COPIES.decode(policy.value)["v"] == 1,
                      D.REFUSED_POLICY, "v2 requires an authenticated renewal selection")
        else:
            selection.policy(policy)
        M.require(self.renewal_mode != "r1" or isinstance(members, R1Members), D.REFUSED_STATE)
        self.aggregators = {}
        for aggregator in aggregators:
            self.bind_aggregator(aggregator)

    @classmethod
    def r1(cls, members, *, plan, verify_heartbeat, relay_peer_ids,
           head_acceptor, fetch, partitions, relay_eligibility_reader,
           admission_reader=None):
        """Servicefinish construction seam; mounting starts no lease or worker.

        CurrentHead/EligibleRelayReader owns relay authentication, HeadAcceptor
        owns adoption/floors, and admission owns ledger/probation/proven inputs.
        Runtime supplies the original verified plan and exact channel batches.
        """
        from mesh.control.services.admission_queue import CurrentAdmissionReader
        from mesh.runtime.backbone.dyn_relay.projection import EligibleRelayReader
        M.require(isinstance(members, R1Members)
            and isinstance(relay_eligibility_reader, EligibleRelayReader), D.REFUSED_AUTH)
        M.require(relay_eligibility_reader.sources.acceptor is head_acceptor,
                  D.REFUSED_BINDING, "eligibility and fences require the same live adoption")
        admission = admission_reader or getattr(members, "admission_reader", None)
        if admission is None:
            admission = CurrentAdmissionReader(members)
        M.require(isinstance(admission, CurrentAdmissionReader) and admission.members is members,
                  D.REFUSED_AUTH)
        fences = L.AcceptedFenceReader.from_acceptor(head_acceptor, fetch,
            partitions=partitions, clock=members.clock)
        peers = tuple(relay_peer_ids)
        M.require(bool(peers) and len(set(peers)) == len(peers), D.REFUSED_AUTH)
        service = cls(members, plan=plan, verify_heartbeat=verify_heartbeat)
        members.admission_reader = admission
        for peer in peers:
            service.bind_aggregator(L.LivenessAggregator(members,
                relay_peer_id=peer, run_object=service.selection.ro, plan=plan,
                verify_heartbeat=verify_heartbeat, fence_snapshot_reader=fences,
                relay_eligibility_reader=relay_eligibility_reader, admission_reader=admission))
        return service

    def start_relay(self, peer, *, recovery_heartbeat=None, deadline=None):
        """Runtime chooses new registration or SAME-deadline stored-lease recovery."""
        M.require(not self._stopped and self.renewal_mode == "r1", D.REFUSED_STATE)
        aggregator = self.aggregators.get(peer)
        M.require(aggregator is not None, D.RETRY_UNAVAILABLE)
        return (aggregator.start() if recovery_heartbeat is None else
                aggregator.recover(recovery_heartbeat, deadline=deadline))

    def adopt_liveness_owner(self, participant_id, incarnation, new_owner_peer_id):
        """Transfer liveness ownership to the currently elected members leader on failover."""
        M.require(not self._stopped and self.renewal_mode == "r1", D.REFUSED_STATE)
        aggregator = self.aggregators.get(new_owner_peer_id)
        M.require(aggregator is not None, D.RETRY_UNAVAILABLE)
        return L.adopt_liveness_owner(
            self.members,
            participant_id,
            incarnation,
            new_owner_peer_id,
            run_object=self.selection.ro,
            fence_snapshot_reader=aggregator.snapshot_reader,
            relay_eligibility_reader=aggregator.eligibility_reader,
            admission_reader=aggregator.admission_reader,
        )

    def revoke_admission(self, node_pubkey, *, evidence_cid, decision_suffix, verify_decision):
        """Consume an authenticated local decision through admission's T-03 API."""
        M.require(not self._stopped, D.REFUSED_STATE)
        return self.members.revoke_admission(node_pubkey, evidence_cid=evidence_cid,
            decision_suffix=decision_suffix, verify_decision=verify_decision)

    def bind_aggregator(self, aggregator):
        M.require(self.renewal_mode == "r1" and aggregator.members is self.members
            and aggregator.selection is not None and aggregator.selection.mode == "r1"
            and aggregator.selection.env == self.selection.env
            and aggregator.ro == self.selection.ro
            and aggregator.peer not in self.aggregators, D.REFUSED_STATE)
        self.aggregators[aggregator.peer] = aggregator

    def submit_relay_batch(self, relay_peer_id, reports, *, authenticated_peer_id, deadline):
        """Services calls this only after authenticating the exact forwarded batch.

        The channel identity must match its selected aggregator. Each original
        trainer envelope is independently verified; forwarding grants no progress.
        No wire method or second encoder is introduced by this consumer seam.
        """
        M.require(not self._stopped and self.renewal_mode == "r1"
                  and relay_peer_id == authenticated_peer_id, D.REFUSED_AUTH)
        aggregator = self.aggregators.get(relay_peer_id)
        M.require(aggregator is not None, D.RETRY_UNAVAILABLE)
        reports = tuple(reports)
        M.require(0 < len(reports) <= aggregator.limits["heartbeat_batch"]
            and sum(len(raw) for raw in reports) <= aggregator.limits["max_request_bytes"], D.REFUSED_LIMIT)
        # Validate all ingress before any queue mutation. Sequence authority is
        # checked again by the delta CAS, including duplicate reports in flight.
        bodies = [aggregator._validate_ingress(aggregator.verify_heartbeat(raw), deadline) for raw in reports]
        for body in bodies:
            sess = self.members.session(body["participant_id"])
            M.require(sess is not None and sess["incarnation"] == body["incarnation"], D.WRONG_INCARNATION)
            M.require(body["sequence"] > sess["heartbeat_seq"], D.REFUSED_REPLAY)
        return aggregator._queue_reports(bodies, deadline=deadline)

    def head_status(self):
        for aggregator in self.aggregators.values():
            reader = getattr(aggregator, "snapshot_reader", None)
            fn = getattr(reader, "head_status", None)
            if callable(fn):
                return fn()
        return None

    def mount_projection(self, projection):
        M.require(self.renewal_mode == "r1"
            and S.binding_of(projection.binding) == S.binding_of(self.members.binding), D.REFUSED_BINDING)
        projection.read_sources = self.read_sources
        projection.source_validator = self.validate_source
        projection.source_scope = self.projection_scope
        projection.source_validator_factory = self.projection_checks
        projection.head_status = self.head_status

    def projection_checks(self,sources):return _R1SourceChecks(self,sources)

    @contextmanager
    def projection_scope(self):
        with ExitStack() as scope:
            seen=set()
            for aggregator in self.aggregators.values():
                reader=aggregator.eligibility_reader
                if id(reader) not in seen:
                    seen.add(id(reader))
                    _projection_read_scope(scope,reader)
            yield

    def read_sources(self, pids):
        pids = tuple(pids)
        M.require(0 < len(pids) <= 6 and len(set(pids)) == len(pids), D.REFUSED_LIMIT)
        reads = T.read(self.members.store, self.members.p, [S.rest("sess", pid) for pid in pids])
        groups, result = defaultdict(list), {}
        for pid in pids:
            sess = reads.decoded(S.rest("sess", pid), M.SESSION_RECORD)
            if sess is None:
                # Preserve ordinary authenticated fencing propagation after loss.
                from mesh.control.projection import read_member_source
                result[pid] = read_member_source(self.members.store, self.members.p, pid, binding=self.members.binding)
            else:
                groups[sess["liveness_owner"]].append(pid)
        for peer, subjects in groups.items():
            aggregator = self.aggregators.get(peer)
            M.require(aggregator is not None, D.RETRY_UNAVAILABLE)
            result.update((s.member["participant_id"], s) for s in aggregator.read_sources(subjects))
        return [result[pid] for pid in pids]

    def validate_source(self, source):
        return self.validate_sources((source,))

    def validate_sources(self,sources):
        from mesh.wire import cbor
        current={}
        live=[]
        for source in sources:
            if source.fence is not None:
                from mesh.control.projection import read_member_source
                current[source.member['participant_id']]=read_member_source(self.members.store,self.members.p,
                    source.member['participant_id'],binding=self.members.binding)
                continue
            live.append(source)
            M.require(source.session is not None,D.REFUSED_AUTH)
            aggregator=self.aggregators.get(source.session['liveness_owner'])
            M.require(aggregator is not None,D.RETRY_UNAVAILABLE)
            M.require(source._authority is aggregator._source_authority and source.role == 'trainer'
                and source.effect_scope == 'participant' and source.dependencies == ids.cid(cbor.encode([]))
                and S.binding_of(source.binding) == S.binding_of(self.members.binding),D.REFUSED_RECEIPT)
        if live:
            current.update((s.member['participant_id'],s) for s in
                self.read_sources([s.member['participant_id'] for s in live]))
        fields=('binding','member','session','fence','revision','generation','role','effect_scope','dependencies')
        for source in sources:
            now=current[source.member['participant_id']]
            M.require(all(getattr(source,k) == getattr(now,k) for k in fields),D.REFUSED_PREDECESSOR)
            if source.fence is None:
                snapshot=(cbor.encode(source.member),cbor.encode(source.session),None,source.revision)
                M.require(snapshot == source._snapshot == now._snapshot,D.REFUSED_PREDECESSOR)
        return True

    @property
    def counters(self):
        return dict(self.members.counters)

    def submit_heartbeat(self, relay, envelope_bytes):
        M.require(self.renewal_mode == "s1", D.REFUSED_STATE, "R1 excludes S1 ingress")
        body = M.HEARTBEAT.validate(self.verify_heartbeat(envelope_bytes))
        self._pending[relay].append((body, self.members.clock()))

    def tick(self, *, force=False):
        self._idle_tick = False
        if self._stopped:
            return {}
        if self.renewal_mode == "r1":
            results = {}
            for aggregator in self.aggregators.values():
                results.update(aggregator.tick(force=force))
            losses = self.detect_session_loss()
            self._idle_tick = not results and not losses
            return results
        now = self.members.clock()
        if (
            not force
            and self._last_tick is not None
            and now - self._last_tick < self.members.timing["T_hb"]
        ):
            return {}
        self._last_tick = now
        results = {}
        pending = self._pending
        self._pending = defaultdict(list)
        for relay, reports in pending.items():
            # Keep conflicting/equal reports individually visible; never collapse payload forks.
            while reports:
                batch = []
                remaining = []
                seen = set()
                receipt_times = {}
                for h, received in reports:
                    pid = h["participant_id"]
                    if len(batch) < 9 and pid not in seen:
                        batch.append(h)
                        seen.add(pid)
                        receipt_times[pid] = received
                    else:
                        remaining.append((h, received))
                reports = remaining
                outcomes = self.members.heartbeat_batch(
                    batch, relay=relay, receipt_time=receipt_times
                )
                results.update(outcomes)
                accepted = [pid for pid, out in outcomes.items() if out.status == D.OK]
                if accepted:
                    claimed = self.members.claim_renewals(accepted)
                    self.members.keepalive_claimed(claimed)
        self.detect_session_loss()
        return results

    def recover_pending(self):
        """Recover only pending, still-fresh decisions; claimed decisions are terminal."""
        if self.renewal_mode == "r1":
            return []  # Fresh authenticated drain + exact stored lease only.
        rows, _ = self.members.store.range_prefix(self.members.p.key("heartbeat/"))
        pids = [
            M.HEARTBEAT_RECEIPT.decode(r.value)["participant_id"]
            for r in rows
            if M.HEARTBEAT_RECEIPT.decode(r.value)["renewal_state"] == "pending"
        ]
        renewed = []
        for start in range(0, len(pids), 9):
            claimed = self.members.claim_renewals(pids[start : start + 9])
            renewed.extend(self.members.keepalive_claimed(claimed))
        return renewed

    def stop(self):
        self._stopped = True
        for aggregator in self.aggregators.values():
            aggregator.stop()
        self._pending.clear()

    def detect_session_loss(self):
        """Compatibility sweep; schedulers can yield using the page API instead."""
        results = {}
        cursor = None
        while True:
            page, cursor = self.detect_session_loss_page(cursor)
            results.update(page)
            if cursor is None:
                return results

    def detect_session_loss_page(
        self, cursor: LossScanCursor | None = None, limit: int = 100
    ) -> tuple[dict[str, T.Outcome], LossScanCursor | None]:
        """Inspect at most limit participants; None starts/finishes a sweep.

        Participant and session reads share the first page's revision. Fencing
        still uses fence_lost's current-state exact compares (T-04.C). Store
        errors, including compaction, propagate: discard the hint and explicitly
        start a new sweep after compaction; never silently change its revision.
        """
        # [DECISION] Cap each scheduling unit at 100 participant rows, including
        # non-live rows, plus at most one session read/fence attempt per row.
        # The cursor is a local hint, not persisted authority or a wire record.
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("loss scan limit must be an integer in [1, 100]")
        prefix = self.members.p.key("part/")
        end = prefix_end(prefix.encode())
        if cursor is not None and (
            not isinstance(cursor, LossScanCursor)
            or cursor.prefix != prefix
            or type(cursor.revision) is not int
            or cursor.revision <= 0
            or not isinstance(cursor.next_key, str)
            or not cursor.next_key.startswith(prefix)
            or cursor.next_key.encode() >= end
        ):
            raise ValueError("invalid loss scan cursor for this partition")
        revision = 0 if cursor is None else cursor.revision
        rows, header_revision, more, _ = self.members.store.range(
            prefix if cursor is None else cursor.next_key,
            end,
            revision=revision,
            limit=limit,
        )
        if cursor is None:
            revision = header_revision
        results = {}
        for row in rows:
            part = M.PARTICIPANT_RECORD.decode(row.value)
            if part["status"] != "live":
                continue
            pid = part["participant_id"]
            sess, _ = self.members.store.get(
                self.members.p.key(S.rest("sess", pid)), revision=revision
            )
            if sess is None:
                results[pid] = self.members.fence_lost(pid, part["incarnation"])
        next_cursor = (
            LossScanCursor(prefix, revision, rows[-1].key + "\x00")
            if more and rows
            else None
        )
        return results, next_cursor
