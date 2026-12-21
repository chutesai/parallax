"""Partition routing and T1-owned partition fence snapshots (contract_draft.md).

SS-1 callers use the same KV methods. A bound view supplies unambiguous leases,
watches, and revision(). EtcdControlStore is composed, never subclassed: its
cluster pinning, quarantine and UNKNOWN_COMMIT behavior remain intact.
"""
from __future__ import annotations

from dataclasses import dataclass

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D
from . import schema as S, txn as T
from .client import Cmp, Delete, EtcdControlStore, Get, Put, prefix_end
from .registry import CLUSTER_MAP

# Contract C-RC2-29 is a format cap, not a run tuning parameter.
MAX_FENCE_SNAPSHOT_BYTES = 1 << 20


def _binding(detail):
    raise DynError(D.REFUSED_BINDING, detail)


class PartitionRouter:
    # [RULING-PENDING T-1] Deployment load threshold is a plan parameter;
    # construction and partition routing are unconditional.
    def __init__(self, cluster_map: dict, *, run_object: dict, route_spec=None, run_object_env=None,
                 supported_run_versions=(1,), genesis_plan=None):
        self.ro = S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(run_object))
        if self.ro['v'] not in supported_run_versions:
            _binding('unsupported router RunObject version')
        record = CLUSTER_MAP.decode(CLUSTER_MAP.encode(cluster_map))
        if record['run_id'] != self.ro['run_id']:
            raise DynError(D.WRONG_RUN, 'router map differs from sealed run')
        self.route_spec = None if route_spec is None else cbor.decode(cbor.encode(route_spec))
        route_spec = self.route_spec
        self.run_object_env = run_object_env
        self.genesis_plan = genesis_plan
        self._cluster_geneses = ({} if genesis_plan is None else {key: cbor.decode(cbor.encode(value))
                                 for key, value in genesis_plan.cluster_geneses.items()})
        if route_spec is not None:
            from .genesis import verify_route_spec
            verify_route_spec(self.ro, route_spec)
        if self.ro['v'] == 2:
            from .genesis import verify_cluster_map, verify_route_spec
            if route_spec is None:
                _binding('v2 router requires sealed routes')
            # Keep the schema steward's exact-cover and version boundaries.
            verify_route_spec(self.ro, route_spec)
            verify_cluster_map(record, self.ro, route_spec)
            if record['generation'] != self.ro['route_generation']:
                _binding('map/route generation mismatch')
        self.cluster_map = record
        lim = self.ro['limits']
        if not lim['rpc_query_deadline_ms'] or not lim['member_api_deadline_ms']:
            raise DynError(D.REFUSED_LIMIT, 'router requires nonzero sealed API deadlines')
        self._stores = {e['cluster_id']: EtcdControlStore(e['endpoints'],
            timeout=lim['rpc_query_deadline_ms']/1000,
            member_api_timeout=lim['member_api_deadline_ms']/1000,
            expected_cluster_id=e['cluster_id']) for e in record['clusters']}
        self._routes = {S.Partition(record['run_id'], r['domain'], r['partition']): r['cluster_id']
                        for r in record['routes']}
        self.partitions = tuple(self._routes)

    @classmethod
    def from_plan(cls, plan):
        """Consume genesis.verify_plan's authenticated per-cluster closure."""
        from .genesis import GenesisPlan
        if not isinstance(plan, GenesisPlan) or plan.cluster_map is None:
            _binding('verified routed GenesisPlan required')
        return cls(plan.cluster_map, run_object=plan.run_object, route_spec=plan.route_spec,
                   run_object_env=plan.run_object_env, supported_run_versions=(plan.run_object['v'],),
                   genesis_plan=plan)

    def election(self, partition, service, **kwargs):
        """Use one mapped lease store and the authenticated policy version."""
        from .lease import Election
        store = self.for_partition(partition)
        if self.ro['v'] == 2:
            self._authenticated_run()
            bootstrap = kwargs.get('bootstrap_genesis')
            if bootstrap is not None:
                plan = self.genesis_plan
                home = self.cluster_for(partition)
                if (plan is None or S.RUN_OBJECTS.encode(plan.run_object) != S.RUN_OBJECTS.encode(self.ro)
                        or plan.run_object_env != self.run_object_env
                        or bootstrap != self._cluster_geneses.get(home)):
                    _binding('bootstrap election requires the authenticated genesis of this home')
        versions = kwargs.pop('supported_policy_versions', (self.ro['v'],))
        if tuple(versions) != (self.ro['v'],):
            raise DynError(D.REFUSED_POLICY, 'election policy version differs from routed run')
        election = Election(store, partition, service, binding=S.binding_of(self.ro),
                            supported_policy_versions=versions, **kwargs)
        if self.ro['v'] == 2:
            candidate = election.candidate_guard
            home = PublicationHome(self, store)
            def routed_candidate(tx, reads):
                home._transaction_base(reads, tx=tx)
                if candidate is not None:
                    candidate(tx, reads)
            election.candidate_guard = routed_candidate
            election.candidate_reads = tuple(dict.fromkeys((*election.candidate_reads,
                                                           'lineage', 'genesis', 'policy', 'route')))
        return election

    def _authenticated_run(self):
        # Signature/chain verification belongs to verify_plan/HeadAcceptor.
        # Require the exact envelope those boundaries authenticated here.
        from mesh.wire import envelope
        if (self.run_object_env is None or
                envelope.open_envelope(self.run_object_env)['body'] != S.RUN_OBJECTS.encode(self.ro)):
            _binding('router requires the exact authenticated RunObject envelope')
        if self.ro['v'] == 2:
            from .genesis import verify_route_spec, verify_cluster_map
            if self.genesis_plan is None:
                _binding('v2 authority requires the verified per-cluster GenesisPlan factory')
            verify_route_spec(self.ro, self.route_spec)
            verify_cluster_map(self.cluster_map, self.ro, self.route_spec)

    def member_proxy(self, cluster_id, *, identities, role_cert_live):
        from .member_proxy import MemberAPIProxy
        if self.ro['v'] == 2:
            self._authenticated_run()
        if cluster_id not in self._stores:
            _binding('member target is outside the sealed cluster map')
        p = S.Partition(self.ro['run_id'], 'services')
        return MemberAPIProxy(self._stores[cluster_id], self.for_partition(p), p,
            S.lineage_binding(**S.binding_of(self.ro)), run_object=self.ro,
            supported_run_versions=(self.ro['v'],), identities=identities, role_cert_live=role_cert_live,
            authority_home=PublicationHome(self, self.for_partition(p)))

    def publication_home(self, partition):
        """E/F factory; receipt and effect rows remain in the caller's one CAS."""
        if partition.domain not in ('ownership', 'placement'):
            _binding('publication home must be an ownership or placement partition')
        return PublicationHome(self, self.for_partition(partition))

    def for_partition(self, partition: S.Partition) -> 'PartitionStore':
        if partition not in self._routes:
            _binding(f'unmapped partition {partition.prefix}')
        return PartitionStore(self, partition)

    def cluster_for(self, partition: S.Partition) -> int:
        self.for_partition(partition)
        return self._routes[partition]

    def _partition(self, key) -> S.Partition:
        if not isinstance(key, str):
            _binding('control key must be text')
        pieces = key.split('/', 4)
        if len(pieces) != 5 or pieces[0]:
            _binding('a routed operation needs an explicit run/domain/partition prefix')
        try:
            p = S.Partition(pieces[1], pieces[2], pieces[3])
        except ValueError as exc:
            _binding(str(exc))
        self.for_partition(p)
        return p

    def _span(self, key, range_end=None) -> S.Partition:
        p = self._partition(key)
        if range_end is not None:
            end = range_end.encode() if isinstance(range_end, str) else range_end
            if (not isinstance(end, bytes) or end <= key.encode()
                    or end > prefix_end(p.prefix.encode())):
                _binding('range escapes its source partition')
        return p

    def _one(self, parts):
        parts = set(parts)
        if len(parts) != 1:
            _binding('one operation must name exactly one partition')
        return parts.pop()

    def get(self, key, *, revision=0):
        p = self._partition(key)
        return self._stores[self._routes[p]].get(key, revision=revision)

    def get_many(self, keys, *, revision=0):
        keys = tuple(keys)
        p = self._one(self._partition(k) for k in keys)
        store = self._stores[self._routes[p]]
        return store.get_many(keys, revision=revision) if revision else store.get_many(keys)

    def range(self, key, range_end=None, **kwargs):
        p = self._span(key, range_end)
        return self._stores[self._routes[p]].range(key, range_end, **kwargs)

    def range_prefix(self, prefix, *, revision=0, page=500):
        p = self._span(prefix, prefix_end(prefix.encode()))
        return self._stores[self._routes[p]].range_prefix(prefix, revision=revision, page=page)

    def txn(self, compares, success, failure=()):
        compares, success, failure = tuple(compares), tuple(success), tuple(failure)
        parts = []
        for cmp in compares:
            if not isinstance(cmp, Cmp):
                _binding('unknown compare')
            parts.append(self._partition(cmp.key))
        for op in (*success, *failure):
            if not isinstance(op, (Put, Get, Delete)):
                _binding('unknown transaction operation')
            parts.append(self._span(op.key, getattr(op, 'range_end', None)))
        p = self._one(parts)
        return self._stores[self._routes[p]].txn(compares, success, failure)

    def revision(self, partition=None):
        if partition is None:
            _binding('revision() requires a partition-bound view; no global revision exists')
        return self.for_partition(partition).revision()

    def close(self):
        for store in self._stores.values():
            store.close()


class PartitionStore:
    """ControlStore facade for one P; all key operations retain partition checks."""
    def __init__(self, router, partition):
        self.router, self.p = router, partition
        self._store = router._stores[router._routes[partition]]

    @property
    def cluster_id(self):
        return self._store.cluster_id

    @property
    def endpoints(self):
        return list(self._store.endpoints)

    @property
    def stats(self):
        return self._store.stats

    def _check(self, key, range_end=None):
        if self.router._span(key, range_end) != self.p:
            _binding('key outside bound partition')

    def get(self, key, *, revision=0):
        self._check(key)
        return self.router.get(key, revision=revision)

    def get_many(self, keys, *, revision=0):
        keys = tuple(keys)
        for key in keys:
            self._check(key)
        if keys:
            return self.router.get_many(keys, revision=revision)
        if revision:
            return self._store.get_many((), revision=revision)
        return {}, self.revision()

    def range(self, key, range_end=None, **kwargs):
        self._check(key, range_end)
        return self.router.range(key, range_end, **kwargs)

    def range_prefix(self, prefix, *, revision=0, page=500):
        self._check(prefix, prefix_end(prefix.encode()))
        return self.router.range_prefix(prefix, revision=revision, page=page)

    def txn(self, compares, success, failure=()):
        compares, success, failure = tuple(compares), tuple(success), tuple(failure)
        for op in (*compares, *success, *failure):
            self._check(op.key, getattr(op, 'range_end', None))
        # Empty read-only Txn is still scoped by this view.
        if not (compares or success or failure):
            return self._store.txn((), ())
        return self.router.txn(compares, success, failure)

    def revision(self):
        return self._store.revision()

    def set_endpoints(self, endpoints):
        # This only changes endpoint hints for the SAME pinned cluster. The
        # underlying client verifies identity before sending any mutation.
        self._store.set_endpoints(endpoints)

    def lease_grant(self, ttl_s):
        return self._store.lease_grant(ttl_s)

    def lease_ttl(self, lease_id):
        return self._store.lease_ttl(lease_id)

    def lease_keepalive_once(self, lease_id):
        return self._store.lease_keepalive_once(lease_id)

    def lease_revoke(self, lease_id):
        return self._store.lease_revoke(lease_id)

    @property
    def request_context(self):
        return self._store.request_context

    def request_cancellation(self, cancelled):
        return self._store.request_cancellation(cancelled)

    def request_deadline(self, deadline):
        return self._store.request_deadline(deadline)

    def watch(self, prefix, start_revision, **kwargs):
        self._check(prefix, prefix_end(prefix.encode()))
        return self._store.watch(prefix, start_revision, **kwargs)

    def member_list(self, **kwargs):
        return self._store.member_list(**kwargs)

    def status(self, endpoint):
        if endpoint not in self.endpoints:
            _binding('status endpoint outside pinned cluster')
        return self._store.status(endpoint)

    def close(self):
        # Router owns the shared cluster clients; closing a view is harmless.
        pass


@dataclass(frozen=True)
class PublicationHome:
    router: PartitionRouter
    store: PartitionStore

    @property
    def partition(self):
        return self.store.p

    def transaction(self, reads, guard, *, service):
        """Pin current home, route, policy, genesis and E in the effect transaction.

        E adds its own/auth/term/fence/receipt conjuncts to this same builder.
        This helper never interprets a cross-home receipt as local authority.
        """
        return self._transaction_base(reads).leader(guard, service=service)

    def _transaction_base(self, reads, *, tx=None):
        p, ro = self.partition, self.router.ro
        if reads.partition != p:
            _binding('publication reads belong to another home')
        line, gen, route = (reads.get(k) for k in ('lineage', 'genesis', 'route'))
        if line is None or line.value != S.LINEAGE_BINDING.encode(S.lineage_binding(**S.binding_of(ro))):
            raise DynError(D.WRONG_RUN, 'publication lineage differs')
        if gen is None or route is None:
            _binding('publication home lacks genesis/route')
        genesis, routing = S.GENESIS_INSTALL.decode(gen.value), S.ROUTE_RECORD.decode(route.value)
        policy_row = reads.get('policy')
        if policy_row is None:
            _binding('publication home lacks policy')
        policy = S.POLICY_COPIES.decode(policy_row.value)
        if (S.binding_of(genesis) != S.binding_of(ro) or genesis['state'] != 'COMPLETE'
                or genesis['route_generation'] != ro['route_generation']
                or routing['route_generation'] != ro['route_generation']
                or routing['run_object_cid'] != genesis['run_object_cid']
                or policy['run_object_cid'] != genesis['run_object_cid'] or policy['v'] != ro['v']):
            _binding('publication genesis/policy/route closure differs')
        if self.router.run_object_env is not None or ro['v'] == 2:
            self.router._authenticated_run()
            S.validate_policy_binding(policy, ro, self.router.run_object_env)
        if self.router.route_spec is not None:
            expected = next(e for e in self.router.route_spec
                            if (e['domain'], e['partition']) == (p.domain, p.partition))
            if any(routing[k] != v for k, v in expected.items()):
                _binding('publication route differs from sealed map')
        elif ro['v'] == 1:
            # A v1 home is the singleton sealed route; draft extra partitions
            # remain routing fixtures and cannot become publication authority.
            if (p.partition != '0' or routing['domain'] != p.domain or
                    routing['partition'] != p.partition or routing['ranges'] != [0]):
                _binding('v1 publication requires its singleton home route')
            self._verify_v1_route(routing)
        tx = T.Txn(p, max_ops=ro['limits']['max_txn_ops']) if tx is None else tx
        tx.lineage(S.lineage_binding(**S.binding_of(ro)))
        tx.policy(policy_row, supported_versions=(ro['v'],)).row('genesis', gen).enabled(route)
        return tx

    def _verify_v1_route(self, routing):
        # Reconstruct the v1 singleton cover with its committed enablement.
        # All routes cite the same complete-cover digest; enabled is per-home.
        ro = self.router.ro
        routes = S.route_spec(ro['route_generation'], [(d, '0', [0]) for d in S.DOMAINS])
        from .genesis import verify_route_spec
        verify_route_spec(ro, routes)
        expected = next(e for e in routes if e['domain'] == self.partition.domain)
        if any(routing[k] != v for k, v in expected.items()):
            _binding('v1 publication route commitment differs')


@dataclass(frozen=True)
class FenceSnapshotExport:
    shards: dict[tuple[str, str], bytes]
    descriptors: list[dict]
    source_entries: list[dict]

    @property
    def bundle(self):
        """C-RC2-42.3 digest preimage: canonical FenceShardBundle array."""
        raw = cbor.encode(self.descriptors)
        if len(raw) > MAX_FENCE_SNAPSHOT_BYTES:
            raise DynError(D.SIZE_LIMIT, 'fence bundle exceeds 1 MiB')
        return raw

    def head_fields(self):
        return {'fence_snapshot_cid': ids.cid(self.bundle)}

    def write_to(self, sink):
        bundle = self.bundle
        for raw in self.shards.values():
            sink.put(ids.cid(raw), raw)
        sink.put(ids.cid(bundle), bundle)


def export_fence_snapshots(router: PartitionRouter, binding: dict) -> FenceSnapshotExport:
    """R1 writer API, draft T1-FENCE-EXPORT-01. No invented run revision."""
    from .members import FENCE_RECORD

    binding_bytes = S.LINEAGE_BINDING.encode(binding)
    if S.binding_of(binding) != S.binding_of(router.ro):
        raise DynError(D.WRONG_RUN, 'snapshot binding differs from run')
    shards, descriptors, sources = {}, [], []
    for p in router.partitions:
        store = router.for_partition(p)
        rows, rev = store.range_prefix(p.prefix)
        line = next((r for r in rows if r.key == p.key('lineage')), None)
        if line is None or line.value != binding_bytes:
            raise DynError(D.WRONG_RUN, f'no matching lineage for {p.label}')
        elems = []
        for row in rows:
            suffix = p.suffix_of(row.key)
            if suffix.startswith('fence/'):
                fence = FENCE_RECORD.decode(row.value)
                if suffix != S.rest('fence', fence['participant_id'], fence['incarnation']):
                    raise DynError(D.RECORD_REJECTED, 'fence path differs from record')
                elems.append(dict(domain=p.domain, partition=p.partition, k=suffix, row=row.value))
        elems = cbor.sorted_iarray(elems, ('domain', 'partition', 'k'))
        raw = S.snapshot_bytes(elems)
        if len(raw) > MAX_FENCE_SNAPSHOT_BYTES:
            raise DynError(D.SIZE_LIMIT, f'{p.label} fence snapshot exceeds 1 MiB')
        shards[p.domain, p.partition] = raw
        descriptors.append(dict(domain=p.domain, partition=p.partition,
            cid=ids.cid(raw), digest=ids.sha256(raw), count=len(elems), byte_length=len(raw)))
        sources.append(dict(domain=p.domain, partition=p.partition, lineage_id=binding['lineage_id'],
                            revision=rev, digest=ids.sha256(raw)))
    export = FenceSnapshotExport(shards, cbor.sorted_iarray(descriptors, ('domain', 'partition')),
        cbor.sorted_iarray(sources, ('domain', 'partition', 'lineage_id')))
    export.bundle  # enforce the format cap before returning an export
    return export


def verify_fence_snapshots(head_fields, fetch, *, partitions):
    """R1 reader API, draft T1-FENCE-READ-01; receiver needs no etcd access."""
    from .members import FENCE_RECORD

    bundle_cid = head_fields.get('fence_snapshot_cid')
    if not ids.is_cid(bundle_cid):
        raise DynError(D.RECORD_REJECTED, 'head lacks fence bundle CID')
    bundle = fetch(bundle_cid)
    if not isinstance(bundle, bytes):
        raise DynError(D.RECORD_REJECTED, 'missing fence bundle')
    if len(bundle) > MAX_FENCE_SNAPSHOT_BYTES:
        raise DynError(D.SIZE_LIMIT, 'fence bundle exceeds 1 MiB')
    if ids.cid(bundle) != bundle_cid:
        raise DynError(D.REFUSED_DIGEST, 'fence bundle commitment mismatch')
    try:
        descriptors = cbor.decode(bundle, max_size=MAX_FENCE_SNAPSHOT_BYTES)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, str(exc)) from None
    if not isinstance(descriptors, list):
        raise DynError(D.RECORD_REJECTED, 'fence bundle must be a descriptor array')
    fields = {'domain', 'partition', 'cid', 'digest', 'count', 'byte_length'}
    for d in descriptors:
        if (not isinstance(d, dict) or set(d) != fields or not isinstance(d['domain'], str)
                or not isinstance(d['partition'], str)
                or not ids.is_cid(d['cid']) or not isinstance(d['digest'], bytes) or len(d['digest']) != 32
                or any(type(d[k]) is not int or not 0 <= d[k] < 1 << 64 for k in ('count', 'byte_length'))):
            raise DynError(D.RECORD_REJECTED, 'invalid fence descriptor')
    try:
        cbor.check_iarray(descriptors, ('domain', 'partition'))
    except cbor.CanonicalError:
        raise DynError(D.RECORD_REJECTED, 'unordered or duplicate fence descriptors') from None
    partitions = tuple(partitions)
    allowed = {(p.domain, p.partition) for p in partitions}
    if (not partitions or len(allowed) != len(partitions)
            or len({p.run_id for p in partitions}) != 1):
        raise DynError(D.WRONG_RUN, 'fence partition cover must name exactly one run without duplicates')
    if {(d['domain'], d['partition']) for d in descriptors} != allowed:
        raise DynError(D.RECORD_REJECTED, 'head must list exactly the configured fence partitions')
    result = {}
    for d in descriptors:
        if d['byte_length'] > MAX_FENCE_SNAPSHOT_BYTES:
            raise DynError(D.SIZE_LIMIT, 'fence shard exceeds 1 MiB')
        raw = fetch(d['cid'])
        if not isinstance(raw, bytes):
            raise DynError(D.RECORD_REJECTED, 'missing fence shard')
        if len(raw) > MAX_FENCE_SNAPSHOT_BYTES:
            raise DynError(D.SIZE_LIMIT, 'fetched fence shard exceeds 1 MiB')
        if ids.cid(raw) != d['cid'] or ids.sha256(raw) != d['digest']:
            raise DynError(D.REFUSED_DIGEST, 'fence shard commitment mismatch')
        try:
            elems = cbor.decode(raw, max_size=MAX_FENCE_SNAPSHOT_BYTES)
            if not isinstance(elems, list):
                raise DynError(D.RECORD_REJECTED, 'fence shard must be an array')
            # The schema helper enforces B3.12.1 shape and canonical row bytes.
            S.snapshot_bytes(elems)
        except cbor.CanonicalError as exc:
            raise DynError(exc.status, str(exc)) from None
        if len(elems) != d['count'] or len(raw) != d['byte_length']:
            raise DynError(D.RECORD_REJECTED, 'fence shard count/size mismatch')
        for e in elems:
            if ((e['domain'], e['partition']) != (d['domain'], d['partition'])
                    or not e['k'].startswith('fence/')):
                raise DynError(D.RECORD_REJECTED, 'fence shard partition/key mismatch')
            fence = FENCE_RECORD.decode(e['row'])
            if e['k'] != S.rest('fence', fence['participant_id'], fence['incarnation']):
                raise DynError(D.RECORD_REJECTED, 'fence path differs from record')
        result[d['domain'], d['partition']] = elems
    return result


@dataclass(frozen=True)
class RoutedCut:
    """Per-partition cuts; revisions are meaningful only with their routed cluster."""
    combined: bytes
    source_vector: bytes
    fences: FenceSnapshotExport


def export_routed_cut(router, binding):
    """Read every partition once; derive sources AND fence shards from those rows.

    The head steward must import this entire closure before citing it. Calling
    this function alone does not authenticate a head or grant renewal authority.
    """
    from .members import FENCE_RECORD
    if S.binding_of(binding) != S.binding_of(router.ro):
        raise DynError(D.WRONG_RUN, 'routed cut is for another run')
    combined, sources, shards, descriptors = [], [], {}, []
    policy_cut = None
    for p in router.partitions:
        rows, revision = router.for_partition(p).range_prefix(p.prefix)
        values = {p.suffix_of(r.key): r.value for r in rows}
        if values.get('lineage') != S.LINEAGE_BINDING.encode(binding):
            raise DynError(D.WRONG_RUN, 'routed cut lineage differs')
        if 'genesis' not in values or 'route' not in values or 'policy' not in values:
            _binding('routed cut lacks genesis/route/policy closure')
        gen = S.GENESIS_INSTALL.decode(values['genesis'])
        route = S.ROUTE_RECORD.decode(values['route'])
        policy = S.POLICY_COPIES.decode(values['policy'])
        if policy_cut is None:
            policy_cut = values['policy']
        elif policy_cut != values['policy']:
            _binding('routed cut mixes policy generations or bytes')
        if (S.binding_of(gen) != S.binding_of(binding) or gen['state'] != 'COMPLETE'
                or gen['route_generation'] != router.ro['route_generation']
                or route['run_object_cid'] != gen['run_object_cid']
                or policy['run_object_cid'] != gen['run_object_cid']
                or (route['domain'], route['partition']) != (p.domain, p.partition)
                or route['route_generation'] != router.ro['route_generation']):
            _binding('routed cut genesis/route/policy differs')
        if router.ro['v'] == 2:
            if router.run_object_env is None:
                _binding('v2 routed cut requires the authenticated RunObject envelope')
            S.validate_policy_binding(policy, router.ro, router.run_object_env)
            sealed = next(e for e in router.route_spec if (e['domain'], e['partition']) == (p.domain, p.partition))
            if any(route[k] != v for k, v in sealed.items()):
                _binding('cut route differs from sealed routes')
        from .heads import (SNAPSHOT_SOURCES, READ_SOURCE_PREFIXES, READ_SOURCE_KEYS, V2_EFFECT_SOURCE_PREFIXES,
            cpu_retirement_source, cpu_r1_export, services_replay_source, head_source_key_included,
            grant_shard_counters_source_included,
            legacy_grants_cut_enabled, legacy_grants_archive_scan_required,
            legacy_grants_fenced_subjects, legacy_grants_retained_window,
            legacy_grants_retained_complete_qs, legacy_grants_row_included)
        from . import learner_tier as _LT, validator_set as _VS
        learner_tier_on = _LT.is_enabled(policy)
        legacy_grants = legacy_grants_cut_enabled(policy)
        preserve_training = legacy_grants_archive_scan_required(policy) if legacy_grants else False
        retained_results: set[str] = set()
        retained_complete_qs: set[str] = set()
        if legacy_grants and not learner_tier_on and p.domain == 'grants':
            fenced = legacy_grants_fenced_subjects(values)
            retained_results = legacy_grants_retained_window(policy, values, fenced)
            retained_complete_qs, _ = legacy_grants_retained_complete_qs(values, retained_results)
        def included(k):
            if legacy_grants and not learner_tier_on and p.domain == 'grants' and not legacy_grants_row_included(
                    k, values[k],
                    retained_result_keys=retained_results,
                    retained_complete_qs=retained_complete_qs,
                    preserve_training_archives=preserve_training):
                return False
            if learner_tier_on:
                return head_source_key_included(
                    policy,
                    p.domain,
                    k,
                    version=router.ro['v'],
                    cpu_r1=cpu_r1_export(policy),
                    sharded=True,
                    raw=values[k],
                    include_relay_extra=True,
                )
            return (k in {'lineage', 'genesis', 'route', 'policy'} or
                    any(p.domain in domains and k.startswith(prefix) for domains, prefix in SNAPSHOT_SOURCES.values()) or
                    k in READ_SOURCE_KEYS.get(p.domain, ()) or
                    grant_shard_counters_source_included(policy, p.domain, k) or
                    _VS.cut_exports(policy, p.domain, k) or
                    k.startswith(READ_SOURCE_PREFIXES.get(p.domain, ())) or
                    router.ro['v'] == 2 and (k.startswith(V2_EFFECT_SOURCE_PREFIXES.get(p.domain, ())) or
                        services_replay_source(p.domain, k, values[k])) or
                    cpu_r1_export(policy) and cpu_retirement_source(p.domain, k, values[k]) or
                    (p.domain == 'relays' and k.startswith(('relay/', 'relay-auth/', 'relay-sess/', 'op/', 'replay/'))))
        elems = cbor.sorted_iarray([dict(domain=p.domain, partition=p.partition, k=k, row=v)
            for k, v in values.items() if included(k)], ('domain', 'partition', 'k'))
        raw = S.snapshot_bytes(elems)
        if len(raw) > MAX_FENCE_SNAPSHOT_BYTES:
            raise DynError(D.SIZE_LIMIT, 'partition cut exceeds 1 MiB')
        combined.extend(elems)
        sources.append(dict(domain=p.domain, partition=p.partition, lineage_id=binding['lineage_id'],
                            revision=revision, digest=ids.sha256(raw)))
        fences = [e for e in elems if e['k'].startswith('fence/')]
        for e in fences:
            fence = FENCE_RECORD.decode(e['row'])
            if e['k'] != S.rest('fence', fence['participant_id'], fence['incarnation']):
                _binding('cut fence key differs from its row')
        shard = S.snapshot_bytes(fences)
        shards[p.domain, p.partition] = shard
        descriptors.append(dict(domain=p.domain, partition=p.partition, cid=ids.cid(shard),
            digest=ids.sha256(shard), count=len(fences), byte_length=len(shard)))
    sources = cbor.sorted_iarray(sources, ('domain', 'partition', 'lineage_id'))
    fences = FenceSnapshotExport(shards, cbor.sorted_iarray(descriptors, ('domain', 'partition')), sources)
    fences.bundle
    return RoutedCut(S.snapshot_bytes(cbor.sorted_iarray(combined, ('domain', 'partition', 'k'))),
                     S.source_vector_bytes(sources), fences)


def verify_accepted_fences(accepted, fetch, *, partitions, previous=None):
    """Validate both current and previous adopted cuts with structured failures."""
    try:
        return _verify_accepted_fences(accepted, fetch, partitions=partitions, previous=previous)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, str(exc)) from None
    except (KeyError, ValueError, TypeError) as exc:
        raise DynError(D.RECORD_REJECTED, 'malformed fence closure: '+str(exc)) from None


def verify_fence_cut_monotonicity(accepted, sources, previous, previous_sources, *, expected):
    """Enforce exact head/policy/source monotonicity and fork checks against a verified previous cut."""
    from .heads import Accepted
    head = accepted.head
    if type(previous) is not Accepted or S.binding_of(previous.head) != S.binding_of(head):
        raise DynError(D.WRONG_RUN, 'previous fence head is for another run')
    if previous.head['run_object_cid'] != head['run_object_cid']:
        _binding('previous fence cut belongs to another RunObject')
    if (accepted.policy['term'] < previous.policy['term'] or head['seq'] < previous.head['seq']
            or accepted.policy['policy_seq'] < previous.policy['policy_seq']
            or not set(previous.policy['packages_revoked']) <= set(accepted.policy['packages_revoked'])):
        raise DynError(D.SEQ_REGRESSION, 'fence head term/sequence regressed')
    if (accepted.policy['policy_seq'] == previous.policy['policy_seq']
            and accepted.policy != previous.policy):
        raise DynError(D.PAYLOAD_FORK, 'one policy sequence names different adopted bytes')
    if head['seq'] == previous.head['seq'] and accepted.head_cid != previous.head_cid:
        raise DynError(D.PAYLOAD_FORK, 'same head sequence has conflicting fences')
    if set(previous_sources) != expected:
        _binding('previous fence source cover differs')
    for source in sources:
        before = previous_sources[source['domain'], source['partition']]
        if (source['revision'] < before['revision'] or
                (source['revision'] == before['revision'] and source['digest'] != before['digest'])):
            raise DynError(D.SEQ_REGRESSION, 'stale or conflicting fence source cut')


def _verify_accepted_fences(accepted, fetch, *, partitions, previous=None):
    """Liveness reader: require a HeadAcceptor result and its entire same-cut closure.

    ``previous`` is the last accepted fence head; source revisions and head term
    cannot regress. Freshness/adoption and durable floors remain HeadAcceptor's
    authority. Missing sharded schema mounts fail closed here.
    """
    from .heads import Accepted
    from .genesis import verify_route_spec, verify_cluster_map
    from mesh.wire import envelope
    if type(accepted) is not Accepted:
        raise DynError(D.REFUSED_AUTH, 'HeadAcceptor result required')
    head = S.CONTROL_HEAD.validate(accepted.head)
    if (ids.cid(accepted.head_env) != accepted.head_cid
            or envelope.open_envelope(accepted.head_env)['body'] != S.CONTROL_HEAD.encode(head)):
        raise DynError(D.REFUSED_DIGEST, 'accepted head changed')
    ro = S.RUN_OBJECTS.validate(accepted.run_object)
    if ro['v'] != 2 or S.binding_of(head) != S.binding_of(ro):
        _binding('authenticated v2 run/head binding required')
    parts = tuple(partitions)
    if any(p.run_id != ro['run_id'] for p in parts):
        raise DynError(D.WRONG_RUN, 'fence partition is for another run')

    def blob(cid):
        raw = fetch(cid)
        if not isinstance(raw, bytes):
            raise DynError(D.RETRY_UNAVAILABLE, 'fence closure object missing')
        if len(raw) > MAX_FENCE_SNAPSHOT_BYTES:
            raise DynError(D.SIZE_LIMIT, 'fence closure object exceeds 1 MiB')
        if ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST, 'fence closure CID differs')
        return raw

    run_env = blob(head['run_object_cid'])
    if envelope.open_envelope(run_env)['body'] != S.RUN_OBJECTS.encode(ro):
        _binding('accepted RunObject differs from cited bytes')
    policy_bytes = blob(head['policy_cid'])
    if policy_bytes != S.POLICY_COPIES.encode(accepted.policy):
        _binding('accepted policy differs from cited bytes')
    S.validate_policy_binding(accepted.policy, ro, run_env)
    routes = cbor.decode(blob(ro['route_map_cid']))
    verify_route_spec(ro, routes)
    mapping = verify_cluster_map(cbor.decode(blob(ro['cluster_map_cid'])), ro, routes)
    expected = {(e['domain'], e['partition']) for e in mapping['routes']}
    if len(parts) != len(expected) or {(p.domain, p.partition) for p in parts} != expected:
        _binding('fence reader partition cover differs from sealed routes')
    bundle = S.HEAD_BUNDLE.decode(blob(head['head_bundle_cid']))
    if (bundle['seq'] != head['seq'] or bundle['coherent_policy_generation'] != accepted.policy['policy_seq']
            or bundle['snapshot_commitments'] != {k: head[k] for k in bundle['snapshot_commitments']}
            or any(bundle['snapshot_commitments'][k] != head[k] for k in S.SNAPSHOT_FIELDS)):
        _binding('mixed head/fence bundle')
    sources = cbor.decode(blob(bundle['source_vector_cid']))
    S.source_vector_bytes(sources)
    if (len(sources) != len(expected) or {(s['domain'], s['partition']) for s in sources} != expected
            or any(s['lineage_id'] != ro['lineage_id'] or s['revision'] <= 0 for s in sources)):
        _binding('source vector has a gap or wrong lineage')
    if previous is not None:
        if type(previous) is not Accepted or S.binding_of(previous.head) != S.binding_of(head):
            raise DynError(D.WRONG_RUN, 'previous fence head is for another run')
        # Validate the previous closure too: a dict comprehension must never
        # hide duplicate sources, wrong lineage, policy bytes or forked cuts.
        verify_accepted_fences(previous, fetch, partitions=parts)
        old_bundle = S.HEAD_BUNDLE.decode(blob(previous.head['head_bundle_cid']))
        old = {(e['domain'], e['partition']): e for e in cbor.decode(blob(old_bundle['source_vector_cid']))}
        verify_fence_cut_monotonicity(accepted, sources, previous, old, expected=expected)
    combined = cbor.decode(blob(bundle['snapshot_cid']))
    S.snapshot_bytes(combined)
    if len(combined) != bundle['snapshot_count']:
        _binding('fence source snapshot count differs')
    if any((e['domain'], e['partition']) not in expected for e in combined):
        _binding('fence source snapshot includes an unmapped partition')
    fence_value = cbor.decode(blob(head['fence_snapshot_cid']))
    descriptor_fields = {'domain','partition','cid','digest','count','byte_length'}
    descriptor_bundle = (type(fence_value) is list and bool(fence_value)
        and all(type(e) is dict and set(e) == descriptor_fields for e in fence_value))
    if 'cluster_geneses_cid' not in ro and not descriptor_bundle:
        # The signed singleton v2 profile uses original flat snapshots. It is
        # not the routed descriptor-bundle representation. Authenticate its
        # complete six-partition source cover and EVERY cited snapshot with
        # the same owning validator used by HeadAcceptor; an empty array alone
        # can never establish fence absence.
        from .heads import SNAPSHOT_SOURCES,validate_v2_snapshot_cover
        from .members import FENCE_RECORD
        if len(mapping['clusters']) != 1 or expected != {(d,'0') for d in S.DOMAINS}:
            _binding('flat v2 fences require the sealed single-cluster singleton cover')
        snapshots = {name:cbor.decode(blob(head[name])) for name in SNAPSHOT_SOURCES}
        validate_v2_snapshot_cover(ro,sources,snapshots,combined,fetch=blob,run_object_env=run_env)
        result = {}
        for source in sources:
            key = source['domain'],source['partition']
            elems = [e for e in combined if (e['domain'],e['partition']) == key]
            values = {e['k']:e['row'] for e in elems}
            if values.get('policy') != policy_bytes:
                _binding('singleton fence source policy differs from adopted policy')
            fences = [e for e in elems if e['k'].startswith('fence/')]
            for e in fences:
                value = FENCE_RECORD.decode(e['row'])
                if e['k'] != S.rest('fence',value['participant_id'],value['incarnation']):
                    _binding('singleton fence path differs from original record')
            result[key] = fences
        return result
    fences = verify_fence_snapshots(head, blob, partitions=parts)
    for source in sources:
        key = source['domain'], source['partition']
        elems = [e for e in combined if (e['domain'], e['partition']) == key]
        if ids.sha256(S.snapshot_bytes(elems)) != source['digest']:
            raise DynError(D.REFUSED_DIGEST, 'fence source differs from same-cut snapshot')
        values = {e['k']: e['row'] for e in elems}
        if any(k not in values for k in ('lineage', 'genesis', 'route', 'policy')):
            _binding('fence cut lacks authenticated genesis/route/policy')
        gen = S.GENESIS_INSTALL.decode(values['genesis'])
        route = S.ROUTE_RECORD.decode(values['route'])
        policy = S.POLICY_COPIES.decode(values['policy'])
        S.validate_policy_binding(policy, ro, run_env)
        if values['policy'] != policy_bytes:
            _binding('fence source policy differs from the current adopted policy cut')
        if (values['lineage'] != S.LINEAGE_BINDING.encode(S.lineage_binding(**S.binding_of(ro)))
                or S.binding_of(gen) != S.binding_of(ro) or gen['state'] != 'COMPLETE'
                or gen['run_object_cid'] != head['run_object_cid']
                or gen['route_generation'] != ro['route_generation']
                or route['run_object_cid'] != head['run_object_cid']):
            _binding('fence cut genesis/lineage differs')
        sealed = next(e for e in routes if (e['domain'], e['partition']) == key)
        if any(route[k] != v for k, v in sealed.items()):
            _binding('fence cut route differs from sealed routes')
        if fences[key] != [e for e in elems if e['k'].startswith('fence/')]:
            raise DynError(D.REFUSED_DIGEST, 'fence bundle mixes source cuts')
    return fences
