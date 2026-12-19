"""Default-off native initialization under the original planner election.

The signed inventory names every original owner checkpoint. This writer only
assigns ownership; E still publishes the received state with two real copies.
No initialization receipt is work, READY, probation or a hardware measurement.
"""
from functools import lru_cache

from mesh.control import schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


ORIGIN = 'native-initial-origin'


def enabled(run):
    return 'native_initialization' in run


def receipt(reads, key, value, *, affected):
    """Verify the complete original decision, including its semantic hash."""
    row = reads.decoded('op/' + value['q'], S.OPERATION_RECEIPT)
    require(row is not None and S.binding_of(row) == S.binding_of(value)
        and row['q'] == value['q'] and row['result'] == 'OK'
        and row['payload_hash'] == T.payload_hash({k:v for k,v in value.items() if k not in ('v','q')})
        and row['decision_digest'] == T.payload_hash({k:row[k]
            for k in ('q','payload_hash','result','affected_keys')})
        and {key, *affected} <= set(row['affected_keys']), D.REFUSED_RECEIPT)
    return row


def _checkpoint_fields(row):
    require(type(row) is dict and set(row) == {'v', 'kind', 'block', 'state_digest', 'slots', 'globals'}
            and type(row['v']) is int and row['v'] == 1 and row['kind'] == 'native-original-owner-v1'
            and type(row['block']) is int and type(row['state_digest']) is bytes and len(row['state_digest']) == 32
            and type(row['slots']) is dict, D.REFUSED_BINDING)
    return row['block'], row['state_digest'], frozenset(row['slots'])


def _decode_checkpoint_fields(raw):
    from mesh.runtime.fleet_formats.tensors import unpack
    return _checkpoint_fields(unpack(raw))


# Cache only a detached immutable projection of small canonical metadata. All
# physical reads, extent and CID checks precede this lookup on every call.
_small_checkpoint_fields = lru_cache(maxsize=8)(_decode_checkpoint_fields)


@lru_cache(maxsize=4)
def _owner_locator(raw):
    """Detached location fields from at most four content-checked original roots."""
    from mesh.runtime.fleet_native_artifacts import export_identity
    from mesh.runtime.fleet_formats.tensors import unpack

    root = unpack(raw)
    identity = export_identity(root)
    desc = root['descriptor']
    require(identity[0] in (2, 3) and desc.get('kind') ==
            {'spark-gb10-128':'spark-main-v2', 'm5max-128':'mlx-main-v2'}[identity[-1]]
            and ids.is_cid(desc.get('owner_state')), D.REFUSED_POLICY)
    cid = desc['owner_state']
    if identity[0] == 2:
        require(cid in root['payloads'], D.REFUSED_BINDING)
        return identity, cid, root['payloads'][cid], None
    # export_identity validated the complete index, including the tuple of
    # immutable part CIDs. Reconstruct only that descriptor at read time.
    return identity, cid, None, tuple(root['payload_index'].items())


class NativeInitialization:
    """Immutable intended placement, with live native eligibility per use."""
    def __init__(self, run, *, owner_policy, fetch):
        from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
        require(type(owner_policy) is OwnerPolicy and owner_policy.raw == S.RUN_OBJECTS.encode(run),
                D.REFUSED_POLICY)
        S._native_initialization_policy(run)
        require(enabled(run), D.REFUSED_POLICY)
        self.run, self.policy, self.fetch = run, owner_policy, fetch
        from mesh.control.genesis import verify_route_spec
        from mesh.runtime.fleet_native_objects import checked
        from mesh.wire import cbor
        routes=cbor.decode(checked(fetch,run['route_map_cid']))
        verify_route_spec(run,routes)
        ownership=[row for row in routes if row['domain']=='ownership']
        block_count = run['geometry']['B']
        require(len(ownership)==1 and ownership[0]['partition']=='0' and ownership[0]['ranges']==[0]
            and all(S.ownership_home(run,routes,b)=='0' for b in range(block_count)),D.REFUSED_POLICY,
            'native initialization v1 requires its original singleton ownership home')
        self.run_cid = ids.cid(owner_policy.signed)
        self.origin_q = T.q_key('native-initial-origin', self.run_cid.hex())
        self.owners = self._owners()
        self.has_initial_parent = run['native_initialization']['v'] in (2, 3)

    def _owners(self):
        from mesh.runtime.fleet_native_objects import checked
        from mesh.runtime.fleet_native_registry import inventory
        entries = inventory(checked(self.fetch,self.run['native_exports_cid']),self.run)['exports']
        by_subject = {(e['participant_id'],e['incarnation']):e for e in entries}
        placement = self.run['native_initialization']['owners']
        reserved = self.run['native_initialization'].get('reserved') or ()
        owner_subjects = {(e['participant_id'],e['incarnation']) for e in placement}
        reserved_subjects = {(e['participant_id'],e['incarnation']) for e in reserved}
        require(set(by_subject) == (owner_subjects | reserved_subjects),
                D.RETRY_UNAVAILABLE,'all 128 original owner exports must be declared before assignment')
        for r_entry in reserved:
            inv_entry = by_subject[(r_entry['participant_id'], r_entry['incarnation'])]
            require(inv_entry['capacity_class'] == r_entry['capacity_class'], D.REFUSED_BINDING,
                    'reserved participant export class differs from signed run policy')
        return {e['block']:dict(by_subject[e['participant_id'],e['incarnation']]) for e in placement}

    @classmethod
    def from_cut(cls, fleet, cut):
        """Supervisor consumes the same root/genesis-bound native policy."""
        from mesh.runtime.committed_reads import CommittedReadCut
        require(type(cut) is CommittedReadCut,D.REFUSED_AUTH)
        require(cut.keeper is fleet.reads.keeper and
            (cut.participant_id,cut.incarnation)==(fleet.learner.pid,fleet.learner.inc),D.REFUSED_AUTH)
        anchors = fleet.learner.session.anchors
        run = cut._run
        require(S.RUN_OBJECTS.encode(run)==S.RUN_OBJECTS.encode(fleet.learner.run_object),D.WRONG_RUN)
        return cls.from_anchors(cut, anchors)

    @classmethod
    def from_anchors(cls, cut, anchors):
        from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
        from mesh.wire import cbor
        import time
        run = cut._run
        policy = OwnerPolicy.authenticate(cut.blob(cut._head['run_object_cid']),
            cbor.decode(cut.blob(run['route_map_cid'])),root_pubkey=anchors.root_pubkey,
            cluster_genesis_env=anchors.cluster_genesis_env,
            control_service_cert_env=anchors.control_service_cert_env,now_ms=time.time_ns()//1_000_000,
            capability_limits=cut.blob(run['capability_limits']),
            cluster_map=cbor.decode(cut.blob(run['cluster_map_cid'])),
            cluster_geneses=cut.blob(run['cluster_geneses_cid']) if 'cluster_geneses_cid' in run else None)
        result = cls(run,owner_policy=policy,fetch=cut.blob)
        cut._participant_fences()
        cut._check_current()
        return result

    def _checkpoint_payload(self, block):
        from mesh.runtime.fleet_native_artifacts import ROOT_BYTES, check_identity
        from mesh.runtime.fleet_native_objects import checked
        from mesh.runtime.fleet_native_initial import payload_bytes
        from mesh.runtime.fleet_native_payloads import table

        entry = self.owners[block]
        root = checked(self.fetch, entry['cid'])
        require(len(root) <= ROOT_BYTES, D.REFUSED_LIMIT)
        identity, cid, inline, index = _owner_locator(root)
        check_identity(identity, self.run, entry['participant_id'], entry['incarnation'], entry['capacity_class'])
        payloads = {cid:inline} if index is None else table(dict(v=3, payload_index=dict(index)), self.fetch,
                                                           verify_parts=True)
        require(cid in payloads, D.REFUSED_BINDING)
        return root, cid, payload_bytes(payloads, cid, self.fetch)

    def _check_slots(self, block, fields):
        from mesh.runtime.fleet_native_handoff import geometry
        origin, digest, slots = fields
        require(origin == block and slots == {(l,e) for b,l,e in geometry(self.run).slots if b == block},
                D.REFUSED_BINDING)
        return digest

    def checkpoint(self, block):
        from mesh.runtime.fleet_formats.tensors import unpack
        root, _, raw = self._checkpoint_payload(block)
        row = unpack(raw)
        self._check_slots(block, _checkpoint_fields(row))
        return unpack(root), row

    def checkpoint_identity(self, block):
        root, cid, raw = self._checkpoint_payload(block)
        decode = _small_checkpoint_fields if len(raw) <= 512 << 10 else _decode_checkpoint_fields
        return root, cid, self._check_slots(block, decode(raw))

    def checkpoint_digest(self, block):
        from mesh.runtime.fleet_formats.tensors import unpack
        root, _, digest = self.checkpoint_identity(block)
        return unpack(root), digest

    def parent_bytes(self, source, checkpoint):
        root, metadata = checkpoint
        return self._parent_bytes(source, root['descriptor']['owner_state'], metadata['state_digest'])

    def _parent_bytes(self, source, cid, digest):
        return S.NATIVE_INITIAL_PARENT.encode(dict(v=2, **S.binding_of(self.run),
            run_object_cid=self.run_cid, source_cid=source['source_cid'],
            checkpoint_cid=cid, state_digest=digest,
            block=source['block'], holder_pid=source['holder_pid'], holder_inc=source['holder_inc'],
            term=1, fold_seq=0, assigned_unix_ms=source['assigned_unix_ms']))

    def check_parent(self, reads, source):
        block = source['block']
        key = S.rest('native-initial-parent', block)
        _, cid, digest = self.checkpoint_identity(block)
        expected = self._parent_bytes(source, cid, digest)
        row = reads.get(key)
        require(row is not None and row.value == expected, D.REFUSED_PREDECESSOR,
            'native initial parent differs from original signed checkpoint and planner cut')
        if type(reads) is T.Reads:
            # An immutable first-parent row must still be the one created with
            # the original planner receipt. Reject same-byte replacement.
            cohort = (row, reads.get(self.source_key(block)), reads.get('op/' + source['q']))
            require(all(r is not None and r.lease == 0 and r.version == 1 and
                r.create_revision == r.mod_revision == row.create_revision for r in cohort),
                D.REFUSED_RECEIPT, 'native initial parent is outside the original planner decision')
        return key

    def source_key(self, block):
        require(type(block) is int and block in self.owners, D.REFUSED_BINDING)
        return S.rest('native-owner-bootstrap', block)

    def source_q(self, block):
        return T.q_key('native-owner-bootstrap', self.run_cid.hex(), block)

    def keys(self, block):
        from mesh.runtime.native_ready_publication import keys
        entry = self.owners[block]
        pid, inc = entry['participant_id'], entry['incarnation']
        return (ORIGIN, 'op/'+self.origin_q, self.source_key(block), 'op/'+self.source_q(block),
            f'own/{block}', f'head/{block}', 'genesis', 'route', S.rest('native-initial-group',block//16),
            *((S.rest('native-initial-parent', block),) if self.has_initial_parent else ()),
            *keys(pid), f'pterm/{pid}', f'auth/{pid}/{inc}', f'fence/{pid}/{inc}')

    def check_origin(self, reads):
        value = reads.decoded(ORIGIN, S.NATIVE_INITIAL_ORIGIN)
        require(value is not None and S.binding_of(value) == S.binding_of(self.run)
            and value['run_object_cid'] == self.run_cid and value['q'] == self.origin_q
            and value['inventory_cid'] == self.run['native_initialization']['inventory_cid'], D.REFUSED_RECEIPT)
        receipt(reads, ORIGIN, value, affected=())
        return value

    def check_source(self, reads, block):
        from mesh.runtime.backbone.dyn_handlers import publication as E
        entry = self.owners[block]
        origin = self.check_origin(reads)
        key = self.source_key(block)
        source = reads.decoded(key, S.NATIVE_OWNER_BOOTSTRAP)
        own = reads.decoded(f'own/{block}', E.OWN)
        require(source is not None and S.binding_of(source) == S.binding_of(self.run)
            and (source['run_object_cid'], source['source_cid'], source['block'], source['holder_pid'],
                 source['holder_inc'], source['own_term'], source['assigned_unix_ms'], source['q']) ==
                (self.run_cid, entry['cid'], block, entry['participant_id'], entry['incarnation'], 1,
                 origin['opened_unix_ms'], self.source_q(block))
            and own is not None and (own['block'], own['holder_pid'], own['holder_inc'], own['term'],
                own['state'], own['replicas']) == (block, entry['participant_id'], entry['incarnation'], 1,
                'ACTIVE', []), D.REFUSED_RECEIPT)
        affected = [f'own/{block}']
        if self.has_initial_parent:
            affected.append(self.check_parent(reads, source))
        receipt(reads, key, source, affected=affected)
        return source

    def opening_transaction(self, service, reads, guard, *, role):
        """Check the original ownership home under the election performing this effect."""
        return self.home_transaction(service, reads, guard, role=role)

    def home_transaction(self, service, reads, guard, *, role, trained_verifier=False):
        if trained_verifier:
            require(role == 'replicas' and self.run['native_initialization']['v'] == 3
                    and 'native_fold_round' in self.run, D.REFUSED_POLICY)
        statuses = ('TRAINING',) if trained_verifier else ('OPENING', 'GENESIS')
        partition = service.p
        T.require_service(guard, partition, role)
        require(role in ('planner', 'replicas') and service.ro == self.run
            and reads.partition == partition, D.REFUSED_BINDING)
        if service.home is None:
            tx = service._base(reads, partition).leader(guard, service=role)
        else:
            # The publication and replicas leaders may be different voters.
            # The routed home checks the physical lineage, installed policy,
            # genesis and sealed route in the same CAS as this role's guard.
            self.policy.check(self.run, reads.get('policy'), service._cpu_source_blob)
            tx = service.home.transaction(reads, guard, service=role)
        genesis = reads.decoded('genesis', S.GENESIS_INSTALL)
        route = reads.decoded('route', S.ROUTE_RECORD)
        require(genesis is not None and route is not None and genesis['state'] == 'COMPLETE'
            and S.binding_of(genesis) == S.binding_of(self.run)
            and genesis['run_object_cid'] == route['run_object_cid'] == self.run_cid
            and genesis['route_generation'] == route['route_generation'] == self.run['route_generation']
            and route['enabled'] and route['ranges'] == [0]
            and reads.decoded('policy', S.POLICY_COPIES)['run_status'] in statuses,
            D.REFUSED_POLICY)
        return tx.row('genesis', reads.get('genesis')).enabled(reads.get('route'))

    def authorize(self, service, tx, reads, block, *, checked_ms=None, committed=None):
        from mesh.runtime.native_ready_publication import authorize
        entry = self.owners[block]
        member = authorize(service, reads, tx, entry['participant_id'], entry['incarnation'],
            checked_ms=checked_ms, committed=committed)
        require(member['capacity_class'] == entry['capacity_class'], D.REFUSED_BINDING)
        caps=S.validate_capability_limits(self.fetch(self.run['capability_limits']),self.run)
        from mesh.control.native_capability_policy import subject_row
        row=subject_row(caps,entry['capacity_class'],entry['participant_id'],entry['incarnation'])
        require(row['owner_eligible'] is True and row['block_cap_1x'] >= 1,D.REFUSED_CAPACITY,
                'original signed class policy must admit its first physical owner share')
        return member


class NativeInitialOwnership:
    def __init__(self, store, partition, guard, run, *, initialization, clock, service):
        T.require_service(guard, partition, 'planner')
        require(type(initialization) is NativeInitialization and partition.domain == 'ownership'
            and partition.partition == '0' and initialization.run == run, D.REFUSED_POLICY)
        self.store, self.p, self.leader, self.run = store, partition, guard, run
        self.initialization, self.clock, self.service = initialization, clock, service
        self._origin = None

    def _base(self, reads):
        return self.initialization.opening_transaction(self.service, reads, self.leader, role='planner')

    def ensure_origin(self):
        initial = self.initialization
        keys = ['lineage','policy','genesis','route',ORIGIN,'op/'+initial.origin_q]
        prior = T.read(self.store, self.p, keys)
        if prior.get(ORIGIN) is not None:
            initial.check_origin(prior)
            return T._receipt_outcome(prior.get('op/'+initial.origin_q),
                prior.decoded('op/'+initial.origin_q, S.OPERATION_RECEIPT)['payload_hash'], prior.revision)
        if self._origin is None:
            self._origin = dict(v=1, **S.binding_of(self.run), run_object_cid=initial.run_cid,
                inventory_cid=self.run['native_initialization']['inventory_cid'], opened_unix_ms=self.clock(),
                q=initial.origin_q)
        source = self._origin
        replay = S.rest('replay','index','native-initial-origin')
        keys.append(replay)
        phash = T.payload_hash({k:v for k,v in source.items() if k not in ('v','q')})
        def build(reads):
            tx = self._base(reads)
            require(reads.decoded('policy',S.POLICY_COPIES)['run_status']=='OPENING',D.REFUSED_STATE)
            tx.absent(ORIGIN).put(ORIGIN, S.NATIVE_INITIAL_ORIGIN.encode(source))
            tx.charge_replay('native-initial-origin',reads.get(replay),
                live_window=self.run['replay_window_keys'],source_lineage=self.run['lineage_id'])
            tx.receipt(initial.origin_q, phash, 'OK', dict(v=1, **S.binding_of(self.run)))
            return tx
        return T.commit(self.store, self.p, q=initial.origin_q, phash=phash,
                        read_suffixes=keys, build=build, attempts=1)

    def begin(self, block):
        from mesh.runtime.backbone.dyn_handlers import publication as E
        initial = self.initialization
        entry = initial.owners[block]
        key, q = initial.source_key(block), initial.source_q(block)
        keys = ['lineage','policy',*initial.keys(block)]
        replay = S.rest('replay','index',T.q_key('native-owner-bootstrap',block))
        keys.append(replay)
        prior = T.read(self.store, self.p, keys)
        if prior.get(key) is not None:
            # Historical assignment remains a receipt even after a trained
            # head or handoff; no current ownership is reconstructed here.
            saved = prior.decoded(key, S.NATIVE_OWNER_BOOTSTRAP)
            require(S.binding_of(saved) == S.binding_of(self.run) and saved['own_term'] == 1
                and saved['q'] == q and saved['run_object_cid'] == initial.run_cid
                and saved['source_cid'] == entry['cid'] and saved['block'] == block
                and (saved['holder_pid'],saved['holder_inc']) ==
                    (entry['participant_id'],entry['incarnation'])
                and saved['assigned_unix_ms'] == initial.check_origin(prior)['opened_unix_ms'], D.REFUSED_RECEIPT)
            affected = [f'own/{block}']
            if initial.has_initial_parent:
                affected.append(initial.check_parent(prior, saved))
            receipt(prior, key, saved, affected=affected)
            return T._receipt_outcome(prior.get('op/'+q),
                prior.decoded('op/'+q,S.OPERATION_RECEIPT)['payload_hash'], prior.revision)
        if initial.has_initial_parent:
            require(prior.get('op/' + q) is None and prior.get(S.rest('native-initial-parent', block)) is None,
                D.REFUSED_RECEIPT, 'incomplete original native owner assignment')
        origin = initial.check_origin(prior)
        checkpoint = initial.checkpoint(block)
        value = dict(v=1, **S.binding_of(self.run), run_object_cid=initial.run_cid,
            source_cid=entry['cid'], block=block, holder_pid=entry['participant_id'],
            holder_inc=entry['incarnation'], own_term=1, assigned_unix_ms=origin['opened_unix_ms'], q=q)
        phash = T.payload_hash({k:v for k,v in value.items() if k not in ('v','q')})
        def build(reads):
            tx = self._base(reads)
            require(initial.check_origin(reads) == origin, D.REFUSED_RECEIPT)
            require(self.clock() < origin['opened_unix_ms'] + self.run['timing']['T_open_max'],
                    D.REFUSED_DEADLINE)
            initial.authorize(self.service, tx, reads, block)
            for suffix in (ORIGIN,'op/'+initial.origin_q):tx.row(suffix,reads.get(suffix))
            tx.absent(key).absent(f'own/{block}').absent(f'head/{block}')
            if initial.has_initial_parent:
                parent_key = S.rest('native-initial-parent', block)
                tx.absent(parent_key).put(parent_key, initial.parent_bytes(value, checkpoint))
            tx.put(key, S.NATIVE_OWNER_BOOTSTRAP.encode(value))
            tx.put(f'own/{block}', E.OWN.encode(dict(v=1,block=block,holder_pid=entry['participant_id'],
                holder_inc=entry['incarnation'],term=1,state='ACTIVE',replicas=[])))
            tx.charge_replay(T.q_key('native-owner-bootstrap',block),reads.get(replay),
                live_window=self.run['replay_window_keys'],source_lineage=self.run['lineage_id'])
            tx.receipt(q, phash, 'OK', dict(v=1, **S.binding_of(self.run)))
            return tx
        return T.commit(self.store, self.p, q=q, phash=phash, read_suffixes=keys, build=build, attempts=1)

    def freeze_unassigned_group(self, group):
        """Mark signed blocks without an initial owner as FROZEN (no-capacity)."""
        from mesh.runtime.backbone.dyn_handlers import publication as E
        initial = self.initialization
        block_count = self.run['geometry']['B']
        unassigned = [b for b in range(16 * group, min(block_count, 16 * (group + 1)))
                      if b not in initial.owners]
        if not unassigned:
            return T.Outcome(D.OK, result='NOOP')
        q = T.q_key('native-freeze-unassigned', initial.run_cid.hex(), group)
        replay = S.rest('replay', 'index', T.q_key('native-freeze-unassigned', group))
        own_keys = [f'own/{b}' for b in unassigned]
        keys = ['lineage', 'policy', 'genesis', 'route', ORIGIN, 'op/' + initial.origin_q,
                'op/' + q, replay, *own_keys]
        prior = T.read(self.store, self.p, keys)
        if prior.get('op/' + q) is not None:
            op = prior.decoded('op/' + q, S.OPERATION_RECEIPT)
            return T._receipt_outcome(prior.get('op/' + q), op['payload_hash'], prior.revision)
        origin = initial.check_origin(prior)
        rows = {
            b: E.OWN.encode(dict(v=1, block=b, holder_pid='', holder_inc=0, term=1,
                                 state='FROZEN', replicas=[], reason='no-capacity'))
            for b in unassigned
        }
        phash = T.payload_hash(dict(run_object_cid=initial.run_cid, group=group, blocks=unassigned))
        def build(reads):
            tx = self._base(reads)
            require(initial.check_origin(reads) == origin, D.REFUSED_RECEIPT)
            for suffix in (ORIGIN, 'op/' + initial.origin_q):
                tx.row(suffix, reads.get(suffix))
            for b in unassigned:
                tx.absent(f'own/{b}').put(f'own/{b}', rows[b])
            tx.charge_replay(T.q_key('native-freeze-unassigned', group), reads.get(replay),
                             live_window=self.run['replay_window_keys'], source_lineage=self.run['lineage_id'])
            tx.receipt(q, phash, 'OK', dict(v=1, **S.binding_of(self.run)))
            return tx
        return T.commit(self.store, self.p, q=q, phash=phash, read_suffixes=keys, build=build, attempts=1)

    def reconcile(self):
        first = self.ensure_origin()
        if not first.ok:return [first]
        result = [first]
        block_count = self.run['geometry']['B']
        if len(self.initialization.owners) < block_count:
            for group in range((block_count + 15) // 16):
                try:
                    out = self.freeze_unassigned_group(group)
                    if out.result != 'NOOP':
                        result.append(out)
                except Exception as exc:
                    from mesh.wire.status import DynError
                    if not isinstance(exc, DynError):raise
                    result.append(T.Outcome(exc.status, detail=str(exc)))
        for block in sorted(self.initialization.owners):
            try:result.append(self.begin(block))
            except Exception as exc:
                from mesh.wire.status import DynError
                if not isinstance(exc, DynError):raise
                result.append(T.Outcome(exc.status, detail=str(exc)))
        return result
