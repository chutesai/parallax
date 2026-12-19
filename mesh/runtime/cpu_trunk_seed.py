"""Full CPU F initialization under the original placement election.

The signed lifecycle recipe and original E snapshot are independent inputs.
E's physical receipts remain E receipts; initialization issues no productive
F outcome, G completion, hardware qualification or training permission.
"""
from contextlib import contextmanager
from contextvars import Context, ContextVar
import logging
import time
from types import SimpleNamespace

from mesh.control import projection as P, schema as S, txn as T
from mesh.control.client import Cmp
from mesh.runtime import cpu_lifecycle as L, fleet_state_pages as pages
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.backbone.dyn_handlers.trunk import HOME, HEAD
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

log = logging.getLogger(__name__)


def same_cluster(runtime):
    require({e['cluster_id'] for e in runtime.plan.cluster_map['routes']} == {runtime.store.cluster_id},
        D.REFUSED_BINDING, 'CPU initialization/readiness requires original same-cluster CAS sources')


def replica(cut, peer):
    """Observe the original accepted E authorization copy; create no CAS."""
    copy = cut.record('ownership', S.rest('relay-copy', peer), P.SOURCE_COPY).value
    require(copy['copy_kind'] == 'relay' and copy['source_domain'] == 'relays'
        and copy['source_lineage'] == cut.binding['lineage_id']
        and copy['decision_digest'] == E.source_copy_digest(copy), D.REFUSED_RECEIPT)
    raw = cut.blob(copy['payload_cid'])
    require(ids.sha256(raw) == copy['payload_digest'], D.REFUSED_DIGEST)
    value = S.RELAY_RECORD.decode(raw)
    require(value['peer_id'] == peer and value['status'] == 'active', D.REFUSED_RECEIPT)
    return value


_opening_seeds = ContextVar('cpu_opening_seeds', default=None)


@contextmanager
def prepare_opening_seeds(cut, count, *, workers=None):
    """Recompute each numerical initializer while its physical Gets are in flight."""
    # A joined target request has already built an independent seed for
    # each of its closing snapshots on this exact cut. Let the inner
    # snapshot consume its allocated seed under the usual live checks.
    staged = _opening_seeds.get()
    if count == 1 and staged is not None and staged[0] is cut:
        yield
        return
    if cut.policy().value['run_status'] != 'TRAINING':
        yield
        return
    run_raw = S.RUN_OBJECTS.encode(cut._run)
    recipe = L._recipe(cut._run, cut.blob)
    def fetch(cid):
        require(ids.cid(recipe) == cid, D.REFUSED_DIGEST)
        return recipe

    def build(size):
        seeds = []
        for _ in range(size):
            cut.budget.check()
            seeds.append(L.trunk_seed(S.RUN_OBJECTS.decode(run_raw), fetch))
        return seeds

    # A physical target worker can start the other numerical replay as soon
    # as its Gets finish. If both workers are still busy when the caller
    # finishes its share, keep building locally under the original budget.
    share = count // 2 if workers is not None else 0
    pending = workers.submit(build, share) if share else None
    try:
        seeds = build(count - share)
        if pending is not None:
            seeds.extend(build(share) if pending.cancel() else pending.result())
        cut.budget.check()
    finally:
        if pending is not None:
            pending.cancel()
    token = _opening_seeds.set((cut, run_raw, recipe, seeds))
    try:
        yield
    finally:
        _opening_seeds.reset(token)


def split_opening_seed_context(cut, count):
    """Move independent numerical replays to one sibling on the same cut."""
    staged = _opening_seeds.get()
    if staged is None:
        return None
    original, run_raw, recipe, seeds = staged
    require(original is cut and 0 < count < len(seeds), D.REFUSED_BINDING)
    context = Context()
    context.run(_opening_seeds.set, (cut, run_raw, recipe, seeds[-count:]))
    del seeds[-count:]
    return context


def _prepared_opening_seed(cut):
    staged = _opening_seeds.get()
    if staged is None or staged[0] is not cut:
        return None
    _, run_raw, recipe, seeds = staged
    require(S.RUN_OBJECTS.encode(cut._run) == run_raw
        and L._recipe(cut._run, cut.blob) == recipe and seeds, D.REFUSED_DIGEST)
    return seeds.pop()


def initial_state(cut, head_raw, receipt_raw):
    """Read all original E pages, verify both copies and replay the CPU seed."""
    from mesh.runtime.promotion_adoption import verify_committed_frames
    L.check(cut._run)
    pid = cut._run['cpu_ownership']['initial_holder']
    member = cut.current_participant(pid).value
    require((member['incarnation'], member['status']) == (1, 'live'), D.REFUSED_AUTH)
    head = E.HEAD.decode(head_raw)
    require((head['block'], head['term'], head['fold_seq']) == (0, 1, 1)
        and head['previous_head_digest'] == bytes(32) and head['consumed_vector'] == [], D.REFUSED_PREDECESSOR)
    payloads = verify_committed_frames(head_raw, binding=cut.binding, pubkey=member['node_pubkey'],
        block=0, fetch_blob=cut.blob)
    require(len(payloads) == 1, D.REFUSED_BINDING)
    model = E._payload(payloads[0])['model']
    descriptor = pages.describe(model, run_object=cut._run, block=0, term=1, fold_seq=1)
    require(descriptor is not None, D.REFUSED_POLICY, 'initial full CPU F requires sealed state paging')
    # Joined TRAINING reads already computed their own initializers. Compare
    # each original E page directly with that independent physical buffer.
    prepared = _prepared_opening_seed(cut)
    raw, _ = pages.read(descriptor, cut.blob, run_object=cut._run, deadline=cut.budget.deadline,
        collect=prepared is None, retain_pages=False, expected=prepared.raw if prepared is not None else None)
    if prepared is None:
        prepared = L.trunk_seed(cut._run, cut.blob)
        require(prepared.raw == raw, D.REFUSED_DIGEST,
            'complete original E bytes differ from independent CPU F initializer')
    require(ids.sha256(prepared.raw) == descriptor['state_digest'],
        D.REFUSED_DIGEST, 'complete original E bytes differ from independent CPU F initializer')
    frames = [cut.blob(cid) for cid in head['frame_cids']]
    receipt = E.validate_fold_receipts(receipt_raw, binding=cut.binding, partition='0',
        q=E.fold_q(pid, 1, 0, 0), heads=[head], frames=frames, replica=lambda peer: replica(cut, peer))
    cut._check_current()
    return prepared, model, receipt


def read_parent_state(parent, *, run_object, fetch, deadline=None, expected=None):
    """Approved paging resolves the full identity; every fetched object stays bounded."""
    S.TRUNK_PARENT_V2.validate(parent)
    if 'state_pages_cid' not in parent:
        raw = fetch(parent['state_cid'])
        require(type(raw) is bytes and ids.cid(raw) == parent['state_cid'], D.REFUSED_DIGEST)
        require(expected is None or raw == expected, D.REFUSED_DIGEST)
        return raw
    descriptor = _paged_parent_descriptor(parent, run_object, fetch)
    # The receiver already owns the complete independent physical bytes. Compare
    # them against each authenticated page before returning that same buffer.
    raw, _ = pages.read(descriptor, fetch, run_object=run_object, deadline=deadline,
        collect=expected is None, retain_pages=False, expected=expected)
    if expected is not None:
        return expected
    return raw


def _paged_parent_descriptor(parent, run_object, fetch):
    L.check(run_object)
    require(S.binding_of(parent) == S.binding_of(run_object)
        and (parent['term'], parent['frag'], parent['version']) == (1, 0, 0)
        and parent['model_cid'] == parent['state_pages_cid'], D.REFUSED_POLICY)
    model = fetch(parent['state_pages_cid'])
    require(type(model) is bytes and len(model) <= S.BULK_BYTES
        and ids.cid(model) == parent['state_pages_cid']
        and ids.sha256(model) == parent['model_digest'], D.REFUSED_DIGEST)
    descriptor = pages.describe(model, run_object=run_object, block=0, term=1, fold_seq=1)
    require(descriptor is not None and descriptor['state_cid'] == parent['state_cid']
        and descriptor['state_digest'] == parent['state_digest'], D.REFUSED_DIGEST)
    return descriptor


def snapshots(cut):
    """Return measured full F state from the current accepted initial parent."""
    L.check(cut._run)
    seed_row = cut.record('placement', 'cpu-trunk-seed/0', S.CPU_TRUNK_SEED_V2)
    seed = seed_row.value
    parent = cut.record('placement', 'trunk-parent/0', S.TRUNK_PARENT_V2).value
    home = cut.record('placement', 'home/0', HOME).value
    head = cut.record('placement', 'trunk-head/0', HEAD).value
    require(S.binding_of(seed) == S.binding_of(parent) == cut.binding
        and seed['run_object_cid'] == cut._head['run_object_cid']
        and seed['q'] == seed_q(cut._run)
        and all(parent[k] == seed[k] for k in ('term', 'frag', 'version', 'state_cid', 'state_digest',
            'state_pages_cid', 'source_generation', 'source_revision', 'dependencies'))
        and parent['outcome_cid'] == ids.cid(seed_row.raw)
        and parent['outcome_digest'] == ids.sha256(seed_row.raw), D.REFUSED_RECEIPT)
    receipt = cut.record('placement', 'op/' + seed['q'], S.OPERATION_RECEIPT).value
    require(S.binding_of(receipt) == cut.binding and receipt['q'] == seed['q'] and receipt['result'] == 'OK'
        and receipt['payload_hash'] == T.payload_hash(dict(seed=seed_row.raw))
        and receipt['decision_digest'] == T.payload_hash({k: receipt[k] for k in
            ('q', 'payload_hash', 'result', 'affected_keys')})
        and {'cpu-trunk-seed/0', 'home/0', 'trunk-head/0', 'trunk-parent/0'} <= set(receipt['affected_keys']),
        D.REFUSED_RECEIPT)
    prepared, model, copies = initial_state(cut, cut.blob(seed['e_head_cid']), cut.blob(seed['e_receipts_cid']))
    require(read_parent_state(parent, run_object=cut._run, fetch=cut.blob,
            deadline=cut.budget.deadline, expected=prepared.raw) == prepared.raw and ids.cid(model) == parent['model_cid']
        and list(prepared.rank_digests) == parent['rank_digests']
        and home == dict(v=1, frag=0, epoch=1, replicas=copies['replica_ids'],
            failure_domains=copies['failure_domains'], primary=copies['replica_ids'][0],
            degraded=False, single_copy=False)
        and head == dict(v=1, term=1, frag=0, version=0, model_digest=ids.sha256(model),
            outcome_digest=ids.sha256(seed_row.raw)), D.REFUSED_DIGEST)
    cut._check_current()
    return ((0, '0', prepared),)


def seed_q(run):
    return T.q_key('cpu-trunk-seed', ids.cid(S.RUN_OBJECTS.encode(run)).hex())


def validate_seed_rows(raw, combined, *, run_object, partition='0'):
    """Closed source grammar plus the original initialization effect receipt."""
    L.check(run_object)
    seed = S.CPU_TRUNK_SEED_V2.decode(raw)
    rows = {e['k']: e['row'] for e in combined if
        (e['domain'], e['partition']) == ('placement', partition)}
    require(S.binding_of(seed) == S.binding_of(run_object) and seed['q'] == seed_q(run_object), D.REFUSED_BINDING)
    original = E.HEAD.decode(seed['e_head'])
    require((original['block'], original['term'], original['fold_seq']) == (0, 1, 1)
        and original['previous_head_digest'] == bytes(32) and original['consumed_vector'] == []
        and original['durability_receipts'] == seed['e_receipts_cid'], D.REFUSED_PREDECESSOR)
    require({'trunk-parent/0', 'trunk-head/0', 'home/0', 'op/' + seed['q']} <= rows.keys(), D.REFUSED_RECEIPT)
    parent = S.TRUNK_PARENT_V2.decode(rows['trunk-parent/0'])
    require(S.binding_of(parent) == S.binding_of(seed)
        and all(parent[k] == seed[k] for k in ('term', 'frag', 'version', 'state_cid', 'state_digest',
            'state_pages_cid', 'source_generation', 'source_revision', 'dependencies'))
        and parent['outcome_cid'] == ids.cid(raw) and parent['model_cid'] == seed['state_pages_cid'], D.REFUSED_DIGEST)
    home, head = HOME.decode(rows['home/0']), HEAD.decode(rows['trunk-head/0'])
    require((home['frag'], home['epoch']) == (0, 1) and 'open_round' not in home
        and len(home['replicas']) == len(set(home['replicas'])) == len(set(home['failure_domains'])) == 2
        and home['primary'] in home['replicas'] and not home['degraded'] and not home['single_copy']
        and head == dict(v=1, term=1, frag=0, version=0, model_digest=parent['model_digest'],
            outcome_digest=ids.sha256(raw)), D.REFUSED_RECEIPT)
    receipt = S.OPERATION_RECEIPT.decode(rows['op/' + seed['q']])
    require(S.binding_of(receipt) == S.binding_of(seed) and receipt['q'] == seed['q'] and receipt['result'] == 'OK'
        and receipt['payload_hash'] == T.payload_hash(dict(seed=raw))
        and receipt['decision_digest'] == T.payload_hash({k: receipt[k] for k in
            ('q', 'payload_hash', 'result', 'affected_keys')})
        and {'cpu-trunk-seed/0', 'home/0', 'trunk-head/0', 'trunk-parent/0'} <= set(receipt['affected_keys']),
        D.REFUSED_RECEIPT)
    return seed, parent


def export_dependencies(combined, *, run_object, read_blob, add):
    """Retain the full original initializer closure under bounded owning codecs."""
    by_cid = {ids.cid(e['row']): e['row'] for e in combined}
    for row in combined:
        if row['domain'] != 'placement' or row['k'] != 'cpu-trunk-seed/0':
            continue
        seed, parent = validate_seed_rows(row['row'], combined, run_object=run_object, partition=row['partition'])
        add(ids.cid(row['row']), 'cpu-trunk-seed', row['row'])
        parent_raw = S.TRUNK_PARENT_V2.encode(parent)
        add(ids.cid(parent_raw), 'trunk-parent', parent_raw)
        vector = add(seed['dependencies'], 'source-dependency-vector', seed['inline_dependencies'])
        add(seed['state_pages_cid'], 'block-state-descriptor', seed['state_pages'])
        deps = cbor.decode(vector)
        S.dependency_vector_bytes(deps)
        for dep in deps:
            add(dep['cid'], dep['record'], by_cid.get(dep['cid']))


def validate_dependencies(combined, deps, fetch, *, run_object):
    declared = {(e['cid'], e['record']) for e in deps}
    paged = [row for row in combined if row['domain'] == 'placement' and row['k'].startswith('trunk-parent/')
        and 'state_pages_cid' in S.TRUNK_PARENT_V2.decode(row['row'])]
    for row in paged:
        require(row['k'] == 'trunk-parent/0' and any((e['domain'], e['partition'], e['k']) ==
            ('placement', row['partition'], 'cpu-trunk-seed/0') for e in combined), D.REFUSED_RECEIPT,
            'paged initial F parent requires its complete original initialization source')
    for row in combined:
        if row['domain'] != 'placement' or row['k'] != 'cpu-trunk-seed/0':
            continue
        seed, parent = validate_seed_rows(row['row'], combined, run_object=run_object, partition=row['partition'])
        vector = fetch(seed['dependencies'])
        require(type(vector) is bytes and ids.cid(vector) == seed['dependencies'], D.REFUSED_DIGEST)
        entries = cbor.decode(vector)
        S.dependency_vector_bytes(entries)
        required = {(seed['dependencies'], 'source-dependency-vector'),
            (seed['run_object_cid'], 'run-object'), (seed['state_pages_cid'], 'block-state-descriptor'),
            (seed['e_head_cid'], 'head-record'), (seed['e_receipts_cid'], 'fold-receipt-set'),
            (ids.cid(row['row']), 'cpu-trunk-seed'), (ids.cid(S.TRUNK_PARENT_V2.encode(parent)), 'trunk-parent')}
        require(required <= declared and {(e['cid'], e['record']) for e in entries} <= declared,
            D.REFUSED_RECEIPT, 'head omits original full F source dependencies')
        # validate_seed_rows decoded the paged parent under TRUNK_PARENT_V2.
        descriptor = _paged_parent_descriptor(parent, run_object, fetch)
        require({(cid, 'block-state-page') for cid in descriptor['page_cids']} <= declared, D.REFUSED_RECEIPT)
        # The ordered page read checks each CID and the complete state hash.
        pages.read(descriptor, fetch, run_object=run_object, retain_pages=False)
        digest = descriptor['state_digest']
        require(ids.CID_PREFIX + digest == seed['state_cid']
            and digest == seed['state_digest'], D.REFUSED_DIGEST)


def pin_rows(cut, store, keys):
    """Pin fresh original rows with their actual MOD, never the source revision."""
    keys = sorted(set(keys))
    full = {S.Partition(cut.binding['run_id'], d, p).key(k): (d, p, k) for d, p, k in keys}
    rows, _ = store.get_many(list(full))
    compares = []
    for key, identity in full.items():
        original, row = cut._rows.get(identity), rows.get(key)
        if original is None:
            require(row is None, D.REFUSED_PREDECESSOR, 'accepted absent source changed')
            compares.append(Cmp(key, 'VERSION', 'EQUAL', 0))
        else:
            require(row is not None and row.value == original
                and row.mod_revision <= cut._source(*identity[:2])['revision'], D.REFUSED_PREDECESSOR,
                'original accepted readiness source changed')
            compares.extend((Cmp(key, 'VALUE', 'EQUAL', row.value),
                Cmp(key, 'MOD', 'EQUAL', row.mod_revision)))
            if row.lease:
                compares.append(Cmp(key, 'LEASE', 'EQUAL', row.lease))
    cut._check_current()
    return tuple(compares)


class CpuTrunkSeed:
    def __init__(self, runtime, guard, ownership):
        L.check(runtime.ro)
        same_cluster(runtime)
        self.r, self.guard, self.ownership = runtime, guard, ownership
        self.p = S.Partition(runtime.ro['run_id'], 'placement')
        T.require_service(guard, self.p, 'placement')

    def reconcile(self):
        return [self.begin()]

    def begin(self):
        from mesh.control.services.genesis_producers import GenesisProducers
        from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
        from mesh.runtime.committed_reads import CommittedReads
        r, p, run = self.r, self.p, self.r.ro
        pid = run['cpu_ownership']['initial_holder']
        # A completed source retains its original q/payload across policy and
        # membership refresh. Replay grants no new initialization effect.
        existing = T.read(r.store, p, ['cpu-trunk-seed/0', 'op/' + seed_q(run)])
        if existing.get('cpu-trunk-seed/0') is not None:
            raw = existing.get('cpu-trunk-seed/0').value
            S.CPU_TRUNK_SEED_V2.decode(raw)
            require(existing.get('op/' + seed_q(run)) is not None, D.REFUSED_RECEIPT)
            return T._receipt_outcome(existing.get('op/' + seed_q(run)),
                T.payload_hash(dict(seed=raw)), existing.revision)
        deadline = time.monotonic() + run['limits']['rpc_query_deadline_ms'] / 1000
        keeper = RelayReadKeeper(r)
        with r._head_lock, r.store.request_deadline(deadline):
            cut = CommittedReads(keeper, fetch=r.sink.required_get)._cut(binding=r.binding,
                participant_id=pid, incarnation=1, deadline=deadline)
            reads = SimpleNamespace(keeper=keeper, binding=r.binding, participant_id=pid, incarnation=1)
            sources = GenesisProducers(reads)
            sources.assignment_receipt(cut, 0)
            own, e_head = sources.own(cut, 0).value, sources.head(cut, 0)
            require((own['holder_pid'], own['holder_inc'], own['term']) == (pid, 1, 1), D.REFUSED_TERM)
            q = E.fold_q(pid, 1, 0, 0)
            e_receipts = cut.record('ownership', 'receipt/fold/' + q, E.RECEIPT_SET)
            prepared, model, copies = initial_state(cut, e_head.raw, e_receipts.raw)
            # The descriptor is the original E representation of exactly the
            # independent full initializer. No new F durability is claimed.
            dep_pairs = [(cut._head['run_object_cid'], 'run-object'),
                (cut._head['policy_cid'], 'policy-copy'),
                (run['model']['recipe_cid'], 'training-recipe'), (ids.cid(e_head.raw), 'head-record'),
                (ids.cid(e_receipts.raw), 'fold-receipt-set'), (ids.cid(model), 'block-state-descriptor')]
            dep_pairs += [(cid, 'evl-frame') for cid in e_head.value['frame_cids']]
            descriptor = cbor.decode(model)
            dep_pairs += [(cid, 'block-state-page') for cid in descriptor['page_cids']]
            vector = S.dependency_vector_bytes(cbor.sorted_iarray(
                [dict(cid=cid, record=record) for cid, record in sorted(set(dep_pairs))], ('cid',)))
            for raw in (model, e_receipts.raw, vector):
                r.sink.put(ids.cid(raw), raw)
            keys = [('members', '0', 'part/' + pid), ('ownership', '0', 'own/0'),
                ('ownership', '0', 'head/0'), ('ownership', '0', 'assignment/0/1'),
                ('ownership', '0', 'op/' + T.q_key('genesis-assignment', 0, 1)),
                ('ownership', '0', 'receipt/fold/' + q)]
            keys += [('ownership', '0', S.rest('relay-copy', peer)) for peer in copies['replica_ids']]
            pins = pin_rows(cut, r.store, keys)
            e_row, _ = r.store.get(S.Partition(run['run_id'], 'ownership').key('head/0'))
            require(e_row is not None and e_row.value == e_head.raw, D.REFUSED_PREDECESSOR)
            seed = S.CPU_TRUNK_SEED_V2.encode(dict(v=2, **S.binding_of(r.binding), term=1, frag=0, version=0,
                run_object_cid=cut._head['run_object_cid'], state_cid=ids.cid(prepared.raw),
                state_digest=ids.sha256(prepared.raw), state_pages_cid=ids.cid(model),
                state_pages=model, inline_dependencies=vector,
                e_head_cid=ids.cid(e_head.raw), e_head=e_head.raw,
                e_receipts_cid=ids.cid(e_receipts.raw), q=seed_q(run),
                source_generation=1, source_revision=e_row.mod_revision, dependencies=ids.cid(vector)))
            policy_raw = cut.blob(cut._head['policy_cid'])
            parent_value = dict(S.CPU_TRUNK_SEED_V2.decode(seed),
                **dict(model_cid=ids.cid(model), model_digest=ids.sha256(model),
                    outcome_cid=ids.cid(seed), outcome_digest=ids.sha256(seed),
                    rank_digests=list(prepared.rank_digests), policy_cid=ids.cid(policy_raw)))
            parent = S.TRUNK_PARENT_V2.encode({f.name: parent_value[f.name]
                for f in S.TRUNK_PARENT_V2.fields if f.name in parent_value})
            # Parent has its own closed grammar; source-only provenance lives
            # in the separately committed initialization outcome.
            # (The construction below selects that exact owning field set.)
            return self._commit(cut, pins, seed, parent, model, copies, policy_raw)

    def _commit(self, cut, pins, seed, parent, model, copies, policy_raw):
        r, run = self.r, self.r.ro
        index = 'replay/index/cpu-trunk-seed'
        targets = ('cpu-trunk-seed/0', 'home/0', 'trunk-head/0', 'trunk-parent/0')
        keys = ['lineage', 'policy', 'genesis', 'route', index, *targets,
            *self.ownership.keys(run['cpu_ownership']['initial_holder'], 1)]

        def build(reads):
            require(reads.get('policy') is not None and reads.get('policy').value == policy_raw
                and S.POLICY_COPIES.decode(policy_raw)['run_status'] in ('OPENING', 'GENESIS'), D.REFUSED_POLICY)
            genesis, route = reads.decoded('genesis', S.GENESIS_INSTALL), reads.decoded('route', S.ROUTE_RECORD)
            require(genesis is not None and genesis['state'] == 'COMPLETE'
                and route is not None and route['ranges'] == [0]
                and genesis['run_object_cid'] == route['run_object_cid'] == cut._head['run_object_cid']
                and genesis['route_generation'] == route['route_generation'] == run['route_generation'], D.REFUSED_POLICY)
            tx = T.Txn(self.p).lineage(dict(v=1, **S.binding_of(r.binding)))
            tx.policy(reads.get('policy'), supported_versions=(2,)).leader(self.guard, service='placement')
            tx.row('genesis', reads.get('genesis')).enabled(reads.get('route'))
            self.ownership.authorize(tx, reads, run, run['cpu_ownership']['initial_holder'], 1, now_ms=r.clock())
            tx.compares.extend(pins)
            for target in targets:
                require(reads.get(target) is None, D.REFUSED_PREDECESSOR)
                tx.absent(target)
            tx.put(targets[0], seed).put(targets[3], parent)
            tx.put(targets[1], HOME.encode(dict(v=1, frag=0, epoch=1, replicas=copies['replica_ids'],
                failure_domains=copies['failure_domains'], primary=copies['replica_ids'][0],
                degraded=False, single_copy=False)))
            tx.put(targets[2], HEAD.encode(dict(v=1, term=1, frag=0, version=0,
                model_digest=ids.sha256(model), outcome_digest=ids.sha256(seed))))
            tx.charge_replay('cpu-trunk-seed', reads.get(index), live_window=run['replay_window_keys'],
                source_lineage=run['lineage_id'])
            tx.receipt(seed_q(run), T.payload_hash(dict(seed=seed)), 'OK', dict(v=1, **S.binding_of(r.binding)))
            tx.compares = list(dict.fromkeys(tx.compares))
            cut._check_current()
            return tx

        out = T.commit(r.store, self.p, q=seed_q(run), phash=T.payload_hash(dict(seed=seed)),
            read_suffixes=keys, build=build, attempts=1)
        if out.ok:
            log.warning('CPU full F seed committed state_digest=%s ranks=%s original_e_head=%s',
                S.CPU_TRUNK_SEED_V2.decode(seed)['state_digest'].hex(),
                [rank.hex() for rank in S.TRUNK_PARENT_V2.decode(parent)['rank_digests']],
                S.CPU_TRUNK_SEED_V2.decode(seed)['e_head_cid'].hex())
        return out
