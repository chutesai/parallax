"""Elect the independent verifier for a native block's original checkpoint."""
import hashlib
import os

from mesh.control import schema as S, txn as T
from mesh.control.services.native_initial_ownership import NativeInitialization, ORIGIN
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_ready_publication import keys as member_keys
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def selection(initial, block, *, sequence=1):
    """Resolve both subjects from the offline-signed topology and export roster."""
    return _select(initial, block, sequence, 'fold', str(block))


def _select(initial, block, sequence, kind, object_id, workers=None, *, term=1):
    run = initial.run
    require(type(initial) is NativeInitialization and run['native_initialization']['v'] == 3
        and type(block) is int and block in initial.owners, D.REFUSED_POLICY)
    roster = run['native_initialization']['owners']
    owner = roster[block]
    owner_class = initial.owners[block]['capacity_class']
    trusted = run['verification_policy']['trusted_verifiers']
    rule = run['recompute_policy']
    needed = owner_class if rule['mode'] == 'same-class' else rule['canonical_class']
    require(owner_class == needed or owner['participant_id'] in trusted, D.REFUSED_POLICY)
    if kind == 'fold':
        require(type(sequence) is int and sequence in (1, 2), D.REFUSED_BINDING)
    if kind == 'fold' and sequence == 2:
        from mesh.control.native_fold_round import validate
        from mesh.control.native_fold_policy import certification
        validate(run)
        fold = certification(run, initial.fetch(run['native_fold_replay']['certification_cid']))
        workers = {(w['participant_id'], w['incarnation']) for w in fold['workers']}
    candidates = [row for row in roster
        if row['participant_id'] in trusted and row['participant_id'] != owner['participant_id']
        and row['operator_id'] != owner['operator_id'] and row['asn'] != owner['asn']
        and initial.owners[row['block']]['capacity_class'] == needed
        and (workers is None or (row['participant_id'], row['incarnation']) in workers)]
    require(bool(candidates), D.REFUSED_CAPACITY, 'no independent verifier in signed native roster')
    if len(candidates) == 1 or os.environ.get('MESH_NATIVE_VERIFIER_POOL', '1') == '0':
        verifier = candidates[0]
    else:
        digest = hashlib.blake2b(
            f"{run['run_id']}:{kind}:{object_id}:{sequence}:{term}".encode('utf-8'),
            digest_size=8,
        ).digest()
        verifier = candidates[int.from_bytes(digest, 'big') % len(candidates)]
    return _assignment(initial, owner, verifier, owner_class, needed, kind, object_id, sequence, term=term)


def faa_selection(initial, name, *, sequence=0):
    from mesh.control.native_faa_seed import validate
    seed = validate(initial.run)
    require(name in seed['states'], D.REFUSED_BINDING)
    blocks = [block for block, source in initial.owners.items() if source['cid'] == seed['export_cid']]
    require(len(blocks) == 1, D.REFUSED_RECEIPT)
    block, = blocks
    from mesh.control.native_learner_roster import learner_exports
    eligible = learner_exports(initial.run, list(initial.owners.values()))
    workers = {(r['participant_id'], r['incarnation']) for r in eligible}
    owner = initial.owners[block]
    require((owner['participant_id'], owner['incarnation']) in workers, D.REFUSED_ROLE)
    require(type(sequence) is int and sequence >= 0, D.REFUSED_BINDING)
    if sequence:
        from mesh.control.native_faa_paging import productive_version
        productive_version(initial.run, sequence)
    return _select(initial, block, sequence, 'faa', name, workers, term=sequence+1)


def _assignment(initial, owner, verifier, owner_class, needed, kind, object_id, sequence, *, term=1):
    run = initial.run
    context = S.ASSIGNMENT_CUT.encode(dict(v=1, **S.binding_of(run), kind=kind,
        object_id=object_id, term=term, generation=run['standby_policy']['standby_generation'],
        sequence=sequence, role='verifier', owner_class=owner_class, verifier_class=needed))
    assignment = S.ASSIGNMENT_EVIDENCE.encode(dict(v=1, **S.binding_of(run), object_id=object_id,
        term=term, owner_pid=owner['participant_id'], owner_inc=owner['incarnation'],
        owner_operator=owner['operator_id'], owner_asn=owner['asn'], verifier_pid=verifier['participant_id'],
        verifier_inc=verifier['incarnation'], verifier_operator=verifier['operator_id'], verifier_asn=verifier['asn'],
        source_cid=ids.cid(context), policy_cid=ids.cid(initial.policy.raw)))
    return verifier, assignment, context


def assignment_keys(block):
    return S.rest('proof-assignment', block), S.rest('proof-assignment-source', block)


def decision(initial, block, parent, assignment, context):
    q = T.q_key('native-first-verifier', initial.run_cid.hex(), block)
    payload = dict(parent_cid=ids.cid(parent), assignment=assignment, source=context)
    return q, T.payload_hash(payload)


def issued(reads, initial, block, parent, assignment, context):
    """Prove both rows were created together by the original receipted decision."""
    q, phash = decision(initial, block, parent, assignment, context)
    ak, sk = assignment_keys(block)
    stored = reads.decoded('op/'+q, S.OPERATION_RECEIPT)
    require(stored is not None and S.binding_of(stored) == S.binding_of(initial.run)
        and (stored['q'], stored['payload_hash'], stored['result']) == (q, phash, 'OK')
        and {ak, sk} <= set(stored['affected_keys']) and stored['decision_digest'] ==
        T.payload_hash({k:stored[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}),
        D.REFUSED_RECEIPT)
    require(reads.get(ak) is not None and reads.get(sk) is not None and
        (reads.get(ak).value, reads.get(sk).value) == (assignment, context), D.REFUSED_RECEIPT)
    if type(reads) is T.Reads:
        rev = reads.get('op/'+q).create_revision
        require(all(row.lease == 0 and row.version == 1 and row.create_revision == row.mod_revision == rev
            for row in (reads.get(ak), reads.get(sk), reads.get('op/'+q))), D.REFUSED_RECEIPT)


class NativeInitialVerifier:
    def __init__(self, store, partition, guard, run, *, initialization, clock, service):
        T.require_service(guard, partition, 'replicas')
        require(type(initialization) is NativeInitialization and initialization.run == run == service.ro
            and run['native_initialization']['v'] == 3 and partition == service.p
            and partition.domain == 'ownership' and partition.partition == '0'
            and format(store.cluster_id, 'x') == initialization.policy.cluster_id, D.REFUSED_BINDING)
        self.store, self.p, self.guard = store, partition, guard
        self.initial, self.clock, self.service = initialization, clock, service
        self.next_block = 0

    def assign(self, block):
        initial, service = self.initial, self.service
        verifier, assignment, context = selection(initial, block)
        pid, inc = verifier['participant_id'], verifier['incarnation']
        ak, sk = assignment_keys(block)
        pk = S.rest('native-initial-parent', block)
        scope = T.q_key('native-first-verifier', block)
        replay = S.rest('replay', 'index', scope)
        q = T.q_key('native-first-verifier', initial.run_cid.hex(), block)
        keys = ('lineage', 'policy', *initial.keys(block), *service.auth_keys(pid, inc),
            *member_keys(pid), ak, sk, 'op/'+q, replay)
        prior = T.read(self.store, self.p, keys)
        require(prior.get(pk) is not None, D.RETRY_UNAVAILABLE)
        parent = prior.get(pk).value
        _, phash = decision(initial, block, parent, assignment, context)
        if prior.get('op/'+q) is not None:
            issued(prior, initial, block, parent, assignment, context)
            return T._receipt_outcome(prior.get('op/'+q), phash, prior.revision)

        def build(reads):
            tx = initial.opening_transaction(service, reads, self.guard, role='replicas')
            source = initial.check_source(reads, block)
            require(reads.get(pk).value == parent, D.REFUSED_PREDECESSOR)
            initial.authorize(service, tx, reads, block)
            initial.authorize(service, tx, reads, verifier['block'])
            for key in (ORIGIN, 'op/'+initial.origin_q, initial.source_key(block), 'op/'+source['q'],
                        f'own/{block}', pk):
                tx.row(key, reads.get(key))
            tx.absent(f'head/{block}').absent(f'verifier/{block}')
            tx.absent(ak).put(ak, assignment).absent(sk).put(sk, context)
            tx.charge_replay(scope, reads.get(replay), live_window=initial.run['replay_window_keys'],
                source_lineage=initial.run['lineage_id'])
            tx.receipt(q, phash, 'OK', S.binding_of(initial.run))
            require(source['assigned_unix_ms'] <= self.clock() <
                source['assigned_unix_ms'] + initial.run['timing']['T_ready'], D.REFUSED_DEADLINE)
            return tx
        return T.commit(self.store, self.p, q=q, phash=phash, read_suffixes=keys, build=build, attempts=1)

    def reconcile(self):
        results = []
        total_blocks = max(1, int(self.initial.run.get('geometry', {}).get('B', 128)))
        for _ in range(min(total_blocks, self.initial.run['limits']['projection_batch'])):
            block = self.next_block
            self.next_block = (block + 1) % total_blocks
            try:
                if 'native_fold_round' in self.initial.run:
                    policy = T.read(self.store, self.p, ['policy']).decoded('policy', S.POLICY_COPIES)
                    if policy is not None and policy['run_status'] == 'TRAINING':
                        from mesh.control.services.native_trained_verifier import assign
                        results.append(assign(self, block))
                        continue
                results.append(self.assign(block))
            except (DynError, T.Refuse) as exc:
                results.append(T.Outcome(exc.status, detail=str(exc)))
        return results
