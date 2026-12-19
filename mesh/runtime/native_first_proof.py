"""Full W6 source for the empty first fold of a signed native checkpoint."""
from dataclasses import dataclass
import time

from mesh.control import schema as S, txn as T
from mesh.control.services import native_initial_verifier as election
from mesh.control.services.native_initial_ownership import ORIGIN
from mesh.runtime.fleet_native_initial import reference
from mesh.runtime.fleet_native_owner_decode import initial_preflight
from mesh.runtime.fleet_proofs import CandidateInputs
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_ready_publication import keys as member_keys
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


EMPTY = cbor.encode([])


def rows(block):
    return T.CandidateRows(S.rest('native-initial-parent', block), *election.assignment_keys(block),
        S.rest('proof-first-evidence', block), S.rest('proof-first-vector', block),
        S.rest('proof-first-filtered', block), S.rest('proof-first-cut', block), S.rest('verifier', block))


def proof_q(initial, block):
    return T.q_key('native-first-proof', initial.run_cid.hex(), block)


def check_proof_receipt(initial, reads, block, signed):
    key = rows(block)
    q = proof_q(initial, block)
    receipt = reads.decoded('op/'+q, S.OPERATION_RECEIPT)
    retained = (key.proof, key.evidence, key.filtered_set, key.consumed_vector, key.cut)
    require(receipt is not None and S.binding_of(receipt) == S.binding_of(initial.run)
        and (receipt['q'], receipt['result'], receipt['payload_hash']) ==
        (q, 'OK', T.payload_hash(dict(block=block, signed=signed.value)))
        and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
            ('q', 'result', 'payload_hash', 'affected_keys')}) and set(retained) <= set(receipt['affected_keys']),
        D.REFUSED_RECEIPT)
    if type(reads) is not T.Reads:
        return
    require(all(row is not None and row.version == 1 and row.lease == 0
        and row.create_revision == row.mod_revision == signed.create_revision
        for row in (reads.get(k) for k in (*retained, 'op/'+q))), D.REFUSED_PREDECESSOR)


_TIME_FIELDS = (*S.context_fields(), S.F('block', S.UINT), S.F('run_object_cid', S.CID),
    S.F('head_digest', S.DIGEST), S.F('checked_unix_ms', S.UNIX_MS), S.F('served', S.UINT),
    S.F('q', S.TSTR, max_len=200))
PUBLICATION_TIME = S.VersionedSchemas(S._contract('native-first-publication-time', _TIME_FIELDS),
    S._contract('native-first-publication-time', (*_TIME_FIELDS, S.F('witness_cid', S.CID)), version=2))


def time_key(block):
    return S.rest('native-first-publication-time', block)


@dataclass(frozen=True)
class IssuedAssignment:
    assignment: bytes
    context: bytes

    def __call__(self, assignment, source):
        return (assignment, source) == (self.assignment, self.context)


@dataclass(frozen=True)
class OriginalCheckpoint:
    parent: bytes
    state_cid: bytes
    state_digest: bytes
    ranks: tuple

    def __call__(self, inputs, raw):
        candidate = S.CANDIDATE_PREIMAGE.decode(raw)
        return (inputs.evidence_bytes == inputs.filtered_set_bytes == inputs.consumed_vector_bytes == EMPTY
            and inputs.parent_bytes == self.parent and candidate['parent_cid'] == ids.cid(self.parent)
            and candidate['state_cid'] == self.state_cid and candidate['state_digest'] == self.state_digest
            and tuple(candidate['rank_digests']) == self.ranks)


def inputs(initial, reads, block, verifier_key, *, preverified=None):
    """Reconstruct the complete first output from the independently sealed export.

    At sequence one the signed operation copies the original twelve components
    with an empty input set. It does not execute an optimizer or grant.
    """
    verifier, assignment, context = election.selection(initial, block)
    require(ids.participant_id(verifier_key) == verifier['participant_id'], D.REFUSED_AUTH)
    key = rows(block)
    source = initial.check_source(reads, block)
    require(reads.get(f'head/{block}') is None, D.REFUSED_PREDECESSOR)
    parent = reads.get(key.parent).value
    election.issued(reads, initial, block, parent, assignment, context)
    root, checkpoint_cid, original_digest = initial.checkpoint_identity(block)
    if (preverified is not None
            and preverified.get('block') == block
            and preverified.get('root_cid') == initial.owners[block]['cid']):
        from mesh.runtime.fleet_formats.adapters import COMPONENTS
        from mesh.runtime.fleet_formats.consumer import PreparedInstall
        from mesh.runtime.fleet_formats.identity import CompleteStateIdentity
        from mesh.runtime.fleet_native_handoff import geometry as block_geometry
        require(original_digest == preverified['owner_state'] == S.NATIVE_INITIAL_PARENT.decode(parent)['state_digest']
            and checkpoint_cid == S.NATIVE_INITIAL_PARENT.decode(parent)['checkpoint_cid']
            and source['source_cid'] == initial.owners[block]['cid'], D.REFUSED_DIGEST)
        identity = CompleteStateIdentity._from_verified_fields(
            owner_state=preverified['owner_state'],
            moments=preverified['moments'],
            router=preverified['router'],
            intake=preverified['intake'],
            geometry=preverified['geometry'],
            components=preverified['components'],
            ranks=preverified['ranks'],
        )
        comps = [b''] * len(COMPONENTS)
        comps[COMPONENTS.index('consumed_sequences')] = preverified['consumed_sequences_comp']
        comps[COMPONENTS.index('evidence_watermarks')] = preverified['evidence_watermarks_comp']
        measured = PreparedInstall._from_off_gil_verification(
            geometry=block_geometry(initial.run),
            block=block,
            rank_digests=identity.ranks,
            components=tuple(comps),
            verified_identity=identity,
        )
        original = OriginalCheckpoint(parent, preverified['state_cid'], identity.owner_state, identity.ranks)
        return CandidateInputs(initial.policy.raw, 'fold', str(block), 1, 1,
            initial.run['standby_policy']['standby_generation'], parent, EMPTY, EMPTY, EMPTY, assignment,
            context, measured, verifier_key, IssuedAssignment(assignment, context), original)
    state = reference(initial.run, root, initial.fetch, block)
    require(original_digest == state.state_digest == S.NATIVE_INITIAL_PARENT.decode(parent)['state_digest']
        and checkpoint_cid == S.NATIVE_INITIAL_PARENT.decode(parent)['checkpoint_cid']
        and source['source_cid'] == initial.owners[block]['cid'], D.REFUSED_DIGEST)
    measured = initial_preflight(state, ids.cid(EMPTY))
    original = OriginalCheckpoint(parent, ids.cid(measured.raw), state.state_digest,
        measured.rank_digests)
    return CandidateInputs(initial.policy.raw, 'fold', str(block), 1, 1,
        initial.run['standby_policy']['standby_generation'], parent, EMPTY, EMPTY, EMPTY, assignment,
        context, measured, verifier_key, IssuedAssignment(assignment, context), original)


class NativeFirstProofSource:
    """Build the actual E guard at the supplied physical revision."""
    def __init__(self, service):
        self.service = service

    @property
    def initial(self):
        # Publication services are constructed before the immutable export store is hydrated.
        # Pick up the same original planner source already used by the first E screen.
        from mesh.runtime.native_initial_fold import components
        return components(self.service, dict(block=0))[1].initialization

    def source_keys(self, block):
        initial = self.initial
        v, _, _ = election.selection(initial, block)
        return (ORIGIN, 'op/'+initial.origin_q, initial.source_key(block), 'op/'+initial.source_q(block),
            'op/'+T.q_key('native-first-verifier', initial.run_cid.hex(), block), 'op/'+proof_q(initial, block),
            *member_keys(initial.owners[block]['participant_id']), *member_keys(v['participant_id']))

    def read_keys(self, head):
        from mesh.runtime.native_trained_effect import selected
        if selected(self.service.ro, head):
            from mesh.runtime.native_trained_w6 import guard_keys
            block = head['block']
            initial = self.initial
            verifier,_,_ = election.selection(initial,block,sequence=2)
            owner = initial.owners[block]
            return tuple(dict.fromkeys(('lineage','policy','genesis','route',f'own/{block}',f'verifier/{block}',
                *guard_keys(initial,block),*self.service.auth_keys(owner['participant_id'],owner['incarnation']),
                *self.service.auth_keys(verifier['participant_id'],verifier['incarnation']))))
        require(head['term'] == head['fold_seq'] == 1, D.RETRY_UNAVAILABLE)
        block = head['block']
        initial = self.initial
        v, _, _ = election.selection(initial, block)
        owner = initial.owners[block]
        return tuple(dict.fromkeys(('lineage', 'policy', 'genesis', 'route', f'head/{block}', f'own/{block}',
            *rows(block).keys(), *self.source_keys(block), 'op/'+proof_q(initial, block),
            *self.service.auth_keys(owner['participant_id'], owner['incarnation']),
            *self.service.auth_keys(v['participant_id'], v['incarnation']))))

    def guard(self, reads, block, signed, *, checked_ms=None, committed=None, preverified=None):
        service, initial = self.service, self.initial
        v, _, _ = election.selection(initial, block)
        checks = T.Txn(service.p)
        initial.authorize(service, checks, reads, block, checked_ms=checked_ms, committed=committed)
        verifier = initial.authorize(service, checks, reads, v['block'], checked_ms=checked_ms, committed=committed)
        i = inputs(initial, reads, block, verifier['node_pubkey'], preverified=preverified)
        return T.CandidateGuard(i, rows(block), signed,
            tuple((k, reads.get(k)) for k in self.source_keys(block)), service.owner_policy,
            service._cpu_source_blob)

    def stage_time(self, tx, reads, head, *, q, committed):
        """Capture E's own qualification time in the first head's transaction."""
        from mesh.runtime.backbone.dyn_handlers.publication import HEAD
        initial = self.initial
        block = head['block']
        now = time.time_ns()//1_000_000
        from mesh.runtime.native_trained_effect import selected
        if selected(initial.run, head):
            from mesh.runtime import native_trained_history
            return native_trained_history.stage(self, tx, reads, head, q, committed, now)
        source = initial.check_source(reads, block)
        require(source['assigned_unix_ms'] <= now < source['assigned_unix_ms'] + initial.run['timing']['T_ready'],
            D.REFUSED_DEADLINE)
        verifier, _, _ = election.selection(initial, block)
        for subject in (block, verifier['block']):
            initial.authorize(self.service, tx, reads, subject, checked_ms=now, committed=committed)
        from mesh.runtime import native_first_history as history
        witness = history.capture(self, reads, head, q=q)
        history_key = history.key(block)
        tx.absent(history_key).put(history_key, witness)
        key = time_key(block)
        tx.absent(key).put(key, PUBLICATION_TIME.encode(dict(v=2, **S.binding_of(initial.run), block=block,
            run_object_cid=initial.run_cid, head_digest=ids.sha256(HEAD.encode(head)),
            witness_cid=ids.cid(witness), checked_unix_ms=now, served=committed['served'], q=q)))

    def historical(self, head, reads):
        """Get E's original evaluation time from the physical head commit."""
        from mesh.runtime.backbone.dyn_handlers.publication import HEAD
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.native_training_reads import read_rows
        service = self.service
        block = head['block']
        from mesh.runtime.native_trained_effect import selected
        second = selected(self.service.ro, head)
        original = reads.get(f'head/{block}')
        require(original is not None and original.version == (2 if second else 1) and original.lease == 0 and
            (original.create_revision < original.mod_revision if second else original.create_revision == original.mod_revision)
            and original.value == HEAD.encode(head),
            D.REFUSED_PREDECESSOR)
        deadline, cancel = service.store.request_context
        require(deadline is not None, D.RETRY_UNAVAILABLE)
        budget = ReadBudget(deadline, cancel)
        from mesh.runtime import native_trained_history
        key = native_trained_history.time_key(block) if second else time_key(block)
        def read(suffix):
            full = service.p.key(suffix)
            row = read_rows(service.store, [full], revision=original.mod_revision, budget=budget)[full]
            require(row is not None and row.lease == 0 and row.version == 1 and
                row.create_revision == row.mod_revision == original.mod_revision, D.REFUSED_RECEIPT)
            return row.value
        stamp = PUBLICATION_TIME.decode(read(key))
        initial = self.initial
        require(S.binding_of(stamp) == S.binding_of(initial.run) and stamp['block'] == block and
            stamp['run_object_cid'] == initial.run_cid and stamp['head_digest'] == ids.sha256(original.value),
            D.REFUSED_BINDING)
        r = S.OPERATION_RECEIPT.decode(read('op/'+stamp['q']))
        require(S.binding_of(r) == S.binding_of(initial.run) and (r['q'], r['result']) == (stamp['q'], 'OK')
            and {key, f'head/{block}'} <= set(r['affected_keys']) and r['decision_digest'] ==
            T.payload_hash({k:r[k] for k in ('q', 'result', 'payload_hash', 'affected_keys')}), D.REFUSED_RECEIPT)
        def resolve(candidate, previous):
            require(candidate == head and previous.partition == service.p and previous.revision == original.mod_revision-1,
                D.REFUSED_PREDECESSOR)
            if second:
                from mesh.runtime.native_trained_history import check_clock
                check_clock(initial, previous, head, stamp['checked_unix_ms'])
                return self._resolve(candidate, previous, checked_ms=stamp['checked_unix_ms'],
                                     committed=dict(served=stamp['served']))
            start = previous.decoded(rows(block).parent, S.NATIVE_INITIAL_PARENT)['assigned_unix_ms']
            require(start <= stamp['checked_unix_ms'] < start + initial.run['timing']['T_ready'], D.REFUSED_DEADLINE)
            return self._resolve(candidate, previous, checked_ms=stamp['checked_unix_ms'],
                committed=dict(served=stamp['served']))
        return resolve

    def resolve(self, head, reads, *, preverified=None):
        return self._resolve(head, reads, checked_ms=None, committed=None, preverified=preverified)

    def _resolve(self, head, reads, *, checked_ms, committed, preverified=None):
        block = head['block']
        from mesh.runtime.native_trained_effect import selected
        if selected(self.service.ro, head):
            from mesh.runtime.native_trained_w6 import guard
            return guard(self.service,self.initial,head,reads,checked_ms=checked_ms,committed=committed)
        key = rows(block)
        signed = reads.get(key.proof)
        require(signed is not None and head['term'] == head['fold_seq'] == 1 and
            ids.sha256(signed.value) == head['verifier_digest'], D.REFUSED_RECEIPT)
        guard = self.guard(reads, block, signed.value, checked_ms=checked_ms, committed=committed,
                           preverified=preverified)
        check_proof_receipt(self.initial, reads, block, signed)
        return guard

    def committed(self, head, reads):
        guard, original = self.committed_guard(head, reads)
        return guard, original.revision

    def committed_guard(self, head, reads, *, extra_keys=()):
        """Resolve W6 only from the actual physical home at E's parent revision."""
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.native_training_reads import read_rows
        service = self.service
        require(type(reads) is T.Reads and reads.partition == service.p, D.REFUSED_BINDING)
        # historical authenticates the head row, its MVCC version, and the
        # qualification time/operation receipt at that exact head commit.
        resolve = self.historical(head, reads)
        revision = reads.get(f'head/{head["block"]}').mod_revision - 1
        require(revision > 0, D.REFUSED_RECEIPT)
        deadline, cancel = service.store.request_context
        budget = ReadBudget(deadline, cancel)
        keys = tuple(dict.fromkeys((*self.read_keys(head), *extra_keys)))
        physical = read_rows(service.store, [service.p.key(k) for k in keys],
            revision=revision, budget=budget)
        original = T.Reads(service.p, revision, physical)
        guard = resolve(head, original)
        require(type(guard) is T.CandidateGuard and all(service.p.key(k) in physical for k in guard.read_keys()),
            D.REFUSED_RECEIPT)
        budget.check()
        return guard, original


def publish(actor, *, block, signed, pid, inc, pubkey, package, budget):
    from mesh.runtime.fleet_proofs import verify_candidate_signature
    require(type(actor) is election.NativeInitialVerifier, D.RETRY_NOT_LEADER)
    initial, service = actor.initial, actor.service
    verifier, _, _ = election.selection(initial, block)
    require((pid, inc) == (verifier['participant_id'], verifier['incarnation'])
        and ids.participant_id(pubkey) == pid, D.REFUSED_ROLE)
    body = envelope.verify('candidate-preimage', signed, pubkey, max_size=S.CONTROL_BYTES)
    S.CANDIDATE_PREIMAGE.decode(body.body_bytes)
    proof = service.candidate_source
    require(type(proof) is NativeFirstProofSource, D.RETRY_UNAVAILABLE)
    key = rows(block)
    q, scope = proof_q(initial, block), T.q_key('native-first-proof', block)
    replay = S.rest('replay', 'index', scope)
    phash = T.payload_hash(dict(block=block, signed=signed))

    def build(reads):
        budget.check()
        tx = initial.opening_transaction(service, reads, actor.guard, role='replicas')
        service._package(reads, package)
        initial.authorize(service, tx, reads, block)
        member = initial.authorize(service, tx, reads, verifier['block'])
        require(member['node_pubkey'] == pubkey and member['package_digest'] == package, D.REFUSED_PACKAGE)
        guard = proof.guard(reads, block, signed)
        verify_candidate_signature(body.body_bytes, signed, inputs=guard.inputs)
        for k in (*guard.read_keys(), f'head/{block}'):
            tx.row(k, reads.get(k))
        for k, raw in ((key.evidence, EMPTY), (key.filtered_set, EMPTY), (key.consumed_vector, EMPTY),
                       (key.cut, guard.cut_bytes()), (key.proof, signed)):
            tx.absent(k).put(k, raw)
        tx.charge_replay(scope, reads.get(replay), live_window=initial.run['replay_window_keys'],
            source_lineage=initial.run['lineage_id'])
        tx.receipt(q, phash, 'OK', S.binding_of(initial.run))
        tx.compares[:] = list(dict.fromkeys(tx.compares))
        start = S.NATIVE_INITIAL_PARENT.decode(guard.inputs.parent_bytes)['assigned_unix_ms']
        require(start <= actor.clock() < start + initial.run['timing']['T_ready'], D.REFUSED_DEADLINE)
        budget.check()
        return tx

    with actor.store.request_deadline(budget.deadline), actor.store.request_cancellation(budget.cancel):
        budget.check()
        out = T.commit(actor.store, actor.p, q=q, phash=phash,
            read_suffixes=(*proof.read_keys(dict(block=block, term=1, fold_seq=1)), replay), build=build, attempts=1)
        budget.check()
        return out


def validate_source(element, run, combined):
    """Authenticate the step-zero W6 cut and its empty vectors in discovery."""
    require(run.get('native_initialization', {}).get('v') == 3 and combined is not None and
        element['partition'] == '0', D.REFUSED_POLICY)
    suffix = element['k'].split('/')
    require(len(suffix) == 2 and suffix[1].isascii() and suffix[1].isdecimal()
        and str(int(suffix[1])) == suffix[1] and int(suffix[1]) < 128, D.REFUSED_BINDING)
    block = int(suffix[1])
    key = rows(block)
    require(element['k'] in (key.cut, key.evidence, key.filtered_set, key.consumed_vector), D.REFUSED_BINDING)
    records = {e['k']:e['row'] for e in combined if (e['domain'], e['partition']) == ('ownership', '0')}
    require(records.get(element['k']) == element['row'] and
        all(records.get(k) == EMPTY for k in (key.evidence, key.filtered_set, key.consumed_vector))
        and all(k in records for k in (key.parent, key.assignment, key.cut, key.proof)), D.REFUSED_RECEIPT)
    from mesh.runtime.native_trained_history import prior_signature
    signed = prior_signature(run, records, block)
    assignment = S.ASSIGNMENT_EVIDENCE.decode(records[key.assignment])
    member = next((e['row'] for e in combined if (e['domain'], e['partition'], e['k']) ==
        ('members', '0', 'part/'+assignment['verifier_pid'])), None)
    from mesh.control import members as M
    require(member is not None, D.REFUSED_AUTH)
    subject = M.PARTICIPANT_RECORD.decode(member)
    require((subject['participant_id'], subject['incarnation']) ==
        (assignment['verifier_pid'], assignment['verifier_inc']) and
        ids.participant_id(subject['node_pubkey']) == assignment['verifier_pid'], D.REFUSED_AUTH)
    proof = S.CANDIDATE_PREIMAGE.decode(envelope.verify('candidate-preimage', signed,
        subject['node_pubkey']).body_bytes)
    cut = S.CANDIDATE_CUT.decode(records[key.cut])
    require(S.binding_of(cut) == S.binding_of(proof) == S.binding_of(assignment) == S.binding_of(run)
        and (cut['kind'], cut['block'], cut['object_id'], cut['term'], cut['sequence'], cut['generation']) ==
        ('fold', block, str(block), 1, 1, run['standby_policy']['standby_generation'])
        and (proof['kind'], proof['object_id'], proof['term'], proof['cut_cid']) ==
        ('fold', str(block), 1, ids.cid(records[key.cut])) and proof['assignment_cid'] == cut['assignment_cid']
        and proof['parent_cid'] == cut['parent_cid'], D.REFUSED_BINDING)
    for name, physical in (('parent', key.parent), ('assignment', key.assignment), ('evidence', key.evidence),
                           ('filtered_set', key.filtered_set), ('consumed_vector', key.consumed_vector)):
        raw = records[physical]
        require((cut[name+'_cid'], cut[name+'_digest']) == (ids.cid(raw), ids.sha256(raw)), D.REFUSED_DIGEST)


def ingress(ctx, value):
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.committed_reads import ReadBudget
    require(type(value) is dict and set(value) == {'kind', 'block', 'signed'} and
        value['kind'] == 'native-first-proof' and type(value['block']) is int and 0 <= value['block'] < 128 and
        type(value['signed']) is bytes and 0 < len(value['signed']) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
    service = _service(ctx)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    require(runtime is not None and runtime.store is service.store and runtime.ro == service.ro
        and service.ro.get('native_initialization', {}).get('v') == 3, D.REFUSED_POLICY)
    from mesh.runtime.native_initial_composition import local_verifier
    actor = local_verifier(runtime, service)
    require(actor.service.ro == service.ro, D.REFUSED_BINDING)
    return publish(actor, block=value['block'], signed=value['signed'], pid=ctx.participant_id,
        inc=ctx.incarnation, pubkey=ctx.signer_key, package=ctx.package_digest,
        budget=ReadBudget(ctx.deadline, getattr(ctx, 'cancel', None)))
