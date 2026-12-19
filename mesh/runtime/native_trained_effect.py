"""Bind the original screened native inputs and qualified code result to E's publishing CAS."""
from contextlib import contextmanager
from contextvars import ContextVar

from mesh.control import schema as S
from mesh.runtime import native_fold_observation_store as O, native_trained_w6 as W
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


_CONTEXT = ContextVar('native_trained_publication_context', default=None)


def selected(run, head):
    return (run.get('native_initialization',{}).get('v') == 3 and 'native_fold_round' in run and
            (head['term'],head['fold_seq']) == (1,2))


@contextmanager
def publication(ctx):
    token = _CONTEXT.set(ctx)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def pending_key(run, head):
    if selected(run,head):
        return S.rest('proof-trained-w6-signature',head['block'],1,2)
    return S.rest('verifier',head['block'])


def apply(service, tx, reads, head, body, previous):
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.fleet_native_fold_observation import RECORD, MAX_RECORD
    from mesh.runtime.fleet_native_fold_transport import original_root
    from mesh.runtime.native_first_proof import NativeFirstProofSource
    from mesh.runtime.native_fold_source import _source, scope, validate
    ctx = _CONTEXT.get()
    require(ctx is not None and E._service(ctx) is service, D.RETRY_UNAVAILABLE)
    require('verification_policy' in service.ro and type(service.candidate_source) is NativeFirstProofSource
            and service.candidate_source.service is service, D.REFUSED_RECEIPT)
    initial = service.candidate_source.initial
    block = head['block']
    o, i, p, _ = O.keys(initial.run_cid,block)
    require(all(reads.get(k) is not None for k in (o,i,p)) and previous is not None
            and E.HEAD.encode(previous) == reads.get(p).value, D.REFUSED_PREDECESSOR)
    query, original_aggregation = O.original(reads.get(i).value)
    validate(query)
    require(query['block'] == block, D.REFUSED_BINDING)
    def consume(source, native, plan, compares, boundary):
        require(source.inputs.parent == reads.get(p).value and len(plan.result.accepted) == 1, D.REFUSED_PREDECESSOR)
        item, = plan.result.accepted
        require(item.raw == query['packet'] and item.weight > 0, D.REFUSED_CAPACITY)
        proof = service.candidate_source.resolve(head, reads)
        observation = envelope.verify(RECORD,reads.get(o).value,proof.inputs.verifier_pubkey,max_size=MAX_RECORD).body
        model = reads.get(W.keys(initial,block)[-2]).value
        require(original_root(source.manifest,original_aggregation) == observation['input_root']
                and body['model'] == model and proof.inputs.parent_bytes == source.inputs.parent
                and ids.cid(proof.inputs.prepared.raw) == observation['state_cid']
                and proof.inputs.filtered_set_bytes == cbor.encode([ids.cid(item.raw)]), D.REFUSED_DIGEST)
        vector = [dict(stream_id=item.contribution.participant_id,seq=item.contribution.sequence)]
        require(body['contribution_ids'] == head['consumed_vector'] == vector
                and cbor.encode(vector) == proof.inputs.consumed_vector_bytes, D.REFUSED_BINDING)
        for key in O.keys(initial.run_cid,block):
            row = reads.get(key)
            require(row is not None and native.cut._rows.get(('ownership',service.p.partition,key)) == row.value
                    and row.mod_revision <= native.cut._source('ownership',service.p.partition)['revision'],
                    D.HEAD_BELOW_FLOOR)
        tx.compares.extend(compares)
        native.consumer.persist(plan,tx=tx,reads=reads,object_id=str(block),round_id=2)
        # The signed observation and the captured frame must pass against
        # the same full W6 at this original physical revision. Independently
        # reread the frame pages and conjoin its candidate guard before
        # closing the live owner/verifier sources.
        service._check_candidate(tx, reads, head, body['model'], plan, proof)
        source.check()
        boundary()
        return plan
    with scope(ctx,service):
        return _source(ctx,query,owner_publication=consume)


def pin_publication(store, tx, reads, q):
    """Keep the trained E effect inside the original CAS and operation ceiling."""
    from mesh.control.client import Cmp
    from mesh.control.native_source_clock import finalize
    from mesh.runtime.native_training_reads import pin_local_versions

    pin_local_versions(tx, reads)
    finalize(tx)
    if tx.op_count <= tx.max_ops:
        return

    # Compare every selected original predicate in one linearizable read.
    # An absent key present at commit must then have a later CREATE. A
    # deleted leased row fails its retained LEASE comparison, and a changed
    # or recreated leased row must have a later MOD, even for the same bytes
    # and lease. Other positive MOD pins (including all historical inputs)
    # and the operation's explicit receipt absence remain in the final CAS.
    receipt = tx.p.key('op/' + q)
    absence = [c for c in tx.compares if c.key != receipt and c.range_end is None
               and (c.target, c.result, c.value) == ('VERSION', 'EQUAL', 0)]
    leased = {c.key for c in tx.compares if c.range_end is None and c.target == 'LEASE'
              and c.result == 'EQUAL' and c.value != 0}
    changes = [c for c in tx.compares if c.key in leased and c.range_end is None
               and c.target == 'MOD' and c.result == 'EQUAL' and c.value > 0]
    groups = {}
    for c in changes:
        # Keep high-frequency member/session and ownership/auth namespaces
        # separate. An unrelated mutation inside a range can lose the CAS.
        prefix = c.key.split('/', 5)[:5]
        groups.setdefault(tuple(prefix), []).append(c)
    selected = set(absence + changes)
    if not selected:
        return
    require(len(selected) <= tx.max_ops, D.REFUSED_LIMIT)
    original = store.txn([c for c in tx.compares if c in selected], [])
    require(original.succeeded, D.REFUSED_PREDECESSOR)
    require(0 < original.revision < (1 << 63)-1, D.REFUSED_LIMIT)

    def since(rows, target):
        keys = [c.key for c in rows]
        return Cmp(min(keys), target, 'LESS', original.revision + 1,
                   range_end=max(keys) + chr(0))

    final = [c for c in tx.compares if c not in selected]
    for rows in groups.values():
        final.append(since(rows, 'MOD'))
    if absence:
        by_partition = {}
        for c in absence:
            by_partition.setdefault(tuple(c.key.split('/', 4)[:4]), []).append(c)
        spans = by_partition.values()
        if len(final) + len(spans) + len(tx.success) > tx.max_ops:
            spans = [absence]
        final.extend(since(rows, 'CREATE') for rows in spans)
    tx.compares[:] = final
