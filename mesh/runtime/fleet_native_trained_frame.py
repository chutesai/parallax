"""Select the verified trained W6 for the original owner's journaled frame."""
import time

from mesh.control import schema as S
from mesh.control.native_fold_round import coordinates
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.runtime import native_fold_observation_store as O, native_trained_w6 as W
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_initial_publish import CutRecords
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def proof(owner, cut, *, block, model, contribution_ids, consumed_vector, boundary, chunk, previous, physical=None):
    from mesh.control import native_replay_job as J
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.fleet_native_fold_observation import MAX_RECORD, RECORD
    from mesh.runtime.fleet_proofs import candidate_preimage, verify_candidate_signature
    from mesh.runtime.native_trained_proof import inputs

    initial = NativeInitialization.from_cut(owner, cut)
    learner, run = owner.learner, initial.run
    require(initial.has_initial_parent and 'native_fold_round' in run and type(block) is int and
            block in initial.owners and type(chunk) is int and chunk == 0, D.REFUSED_POLICY)
    pid, inc = learner.pid, learner.inc
    holder = initial.owners[block]
    require((holder['participant_id'], holder['incarnation']) == (pid, inc) and
            (previous['block'], previous['term'], previous['fold_seq']) == (block, 1, 1), D.REFUSED_TERM)
    rows = CutRecords(cut, block)
    ak, ik, pk, _ = O.keys(initial.run_cid, block)
    r = W.rows(initial, block)
    mk = W.keys(initial, block)[-2]
    for key in (ak, ik, pk, mk, r.proof, r.assignment):
        require(rows.get(key) is not None, D.REFUSED_RECEIPT)
    parent = E.HEAD.encode(previous)
    require(rows.get(pk).value == parent and rows.get(mk).value == model, D.REFUSED_PREDECESSOR)
    signed = rows.get(r.proof).value
    W.receipt(initial, rows, block, model, signed)
    query, aggregation = O.original(rows.get(ik).value)
    require(aggregation is not None and query['block'] == block, D.REFUSED_BINDING)
    member = cut.current_participant(pid).value
    job = J.job(envelope.verify(J.JOB, query['original']['job'], member['node_pubkey']).body, run)
    require((member['incarnation'], member['node_pubkey'], job['participant_id'], job['incarnation']) ==
            (inc, learner.identity.node_pubkey, pid, inc), D.REFUSED_AUTH)
    verifier = cut.current_participant(job['worker_pid']).value
    require(verifier['incarnation'] == job['worker_inc'] and verifier['status'] == 'live' and
            ids.participant_id(verifier['node_pubkey']) == job['worker_pid'], D.REFUSED_AUTH)
    observed = envelope.verify(RECORD, rows.get(ak).value, verifier['node_pubkey'], max_size=MAX_RECORD).body
    from mesh.control.native_checkpoint_source import source
    grants = {k:v for (d,p,k),v in cut._rows.items() if (d,p) == ('grants','0')}
    _, expected = source(grants, run, participant_id=pid, incarnation=inc, sequence=job['sequence'])
    step, _ = coordinates(run, parent=parent, aggregation=aggregation, packet=query['packet'],
                          source_step=expected['after']['steps'])
    vector = [dict(stream_id=pid, seq=job['sequence'])]
    require(type(boundary) is int and boundary == step and contribution_ids == consumed_vector == vector
            and rows.get(r.consumed_vector) is not None and rows.get(r.consumed_vector).value == cbor.encode(vector),
            D.REFUSED_BINDING)
    # The MAC checks the full local pages. The owner signs only the exact
    # independently screened state and original parent on its new read cut.
    from mesh.runtime import fleet_state_pages as P
    descriptor = P.describe(model, run_object=run, block=block, term=1, fold_seq=2)
    require(descriptor is not None and (descriptor['v'], descriptor['term'], descriptor['fold_seq']) == (5,1,2)
            and descriptor['state_cid'] == observed['state_cid'] and descriptor['rank_digests'] ==
            observed['rank_digests'], D.REFUSED_DIGEST)
    if physical is not None:
        candidate = inputs(initial, rows, block, grants=grants, parent=parent, state=physical,
                           owner_key=member['node_pubkey'], verifier_key=verifier['node_pubkey'])
        verify_candidate_signature(candidate_preimage(candidate), signed, inputs=candidate)
    else:
        from mesh.control.services.native_initial_verifier import selection
        _, assignment, context = selection(initial, block, sequence=2)
        from mesh.control.services import native_trained_verifier
        native_trained_verifier.receipt(rows, initial, block, parent, assignment, context)
        combined = [dict(domain=d, partition=p, k=k, row=v) for (d,p,k),v in cut._rows.items()]
        W.validate_source(dict(domain='ownership', partition='0', k=r.proof, row=signed), run, combined)
    cut._participant_fences()
    cut._check_current()
    require(time.time_ns()//1_000_000 < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
    return ids.sha256(signed), job['expiry_unix_ms']


def prepare(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_cpu_frame import prepare as journal
    budget = ReadBudget(deadline, cancel)
    fleet.learner._check()
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    block = body['block']
    previous = cut.head(block).value
    local = fleet.state_pages_for(deadline=deadline, cancel=cancel)
    captured = W.proposal(cut._run, block, body['model'],
                          lambda cid:local.read(cid, deadline=deadline, cancel=cancel), budget)
    proof(fleet, cut, **body, previous=previous, physical=captured)
    budget.check()
    return journal(fleet, body, deadline=deadline, cancel=cancel)
