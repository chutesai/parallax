"""Sign W6 over independently measured full native state on the installed verifier MAC."""
import time

from mesh.control import schema as S
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.runtime import fleet_state_pages as P, native_fold_observation_store as store
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_fold_query import received
from mesh.runtime.fleet_native_initial_publish import CutRecords
from mesh.runtime.fleet_native_job_transport import _store
from mesh.runtime.fleet_proofs import candidate_preimage, verify_candidate_signature
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeTrainedProofSign'


def request(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_pages import read_verified_state
    from mesh.runtime.native_trained_proof import inputs
    learner = fleet.learner
    run = learner.run_object
    require(run.get('native_initialization', {}).get('v') == 3 and 'native_fold_round' in run, D.REFUSED_POLICY)
    require(type(body) is dict and set(body) in ({'block'}, {'block','model'}) and type(body['block']) is int
            and 0 <= body['block'] < 128, D.REFUSED_BINDING)
    if 'model' in body:
        require(type(body['model']) is bytes and 0 < len(body['model']) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    learner._check()
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    block = body['block']
    initial = NativeInitialization.from_cut(fleet, cut)
    rows = CutRecords(cut, block)
    _, ik, _, _ = store.keys(initial.run_cid, block)
    original = rows.get(ik)
    require(original is not None, D.REFUSED_RECEIPT)
    query, _ = store.original(original.value)
    from mesh.runtime.native_fold_source import validate
    validate(query)
    job, origin, sender = received(fleet, query, budget)
    require((job['worker_pid'],job['worker_inc']) == (learner.pid,learner.inc)
            and origin.head_cid == cut.head_cid == sender.head_cid and query['block'] == block, D.REFUSED_ROLE)
    peer = sender.current_participant(job['participant_id']).value
    me = origin.current_participant(learner.pid).value
    require(me['node_pubkey'] == learner.identity.node_pubkey, D.REFUSED_AUTH)
    parent = cut.head(block).raw
    def current():
        for original_cut in (cut,origin,sender):
            original_cut._participant_fences()
            original_cut._check_current()
        learner._check()
        require(time.time_ns()//1_000_000 < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
        budget.check()
    current()
    from mesh.runtime.fleet_native_fold_observation import retained_model
    key = ids.cid(cbor.encode([initial.run_cid, block, 1, 2]))
    model = retained_model(fleet, key, budget)
    require(model is not None and ('model' not in body or body['model'] == model), D.REFUSED_RECEIPT)
    doc = P.describe(model, run_object=run, block=block, term=1, fold_seq=2)
    require(doc is not None and (doc['v'],doc['block'],doc['term'],doc['fold_seq']) == (5,block,1,2), D.REFUSED_BINDING)
    pages = fleet.state_pages_for(deadline=deadline,cancel=cancel)
    def fetch(cid):
        current()
        return pages.read(cid, deadline=deadline, cancel=cancel)
    measured_state = read_verified_state(doc, fetch, run_object=run, deadline=deadline, cancel=cancel)
    grants = {k:v for (d,p,k),v in sender._rows.items() if (d,p) == ('grants','0')}
    candidate = inputs(initial, rows, block, grants=grants, parent=parent, state=measured_state,
                       owner_key=peer['node_pubkey'], verifier_key=me['node_pubkey'])
    preimage = candidate_preimage(candidate)
    def sign():
        current()
        return dict(signed=envelope.sign('candidate-preimage', preimage, learner.identity.seed))
    current()
    reply = _store(fleet,'native_trained_proof_sign',key,preimage,sign,budget=budget)
    verify_candidate_signature(preimage,reply['signed'],inputs=candidate)
    current()
    return dict(signed=reply['signed'], model=model) if 'model' not in body else dict(signed=reply['signed'])
