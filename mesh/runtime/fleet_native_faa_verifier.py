"""Cold kernel verification from a second restored rank at its optimizer boundary."""
import time
from contextlib import closing
from types import SimpleNamespace

from mesh.control import schema as S, txn as T
from mesh.control.native_faa_seed import NAMES, validate
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.control.services.native_initial_verifier import faa_selection
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_proofs import candidate_preimage
from mesh.runtime.join_control_pack import require
from mesh.runtime import native_faa_assignment as A
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


class ServiceRows:
    def __init__(self, cut):
        self.cut = cut

    def get(self, key):
        self.cut._check_current()
        self.cut._source('services', '0')
        raw = self.cut._rows.get(('services','0',key))
        return None if raw is None else SimpleNamespace(value=raw)

    def decoded(self, key, schema):
        row = self.get(key)
        return None if row is None else schema.decode(row.value)


def request(fleet, op, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_job_transport import _store
    from mesh.runtime.fleet_native_window import qualified_owner, reader_for
    signing = op == 'NativeFaaFirstSign'
    require(type(body) is dict and set(body) == ({'name','state_cid'} if signing else {'name'})
            and body['name'] in NAMES, D.REFUSED_BINDING)
    name = body['name']
    budget = ReadBudget(deadline, cancel)
    budget.check()
    learner = fleet.learner
    learner._check()
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    require(cut.policy().value['run_status'] in ('OPENING','GENESIS'), D.REFUSED_STATE)
    initial = NativeInitialization.from_cut(fleet, cut)
    verifier, _, _ = faa_selection(initial, name)
    assigned = (learner.pid, learner.inc) == (verifier['participant_id'], verifier['incarnation'])
    rows = ServiceRows(cut)
    def current():
        cut._participant_fences()
        cut._check_current()
        learner._check()
        budget.check()
    if signing:
        require(assigned, D.REFUSED_ROLE)
        member = cut.current_participant(learner.pid).value
        pub = learner.identity.node_pubkey
        require(member['node_pubkey'] == pub and not member.get('pending_revoke_id') and
                member['incarnation'] == learner.inc and ids.participant_id(pub) == learner.pid and
                member['capacity_class'] == initial.owners[verifier['block']]['capacity_class'] and
                qualified_owner(reader_for(fleet, cut)), D.REFUSED_AUTH)
        proof, _ = A.inputs(rows, initial, name, learner.session.anchors.control_pubkey, pub, current)
        raw = candidate_preimage(proof)
        require(body['state_cid'] == ids.cid(proof.prepared.raw), D.REFUSED_DIGEST)
        def sign():
            current()
            return dict(kind='native-faa-first-proof', name=name,
                        signed=envelope.sign('candidate-preimage', raw, learner.identity.seed))
        result = _store(fleet, 'native_faa_initial_signature', cbor.encode([initial.run_cid, name]), raw,
                        sign, budget=budget)
        require(envelope.verify('candidate-preimage', result['signed'], pub).body_bytes == raw, D.PAYLOAD_FORK)
    else:
        result = dict(assigned=assigned, issued=rows.get('native-faa-origin/'+name) is not None,
                      run_cid=initial.run_cid)
    current()
    return result


def serve(bootstrap, backend):
    from mesh.runtime.fleet_native_faa_install import _resident
    from mesh.runtime.fleet_native_faa_publish import ElectedFaaPublication
    from mesh.runtime.native_faa_seed import encode_initial
    from mesh.runtime.native_faa_first_proof import decision

    class Publication(ElectedFaaPublication):
        def _action(self):
            return ('proof', self.identity['proof'], None) if self.value['index'] == 0 else None

        def consume_reply(self, kind, body, reply):
            value = cbor.decode(reply['body'])
            require(type(value) is dict and set(value) == {'receipt','revision'} and
                    type(value['revision']) is int and value['revision'] > 0, D.REFUSED_RECEIPT)
            receipt = S.OPERATION_RECEIPT.validate(value['receipt'])
            q, phash = decision(self.name, self.identity['signed_run'], body['signed'])
            keys = A.keys(self.name)
            require(S.binding_of(receipt) == S.binding_of(self.run) and
                    (receipt['q'],receipt['result'],receipt['payload_hash']) == (q,'OK',phash)
                    and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                        ('q','result','payload_hash','affected_keys')})
                    and {keys.proof, keys.cut, keys.consumed_vector, keys.evidence, keys.filtered_set}
                    <= set(receipt['affected_keys']), D.REFUSED_RECEIPT)

    run = bootstrap.inputs.run_object
    policy = validate(run)
    if bootstrap.check()['run_status'] == 'TRAINING':
        return
    budget = ReadBudget(bootstrap._end, bootstrap.fleet.client.endpoint.cancel)
    for name in NAMES:
        while True:
            budget.check()
            work = bootstrap.request('NativeFaaFirstWork', dict(name=name))
            require(type(work) is dict and set(work) == {'assigned','issued','run_cid'}
                    and all(type(work[k]) is bool for k in ('assigned','issued'))
                    and ids.is_cid(work['run_cid']), D.REFUSED_BINDING)
            if not work['assigned'] or work['issued']:
                break
            require(not budget.cancel.wait(min(.05, max(0, budget.deadline-time.monotonic()))), D.REVOKED)
        if not work['assigned']:
            continue
        with _resident(backend, budget) as (tensor, boundary):
            raw = encode_initial(run, name=name, config=policy['configs'][name], tensor=tensor, boundary=boundary)
            state_cid = ids.cid(raw)
            require(state_cid == policy['states'][name], D.REFUSED_DIGEST)
        proof = bootstrap.request('NativeFaaFirstSign', dict(name=name, state_cid=state_cid))
        require(type(proof) is dict and set(proof) == {'kind','name','signed'} and
                (proof['kind'],proof['name']) == ('native-faa-first-proof',name), D.REFUSED_BINDING)
        with closing(Publication(bootstrap, name, 'verifier', dict(layout='native-faa-first-proof-v1',
                signed_run=work['run_cid'], proof=proof))) as publisher:
            publisher.publish(None)
