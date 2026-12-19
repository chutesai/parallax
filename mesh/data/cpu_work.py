"""Independent read-side CPU numerical work evidence, never an authorization.

G's canonical verifier owns the mutation. This consumer uses the actual
accepted cut, original grant/signature and full original Complete receipt. It
cannot turn input counts, local counters or an unsigned row into productive
work. FAA still requires its payload/norm/base/RNG-specific source and CAS.
"""
from dataclasses import dataclass

from mesh.control import schema as S, txn as T
from mesh.data.grants import RANGE
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_RECEIPT):
    if not ok:
        raise DynError(status, 'CPU work requires original accepted G evidence')


def observed_work_completion(cut, range_id, *, participant_id, incarnation):
    """Read a named subject's signed result and original Complete at this cut."""
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    run = cut._run
    require(run['v'] == 2 and run.get('cpu_execution', {}).get('work_verifier') == 'bit-exact-cpu-replay-v1',
            D.REFUSED_POLICY)
    require(ids.is_hex32(range_id), D.RECORD_REJECTED)
    result = cut.record('grants', 'cpu-work/'+range_id, S.CPU_WORK_RESULT)
    value = result.value
    require((value['participant_id'], value['incarnation'], value['range_id']) ==
            (participant_id, incarnation, range_id), D.WRONG_INCARNATION)
    subject = next((s for s in run['cpu_execution']['subjects']
                    if s['participant_id'] == participant_id), None)
    member = cut.current_participant(participant_id).value
    require(subject is not None and member['node_pubkey'] == subject['node_pubkey']
        and (member['incarnation'], member['status'], member['owner_eligibility']) ==
            (incarnation, 'live', False), D.REFUSED_AUTH)
    measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        subject['measurement'], member['node_pubkey']).body_bytes)
    report = S.validate_cpu_work_report(run,S.CPU_WORK_REPORTS.decode(
        envelope.verify('cpu-work-report', value['report'], member['node_pubkey']).body_bytes))
    require(S.binding_of(value) == S.binding_of(report) == cut.binding
        and ids.sha256(value['report']) == value['report_digest']
        and all(report[k] == value[k] for k in ('participant_id','incarnation','range_id',
            'capture_seq','before_digest','after_digest','input_tokens','loss'))
        and report['productive_tokens'] == value['productive_unmasked_tokens'] == sum(report['mask']) == 7
        and report['package_digest'] == member['package_digest'] == measurement['package_digest']
        and member['capacity_class'] == measurement['capacity_class']
        and report['recipe_cid'] == run['model']['recipe_cid'], D.REFUSED_DIGEST)
    receipt, proof = cut._completion_receipt(range_id, 0, home=result.proof.partition)
    body = dict(range_id=range_id, part=0, tokens=8)
    body.update(payload_hash=T.payload_hash(body), cpu_work=value['report'])
    q = T.q_key('complete', range_id, 0)
    require(S.binding_of(receipt) == cut.binding and receipt['q'] == q and receipt['result'] == 'OK'
        and receipt['payload_hash'] == T.payload_hash(body)
        and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
            ('q','payload_hash','result','affected_keys')})
        and {'cpu-work/'+range_id, S.rest('cpu-progress',participant_id,incarnation),
             S.rest('part',range_id,0)} <= set(receipt['affected_keys']))
    require(proof.proof == result.proof)
    cut._participant_fences()
    cut._check_current()
    return result, receipt


@dataclass(frozen=True, init=False)
class CpuWorkEvidence:
    range_id: str
    capture_seq: int
    completed_input_tokens: int
    productive_unmasked_tokens: int
    before_digest: bytes
    after_digest: bytes
    loss: float
    grant_raw: bytes
    result_raw: bytes
    signed_report: bytes
    receipt_raw: bytes
    source_proof: object

    def __init__(self):
        raise DynError(D.REFUSED_AUTH, 'use CpuWorkEvidence.from_cut')

    @classmethod
    def from_cut(cls, cut, range_id):
        require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
        result, receipt = observed_work_completion(cut, range_id,
            participant_id=cut.participant_id, incarnation=cut.incarnation)
        value = result.value
        grant, home, original = cut._issued_record(range_id)
        require(value['grant_bytes'] == RANGE.encode(grant)
            and (grant['token_count'], grant['remaining_tokens'], grant['part_count']) == (8,8,1))
        parts = cut.corpus_manifest().parts(grant['visit_interval'])
        require(len(parts) == 1 and parts[0]['tokens'] == 8 and parts[0]['tile_part'] == 0)
        require(home == result.proof.partition and result.proof == original.proof)
        cut._participant_fences()
        cut._check_current()
        answer = object.__new__(cls)
        for key, data in dict(range_id=range_id, capture_seq=value['capture_seq'],
            completed_input_tokens=value['input_tokens'], productive_unmasked_tokens=value['productive_unmasked_tokens'],
            before_digest=value['before_digest'], after_digest=value['after_digest'], loss=cbor.from_f64be(value['loss']), grant_raw=value['grant_bytes'],
            result_raw=result.raw, signed_report=value['report'], receipt_raw=S.OPERATION_RECEIPT.encode(receipt),
            source_proof=result.proof).items():
            object.__setattr__(answer, key, data)
        return answer
