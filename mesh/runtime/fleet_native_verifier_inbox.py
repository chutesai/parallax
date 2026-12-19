"""Discover an already issued G assignment for this installed verifier."""
from dataclasses import dataclass
from pathlib import Path
import os
import time

from mesh.control import schema as S, txn as T
from mesh.data.native_verification import NativeVerificationWork, receipt_body
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeVerificationInbox'


def assigned(cut, pid, inc, *, include_work=False):
    from mesh.control.native_worker_policy import worker
    run = cut._run
    require(run.get('native_departure', {}).get('v') == 2 and 'native_numerical_work' in run, D.REFUSED_POLICY)
    worker(run, pid, inc)
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    cut._source('grants', '0')
    rows = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0')}
    slot = rows.get(S.rest('native-verification-slot', pid, inc))
    if slot is None:
        return {}
    identity = cbor.decode(slot)
    require(type(identity) is dict and set(identity) == {'assignment_cid'} and
            ids.is_cid(identity['assignment_cid']), D.REFUSED_BINDING)
    matches = []
    for name, raw in rows.items():
        if name.startswith('native-verification-assignment/'):
            cut.budget.check()
            row = cbor.decode(raw)
            require(type(row) is dict and set(row) == {'request', 'assignment'} and
                    all(type(b) is bytes for b in row.values()), D.REFUSED_BINDING)
            if ids.cid(row['assignment']) == identity['assignment_cid']:
                matches.append((name, row))
    require(len(matches) == 1, D.REFUSED_RECEIPT)
    name, row = matches[0]
    from mesh.control import native_replay_job
    from mesh.data.native_verification import NativeVerification
    from mesh.wire import envelope
    request = NativeVerification._request(row['request'])
    value = native_replay_job.job(envelope.open_envelope(request['job'])['_body'], run)
    subject = value['participant_id'], value['incarnation']
    sequence = value['sequence']
    q = T.q_key('native-verification-issue', *subject, sequence)
    require(name == S.rest('native-verification-assignment', *subject, sequence) and
            rows.get(S.rest('native-verification-subject', *subject)) == slot and
            S.rest('native-verification-result', *subject, sequence) not in rows and 'op/'+q in rows,
            D.REFUSED_PREDECESSOR)
    original = NativeVerificationWork(row['request'], row['assignment'], rows['op/'+q])
    assignment = original.validate(run)
    receipt = receipt_body(original.authorization, q, run, name)
    require(receipt['payload_hash'] == T.payload_hash(dict(request=original.request)) and
            (assignment['verifier_pid'], assignment['verifier_inc']) == (pid, inc), D.REFUSED_RECEIPT)
    require(time.time_ns()//1_000_000 < assignment['original_expiry_unix_ms'], D.REFUSED_DEADLINE)
    identity = dict(participant_id=subject[0], incarnation=subject[1], sequence=sequence,
                expiry_unix_ms=assignment['original_expiry_unix_ms'])
    if include_work:
        identity['work_cid'] = ids.cid(original.encode())
    return identity


def request(fleet, body, *, deadline, cancel):
    learner = fleet.learner
    require(type(body) is dict and (not body or (set(body) == {'v'} and
            type(body['v']) is int and body['v'] == 2)), D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.REFUSED_STATE)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    learner._check()
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    require(cut._run == learner.run_object and (cut.participant_id, cut.incarnation) ==
            (learner.pid, learner.inc), D.REFUSED_BINDING)
    value = assigned(cut, learner.pid, learner.inc, include_work='v' in body)
    cut._participant_fences()
    cut._check_current()
    learner._check()
    budget.check()
    return dict(work=value)


@dataclass(frozen=True)
class NativeVerificationTurn:
    fleet: object
    participant_id: str
    incarnation: int
    sequence: int
    work_cid: bytes
    deadline: float

    def execute(self, resident):
        from mesh.runtime.fleet_provider import NativeExecution, RankFleetProvider
        from mesh.runtime.fleet_native_job_transport import execute
        require(type(self.fleet) is RankFleetProvider and type(resident) is NativeExecution and
                resident._numerical is not None and resident._numerical.client is self.fleet.client,
                D.REFUSED_BINDING)
        private = os.environ.get('FIN_TMP')
        require(bool(private), D.REFUSED_POLICY)
        subject = self.fleet.client.context
        scratch = Path(private)/subject['participant_id']/str(subject['incarnation'])
        client = self.fleet.client
        journal = resident._numerical.verification
        require(journal is not None, D.REFUSED_BINDING)
        end = journal.deadline(self.participant_id, self.incarnation, self.sequence, self.work_cid,
                               ReadBudget(self.deadline, client.endpoint.cancel))
        with client.operation_deadline(end) as end:
            budget = ReadBudget(end, client.endpoint.cancel)
            budget.check()
            peer = client.request('NativeGrantRelay', {}, deadline=end)['peer_id']
            return execute(self.fleet, participant_id=self.participant_id, incarnation=self.incarnation,
                           sequence=self.sequence, peer=peer, scratch=scratch, deadline=end,
                           resident=resident, expected_work=self.work_cid)


def poll(fleet, execution):
    from mesh.control.native_worker_policy import validate
    subject = fleet.client.context
    workers = validate(fleet.run)['workers']
    if not any((w['participant_id'], w['incarnation']) == (subject['participant_id'], subject['incarnation'])
               for w in workers):
        return False
    work = fleet.client.request(OPERATION, dict(v=2))['work']
    if not work:
        return False
    require(type(work) is dict and set(work) == {'participant_id', 'incarnation', 'sequence',
            'expiry_unix_ms', 'work_cid'} and ids.is_cid(work['work_cid']), D.REFUSED_RECEIPT)
    end = time.monotonic()+(work['expiry_unix_ms']-time.time_ns()//1_000_000)/1000
    task = NativeVerificationTurn(fleet, work['participant_id'], work['incarnation'],
                                  work['sequence'], work['work_cid'], end)
    return execution.dispatch('verification', task=task) is not None
