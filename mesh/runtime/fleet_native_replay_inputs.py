"""Installed reconstruction of original native numerical replay operands.

These are local/source observations. A verified input transcript and an exact
local checkpoint do not independently authenticate a numerical predecessor or
qualify a verifier; no result here can authorize productive work or E/F/FAA.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import threading

from mesh.control import schema as S
from mesh.control.native_replay_policy import validate as policy
from mesh.data.fleet_stream import TokenBatch, CorpusIdentity
from mesh.participant.backends.mlx_native.batches import DocumentMetadata
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.fleet_native_replay_clock import validate_rates
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


OPERATION = 'NativeReplayBatchInputs'


def request(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_input import reconstruct as original_input
    policy(fleet.learner.run_object)
    budget = ReadBudget(deadline, cancel)
    result = original_input(fleet, body, deadline=deadline, cancel=cancel)
    raw = pack(dict(batch=asdict(result.batch), documents=result.documents.to_bytes(), receipt=result.receipt))
    require(len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    result.recheck()
    budget.check()
    return dict(raw=raw)


def _batch(client, body, *, deadline):
    value = client.request(OPERATION, body, deadline=deadline)
    require(type(value) is dict and set(value) == {'raw'} and type(value['raw']) is bytes and
        0 < len(value['raw']) <= S.BULK_BYTES, D.REFUSED_BINDING)
    value = unpack(value['raw'])
    require(type(value) is dict and set(value) == {'batch', 'documents', 'receipt'} and
        type(value['batch']) is dict and set(value['batch']) == set(TokenBatch.__dataclass_fields__),
        D.REFUSED_BINDING)
    batch = TokenBatch(**value['batch'])
    metadata = unpack(value['documents'])
    require(type(metadata) is dict and set(metadata) == {'version', 'batch_digest', 'lengths'} and
        type(metadata['version']) is int and metadata['version'] == 1, D.REFUSED_BINDING)
    documents = DocumentMetadata(metadata['batch_digest'], metadata['lengths'])
    require(documents.batch_digest == body['batch_digest'] and batch.batch_id == body['batch_id'] and
        batch.rows == body['rows'] and batch.slot_capacity == body['slot_capacity'], D.REFUSED_DIGEST)
    receipt = value['receipt']
    require(type(receipt) is dict and receipt['batch_digest'] == body['batch_digest'] and
        receipt['batch_id'] == batch.batch_id and receipt['mask'] == batch.mask and
        receipt['unmasked_input_positions'] == batch.actual_tokens and
        receipt['input_tokens'] == batch.input_tokens and
        cbor.encode(receipt['document_lengths']) == cbor.encode(documents.lengths),
        D.REFUSED_DIGEST)
    accepted_documents = DocumentMetadata(receipt['batch_digest'],
        tuple(tuple(row) for row in receipt['document_lengths']))
    documents.bind(batch, expected_digest=ids.sha256(accepted_documents.to_bytes()),
        identity=CorpusIdentity.production())
    return batch, documents, receipt


@dataclass(frozen=True, init=False)
class NativeReplayOperation:
    numerical: object
    sequence: int
    before: bytes
    after: bytes
    batch: object
    documents: object
    receipt: bytes
    rates: tuple
    deadline: float

    def __init__(self):
        raise DynError(D.REFUSED_AUTH, 'use original installed native replay input reconstruction')

    def recheck(self):
        current = reconstruct(self.numerical, self.sequence, deadline=self.deadline)
        require(current.before == self.before and current.after == self.after and current.batch == self.batch and
            current.documents == self.documents and current.rates == self.rates, D.REFUSED_DIGEST)
        return current

    def spark_bundle(self, *, after=False):
        require(type(after) is bool, D.REFUSED_BINDING)
        self.recheck()
        row = cbor.decode(self.after if after else self.before)
        budget = ReadBudget(self.deadline, self.numerical.client.endpoint.cancel)
        return self.numerical.archive.spark_bundle(row['checkpoint'], boundary=budget.check)

    def mlx_records(self, *, after=False):
        require(type(after) is bool, D.REFUSED_BINDING)
        self.recheck()
        row = cbor.decode(self.after if after else self.before)
        budget = ReadBudget(self.deadline, self.numerical.client.endpoint.cancel)
        yield from self.numerical.archive.mlx_records(row['checkpoint'], boundary=budget.check)
        self.recheck()

    def rate_replay(self):
        self.recheck()
        return NativeReplayRates(self)


def reconstruct(numerical, sequence, *, deadline):
    from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
    from mesh.node_supervisor.rank_bridge import RankClient
    from mesh.runtime.fleet_native_schedule import NativeSchedule
    require(type(numerical) is NativeNumericalJournal and type(numerical.client) is RankClient and
        numerical.archive is not None and type(sequence) is int and sequence > 0, D.REFUSED_BINDING)
    n = numerical
    n._check()
    budget = ReadBudget(deadline, n.client.endpoint.cancel)
    with budget.locked(n.journal.lock):
        rows = n._rows()
        require(sequence <= len(rows) and rows[sequence-1][2] in ('CAPTURED', 'INPUT_VERIFIED'), D.UNKNOWN_COMMIT)
        saved = rows[sequence-1]
        before, after = cbor.decode(saved[1]), cbor.decode(saved[3])
        require(before['v'] == 2 and deadline <= cbor.from_f64be(before['deadline']), D.REFUSED_DEADLINE)
        rates = validate_rates(n, sequence, boundary=budget.check)
    actual, batch, documents = n.resolve(sequence, deadline=deadline, replay=True)
    require(actual['original'] == before and actual['result'] == after, D.REFUSED_PREDECESSOR)
    receipt = actual['input']
    def checkpoint_schedule(row):
        state = n.archive.checkpoint_schedule(row['checkpoint'], boundary=budget.check)
        require(type(state) is dict, D.RETRY_UNAVAILABLE,
            'replay checkpoint must contain its original complete native scheduler')
        return state
    prior_state = checkpoint_schedule(before)
    for ordinal, raw, returned in rates:
        source, result = unpack(raw), unpack(returned)
        original = n.client.request('NativeReplayClockRead', dict(operation=sequence, ordinal=ordinal),
            deadline=deadline)
        require(original == source['source'] and original['original']['original_deadline'] == before['deadline'],
            D.REFUSED_DIGEST)
        state = unpack(n.archive.read(source['schedule'], boundary=budget.check))
        require(type(state) is dict and set(state) == {'config', 'state'} and
            pack(prior_state) == pack(state), D.REFUSED_PREDECESSOR)
        schedule = NativeSchedule(dict(state['config'], state=state['state']),
            run=S.RUN_OBJECTS.decode(n.inputs.run), capacity_class=before['class_source']['binding']['capacity_class'])
        value = schedule.rate(source['step'], original['clock'])
        prior_state = unpack(n.archive.read(result['schedule'], boundary=budget.check))
        require(pack(value) == pack(result['value']) and pack(schedule.state_dict()) == pack(prior_state),
            D.REFUSED_DIGEST, 'retained rate is not the actual main schedule applied to its original clock')
    require(pack(prior_state) == pack(checkpoint_schedule(after)), D.REFUSED_DIGEST,
        'original ordered schedule operands differ from actual before/after checkpoint state')
    current = n.client.request('NativeClass', {}, deadline=deadline)
    n._class_matches(current, before['class_source'])
    budget.check()
    value = object.__new__(NativeReplayOperation)
    for key, item in dict(numerical=n, sequence=sequence, before=saved[1], after=saved[3], batch=batch,
        documents=documents, receipt=cbor.encode(receipt), rates=tuple(rates), deadline=deadline).items():
        object.__setattr__(value, key, item)
    return value


class NativeReplayRates:
    """Consume the exact ordered real rate calls during a numerical replay.

    This cannot create a training clock or alter a productive session. The
    independent worker still needs its own accepted predecessor, qualification,
    isolation and result source; this object supplies only original operands.
    """
    def __init__(self, inputs):
        require(type(inputs) is NativeReplayOperation, D.REFUSED_AUTH)
        self.inputs, self.index, self.active = inputs, 0, None
        self.lock = threading.RLock()

    def clock(self):
        with self.lock:
            ReadBudget(self.inputs.deadline, self.inputs.numerical.client.endpoint.cancel).check()
            require(self.index < len(self.inputs.rates), D.REFUSED_REPLAY)
            return deepcopy(unpack(self.inputs.rates[self.index][1])['source']['clock'])

    def before_rate(self, schedule, step, clock):
        with self.lock:
            require(self.active is None and self.index < len(self.inputs.rates), D.UNKNOWN_COMMIT)
            self.inputs.recheck()
            row = unpack(self.inputs.rates[self.index][1])
            budget = ReadBudget(self.inputs.deadline, self.inputs.numerical.client.endpoint.cancel)
            require(step == row['step'] and pack(clock) == pack(row['source']['clock']) and
                pack(schedule.state_dict()) == self.inputs.numerical.archive.read(row['schedule'],
                    boundary=budget.check), D.REFUSED_DIGEST)
            self.active = self.index
            return self.index

    def after_rate(self, token, schedule, value):
        with self.lock:
            require(type(token) is int and token == self.active == self.index, D.UNKNOWN_COMMIT)
            row = unpack(self.inputs.rates[self.index][2])
            budget = ReadBudget(self.inputs.deadline, self.inputs.numerical.client.endpoint.cancel)
            require(pack(value) == pack(row['value']) and pack(schedule.state_dict()) ==
                self.inputs.numerical.archive.read(row['schedule'], boundary=budget.check), D.REFUSED_DIGEST)
            self.inputs.recheck()
            self.active, self.index = None, self.index + 1

    def finish(self):
        with self.lock:
            require(self.active is None and self.index == len(self.inputs.rates), D.UNKNOWN_COMMIT,
                'numerical replay did not consume every original schedule operand exactly once')
            self.inputs.recheck()
