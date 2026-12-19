"""Relay-certified historical G clock INPUTS, never numerical-work authority."""
from mesh.control import schema as S
from mesh.control.native_replay_policy import validate as policy
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


DOMAIN = 'native-replay-clock'
MAX_METADATA_BYTES = 1 << 20  # Inside the original 8 MiB transport reserve.
FIELDS = frozenset(('v', 'run_genesis_id', 'run_id', 'lineage_id', 'run_object_cid',
    'participant_id', 'incarnation', 'source', 'source_head_cid', 'operation', 'sample',
    'clock', 'issued_unix_ms', 'expiry_unix_ms'))
CLOCK = frozenset(('v', 'clock_seq', 'aggregate_seq', 'served', 'shard', 'revision'))


def validate(value, run):
    require(policy(run)['v'] == 2, D.REFUSED_POLICY)
    require(type(value) is dict and set(value) == FIELDS and type(value['v']) is int and
        value['v'] == 1 and S.binding_of(value) == S.binding_of(run) and
        all(ids.is_cid(value[k]) for k in ('run_object_cid', 'source', 'source_head_cid')) and
        ids.is_hex64(value['participant_id']) and type(value['sample']) is bytes and
        len(value['sample']) == 32 and all(type(value[k]) is int and 0 < value[k] <= cbor.UINT64_MAX
            for k in ('incarnation', 'operation', 'issued_unix_ms', 'expiry_unix_ms')) and
        value['operation'] <= run['replay_window_keys'] and
        value['issued_unix_ms'] < value['expiry_unix_ms'] <= value['issued_unix_ms'] +
            run['limits']['active_workflow_budget_ms'], D.REFUSED_BINDING)
    clock = value['clock']
    require(type(clock) is dict and set(clock) == CLOCK and type(clock['v']) is int and clock['v'] == 1 and
        all(type(clock[k]) is int and 0 <= clock[k] <= cbor.UINT64_MAX for k in CLOCK - {'v'}) and
        clock['clock_seq'] == clock['aggregate_seq'] and clock['shard'] == 0 and clock['revision'] > 0,
        D.REFUSED_BINDING)
    return value


def verify(raw, cut, *, participant_id, incarnation, source, operation, now_ms):
    require(type(raw) is bytes and 0 < len(raw) <= 4096, D.REFUSED_LIMIT)
    value = validate(envelope.verify(DOMAIN, raw, lambda kid:
        cut.keeper.trust.control_service_key(cut.binding['lineage_id'], kid)).body, cut._run)
    require((value['participant_id'], value['incarnation'], value['source'], value['operation'],
            value['run_object_cid']) ==
        (participant_id, incarnation, source, operation, cut._head['run_object_cid']), D.REFUSED_BINDING)
    # Use the original signed clock-skew bound for issuance across hosts.
    # Expiry and the caller's original monotonic deadline are never extended.
    require(value['issued_unix_ms'] <= now_ms + cut._run['timing']['max_skew'] and
        now_ms < value['expiry_unix_ms'], D.REFUSED_DEADLINE)
    # A later full accepted G source can only advance a historical sample.
    # Its revision may change with other partitions; sequence+served define G.
    current = cut.clock_source()
    clock = value['clock']
    require(clock['clock_seq'] <= current['clock_seq'] and clock['served'] <= current['served'] and
        (clock['clock_seq'] != current['clock_seq'] or clock['served'] == current['served']),
        D.REFUSED_PREDECESSOR)
    cut._participant_fences(); cut._check_current(); cut.budget.check()
    return value
