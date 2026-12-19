"""Explicit signed selection and aggregate storage bounds for native workers.

This authorizes only a named, independently qualified input recipient. It is
not a numerical result, an available-device reservation, verification work,
productive credit, probation or permission to publish/install a model head.
"""
from mesh.control.native_replay_policy import validate as replay_policy
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


MODE = 'qualified-native-replay-workers-v1'
MAX_SCRATCH = 80 << 30
MEMORY_CAPS = {'spark-gb10-128': 104 << 30, 'm5max-128': 96 << 30}


def validate(run):
    replay = replay_policy(run)
    value = run.get('native_replay_workers')
    require(type(value) is dict and set(value) == {'v', 'mode', 'workers'} and
        type(value['v']) is int and value['v'] == 1 and value['mode'] == MODE and
        type(value['workers']) is list and 0 < len(value['workers']) <= 128, D.REFUSED_POLICY)
    prior = None
    for row in value['workers']:
        require(type(row) is dict and set(row) == {'participant_id', 'incarnation',
            'capacity_class', 'package_digest', 'max_scratch_bytes', 'max_memory_bytes',
            'max_cpu_seconds'} and ids.is_hex64(row['participant_id']) and
            type(row['incarnation']) is int and 0 < row['incarnation'] <= cbor.UINT64_MAX and
            type(row['capacity_class']) is str and row['capacity_class'] in MEMORY_CAPS and type(row['package_digest']) is bytes and
            len(row['package_digest']) == 32 and all(type(row[k]) is int and row[k] > 0 for k in
                ('max_scratch_bytes', 'max_memory_bytes', 'max_cpu_seconds')),
            D.REFUSED_POLICY)
        key = row['participant_id'], row['incarnation']
        require(prior is None or prior < key, D.REFUSED_POLICY)
        prior = key
        require(row['max_memory_bytes'] <= MEMORY_CAPS[row['capacity_class']] and
            row['max_cpu_seconds'] <= run['limits']['active_workflow_budget_ms'] // 1000 and
            replay['checkpoint_quota_bytes'] + row['max_scratch_bytes'] <= MAX_SCRATCH,
            D.REFUSED_LIMIT, 'native archive and worker share the original 80 GiB storage ceiling')
    return value


def optional(run):
    if 'native_replay_workers' in run:
        validate(run)


def worker(run, participant_id, incarnation):
    matches = [r for r in validate(run)['workers'] if
        (r['participant_id'], r['incarnation']) == (participant_id, incarnation)]
    require(len(matches) == 1, D.REFUSED_ROLE,
        'native worker must be named by this original signed run/incarnation')
    return matches[0]
