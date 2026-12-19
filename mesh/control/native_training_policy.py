"""Opt-in productive native G evidence, separate from verification work.

The original input receipts AND independently certified canonical checkpoint
are mandatory. Neither one alone creates productive credit or admission.
"""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D

POLICY = dict(v=1, mode='original-native-training-with-canonical-checkpoint-v1')
SOURCE_POLICY = dict(v=2, mode='original-native-training-admission-sources-v2')
CONTRIBUTION_POLICY = dict(v=3, mode='original-native-training-absolute-fhe-v3')
BLOCK_POLICY = dict(v=4, mode='original-native-training-block-fhe-v4')
CONTRIBUTION_POLICIES = (CONTRIBUTION_POLICY, BLOCK_POLICY)
SOURCE_POLICIES = (SOURCE_POLICY, *CONTRIBUTION_POLICIES)
MEMBER_HISTORY = dict(v=1, mode='members-original-training-windows-v1')
REPORT = 'native-training-report'
COMMITMENT = 'native-training-commitment'
COMMIT_PREFIX = 'native-training-commitment/'
PREFIX = 'native-training/'
PROGRESS = 'native-training-progress/'


def validate(run):
    from mesh.control import schema as S
    from mesh.control.native_checkpoint_policy import SOURCE_POLICY as CHECKPOINT_POLICY
    from mesh.control.native_predecessor import enabled
    from mesh.control.native_departure_policy import BOUNDED_POLICY
    value = run.get('native_training')
    require(type(value) is dict and set(value) == set(POLICY) and
        type(value.get('v')) is int and value in (POLICY, *SOURCE_POLICIES) and
        run.get('execution_profile') == 'production' and run.get('rank_count') == 1 and
        run.get('native_checkpoints') == CHECKPOINT_POLICY and enabled(run) and
        run.get('native_departure') == BOUNDED_POLICY and
        S.is_native_owner_layout(run) and
        'cpu_execution' not in run and 'cpu_ownership' not in run and
        'bootstrap_contributors_cid' not in run, D.REFUSED_POLICY)
    return value


def optional(run):
    if 'native_training' in run:validate(run)
    if 'native_member_history' in run:
        value = run['native_member_history']
        require(type(value) is dict and type(value.get('v')) is int and value == MEMBER_HISTORY and
            validate(run) in SOURCE_POLICIES, D.REFUSED_POLICY)


def exports(run, domain, key):
    return domain == 'grants' and run.get('native_training') in (POLICY, *SOURCE_POLICIES) and \
        key.startswith((PREFIX, PROGRESS, COMMIT_PREFIX))


def _observation(value, run, reference):
    from mesh.runtime.fleet_native_numerical import validate as numerical
    require(type(value) is dict and set(value) == {'v', *S.binding_of(run),
        'participant_id', 'incarnation', 'sequence', reference, 'before', 'after',
        'batch_digest', 'actual_tokens', 'optimizer_committed', 'original_expiry_unix_ms'} and
        type(value['v']) is int and value['v'] == 1 and S.binding_of(value) == S.binding_of(run),
        D.REFUSED_BINDING)
    from mesh.wire import cbor, ids
    require(ids.is_hex64(value['participant_id']) and ids.is_cid(value[reference]) and
        all(type(value[k]) is int and 0 < value[k] <= cbor.UINT64_MAX
            for k in ('incarnation', 'sequence', 'original_expiry_unix_ms')) and
        value['sequence'] <= run['replay_window_keys'] and
        type(value['batch_digest']) is bytes and len(value['batch_digest']) == 32 and
        type(value['actual_tokens']) is int and 0 <= value['actual_tokens'] <= 16*4096 and
        type(value['optimizer_committed']) is bool, D.REFUSED_BINDING)
    numerical(value['before']); numerical(value['after'])
    require(value['after']['format'] == value['before']['format'] and
        value['after']['steps'] == value['before']['steps']+int(value['optimizer_committed']) and
        value['after']['productive_tokens'] == value['before']['productive_tokens']+value['actual_tokens'],
        D.REFUSED_DIGEST)
    return value


def report(value, run):return _observation(value, run, "checkpoint_cid")

def commitment(value, run):return _observation(value, run, "job_cid")
