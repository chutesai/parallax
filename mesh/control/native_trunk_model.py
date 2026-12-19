"""Signed origin of the original step-zero dense trunk model fragments."""
from mesh.control import schema as S
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


MODE = 'native-step0-csrda-model-v1'
RECEIVER_MODE = 'native-step0-csrda-model-v2'
OPTIMIZER_MODE = 'native-step0-csrda-adamw-v3'
MLX_OPTIMIZER_MODE = 'native-step0-csrda-mlx-optimizer-v4'
SPARK_OPTIMIZER_MODE = 'native-step0-csrda-spark-hybrid-v5'
RECEIVER_PAGES = 'native-full-trunk-receiver-pages-v1'
MODES = {1: MODE, 2: RECEIVER_MODE, 3: OPTIMIZER_MODE, 4: MLX_OPTIMIZER_MODE, 5: SPARK_OPTIMIZER_MODE}


def validate(run):
    policy = run.get('native_trunk_model')
    version = policy.get('v') if type(policy) is dict else None
    paged = type(version) is int and version in (2, 3, 4, 5)
    fields = {'v','mode','export_cid','layout_cid','index_cid'} | ({'receiver_pages'} if paged else set())
    if version in (3, 4, 5):
        fields.add('dense_optimizer_cid')
    if (type(policy) is not dict or set(policy) != fields or type(policy['v']) is not int
            or version not in MODES or policy['mode'] != MODES[version]
            or (version in (3, 4, 5) and not ids.is_cid(policy['dense_optimizer_cid']))
            or (paged and policy['receiver_pages'] != RECEIVER_PAGES)
            or not all(ids.is_cid(policy[k]) for k in ('export_cid','layout_cid','index_cid'))
            or not ids.is_cid(run.get('native_exports_cid')) or run.get('execution_profile') != 'production'
            or not S.is_native_owner_layout(run)):
        raise DynError(D.REFUSED_POLICY, 'invalid signed native trunk model origin')
    from mesh.control.native_state_policy import validate as state_policy
    state_policy(run.get('state_paging'), run)
    return policy


def optional(run):
    if 'native_trunk_model' in run:
        validate(run)


def exports(policy, domain, key):
    return (domain == 'placement' and policy.get('native_trunk_model', {}).get('v') in (3, 4, 5)
            and key.startswith(('native-trunk-seed/', 'op/native-trunk-seed.')))
