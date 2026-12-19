"""Signed selection of the installed whole-block native replay implementation."""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


RECORD = 'native-fold-certification-v1'
MODE = 'certified-native-block-fold-replay-v1'
FACTORIES = {'spark-gb10-128': 'mesh.runtime.fleet_native_fold_worker:spark',
             'm5max-128': 'mesh.runtime.fleet_native_fold_worker:mlx'}


def _requirements(run):
    from mesh.control.native_training_policy import BLOCK_POLICY, validate as training
    from mesh.control.native_numerical_policy import validate as work
    require(training(run) == BLOCK_POLICY and work(run)['v'] in (2, 3, 4), D.REFUSED_POLICY)


def validate(run):
    _requirements(run)
    policy = run.get('native_fold_replay')
    require(type(policy) is dict and set(policy) == {'v', 'mode', 'certification_cid'}
        and type(policy['v']) is int and policy['v'] == 1 and policy['mode'] == MODE
        and ids.is_cid(policy['certification_cid']), D.REFUSED_POLICY)
    require(policy['certification_cid'] != run['recompute_policy']['certification_cid'], D.REFUSED_POLICY)
    return policy


def optional(run):
    if 'native_fold_replay' in run:
        validate(run)


def descriptor(run):
    """Offline ceremony input. The original RunObject commits the returned CID."""
    from mesh.control.native_worker_policy import validate as workers
    _requirements(run)
    name = run['recompute_policy']['canonical_class']
    trusted = run['verification_policy']['trusted_verifiers']
    raw = cbor.encode(dict(v=1, kind=RECORD, **S.binding_of(run), capacity_class=name,
        factory=FACTORIES[name], shape_cid=run['model']['shape_cid'], recipe_cid=run['model']['recipe_cid'],
        capability_limits_cid=run['capability_limits'], native_exports_cid=run['native_exports_cid'],
        work_certification_cid=run['recompute_policy']['certification_cid'],
        owner_layout=run['native_owner_layout'], geometry=run['geometry'], rank_count=run['rank_count'],
        state_paging=run['state_paging'], training=run['native_training'], checkpoints=run['native_checkpoints'],
        aggregation_policy_cid=ids.cid(cbor.encode(run['aggregation_policy'])),
        verification_policy_cid=ids.cid(cbor.encode(run['verification_policy'])),
        workers=[row for row in workers(run)['workers']
                 if row['capacity_class'] == name and row['participant_id'] in trusted]))
    require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    return raw


def certification(run, raw):
    cid = validate(run)['certification_cid']
    require(type(raw) is bytes and len(raw) <= S.CONTROL_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
    require(raw == descriptor(run), D.REFUSED_POLICY, 'native fold factory or signed inputs differ')
    return cbor.decode(raw)


def recipient(run, fetch, *, participant_id, incarnation, package_digest, capacity_class):
    """Resolve the two distinct original documents before building fold operands."""
    from mesh.control.native_numerical_policy import certification as work
    cid = validate(run)['certification_cid']
    work(run, fetch(run['recompute_policy']['certification_cid']))
    value = certification(run, fetch(cid))
    require(value['capacity_class'] == capacity_class and any(
        (row['participant_id'], row['incarnation'], row['package_digest']) ==
        (participant_id, incarnation, package_digest) for row in value['workers']), D.REFUSED_ROLE)
    return value
