"""Signed numerical learner identities in a mixed owner/learner fleet.

V2 binds each secondary class learner's cold checkpoint to its own export.
The canonical learner keeps its independent original WORK certification.
Only the physical restore reader consumes secondary checkpoint observations.
"""
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def validate_checkpoint(value, capacity_class):
    from mesh.runtime.fleet_native_numerical import validate, MLX, SPARK
    require(type(capacity_class) is str and capacity_class in ('spark-gb10-128', 'm5max-128'), D.REFUSED_POLICY)
    mac = capacity_class == 'm5max-128'
    require(type(value) is dict and set(value) == {'source', 'observation'} |
            ({'opening_records_cid'} if mac else set()) and ids.is_cid(value['source']) and
            (not mac or ids.is_cid(value['opening_records_cid'])), D.REFUSED_POLICY)
    observation = validate(value['observation'])
    require(observation['format'] == (MLX if mac else SPARK) and
            observation['steps'] == observation['productive_tokens'] == observation['microsteps'] == 0,
            D.REFUSED_PREDECESSOR)


def identities(run):
    policy = run.get('native_learner_roster')
    if 'native_learner_roster' not in run:
        return None
    from mesh.control import schema as S
    from mesh.runtime.fleet_native_opening_numerical import enabled
    require(type(policy) is dict and set(policy) == {'v', 'mode', 'learners'} and
            type(policy['v']) is int and (policy['v'], policy['mode']) in
            ((1, 'native-learners-v1'), (2, 'native-learners-cold-checkpoints-v2')) and
            enabled(run) and run.get('native_initialization', {}).get('v') == 3, D.REFUSED_POLICY)
    owners = {(r['participant_id'], r['incarnation']) for r in run['native_initialization']['owners']}
    rows = policy['learners']
    require(type(rows) is list and 0 < len(rows) <= S.native_max_nodes(run), D.REFUSED_POLICY)
    canonical = run.get('recompute_policy', {}).get('canonical_class')
    require(policy['v'] == 1 or canonical in S.PRODUCTION_CLASSES, D.REFUSED_POLICY)
    from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled
    allow_learner_only = dynamic_ownership_epochs_enabled(run)
    learners = {}
    for row in rows:
        require(type(row) is dict and type(row.get('capacity_class')) is str and
                row['capacity_class'] in S.PRODUCTION_CLASSES, D.REFUSED_POLICY)
        extra = policy['v'] == 2 and row['capacity_class'] != canonical
        require(set(row) == {'participant_id', 'incarnation', 'capacity_class'} | ({'checkpoint'} if extra else set()) and
                ids.is_hex64(row['participant_id']) and type(row['incarnation']) is int and
                0 < row['incarnation'] <= cbor.UINT64_MAX, D.REFUSED_POLICY)
        key = row['participant_id'], row['incarnation']
        require((allow_learner_only or key in owners) and key not in learners, D.REFUSED_POLICY)
        if extra:
            validate_checkpoint(row['checkpoint'], row['capacity_class'])
        learners[key] = row['capacity_class']
    require(list(learners) == sorted(learners), D.REFUSED_POLICY)
    return learners


def admit(run, pid, inc):
    learners = identities(run)
    require(learners is None or (pid, inc) in learners, D.REFUSED_ROLE,
            'native work requires an original signed learner')


def trains(run, pid, inc):
    """Dispatch training only for a declared learner when the roster is signed."""
    learners = identities(run)
    if learners is None or (pid, inc) in learners:
        return True
    from mesh.control import schema as S
    if (
        S.trunk_authority_of(run) == S.TRUNK_AUTHORITY_LEGACY_HOME
        and inc > 1
        and (pid, 1) in learners
    ):
        return True
    require(any((owner['participant_id'], owner['incarnation']) == (pid, inc)
                for owner in run['native_initialization']['owners']), D.REFUSED_ROLE)
    return False


def learner_exports(run, exports):
    learners = identities(run)
    if learners is None:
        return exports
    inventory = {(e['participant_id'], e['incarnation']): e['capacity_class'] for e in exports}
    owners = {(r['participant_id'], r['incarnation']) for r in run['native_initialization']['owners']}
    require(set(inventory) == owners and all(inventory[k] == v for k, v in learners.items()),
            D.REFUSED_POLICY, 'learner placement differs from the signed owner inventory')
    if run['native_learner_roster']['v'] == 2:
        sources = {(e['participant_id'], e['incarnation']): e['cid'] for e in exports}
        for row in run['native_learner_roster']['learners']:
            if 'checkpoint' in row:
                require(row['checkpoint']['source'] == sources[row['participant_id'], row['incarnation']],
                        D.REFUSED_RECEIPT)
    return [e for e in exports if (e['participant_id'], e['incarnation']) in learners]


def canonical_exports(run, exports, capacity_class):
    return [e for e in learner_exports(run, exports) if e['capacity_class'] == capacity_class]
