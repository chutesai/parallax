"""Explicit canonical native WORK policy; never inferred from an observation.

V1 covers one operation from the independently signed initial export. V2
requires the original G-accepted complete checkpoint for each successor.
Naming a recipient,
native qualification, or a matching local digest cannot enable this policy.
"""
from mesh.control import schema as S
from mesh.control.native_worker_policy import validate as workers
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


MODE = 'certified-native-initial-recompute-v1'
POLICY = dict(v=1, mode=MODE)
CHAIN_MODE = 'certified-native-checkpoint-recompute-v2'
CHAIN_POLICY = dict(v=2, mode=CHAIN_MODE)


def validate(run):
    from mesh.control.native_work_codec import POLICY as COMPACT_POLICY
    from mesh.runtime.fleet_native_opening_numerical import POLICY as OPENING
    from mesh.control.services.verifier import verification_policy
    p = run.get('native_numerical_work')
    require(type(p) is dict and set(p) == set(POLICY) and
        type(p.get('v')) is int and p in (POLICY, CHAIN_POLICY, COMPACT_POLICY, OPENING), D.REFUSED_POLICY)
    if p == OPENING:
        require(run.get('native_initialization', {}).get('v') == 3, D.REFUSED_POLICY)
    if p in (CHAIN_POLICY, COMPACT_POLICY, OPENING):
        # Compare the literal policy here: calling its validator would recurse
        # through this numerical policy. The RunObject validates both fields.
        from mesh.control.native_checkpoint_policy import SOURCE_POLICY
        require(run.get('native_checkpoints') == SOURCE_POLICY, D.REFUSED_POLICY,
            'native successor work requires the signed original G source policy')
    from mesh.control import schema as S
    roster = workers(run)['workers']
    require(run['native_replay_inputs']['v'] == 2 and
        S.is_native_owner_layout(run) and run.get('state_paging', {}).get('v') == 4,
        D.REFUSED_POLICY,
        'numerical native work requires relay-certified clocks and signed R-OWNERSIM native paging')
    verification = verification_policy(run)
    rule = run.get('recompute_policy', {})
    require(verification['duplicate_num'] == verification['duplicate_den'] > 0 and
        verification['min_checks'] == verification['max_disagreements'] == 1 and
        rule.get('mode') == 'canonical-recompute' and
        rule.get('canonical_class') in S.PRODUCTION_CLASSES and
        ids.is_cid(rule.get('certification_cid')), D.REFUSED_POLICY,
        'initial native WORK requires explicit all-work trusted canonical certification')
    require(any(r['capacity_class'] == rule['canonical_class'] and
        r['participant_id'] in verification['trusted_verifiers'] for r in roster),
        D.REFUSED_ROLE)
    return p


def optional(run):
    if 'native_numerical_work' in run:
        validate(run)


def _initial_states(run, rows):
    from mesh.runtime.fleet_native_numerical import validate as numerical, SPARK, MLX
    require(type(rows) is list and 0 < len(rows) <= 128, D.REFUSED_POLICY)
    prior = None
    name = run['recompute_policy']['canonical_class']
    from mesh.runtime.fleet_native_opening_numerical import enabled
    records = enabled(run) and name == 'm5max-128'
    for row in rows:
        require(type(row) is dict and set(row) == {'participant_id', 'incarnation', 'source', 'observation'} |
            ({'opening_records_cid'} if records else set()) and
            (not records or ids.is_cid(row['opening_records_cid'])) and
            ids.is_hex64(row['participant_id']) and type(row['incarnation']) is int and
            0 < row['incarnation'] <= cbor.UINT64_MAX and ids.is_cid(row['source']), D.REFUSED_POLICY)
        key = row['participant_id'], row['incarnation']
        require(prior is None or prior < key, D.REFUSED_POLICY)
        prior = key
        observation = numerical(row['observation'])
        require(observation['format'] == (SPARK if name == 'spark-gb10-128' else MLX) and
            observation['steps'] == observation['productive_tokens'] == observation['microsteps'] == 0,
            D.REFUSED_PREDECESSOR, 'initial canonical certification needs the original zero-state readback')
    return rows


def descriptor(run, *, initial_states):
    """Prepare unsigned certification bytes for the original offline ceremony."""
    validate(run)
    name = run['recompute_policy']['canonical_class']
    factory = {'spark-gb10-128': 'mesh.runtime.fleet_native_recompute_factories:spark',
        'm5max-128': 'mesh.runtime.fleet_native_recompute_factories:mlx'}[name]
    policy = validate(run)
    extra = {}
    from mesh.control.native_learner_roster import identities
    learners = identities(run)
    initial = _initial_states(run, initial_states)
    if learners is not None:
        require([(r['participant_id'], r['incarnation']) for r in initial] ==
                [key for key, cls in learners.items() if cls == name], D.REFUSED_POLICY)
        extra['learner_roster_cid'] = ids.cid(cbor.encode(run['native_learner_roster']))
    return cbor.encode(dict(**extra, v=policy['v'], mode=policy['mode'], **S.binding_of(run), capacity_class=name,
        shape_cid=run['model']['shape_cid'], recipe_cid=run['model']['recipe_cid'],
        capability_limits_cid=run['capability_limits'], native_exports_cid=run['native_exports_cid'],
        factory=factory, initial_states=initial,
        workers=[r for r in workers(run)['workers'] if
            r['capacity_class'] == name and r['participant_id'] in
            run['verification_policy']['trusted_verifiers']]))


def certification(run, raw):
    """Original certification dependency with separately selected closed versions.

    Its authority is the ORIGINAL signed RunObject/dependency closure. There
    is no new signer, self-signature, tolerance, CPU seal or topology trust.
    """
    validate(run)
    require(type(raw) is bytes and ids.cid(raw) == run['recompute_policy']['certification_cid'],
        D.REFUSED_DIGEST)
    value = cbor.decode(raw)
    # Literal installed factories: importing this policy never imports either
    # accelerator framework or the native worker/process implementation.
    require(type(value) is dict and type(value.get('v')) is int and
        raw == descriptor(run, initial_states=value.get('initial_states')),
        D.REFUSED_POLICY, 'native canonical certification differs from the exact original sources')
    return value
