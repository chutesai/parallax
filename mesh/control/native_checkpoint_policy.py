"""Signed permission to retain G-certified complete native numerical state.

This selects a checkpoint publication grammar, not a productive/E/F/FAA head,
next-work predecessor, probation waiver, READY or installation permission.
"""
from mesh.control.native_numerical_policy import validate as numerical
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


POLICY = dict(v=1, mode='g-certified-native-checkpoints-v1')
CONTEXT_POLICY = dict(v=2, mode='g-certified-native-context-checkpoints-v2')
SOURCE_POLICY = dict(v=3, mode='g-certified-native-checkpoint-sources-v3')


def validate(run):
    numerical(run)
    value = run.get('native_checkpoints')
    require(type(value) is dict and set(value) == set(POLICY) and
        type(value.get('v')) is int and value in (POLICY, CONTEXT_POLICY, SOURCE_POLICY), D.REFUSED_POLICY)
    return value


def owner_context(run):
    """Stable native state context; current authority stays in original G/E/I.

    An initial state cannot hash the RunObject CID which certifies that same
    state. V2 pins every owner layout/model/recipe and lineage input here;
    original full RunObject/source/qualification checks still authorize use.
    """
    from copy import deepcopy
    from mesh.control import schema as S
    require(validate(run) in (CONTEXT_POLICY, SOURCE_POLICY), D.REFUSED_POLICY)
    return deepcopy(dict(v=2, **S.binding_of(run), capacity_class='m5max-128',
        **{k:run[k] for k in ('execution_profile', 'rank_count', 'model', 'geometry',
                             'state_paging', 'native_owner_layout')}))


def owner_metadata(value, run):
    require(type(value) is dict and set(value) == {'v', 'context', 'block', 'tree', 'globals', 'stopped'}
        and type(value['v']) is int and value['v'] == 2 and
        value['context'] == owner_context(run) and type(value['block']) is int and
        0 <= value['block'] < 128 and type(value['tree']) is dict and
        set(value['tree']) == {(l, e) for l in range(22) for e in range(96)
            if (l*96+e)%128 == value['block']} and
        type(value['globals']) is dict and set(value['globals']) == {'router_balancing',
            'publication_lineage', 'consumed_sequences', 'evidence_watermarks'} and
        all(type(v) is bytes for v in value['globals'].values()) and
        (value['stopped'] is False or type(value['stopped']) is bytes and len(value['stopped']) == 32),
        D.REFUSED_BINDING)
    return value


def optional(run):
    if 'native_checkpoints' in run:validate(run)
