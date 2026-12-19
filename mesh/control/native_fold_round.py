"""The first trained whole-block round under an explicit signed schedule."""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


MODE = 'original-native-first-trained-block-v1'


def validate(run):
    from mesh.control.native_fold_policy import validate as fold_policy
    fold_policy(run)
    value = run.get('native_fold_round')
    require(type(value) is dict and set(value) == {'v', 'mode', 'first_source_step', 'activation_delay_steps'}
        and type(value['v']) is int and value['v'] == 1 and value['mode'] == MODE
        and all(type(value[k]) is int and 0 < value[k] < 1 << 63
                for k in ('first_source_step', 'activation_delay_steps'))
        and value['first_source_step'] + value['activation_delay_steps'] < 1 << 63, D.REFUSED_POLICY)
    return value


def optional(run):
    if 'native_fold_round' in run:
        validate(run)


def first_trained_generation(run):
    # The verified first-install policy requires E1's committed empty set.
    # Its retention root is generation one before the first trained packet.
    from mesh.runtime.fleet_native_opening_numerical import enabled
    return 2 if enabled(run) else 1


def is_scheduled_update(run, measured):
    """A later microbatch may still report the step reached by the update."""
    return (measured['optimizer_committed'] and measured['actual_tokens'] > 0
            and measured['after']['steps'] == run['native_fold_round']['first_source_step'])


def coordinates(run, *, parent, aggregation, packet, source_step):
    """Called on the owner's and the independent worker's original positive E inputs."""
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    schedule = validate(run)
    require(type(source_step) is int and source_step == schedule['first_source_step'], D.REFUSED_PREDECESSOR,
        'G and owner evidence must reach the signed first fold step')
    head = HEAD.decode(parent)
    record = S.AGGREGATION_SET.decode(aggregation)
    require((head['term'], head['fold_seq']) == (1, 1) and S.binding_of(record) == S.binding_of(run)
        and (record['object_id'], record['term'], record['round_id']) == (str(head['block']), first_trained_generation(run), 2)
        and record['policy_cid'] == ids.cid(cbor.encode(run['aggregation_policy']))
        and len(record['decisions']) == len(record['entries']) == 1 and record['entries'][0]['weight'] > 0
        and record['accepted_set_cid'] == ids.cid(cbor.encode([ids.cid(packet)]))
        and record['entries'][0]['packet_digest'] == ids.sha256(packet), D.REFUSED_BINDING)
    # OwnerSetPlan similarly excludes only the unrelated physical read revision
    # from numerical identity. The originating E still pins each physical row.
    selected = {k:v for k, v in record.items() if k != 'source_revision'}
    activation = source_step + schedule['activation_delay_steps']
    identity = cbor.encode(dict(v=1, kind=MODE, run=ids.cid(S.RUN_OBJECTS.encode(run)),
        parent=ids.cid(parent), set_cid=ids.cid(cbor.encode(selected)), packet=ids.cid(packet),
        source_step=source_step, activation_step=activation))
    return activation, ids.sha256(identity).hex()
