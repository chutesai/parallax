"""Exact twelve-component grammar for the sealed CPU embedding profile.

This validates representation only. Committed E/I sources, signatures, fences,
receipts and actual physical readback remain mandatory for READY/installation.
The legacy expert optimizer grammar is never populated with invented fields.
"""
import struct

from mesh.control import schema as S
from mesh.runtime.fleet_formats import adapters as A, tensors as F
from mesh.runtime.owner_assignment import BlockGeometry
from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS, BlockInstallState
from mesh.runtime.fleet_cpu_seal import require, seal
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def geometry(run_object):
    seal(run_object)
    return BlockGeometry(((0, 0, 0), (0, 0, 1)), 1, 2)


def optimizer_groups(recipe):
    return [dict(lr=recipe['lr_ppm']/1e6, betas=(recipe['beta1_ppm']/1e6, recipe['beta2_ppm']/1e6),
        eps=recipe['eps_nano']/1e9, weight_decay=recipe['weight_decay_ppm']/1e6,
        amsgrad=recipe['amsgrad'], maximize=False, foreach=recipe['foreach'], capturable=False,
        differentiable=False, fused=recipe['fused'], decoupled_weight_decay=True, params=[0])]


def context(run_object):
    return dict(run_object_cid=ids.cid(S.RUN_OBJECTS.encode(run_object)),
        shape_cid=run_object['model']['shape_cid'], recipe_cid=run_object['model']['recipe_cid'],
        **S.binding_of(run_object))


def lineage(run_object, head_bytes=None):
    if head_bytes is None:
        return cbor.encode(dict(**S.binding_of(run_object), block=0, head_digest=bytes(32), term=0, fold_seq=0))
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    head = HEAD.decode(head_bytes)
    require(head['block'] == 0)
    return cbor.encode(dict(**S.binding_of(run_object), block=0, head_digest=ids.sha256(head_bytes),
                           term=head['term'], fold_seq=head['fold_seq']))


def tensor(value, dtype, shape):
    require(type(value) is F.TensorBytes and (value.dtype, value.shape) == (dtype, shape),
            'CPU resident tensor dtype/shape differs')


def validate(state, run_object):
    """Preflight every component and duplicated global boundary without mutation."""
    shape, recipe = seal(run_object)
    require(type(state) is BlockInstallState and state.geometry == geometry(run_object) and state.block == 0)
    require(state.encoded_length() <= run_object['state_paging']['max_state_bytes'], status=D.REFUSED_LIMIT)
    slots = {(0, 0), (0, 1)}
    # These exact immutable component arrays serve the inventory, both slots
    # and globals in THIS grammar check. Decode each once; retain every
    # original inventory, per-slot typed-value and global-boundary check.
    components = {}
    for name in BLOCK_COMPONENTS:
        components[name] = A._slot_rows(state, name)
        expected = {(None, None)} if name in ('evidence_watermarks', 'consumed_sequences') else slots
        if name in ('router_balancing', 'publication_lineage'):
            expected = expected | {(None, None)}
        require(components[name].keys() == expected,
                'incomplete exact CPU component: '+name)
    values = {slot: A._slot_values(slot, slots, components.__getitem__) for slot in sorted(slots)}
    reference = None
    for slot, row in values.items():
        require(set(row['fp32_masters']) == {'embedding'})
        tensor(row['fp32_masters']['embedding'], 'float32', (shape['vocab']//2, shape['hidden']))
        steps = row['optimizer_steps']
        require(type(steps) is dict and set(steps) == {'optimizer_step', 'steps'}
                and type(steps['steps']) is int and 0 <= steps['steps'] <= recipe['steps'])
        count = steps['steps']
        if count:
            tensor(steps['optimizer_step'], 'float32', ())
            require(struct.unpack('<f', steps['optimizer_step'].data)[0] == count)
        else:
            require(steps['optimizer_step'] is None)
        moments = row['optimizer_moments']
        require(type(moments) is dict and set(moments) == ({'exp_avg', 'exp_avg_sq'} if count else set()))
        for value in moments.values():
            tensor(value, 'float32', (shape['vocab']//2, shape['hidden']))
        # These mechanisms do not exist in the signed embedding/AdamW recipe.
        # Their explicit empty inventories are required, never legacy stand-ins.
        for name in ('adapter_weights', 'adapter_optimizer', 'outer_momentum', 'router_balancing'):
            require(row[name] == {}, 'CPU recipe has no '+name)
        require(F.pack(row['fold_cadence']) == F.pack(dict(optimizer_boundaries=count)))
        restart = row['restart_book']
        require(type(restart) is dict and set(restart) == {'initial', 'rng', 'input_tokens', 'actual_tokens',
                'elapsed_ns', 'optimizer_groups'})
        tensor(restart['initial'], 'float32', (shape['vocab']//2, shape['hidden']))
        tensor(restart['rng'], 'uint8', (5056,))
        require(F.pack(restart['optimizer_groups']) == F.pack(optimizer_groups(recipe))
            and all(type(restart[k]) is int and restart[k] >= 0 for k in ('input_tokens','actual_tokens','elapsed_ns'))
            and restart['input_tokens'] == count*recipe['batch_rows']*shape['sequence_length']
            and count <= restart['actual_tokens'] <= restart['input_tokens']
            and (restart['elapsed_ns'] > 0 or count == 0))
        boundary = (steps, {k:v for k,v in restart.items() if k != 'initial'})
        require(reference is None or boundary == reference, 'CPU slots disagree on the optimizer boundary')
        reference = boundary
        require(F.pack(row['publication_lineage']) == F.pack(dict(format='cpu-embedding-block-v1',
            context=context(run_object), optimizer_boundaries=count)))
    # The indexed slot decoder hands out zero-copy views of the block; the typed decoder, the content id and
    # the lineage decode below take immutable bytes (as the per-slot values already do in the decoder).
    globals_ = {name: bytes(components[name][None, None])
                for name in ('evidence_watermarks','consumed_sequences','router_balancing','publication_lineage')}
    require(F.unpack(globals_['router_balancing']) == {})
    require(globals_['evidence_watermarks'] == globals_['consumed_sequences'],
            'independent CPU intake ledgers disagree', D.REFUSED_DIGEST)
    state.check_consumed_vector(ids.cid(globals_['consumed_sequences']))
    pin = cbor.decode(globals_['publication_lineage'])
    require(type(pin) is dict and set(pin) == {*S.binding_of(run_object), 'block','head_digest','term','fold_seq'}
        and S.binding_of(pin) == S.binding_of(run_object) and type(pin['block']) is int and pin['block'] == 0
        and type(pin['head_digest']) is bytes and len(pin['head_digest']) == 32
        and all(type(pin[k]) is int and pin[k] >= 0 for k in ('term','fold_seq')))
    return values, globals_


def prepare_initial_install(state, run_object, *, head_bytes, fetch):
    """Measure a complete step-zero state against the independent CPU recipe.

    The trusted receiver layout comes from a fresh physical CPU backend, not
    from the received state. Every numerical, RNG, optimizer and intake byte
    must equal that original initializer before a PreparedInstall is issued.
    """
    from mesh.participant.backends.cpu import CpuEmbedding
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    from mesh.runtime.fleet_formats.consumer import ReceiverSchema, prepare_install, _tensor_layouts
    values, globals_ = validate(state, run_object)
    require(all(row['optimizer_steps']['steps'] == 0 for row in values.values()),
            'initial READY requires physical step zero', D.REFUSED_STATE)
    raw = fetch(run_object['model']['recipe_cid'])
    require(type(raw) is bytes and ids.cid(raw) == run_object['model']['recipe_cid'], status=D.REFUSED_DIGEST)
    reference = CpuOwnerState(CpuEmbedding(run_object, recipe_raw=raw))
    expected = reference._pin(reference.capture_block(), run_object, head_bytes)
    require(expected.to_bytes() == state.to_bytes(), 'step-zero state differs from sealed CPU initializer', D.REFUSED_DIGEST)
    slots = {slot: A.layout_of(A.slot_values(expected, *slot)) for slot in ((0,0), (0,1))}
    specs = {}
    for slot, layout in slots.items():
        for path, tensor in _tensor_layouts(layout, slot):
            axes = ('vocabulary_row', 'hidden') if len(tensor.shape) == 2 else ('rng_byte',)
            specs[path] = F.TensorSpec('/'.join(map(str,path[2:])),tensor.dtype,tensor.shape,axes)
    receiver = ReceiverSchema(state.geometry, 0, slots, {}, specs, specs)
    empty = cbor.encode([])
    require(globals_['consumed_sequences'] == globals_['evidence_watermarks'] == empty, status=D.REFUSED_DIGEST)
    return prepare_install(state, receiver=receiver, expected_digest=expected.state_digest,
        expected_lineage=lineage(run_object, head_bytes), consumed_vector_cid=ids.cid(empty),
        expected_bookkeeping_vector=empty)
