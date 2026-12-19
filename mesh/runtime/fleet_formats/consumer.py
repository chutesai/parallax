"""Typed, pre-mutation receiver boundary over the existing exact-state grammar."""

from copy import deepcopy
from dataclasses import dataclass

from mesh.wire.status import DynStatus as D

from .adapters import COMPONENTS, PreparedBlock, prepare_block
from .tensors import TensorLayout, TensorSpec, require, require_spec


def _tensor_layouts(value, path):
    if isinstance(value, TensorLayout):
        yield path, value
    elif type(value) is dict:
        for key, item in value.items():
            yield from _tensor_layouts(item, (*path, key))
    elif type(value) in (tuple, list):
        for i, item in enumerate(value):
            yield from _tensor_layouts(item, (*path, i))


@dataclass(frozen=True)
class ReceiverSchema:
    """Trusted configuration fixed independently of received bytes.

    Specs use (layer, expert, component, *path); global router paths start with
    (None, None, 'router_balancing'). Names are slash-joined component paths.
    Source and receiver declarations must agree even for square tensors.
    """

    geometry: object
    block: int
    slots: dict
    router: object
    source_specs: dict
    receiver_specs: dict
    allow_empty_masters: bool = False
    raw_byte_components: tuple = ('evidence_watermarks', 'consumed_sequences')

    def __post_init__(self):
        require(type(self.block) is int and self.block in self.geometry.blocks, 'receiver block required')
        require(type(self.allow_empty_masters) is bool, 'explicit empty-master policy required')
        require(self.raw_byte_components == ('evidence_watermarks', 'consumed_sequences'),
                'raw byte components must be declared exactly')
        slots = {(l, e) for b, l, e in self.geometry.slots if b == self.block}
        require(set(self.slots) == slots, 'receiver must configure every geometry slot')
        layouts = {}
        for slot, template in self.slots.items():
            require(type(template) is dict and set(template) == set(COMPONENTS) - set(self.raw_byte_components),
                    'receiver component inventory differs')
            require(type(template['fp32_masters']) is dict, 'receiver master schema must name projections')
            require(self.allow_empty_masters or len(template['fp32_masters']) > 0,
                    'receiver schema requires master projections', D.REFUSED_BINDING)
            layouts.update(_tensor_layouts(template, slot))
        layouts.update(_tensor_layouts(self.router, (None, None, 'router_balancing')))
        require(set(layouts) == set(self.source_specs) == set(self.receiver_specs),
                'specifications must cover every tensor exactly')
        for path, layout in layouts.items():
            spec = self.receiver_specs[path]
            require(isinstance(spec, TensorSpec), 'receiver tensor specification required')
            require_spec(self.source_specs[path], spec)
            require((spec.name, spec.dtype, spec.shape) ==
                    ('/'.join(map(str, path[2:])), layout.dtype, layout.shape),
                    'tensor specification differs from named receiver layout', D.REFUSED_BINDING)
        # Callers can retain their original configuration maps without aliasing.
        for name in ('slots', 'router', 'source_specs', 'receiver_specs'):
            object.__setattr__(self, name, deepcopy(getattr(self, name)))


@dataclass(frozen=True, init=False)
class PreparedInstall:
    """Snapshot after full preflight; an integrity receipt, never authorization.

    Loaded BlockInstallState and PreparedBlock are deliberately different types.
    Hardware evidence accepts only this complete snapshot. Owners still perform
    their all-rank abort, authenticated cut/version checks, install and readback.
    """

    geometry: object
    block: int
    raw: bytes
    components: tuple[bytes, ...]
    rank_digests: tuple[bytes, ...]
    values: PreparedBlock
    _verified_identity: object = None

    def __init__(self, state, *, receiver, expected_digest, expected_lineage,
                 consumed_vector_cid, expected_bookkeeping_vector):
        require(type(receiver) is ReceiverSchema, 'independent receiver schema required')
        receiver = ReceiverSchema(receiver.geometry, receiver.block, receiver.slots,
            receiver.router, receiver.source_specs, receiver.receiver_specs,
            receiver.allow_empty_masters, receiver.raw_byte_components)
        require(state.geometry == receiver.geometry and state.block == receiver.block,
                'receiver geometry/block differs', D.REFUSED_BINDING)
        values = prepare_block(state, expected_digest=expected_digest,
            expected_slots=receiver.slots, expected_router=receiver.router,
            expected_lineage=expected_lineage, consumed_vector_cid=consumed_vector_cid,
            allow_empty_masters=receiver.allow_empty_masters)
        require(type(expected_bookkeeping_vector) is bytes, 'independent intake snapshot required')
        watermarks = next(data for l, _, data in state._rows(state.component('evidence_watermarks')) if l is None)
        require(watermarks == expected_bookkeeping_vector, 'intake bookkeeping differs from receiver snapshot',
                D.REFUSED_DIGEST)
        for name, value in dict(geometry=state.geometry, block=state.block, raw=state.to_bytes(),
                components=tuple(state.components), rank_digests=tuple(state.rank_digests()),
                values=values, _verified_identity=None).items():
            object.__setattr__(self, name, value)

    @classmethod
    def _from_off_gil_verification(cls, *, geometry, block, rank_digests, components, verified_identity):
        obj = object.__new__(cls)
        for name, value in dict(
            geometry=geometry,
            block=block,
            raw=b'',
            components=tuple(components),
            rank_digests=tuple(rank_digests),
            values=None,
            _verified_identity=verified_identity,
        ).items():
            object.__setattr__(obj, name, value)
        return obj


def prepare_install(state, *, receiver, expected_digest, expected_lineage,
                    consumed_vector_cid, expected_bookkeeping_vector) -> PreparedInstall:
    return PreparedInstall(state, receiver=receiver, expected_digest=expected_digest,
        expected_lineage=expected_lineage, consumed_vector_cid=consumed_vector_cid,
        expected_bookkeeping_vector=expected_bookkeeping_vector)
