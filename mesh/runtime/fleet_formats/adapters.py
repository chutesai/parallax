"""Neutral adapters bound to current owner-provided codecs, schemas and state.

Bindings are explicit trusted configuration, never selected by received bytes.
The existing BlockInstallState alone constructs outer/rank digest preimages.
No adapter here grants installation, publication, or computed-fold authority.
"""

from dataclasses import dataclass

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

from .tensors import TensorBytes, TensorLayout, pack, require, unpack


COMPONENTS = (
    'fp32_masters', 'optimizer_moments', 'optimizer_steps', 'adapter_weights',
    'adapter_optimizer', 'outer_momentum', 'fold_cadence', 'restart_book',
    'evidence_watermarks', 'consumed_sequences', 'router_balancing', 'publication_lineage',
)
SLOT_COMPONENTS = frozenset(COMPONENTS) - {'evidence_watermarks', 'consumed_sequences'}


def _codes(raw):
    require(type(raw) is bytes and len(raw) % 8 == 0, 'pair8 requires int8 byte count divisible by eight')
    require(all(v in (0, 1, 255) for v in raw), 'pair8 requires ternary int8 alphabet')
    for start in range(0, len(raw), 8):
        require(sum(raw[i:i + 2] != b'\0\0' for i in range(start, start + 8, 2)) <= 2,
                'pair8 group has more than two nonzero pairs')


def pack_pair8(codes, *, pack):
    """pack: trusted existing CPU codec binding, (int8 bytes) -> uint8 bytes."""
    _codes(codes)
    payload = pack(codes)
    require(type(payload) is bytes and len(payload) == (len(codes) // 8 * 9 + 7) // 8,
            'pair8 codec returned invalid payload length')
    return payload


def unpack_pair8(payload, numel, *, pack, unpack):
    """Require the existing packer's unique group choice and zero padding."""
    require(type(numel) is int and numel >= 0 and numel % 8 == 0, 'invalid pair8 element count')
    require(type(payload) is bytes and len(payload) == (numel // 8 * 9 + 7) // 8,
            'pair8 payload length differs from element count')
    try:
        codes = unpack(payload, numel)
        _codes(codes)
        require(len(codes) == numel and pack_pair8(codes, pack=pack) == payload,
                'noncanonical pair8 group choice or padding')
        return codes
    except (ValueError, IndexError, RuntimeError) as exc:
        raise DynError(D.RECORD_REJECTED, 'invalid pair8 payload') from exc


@dataclass(frozen=True)
class Contribution:
    """Canonical unsigned provenance and exact sent payload, not an auth proof.

    Signing/verification, freeze/grant/norm bounds and EF settlement stay with
    their current owners. Capture the signed packet with EfSettlementJournal;
    only authenticated terminal inclusion may debit the sent residual.
    """

    body_bytes: bytes
    payload: bytes

    @classmethod
    def from_bytes(cls, raw, payload, *, schema):
        require(type(raw) is bytes and type(payload) is bytes, 'immutable contribution bytes required')
        body = schema.decode(raw)
        require(schema.encode(body) == raw, 'noncanonical contribution body')
        require(ids.cid(payload) == body['payload_cid'] and ids.sha256(payload) == body['payload_digest'],
                'contribution payload CID/digest mismatch', D.REFUSED_DIGEST)
        return cls(raw, payload)

    @property
    def body(self):
        return cbor.decode(self.body_bytes)

    @property
    def payload_cid(self):
        return self.body['payload_cid']


def _master_bytes(masters):
    require(type(masters) is dict and all(type(p) is str and p for p in masters),
            'named master projections required')
    rows = []
    for projection, value in sorted(masters.items()):
        require(isinstance(value, TensorBytes) and value.dtype == 'float32', 'exact master must be FP32')
        rows.append(dict(projection=projection, shape=list(value.shape), fp32=value.data))
    return cbor.encode(rows)


def _masters(raw):
    rows = cbor.decode(raw)
    require(type(rows) is list, 'master projection array required')
    out = {}
    for row in rows:
        require(type(row) is dict and set(row) == {'projection', 'shape', 'fp32'}
                and type(row['projection']) is str and bool(row['projection']) and type(row['shape']) is list,
                'invalid master projection')
        require(row['projection'] not in out, 'duplicate master projection')
        out[row['projection']] = TensorBytes('float32', tuple(row['shape']), row['fp32'])
    require(_master_bytes(out) == raw, 'noncanonical master projection order')
    return out


def create_block(*, geometry, block, slots, router_balancing, publication_lineage,
                 consumed_vector, state_type, bookkeeping_vector=None):
    """Build the exact current DonorCut.from_rows component representation.

    state_type is the existing promotion_adoption.BlockInstallState supplied
    by its owner. Its geometry/validators remain authoritative, including v1 N.
    Every slot supplies all ten resident components, even empty/lazy values.
    """
    require(type(consumed_vector) is bytes, 'immutable committed consumed vector required')
    if bookkeeping_vector is not None:
        require(type(bookkeeping_vector) is bytes and bookkeeping_vector == consumed_vector,
                'independent intake snapshot differs from committed consumed vector', D.REFUSED_DIGEST)
    require(set(slots) == {(l, e) for b, l, e in geometry.slots if b == block},
            'slot inventory differs from complete geometry block')
    components = {name: {} for name in COMPONENTS}
    for slot, payload in slots.items():
        require(set(payload) == SLOT_COMPONENTS, 'exact slot component inventory differs')
        for name, value in payload.items():
            components[name][slot] = _master_bytes(value) if name == 'fp32_masters' else pack(value)
    # Existing mounts omit bookkeeping_vector. Continuation mounts must supply
    # the actual intake snapshot independently; B3.6.1 requires exact agreement.
    for name in ('evidence_watermarks', 'consumed_sequences'):
        components[name][None] = consumed_vector
    components['router_balancing'][None] = pack(router_balancing)
    components['publication_lineage'][None] = publication_lineage
    state = state_type.create(geometry, block, components)
    state.check_consumed_vector(ids.cid(consumed_vector))
    return state


def load_block(raw, *, geometry, block, expected_digest, state_type):
    """Decode unprepared state; this result carries no install/readback evidence.

    Use prepare_install for the typed, geometry/spec-pinned consumer boundary.
    Legacy mounts must call prepare_block before mutation.
    """
    require(type(raw) is bytes and type(expected_digest) is bytes and len(expected_digest) == 32,
            'exact state bytes and committed digest required')
    require(ids.sha256(raw) == expected_digest, 'block state digest mismatch', D.REFUSED_DIGEST)
    row = cbor.decode(raw)
    require(type(row) is dict and set(row) == {'block', 'components'}
            and type(row['block']) is int and row['block'] == block
            and type(row['components']) is list, 'invalid or mismatched block state')
    state = state_type(geometry, block, tuple(row['components']))
    retain = getattr(state, 'retain_received_encoding', None)
    if callable(retain):
        retain(raw)
    require(state.to_bytes() == raw, 'noncanonical block state')
    return state


def slot_values(state, layer, expert):
    slots = {(l, e) for b, l, e in state.geometry.slots if b == state.block}
    return _slot_values((layer, expert), slots, lambda name: _slot_rows(state, name))


def _slot_rows(state, name):
    return {(l, e): view for l, e, view in state._iter_row_views(state.component(name))}


def block_slot_reader(state):
    """Index the immutable component rows once (zero-copy views) when visiting every slot in a block."""
    slots = {(l, e) for b, l, e in state.geometry.slots if b == state.block}
    components = {name: _slot_rows(state, name) for name in SLOT_COMPONENTS}

    def read(layer, expert):
        return _slot_values((layer, expert), slots, components.__getitem__)
    return read


def _slot_values(slot, slots, rows_for):
    require(slot in slots, 'slot outside geometry block')
    result = {}
    for name in SLOT_COMPONENTS:
        rows = rows_for(name)
        require(slot in rows, f'exact slot lacks {name}')
        raw = rows[slot]
        if isinstance(raw, memoryview):
            raw = bytes(raw)
        result[name] = _decode_slot_component(name, raw)
    return result


def _decode_slot_component(name, raw):
    if isinstance(raw, memoryview):
        raw = bytes(raw)
    return _masters(raw) if name == 'fp32_masters' else unpack(raw)


def layout_of(value):
    """Derive a local preflight template; receivers must pin it independently."""
    if isinstance(value, TensorBytes):
        return TensorLayout(value.dtype, value.shape)
    if type(value) is dict:
        return {key: layout_of(v) for key, v in value.items()}
    if type(value) in (tuple, list):
        return type(value)(layout_of(v) for v in value)
    require(type(value) in (str, bytes, int, bool, float, set, type(None)), 'unsupported expected layout')
    return type(value)


def require_layout(value, expected):
    if isinstance(expected, TensorLayout):
        require(isinstance(value, TensorBytes) and (value.dtype, value.shape) == (expected.dtype, expected.shape),
                'received tensor dtype/shape differs from receiver', D.REFUSED_BINDING)
    elif type(expected) is dict:
        require(type(value) is dict and set(value) == set(expected), 'state names differ from receiver', D.REFUSED_BINDING)
        for key in expected:
            require_layout(value[key], expected[key])
    elif type(expected) in (tuple, list):
        require(type(value) is type(expected) and len(value) == len(expected), 'state sequence layout differs', D.REFUSED_BINDING)
        for v, e in zip(value, expected, strict=True):
            require_layout(v, e)
    else:
        require(expected in (str, bytes, int, bool, float, set, type(None)) and type(value) is expected,
                'state bookkeeping type differs from receiver', D.REFUSED_BINDING)


@dataclass(frozen=True)
class PreparedBlock:
    slots: dict
    router_balancing: object
    publication_lineage: bytes
    consumed_vector: bytes


def prepare_block(state, *, expected_digest, expected_slots, expected_router,
                  expected_lineage, consumed_vector_cid, allow_empty_masters=False) -> PreparedBlock:
    """Validate *all* components before an owner begins any target mutation.

    Call after verified manifest/cut loading. The owner still enforces the
    all-rank abort, install/readback, version fences, and READY transaction.
    The pinned slot templates carry named projections in original orientation.
    RNG derivation remains (genesis_seed, block, term), per B3.6.
    """
    require(type(allow_empty_masters) is bool, 'explicit empty-master policy required')
    require(state.state_digest == expected_digest, 'block state digest mismatch', D.REFUSED_DIGEST)
    state.check_consumed_vector(consumed_vector_cid)
    slots = {(l, e) for b, l, e in state.geometry.slots if b == state.block}
    require(set(expected_slots) == slots, 'receiver must pin every slot')
    components = {}
    for name in COMPONENTS:
        rows = {(l, e): raw for l, e, raw in state._rows(state.component(name))}
        expected = {(None, None)} if name in ('evidence_watermarks', 'consumed_sequences') else set(slots)
        if name in ('router_balancing', 'publication_lineage'):
            expected.add((None, None))
        require(rows.keys() == expected, f'complete component inventory differs: {name}')
        components[name] = rows
    values = {slot: {name: _decode_slot_component(name, components[name][slot]) for name in SLOT_COMPONENTS}
              for slot in sorted(slots)}
    for slot, value in values.items():
        require_layout(value, expected_slots[slot])
        # [DECISION] The byte grammar permits []; receiver policy defaults to
        # resident projections. Only an explicit schema can opt into no masters.
        require(allow_empty_masters or len(value['fp32_masters']) > 0,
                'receiver schema requires master projections', D.REFUSED_BINDING)
    globals_ = {name: components[name][None, None]
                for name in ('router_balancing', 'publication_lineage', 'consumed_sequences')}
    require(globals_['publication_lineage'] == expected_lineage, 'publication lineage differs from committed cut', D.REFUSED_BINDING)
    router = unpack(globals_['router_balancing'])
    require_layout(router, expected_router)
    return PreparedBlock(values, router, globals_['publication_lineage'], globals_['consumed_sequences'])


@dataclass(frozen=True)
class ExpertIdentity:
    run_genesis_id: str
    run_id: str
    lineage_id: str
    layer: int
    expert: int
    base_version: int
    scale_version: int
    head_epoch: int
    anchor_sequence: int

    def __post_init__(self):
        require(all(ids.is_hex32(v) for v in (self.run_genesis_id, self.run_id, self.lineage_id)),
                'initializer needs real run lineage')
        require(all(type(v) is int and 0 <= v < 1 << 64 for v in (
            self.layer, self.expert, self.base_version, self.scale_version, self.head_epoch, self.anchor_sequence)),
            'initializer needs explicit per-expert versions')


@dataclass(frozen=True)
class BoundInitializer:
    identity: ExpertIdentity
    state_checksum: str


def bind_initializer(identity, *, expected_identity, codes, scales, carry, checksum, expected_checksum):
    """Bind actual expert content through the EXISTING FRS2/FRS3 checksum API.

    checksum is a trusted CPU binding of federated_expert_state_checksum (bind
    scale_rows when required). expected_checksum comes from authenticated
    per-expert authority, never a common-checkpoint role/display hash. This
    receipt describes integrity only; the caller authenticates its authority.
    """
    require(isinstance(identity, ExpertIdentity) and identity == expected_identity,
            'initializer expert identity/versions differ', D.REFUSED_BINDING)
    require(ids.is_hex64(expected_checksum), 'production per-expert checksum required')
    actual = checksum(codes, scales, carry, scale_version=identity.scale_version)
    require(actual == expected_checksum, 'initializer per-expert checksum differs', D.REFUSED_DIGEST)
    return BoundInitializer(identity, actual)
