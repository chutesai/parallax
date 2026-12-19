"""Pure owner-state decoding shared across T2/T5 readers of identical input bytes."""
from contextlib import contextmanager
from copy import deepcopy
from contextvars import ContextVar
from threading import Lock, get_ident

from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D

_SCOPE = ContextVar('native_owner_decode_scope', default=None)
MAX_SOURCES = 4096
MAX_COMPONENT_BYTES = 8 << 20


class OwnerDecode:
    """One bounded immutable transformation per relay. It holds no read or authority capability."""
    def __init__(self):
        self.lock = Lock()
        self.entry = None
        self.initial = None
        self.spark_initializer = None
        self.recipe = None
        self.prepared = None
        self.codec_inputs = None
        self.codec_rows = {}
        self.codec_size = 0


@contextmanager
def decoding(shared=None):
    require(shared is None or type(shared) is OwnerDecode, D.REFUSED_BINDING)
    token = _SCOPE.set((get_ident(), OwnerDecode() if shared is None else shared))
    try:
        yield
    finally:
        _SCOPE.reset(token)


def read(key, fetch, decode, *, run, block, initial=False):
    from mesh.runtime.fleet_native_handoff import geometry
    from mesh.runtime.promotion_adoption import BlockInstallState
    scope = _SCOPE.get()
    if scope is None or scope[0] != get_ident():
        return decode(fetch)
    cache = scope[1]
    if initial:
        key = key()
    # Never hold the cache lock over an accepted-head read or numerical decode.
    with cache.lock:
        previous = cache.initial if initial else cache.entry
    if previous is not None and previous[0] == key:
        _, sources, outputs = previous
        # Every immutable byte that produced the two component inventories
        # must still be readable at THIS cut and hash to its original CID.
        # fetch also polls the original request/floor on either side of IO.
        for cid in sources:
            raw = fetch(cid)
            require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        g = geometry(run)
        return tuple(BlockInstallState(g, block, components) for components in outputs)
    sources = {}
    def recorded(cid):
        raw = fetch(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        if len(sources) <= MAX_SOURCES:
            sources[cid] = None
        return raw
    outputs = decode(recorded)
    if len(sources) <= MAX_SOURCES and sum(len(raw) for state in outputs for raw in state.components) <= MAX_COMPONENT_BYTES:
        entry = key, tuple(sources), tuple(state.components for state in outputs)
        with cache.lock:
            if initial:
                cache.initial = entry
            else:
                cache.entry = entry
    return outputs


def initial_preflight(state, consumed_vector_cid):
    """Reuse complete receiver preflight only for identical cold block bytes."""
    from mesh.runtime.fleet_native_initial import prepare_checkpoint
    from mesh.runtime.promotion_adoption import BlockInstallState
    scope = _SCOPE.get()
    cache = None
    if (scope is not None and scope[0] == get_ident() and type(state) is BlockInstallState
            and type(state.components) is tuple and sum(map(len, state.components)) <= MAX_COMPONENT_BYTES):
        cache = scope[1]
        key = state.geometry, state.block, state.components, consumed_vector_cid
        with cache.lock:
            if cache.prepared is not None and cache.prepared[0] == key:
                previous = cache.prepared[1]
            else:
                previous = None
        if previous is not None:
            return deepcopy(previous, {id(previous.geometry): previous.geometry})
    prepared = prepare_checkpoint(state, state, consumed_vector_cid)
    if cache is not None:
        # BlockGeometry is frozen and its derived indexes are read-only
        # mapping proxies. Each caller owns the mutable PreparedBlock values.
        retained = deepcopy(prepared, {id(prepared.geometry): prepared.geometry})
        with cache.lock:
            cache.prepared = key, retained
    return prepared


def spark_coordinates(source, fetch):
    """Read the accepted initializer and retain its CID and two scalar coordinates."""
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.fleet_native_initial import declared_payload
    cid = source['descriptor']['initializer']
    raw = declared_payload(source, cid, fetch)
    scope = _SCOPE.get()
    cache = scope[1] if scope is not None and scope[0] == get_ident() else None
    if cache is not None:
        with cache.lock:
            if cache.spark_initializer is not None and cache.spark_initializer[0] == cid:
                return cache.spark_initializer[1]
    initializer = unpack(raw)
    composer, epoch = initializer['composer_id'], initializer['membership_epoch']
    require(type(composer) is int and type(epoch) is int and epoch >= 0, D.REFUSED_BINDING)
    result = composer, epoch
    if cache is not None:
        with cache.lock:
            cache.spark_initializer = cid, result
    return result


def owner_recipe(source, fetch):
    """Physically read the class recipe and return its digest, private config and MLX epoch."""
    from mesh.runtime.fleet_formats.tensors import pack, unpack
    from mesh.runtime.fleet_native_initial import declared_payload
    capacity = source['capacity_class']
    require(capacity in ('spark-gb10-128', 'm5max-128'), D.REFUSED_POLICY)
    spark = capacity == 'spark-gb10-128'
    cid = source['descriptor']['recipe' if spark else 'export']
    raw = declared_payload(source, cid, fetch)
    key = capacity, cid
    scope = _SCOPE.get()
    cache = scope[1] if scope is not None and scope[0] == get_ident() else None
    if cache is not None:
        with cache.lock:
            previous = cache.recipe
        if previous is not None and previous[0] == key:
            _, recipe_cid, encoded, epoch = previous
            return recipe_cid, unpack(encoded), epoch

    if spark:
        recipe = unpack(raw)
        recipe_cid, config, epoch = cid, recipe['relora'], None
    else:
        from mesh.participant.backends.mlx_native.owner_optimizer import policy
        recipe = unpack(raw)['descriptor']['recipe']
        execution = policy(recipe['sync'])
        require(execution is not None and execution['v'] == 2 and execution['fold']['v'] in (3, 4),
                D.REFUSED_POLICY, 'original MLX round/sequence policy required')
        recipe_cid, config, epoch = ids.cid(pack(recipe)), execution['config'], execution['fold']['membership_epoch']
    if cache is not None:
        encoded = pack(config)
        if len(encoded) <= MAX_COMPONENT_BYTES:
            with cache.lock:
                cache.recipe = key, recipe_cid, encoded, epoch
    return recipe_cid, config, epoch


def encoded_slot(inputs, slot, encode):
    """Retain only immutable codec output for one complete, authenticated owner state."""
    scope = _SCOPE.get()
    if scope is None or scope[0] != get_ident():
        return encode()
    cache = scope[1]
    with cache.lock:
        if cache.codec_inputs == inputs and slot in cache.codec_rows:
            return cache.codec_rows[slot]
    payload, norm = encode()
    if type(payload) is bytes and type(norm) is float and len(payload) <= MAX_COMPONENT_BYTES:
        with cache.lock:
            if cache.codec_inputs != inputs:
                cache.codec_inputs, cache.codec_rows, cache.codec_size = inputs, {}, 0
            if slot not in cache.codec_rows and len(cache.codec_rows) < 17 and cache.codec_size+len(payload) <= MAX_COMPONENT_BYTES:
                cache.codec_rows[slot] = (payload, norm)
                cache.codec_size += len(payload)
    return payload, norm
