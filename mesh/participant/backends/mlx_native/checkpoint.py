"""Streaming checkpoint composition using the existing exact typed grammar.

Each record is independently bounded and hashes into an ordered root. The
supervisor supplies authenticated expected root and metadata. A receiver stages
ALL records before commit; this is a local archive, not a new fleet wire type.
"""
from dataclasses import dataclass
import hashlib
from copy import deepcopy

from mesh.runtime.fleet_formats.adapters import COMPONENTS, require_layout
from mesh.runtime.fleet_formats.tensors import pack, unpack, require


CHUNK_ELEMENTS = 1 << 20


@dataclass(frozen=True)
class Record:
    name: str
    payload: bytes


def root(records):
    h = hashlib.sha256()
    seen = set()
    for record in records:
        require(type(record) is Record and record.name not in seen, 'duplicate/invalid checkpoint record')
        seen.add(record.name)
        h.update(pack((record.name, len(record.payload), hashlib.sha256(record.payload).digest())))
    return h.digest()


def compose(*, authority, recipe, counters, tensors, warm):
    """Iterators permit device -> bounded host -> caller sink with no full copy."""
    require(type(authority) is bytes and bool(authority), 'checkpoint authority missing')
    require(set(warm) == set(COMPONENTS), 'complete twelve-component checkpoint required')
    yield Record('header', pack(dict(version=1, authority=authority, recipe=recipe, counters=counters)))
    for name, value in tensors:
        yield Record('tensor/' + name, pack(value))
    for component in COMPONENTS:
        yield Record('warm/' + component, pack(warm[component]))


def receive(records, *, expected_root, authority, recipe, specs, warm_layout):
    """Host receiver, complete validation before caller can swap any state."""
    h = hashlib.sha256()
    header, tensors, warm, seen = None, {}, {}, set()
    for record in records:
        require(type(record) is Record and record.name not in seen, 'duplicate/invalid checkpoint record')
        seen.add(record.name)
        h.update(pack((record.name, len(record.payload), hashlib.sha256(record.payload).digest())))
        value = unpack(record.payload)
        if record.name == 'header':
            require(header is None and len(seen) == 1, 'checkpoint header must be first')
            header = value
        elif record.name.startswith('tensor/'):
            name = record.name[7:]
            require(name in specs and (value.dtype, value.shape) == (specs[name].dtype, specs[name].shape), 'checkpoint tensor differs')
            tensors[name] = value
        elif record.name.startswith('warm/'):
            warm[record.name[5:]] = value
        else:
            require(False, 'unknown checkpoint record')
    require(h.digest() == expected_root, 'checkpoint ordered root differs')
    require(header is not None and header == dict(version=1, authority=authority, recipe=recipe,
            counters=header.get('counters')), 'checkpoint authority/recipe differs')
    require(type(header['counters']) is dict and set(header['counters']) == {'steps', 'productive_tokens', 'input_tokens'} and
            all(type(v) is int and v >= 0 for v in header['counters'].values()) and
            header['counters']['productive_tokens'] <= header['counters']['input_tokens'], 'invalid checkpoint counters')
    require(set(tensors) == set(specs) and set(warm) == set(COMPONENTS), 'incomplete checkpoint')
    require_layout(warm, warm_layout)
    return tensors, warm, header['counters']


def install_prepared(prepared, *, state, schema, tensor_paths, warm_paths, expected_geometry, expected_block):
    """Pure composition from the real PreparedInstall, no READY authorization.

    Paths are independently receiver-pinned tuples into prepared.values.slots
    or globals. Every destination and every warm component must be mapped.
    Caller/owner still verifies cut, geometry and all-rank native readback.
    """
    from .state import LearnerState
    from mesh.runtime.fleet_formats.consumer import PreparedInstall
    require(type(prepared) is PreparedInstall, 'complete canonical PreparedInstall required')
    require(prepared.geometry == expected_geometry and prepared.block == expected_block, 'canonical install geometry/block differs')
    require(set(tensor_paths) == set(schema.specs) and set(warm_paths) == set(COMPONENTS), 'complete install mapping required')
    sources = dict(slots=prepared.values.slots, router=prepared.values.router_balancing,
                   lineage=prepared.values.publication_lineage, intake=prepared.values.consumed_vector)
    def take(path):
        require(type(path) is tuple and bool(path), 'receiver-pinned install path required')
        value = sources
        try:
            for part in path:
                value = value[part]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('canonical install path absent: ' + str(path)) from exc
        return deepcopy(value)
    candidate = LearnerState({n: take(p) for n, p in tensor_paths.items()},
                             {n: take(p) for n, p in warm_paths.items()}, state.steps,
                             state.productive_tokens, state.input_tokens)
    candidate.validate(schema)
    return candidate
