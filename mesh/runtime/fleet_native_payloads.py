"""Bounded payload metadata for native export root v3.

Only immutable parsed content is cached. A caller must authenticate the exact
root under its current cut before using this table. No source, qualification,
signature, membership, deadline or authorization verdict enters this cache.
"""
from collections import OrderedDict
from threading import RLock
from types import MappingProxyType

from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, PAYLOAD_BYTES_V2
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


_TABLES, _LOCK = OrderedDict(), RLock()
MAX_ENTRIES = 256_000


def entries(value):
    require(type(value) is dict and len(value) <= MAX_ENTRIES, D.REFUSED_LIMIT)
    for cid,item in value.items():
        require(ids.is_cid(cid) and type(item) is tuple and len(item) == 2 and
            type(item[0]) is int and 0 < item[0] <= PAYLOAD_BYTES_V2 and ids.is_cid(item[1]),
            D.REFUSED_BINDING)
    return value


def index(value):
    require(type(value) is dict and set(value) == {'v','cid','size','parts'} and
        type(value['v']) is int and value['v'] == 1 and ids.is_cid(value['cid']) and
        type(value['size']) is int and 0 < value['size'] <= PAYLOAD_BYTES_V2 and
        type(value['parts']) is tuple and len(value['parts']) ==
        (value['size']+SLICE_BYTES-1)//SLICE_BYTES and all(ids.is_cid(cid) for cid in value['parts']),
        D.REFUSED_BINDING)
    return value


def decode(raw, metadata):
    index(metadata)
    require(type(raw) is bytes and len(raw) == metadata['size'] and ids.cid(raw) == metadata['cid'],
            D.REFUSED_DIGEST)
    return MappingProxyType(entries(unpack(raw)))


def table(source, fetch, *, verify_parts=False):
    """Custody checks can reuse parsing only after re-reading every physical index part."""
    if source['v'] in (1,2) or ('payloads' in source and not verify_parts):
        return source['payloads']
    require(source['v'] == 3, D.REFUSED_BINDING)
    metadata = index(source['payload_index'])
    key = pack(metadata)
    with _LOCK:
        cached = _TABLES.get(key)
        if cached is not None:
            _TABLES.move_to_end(key)
            if not verify_parts:
                return cached
    parts = []
    for i,cid in enumerate(metadata['parts']):
        raw = fetch(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid and
            len(raw) == min(SLICE_BYTES,metadata['size']-i*SLICE_BYTES), D.REFUSED_DIGEST)
        if cached is None:
            parts.append(raw)
    if cached is not None:
        return cached
    result = decode(b''.join(parts),metadata)
    with _LOCK:
        _TABLES[key] = result
        _TABLES.move_to_end(key)
        while len(_TABLES) > 2:
            _TABLES.popitem(last=False)
    return result
