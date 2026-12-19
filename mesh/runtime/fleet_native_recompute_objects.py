"""Original accepted export bytes in the replay's bounded part addressing.

The signed source names logical objects. A replay also splits the source root
itself, which need not have standalone physical blobs for those new slices.
Resolve slices ONLY from the already authenticated source and its existing
bounded reader. This supplies bytes, never qualification or work authority.
"""
from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, source_slice
from mesh.runtime.fleet_native_payloads import table
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def original_parts(manifest, source, cut):
    cut.budget.check()
    require(source['v'] in (2, 3), D.REFUSED_POLICY)
    run = cut._run
    special = {cid:cut.blob(cid) for cid in
        (manifest['source'], run['native_exports_cid'], run['capability_limits'])}
    payloads = table(source, cut.blob)
    sizes = {cid:len(raw) for cid, raw in special.items()}
    sizes.update({cid:row[0] for cid, row in payloads.items()})
    if source['v'] == 3:sizes[source['payload_index']['cid']] = source['payload_index']['size']
    values = manifest['values']
    require(type(values) is dict and len(values) <= 256_000 and set(values) == set(sizes), D.REFUSED_BINDING)
    locations = {}
    for cid, parts in values.items():
        cut.budget.check()
        require(ids.is_cid(cid) and type(parts) is tuple and
            len(parts) == (sizes[cid]+SLICE_BYTES-1)//SLICE_BYTES and
            all(ids.is_cid(part) for part in parts), D.REFUSED_BINDING)
        for index, part in enumerate(parts):locations.setdefault(part, (cid, index*SLICE_BYTES))
    require(len(locations) <= 300_000, D.REFUSED_LIMIT)
    def read(part):
        cut.budget.check()
        require(part in locations, D.REFUSED_BINDING)
        cid, offset = locations[part]
        raw = (special[cid][offset:offset+SLICE_BYTES] if cid in special else
            source_slice(cut, source, dict(source=manifest['source'], cid=cid, offset=offset))['raw'])
        require(type(raw) is bytes and len(raw) == min(SLICE_BYTES, sizes[cid]-offset) and
            ids.cid(raw) == part, D.REFUSED_DIGEST)
        cut.budget.check()
        return raw
    return read
