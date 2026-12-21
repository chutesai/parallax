"""Bounded pure native initializer reads under one original accepted cut.

Scalar v1 remains unchanged. V2 groups immutable slices, with no cached source,
qualification, fence or authorization decision. Every group repeats the full
original source checks and closing checks inside the original RPC budget.
"""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


MAX_GROUP = 32
MAX_INDEX_GROUP = 128  # Metadata only; original physical slice group stays 32.
MAX_VALUES = 256
MAX_VALUE_BYTES = 8 << 20


def indexes(cut, source, body, *, boundary):
    """Original v2/v3 fragment indexes, without downloading numerical planes."""
    from mesh.runtime.fleet_native_artifacts import ROOT_BYTES, SLICE_BYTES, payload_size
    from mesh.runtime.fleet_native_payloads import table
    require(type(body) is dict and set(body) == {'v','source','cids'} and
        type(body['v']) is int and body['v'] == 3 and ids.is_cid(body['source']) and
        type(body['cids']) is list and 0 < len(body['cids']) <= MAX_INDEX_GROUP and
        all(ids.is_cid(cid) for cid in body['cids']) and len(set(body['cids'])) == len(body['cids']) and
        source['v'] in (2,3),D.REFUSED_BINDING)
    payloads = table(source,cut.blob)
    require(all(cid in payloads for cid in body['cids']),D.REFUSED_BINDING)
    result = []
    for cid in body['cids']:
        boundary()
        raw = cut.blob(payloads[cid][1])
        require(type(raw) is bytes and ids.cid(raw) == payloads[cid][1],D.REFUSED_DIGEST)
        value = cbor.decode(raw)
        size = payload_size(dict(source,payloads=payloads),cid)
        require(type(value) is dict and set(value) == {'v','cid','size','parts'} and
            type(value['v']) is int and value['v'] == 1 and value['cid'] == cid and
            type(value['size']) is int and value['size'] == size and type(value['parts']) is list and
            len(value['parts']) == (size+SLICE_BYTES-1)//SLICE_BYTES and
            all(ids.is_cid(part) for part in value['parts']),D.REFUSED_BINDING)
        result.append(value)
    result = dict(v=3,source=body['source'],indexes=result)
    require(len(cbor.encode(result)) <= ROOT_BYTES,D.REFUSED_LIMIT)
    boundary()
    return result


def read_indexes(artifacts, cids):
    from mesh.runtime.fleet_native_artifacts import ROOT_BYTES, SLICE_BYTES, payload_size
    require(artifacts.value['v'] in (2,3) and type(cids) in (tuple,list) and 0 < len(cids) <= MAX_INDEX_GROUP and
        all(ids.is_cid(cid) for cid in cids) and all(cid in artifacts.value['payloads'] for cid in cids) and
        len(set(cids)) == len(cids),D.REFUSED_BINDING)
    require(not artifacts.client.endpoint.cancel.is_set(),D.REVOKED)
    slots = getattr(artifacts, '_bridge_slots', None)
    from contextlib import nullcontext
    from mesh.wire.status import DynError
    for attempt in range(8):
        try:
            with (slots if slots is not None else nullcontext()):
                result = artifacts.client.request('NativeSourceRead',dict(v=3,source=artifacts.cid,cids=list(cids)))
            break
        except DynError as exc:
            if exc.status != D.REFUSED_LIMIT or artifacts.client.endpoint.cancel.is_set() or attempt >= 7:
                raise
            artifacts.client.endpoint.cancel.wait(0.02)
    require(type(result) is dict and set(result) == {'v','source','indexes'} and type(result['v']) is int and
        result['v'] == 3 and result['source'] == artifacts.cid and type(result['indexes']) is list and
        len(result['indexes']) == len(cids),D.REFUSED_BINDING)
    require(len(cbor.encode(result)) <= ROOT_BYTES,D.REFUSED_LIMIT)
    values = {}
    for cid,index in zip(cids,result['indexes'],strict=True):
        size = payload_size(artifacts.value,cid)
        require(type(index) is dict and set(index) == {'v','cid','size','parts'} and
            type(index['v']) is int and index['v'] == 1 and index['cid'] == cid and
            type(index['size']) is int and index['size'] == size and type(index['parts']) is list and
            len(index['parts']) == (size+SLICE_BYTES-1)//SLICE_BYTES and
            all(ids.is_cid(part) for part in index['parts']) and
            ids.cid(cbor.encode(index)) == artifacts.value['payloads'][cid][1],D.REFUSED_DIGEST)
        values[cid] = tuple(index['parts'])
    require(not artifacts.client.endpoint.cancel.is_set(),D.REVOKED)
    return values


def slices(cut, source, body, *, boundary):
    from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, ROOT_BYTES, source_slice, payload_size
    from mesh.runtime.fleet_native_payloads import table
    require(type(body) is dict and set(body) == {'v','source','requests'} and
        type(body['v']) is int and body['v'] == 2 and ids.is_cid(body['source']) and
        type(body['requests']) is list and 0 < len(body['requests']) <= MAX_GROUP,
        D.REFUSED_BINDING)
    metadata = source.get('payload_index')
    payloads = table(source,cut.blob)
    seen, charge = set(), 256
    for row in body['requests']:
        boundary()
        require(type(row) is dict and set(row) == {'cid','offset'} and ids.is_cid(row['cid']) and
            type(row['offset']) is int, D.REFUSED_BINDING)
        key = row['cid'],row['offset']
        require(key not in seen,D.REFUSED_BINDING)
        seen.add(key)
        size = (metadata['size'] if metadata is not None and row['cid'] == metadata['cid'] else
            payload_size(dict(source,payloads=payloads),row['cid']) if row['cid'] in payloads else 0)
        require(0 <= row['offset'] < size and
            (source['v'] == 1 or row['offset'] % SLICE_BYTES == 0),D.REFUSED_BINDING)
        charge += min(SLICE_BYTES,size-row['offset'])+256
        require(charge <= ROOT_BYTES,D.REFUSED_LIMIT)
    parts = []
    for row in body['requests']:
        boundary()
        parts.append(source_slice(cut,source,dict(source=body['source'],**row)))
    value = dict(v=2,source=body['source'],parts=parts)
    require(len(cbor.encode(value)) <= ROOT_BYTES <= S.BULK_BYTES,D.REFUSED_LIMIT)
    boundary()
    return value


def read_many(artifacts, cids):
    """Read a bounded immutable group; large payloads keep original scalar IO."""
    from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, ROOT_BYTES, payload_size
    require(type(cids) in (tuple,list) and len(cids) <= MAX_VALUES and all(ids.is_cid(cid) for cid in cids) and
        len(set(cids)) == len(cids) and all(cid in artifacts.value['payloads'] for cid in cids),
        D.REFUSED_BINDING)
    require(sum(payload_size(artifacts.value,cid) for cid in cids) <= MAX_VALUE_BYTES,D.REFUSED_LIMIT)
    result, group, charge = {}, [], 256
    def flush():
        if not group:return
        require(not artifacts.client.endpoint.cancel.is_set(),D.REVOKED)
        slots = getattr(artifacts, '_bridge_slots', None)
        from contextlib import nullcontext
        from mesh.wire.status import DynError
        for attempt in range(8):
            try:
                with (slots if slots is not None else nullcontext()):
                    value = artifacts.client.request('NativeSourceRead',dict(v=2,source=artifacts.cid,
                        requests=[dict(cid=cid,offset=0) for cid in group]))
                break
            except DynError as exc:
                if exc.status != D.REFUSED_LIMIT or artifacts.client.endpoint.cancel.is_set() or attempt >= 7:
                    raise
                artifacts.client.endpoint.cancel.wait(0.02)
        require(type(value) is dict and set(value) == {'v','source','parts'} and
            type(value['v']) is int and value['v'] == 2 and value['source'] == artifacts.cid and
            type(value['parts']) is list and len(value['parts']) == len(group),D.REFUSED_BINDING)
        require(len(cbor.encode(value)) <= ROOT_BYTES,D.REFUSED_LIMIT)
        for cid,row in zip(group,value['parts'],strict=True):
            size = payload_size(artifacts.value,cid)
            require(type(row) is dict and set(row) == {'source','cid','offset','size','raw'} and
                (row['source'],row['cid'],row['offset'],row['size']) == (artifacts.cid,cid,0,size) and
                type(row['offset']) is int and type(row['size']) is int and type(row['raw']) is bytes and
                len(row['raw']) == size and ids.cid(row['raw']) == cid,D.REFUSED_DIGEST)
            result[cid] = row['raw']
        require(not artifacts.client.endpoint.cancel.is_set(),D.REVOKED)
        group.clear()
    for cid in cids:
        size = payload_size(artifacts.value,cid)
        if size > SLICE_BYTES:
            flush(); charge = 256
            result[cid] = artifacts.read(cid)
            continue
        if len(group) == MAX_GROUP or charge+size+256 > ROOT_BYTES:
            flush(); charge = 256
        group.append(cid); charge += size+256
    flush()
    return result


def tensor_values(reader, tree, *, require_all_small=False):
    """Bounded shared immutable leaves for ONE tensor-tree decode."""
    from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, payload_size
    chunks,charge = {},0
    complete = True
    def collect(value):
        nonlocal charge, complete
        if require_all_small and not complete:return
        if type(value) is dict:
            if set(value) == {'__native_tensor_v1__'}:
                layout = value['__native_tensor_v1__']
                reader.layout(layout)
                for cid in layout['chunks']:
                    if getattr(reader, 'derived_codes', False) and cid not in reader.artifacts.value['payloads']:
                        continue  # a derived expert code chunk: computed by the row reader, never fetched
                    size = payload_size(reader.artifacts.value,cid)
                    if size > SLICE_BYTES:
                        if require_all_small:
                            complete = False
                            return
                        continue
                    if cid in chunks:
                        continue
                    if len(chunks) >= MAX_VALUES or charge+size > MAX_VALUE_BYTES:
                        complete = False
                        continue
                    chunks[cid] = None
                    charge += size
            else:
                for child in value.values():collect(child)
        elif type(value) in (tuple,list):
            for child in value:collect(child)
    collect(tree)
    if require_all_small and not complete:
        return None
    return reader.artifacts.read_many(tuple(chunks))


class ExpertGroups:
    """One bounded lookahead of immutable expert rows and shared small leaves.

    This is source IO inside the original initializer, never a reusable live
    authorization. The participant retains its original permission, physical
    admission and final attach checks. Scalar readers keep their original path.
    """
    def __init__(self, artifacts, reader, experts):
        self.artifacts,self.reader,self.experts = artifacts,reader,experts
        self.keys = sorted(experts)
        self.positions = {key:i for i,key in enumerate(self.keys)}
        self.rows,self.values = {},{}

    def row(self, key):
        from mesh.runtime.fleet_formats.tensors import unpack
        from mesh.runtime.fleet_native_artifacts import ROOT_BYTES, payload_size
        if not callable(getattr(self.artifacts,'read_many',None)):
            return self.artifacts.read_value(self.experts[key]),None
        from mesh.runtime.fleet_native_recompute_factories import InputArtifacts
        if type(self.artifacts) is InputArtifacts:
            # The fixed child has no RankClient or credential. Its original
            # controller boundary retains cancellation/deadline/parent checks.
            self.artifacts.boundary()
        else:
            require(not self.artifacts.client.endpoint.cancel.is_set(),D.REVOKED)
        if key not in self.rows:
            start = self.positions[key]
            keys, charge = [], 0
            for candidate in self.keys[start:start+MAX_GROUP]:
                size = payload_size(self.artifacts.value,self.experts[candidate])
                if keys and charge+size > ROOT_BYTES:break
                keys.append(candidate);charge += size
            if charge > MAX_VALUE_BYTES:
                return self.artifacts.read_value(self.experts[key]),None
            rows = self.artifacts.read_many(tuple(dict.fromkeys(self.experts[k] for k in keys)))
            decoded = {k:unpack(rows[self.experts[k]]) for k in keys}
            values = tensor_values(self.reader,decoded)
            self.rows,self.values = decoded,values
        return self.rows[key],self.values
