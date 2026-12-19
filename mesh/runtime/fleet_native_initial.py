"""Original native owner checkpoint, independently pinned by the signed export.

The export's full block is a receiver reference, not a READY or an E head.
Only the block-global head pin changes after publication. All other twelve
component bytes must agree, including both independently captured intake rows.
"""
from types import SimpleNamespace

from mesh.control import schema as S
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, PAYLOAD_BYTES_V2
from mesh.runtime.fleet_native_export import NativeTensorReader
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.fleet_native_objects import checked
from mesh.runtime.fleet_native_state import pin
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState, verify_committed_frames
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def export_owner(writer, state, *, run):
    """Serialize an actual locked full capture; no initialization or signing."""
    require(type(state) is BlockInstallState and state.geometry == geometry(run), D.REFUSED_BINDING)
    read_slot = A.block_slot_reader(state)
    slots = {(l,e):writer.tree(read_slot(l,e), inline_bytes=32)
             for b,l,e in state.geometry.slots if b == state.block}
    globals_ = {name:next(raw for l,e,raw in state._rows(state.component(name)) if l is None)
        for name in ('router_balancing','publication_lineage','consumed_sequences','evidence_watermarks')}
    require(globals_['consumed_sequences'] == globals_['evidence_watermarks'], D.REFUSED_DIGEST)
    return writer.value(dict(v=1,kind='native-original-owner-v1',block=state.block,
        state_digest=state.state_digest,slots=slots,globals=globals_))


class NativeCheckpointChunks:
    """Verify a cross-class archived Torch chunk before the portable CPU decoder reads it."""
    def __init__(self, read):
        self.read = read

    def get(self, digest):
        require(ids.is_hex64(digest), D.REFUSED_BINDING)
        cid = ids.CID_PREFIX + bytes.fromhex(digest)
        raw = self.read(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        tensor = V.unpack(raw)
        require(type(tensor) is V.TensorBytes and len(tensor.shape) == 1, D.REFUSED_BINDING)
        return raw


def declared_payload(source, cid, fetch):
    """Read and hash every part of one value declared by the accepted export."""
    from mesh.runtime.fleet_native_payloads import table
    payloads = table(source,fetch,verify_parts=True)
    require(source['v'] in (2,3) and cid in payloads, D.REFUSED_BINDING)
    return payload_bytes(payloads, cid, fetch)


def payload(source, cid, fetch):
    return V.unpack(declared_payload(source, cid, fetch))


def payload_bytes(payloads, cid, fetch):
    size, index_cid = payloads[cid]
    require(0 < size <= PAYLOAD_BYTES_V2, D.REFUSED_LIMIT)
    index = cbor.decode(checked(fetch,index_cid))
    require(type(index) is dict and set(index) == {'v','cid','size','parts'} and
        type(index['v']) is int and index['v'] == 1 and index['cid'] == cid and
        type(index['size']) is int and index['size'] == size and
        type(index['parts']) is list and len(index['parts']) == (size+SLICE_BYTES-1)//SLICE_BYTES and
        all(ids.is_cid(p) for p in index['parts']), D.REFUSED_BINDING)
    parts = []
    for i,part in enumerate(index['parts']):
        raw = checked(fetch,part)
        require(len(raw) == min(SLICE_BYTES,size-i*SLICE_BYTES), D.REFUSED_DIGEST)
        parts.append(raw)
    raw = b''.join(parts)
    require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
    return raw


def reference(run, source, fetch, block):
    from mesh.runtime.fleet_native_owner_decode import read
    # The full serialized export chooses the grammar, table and tensor tree.
    # Re-read and hash every immutable operand on every source hit.
    def key():
        return S.RUN_OBJECTS.encode(run), source if type(source) is bytes else V.pack(source), block
    return read(key, fetch, lambda current:(_reference(run, source, current, block),),
                run=run, block=block, initial=True)[0]


def _cbor_hdr(major: int, n: int) -> bytes:
    if n < 24:
        return bytes([(major << 5) | n])
    if n < 0x100:
        return bytes([(major << 5) | 24, n])
    if n < 0x10000:
        return bytes([(major << 5) | 25]) + n.to_bytes(2, 'big')
    if n < 0x100000000:
        return bytes([(major << 5) | 26]) + n.to_bytes(4, 'big')
    return bytes([(major << 5) | 27]) + n.to_bytes(8, 'big')


def reference_component_digests(run, source, fetch, block):
    """Stream export reference one slot at a time and return (state_digest, [12 component_digests]) in O(1 slot) RAM."""
    import hashlib
    from mesh.runtime.fleet_native_payloads import table
    from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS

    if type(source) is bytes:
        source = V.unpack(source)
    desc = source['descriptor']
    require(desc.get('kind') in ('spark-main-v2', 'mlx-main-v2') and
            ids.is_cid(desc.get('owner_state')), D.RETRY_UNAVAILABLE,
            'independently signed original native owner checkpoint unavailable')
    row = payload(source, desc['owner_state'], fetch)
    require(type(row) is dict and set(row) == {'v', 'kind', 'block', 'state_digest', 'slots', 'globals'} and
        type(row['v']) is int and row['v'] == 1 and row['kind'] == 'native-original-owner-v1' and
        type(row['block']) is int and row['block'] == block, D.REFUSED_BINDING)
    g = geometry(run)
    expected_slots = {(l, e) for b, l, e in g.slots if b == block}
    require(type(row['slots']) is dict and set(row['slots']) == expected_slots, D.REFUSED_BINDING)
    globals_ = row['globals']
    require(type(globals_) is dict and set(globals_) ==
        {'router_balancing', 'publication_lineage', 'consumed_sequences', 'evidence_watermarks'} and
        all(type(v) is bytes for v in globals_.values()), D.REFUSED_BINDING)
    consumed_vec = globals_['consumed_sequences']
    require(globals_['evidence_watermarks'] == consumed_vec, D.REFUSED_DIGEST)
    # Validate consumed vector structure identically to BlockInstallState.check_consumed_vector
    vec_val = cbor.decode(consumed_vec)
    require(isinstance(vec_val, list), D.REFUSED_DIGEST)
    router_packed = V.pack(V.unpack(globals_['router_balancing']))
    lineage_bytes = globals_['publication_lineage']

    payloads = table(source, fetch)
    reader = NativeTensorReader(SimpleNamespace(
        value=dict(source, payloads=payloads),
        read_value=lambda cid: V.unpack(payload_bytes(payloads, cid, fetch)),
    ))
    sorted_slots = sorted(expected_slots)
    k_data = cbor.encode('data')
    k_layer = cbor.encode('layer')
    k_expert = cbor.encode('expert')
    block_wide = {
        'evidence_watermarks': consumed_vec,
        'consumed_sequences': consumed_vec,
        'router_balancing': router_packed,
        'publication_lineage': lineage_bytes,
    }
    hashers = {}
    for name in BLOCK_COMPONENTS:
        h = hashlib.sha256()
        has_global = name in block_wide
        has_slots = name in A.SLOT_COMPONENTS
        count = (1 if has_global else 0) + (len(sorted_slots) if has_slots else 0)
        h.update(_cbor_hdr(4, count))
        if has_global:
            d = block_wide[name]
            h.update(b'\xa1' + k_data + _cbor_hdr(2, len(d)))
            h.update(d)
        hashers[name] = h

    for layer, expert in sorted_slots:
        slot_val = reader.tree(row['slots'][(layer, expert)])
        require(set(slot_val) == A.SLOT_COMPONENTS, D.REFUSED_BINDING)
        tail = k_layer + cbor.encode(layer) + k_expert + cbor.encode(expert)
        for name, val in slot_val.items():
            packed = A._master_bytes(val) if name == 'fp32_masters' else V.pack(val)
            h = hashers[name]
            h.update(b'\xa3' + k_data + _cbor_hdr(2, len(packed)))
            h.update(packed)
            h.update(tail)
            del packed
        del slot_val

    return row['state_digest'], [hashers[name].digest() for name in BLOCK_COMPONENTS]


def _reference(run, source, fetch, block):
    if type(source) is bytes:
        source = V.unpack(source)
    desc = source['descriptor']
    require(desc.get('kind') in ('spark-main-v2','mlx-main-v2') and
            ids.is_cid(desc.get('owner_state')), D.RETRY_UNAVAILABLE,
            'independently signed original native owner checkpoint unavailable')
    row = payload(source,desc['owner_state'],fetch)
    require(type(row) is dict and set(row) == {'v','kind','block','state_digest','slots','globals'} and
        type(row['v']) is int and row['v'] == 1 and row['kind'] == 'native-original-owner-v1' and
        type(row['block']) is int and row['block'] == block, D.REFUSED_BINDING)
    g = geometry(run)
    expected_slots = {(l,e) for b,l,e in g.slots if b == block}
    require(type(row['slots']) is dict and set(row['slots']) == expected_slots, D.REFUSED_BINDING)
    from mesh.runtime.fleet_native_payloads import table
    from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS
    payloads = table(source, fetch)
    reader = NativeTensorReader(SimpleNamespace(value=dict(source, payloads=payloads),
        read_value=lambda cid:V.unpack(payload_bytes(payloads, cid, fetch))))
    globals_ = row['globals']
    require(type(globals_) is dict and set(globals_) ==
        {'router_balancing','publication_lineage','consumed_sequences','evidence_watermarks'} and
        all(type(v) is bytes for v in globals_.values()), D.REFUSED_BINDING)
    consumed_vec = globals_['consumed_sequences']
    require(globals_['evidence_watermarks'] == consumed_vec, D.REFUSED_DIGEST)
    # Stream one slot at a time into encoded per-component rows instead of holding all unpacked slots simultaneously.
    comp_rows = {name: [] for name in BLOCK_COMPONENTS}
    comp_rows['evidence_watermarks'].append((None, None, consumed_vec))
    comp_rows['consumed_sequences'].append((None, None, consumed_vec))
    comp_rows['router_balancing'].append((None, None, V.pack(V.unpack(globals_['router_balancing']))))
    comp_rows['publication_lineage'].append((None, None, globals_['publication_lineage']))
    for layer, expert in sorted(expected_slots):
        slot_val = reader.tree(row['slots'][(layer, expert)])
        require(set(slot_val) == A.SLOT_COMPONENTS, D.REFUSED_BINDING)
        for name, val in slot_val.items():
            comp_rows[name].append((layer, expert, A._master_bytes(val) if name == 'fp32_masters' else V.pack(val)))
        del slot_val
    encoded = tuple(BlockInstallState._encode_rows(comp_rows[name]) for name in BLOCK_COMPONENTS)
    del comp_rows
    state = BlockInstallState(g, block, encoded)
    state.check_consumed_vector(ids.cid(consumed_vec))
    require(state.state_digest == row['state_digest'], D.REFUSED_DIGEST)
    return state


def installed(service, head, reads):
    """Full received E state compared to the independent signed initializer."""
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.fleet_native_registry import roots
    run, block = service.ro, head['block']
    geometry(run)
    own = reads.decoded(f'own/{block}',E.OWN)
    require(own is not None and (head['term'],head['fold_seq'],own['term'],own['state']) ==
            (1,1,1,'ACTIVE'), D.REFUSED_PREDECESSOR)
    holder = own['holder_pid'], own['holder_inc']
    candidates = [(entry,source,raw) for entry,source,raw in roots(run,service._cpu_source_blob,decode_for=holder)
        if (entry['participant_id'],entry['incarnation']) == holder]
    require(len(candidates) == 1, D.REFUSED_RECEIPT)
    entry, source, original_raw = candidates[0]
    member = _member(service,reads,own)
    require(entry['capacity_class'] == member['capacity_class'] and source['descriptor'].get('kind') ==
        {'spark-gb10-128':'spark-main-v2','m5max-128':'mlx-main-v2'}.get(member['capacity_class']),
        D.REFUSED_BINDING)
    raw_head = reads.get(f'head/{block}').value
    expected = pin(reference(run,original_raw,service._cpu_source_blob,block),run,raw_head)
    payloads = verify_committed_frames(raw_head,binding=S.binding_of(run),
        pubkey=member['node_pubkey'],
        block=block,fetch_blob=service._cpu_source_blob)
    require(len(payloads) == 1, D.REFUSED_RECEIPT)
    doc = P.describe(E._payload(payloads[0])['model'],run_object=run,
                    block=block,term=1,fold_seq=1)
    require(doc is not None and doc['v'] == 5, D.REFUSED_POLICY)
    def _batch_source_blob(cid):
        return service._cpu_source_blob(cid)
    if hasattr(service.disk, 'dyn_read_blobs_batch'):
        def _read_batch(cids):
            try:
                return service.disk.dyn_read_blobs_batch(service.binding, cids)
            except DynError:
                return {cid: service._cpu_source_blob(cid) for cid in cids}
        _batch_source_blob.read_batch = _read_batch
    raw,_ = P.read(doc,_batch_source_blob,run_object=run,collect=True, retain_pages=False)
    from mesh.runtime.fleet_native_pages import state as read_state
    actual = pin(read_state(raw,run,block),run,raw_head)
    del raw
    require(actual.block == expected.block and actual.components == expected.components, D.REFUSED_DIGEST,
            'native step-zero E differs from the independently signed original owner checkpoint')
    return prepare_checkpoint(actual, expected, head['consumed_vector_cid'])


def prepare_checkpoint(actual, expected, consumed_vector_cid):
    vector = next(v for l,e,v in expected._rows(expected.component('consumed_sequences')) if l is None)
    require(vector == cbor.encode([]), D.REFUSED_STATE,'initial owner checkpoint has consumed work')
    lineage = next(v for l,e,v in expected._rows(expected.component('publication_lineage')) if l is None)
    return prepare_observed_state(actual, expected, vector, lineage, consumed_vector_cid)


def prepare_observed_state(actual, expected, vector, lineage, consumed_vector_cid):
    from mesh.runtime.fleet_formats.consumer import ReceiverSchema, prepare_install, _tensor_layouts
    block = expected.block
    read_slot = A.block_slot_reader(expected)
    slots = {slot:A.layout_of(read_slot(*slot)) for slot in
             {(l,e) for b,l,e in expected.geometry.slots if b == block}}
    router = next(V.unpack(v) for l,e,v in expected._rows(expected.component('router_balancing')) if l is None)
    router = A.layout_of(router)
    specs = {}
    for slot,layout in list(slots.items())+[((None,None,'router_balancing'),router)]:
        for path,layout in _tensor_layouts(layout,slot):
            specs[path] = V.TensorSpec('/'.join(map(str,path[2:])),layout.dtype,layout.shape,
                tuple('axis'+str(i) for i in range(len(layout.shape))))
    receiver = ReceiverSchema(expected.geometry,block,slots,router,specs,specs)
    return prepare_install(actual,receiver=receiver,expected_digest=expected.state_digest,
        expected_lineage=lineage,consumed_vector_cid=consumed_vector_cid,
        expected_bookkeeping_vector=vector)


def _member(service, reads, own):
    from mesh.control import members as M
    source = reads.decoded('src/member/'+own['holder_pid'],M.SOURCE_MEMBER)
    require(source is not None, D.REFUSED_AUTH)
    member = M.PARTICIPANT_RECORD.decode(checked(service._cpu_source_blob,
                                                ids.CID_PREFIX+source['source_digest']))
    require((member['participant_id'],member['incarnation'],member['status']) ==
            (own['holder_pid'],own['holder_inc'],'live') and
            ids.participant_id(member['node_pubkey']) == own['holder_pid'], D.REFUSED_AUTH)
    return member
