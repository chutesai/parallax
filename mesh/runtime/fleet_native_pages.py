"""Hierarchical exact native state pages under the original E/I authorization.

Only the signed RunObject opts in. This representation retains the existing
twelve-component BlockInstallState and exact rank/state digest preimages. It
does not replace a receipt, current-cut/fence check, or physical readback.
"""
from functools import lru_cache
from io import BytesIO
import hashlib
import time

from mesh.control import schema as S
from mesh.control.native_state_policy import validate, PAGE_BYTES, GROUP_PAGES
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D

PROGRESS_LOG_INTERVAL_S = 15.0


def policy(run):
    return validate(run.get('state_paging'),run)


def check(deadline,cancel):
    require(not (cancel and cancel.is_set()),D.RETRY_UNAVAILABLE,'native state read cancelled')
    require(deadline is None or time.monotonic() < deadline,D.REFUSED_DEADLINE)


def _geometry(layers, experts, blocks):
    from mesh.runtime.owner_assignment import BlockGeometry
    return BlockGeometry(tuple((n % blocks, l, e) for n, (l, e) in enumerate(
        (l, e) for l in range(layers) for e in range(experts))), 1, 2)


@lru_cache(maxsize=1)
def _main_geometry():
    return _geometry(22, 96, 128)


def block_geometry(run):
    g = run['geometry']
    dims = (g['layers'], g['experts'], g['B'])
    if all(type(n) is int for n in dims) and dims == (22, 96, 128):
        return _main_geometry()
    return _geometry(*dims)


def _cbor_uint_header(major: int, n: int) -> bytes:
    if n < 24:
        return bytes([(major << 5) | n])
    if n < 0x100:
        return bytes([(major << 5) | 24, n])
    if n < 0x10000:
        return bytes([(major << 5) | 25]) + n.to_bytes(2, 'big')
    if n < 0x100000000:
        return bytes([(major << 5) | 26]) + n.to_bytes(4, 'big')
    return bytes([(major << 5) | 27]) + n.to_bytes(8, 'big')


def _matches_canonical_state_bytes(raw: bytes, block: int, components: tuple[bytes, ...]) -> bool:
    """Verify exact equality with cbor.encode({'block': block, 'components': list(components)}) without copying."""
    buf = raw if type(raw) is bytes else bytes(raw)
    n = len(buf)
    prefix = (
        b'\xa2'
        + cbor.encode('block') + cbor.encode(block)
        + cbor.encode('components') + _cbor_uint_header(4, len(components))
    )
    pos = len(prefix)
    if n < pos or not buf.startswith(prefix, 0):
        return False
    for comp in components:
        hdr = _cbor_uint_header(2, len(comp))
        end = pos + len(hdr)
        if end + len(comp) > n or not buf.startswith(hdr, pos):
            return False
        pos = end
        if not buf.startswith(comp, pos):
            return False
        pos += len(comp)
    return pos == n


def state(raw,run,block):
    from mesh.runtime.promotion_adoption import BlockInstallState
    p = policy(run)
    require(type(raw) is bytes and 0 < len(raw) <= p['max_state_bytes'],D.REFUSED_LIMIT)
    row = cbor.decode(raw,max_size=p['max_state_bytes'])
    require(type(row) is dict and set(row) == {'block','components'} and row['block'] == block and
        type(row['components']) is list,D.REFUSED_BINDING)
    comps = tuple(row['components'])
    del row
    value = BlockInstallState(block_geometry(run), block, comps)
    # All components remain real, explicitly supplied component records.
    # Slot geometry and FP32 master coverage use the existing validator.
    require(len(value.components) == 12 and all(value.components)
        and _matches_canonical_state_bytes(raw, value.block, value.components),D.REFUSED_DIGEST)
    return value


def _validated_state(raw, run, block, verified_state):
    if verified_state is None:
        return state(raw, run, block)
    from mesh.runtime.promotion_adoption import BlockInstallState
    p = policy(run)
    require(type(raw) is bytes and 0 < len(raw) <= p['max_state_bytes'], D.REFUSED_LIMIT)
    require(
        type(verified_state) is BlockInstallState
        and verified_state.block == block
        and verified_state.geometry == block_geometry(run)
        and len(verified_state.components) == 12
        and all(verified_state.components)
        and _matches_canonical_state_bytes(raw, verified_state.block, verified_state.components),
        D.REFUSED_DIGEST,
    )
    return verified_state


def _prepare_workers() -> int:
    import os
    return min(8, max(2, os.cpu_count() or 4))


class _StateByteStream:
    """Zero-copy virtual view over canonical cbor.encode({'block': block, 'components': list(components)})."""
    __slots__ = ('segments', 'offsets', 'total_len')

    def __init__(self, value):
        prefix = (
            b'\xa2'
            + cbor.encode('block') + cbor.encode(value.block)
            + cbor.encode('components') + _cbor_uint_header(4, len(value.components))
        )
        segments = [prefix]
        for comp in value.components:
            segments.append(_cbor_uint_header(2, len(comp)))
            segments.append(comp)
        offsets = []
        pos = 0
        for seg in segments:
            offsets.append(pos)
            pos += len(seg)
        self.segments = tuple(segments)
        self.offsets = tuple(offsets)
        self.total_len = pos

    def sha256(self) -> bytes:
        h = hashlib.sha256()
        for seg in self.segments:
            h.update(seg)
        return h.digest()

    def slice(self, start: int, end: int) -> bytes:
        from bisect import bisect_right
        end = min(end, self.total_len)
        if start >= end:
            return b''
        idx = bisect_right(self.offsets, start) - 1
        seg = self.segments[idx]
        rel = start - self.offsets[idx]
        need = end - start
        if rel + need <= len(seg):
            return seg[rel:rel + need]
        parts = []
        pos = start
        while pos < end:
            seg = self.segments[idx]
            rel = pos - self.offsets[idx]
            take = min(end - pos, len(seg) - rel)
            parts.append(seg[rel:rel + take])
            pos += take
            idx += 1
        return b''.join(parts)


def _validated_state_object(value, run, block):
    from mesh.runtime.promotion_adoption import BlockInstallState
    p = policy(run)
    require(
        type(value) is BlockInstallState
        and value.block == block
        and value.geometry == block_geometry(run)
        and len(value.components) == 12
        and all(value.components),
        D.REFUSED_DIGEST,
    )
    stream = _StateByteStream(value)
    require(0 < stream.total_len <= p['max_state_bytes'], D.REFUSED_LIMIT)
    return value, stream, p


def prepare_from_state(value, *, run_object, block, term, fold_seq):
    """Build v5 paged-block-state descriptor and pages directly from BlockInstallState without a full-block to_bytes copy."""
    from concurrent.futures import ThreadPoolExecutor
    value, stream, p = _validated_state_object(value, run_object, block)
    state_digest = stream.sha256()
    base = dict(v=5, **S.binding_of(run_object), block=block, term=term, fold_seq=fold_seq,
                state_cid=ids.CID_PREFIX + state_digest)
    pages, groups, data_cids = {}, [], []
    starts = list(range(0, stream.total_len, PAGE_BYTES))
    if len(starts) >= 4:
        def _encode_data_page(pair):
            index, start = pair
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='data', index=index, data=stream.slice(start, start + PAGE_BYTES))
            )
            return ids.cid(encoded), encoded
        with ThreadPoolExecutor(max_workers=_prepare_workers(), thread_name_prefix='page-prep') as pool:
            rank_fut = pool.submit(value.rank_digests)
            comp_futs = [pool.submit(ids.sha256, component) for component in value.components]
            for cid, encoded in pool.map(_encode_data_page, enumerate(starts), chunksize=4):
                pages[cid] = encoded
                data_cids.append(cid)
            component_digests = [f.result() for f in comp_futs]
            rank_digests = list(rank_fut.result())
    else:
        for index, start in enumerate(starts):
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='data', index=index, data=stream.slice(start, start + PAGE_BYTES))
            )
            cid = ids.cid(encoded)
            pages[cid] = encoded
            data_cids.append(cid)
        component_digests = [ids.sha256(component) for component in value.components]
        rank_digests = list(value.rank_digests())
    for index, start in enumerate(range(0, len(data_cids), GROUP_PAGES)):
        encoded = S.BLOCK_STATE_PAGE_V5.encode(
            dict(base, kind='index', index=index, data_cids=data_cids[start:start + GROUP_PAGES])
        )
        cid = ids.cid(encoded)
        pages[cid] = encoded
        groups.append(cid)
    require(len(pages) <= p['max_pages'], D.REFUSED_LIMIT)
    doc = dict(
        base, kind='paged-block-state', state_digest=state_digest, byte_length=stream.total_len,
        policy_cid=ids.cid(cbor.encode(p)), page_cids=groups,
        component_digests=component_digests, rank_digests=rank_digests,
    )
    descriptor(doc, run_object, block=block, term=term, fold_seq=fold_seq)
    return S.BLOCK_STATE_PAGES_V5.encode(doc), pages


def prepare_descriptor_from_state(value, *, run_object, block, term, fold_seq, return_inventory=False):
    """Compute exact v5 descriptor directly from BlockInstallState with zero full-block copies."""
    from concurrent.futures import ThreadPoolExecutor
    value, stream, p = _validated_state_object(value, run_object, block)
    state_digest = stream.sha256()
    base = dict(v=5, **S.binding_of(run_object), block=block, term=term, fold_seq=fold_seq,
                state_cid=ids.CID_PREFIX + state_digest)
    groups = []
    page_sizes = {}
    starts = list(range(0, stream.total_len, PAGE_BYTES))
    if len(starts) >= 4:
        def _cid_data_page(pair):
            index, start = pair
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='data', index=index, data=stream.slice(start, start + PAGE_BYTES))
            )
            return ids.cid(encoded), len(encoded)
        with ThreadPoolExecutor(max_workers=_prepare_workers(), thread_name_prefix='desc-prep') as pool:
            rank_fut = pool.submit(value.rank_digests)
            comp_futs = [pool.submit(ids.sha256, component) for component in value.components]
            data_meta = list(pool.map(_cid_data_page, enumerate(starts), chunksize=4))
            component_digests = [f.result() for f in comp_futs]
            rank_digests = list(rank_fut.result())
        data_cids = [c for c, _ in data_meta]
        page_sizes.update(data_meta)
    else:
        data_cids = []
        with ids.digesting_scope():
            for index, start in enumerate(starts):
                encoded = S.BLOCK_STATE_PAGE_V5.encode(
                    dict(base, kind='data', index=index, data=stream.slice(start, start + PAGE_BYTES))
                )
                c = ids.cid(encoded)
                data_cids.append(c)
                page_sizes[c] = len(encoded)
        component_digests = [ids.sha256(c) for c in value.components]
        rank_digests = list(value.rank_digests())
    with ids.digesting_scope():
        for index, start in enumerate(range(0, len(data_cids), GROUP_PAGES)):
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='index', index=index, data_cids=data_cids[start:start + GROUP_PAGES])
            )
            c = ids.cid(encoded)
            groups.append(c)
            page_sizes[c] = len(encoded)
    require(len(data_cids) + len(groups) <= p['max_pages'], D.REFUSED_LIMIT)
    doc = dict(
        base, kind='paged-block-state', policy_cid=ids.cid(cbor.encode(p)),
        byte_length=stream.total_len, state_digest=state_digest, page_cids=groups,
        component_digests=component_digests, rank_digests=rank_digests,
    )
    descriptor(doc, run_object, block=block, term=term, fold_seq=fold_seq)
    model = S.BLOCK_STATE_PAGES_V5.encode(doc)
    if return_inventory:
        return model, [*data_cids, *groups], page_sizes
    return model


def stage_state_pages(fleet, value, *, block, term, fold_seq, budget, return_inventory=False, run_object=None):
    """Compute exact v5 descriptor and stage only missing pages directly from BlockInstallState.

    Avoids both state.to_bytes() (+1x block) and retaining all data pages in RAM (+1x block).
    When return_inventory=True, returns (model, all_cids, page_sizes_by_cid) for zero-copy upload planning.
    """
    from concurrent.futures import ThreadPoolExecutor
    from mesh.node_supervisor.rank_bridge import RankClient
    run = fleet.run if run_object is None else run_object
    value, stream, p = _validated_state_object(value, run, block)
    budget.check()
    state_digest = stream.sha256()
    base = dict(v=5, **S.binding_of(run), block=block, term=term, fold_seq=fold_seq,
                state_cid=ids.CID_PREFIX + state_digest)
    starts = list(range(0, stream.total_len, PAGE_BYTES))
    if len(starts) >= 4:
        def _cid_data_page(pair):
            index, start = pair
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='data', index=index, data=stream.slice(start, start + PAGE_BYTES))
            )
            return ids.cid(encoded), len(encoded)
        with ThreadPoolExecutor(max_workers=_prepare_workers(), thread_name_prefix='stage-prep') as pool:
            rank_fut = pool.submit(value.rank_digests)
            comp_futs = [pool.submit(ids.sha256, component) for component in value.components]
            data_meta = list(pool.map(_cid_data_page, enumerate(starts), chunksize=4))
            component_digests = [f.result() for f in comp_futs]
            rank_digests = list(rank_fut.result())
        data_cids = [c for c, _ in data_meta]
        page_sizes = {c: sz for c, sz in data_meta}
    else:
        data_cids = []
        page_sizes = {}
        for index, start in enumerate(starts):
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='data', index=index, data=stream.slice(start, start + PAGE_BYTES))
            )
            cid = ids.cid(encoded)
            data_cids.append(cid)
            page_sizes[cid] = len(encoded)
        component_digests = [ids.sha256(c) for c in value.components]
        rank_digests = list(value.rank_digests())
    data_cid_to_index = {cid: idx for idx, cid in enumerate(data_cids)}
    index_pages = {}
    groups = []
    for index, start in enumerate(range(0, len(data_cids), GROUP_PAGES)):
        encoded = S.BLOCK_STATE_PAGE_V5.encode(
            dict(base, kind='index', index=index, data_cids=data_cids[start:start + GROUP_PAGES])
        )
        cid = ids.cid(encoded)
        index_pages[cid] = encoded
        page_sizes[cid] = len(encoded)
        groups.append(cid)
    total_pages = len(data_cids) + len(groups)
    require(total_pages <= p['max_pages'], D.REFUSED_LIMIT)
    doc = dict(
        base, kind='paged-block-state', policy_cid=ids.cid(cbor.encode(p)),
        byte_length=stream.total_len, state_digest=state_digest, page_cids=groups,
        component_digests=component_digests, rank_digests=rank_digests,
    )
    descriptor(doc, run, block=block, term=term, fold_seq=fold_seq)
    model = S.BLOCK_STATE_PAGES_V5.encode(doc)
    budget.check()

    def _page_bytes(cid):
        if cid in index_pages:
            raw = index_pages[cid]
            require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
            return raw
        idx = data_cid_to_index.get(cid)
        require(idx is not None, D.REFUSED_BINDING)
        start = idx * PAGE_BYTES
        raw = S.BLOCK_STATE_PAGE_V5.encode(
            dict(base, kind='data', index=idx, data=stream.slice(start, start + PAGE_BYTES))
        )
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw

    request = fleet.client.request
    is_rank_client = (
        isinstance(fleet.client, RankClient)
        or type(fleet.client).__name__ == 'RankClient'
    )
    last_log = time.monotonic()
    staged = 0
    if is_rank_client:
        max_batch_bytes = S.BULK_BYTES + (16 << 10)
        pending_cids, pending_raws, pending_bytes = [], [], 0

        def _flush_batches(batches):
            nonlocal staged, last_log
            if not batches:
                return
            def _send(item):
                b_cids, b_raws = item
                budget.check()
                if len(b_raws) == 1:
                    require(request('StatePageStage', dict(raw=b_raws[0]), deadline=budget.deadline)
                            == dict(cid=b_cids[0]), D.REFUSED_DIGEST)
                else:
                    require(request('StatePageStage', dict(raws=b_raws), deadline=budget.deadline)
                            == dict(cids=b_cids), D.REFUSED_DIGEST)
                return len(b_cids)
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='stage-stream') as pool:
                for count in pool.map(_send, batches):
                    staged += count
                    now = time.monotonic()
                    if (now - last_log) >= 15.0:
                        last_log = now
                        print(f"NATIVE_STAGE_FOLD_PAGES phase=stage done={staged}/{total_pages}", flush=True)

        data_batches = []
        for cid in missing_opening_pages(model, index_pages, run_object=run, request=request, deadline=budget.deadline):
            budget.check()
            if cid in index_pages:
                require(request('StatePageStage', dict(raw=_page_bytes(cid)), deadline=budget.deadline)
                        == dict(cid=cid), D.REFUSED_DIGEST)
                staged += 1
                continue
            raw = _page_bytes(cid)
            if pending_raws and (pending_bytes + len(raw) > max_batch_bytes or len(pending_raws) >= 16):
                data_batches.append((pending_cids, pending_raws))
                pending_cids, pending_raws, pending_bytes = [], [], 0
                if len(data_batches) >= 4:
                    _flush_batches(data_batches)
                    data_batches.clear()
            pending_cids.append(cid)
            pending_raws.append(raw)
            pending_bytes += len(raw)
        if pending_raws:
            data_batches.append((pending_cids, pending_raws))
        _flush_batches(data_batches)
        budget.check()
        if return_inventory:
            return model, [*data_cids, *groups], page_sizes
        return model

    for cid in missing_opening_pages(model, index_pages, run_object=run, request=request, deadline=budget.deadline):
        budget.check()
        require(request('StatePageStage', dict(raw=_page_bytes(cid)), deadline=budget.deadline) == dict(cid=cid),
                D.REFUSED_DIGEST)
        staged += 1
        now = time.monotonic()
        if (now - last_log) >= 15.0:
            last_log = now
            print(f"NATIVE_STAGE_FOLD_PAGES phase=stage done={staged}/{total_pages}", flush=True)
    budget.check()
    if return_inventory:
        return model, [*data_cids, *groups], page_sizes
    return model


def descriptor(value,run,*,block=None,term=None,fold_seq=None):
    p = policy(run)
    S.BLOCK_STATE_PAGES_V5.validate(value)
    require(S.binding_of(value) == S.binding_of(run) and value['block'] < run['geometry']['B'] and
        value['policy_cid'] == ids.cid(cbor.encode(p)) and value['byte_length'] <= p['max_state_bytes'],
        D.REFUSED_POLICY)
    if block is not None:
        require(value['block'] == block and value['term'] <= term and value['fold_seq'] <= fold_seq,D.REFUSED_BINDING)
    return value


def prepare(raw,*,run_object,block,term,fold_seq,verified_state=None):
    from concurrent.futures import ThreadPoolExecutor
    value = _validated_state(raw, run_object, block, verified_state)
    p = policy(run_object)
    state_digest = ids.sha256(raw)
    base = dict(v=5,**S.binding_of(run_object),block=block,term=term,fold_seq=fold_seq,
                state_cid=ids.CID_PREFIX + state_digest)
    pages,groups,data_cids = {},[],[]
    starts = list(range(0, len(raw), PAGE_BYTES))
    if len(starts) >= 4:
        def _encode_data_page(pair):
            index, start = pair
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='data', index=index, data=raw[start:start + PAGE_BYTES])
            )
            return ids.cid(encoded), encoded
        with ThreadPoolExecutor(max_workers=_prepare_workers(), thread_name_prefix='page-prep') as pool:
            rank_fut = pool.submit(value.rank_digests)
            comp_futs = [pool.submit(ids.sha256, component) for component in value.components]
            for cid, encoded in pool.map(_encode_data_page, enumerate(starts), chunksize=4):
                pages[cid] = encoded
                data_cids.append(cid)
            component_digests = [f.result() for f in comp_futs]
            rank_digests = list(rank_fut.result())
    else:
        for index, start in enumerate(starts):
            encoded = S.BLOCK_STATE_PAGE_V5.encode(dict(base,kind='data',index=index,data=raw[start:start+PAGE_BYTES]))
            cid = ids.cid(encoded)
            pages[cid] = encoded
            data_cids.append(cid)
        component_digests = [ids.sha256(component) for component in value.components]
        rank_digests = list(value.rank_digests())
    for index,start in enumerate(range(0,len(data_cids),GROUP_PAGES)):
        encoded = S.BLOCK_STATE_PAGE_V5.encode(dict(base,kind='index',index=index,
            data_cids=data_cids[start:start+GROUP_PAGES]))
        cid = ids.cid(encoded)
        pages[cid] = encoded
        groups.append(cid)
    require(len(pages) <= p['max_pages'],D.REFUSED_LIMIT)
    doc = dict(base,kind='paged-block-state',state_digest=state_digest,byte_length=len(raw),
        policy_cid=ids.cid(cbor.encode(p)),page_cids=groups,
        component_digests=component_digests,
        rank_digests=rank_digests)
    descriptor(doc,run_object,block=block,term=term,fold_seq=fold_seq)
    return S.BLOCK_STATE_PAGES_V5.encode(doc),pages


def prepare_descriptor_only(raw, *, run_object, block, term, fold_seq, verified_state=None):
    """Compute the exact v5 paged-block-state descriptor without retaining all data pages in RAM."""
    from concurrent.futures import ThreadPoolExecutor
    value = _validated_state(raw, run_object, block, verified_state)
    p = policy(run_object)
    state_digest = ids.sha256(raw)
    base = dict(v=5, **S.binding_of(run_object), block=block, term=term, fold_seq=fold_seq,
                state_cid=ids.CID_PREFIX + state_digest)
    groups, data_cids = [], []
    starts = list(range(0, len(raw), PAGE_BYTES))
    if len(starts) >= 4:
        def _cid_data_page(pair):
            index, start = pair
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='data', index=index, data=raw[start:start + PAGE_BYTES])
            )
            return ids.cid(encoded)
        with ThreadPoolExecutor(max_workers=_prepare_workers(), thread_name_prefix='desc-prep') as pool:
            rank_fut = pool.submit(value.rank_digests)
            comp_futs = [pool.submit(ids.sha256, component) for component in value.components]
            data_cids = list(pool.map(_cid_data_page, enumerate(starts), chunksize=4))
            component_digests = [f.result() for f in comp_futs]
            rank_digests = list(rank_fut.result())
    else:
        with ids.digesting_scope():
            for index, start in enumerate(starts):
                encoded = S.BLOCK_STATE_PAGE_V5.encode(
                    dict(base, kind='data', index=index, data=raw[start:start + PAGE_BYTES])
                )
                data_cids.append(ids.cid(encoded))
        component_digests = [ids.sha256(c) for c in value.components]
        rank_digests = list(value.rank_digests())
    with ids.digesting_scope():
        for index, start in enumerate(range(0, len(data_cids), GROUP_PAGES)):
            encoded = S.BLOCK_STATE_PAGE_V5.encode(
                dict(base, kind='index', index=index, data_cids=data_cids[start:start + GROUP_PAGES])
            )
            groups.append(ids.cid(encoded))
    doc = dict(
        base,
        kind='paged-block-state',
        policy_cid=ids.cid(cbor.encode(p)),
        byte_length=len(raw),
        state_digest=state_digest,
        page_cids=groups,
        component_digests=component_digests,
        rank_digests=rank_digests,
    )
    descriptor(doc, run_object, block=block, term=term, fold_seq=fold_seq)
    return S.BLOCK_STATE_PAGES_V5.encode(doc)


def read(doc,fetch,*,run_object,deadline=None,cancel=None,collect=False,retain_pages=True,expected=None):
    raw, _, pages = _read(doc,fetch,run_object=run_object,deadline=deadline,cancel=cancel,
                          retain_pages=retain_pages, expected_raw=expected, keep_raw=collect)
    return raw if collect else None, pages


def read_verified_state(doc, fetch, *, run_object, deadline=None, cancel=None):
    """Install/fold callers consume the state already checked against all twelve descriptors."""
    _, actual, _ = _read(doc,fetch,run_object=run_object,deadline=deadline,cancel=cancel,retain_pages=False,keep_raw=False)
    return actual


def missing_opening_pages(model, pages, *, run_object, request, deadline):
    """Inventory one native index at a time, including descendants of an absent index."""
    doc = S.BLOCK_STATE_PAGES_V5.decode(model)
    descriptor(doc, run_object)
    def inventory(index_cid):
        result = request('StatePageInventory', dict(model=model, cids=[index_cid]), deadline=deadline)
        require(type(result) is dict and set(result) == {'missing'} and type(result['missing']) is list,
                D.REFUSED_BINDING)
        return result['missing']

    for index_cid in doc['page_cids']:
        group = S.BLOCK_STATE_PAGE_V5.decode(pages[index_cid])
        children = group['data_cids']
        missing = inventory(index_cid)
        if missing == [index_cid]:
            # Both callers stage and acknowledge the index before resuming.
            # The supervisor can now measure any children retained on disk.
            yield index_cid
            missing = inventory(index_cid)
        require(all(ids.is_cid(cid) for cid in missing) and len(missing) == len(set(missing))
                and set(missing) <= set(children), D.REFUSED_BINDING)
        yield from missing


def stage_fold_pages(fleet, model, pages, budget):
    """Stage an original native fold tree under one rank allocation, including interrupted transfers."""
    # A warm supervisor still owes the sender an exact comparison against its
    # own original bytes. Check them even if the MAC inventory finds its copy.
    from concurrent.futures import ThreadPoolExecutor
    from mesh.node_supervisor.rank_bridge import RankClient
    total_pages = len(pages)
    last_log = time.monotonic()
    for idx, (cid, raw) in enumerate(pages.items(), 1):
        budget.check()
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        now = time.monotonic()
        if (now - last_log) >= 15.0:
            last_log = now
            print(f"NATIVE_STAGE_FOLD_PAGES phase=verify done={idx}/{total_pages}", flush=True)
    request = fleet.client.request
    is_rank_client = (
        isinstance(fleet.client, RankClient)
        or type(fleet.client).__name__ == 'RankClient'
    )
    if is_rank_client:
        max_batch_bytes = S.BULK_BYTES + (16 << 10)
        staged = 0
        pending_cids, pending_raws, pending_bytes = [], [], 0
        doc = S.BLOCK_STATE_PAGES_V5.decode(model)
        descriptor(doc, fleet.run)
        index_set = set(doc['page_cids'])

        def _flush_batches(batches):
            nonlocal staged, last_log
            if not batches:
                return
            def _send(item):
                b_cids, b_raws = item
                budget.check()
                if len(b_raws) == 1:
                    require(request('StatePageStage', dict(raw=b_raws[0]), deadline=budget.deadline)
                            == dict(cid=b_cids[0]), D.REFUSED_DIGEST)
                else:
                    require(request('StatePageStage', dict(raws=b_raws), deadline=budget.deadline)
                            == dict(cids=b_cids), D.REFUSED_DIGEST)
                return len(b_cids)
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='stage-fold') as pool:
                for count in pool.map(_send, batches):
                    staged += count
                    now = time.monotonic()
                    if total_pages >= 64 and (now - last_log) >= 30.0:
                        last_log = now
                        print(f"NATIVE_STAGE_FOLD_PAGES phase=stage done={staged}/{total_pages}", flush=True)

        data_batches = []
        for cid in missing_opening_pages(model, pages, run_object=fleet.run, request=request, deadline=budget.deadline):
            budget.check()
            if cid in index_set:
                # Index page must be staged synchronously before missing_opening_pages re-inventories it.
                require(request('StatePageStage', dict(raw=pages[cid]), deadline=budget.deadline)
                        == dict(cid=cid), D.REFUSED_DIGEST)
                staged += 1
                continue
            raw = pages[cid]
            if pending_raws and (pending_bytes + len(raw) > max_batch_bytes or len(pending_raws) >= 16):
                data_batches.append((pending_cids, pending_raws))
                pending_cids, pending_raws, pending_bytes = [], [], 0
                if len(data_batches) >= 4:
                    _flush_batches(data_batches)
                    data_batches.clear()
            pending_cids.append(cid)
            pending_raws.append(raw)
            pending_bytes += len(raw)
        if pending_raws:
            data_batches.append((pending_cids, pending_raws))
        _flush_batches(data_batches)
        budget.check()
        return

    staged = 0
    for cid in missing_opening_pages(model, pages, run_object=fleet.run, request=request, deadline=budget.deadline):
        budget.check()
        require(request('StatePageStage', dict(raw=pages[cid]), deadline=budget.deadline) == dict(cid=cid),
                D.REFUSED_DIGEST)
        staged += 1
        now = time.monotonic()
        if (now - last_log) >= 15.0:
            last_log = now
            print(f"NATIVE_STAGE_FOLD_PAGES phase=stage done={staged}/{total_pages}", flush=True)
    budget.check()


class _StreamingBlockStateDecoder:
    """Incrementally parse canonical cbor.encode({'block': block, 'components': [12 bstrs]}) from pages.

    Eliminates the full-block bytearray + bytes(buf) + cbor.decode(raw) 3x block RAM spike in _read().
    """

    def __init__(self, block: int):
        self._prefix = (
            b'\xa2'
            + cbor.encode('block') + cbor.encode(block)
            + cbor.encode('components') + _cbor_uint_header(4, 12)
        )
        self._buf = bytearray()
        self._stage = 'prefix'
        self._need = 0
        self._parts: list[bytes] = []
        self.components: list[bytes] = []

    def _try_read_bstr_len(self) -> int | None:
        n = len(self._buf)
        if n == 0:
            return None
        b0 = self._buf[0]
        require((b0 >> 5) == 2, D.REFUSED_DIGEST)
        ai = b0 & 0x1F
        if ai < 24:
            del self._buf[:1]
            return ai
        if ai == 24:
            if n < 2:
                return None
            val = self._buf[1]
            require(val >= 24, D.REFUSED_DIGEST)
            del self._buf[:2]
            return val
        if ai == 25:
            if n < 3:
                return None
            val = int.from_bytes(self._buf[1:3], 'big')
            require(val >= 256, D.REFUSED_DIGEST)
            del self._buf[:3]
            return val
        if ai == 26:
            if n < 5:
                return None
            val = int.from_bytes(self._buf[1:5], 'big')
            require(val >= 65536, D.REFUSED_DIGEST)
            del self._buf[:5]
            return val
        if ai == 27:
            if n < 9:
                return None
            val = int.from_bytes(self._buf[1:9], 'big')
            require(val >= (1 << 32), D.REFUSED_DIGEST)
            del self._buf[:9]
            return val
        raise DynError(D.REFUSED_DIGEST, 'invalid CBOR component length')

    def feed(self, chunk: bytes, expected_digests: list[bytes]) -> None:
        pos = 0
        n = len(chunk)
        while pos < n:
            if self._stage == 'prefix':
                need = len(self._prefix) - len(self._buf)
                take = min(need, n - pos)
                self._buf.extend(chunk[pos:pos + take])
                pos += take
                if len(self._buf) == len(self._prefix):
                    require(bytes(self._buf) == self._prefix, D.REFUSED_DIGEST)
                    self._buf.clear()
                    self._stage = 'comp_hdr'
            elif self._stage == 'comp_hdr':
                # Header is at most 9 bytes; pull just enough to decode it.
                need = 9 - len(self._buf)
                if need > 0:
                    take = min(need, n - pos)
                    self._buf.extend(chunk[pos:pos + take])
                    pos += take
                comp_len = self._try_read_bstr_len()
                if comp_len is None:
                    return
                require(comp_len > 0, D.REFUSED_DIGEST)
                self._need = comp_len
                self._parts = []
                self._stage = 'comp_body'
                # Drain any leftover bytes from _buf into the component body first.
                if self._buf:
                    take_b = min(self._need, len(self._buf))
                    self._parts.append(bytes(self._buf[:take_b]))
                    del self._buf[:take_b]
                    self._need -= take_b
                    if self._need == 0:
                        self._finish_component(expected_digests)
            elif self._stage == 'comp_body':
                take = min(self._need, n - pos)
                self._parts.append(chunk if (pos == 0 and take == n) else chunk[pos:pos + take])
                pos += take
                self._need -= take
                if self._need == 0:
                    self._finish_component(expected_digests)
            else:
                raise DynError(D.REFUSED_DIGEST, 'trailing bytes after block state components')

    def _finish_component(self, expected_digests: list[bytes]) -> None:
        idx = len(self.components)
        comp = self._parts[0] if len(self._parts) == 1 else b''.join(self._parts)
        self._parts.clear()
        require(ids.sha256(comp) == expected_digests[idx], D.REFUSED_DIGEST)
        self.components.append(comp)
        if len(self.components) == 12:
            self._stage = 'done'
            require(not self._buf, D.REFUSED_DIGEST)
        else:
            self._stage = 'comp_hdr'
            # If _buf already holds the start of the next component header, parse it now.
            while self._stage == 'comp_hdr' and self._buf:
                comp_len = self._try_read_bstr_len()
                if comp_len is None:
                    break
                require(comp_len > 0, D.REFUSED_DIGEST)
                self._need = comp_len
                self._parts = []
                self._stage = 'comp_body'
                if self._buf:
                    take_b = min(self._need, len(self._buf))
                    self._parts.append(bytes(self._buf[:take_b]))
                    del self._buf[:take_b]
                    self._need -= take_b
                    if self._need == 0:
                        self._finish_component(expected_digests)
                        return

    def finish(self) -> tuple[bytes, ...]:
        require(self._stage == 'done' and len(self.components) == 12 and not self._buf, D.REFUSED_DIGEST)
        return tuple(self.components)


def _read(doc,fetch,*,run_object,deadline,cancel,retain_pages,expected_raw=None,keep_raw=True):
    descriptor(doc,run_object)
    p = policy(run_object)
    expected = (doc['byte_length']+PAGE_BYTES-1)//PAGE_BYTES
    if expected_raw is not None:
        require(type(expected_raw) is bytes and len(expected_raw) == doc['byte_length'], D.REFUSED_DIGEST)
    stream_decoder = _StreamingBlockStateDecoder(doc['block']) if (expected_raw is None and not keep_raw) else None
    buf = bytearray(doc['byte_length']) if (expected_raw is None and stream_decoder is None) else None
    originals, digest = {}, hashlib.sha256()
    page_count = 0
    identity = (*S.binding_of(run_object),'block','term','fold_seq','state_cid')
    read_batch = getattr(fetch, 'read_batch', None)
    t0 = time.monotonic()
    last_log = t0
    bytes_read = 0

    def _validate_page(cid, raw, kind, index):
        nonlocal page_count
        require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid,D.REFUSED_DIGEST)
        row = S.BLOCK_STATE_PAGE_V5.decode(raw)
        require(all(row[k] == doc[k] for k in identity) and row['kind'] == kind and row['index'] == index,
                D.REFUSED_BINDING)
        page_count += 1
        require(page_count <= p['max_pages'],D.REFUSED_LIMIT)
        if retain_pages:
            originals[cid] = raw
        return row

    def get(cid,kind,index):
        check(deadline,cancel)
        raw = fetch(cid)
        check(deadline,cancel)
        return _validate_page(cid, raw, kind, index)

    count = 0
    for group_index,cid in enumerate(doc['page_cids']):
        group = get(cid,'index',group_index)
        require(len(group['data_cids']) == min(GROUP_PAGES,expected-count),D.REFUSED_DIGEST)
        data_cids = group['data_cids']
        prefetched = None
        if callable(read_batch) and len(data_cids) > 1:
            check(deadline, cancel)
            prefetched = read_batch(data_cids)
            check(deadline, cancel)
        for cid in data_cids:
            if prefetched is not None:
                row = _validate_page(cid, prefetched.pop(cid), 'data', count)
            else:
                row = get(cid,'data',count)
            expected_len = min(PAGE_BYTES,doc['byte_length']-count*PAGE_BYTES)
            require(len(row['data']) == expected_len,D.REFUSED_DIGEST)
            digest.update(row['data'])
            off = count * PAGE_BYTES
            if stream_decoder is not None:
                stream_decoder.feed(row['data'], doc['component_digests'])
            elif buf is None:
                require(expected_raw.startswith(row['data'], off), D.REFUSED_DIGEST)
            else:
                buf[off:off + expected_len] = row['data']
            count += 1
            bytes_read += expected_len
            if expected > 1:
                now = time.monotonic()
                if (now - last_log) >= PROGRESS_LOG_INTERVAL_S:
                    dt = max(1e-3, now - t0)
                    mib = bytes_read / (1024 * 1024)
                    print(
                        f"NATIVE_STATE_PAGE_READ block={doc['block']} pages={count}/{expected} "
                        f"mib={mib:.2f} elapsed_s={dt:.1f} rate_mib_s={mib / dt:.2f}",
                        flush=True,
                    )
                    last_log = now
    require(count == expected and digest.digest() == doc['state_digest'],D.REFUSED_DIGEST)
    # Full format/component/rank validation is mandatory before reporting a
    # successful read, even for receipt/export callers that do not collect it.
    check(deadline,cancel)
    descriptor(doc,run_object)
    if stream_decoder is not None:
        from mesh.runtime.promotion_adoption import BlockInstallState
        comps = stream_decoder.finish()
        actual = BlockInstallState(block_geometry(run_object), doc['block'], comps)
        require(list(actual.rank_digests()) == doc['rank_digests'], D.REFUSED_DIGEST)
        check(deadline, cancel)
        return None, actual, originals
    raw = expected_raw
    if buf is not None:
        raw = bytes(buf)
        del buf
    actual = state(raw,run_object,doc['block'])
    if not keep_raw:
        raw = None
    require([ids.sha256(c) for c in actual.components] == doc['component_digests'] and
        list(actual.rank_digests()) == doc['rank_digests'],D.REFUSED_DIGEST)
    check(deadline,cancel)
    return raw, actual, originals


def member(doc,fetch,cid,*,run_object):
    """One approved page edge; full state validation still belongs to read()."""
    descriptor(doc,run_object)
    identity = (*S.binding_of(run_object),'block','term','fold_seq','state_cid')
    count = 0
    expected = (doc['byte_length']+PAGE_BYTES-1)//PAGE_BYTES
    for index,group_cid in enumerate(doc['page_cids']):
        raw = fetch(group_cid)
        require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == group_cid,D.REFUSED_DIGEST)
        group = S.BLOCK_STATE_PAGE_V5.decode(raw)
        require(all(group[k] == doc[k] for k in identity) and group['kind'] == 'index' and
            group['index'] == index and len(group['data_cids']) == min(GROUP_PAGES,expected-count),D.REFUSED_BINDING)
        if cid == group_cid:return raw
        if cid in group['data_cids']:
            number = count+group['data_cids'].index(cid)
            raw = fetch(cid)
            require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid,D.REFUSED_DIGEST)
            page = S.BLOCK_STATE_PAGE_V5.decode(raw)
            require(all(page[k] == doc[k] for k in identity) and page['kind'] == 'data' and
                page['index'] == number and len(page['data']) == min(PAGE_BYTES,doc['byte_length']-number*PAGE_BYTES),
                D.REFUSED_BINDING)
            return raw
        count += len(group['data_cids'])
    return None


def committed_member(accepted,deps,fetch,cid,*,cache=None,cache_lock=None,cache_key=None):
    """Traverse only actual head rows and frames in the accepted closure."""
    import struct
    from mesh.runtime.backbone.dyn_handlers import publication as E
    run = accepted.run_object
    policy(run)
    if cache is not None and cache_key is not None:
        if cache_lock is not None:
            with cache_lock:
                index = cache.get(cache_key)
        else:
            index = cache.get(cache_key)
        if index is None:
            index = _build_committed_member_index(accepted, deps, fetch)
            if cache_lock is not None:
                with cache_lock:
                    if len(cache) >= 4:
                        cache.clear()
                    cache[cache_key] = index
            else:
                if len(cache) >= 4:
                    cache.clear()
                cache[cache_key] = index
        entry = index.get(cid)
        if entry is None:
            return None
        doc, kind, number, expected_len = entry
        identity = (*S.binding_of(run), 'block', 'term', 'fold_seq', 'state_cid')
        raw = fetch(cid)
        require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        page = S.BLOCK_STATE_PAGE_V5.decode(raw)
        require(all(page[k] == doc[k] for k in identity) and page['kind'] == kind and page['index'] == number,
                D.REFUSED_BINDING)
        if kind == 'data':
            require(len(page['data']) == expected_len, D.REFUSED_BINDING)
        return raw
    declared = {(e['cid'],e['record']) for e in deps}
    bundle = S.HEAD_BUNDLE.decode(fetch(accepted.head['head_bundle_cid']))
    rows = cbor.decode(fetch(bundle['snapshot_cid']))
    S.snapshot_bytes(rows)
    for row in rows:
        if row['domain'] == 'ownership' and row['k'].startswith('own/'):
            from mesh.runtime.owner_assignment import OWN_ROW
            from mesh.wire import envelope
            own = OWN_ROW.decode(row['row'])
            manifest_cid = own.get('retained_manifest_cid')
            if manifest_cid is not None:
                require((manifest_cid,'handoff-manifest') in declared,D.REFUSED_RECEIPT)
                raw = fetch(manifest_cid)
                require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == manifest_cid,
                        D.REFUSED_DIGEST)
                body = S.ownership_schema('handoff-manifest',run).decode(envelope.open_envelope(raw)['body'])
                require(body['v'] == 3 and S.binding_of(body) == S.binding_of(run) and
                    body['block'] == own['block'],D.REFUSED_BINDING)
                doc = S.BLOCK_STATE_PAGES_V5.decode(body['state_model'])
                require({(k,'block-state-page') for k in doc['page_cids']} <= declared,D.REFUSED_RECEIPT)
                result = member(doc,fetch,cid,run_object=run)
                if result is not None:return result
        from mesh.runtime.native_trained_history import retained_parent
        if row['domain'] != 'ownership':
            continue
        current = row['k'].startswith('head/')
        if not current and not retained_parent(row, run, rows):
            continue
        head = E.HEAD.decode(row['row'])
        if current:
            require(row['k'] == 'head/'+str(head['block']),D.REFUSED_BINDING)
        for frame_cid in head['frame_cids']:
            require((frame_cid,'evl-frame') in declared,D.REFUSED_RECEIPT)
            raw = fetch(frame_cid)
            require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == frame_cid and len(raw) >= 4,
                    D.REFUSED_DIGEST)
            size = struct.unpack('>I',raw[:4])[0]
            require(0 < size < len(raw)-4,D.REFUSED_BINDING)
            from mesh.runtime.fleet_state_pages import describe
            doc = describe(E._payload(raw[4+size:])['model'],run_object=run,
                block=head['block'],term=head['term'],fold_seq=head['fold_seq'])
            if doc is None:continue
            require(doc['v'] == 5 and {(k,'block-state-page') for k in doc['page_cids']} <= declared,
                    D.REFUSED_RECEIPT)
            result = member(doc,fetch,cid,run_object=run)
            if result is not None:return result
    return None


def _build_committed_member_index(accepted, deps, fetch):
    """Build a verified cid -> (doc, kind, number, expected_len) map for one accepted head."""
    import struct
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.fleet_state_pages import describe
    from mesh.runtime.native_trained_history import retained_parent
    from mesh.runtime.owner_assignment import OWN_ROW
    from mesh.wire import envelope
    run = accepted.run_object
    identity = (*S.binding_of(run), 'block', 'term', 'fold_seq', 'state_cid')
    declared = {(e['cid'], e['record']) for e in deps}
    bundle = S.HEAD_BUNDLE.decode(fetch(accepted.head['head_bundle_cid']))
    rows = cbor.decode(fetch(bundle['snapshot_cid']))
    S.snapshot_bytes(rows)
    docs = []
    for row in rows:
        if row['domain'] == 'ownership' and row['k'].startswith('own/'):
            own = OWN_ROW.decode(row['row'])
            manifest_cid = own.get('retained_manifest_cid')
            if manifest_cid is not None:
                require((manifest_cid, 'handoff-manifest') in declared, D.REFUSED_RECEIPT)
                raw = fetch(manifest_cid)
                require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == manifest_cid,
                        D.REFUSED_DIGEST)
                body = S.ownership_schema('handoff-manifest', run).decode(envelope.open_envelope(raw)['body'])
                require(body['v'] == 3 and S.binding_of(body) == S.binding_of(run) and
                        body['block'] == own['block'], D.REFUSED_BINDING)
                doc = S.BLOCK_STATE_PAGES_V5.decode(body['state_model'])
                require({(k, 'block-state-page') for k in doc['page_cids']} <= declared, D.REFUSED_RECEIPT)
                docs.append(doc)
        if row['domain'] != 'ownership':
            continue
        current = row['k'].startswith('head/')
        if not current and not retained_parent(row, run, rows):
            continue
        head = E.HEAD.decode(row['row'])
        if current:
            require(row['k'] == 'head/' + str(head['block']), D.REFUSED_BINDING)
        for frame_cid in head['frame_cids']:
            require((frame_cid, 'evl-frame') in declared, D.REFUSED_RECEIPT)
            raw = fetch(frame_cid)
            require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == frame_cid and len(raw) >= 4,
                    D.REFUSED_DIGEST)
            size = struct.unpack('>I', raw[:4])[0]
            require(0 < size < len(raw) - 4, D.REFUSED_BINDING)
            doc = describe(E._payload(raw[4 + size:])['model'], run_object=run,
                           block=head['block'], term=head['term'], fold_seq=head['fold_seq'])
            if doc is None:
                continue
            require(doc['v'] == 5 and {(k, 'block-state-page') for k in doc['page_cids']} <= declared,
                    D.REFUSED_RECEIPT)
            docs.append(doc)
    index = {}
    for doc in docs:
        descriptor(doc, run)
        count = 0
        expected = (doc['byte_length'] + PAGE_BYTES - 1) // PAGE_BYTES
        for group_idx, group_cid in enumerate(doc['page_cids']):
            raw = fetch(group_cid)
            require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == group_cid, D.REFUSED_DIGEST)
            group = S.BLOCK_STATE_PAGE_V5.decode(raw)
            require(all(group[k] == doc[k] for k in identity) and group['kind'] == 'index' and
                    group['index'] == group_idx and len(group['data_cids']) == min(GROUP_PAGES, expected - count),
                    D.REFUSED_BINDING)
            index.setdefault(group_cid, (doc, 'index', group_idx, 0))
            for offset, data_cid in enumerate(group['data_cids']):
                number = count + offset
                expected_len = min(PAGE_BYTES, doc['byte_length'] - number * PAGE_BYTES)
                index.setdefault(data_cid, (doc, 'data', number, expected_len))
            count += len(group['data_cids'])
    return index


OFF_GIL_STATE_THRESHOLD_BYTES = 64 * 1024 * 1024


def _run_off_gil_manifest(manifest, *, deadline=None, cancel=None):
    """Run heavy multi-GiB page verification in an isolated child process so the relay GIL stays unblocked."""
    import json
    import os
    import subprocess
    import sys
    import tempfile
    from mesh.wire.status import DynError

    check(deadline, cancel)
    fd, path = tempfile.mkstemp(prefix='native-pages-verify-', suffix='.cbor')
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(cbor.encode(manifest))
        proc = subprocess.Popen(
            [sys.executable, '-m', 'mesh.runtime.fleet_native_pages', path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
            env=os.environ.copy(),
        )
        try:
            while proc.poll() is None:
                if cancel is not None and cancel.is_set():
                    proc.kill()
                    proc.wait(timeout=5)
                    raise DynError(D.RETRY_UNAVAILABLE, 'native state read cancelled')
                if deadline is not None and time.monotonic() >= deadline:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise DynError(D.REFUSED_DEADLINE, 'native state verification deadline')
                time.sleep(0.05)
            out, err = proc.communicate(timeout=10)
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            raise
        if proc.returncode != 0:
            try:
                info = json.loads(out.decode('utf-8', errors='replace').strip().splitlines()[-1])
                raise DynError(D(int(info['status'])), str(info.get('detail', 'off-gil verification refused')))
            except DynError:
                raise
            except Exception:
                detail = err.decode('utf-8', errors='replace').strip()[-300:] or f'rc={proc.returncode}'
                raise DynError(D.REFUSED_DIGEST, f'off-gil native page verification failed: {detail}')
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def verify_staged_off_gil(doc, run_object, blob_paths, *, deadline=None, cancel=None):
    """Verify a complete v5 paged BlockInstallState from on-disk blob paths off the caller's Python GIL."""
    entries = [[cid, path, storage_cid, nbytes] for cid, (path, storage_cid, nbytes) in blob_paths.items()]
    manifest = {
        'mode': 'state',
        'doc': doc,
        'run_object': run_object,
        'entries': entries,
    }
    _run_off_gil_manifest(manifest, deadline=deadline, cancel=cancel)


def verify_blob_paths_off_gil(blob_paths, *, deadline=None, cancel=None):
    """Verify physical readback, exact byte length, storage CID, and wire CID for staged blobs off-GIL."""
    entries = [[cid, path, storage_cid, nbytes] for cid, (path, storage_cid, nbytes) in blob_paths.items()]
    manifest = {
        'mode': 'readback',
        'entries': entries,
    }
    _run_off_gil_manifest(manifest, deadline=deadline, cancel=cancel)


def verify_initial_publish_off_gil(run_object, export_dirs, root_cid, block, expected_model, consumed_vector_cid,
                                   *, include_w6=True, deadline=None, cancel=None):
    """Run native initial-export reference + descriptor (+ optional W6 preflight) in an isolated child process."""
    import fcntl
    import os
    import tempfile
    from mesh.wire.status import DynError

    check(deadline, cancel)
    lock_path = os.path.join(tempfile.gettempdir(), 'parallax-offgil-initial.lock')
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                check(deadline, cancel)
                time.sleep(0.05)
        rfd, result_path = tempfile.mkstemp(prefix='native-initial-result-', suffix='.cbor')
        os.close(rfd)
        try:
            manifest = {
                'mode': 'initial_publish',
                'run_object': run_object,
                'export_dirs': [str(d) for d in export_dirs],
                'root_cid': root_cid,
                'block': int(block),
                'expected_model': expected_model,
                'consumed_vector_cid': consumed_vector_cid,
                'include_w6': bool(include_w6),
                'result_path': result_path,
                'entries': [],
            }
            _run_off_gil_manifest(manifest, deadline=deadline, cancel=cancel)
            with open(result_path, 'rb') as fh:
                return cbor.decode(fh.read())
        finally:
            try:
                os.unlink(result_path)
            except OSError:
                pass
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def verify_ready_installed_off_gil(run_object, export_dirs, blob_paths, raw_head, block, pid, inc,
                                   node_pubkey, capacity_class, doc, consumed_vector_cid,
                                   *, deadline=None, cancel=None):
    """Run native step-0 READY physical state verification in an isolated child process."""
    import fcntl
    import os
    import tempfile

    check(deadline, cancel)
    lock_path = os.path.join(tempfile.gettempdir(), 'parallax-offgil-initial.lock')
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                check(deadline, cancel)
                time.sleep(0.05)
        rfd, result_path = tempfile.mkstemp(prefix='native-ready-result-', suffix='.cbor')
        os.close(rfd)
        try:
            entries = [[cid, path, storage_cid, nbytes] for cid, (path, storage_cid, nbytes) in blob_paths.items()]
            manifest = {
                'mode': 'ready_installed',
                'run_object': run_object,
                'export_dirs': [str(d) for d in export_dirs],
                'entries': entries,
                'raw_head': raw_head,
                'block': int(block),
                'pid': pid,
                'inc': int(inc),
                'node_pubkey': node_pubkey,
                'capacity_class': capacity_class,
                'doc': doc,
                'consumed_vector_cid': consumed_vector_cid,
                'result_path': result_path,
            }
            _run_off_gil_manifest(manifest, deadline=deadline, cancel=cancel)
            with open(result_path, 'rb') as fh:
                return cbor.decode(fh.read())
        finally:
            try:
                os.unlink(result_path)
            except OSError:
                pass
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def verify_installed_pair_off_gil(run_object, journal_path, installed_doc, committed_doc, head_raw, block, binding,
                                  *, check_pin=False, deadline=None, cancel=None):
    """Verify staged installed_doc against committed_doc from local SQLite off the caller's Python GIL."""
    import fcntl
    import os
    import tempfile

    check(deadline, cancel)
    lock_path = os.path.join(tempfile.gettempdir(), 'parallax-offgil-initial.lock')
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                check(deadline, cancel)
                time.sleep(0.05)
        rfd, result_path = tempfile.mkstemp(prefix='native-installed-pair-', suffix='.cbor')
        os.close(rfd)
        try:
            manifest = {
                'mode': 'installed_pair',
                'run_object': run_object,
                'journal_path': str(journal_path),
                'installed_doc': installed_doc,
                'committed_doc': committed_doc,
                'head_raw': head_raw,
                'block': int(block),
                'binding': S.binding_of(binding),
                'check_pin': bool(check_pin),
                'result_path': result_path,
                'entries': [],
            }
            _run_off_gil_manifest(manifest, deadline=deadline, cancel=cancel)
            with open(result_path, 'rb') as fh:
                return cbor.decode(fh.read())
        finally:
            try:
                os.unlink(result_path)
            except OSError:
                pass
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def prepare_snapshot_off_gil(run_object, journal_path, committed_doc, head_raw, block, binding,
                             *, deadline=None, cancel=None):
    """Verify, pin, re-page, and stage NativeStateSnapshot from local SQLite off the supervisor GIL."""
    import fcntl
    import os
    import tempfile

    check(deadline, cancel)
    lock_path = os.path.join(tempfile.gettempdir(), 'parallax-offgil-initial.lock')
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                check(deadline, cancel)
                time.sleep(0.05)
        rfd, result_path = tempfile.mkstemp(prefix='native-snapshot-prep-', suffix='.cbor')
        os.close(rfd)
        try:
            manifest = {
                'mode': 'prepare_snapshot',
                'run_object': run_object,
                'journal_path': str(journal_path),
                'committed_doc': committed_doc,
                'head_raw': head_raw,
                'block': int(block),
                'binding': S.binding_of(binding),
                'result_path': result_path,
                'entries': [],
            }
            _run_off_gil_manifest(manifest, deadline=deadline, cancel=cancel)
            with open(result_path, 'rb') as fh:
                return cbor.decode(fh.read())
        finally:
            try:
                os.unlink(result_path)
            except OSError:
                pass
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def _verify_state_streaming(doc, fetch, *, run_object):
    """Stream-verify a single-rank v5 BlockInstallState without materializing multi-GiB copies."""
    from concurrent.futures import ThreadPoolExecutor
    from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS
    from mesh.wire.status import DynError

    descriptor(doc, run_object)
    p = policy(run_object)
    geom = block_geometry(run_object)
    block = doc['block']
    require(type(block) is int and block in geom.blocks, D.REFUSED_BINDING, 'install state names unknown block')
    slices = geom.rank_slices((block,))
    if len(slices) != 1:
        return False
    slots = {(l, e) for b, l, e in geom.slots if b == block}
    expected = (doc['byte_length'] + PAGE_BYTES - 1) // PAGE_BYTES
    identity = (*S.binding_of(run_object), 'block', 'term', 'fold_seq', 'state_cid')
    read_batch = getattr(fetch, 'read_batch', None)
    verify_data_group = getattr(fetch, 'verify_data_group', None)
    state_digest = hashlib.sha256()

    def _val_index(cid, raw, index, page_count):
        require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        row = S.BLOCK_STATE_PAGE_V5.decode(raw)
        require(all(row[k] == doc[k] for k in identity) and row['kind'] == 'index' and row['index'] == index,
                D.REFUSED_BINDING)
        page_count += 1
        require(page_count <= p['max_pages'], D.REFUSED_LIMIT)
        return row, page_count

    def _data_chunks():
        if callable(verify_data_group):
            # Validate all bounded index pages first, then double-buffer data groups
            # (verify group g+1 on worker threads while streaming/hashing group g).
            page_count = 0
            data_count = 0
            groups = []
            for group_index, gcid in enumerate(doc['page_cids']):
                group, page_count = _val_index(gcid, fetch(gcid), group_index, page_count)
                data_cids = group['data_cids']
                require(len(data_cids) == min(GROUP_PAGES, expected - data_count), D.REFUSED_DIGEST)
                page_count += len(data_cids)
                require(page_count <= p['max_pages'], D.REFUSED_LIMIT)
                groups.append((data_count, data_cids))
                data_count += len(data_cids)
            require(data_count == expected, D.REFUSED_DIGEST)

            def _update_state_group(datas):
                for d in datas:
                    state_digest.update(d)

            with ThreadPoolExecutor(1, thread_name_prefix='v5-st-hash') as st_pool, \
                 ThreadPoolExecutor(1, thread_name_prefix='v5-prefetch') as pf_pool:
                pending_state = None
                next_fut = (
                    pf_pool.submit(verify_data_group, groups[0][1], groups[0][0], doc, identity)
                    if groups else None
                )
                for idx in range(len(groups)):
                    datas = next_fut.result()
                    if idx + 1 < len(groups):
                        next_fut = pf_pool.submit(
                            verify_data_group, groups[idx + 1][1], groups[idx + 1][0], doc, identity,
                        )
                    else:
                        next_fut = None
                    if pending_state is not None:
                        pending_state.result()
                    pending_state = st_pool.submit(_update_state_group, datas)
                    for data in datas:
                        yield data
                    datas = None
                if pending_state is not None:
                    pending_state.result()
            require(state_digest.digest() == doc['state_digest'], D.REFUSED_DIGEST)
            return

        page_count = 0
        count = 0
        def _val(cid, raw, kind, index):
            nonlocal page_count
            require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
            row = S.BLOCK_STATE_PAGE_V5.decode(raw)
            require(all(row[k] == doc[k] for k in identity) and row['kind'] == kind and row['index'] == index,
                    D.REFUSED_BINDING)
            page_count += 1
            require(page_count <= p['max_pages'], D.REFUSED_LIMIT)
            return row

        for group_index, gcid in enumerate(doc['page_cids']):
            group = _val(gcid, fetch(gcid), 'index', group_index)
            data_cids = group['data_cids']
            require(len(data_cids) == min(GROUP_PAGES, expected - count), D.REFUSED_DIGEST)
            prefetched = read_batch(data_cids) if (callable(read_batch) and len(data_cids) > 1) else None
            for dcid in data_cids:
                raw_page = prefetched[dcid] if prefetched is not None else fetch(dcid)
                row = _val(dcid, raw_page, 'data', count)
                expected_len = min(PAGE_BYTES, doc['byte_length'] - count * PAGE_BYTES)
                data = row['data']
                require(len(data) == expected_len, D.REFUSED_DIGEST)
                state_digest.update(data)
                count += 1
                yield data
            prefetched = None
        require(count == expected and state_digest.digest() == doc['state_digest'], D.REFUSED_DIGEST)

    class _ChunkStream:
        def __init__(self, it, rank_pool=None, rank_hasher=None):
            self._it = iter(it)
            self._buf = b''
            self._pos = 0
            self.consumed = 0
            self._comp_hasher = None
            self._rank_pool = rank_pool
            self._rank_hasher = rank_hasher
            self._rank_active = False
            self._rank_futs = []

        def drain_rank(self):
            if self._rank_futs:
                for fut in self._rank_futs:
                    fut.result()
                self._rank_futs.clear()

        def _feed_sinks(self, chunk):
            if self._rank_active and self._rank_hasher is not None:
                if self._rank_pool is not None:
                    self._rank_futs.append(self._rank_pool.submit(self._rank_hasher.update, chunk))
                    if len(self._rank_futs) >= 32:
                        self._rank_futs.pop(0).result()
                else:
                    self._rank_hasher.update(chunk)
            if self._comp_hasher is not None:
                self._comp_hasher.update(chunk)

        def _fill(self):
            while self._pos >= len(self._buf):
                try:
                    self._buf = next(self._it)
                    self._pos = 0
                except StopIteration:
                    self._buf = b''
                    self._pos = 0
                    return False
            return True

        def read_exact(self, n):
            if n == 0:
                return b''
            out = bytearray()
            rem = n
            while rem > 0:
                if not self._fill():
                    raise DynError(D.REFUSED_DIGEST, 'truncated canonical state stream')
                avail = len(self._buf) - self._pos
                take = rem if rem < avail else avail
                chunk = memoryview(self._buf)[self._pos:self._pos + take]
                self._pos += take
                self.consumed += take
                self._feed_sinks(chunk)
                out.extend(chunk)
                rem -= take
            return bytes(out)

        def skip_exact(self, n):
            rem = n
            while rem > 0:
                if not self._fill():
                    raise DynError(D.REFUSED_DIGEST, 'truncated canonical state byte string')
                avail = len(self._buf) - self._pos
                take = rem if rem < avail else avail
                chunk = memoryview(self._buf)[self._pos:self._pos + take]
                self._pos += take
                self.consumed += take
                self._feed_sinks(chunk)
                rem -= take

        def at_eof(self):
            return not self._fill()

        def read_cbor_head(self):
            b0 = self.read_exact(1)[0]
            major = b0 >> 5
            ai = b0 & 0x1F
            if ai < 24:
                return major, ai
            if ai == 24:
                v = self.read_exact(1)[0]
                require(v >= 24, D.REFUSED_DIGEST, 'non-canonical CBOR uint8')
                return major, v
            if ai == 25:
                v = int.from_bytes(self.read_exact(2), 'big')
                require(v >= 0x100, D.REFUSED_DIGEST, 'non-canonical CBOR uint16')
                return major, v
            if ai == 26:
                v = int.from_bytes(self.read_exact(4), 'big')
                require(v >= 0x10000, D.REFUSED_DIGEST, 'non-canonical CBOR uint32')
                return major, v
            if ai == 27:
                v = int.from_bytes(self.read_exact(8), 'big')
                require(v >= 0x100000000, D.REFUSED_DIGEST, 'non-canonical CBOR uint64')
                return major, v
            raise DynError(D.REFUSED_DIGEST, 'invalid CBOR additional info')

    rank_hasher = hashlib.sha256()
    rank_hasher.update(_cbor_uint_header(4, len(BLOCK_COMPONENTS)))
    key_name = cbor.encode('name')
    key_bytes = cbor.encode('bytes')
    key_data = cbor.encode('data')
    key_layer = cbor.encode('layer')
    key_expert = cbor.encode('expert')

    with ThreadPoolExecutor(1, thread_name_prefix='v5-rk-hash') as rank_pool:
        stream = _ChunkStream(_data_chunks(), rank_pool=rank_pool, rank_hasher=rank_hasher)
        prefix = (
            b'\xa2'
            + cbor.encode('block') + cbor.encode(block)
            + cbor.encode('components') + _cbor_uint_header(4, len(BLOCK_COMPONENTS))
        )
        require(stream.read_exact(len(prefix)) == prefix, D.REFUSED_DIGEST, 'canonical state header differs')

        for comp_idx, comp_name in enumerate(BLOCK_COMPONENTS):
            major, comp_len = stream.read_cbor_head()
            require(major == 2 and comp_len > 0, D.REFUSED_DIGEST, 'component must be non-empty bytes')
            stream.drain_rank()
            rank_hasher.update(
                b'\xa2' + key_name + cbor.encode(comp_name)
                + key_bytes + _cbor_uint_header(2, comp_len)
            )
            comp_hasher = hashlib.sha256()
            comp_start = stream.consumed
            stream._comp_hasher = comp_hasher
            stream._rank_active = True
            try:
                arr_major, num_rows = stream.read_cbor_head()
                require(arr_major == 4 and num_rows > 0, D.REFUSED_BINDING, 'component payload must be nonempty slot array')
                seen, prior = set(), None
                for _ in range(num_rows):
                    map_major, map_len = stream.read_cbor_head()
                    require(map_major == 5 and map_len in (1, 3), D.REFUSED_BINDING, 'component row must have 1 or 3 fields')
                    require(stream.read_exact(len(key_data)) == key_data, D.REFUSED_BINDING, 'component row missing data key')
                    data_major, data_len = stream.read_cbor_head()
                    require(data_major == 2, D.REFUSED_BINDING, 'component row data must be bytes')
                    stream.skip_exact(data_len)
                    if map_len == 1:
                        key = (-1, -1)
                    else:
                        require(stream.read_exact(len(key_layer)) == key_layer, D.REFUSED_BINDING, 'component row missing layer key')
                        lm, layer = stream.read_cbor_head()
                        require(lm == 0, D.REFUSED_BINDING, 'component row layer must be uint')
                        require(stream.read_exact(len(key_expert)) == key_expert, D.REFUSED_BINDING, 'component row missing expert key')
                        em, expert = stream.read_cbor_head()
                        require(em == 0, D.REFUSED_BINDING, 'component row expert must be uint')
                        key = (layer, expert)
                        require(key in slots, D.REFUSED_BINDING, 'component has a slot outside its block')
                    require(key not in seen and (prior is None or key > prior), D.REFUSED_BINDING,
                            'component rows need unique sorted slots and byte values')
                    seen.add(key)
                    prior = key
                if comp_idx == 0:
                    require(seen == slots, D.REFUSED_BINDING, 'fp32 masters must cover the complete geometry block')
                require(stream.consumed - comp_start == comp_len, D.REFUSED_DIGEST, 'component byte length differs')
            finally:
                stream._comp_hasher = None
                stream._rank_active = False
            require(comp_hasher.digest() == doc['component_digests'][comp_idx], D.REFUSED_DIGEST, 'component digest differs')

        stream.drain_rank()
        require(stream.at_eof() and stream.consumed == doc['byte_length'], D.REFUSED_DIGEST, 'trailing state bytes')
        require([rank_hasher.digest()] == doc['rank_digests'], D.REFUSED_DIGEST, 'rank digest differs')
    return True


def verify_local_state_off_gil(run_object, journal_path, doc, *, deadline=None, cancel=None):
    """Verify locally staged v5 pages off the supervisor GIL and return (block, state_digest, component_digests)."""
    import fcntl
    import os
    import tempfile

    check(deadline, cancel)
    lock_path = os.path.join(tempfile.gettempdir(), 'parallax-offgil-initial.lock')
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                check(deadline, cancel)
                time.sleep(0.05)
        rfd, result_path = tempfile.mkstemp(prefix='native-local-verify-', suffix='.cbor')
        os.close(rfd)
        try:
            manifest = {
                'mode': 'local_state_digests',
                'run_object': run_object,
                'journal_path': str(journal_path),
                'doc': doc,
                'result_path': result_path,
                'entries': [],
            }
            _run_off_gil_manifest(manifest, deadline=deadline, cancel=cancel)
            with open(result_path, 'rb') as fh:
                return cbor.decode(fh.read())
        finally:
            try:
                os.unlink(result_path)
            except OSError:
                pass
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def _off_gil_worker_main(manifest_path):
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor
    from mesh.wire.status import DynError

    def _read_verified_file(cid, path, storage_cid, nbytes):
        try:
            with open(path, 'rb') as fh:
                raw = fh.read()
                if hasattr(os, 'posix_fadvise') and len(raw) >= 65536:
                    try:
                        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
        except OSError as exc:
            raise DynError(D.REFUSED_DIGEST, str(exc)) from exc
        if len(raw) != nbytes:
            raise DynError(D.REFUSED_DIGEST, 'blob length mismatch on readback')
        if storage_cid and storage_cid.startswith('b2:'):
            if 'b2:' + hashlib.blake2b(raw, digest_size=32).hexdigest() != storage_cid:
                raise DynError(D.REFUSED_DIGEST, 'blob storage digest mismatch on readback')
        if ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST, 'blob CID mismatch on readback')
        return raw

    try:
        with open(manifest_path, 'rb') as fh:
            manifest = cbor.decode(fh.read())
        entries = {row[0]: (row[1], row[2], row[3]) for row in manifest['entries']}
        mode = manifest['mode']
        if mode == 'readback':
            items = list(entries.items())
            def _check_chunk(chunk):
                with ids.digesting_scope():
                    for cid, (path, storage_cid, nbytes) in chunk:
                        _read_verified_file(cid, path, storage_cid, nbytes)
            if len(items) > 1:
                workers = min(8, len(items))
                with ThreadPoolExecutor(workers, thread_name_prefix='offgil-rb') as pool:
                    futs = [pool.submit(_check_chunk, items[i::workers]) for i in range(workers)]
                    for fut in futs:
                        fut.result()
            elif items:
                _check_chunk(items)
        elif mode == 'state':
            def _fetch(cid):
                info = entries.get(cid)
                require(info is not None, D.REFUSED_PREDECESSOR, 'prepared bytes absent')
                return _read_verified_file(cid, *info)

            with ThreadPoolExecutor(8, thread_name_prefix='offgil-st') as st_pool:
                def _verify_data_group(data_cids, start_index, doc, identity):
                    byte_length = doc['byte_length']
                    items = [
                        (i, dcid, start_index + i, min(PAGE_BYTES, byte_length - (start_index + i) * PAGE_BYTES))
                        for i, dcid in enumerate(data_cids)
                    ]

                    def _check_slice(chunk):
                        out = []
                        for pos, dcid, page_idx, expected_len in chunk:
                            info = entries.get(dcid)
                            require(info is not None, D.REFUSED_PREDECESSOR, 'prepared bytes absent')
                            raw = _read_verified_file(dcid, *info)
                            require(len(raw) <= S.BULK_BYTES, D.REFUSED_DIGEST)
                            row = S.BLOCK_STATE_PAGE_V5.decode(raw)
                            require(
                                all(row[k] == doc[k] for k in identity)
                                and row['kind'] == 'data'
                                and row['index'] == page_idx,
                                D.REFUSED_BINDING,
                            )
                            data = row['data']
                            require(len(data) == expected_len, D.REFUSED_DIGEST)
                            out.append((pos, data))
                        return out

                    if len(items) > 1:
                        workers = min(8, len(items))
                        futs = [st_pool.submit(_check_slice, items[w::workers]) for w in range(workers)]
                        datas = [None] * len(items)
                        for fut in futs:
                            for pos, data in fut.result():
                                datas[pos] = data
                        return datas
                    return [data for _, data in _check_slice(items)]

                def _read_batch(cids):
                    unique = list(dict.fromkeys(cids))
                    def _load(chunk):
                        out = {}
                        with ids.digesting_scope():
                            for c in chunk:
                                out[c] = _fetch(c)
                        return out
                    if len(unique) > 1:
                        workers = min(8, len(unique))
                        result = {}
                        futs = [st_pool.submit(_load, unique[i::workers]) for i in range(workers)]
                        for fut in futs:
                            result.update(fut.result())
                        return result
                    return _load(unique)

                _fetch.verify_data_group = _verify_data_group
                _fetch.read_batch = _read_batch
                if not _verify_state_streaming(manifest['doc'], _fetch, run_object=manifest['run_object']):
                    read(manifest['doc'], _fetch, run_object=manifest['run_object'], retain_pages=False)
        elif mode == 'initial_publish':
            from pathlib import Path
            from mesh.runtime.fleet_formats.adapters import COMPONENTS
            from mesh.runtime.fleet_formats.identity import complete_state_identity
            from mesh.runtime.fleet_native_initial import reference
            from mesh.runtime.fleet_native_objects import checked
            from mesh.runtime.fleet_native_owner_decode import initial_preflight

            dirs = [Path(d) for d in manifest['export_dirs']]
            def _fetch_export(cid):
                if not ids.is_cid(cid):
                    raise DynError(D.RECORD_REJECTED, 'invalid export CID')
                hex_cid = cid.hex()
                for d in dirs:
                    p = d / hex_cid
                    if p.is_file():
                        with open(p, 'rb') as fh:
                            raw = fh.read()
                            if hasattr(os, 'posix_fadvise') and len(raw) >= 65536:
                                try:
                                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                                except OSError:
                                    pass
                        if ids.cid(raw) != cid:
                            raise DynError(D.REFUSED_DIGEST, 'corrupted export blob')
                        return raw
                return None

            run_obj = manifest['run_object']
            block = manifest['block']
            root_cid = manifest['root_cid']
            consumed_vector_cid = manifest['consumed_vector_cid']
            expected_model = manifest['expected_model']
            root_raw = checked(_fetch_export, root_cid)
            st = reference(run_obj, root_raw, _fetch_export, block)
            if manifest.get('include_w6', True):
                measured = initial_preflight(st, consumed_vector_cid)
                st.check_consumed_vector(consumed_vector_cid)
                identity = complete_state_identity(measured)
                actual_model = prepare_descriptor_only(
                    measured.raw, run_object=run_obj, block=block, term=1, fold_seq=1, verified_state=st,
                )
                require(actual_model == expected_model, D.REFUSED_DIGEST, 'expert sum differs from actual screened output')
                state_cid = ids.cid(measured.raw)
                cs_idx = COMPONENTS.index('consumed_sequences')
                ew_idx = COMPONENTS.index('evidence_watermarks')
                result = {
                    'block': block,
                    'root_cid': root_cid,
                    'expected_model': actual_model,
                    'state_cid': state_cid,
                    'owner_state': identity.owner_state,
                    'moments': identity.moments,
                    'router': identity.router,
                    'intake': identity.intake,
                    'geometry': identity.geometry,
                    'components': [[n, d] for n, d in identity.components],
                    'ranks': list(identity.ranks),
                    'consumed_sequences_comp': measured.components[cs_idx],
                    'evidence_watermarks_comp': measured.components[ew_idx],
                }
            else:
                raw_bytes = st.to_bytes()
                actual_model = prepare_descriptor_only(
                    raw_bytes, run_object=run_obj, block=block, term=1, fold_seq=1, verified_state=st,
                )
                require(actual_model == expected_model, D.REFUSED_DIGEST, 'expert sum differs from actual screened output')
                result = {
                    'block': block,
                    'root_cid': root_cid,
                    'expected_model': actual_model,
                    'owner_state': st.state_digest,
                }
            with open(manifest['result_path'], 'wb') as rfh:
                rfh.write(cbor.encode(result))
        elif mode == 'ready_installed':
            from pathlib import Path
            from mesh.runtime import fleet_state_pages as P
            from mesh.runtime.fleet_native_handoff import geometry as _geom
            from mesh.runtime.fleet_native_initial import prepare_checkpoint, reference
            from mesh.runtime.fleet_native_registry import roots
            from mesh.runtime.fleet_native_state import pin

            dirs = [Path(d) for d in manifest['export_dirs']]
            def _fetch_export(cid):
                if not ids.is_cid(cid):
                    raise DynError(D.RECORD_REJECTED, 'invalid export CID')
                hex_cid = cid.hex()
                for d in dirs:
                    p = d / hex_cid
                    if p.is_file():
                        with open(p, 'rb') as fh:
                            raw = fh.read()
                            if hasattr(os, 'posix_fadvise') and len(raw) >= 65536:
                                try:
                                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                                except OSError:
                                    pass
                        if ids.cid(raw) != cid:
                            raise DynError(D.REFUSED_DIGEST, 'corrupted export blob')
                        return raw
                return None

            def _fetch_page(cid):
                info = entries.get(cid)
                require(info is not None, D.REFUSED_PREDECESSOR, 'prepared bytes absent')
                return _read_verified_file(cid, *info)

            def _read_batch(cids):
                unique = list(dict.fromkeys(cids))
                def _load(chunk):
                    out = {}
                    with ids.digesting_scope():
                        for c in chunk:
                            out[c] = _fetch_page(c)
                    return out
                if len(unique) > 1:
                    workers = min(4, len(unique))
                    out_all = {}
                    with ThreadPoolExecutor(workers, thread_name_prefix='offgil-rdy') as pool:
                        futs = [pool.submit(_load, unique[i::workers]) for i in range(workers)]
                        for fut in futs:
                            out_all.update(fut.result())
                    return out_all
                return _load(unique)

            _fetch_page.read_batch = _read_batch

            run_obj = manifest['run_object']
            block = manifest['block']
            holder = (manifest['pid'], manifest['inc'])
            capacity_class = manifest['capacity_class']
            raw_head = manifest['raw_head']
            doc = manifest['doc']
            consumed_vector_cid = manifest['consumed_vector_cid']
            _geom(run_obj)
            candidates = [
                (entry, source, raw)
                for entry, source, raw in roots(run_obj, _fetch_export, decode_for=holder)
                if (entry['participant_id'], entry['incarnation']) == holder
            ]
            require(len(candidates) == 1, D.REFUSED_RECEIPT)
            entry, source, original_raw = candidates[0]
            require(
                entry['capacity_class'] == capacity_class
                and source['descriptor'].get('kind') == {
                    'spark-gb10-128': 'spark-main-v2',
                    'm5max-128': 'mlx-main-v2',
                }.get(capacity_class),
                D.REFUSED_BINDING,
            )
            expected_unpinned = reference(run_obj, original_raw, _fetch_export, block)
            expected_unpinned_bytes = expected_unpinned.to_bytes()
            P.read(doc, _fetch_page, run_object=run_obj, collect=False, retain_pages=False,
                   expected=expected_unpinned_bytes)
            del expected_unpinned_bytes
            expected = pin(expected_unpinned, run_obj, raw_head)
            del expected_unpinned
            physical = prepare_checkpoint(expected, expected, consumed_vector_cid)
            from mesh.runtime.dyn_ownership.handoff import validate_exact_state
            from mesh.runtime.promotion_adoption import BlockInstallState
            state = BlockInstallState(physical.geometry, physical.block, physical.components)
            validate_exact_state(
                state,
                head_bytes=raw_head,
                binding=S.binding_of(run_obj),
                run_object=run_obj,
            )
            state_digest = ids.sha256(physical.raw)
            require(
                state.to_bytes() == physical.raw
                and state.state_digest == state_digest
                and list(state.rank_digests()) == list(physical.rank_digests),
                D.REFUSED_DIGEST,
                'step-zero READY differs from complete installed state',
            )
            result = {
                'rank_digests': list(physical.rank_digests),
                'state_digest': state_digest,
                'exact_state_verified': True,
            }
            with open(manifest['result_path'], 'wb') as rfh:
                rfh.write(cbor.encode(result))
        elif mode == 'installed_pair':
            import sqlite3
            from urllib.parse import quote
            from mesh.control.services.genesis_producers import compare_frame_state_objects
            from mesh.runtime.dyn_ownership.handoff import validate_exact_state
            from mesh.runtime.fleet_handoff import validate_geometry
            from mesh.runtime.fleet_native_state import pin

            class _MissingLocalPage(Exception):
                pass

            uri = f"file:{quote(manifest['journal_path'], safe='/')}?mode=ro"
            db = sqlite3.connect(uri, uri=True, timeout=30.0)
            try:
                db.execute('PRAGMA query_only=ON')
                db.execute('PRAGMA busy_timeout=10000')

                def _make_fetcher(*, allow_missing_fallback):
                    def _fetch(cid):
                        row = db.execute('SELECT raw FROM trainer_state_page WHERE cid=?', (cid,)).fetchone()
                        if row is None:
                            if allow_missing_fallback:
                                raise _MissingLocalPage(cid)
                            raise DynError(D.REFUSED_PREDECESSOR, 'prepared state page absent')
                        raw = row[0]
                        require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid,
                                D.REFUSED_DIGEST)
                        return raw

                    def _read_batch(cids):
                        unique = list(dict.fromkeys(cids))
                        out = {}
                        with ids.digesting_scope():
                            for start in range(0, len(unique), 64):
                                chunk = unique[start:start + 64]
                                placeholders = ','.join('?' for _ in chunk)
                                found = dict(db.execute(
                                    f'SELECT cid, raw FROM trainer_state_page WHERE cid IN ({placeholders})',
                                    chunk,
                                ).fetchall())
                                for c in chunk:
                                    raw = found.get(c)
                                    if raw is None:
                                        if allow_missing_fallback:
                                            raise _MissingLocalPage(c)
                                        raise DynError(D.REFUSED_PREDECESSOR, 'prepared state page absent')
                                    require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES and ids.cid(raw) == c,
                                            D.REFUSED_DIGEST)
                                    out[c] = raw
                        return out

                    _fetch.read_batch = _read_batch
                    return _fetch

                run_obj = manifest['run_object']
                head_raw = manifest['head_raw']
                binding = manifest['binding']
                installed_doc = manifest['installed_doc']
                committed_doc = manifest['committed_doc']
                try:
                    import gc
                    from mesh.runtime.fleet_native_state import installed_lineage
                    from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS, BlockInstallState

                    installed = read_verified_state(
                        installed_doc, _make_fetcher(allow_missing_fallback=False), run_object=run_obj,
                    )
                    validate_geometry(installed.geometry, run_obj)
                    validate_exact_state(installed, head_bytes=head_raw, binding=binding, run_object=run_obj)
                    inst_geom = installed.geometry
                    inst_block = installed.block
                    inst_state_digest = installed.state_digest
                    inst_rank_digests = list(installed.rank_digests())
                    inst_comp_digests = [ids.sha256(c) for c in installed.components]
                    inst_lineage_raw = installed.component('publication_lineage')
                    inst_lineage_slots = [
                        (l, e, bytes(v))
                        for l, e, v in installed._iter_row_views(inst_lineage_raw)
                        if l is not None
                    ]
                    # Free installed BlockInstallState before reading committed so peak stays 1x block, never 2x.
                    del installed
                    gc.collect()

                    committed = read_verified_state(
                        committed_doc, _make_fetcher(allow_missing_fallback=True), run_object=run_obj,
                    )
                    require(
                        committed.geometry == inst_geom
                        and committed.block == inst_block
                        and committed.state_digest == committed_doc['state_digest'],
                        D.REFUSED_DIGEST,
                    )
                    lin_idx = BLOCK_COMPONENTS.index('publication_lineage')
                    comm_lineage_slots = None
                    for idx_c, name in enumerate(BLOCK_COMPONENTS):
                        if idx_c == lin_idx:
                            comm_lineage_slots = [
                                (l, e, bytes(v))
                                for l, e, v in committed._iter_row_views(committed.component(name))
                                if l is not None
                            ]
                            require(
                                inst_lineage_slots == comm_lineage_slots,
                                D.REFUSED_DIGEST,
                                'installed bytes differ from committed ' + name,
                            )
                        else:
                            require(
                                ids.sha256(committed.component(name)) == inst_comp_digests[idx_c],
                                D.REFUSED_DIGEST,
                                'installed bytes differ from committed ' + name,
                            )
                    if manifest.get('check_pin'):
                        expected_lin_raw = BlockInstallState._encode_rows(
                            [(None, None, installed_lineage(run_obj, committed.block, head_raw)), *comm_lineage_slots]
                        )
                        require(inst_lineage_raw == expected_lin_raw, D.REFUSED_DIGEST)
                    del committed
                    gc.collect()
                    head = cbor.decode(head_raw)
                    result = {
                        'ok': True,
                        'head_digest': ids.sha256(head_raw),
                        'cut_fold_seq': head['fold_seq'],
                        'rank_digests': inst_rank_digests,
                        'state_digest': inst_state_digest,
                    }
                except _MissingLocalPage:
                    result = {'ok': False, 'missing_local': True}
            finally:
                db.close()
            with open(manifest['result_path'], 'wb') as rfh:
                rfh.write(cbor.encode(result))
        elif mode == 'prepare_snapshot':
            import gc
            import sqlite3
            from concurrent.futures import ThreadPoolExecutor
            from urllib.parse import quote
            from mesh.control.services.genesis_producers import compare_frame_state_objects
            from mesh.runtime.fleet_handoff import validate_geometry
            from mesh.runtime.fleet_native_state import pin
            from mesh.runtime.fleet_owner import OwnerRpcJournal
            from mesh.runtime.fleet_state_transfer import LocalStatePages

            class _MissingLocalPage(Exception):
                pass

            uri = f"file:{quote(manifest['journal_path'], safe='/')}?mode=ro"
            db = sqlite3.connect(uri, uri=True, timeout=30.0)
            actual = None
            stream = None
            base = None
            data_cid_to_index = None
            index_pages = None
            model = None
            result = None
            try:
                db.execute('PRAGMA query_only=ON')
                db.execute('PRAGMA busy_timeout=10000')

                def _fetch(cid):
                    try:
                        row = db.execute('SELECT raw FROM trainer_state_page WHERE cid=?', (cid,)).fetchone()
                    except sqlite3.OperationalError:
                        raise _MissingLocalPage(cid)
                    if row is None:
                        raise _MissingLocalPage(cid)
                    raw = row[0]
                    require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid,
                            D.REFUSED_DIGEST)
                    return raw

                def _read_batch(cids):
                    unique = list(dict.fromkeys(cids))
                    out = {}
                    with ids.digesting_scope():
                        for start in range(0, len(unique), 64):
                            chunk = unique[start:start + 64]
                            placeholders = ','.join('?' for _ in chunk)
                            try:
                                found = dict(db.execute(
                                    f'SELECT cid, raw FROM trainer_state_page WHERE cid IN ({placeholders})',
                                    chunk,
                                ).fetchall())
                            except sqlite3.OperationalError:
                                raise _MissingLocalPage(chunk[0])
                            for c in chunk:
                                raw = found.get(c)
                                if raw is None:
                                    raise _MissingLocalPage(c)
                                require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES and ids.cid(raw) == c,
                                        D.REFUSED_DIGEST)
                                out[c] = raw
                    return out

                _fetch.read_batch = _read_batch

                run_obj = manifest['run_object']
                head_raw = manifest['head_raw']
                binding = manifest['binding']
                committed_doc = manifest['committed_doc']
                block = int(manifest['block'])
                try:
                    committed = read_verified_state(committed_doc, _fetch, run_object=run_obj)
                    actual = pin(committed, run_obj, head_raw)
                    validate_geometry(actual.geometry, run_obj)
                    compare_frame_state_objects(actual, committed, head_raw, binding=binding, run=run_obj)
                    del committed
                    gc.collect()
                    head = cbor.decode(head_raw)
                    # Build v5 descriptor directly from BlockInstallState via _StateByteStream
                    # (no whole-block serialization copy, no full-block pages dict in RAM).
                    actual, stream, p_pol = _validated_state_object(actual, run_obj, block)
                    state_digest = stream.sha256()
                    base = dict(
                        v=5, **S.binding_of(run_obj), block=block,
                        term=head['term'], fold_seq=head['fold_seq'],
                        state_cid=ids.CID_PREFIX + state_digest,
                    )
                    starts = list(range(0, stream.total_len, PAGE_BYTES))
                    if len(starts) >= 4:
                        def _cid_data_page(pair):
                            idx_p, start_p = pair
                            enc = S.BLOCK_STATE_PAGE_V5.encode(
                                dict(base, kind='data', index=idx_p, data=stream.slice(start_p, start_p + PAGE_BYTES))
                            )
                            return ids.cid(enc)
                        with ThreadPoolExecutor(max_workers=_prepare_workers(), thread_name_prefix='snap-prep') as pool:
                            rank_fut = pool.submit(actual.rank_digests)
                            comp_futs = [pool.submit(ids.sha256, c) for c in actual.components]
                            data_cids = list(pool.map(_cid_data_page, enumerate(starts), chunksize=4))
                            component_digests = [f.result() for f in comp_futs]
                            rank_digests = list(rank_fut.result())
                    else:
                        data_cids = [
                            ids.cid(S.BLOCK_STATE_PAGE_V5.encode(
                                dict(base, kind='data', index=idx_p, data=stream.slice(start_p, start_p + PAGE_BYTES))
                            ))
                            for idx_p, start_p in enumerate(starts)
                        ]
                        component_digests = [ids.sha256(c) for c in actual.components]
                        rank_digests = list(actual.rank_digests())
                    data_cid_to_index = {cid: idx_p for idx_p, cid in enumerate(data_cids)}
                    index_pages = {}
                    groups = []
                    for idx_g, start_g in enumerate(range(0, len(data_cids), GROUP_PAGES)):
                        enc_g = S.BLOCK_STATE_PAGE_V5.encode(
                            dict(base, kind='index', index=idx_g, data_cids=data_cids[start_g:start_g + GROUP_PAGES])
                        )
                        cid_g = ids.cid(enc_g)
                        index_pages[cid_g] = enc_g
                        groups.append(cid_g)
                    require(len(data_cids) + len(groups) <= p_pol['max_pages'], D.REFUSED_LIMIT)
                    doc_new = dict(
                        base, kind='paged-block-state', policy_cid=ids.cid(cbor.encode(p_pol)),
                        byte_length=stream.total_len, state_digest=state_digest, page_cids=groups,
                        component_digests=component_digests, rank_digests=rank_digests,
                    )
                    descriptor(doc_new, run_obj, block=block, term=head['term'], fold_seq=head['fold_seq'])
                    model = S.BLOCK_STATE_PAGES_V5.encode(doc_new)
                    result = {
                        'ok': True,
                        'model': model,
                        'state_digest': state_digest,
                        'rank_digests': rank_digests,
                    }
                except _MissingLocalPage:
                    result = {'ok': False, 'missing_local': True}
            finally:
                db.close()

            if model is not None and stream is not None:
                # Open WAL-mode journal so concurrent supervisor readers never hit SQLite lock contention,
                # and stream only missing pages in 16-page (~8 MiB) batches instead of holding a whole block dict.
                journal = OwnerRpcJournal(manifest['journal_path'], concurrent_readers=True)
                try:
                    journal.db.execute('PRAGMA busy_timeout=10000')
                    store = LocalStatePages(manifest['run_object'], journal)
                    dl_stage = time.monotonic() + 3600.0
                    # Stage missing index pages first so store.missing(model) inspects all data_cids
                    missing_idx = store.missing(model, cids=list(index_pages.keys()), deadline=dl_stage, cancel=None)
                    if missing_idx:
                        store.stage_pages({c: index_pages[c] for c in missing_idx}, deadline=dl_stage, cancel=None)
                    missing_data = store.missing(model, deadline=dl_stage, cancel=None)
                    batch = {}
                    for cid in missing_data:
                        if cid in index_pages:
                            batch[cid] = index_pages[cid]
                        else:
                            idx_p = data_cid_to_index[cid]
                            start_p = idx_p * PAGE_BYTES
                            enc = S.BLOCK_STATE_PAGE_V5.encode(
                                dict(base, kind='data', index=idx_p, data=stream.slice(start_p, start_p + PAGE_BYTES))
                            )
                            require(ids.cid(enc) == cid, D.REFUSED_DIGEST)
                            batch[cid] = enc
                        if len(batch) >= 16:
                            store.stage_pages(batch, deadline=dl_stage, cancel=None)
                            batch.clear()
                    if batch:
                        store.stage_pages(batch, deadline=dl_stage, cancel=None)
                        batch.clear()
                finally:
                    journal.close()
                del stream, actual, index_pages, data_cid_to_index
                gc.collect()

            with open(manifest['result_path'], 'wb') as rfh:
                rfh.write(cbor.encode(result))
        elif mode == 'local_state_digests':
            import gc
            import sqlite3
            from urllib.parse import quote

            uri = f"file:{quote(manifest['journal_path'], safe='/')}?mode=ro"
            db = sqlite3.connect(uri, uri=True, timeout=30.0)
            try:
                db.execute('PRAGMA query_only=ON')
                db.execute('PRAGMA busy_timeout=10000')

                def _fetch(cid):
                    row = db.execute('SELECT raw FROM trainer_state_page WHERE cid=?', (cid,)).fetchone()
                    require(row is not None, D.REFUSED_PREDECESSOR, 'prepared state page absent')
                    raw = row[0]
                    require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid,
                            D.REFUSED_DIGEST)
                    return raw

                def _read_batch(cids):
                    unique = list(dict.fromkeys(cids))
                    out = {}
                    with ids.digesting_scope():
                        for start in range(0, len(unique), 64):
                            chunk = unique[start:start + 64]
                            placeholders = ','.join('?' for _ in chunk)
                            found = dict(db.execute(
                                f'SELECT cid, raw FROM trainer_state_page WHERE cid IN ({placeholders})',
                                chunk,
                            ).fetchall())
                            for c in chunk:
                                raw = found.get(c)
                                require(raw is not None, D.REFUSED_PREDECESSOR, 'prepared state page absent')
                                require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES and ids.cid(raw) == c,
                                        D.REFUSED_DIGEST)
                                out[c] = raw
                    return out

                _fetch.read_batch = _read_batch
                actual = read_verified_state(manifest['doc'], _fetch, run_object=manifest['run_object'])
                result = {
                    'block': actual.block,
                    'state_digest': actual.state_digest,
                    'component_digests': [ids.sha256(c) for c in actual.components],
                }
                del actual
                gc.collect()
            finally:
                db.close()
            with open(manifest['result_path'], 'wb') as rfh:
                rfh.write(cbor.encode(result))
        else:
            raise DynError(D.REFUSED_BINDING, f'unknown verification mode {mode}')
    except DynError as exc:
        print(json.dumps({'status': int(exc.status), 'detail': str(exc)}), flush=True)
        raise SystemExit(2)


if __name__ == '__main__':
    import sys
    _off_gil_worker_main(sys.argv[1])
