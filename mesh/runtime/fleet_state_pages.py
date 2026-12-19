"""Bounded full-state representation inside an original signed E frame.

Pages are preparation bytes. Only that frame, the unchanged two-copy receipts
and the committed head authorize installation. No page or local digest does.
The first policy is explicitly sealed for the tiny CPU/sim execution profile.
"""
import hashlib
import time

from mesh.control import schema as S
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_BINDING, detail='full state pages differ'):
    if not ok:
        raise DynError(status, detail)


def policy(run_object):
    run = S.RUN_OBJECTS.validate(run_object)
    if run.get('state_paging',{}).get('v') == 4:
        from mesh.runtime.fleet_native_pages import policy as native_policy
        return native_policy(run)
    require(run['v'] == 2 and run.get('state_paging') in (S.CPU_STATE_PAGING,S.CPU_SHARED_STATE_PAGING,S.CPU_BULK_STATE_PAGING),
            D.REFUSED_POLICY, 'signed state paging policy unavailable')
    return run['state_paging']


def descriptor_schema(run):
    return {1:S.BLOCK_STATE_PAGES_V2,2:S.BLOCK_STATE_PAGES_V3,3:S.BLOCK_STATE_PAGES_V4,4:S.BLOCK_STATE_PAGES_V5}[policy(run)['v']]


def page_schema(run):
    return {1:S.BLOCK_STATE_PAGE_V2,2:S.BLOCK_STATE_PAGE_V3,3:S.BLOCK_STATE_PAGE_V4,4:S.BLOCK_STATE_PAGE_V5}[policy(run)['v']]


def describe(model, *, run_object, block, term, fold_seq):
    """Recognize the explicit representation; retain legacy opaque models."""
    try:
        value = cbor.decode(model)
    except (cbor.CanonicalError, TypeError):
        return None
    if type(value) is not dict or value.get('kind') != 'paged-block-state':
        return None
    policy(run_object)
    descriptor_schema(run_object).validate(value)
    if value['v'] == 5:
        from mesh.runtime.fleet_native_pages import descriptor
        return descriptor(value,run_object,block=block,term=term,fold_seq=fold_seq)
    require(S.binding_of(value) == S.binding_of(run_object)
            and value['block'] == block and value['term'] <= term and value['fold_seq'] <= fold_seq
            and 0 <= block < run_object['geometry']['B'])
    return value


def prepare(raw, *, run_object, block, term, fold_seq, verified_state=None):
    """Encode exact already captured bytes; return model descriptor and pages."""
    p = policy(run_object)
    if p['v'] == 4:
        from mesh.runtime.fleet_native_pages import prepare as native_prepare
        return native_prepare(raw,run_object=run_object,block=block,term=term,fold_seq=fold_seq,
                              verified_state=verified_state)
    require(type(raw) is bytes and 0 < len(raw) <= p['max_state_bytes'], D.REFUSED_LIMIT)
    state_digest = ids.sha256(raw)
    state_cid = ids.CID_PREFIX + state_digest
    schema = page_schema(run_object)
    pages = {}
    for index, start in enumerate(range(0, len(raw), p['page_bytes'])):
        value = dict(v=p['v']+1,**S.binding_of(run_object),block=block,
            term=term,fold_seq=fold_seq,index=index,data=raw[start:start+p['page_bytes']])
        if p['v'] == 1:value['state_cid'] = state_cid
        page = schema.encode(value)
        pages[ids.cid(page)] = page
    model = descriptor_schema(run_object).encode(dict(v=p['v']+1, kind='paged-block-state', **S.binding_of(run_object),
        block=block, term=term, fold_seq=fold_seq, state_cid=state_cid, state_digest=state_digest,
        byte_length=len(raw), page_cids=list(pages)))
    describe(model, run_object=run_object, block=block, term=term, fold_seq=fold_seq)
    return model, pages


def read(descriptor, fetch, *, run_object, deadline=None, cancel=None, collect=False, retain_pages=True, expected=None):
    """Check every page and the full digest under one original caller budget.

    Receipt/export callers need only the bounded page dictionary. An install
    caller requests reconstructed bytes after its authenticated head check.
    A state-only consumer can release each validated envelope after decoding it.
    """
    p = policy(run_object)
    if p['v'] == 4:
        from mesh.runtime.fleet_native_pages import read as native_read
        return native_read(descriptor, fetch, run_object=run_object, deadline=deadline, cancel=cancel,
                           collect=collect, retain_pages=retain_pages, expected=expected)
    descriptor_schema(run_object).validate(descriptor)
    require(S.binding_of(descriptor) == S.binding_of(run_object)
            and descriptor['block'] < run_object['geometry']['B'])
    schema = page_schema(run_object)
    fields = (*S.binding_of(run_object),'block','term','fold_seq',*(('state_cid',) if p['v'] == 1 else ()))
    if expected is not None:
        require(type(expected) is bytes and len(expected) == descriptor['byte_length'], D.REFUSED_DIGEST)
    pages, chunks = {}, []
    digest = None if collect else hashlib.sha256()
    length = 0
    for index, cid in enumerate(descriptor['page_cids']):
        require(not (cancel and cancel.is_set()), D.RETRY_UNAVAILABLE, 'state page read cancelled')
        require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
        raw = fetch(cid)
        require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        row = schema.decode(raw)
        require(all(row[k] == descriptor[k] for k in fields)
                and row['index'] == index and len(row['data']) == min(p['page_bytes'],
                    descriptor['byte_length']-index*p['page_bytes']), D.REFUSED_DIGEST)
        if retain_pages:
            pages[cid] = raw
        data = row['data']
        if expected is not None:
            require(expected.startswith(data, length), D.REFUSED_DIGEST, 'measured state differs from page')
            length += len(data)
        if collect:
            chunks.append(data)
        else:
            digest.update(data)
    require(not (cancel and cancel.is_set()), D.RETRY_UNAVAILABLE, 'state page read cancelled')
    require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
    raw = b''.join(chunks) if collect else None
    actual_digest = ids.sha256(raw) if collect else digest.digest()
    require(actual_digest == descriptor['state_digest'], D.REFUSED_DIGEST)
    require(expected is None or length == len(expected), D.REFUSED_DIGEST)
    # Fetch is caller-provided. Close the original version and binding after
    # it returns, including when the caller supplied a mutable RunObject.
    require(page_schema(run_object) is schema and S.binding_of(descriptor) == S.binding_of(run_object)
            and descriptor['block'] < run_object['geometry']['B'])
    require(not (cancel and cancel.is_set()), D.RETRY_UNAVAILABLE, 'state page read cancelled')
    require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
    return raw, pages
