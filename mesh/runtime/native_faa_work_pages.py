"""Accepted bounded documents for an original work packet under signed FAA paging v3."""
import hashlib

from mesh.control import schema as S
from mesh.control.native_faa_paging import accepted_work, validate
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_work_source import certificate
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


PAGE = 'native-faa-work-page'
INDEX = 'native-faa-packet-pages'
INPUTS = 'native-faa-update-inputs'


def sources(run, combined, *, batch_services=None):
    require(accepted_work(run) and type(combined) is list, D.REFUSED_POLICY)
    from mesh.runtime.cpu_faa_closure import source_rows
    services = source_rows(combined) if batch_services is None else batch_services()
    works = {key.removeprefix('productive-work/') for key in services if key.startswith('productive-work/')}
    certs = {key.removeprefix('native-faa-work-cert/') for key in services if key.startswith('native-faa-work-cert/')}
    require(works == certs, D.REFUSED_RECEIPT)
    for wid in sorted(works):
        cert, work, _ = certificate(run, services, wid)
        yield cert, work, cbor.decode(cert['index'])


def _parts(index, read, *, size, boundary):
    for i, cid in enumerate(index['source_pages']):
        boundary()
        wrapped = read(cid)
        require(type(wrapped) is bytes and len(wrapped) <= S.BULK_BYTES and ids.cid(wrapped) == cid,
                D.REFUSED_DIGEST)
        page = cbor.decode(wrapped)
        require(type(page) is bytes and ids.cid(page) == index['pages'][i]
                and len(page) == min(size, index['size']-i*size), D.REFUSED_DIGEST)
        yield page


def read_packet(index, run, read, *, boundary):
    require(accepted_work(run), D.REFUSED_POLICY)
    packet = b''.join(_parts(index, read, size=validate(run)['page_bytes'], boundary=boundary))
    require(len(packet) == index['size'] and ids.cid(packet) == index['cid'], D.REFUSED_DIGEST)
    boundary()
    return packet


def export(combined, *, run, add, read):
    if not accepted_work(run):
        return
    size = validate(run)['page_bytes']
    for cert, work, index in sources(run, combined):
        add(ids.cid(cert['index']), INDEX, cert['index'])
        add(work['dependencies'], 'source-dependency-vector', cert['dependencies'])
        add(ids.cid(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work)), 'productive-work-evidence',
            S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work))
        add(work['policy_cid'], 'policy-copy')
        for dep in cbor.decode(cert['dependencies']):
            if dep['record'] not in (INDEX, 'faa-packet-data'):
                add(dep['cid'], dep['record'])
        # Prefer the replica's individual extents. A services importer can
        # also hold the full durable packet after its original measurement.
        full = None
        digest = hashlib.sha256()
        for i, cid in enumerate(index['pages']):
            page = read(cid)
            if page is None:
                if full is None:
                    full = read(index['cid'])
                    require(type(full) is bytes and len(full) == index['size'] and ids.cid(full) == index['cid'],
                            D.REFUSED_DIGEST)
                page = full[i*size:(i+1)*size]
            require(type(page) is bytes and len(page) == min(size, index['size']-i*size) and ids.cid(page) == cid,
                    D.REFUSED_DIGEST)
            digest.update(page)
            wrapped = cbor.encode(page)
            require(ids.cid(wrapped) == index['source_pages'][i], D.REFUSED_DIGEST)
            add(index['source_pages'][i], PAGE, wrapped)
        require(ids.CID_PREFIX+digest.digest() == work['payload_cid'], D.REFUSED_DIGEST)


def validated_payloads(combined, deps, fetch, *, run):
    """Replace only a verified logical payload with its complete bounded byte cover."""
    declared = {(e['cid'], e['record']) for e in deps}
    pages = set()
    verified = {}
    for cert, work, index in sources(run, combined):
        require((ids.cid(cert['index']), INDEX) in declared and
                (work['dependencies'], 'source-dependency-vector') in declared and
                fetch(work['dependencies']) == cert['dependencies'] and fetch(ids.cid(cert['index'])) == cert['index'],
                D.REFUSED_RECEIPT)
        expected = set(index['source_pages'])
        require(all((cid, PAGE) in declared for cid in expected), D.REFUSED_RECEIPT)
        pages.update(expected)
        digest = hashlib.sha256()
        for page in _parts(index, fetch, size=validate(run)['page_bytes'], boundary=lambda: None):
            digest.update(page)
        require(digest.digest() == work['payload_digest'] and ids.CID_PREFIX+digest.digest() == work['payload_cid'],
                D.REFUSED_DIGEST)
        verified[work['work_id']] = work['payload_cid']
    require(pages == {cid for cid, kind in declared if kind == PAGE}, D.REFUSED_RECEIPT)
    return verified


def validate_document(kind, value, *, rows, run, batch_services=None):
    require(accepted_work(run), D.REFUSED_POLICY)
    if kind == PAGE:
        require(type(value) is bytes, D.REFUSED_BINDING)
        encoded, cid = ids.cid(cbor.encode(value)), ids.cid(value)
        size = validate(run)['page_bytes']
        for _, _, index in sources(run, rows, batch_services=batch_services):
            for i, source_page in enumerate(index['source_pages']):
                if (source_page == encoded and index['pages'][i] == cid and
                        len(value) == min(size, index['size']-i*size)):
                    return
        require(False, D.REFUSED_RECEIPT)
    raw = value if kind == 'productive-mask' else cbor.encode(value)
    require(type(raw) is bytes, D.REFUSED_BINDING)
    cid = ids.cid(raw)
    for cert, work, _ in sources(run, rows, batch_services=batch_services):
        if kind == 'productive-work-evidence':
            if S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work) == raw:
                return
            continue
        if dict(cid=cid, record=kind) not in cbor.decode(cert['dependencies']):
            continue
        if kind == INDEX:
            require(raw == cert['index'], D.REFUSED_DIGEST)
        elif kind == INPUTS:
            from mesh.runtime.fleet_native_faa_origin import validate as validate_origin
            require(type(value) is dict and set(value) == {'v','origins'} and type(value['v']) is int
                    and value['v'] == 1 and type(value['origins']) is list and value['origins']
                    and cid == work['assignment_cid'], D.REFUSED_BINDING)
            for origin in value['origins']:
                validate_origin(origin)
            require(value['origins'][-1]['sequence'] == work['capture_seq'] and
                    sum(o['actual_tokens'] for o in value['origins']) == work['productive_unmasked_tokens']
                    and sum(o['input_tokens'] for o in value['origins']) == work['input_tokens'],
                    D.REFUSED_DIGEST)
        elif kind == 'productive-mask':
            require(cid == work['measurement_cid'] and len(raw) == work['input_tokens']
                    and set(raw) <= {0,1} and sum(raw) == work['productive_unmasked_tokens'], D.REFUSED_DIGEST)
        elif kind == 'native-faa-grant':
            from mesh.data.grants import RANGE, validate_range_binding, validate_range_record
            grant = RANGE.decode(raw)
            validate_range_record(grant)
            validate_range_binding(grant, run)
            require((grant['participant_id'], grant['incarnation']) == (work['participant_id'], work['incarnation']),
                    D.REFUSED_BINDING)
        elif kind == 'native-faa-terminal':
            from mesh.control import txn as T
            if type(value) is dict and 'q' in value:
                receipts = [S.OPERATION_RECEIPT.decode(raw)]
            else:
                receipts = [S.OPERATION_RECEIPT.decode(entry['receipt']) for entry in T.decode_archive_page(raw)]
            require(any(r['q'].startswith('complete.') and S.binding_of(r) == S.binding_of(run)
                        and r['result'] == 'OK' for r in receipts), D.REFUSED_RECEIPT)
        else:
            require(False, D.REFUSED_BINDING)
        return
    require(False, D.REFUSED_RECEIPT)


def packet_vectors(accepted, fetch):
    """Resolve physical edges only from the signed head's exact immutable work certificates."""
    bundle = S.HEAD_BUNDLE.decode(fetch(accepted.head['head_bundle_cid']))
    combined = cbor.decode(fetch(bundle['snapshot_cid']))
    S.snapshot_bytes(combined)
    require(len(combined) == bundle['snapshot_count'], D.REFUSED_DIGEST)
    result = {}
    for cert, work, index in sources(accepted.run_object, combined):
        edges = [e['cid'] for e in cbor.decode(cert['dependencies'])
                 if e != {'cid': work['payload_cid'], 'record': 'faa-packet-data'}]
        result[work['dependencies']] = (cert['dependencies'], tuple(edges + index['source_pages']))
    return result
