"""Bounded recipient reads; only immutable bytes share an original source cut.

V3 reads an initializer prefix, v4 an accepted predecessor prefix. Each request
repeats the existing qualification, signatures, receipts and closing fences.
Scalar routes remain unchanged. A prefix always fits the original bulk frame;
the next request independently authenticates its own current source.
"""
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


MAX_GROUP = 32


def read(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_artifacts import ROOT_BYTES, SLICE_BYTES, source_slice, payload_size
    from mesh.runtime.fleet_native_worker_source import _context, _close
    require(type(body) is dict and set(body) == {'v', 'original', 'requests'} and
        type(body['v']) is int and body['v'] in (3, 4) and type(body['requests']) is list and
        0 < len(body['requests']) <= MAX_GROUP, D.REFUSED_BINDING)
    requests = body['requests']
    checkpoint = body['v'] == 4
    seen = set()
    for row in requests:
        require(type(row) is dict and set(row) == ({'cid'} if checkpoint else {'cid', 'offset'}) and
            ids.is_cid(row['cid']) and (checkpoint or type(row['offset']) is int and
                row['offset'] >= 0 and row['offset'] % SLICE_BYTES == 0), D.REFUSED_BINDING)
        key = row['cid'] if checkpoint else (row['cid'], row['offset'])
        require(key not in seen, D.REFUSED_BINDING)
        seen.add(key)
    if checkpoint:
        from mesh.runtime.fleet_native_job_transport import _received
        from mesh.control.native_predecessor import accepted
        from mesh.control.native_checkpoint_source import read_manifest, PART_BYTES
        from mesh.runtime.fleet_native_checkpoint_source import part_sizes, read_scope
        job, _, origin, remote, _ = _received(fleet, body['original'], deadline=deadline, cancel=cancel)
        prior = accepted(remote, job)
        require(prior is not None, D.REFUSED_PREDECESSOR)
        from mesh.runtime.fleet_native_worker_checkpoint import group, reader
        read_part = reader(fleet, body['original'], origin, remote)
        locator = prior['value']['manifest_locator']
        with read_scope():
            sizes = {part:min(PART_BYTES, locator['size']-i*PART_BYTES)
                for i, part in enumerate(locator['parts'])}
            if any(row['cid'] not in sizes for row in requests):
                raw = read_manifest(locator, read_part, remote.budget.check)
                sizes.update(part_sizes(raw, remote._run, read_part, remote.budget.check))
            require(all(row['cid'] in sizes for row in requests), D.REFUSED_PREDECESSOR)
            def size(row):return sizes[row['cid']]
            cids = _prefix(requests, size, lambda row: row['cid'], remote.budget.check, ROOT_BYTES)
            values = group(fleet, body['original'], origin, remote, cids, sizes)
            parts = [dict(v=2, cid=cid, raw=values[cid], predecessor=ids.cid(prior['raw'])) for cid in cids]
        source = ids.cid(prior['raw'])
    else:
        from mesh.runtime.fleet_native_payloads import table
        _, origin, remote, export = _context(fleet, body['original'], deadline=deadline, cancel=cancel)
        source = body['original']['source']
        special = {source, origin._run['native_exports_cid'], origin._run['capability_limits']}
        payloads = table(export, remote.blob)
        metadata = export.get('payload_index')
        sizes = {}
        # Authenticate every requested name/bound before fetching any payload,
        # including names beyond the returned prefix.
        for row in requests:
            remote.budget.check()
            cid = row['cid']
            if cid in special:sizes[cid] = len(remote.blob(cid))
            elif metadata is not None and cid == metadata['cid']:sizes[cid] = metadata['size']
            else:
                require(cid in payloads, D.REFUSED_BINDING)
                sizes[cid] = payload_size(dict(export, payloads=payloads), cid)
            require(row['offset'] < sizes[cid], D.REFUSED_BINDING)
        def size(row):return min(SLICE_BYTES, sizes[row['cid']]-row['offset'])
        def fetch(row):
            if row['cid'] in special:
                raw = remote.blob(row['cid'])
                require(type(raw) is bytes and ids.cid(raw) == row['cid'] and len(raw) == sizes[row['cid']],
                    D.REFUSED_DIGEST)
                return dict(cid=row['cid'], offset=row['offset'], size=len(raw), source=source,
                    raw=raw[row['offset']:row['offset']+SLICE_BYTES])
            return source_slice(remote, export, dict(source=source, **row))
        parts = _prefix(requests, size, fetch, remote.budget.check, ROOT_BYTES)
    result = dict(v=body['v'], source=source, parts=parts)
    require(len(cbor.encode(result)) <= ROOT_BYTES, D.REFUSED_LIMIT)
    _close(fleet, remote, origin)
    return result


def _prefix(requests, size, fetch, boundary, limit):
    parts, charge = [], 256
    for row in requests:
        boundary()
        length = size(row)
        require(type(length) is int and 0 < length <= 512 << 10, D.REFUSED_LIMIT)
        if charge+length+256 > limit:break
        parts.append(fetch(row))
        charge += length+256
    require(bool(parts), D.REFUSED_LIMIT)
    boundary()
    return parts
