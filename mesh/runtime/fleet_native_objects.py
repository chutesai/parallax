"""CID membership in an explicitly committed native preparation inventory.

256 immutable buckets bound lookup without adding hundreds of thousands of
leaves to a control head. A staged blob outside this tree remains refused.
Nothing here supplies state publication receipts, owner fit, or install rights.
"""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


MAX_BYTES = 80 << 30
MAX_OBJECTS = 256000


def prefix(cid):
    require(ids.is_cid(cid),D.REFUSED_BINDING)
    return cid[len(ids.CID_PREFIX)]


def checked(fetch,cid):
    raw = fetch(cid)
    require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid,
            D.REFUSED_DIGEST)
    return raw


def build(objects,put):
    require(len(objects) <= MAX_OBJECTS, D.REFUSED_LIMIT)
    by_prefix = {}
    total = 0
    for cid, size in objects.items():
        p = prefix(cid)
        require(type(size) is int and 0 < size <= S.BULK_BYTES, D.REFUSED_BINDING)
        total += size
        require(total <= MAX_BYTES, D.REFUSED_LIMIT)
        by_prefix.setdefault(p, []).append((cid, size))
    buckets = []
    for p, entries in sorted(by_prefix.items()):
        entries.sort()
        rows = [dict(cid=cid, size=size) for cid, size in entries]
        raw = cbor.encode(rows)
        require(len(raw) <= S.BULK_BYTES,D.REFUSED_LIMIT)
        cid = put(raw)
        require(ids.cid(raw) == cid,D.REFUSED_DIGEST)
        buckets.append(dict(prefix=p,cid=cid,count=len(rows),byte_length=sum(r['size'] for r in rows)))
    raw = cbor.encode(dict(v=1,kind='native-object-index',count=len(objects),
        byte_length=total,buckets=buckets))
    cid = put(raw)
    require(len(raw) <= S.CONTROL_BYTES and ids.cid(raw) == cid,D.REFUSED_DIGEST)
    return cid


def index(fetch,cid):
    raw = checked(fetch,cid)
    require(len(raw) <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
    row = cbor.decode(raw)
    require(type(row) is dict and set(row) == {'v','kind','count','byte_length','buckets'} and
        type(row['v']) is int and row['v'] == 1 and row['kind'] == 'native-object-index' and
        type(row['count']) is int and 0 <= row['count'] <= MAX_OBJECTS and
        type(row['byte_length']) is int and 0 <= row['byte_length'] <= MAX_BYTES and
        type(row['buckets']) is list and len(row['buckets']) <= 256,D.REFUSED_BINDING)
    previous = -1
    for b in row['buckets']:
        require(type(b) is dict and set(b) == {'prefix','cid','count','byte_length'} and
            type(b['prefix']) is int and previous < b['prefix'] < 256 and ids.is_cid(b['cid']) and
            type(b['count']) is int and 0 < b['count'] <= MAX_OBJECTS and
            type(b['byte_length']) is int and 0 < b['byte_length'] <= MAX_BYTES,D.REFUSED_BINDING)
        previous = b['prefix']
    require(sum(b['count'] for b in row['buckets']) == row['count'] and
        sum(b['byte_length'] for b in row['buckets']) == row['byte_length'],D.REFUSED_DIGEST)
    return row


def bucket(fetch,b):
    rows = cbor.decode(checked(fetch,b['cid']))
    require(type(rows) is list and len(rows) == b['count'],D.REFUSED_BINDING)
    previous = b''
    for r in rows:
        require(type(r) is dict and set(r) == {'cid','size'} and ids.is_cid(r['cid']) and
            previous < r['cid'] and prefix(r['cid']) == b['prefix'] and
            type(r['size']) is int and 0 < r['size'] <= S.BULK_BYTES,D.REFUSED_BINDING)
        previous = r['cid']
    require(sum(r['size'] for r in rows) == b['byte_length'],D.REFUSED_DIGEST)
    return rows


def read_member(fetch,index_cid,cid):
    row = index(fetch,index_cid)
    if cid == index_cid:
        return checked(fetch,cid)
    for b in row['buckets']:
        if cid == b['cid']:
            bucket(fetch,b)
            return checked(fetch,cid)
    for b in row['buckets']:
        if b['prefix'] != prefix(cid):continue
        for r in bucket(fetch,b):
            if r['cid'] == cid:
                raw = checked(fetch,cid)
                require(len(raw) == r['size'],D.REFUSED_DIGEST)
                return raw
    return None


def walk(fetch,index_cid, *, verified_sizes=None, members_out=None):
    row = index(fetch,index_cid)
    if members_out is not None:
        members_out.add(index_cid)
    yield index_cid,checked(fetch,index_cid)
    for b in row['buckets']:
        rows = bucket(fetch,b)
        if members_out is not None:
            members_out.add(b['cid'])
        yield b['cid'],checked(fetch,b['cid'])
        for r in rows:
            cid = r['cid']
            if members_out is not None:
                members_out.add(cid)
            if verified_sizes is not None and cid in verified_sizes:
                require(verified_sizes[cid] == r['size'],D.REFUSED_DIGEST)
                continue
            raw = checked(fetch,cid)
            require(len(raw) == r['size'],D.REFUSED_DIGEST)
            if verified_sizes is not None:
                verified_sizes[cid] = len(raw)
            yield cid,raw
