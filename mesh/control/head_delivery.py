"""Bounded delivery of original head envelopes and closure to relay disks.

These bytes confer no authority. The sole heads transaction creates them with
the head body; receivers still run the ordinary persistent HeadAcceptor. Pages
respect the control-value cap. State-page bodies use the existing native B4.5
CID follow-ups; metadata still fits the one MiB inline cap. No trainer reads
this namespace.
"""
from copy import deepcopy
import zlib
from mesh.control import schema as S, txn as T
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

MAX_BYTES = 1 << 20
MAX_PAGES = 32
MAX_FOLLOWUPS = 64


def key(seq):
    return f"heads/delivery/{seq}"


def signed(body, seed):
    head = envelope.sign("control-head", body, seed)
    h = S.CONTROL_HEAD.decode(body)
    pointer = envelope.sign("head-pointer", S.HEAD_POINTER.encode(dict(v=1,
        **S.binding_of(h), lineage_generation=h["lineage_generation"], seq=h["seq"],
        head_cid=ids.cid(head), time_unix_ms=h["time_unix_ms"])), seed)
    return head, pointer


def _pack(doc, inline_limit):
    raw = cbor.encode(doc)
    if len(raw) <= inline_limit or len(raw) > MAX_BYTES:
        return raw
    # Transport only: the FULL original document must still fit the same
    # uncompressed cap. No signed bytes, trust metadata or source guard is
    # omitted to fit the remaining operations of the original head CAS.
    packed = cbor.encode(dict(v=3, codec='zlib', raw_cid=ids.cid(raw),
        raw_bytes=len(raw), payload=zlib.compress(raw, level=6)))
    return packed if len(packed) < len(raw) else raw


def _pack_if_possible(doc, inline_limit):
    # The packer can compress only a complete canonical document of at most
    # MAX_BYTES. The immutable payloads alone are a lower bound on that
    # length. Preserve the original encoder checks for every other input.
    blobs = doc['blobs']
    if all(type(data) is bytes for _, data in blobs) and sum(len(data) for _, data in blobs) > MAX_BYTES:
        return None
    return _pack(doc, inline_limit)


def _unpack(raw):
    doc = cbor.decode(raw, max_size=MAX_BYTES)
    if not isinstance(doc, dict) or doc.get('v') != 3:
        return doc
    if (set(doc) != {'v', 'codec', 'raw_cid', 'raw_bytes', 'payload'}
            or type(doc['v']) is not int or doc['codec'] != 'zlib'
            or not ids.is_cid(doc['raw_cid']) or type(doc['raw_bytes']) is not int
            or not 0 < doc['raw_bytes'] <= MAX_BYTES or type(doc['payload']) is not bytes):
        raise DynError(D.RECORD_REJECTED, 'invalid compressed head delivery')
    decoder = zlib.decompressobj()
    try:
        # Never flush an unbounded stream. One extra byte detects a forged
        # declared length; EOF/tails reject truncation and concatenation.
        original = decoder.decompress(doc['payload'], doc['raw_bytes'] + 1)
    except zlib.error as exc:
        raise DynError(D.REFUSED_DIGEST, 'corrupt compressed head delivery') from exc
    if (len(original) != doc['raw_bytes'] or not decoder.eof
            or decoder.unused_data or decoder.unconsumed_tail or ids.cid(original) != doc['raw_cid']):
        raise DynError(D.REFUSED_DIGEST, 'compressed head delivery length/CID differs')
    value = cbor.decode(original, max_size=MAX_BYTES)
    if not isinstance(value, dict) or type(value.get('v')) is not int or value['v'] not in (1, 2, 5):
        raise DynError(D.RECORD_REJECTED, 'compressed head delivery must contain one original document')
    return value


def _snapshot_rows(value):
    return (type(value) is list and bool(value) and all(type(row) is dict
        and set(row)=={'domain','partition','k','row'}
        and all(type(row[k]) is str for k in ('domain','partition','k'))
        and type(row['row']) is bytes for row in value))


def _pack_shared_rows(doc,inline_limit):
    """Lossless inline row sharing; original snapshots keep their exact CIDs.

    Historical snapshots repeat large inventories beyond zlib's window. Their
    canonical rows can occur once in ONE bounded transport document, with
    ordered references rebuilding every original snapshot. This moves no
    metadata to follow-ups and caches no source/signature/authority result.
    """
    direct,snapshots,dictionary=[],[],set()
    for cid,raw in doc['blobs']:
        try:value=cbor.decode(raw,max_size=MAX_BYTES)
        except (ValueError,TypeError):value=None
        if not _snapshot_rows(value):
            direct.append([cid,raw]);continue
        rows=[cbor.encode(row) for row in value]
        if len(rows)!=len(set(rows)):return None
        snapshots.append((cid,rows));dictionary.update(rows)
    if (len(snapshots)<2 or not 0<len(dictionary)<=4096
            or len(dictionary)==sum(len(rows) for _,rows in snapshots)):return None
    rows=sorted(dictionary)
    positions={raw:n for n,raw in enumerate(rows)}
    shared=dict(v=5,head=doc['head'],pointer=doc['pointer'],blobs=direct,rows=rows,
        snapshots=[[cid,[positions[raw] for raw in values]] for cid,values in snapshots])
    if doc.get('omitted'):shared['omitted']=doc['omitted']
    raw=cbor.encode(shared)
    if len(raw)>MAX_BYTES:return None
    return _pack(shared,inline_limit)


def _expand_shared_rows(doc):
    def require(ok,why):
        if not ok:raise DynError(D.RECORD_REJECTED,why)
    require(set(doc) in ({'v','head','pointer','blobs','rows','snapshots'},
        {'v','head','pointer','blobs','rows','snapshots','omitted'}), 'invalid shared-row fields')
    rows,snapshots=doc['rows'],doc['snapshots']
    require(type(rows) is list and 0<len(rows)<=4096
        and all(type(raw) is bytes and 0<len(raw)<=MAX_BYTES for raw in rows), 'invalid shared rows')
    require(rows==sorted(set(rows)), 'shared rows not unique and ordered')
    for raw in rows:
        try:value=cbor.decode(raw,max_size=MAX_BYTES)
        except (ValueError,TypeError):raise DynError(D.RECORD_REJECTED,'invalid canonical source row') from None
        require(_snapshot_rows([value]), 'invalid canonical source row')
    require(type(snapshots) is list and 1<len(snapshots)<=4096
        and all(type(s) is list and len(s)==2 and ids.is_cid(s[0]) for s in snapshots),
        'invalid shared snapshots')
    require([s[0] for s in snapshots]==sorted({s[0] for s in snapshots}), 'shared snapshots not unique and ordered')
    require(type(doc['blobs']) is list and len(doc['blobs'])+len(snapshots)<=4096
        and all(type(b) is list and len(b)==2 and ids.is_cid(b[0]) and type(b[1]) is bytes
            and len(b[1])<=MAX_BYTES for b in doc['blobs']), 'invalid inline inventory')
    blobs=list(doc['blobs']);used=set();total=sum(len(b[1]) for b in blobs)
    for cid,refs in snapshots:
        require(type(refs) is list and 0<len(refs)<=4096
            and all(type(n) is int and 0<=n<len(rows) for n in refs)
            and len(refs)==len(set(refs)), 'invalid source row references')
        header=cbor._head(4,len(refs))
        size=len(header)+sum(len(rows[n]) for n in refs)
        require(size<=MAX_BYTES, 'reconstructed snapshot exceeds original object cap')
        total+=size
        require(total<=MAX_PAGES*MAX_BYTES, 'shared inventory exceeds original document bounds')
        raw=header+b''.join(rows[n] for n in refs)
        if ids.cid(raw)!=cid:raise DynError(D.REFUSED_DIGEST,'reconstructed original snapshot CID differs')
        used.update(refs);blobs.append([cid,raw])
    require(used==set(range(len(rows))), 'unused shared row')
    result=dict(v=1,head=doc['head'],pointer=doc['pointer'],blobs=sorted(blobs))
    if 'omitted' in doc:
        require(type(doc['omitted']) is list and 0<len(doc['omitted'])<=MAX_FOLLOWUPS, 'invalid original follow-ups')
        result.update(v=2,omitted=doc['omitted'])
    require(len(cbor.encode(result))<=MAX_PAGES*MAX_BYTES, 'expanded inventory exceeds original document bounds')
    return result



def _pack_segments(doc):
    """Keep every metadata byte inline as bounded original documents.

    A batch may cite a prior full snapshot as well as the current snapshot.
    Each original document, its compression/decompression, the outer wire
    document and the COMPLETE head CAS retain their existing caps. No source
    metadata becomes a follow-up and no trust predicate is omitted.
    """
    segments=[]
    def empty(first):
        part=dict(v=1,head=doc['head'],pointer=doc['pointer'],blobs=[])
        if first and doc.get('omitted'):
            part.update(v=2,omitted=doc['omitted'])
        return part
    part = empty(True)
    # The empty map representation already includes one byte for the empty
    # blobs array. Replace only that header as its canonical count grows.
    base_size = len(cbor.encode(part)) - 1
    row_bytes = 0
    for entry in doc['blobs']:
        entry_size = len(cbor.encode(entry))
        count_size = len(cbor._head(4, len(part['blobs']) + 1))
        if base_size + count_size + row_bytes + entry_size > MAX_BYTES:
            if not part['blobs']:
                raise DynError(D.REFUSED_LIMIT, 'one original delivery object exceeds document cap')
            segments.append(_pack(part, 1))
            if len(segments) >= MAX_PAGES:
                raise DynError(D.REFUSED_LIMIT, 'too many original delivery documents')
            part = empty(False)
            base_size = len(cbor.encode(part)) - 1
            row_bytes = 0
            if base_size + 1 + entry_size > MAX_BYTES:
                raise DynError(D.REFUSED_LIMIT, 'one original delivery object exceeds document cap')
        part['blobs'].append(entry)
        row_bytes += entry_size
    segments.append(_pack(part,1))
    return cbor.encode(dict(v=4,segments=segments))


def _merge_segments(doc):
    if (set(doc)!={'v','segments'} or type(doc['v'])is not int
            or type(doc['segments'])is not list or not 1<len(doc['segments'])<=MAX_PAGES
            or any(type(raw)is not bytes or not 0<len(raw)<=MAX_BYTES for raw in doc['segments'])):
        raise DynError(D.RECORD_REJECTED,'invalid bounded delivery documents')
    merged=None
    omitted_values=[]
    for raw in doc['segments']:
        part=_unpack(raw)  # SAME one-MiB raw/CID/EOF/tail decoder; no nesting.
        if (type(part)is not dict or type(part.get('v'))is not int or part['v']not in (1,2)
                or set(part)!=({'v','head','pointer','blobs'}|({'omitted'}if part['v']==2 else set()))
                or type(part['head'])is not bytes or type(part['pointer'])is not bytes
                or type(part['blobs'])is not list or not part['blobs']
                or part['v']==2 and (type(part['omitted'])is not list
                    or not 0<len(part['omitted'])<=MAX_FOLLOWUPS)):
            raise DynError(D.RECORD_REJECTED,'invalid original bounded delivery document')
        if merged is None:merged=dict(v=1,head=part['head'],pointer=part['pointer'],blobs=[])
        if (part['head'],part['pointer'])!=(merged['head'],merged['pointer']):
            raise DynError(D.REFUSED_BINDING,'bounded delivery documents name different heads')
        merged['blobs'].extend(part['blobs'])
        omitted_values.extend(part.get('omitted',[]))
        if len(merged['blobs'])>4096 or len(omitted_values)>MAX_FOLLOWUPS:
            raise DynError(D.REFUSED_LIMIT,'bounded delivery inventory exceeds original cap')
    if omitted_values:merged.update(v=2,omitted=omitted_values)
    return merged

def _sectioned(head, pointer, closure, base, run_id, inline_limit):
    """Index and pages of a sectioned delivery (head_sections), or None for the classic document."""
    from . import head_sections
    doc = head_sections.build(head, pointer, closure, base)
    if doc is None:
        return None
    raw = cbor.encode(doc)
    cap = T.value_cap(run_id)
    if len(raw) > inline_limit or (len(raw)+cap-1)//cap > MAX_PAGES:
        return None        # what changed does not fit inline: the classic document and its follow-ups
    pages = [raw[n:n+cap] for n in range(0, len(raw), cap)]
    return cbor.encode(dict(v=1, cid=ids.cid(raw), byte_len=len(raw),
        pages=[ids.cid(page) for page in pages])), pages


def objects(body, closure, seed, run_id, *, inline_limit=MAX_BYTES, base=None):
    """Deterministic transport bytes of the durable pending operation.

    ``base`` (only under a sealed ``relay_tier_policy.head_sections``, see head_sections.build): the
    delivery of the predecessor head; the document then carries only what changed since. ``base["used"]``
    says afterwards whether the sectioned document was written. None: the classic document, as always.
    """
    if type(inline_limit) is not int or not 0 < inline_limit <= MAX_BYTES:
        raise DynError(D.REFUSED_LIMIT, 'head delivery inline budget')
    head, pointer = signed(body, seed)
    for cid, raw in closure.items():
        if ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST, "head delivery closure CID differs")
    if base is not None:
        base["used"] = False
        sectioned = _sectioned(head, pointer, closure, base, run_id, inline_limit)
        if sectioned is not None:
            base["used"] = True
            return sectioned
    doc = dict(v=1, head=head, pointer=pointer,
        blobs=[[cid, data] for cid, data in sorted(closure.items())])
    raw = _pack_if_possible(doc, inline_limit)
    if raw is None or len(raw) > inline_limit:
        # Only signed state pages can move out of this transaction. Every
        # run can losslessly segment the metadata that must remain inline.
        candidates = _page_cids(doc)
        blobs = dict(doc['blobs'])
        if not candidates <= blobs.keys():
            raise DynError(D.RETRY_UNAVAILABLE, 'declared delivery page unavailable')
        if any(not 0 < len(blobs[cid]) <= S.BULK_BYTES for cid in candidates):
            raise DynError(D.REFUSED_LIMIT, 'delivery page body exceeds existing bulk cap')
        removed = []
        for cid in sorted(candidates, key=lambda c: (-len(blobs[c]), c))[:MAX_FOLLOWUPS]:
            removed.append([cid, len(blobs.pop(cid))])
            doc = dict(v=2, head=head, pointer=pointer,
                blobs=[[c, b] for c, b in sorted(blobs.items())], omitted=sorted(removed))
            raw = _pack_if_possible(doc, inline_limit)
            if raw is not None and len(raw) <= inline_limit:
                break
        if raw is None:
            # Only the final irreducible document needs its full encoding
            # for metadata segmentation or the original size refusal.
            raw = _pack(doc, inline_limit)
        if len(raw)>inline_limit and not candidates.intersection(blobs):
            # All approved state bodies are already follow-ups. Required
            # metadata remains inline, split into independently bounded
            # original documents instead of enlarging one decoder's cap.
            raw=_pack_segments(doc)
            if len(raw)>inline_limit:
                shared=_pack_shared_rows(doc,inline_limit)
                if shared is not None and len(shared)<len(raw):raw=shared
    cap = T.value_cap(run_id)
    if len(raw) > inline_limit or (len(raw)+cap-1)//cap > MAX_PAGES:
        raise DynError(D.REFUSED_LIMIT,
            f'head delivery exceeds bounded inline closure: bytes={len(raw)} limit={inline_limit}')
    pages = [raw[n:n+cap] for n in range(0, len(raw), cap)]
    index = cbor.encode(dict(v=1, cid=ids.cid(raw), byte_len=len(raw),
        pages=[ids.cid(page) for page in pages]))
    return index, pages


def _page_cids(doc):
    """Transport selection only; the receiver still authenticates the head."""
    h = S.CONTROL_HEAD.decode(envelope.open_envelope(doc['head'])['body'])
    blobs = dict(doc['blobs'])
    def blob(cid):
        raw = blobs.get(cid)
        if raw is None:
            raise DynError(D.RETRY_UNAVAILABLE, 'delivery metadata unavailable')
        return raw
    ro = S.RUN_OBJECTS.decode(envelope.open_envelope(blob(h['run_object_cid']))['body'])
    bundle = S.HEAD_BUNDLE.decode(blob(h['head_bundle_cid']))
    deps = cbor.decode(blob(bundle['dependency_vector_cid']))
    S.dependency_vector_bytes(deps)
    if 'state_paging' not in ro:
        return set()
    if ro.get('state_paging') not in (S.CPU_STATE_PAGING,S.CPU_SHARED_STATE_PAGING,S.CPU_BULK_STATE_PAGING):
        if type(ro.get('state_paging')) is dict and ro['state_paging'].get('v') == 4:
            from mesh.control.native_state_policy import validate
            validate(ro['state_paging'],ro)
        else:
            raise DynError(D.REFUSED_LIMIT, 'head delivery needs signed state paging policy')
    eligible = {'block-state-page'}
    if 'native_exports_cid' in ro:
        from mesh.runtime.fleet_native_artifacts import RECORD as NATIVE_RANK_EXPORT_RECORD
        eligible.add(NATIVE_RANK_EXPORT_RECORD)
    return {d['cid'] for d in deps if d['record'] in eligible}


def omitted(doc):
    values = dict(doc.get('omitted', []))
    if values and not values.keys() <= _page_cids(doc):
        raise DynError(D.REFUSED_BINDING, 'omitted body is not a cited state page')
    return values


def index(raw):
    value = cbor.decode(raw)
    if (not isinstance(value, dict) or set(value) != {"v", "cid", "byte_len", "pages"}
            or type(value["v"]) is not int or value["v"] != 1
            or not ids.is_cid(value["cid"]) or type(value["byte_len"]) is not int
            or not 0 < value["byte_len"] <= MAX_BYTES
            or type(value["pages"]) is not list or not 0 < len(value["pages"]) <= MAX_PAGES
            or any(not ids.is_cid(cid) for cid in value["pages"])):
        raise DynError(D.RECORD_REJECTED, "invalid head delivery index")
    return value


def add(tx, body, closure, seed, *, finalize, base=None):
    """Pack against the COMPLETE original request, including its final receipt.

    Only signed-policy state pages can become existing CID follow-ups. Every
    trust/source byte, compare, receipt, cap and original head remains intact.
    """
    seq = S.CONTROL_HEAD.decode(body)["seq"]
    limit = min(MAX_BYTES,T.request_cap(tx.p.run_id))
    for _ in range(MAX_FOLLOWUPS+2):
        raw, pages = objects(body, closure, seed, tx.p.run_id,inline_limit=limit,base=base)
        candidate = deepcopy(tx)
        candidate.absent(key(seq)).put(key(seq), raw)
        for n, page in enumerate(pages):
            suffix = f"{key(seq)}/{n}"
            candidate.absent(suffix).put(suffix,page)
        finalize(candidate)
        excess = candidate.request_bytes()-T.request_cap(tx.p.run_id)
        excess_ops = candidate.op_count-candidate.max_ops
        if excess <= 0 and excess_ops <= 0:
            candidate.check_budget()
            return candidate
        # Each inline page consumes Z(page) AND Put(page). A closure can fit
        # the byte budget but exhaust operations once its real source guards
        # are present. Feed the COMPLETE original operation budget back into
        # the same approved state-page/CID-followup selection. No predicate,
        # metadata, signature, receipt or limit is removed or widened.
        next_limit = index(raw)['byte_len']-max(0,excess)
        if excess_ops > 0:
            page_count = len(pages)-(excess_ops+1)//2
            next_limit = min(next_limit,page_count*T.value_cap(tx.p.run_id))
        limit = min(limit-1,next_limit)
        if limit <= 0:
            break
    raise DynError(D.REFUSED_LIMIT,'head delivery cannot fit complete original transaction')


def read(store, partition, seq, revision, *, local=None, have_seq=None):
    """The delivery document of head ``seq``: ``{v: 1 or 2, head, pointer, blobs[, omitted]}``.

    A sectioned delivery (sealed ``relay_tier_policy.head_sections``) is returned as a classic document:
    with ``local`` (content id -> bytes or None) and ``have_seq`` equal to the sequence the delivery is
    based on, only what this head delivers, rebuilt from the caller's own blobs; otherwise expanded from
    the deliveries back to the last full one.
    """
    doc = _document(store, partition, seq, revision)
    if isinstance(doc, dict) and doc.get('v') == 6:
        from . import head_sections

        def earlier(at):
            found = _document(store, partition, at, revision)
            return found if isinstance(found, dict) and found.get('v') == 6 else _validated(found)
        doc = head_sections.resolve(doc, seq, read_document=earlier, local=local, have_seq=have_seq,
            page_cids=_page_cids)
    return _validated(doc)


def read_own(store, partition, seq, revision, *, local):
    """``(document, kind)``: what the delivery of head ``seq`` carries by itself.

    ``kind`` is ``"full"`` for a classic delivery (the whole closure). A sectioned one
    (head_sections.delivered) lists its own new blobs and the blobs rebuilt from ``local`` (content id ->
    bytes or None): ``"sectioned"`` when all were rebuilt, ``"partial"`` when a base was not in ``local``.
    No earlier delivery is read. For a relay catching up over intermediate heads.
    """
    doc = _document(store, partition, seq, revision)
    if isinstance(doc, dict) and doc.get('v') == 6:
        from . import head_sections
        doc, complete = head_sections.delivered(doc, seq, local)
        return _validated(doc), ('sectioned' if complete else 'partial')
    return _validated(doc), 'full'


def _document(store, partition, seq, revision):
    row, index_revision = store.get(partition.key(key(seq)), revision=revision)
    if row is None:
        raise DynError(D.RETRY_UNAVAILABLE, "original head delivery unavailable")
    manifest = index(row.value)
    cut = revision or index_revision
    keys = [partition.key(f"{key(seq)}/{n}") for n in range(len(manifest["pages"]))]
    batch_read = getattr(store, "get_many", None)
    if batch_read is None or len(keys) == 1:
        pages = {k: store.get(k, revision=cut)[0] for k in keys}
    else:
        pages = {}
        cap = T.Txn(partition).max_ops
        for offset in range(0, len(keys), cap):
            group = keys[offset:offset + cap]
            found, selected = batch_read(group, revision=cut)
            if selected != cut:
                raise DynError(D.RETRY_UNAVAILABLE, "head delivery page revision differs")
            pages.update(found)
    chunks = []
    for page_key, cid in zip(keys, manifest["pages"]):
        page = pages.get(page_key)
        if page is None:
            raise DynError(D.RETRY_UNAVAILABLE, "head delivery page unavailable")
        if len(page.value) > T.value_cap(partition.run_id) or ids.cid(page.value) != cid:
            raise DynError(D.REFUSED_DIGEST, "head delivery page differs")
        chunks.append(page.value)
    raw = b"".join(chunks)
    if len(raw) != manifest["byte_len"] or ids.cid(raw) != manifest["cid"]:
        raise DynError(D.REFUSED_DIGEST, "head delivery bytes differ")
    doc = _unpack(raw)
    if isinstance(doc,dict) and doc.get('v')==4:
        doc=_merge_segments(doc)
    elif isinstance(doc,dict) and doc.get('v')==5:
        doc=_expand_shared_rows(doc)
    return doc


def _validated(doc):
    if (not isinstance(doc, dict) or type(doc.get('v')) is not int
            or doc['v'] not in (1, 2)
            or set(doc) != ({"v", "head", "pointer", "blobs"}
                | ({'omitted'} if doc['v'] == 2 else set()))
            or type(doc["head"]) is not bytes or type(doc["pointer"]) is not bytes
            or type(doc["blobs"]) is not list or len(doc["blobs"]) > 4096):
        raise DynError(D.RECORD_REJECTED, "invalid original head delivery")
    seen = set()
    for entry in doc["blobs"]:
        if (type(entry) is not list or len(entry) != 2 or not ids.is_cid(entry[0])
                or type(entry[1]) is not bytes or ids.cid(entry[1]) != entry[0]
                or entry[0] in seen):
            raise DynError(D.REFUSED_DIGEST, "invalid head delivery closure entry")
        seen.add(entry[0])
    if doc['v'] == 2:
        if type(doc['omitted']) is not list or not 0 < len(doc['omitted']) <= MAX_FOLLOWUPS:
            raise DynError(D.RECORD_REJECTED, 'invalid omitted body inventory')
        previous = None
        for entry in doc['omitted']:
            if (type(entry) is not list or len(entry) != 2 or not ids.is_cid(entry[0])
                    or type(entry[1]) is not int or not 0 < entry[1] <= S.BULK_BYTES
                    or entry[0] in seen or previous is not None and entry[0] <= previous):
                raise DynError(D.REFUSED_DIGEST, 'invalid omitted body entry')
            previous = entry[0]
            seen.add(entry[0])
        omitted(doc)
    return doc
