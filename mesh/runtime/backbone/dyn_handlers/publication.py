"""E publication enforcement (A1 T-23/T-41, A3, A7, B3.6/B3.7).

Only quorum HeadRecords confer EVL coverage. Local SQLite rows and byte receipts
are preparation/delivery (A1-07), including after a restart. No trainer watches
or hash-router holder lookups are used here.

WIRE-2 mounts signed publication/ACK control RPCs and normalized bulk Put.
C-RC2-35 explicitly discriminates bulk reads.
"""
from __future__ import annotations

from contextlib import ExitStack

import hashlib
import logging
import re
import struct
import time
import os

from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import StoreUnavailable, Compacted
from mesh.control.projection import SOURCE_COPY
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.dyn_service import HandlerResult, StreamRequest
from mesh.discovery.records import OWN, MBOX, XFER
from typing import Callable, Mapping, Protocol, Any, runtime_checkable
from dataclasses import dataclass, replace
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

BULK_LIMIT = 1 << 20
STAGING_QUOTA = 8 << 20
STAGING_TTL_S = 10*60
# [DECISION] Conservative worst-case commit + page metadata allowance. The row
# itself is charged exactly. Poll checks actual canonical page bytes as well.
MAIL_PAGE_OVERHEAD = 4096
ZERO = bytes(32)


def require(ok, status=D.RECORD_REJECTED, message=''):
    if not ok:
        raise DynError(status, message)


def decode(raw):
    try:
        return cbor.decode(raw)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, str(exc)) from None


def check_iarray(value, fields):
    try:
        cbor.check_iarray(value, fields)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, str(exc)) from None


def vector(value, *, contributions=False):
    require(isinstance(value, list))
    for entry in value:
        require(isinstance(entry, dict) and set(entry) == {'stream_id', 'seq'})
        require(isinstance(entry['stream_id'], str) and re.fullmatch('[a-z0-9-]{1,64}', entry['stream_id']))
        require(type(entry['seq']) is int and 0 <= entry['seq'] < 1 << 64)
    check_iarray(value, ('stream_id', 'seq') if contributions else ('stream_id',))
    return {e['stream_id']: e['seq'] for e in value}


def _head_check(h):
    vector(h['consumed_vector'])
    raw = cbor.encode(h['consumed_vector'])
    require(h['consumed_vector_cid'] == ids.cid(raw) and h['consumed_vector_digest'] == ids.sha256(raw))
    require(len(h['frame_cids']) == len(h['frame_bindings']) == 1,
            message='[DECISION] Stage 1 E accepts one signed frame per block per fold')
    require(h['reset_flags'] == [], message='B3.6 Stage 1 has no reset flags')
    require(h['term'] > 0 and h['fold_seq'] > 0)


HEAD = S.Schema('expert-head', (S.F('v', S.UINT), S.F('block', S.UINT), S.F('term', S.UINT),
    S.F('fold_seq', S.UINT), S.F('frame_cids', S.ARRAY, elem=S.CID),
    S.F('chain_hash', S.DIGEST), S.F('consumed_vector', S.ARRAY, elem=S.MAP),
    S.F('consumed_vector_cid', S.CID), S.F('consumed_vector_digest', S.DIGEST),
    S.F('previous_head_digest', S.DIGEST), S.F('frame_bindings', S.ARRAY, elem=S.DIGEST),
    S.F('durability_receipts', S.CID), S.F('reset_flags', S.ARRAY, elem=S.TSTR, order='set'),
    S.F('verifier_digest', S.DIGEST, False)), validator=_head_check)
EVL_HEADER = S.Schema('evl-frame', (S.F('v', S.UINT), *S.context_fields(),
    S.F('block', S.UINT), S.F('term', S.UINT), S.F('fold_seq', S.UINT),
    S.F('payload_digest', S.DIGEST), S.F('prev_chain_hash', S.DIGEST), S.F('chain_hash', S.DIGEST)))
RECEIPT_SET = M.record('publication-receipt-set',
    'object_kind:tstr object_id:tstr attempt_id?:tstr version?:uint q?:tstr '
    'effect_input_digest:digest receipt_bytes:[bstr] replica_ids:[peer_id] failure_domains:[tstr] '
    'count:uint cid:cid state_digest:digest single_copy:bool degraded_decision_digest?:digest term:uint', context=True)
DURABILITY = M.record('publication-durability-receipt',
    'object_kind:tstr object_id:tstr attempt_id?:tstr version?:uint q?:tstr '
    'replica:peer_id failure_domain:tstr fsync:bool bytes_cid:cid readback_digest:digest effect:map', context=True)
MAIL_SIGNED = M.record('mailbox-row',
    'stream_id:tstr seq:uint producer_pid:tstr producer_inc:uint block:uint payload_cid:cid', context=True)
MAIL_ROW = S.Schema('mailbox-row-storage', (*MAIL_SIGNED.fields, S.F('producer_sig', S.BSTR)))
_MAIL_COMMIT = M.record('mailbox-commit',
    'home_id:tstr owner_pid:tstr epoch:uint stream_id:tstr durable_seq:uint row_cid:cid row_digest:digest '
    'sender_pid:tstr sender_inc:uint contribution_seq:uint block:uint term:uint grant_binding:digest '
    'base_binding:digest replicas:[peer_id] single_copy:bool receipt_set_digest:digest catalog_cid:cid catalog_digest:digest degraded:bool')
MAIL_COMMIT = S.Schema('mailbox-commit', tuple(replace(f, order='set') if f.name == 'replicas' else f
    for f in _MAIL_COMMIT.fields))
MAIL_CURSOR = M.record('mailbox-cursor',
    'stream_id:tstr seq:uint consumer_pid:tstr consumer_inc:uint term:uint source_head_digest:digest '
    'source_fold_seq:uint consumed_vector:[map] consumed_vector_cid:cid consumed_vector_digest:digest source_revision:uint')
STREAM_CATALOG = M.record('stream-catalog', 'term:uint owner_pid:tstr epoch:uint catalog_cid:cid catalog_digest:digest stream_count:uint')
CONSUMED = M.record('consumed-copy',
    'term:uint block:uint consumed_vector:[map] consumed_vector_cid:cid consumed_vector_digest:digest '
    'source_head_digest:digest source_fold_seq:uint source_revision:uint')



def frame_binding(header):
    # C-RC2-34: shared with I's verifier; precisely these six keys.
    return ids.sha256(cbor.encode({k: header[k] for k in
        ('run_genesis_id', 'run_id', 'lineage_id', 'block', 'term', 'fold_seq')}))


def encode_frame(binding, *, block, term, fold_seq, payload, prev_chain_hash, seed):
    h = dict(v=1, **S.binding_of(binding), block=block, term=term, fold_seq=fold_seq,
             payload_digest=ids.sha256(payload), prev_chain_hash=prev_chain_hash)
    h['chain_hash'] = ids.sha256(cbor.encode({k: v for k, v in h.items() if k != 'v'}))
    signed = envelope.sign('evl-frame', EVL_HEADER.encode(h), seed)
    raw = struct.pack('>I', len(signed))+signed+payload
    require(len(raw) <= BULK_LIMIT, D.RECORD_REJECTED)
    return raw


def decode_frame(raw, signer_pubkey):
    require(isinstance(raw, bytes) and 4 < len(raw) <= BULK_LIMIT, D.RECORD_REJECTED)
    size = struct.unpack('>I', raw[:4])[0]
    require(0 < size <= len(raw)-4, D.BAD_CANONICAL)
    verified = envelope.verify('evl-frame', raw[4:4+size], signer_pubkey)
    h = EVL_HEADER.validate(verified.body)
    payload = raw[4+size:]
    require(h['payload_digest'] == ids.sha256(payload), D.REFUSED_DIGEST)
    require(h['chain_hash'] == ids.sha256(cbor.encode({k: v for k, v in h.items()
        if k not in ('v', 'chain_hash')})), D.REFUSED_DIGEST)
    return h, payload


def encode_payload(model, prior, new, contributions, clock):
    # [DECISION] The dynamic payload wraps opaque model bytes with evidence and
    # the committed G sample. Frame CID/durability signatures thereby bind the
    # A1-03a evidence tuple without adding fields to B3.6.4's closed effect map.
    value = dict(model=model, prior_consumed_vector=prior, new_consumed_vector=new,
                 contribution_ids=contributions, clock=clock)
    _payload(cbor.encode(value))
    return cbor.encode(value)


def _payload(raw):
    b = decode(raw)
    require(isinstance(b, dict) and set(b) == {'model', 'prior_consumed_vector',
        'new_consumed_vector', 'contribution_ids', 'clock'})
    require(isinstance(b['model'], bytes))
    prior, new = vector(b['prior_consumed_vector']), vector(b['new_consumed_vector'])
    require(prior.keys() <= new.keys() and all(new[k] >= v for k, v in prior.items()), D.REFUSED_PREDECESSOR)
    contributions = b['contribution_ids']
    vector(contributions, contributions=True)
    for item in contributions:
        require(prior.get(item['stream_id'], 0) < item['seq'] <= new.get(item['stream_id'], -1), D.REFUSED_BINDING)
    # Every advanced prefix must have an included contribution at its new tip.
    included = {e['stream_id']: e['seq'] for e in contributions}
    require(all(v == prior.get(k, 0) or included.get(k) == v for k, v in new.items()), D.REFUSED_BINDING)
    require(isinstance(b['clock'], dict) and set(b['clock']) == {'clock_seq', 'served'}
        and all(type(v) is int and 0 <= v < 1 << 64 for v in b['clock'].values()))
    return b


def head_for_frame(frame, *, previous=None):
    # Only parses a *locally constructed* frame. Signature verification happens
    # at stage/publish/install; this builder conveys no committed authority.
    n = struct.unpack('>I', frame[:4])[0]
    h = EVL_HEADER.validate(envelope.open_envelope(frame[4:4+n])['_body'])
    b = _payload(frame[4+n:])
    raw = cbor.encode(b['new_consumed_vector'])
    return dict(v=1, block=h['block'], term=h['term'], fold_seq=h['fold_seq'],
        frame_cids=[ids.cid(frame)], frame_bindings=[frame_binding(h)], chain_hash=h['chain_hash'],
        consumed_vector=b['new_consumed_vector'], consumed_vector_cid=ids.cid(raw),
        consumed_vector_digest=ids.sha256(raw), previous_head_digest=ZERO if previous is None else ids.sha256(HEAD.encode(previous)),
        durability_receipts=ids.cid(b''), reset_flags=[])


def fold_q(pid, inc, boundary, chunk, *, partition='0'):
    return T.q_key('fold', pid, inc, boundary, 'ownership', partition, chunk)


def fold_effect(q, heads):
    return dict(q=q, entries=[dict(block=h['block'], fold_seq=h['fold_seq'],
        frame_cids_digest=ids.sha256(cbor.encode(h['frame_cids'])),
        previous_head_digest=h['previous_head_digest']) for h in heads])


def prepare_fold(disk, binding, q, heads, frames, *, seed, failure_domain, partition='0',
                 run_object=None, quota=STAGING_QUOTA, deadline=None, cancel=None,
                 state_pages=None, verified_page_cids=None):
    """A1-07/B3.6.4: fsync bytes AND index, read back, then sign a receipt.

    F/J may use disk.dyn_stage_blob for other immutable preparations. This
    helper signs only the inventoried B3.6.4 fold effect, never a head.
    """
    _check_receipt_deadline(deadline, cancel)
    require(len(heads) == len(frames) and len(heads) > 0)
    for head, frame in zip(heads, frames):
        require(head['frame_cids'] == [ids.cid(frame)], D.REFUSED_BINDING)
    from mesh.runtime import fleet_state_pages as pages
    raw = cbor.encode(frames)
    n = struct.unpack('>I', frames[0][:4])[0]
    pid = envelope.open_envelope(frames[0][4:4+n])['signer_key_id'][2:].hex()
    require(q.startswith('fold.'+pid+'.'), D.REFUSED_BINDING)
    refs = [dict(domain='ownership', key=S.rest('fold-batch', q), kind='fold',
                 q=q)]
    if verified_page_cids is not None and hasattr(disk, 'dyn_attach_staged_refs') and hasattr(disk, 'dyn_resolve_blob_paths'):
        # Already-staged multi-GiB v5 pages: attach durable attribution refs in
        # SQLite, stage evl-frame + fold, then physically read back and verify
        # every page CID/digest off-GIL before signing the durability receipt.
        _check_receipt_deadline(deadline, cancel)
        disk.dyn_attach_staged_refs(binding, verified_page_cids, participant=pid, quota=quota, refs=refs)
        values = [('evl-frame', frame) for frame in frames] + [('fold', raw)]
        _check_receipt_deadline(deadline, cancel)
        cid = disk.dyn_stage_preparations(binding, values, participant=pid, quota=quota, refs=refs)[-1]
        if verified_page_cids:
            from mesh.runtime.fleet_native_pages import verify_blob_paths_off_gil
            blob_paths = disk.dyn_resolve_blob_paths(binding, verified_page_cids)
            verify_blob_paths_off_gil(blob_paths, deadline=deadline, cancel=cancel)
    else:
        if state_pages is None:
            state_pages = {}
            def _fetch(cid):
                return disk.dyn_read_blob(binding, cid)
            if hasattr(disk, 'dyn_read_blobs_batch'):
                _fetch.read_batch = lambda cids: disk.dyn_read_blobs_batch(binding, cids)
            for head, frame in zip(heads, frames):
                size = struct.unpack('>I', frame[:4])[0]
                model = _payload(frame[4+size:])['model']
                descriptor = pages.describe(model, run_object=run_object,
                    block=head['block'], term=head['term'], fold_seq=head['fold_seq'])
                if descriptor is not None:
                    _, closure = pages.read(descriptor, _fetch,
                        run_object=run_object, deadline=deadline, cancel=cancel)
                    state_pages.update(closure)
        else:
            state_pages = dict(state_pages)
        values = [('block-state-page', value) for value in state_pages.values()]
        values += [('evl-frame', frame) for frame in frames]+[('fold', raw)]
        _check_receipt_deadline(deadline, cancel)
        # Physical readback of every state page and the fold blob runs immediately
        # below before signing the receipt, so skip redundant existing-blob readback
        # inside dyn_stage_preparations.
        cid = disk.dyn_stage_preparations(binding, values, participant=pid, quota=quota, refs=refs,
            verify_existing=False)[-1]
        if state_pages and hasattr(disk, 'dyn_read_blobs_batch'):
            _check_receipt_deadline(deadline, cancel)
            readback_pages = disk.dyn_read_blobs_batch(binding, list(state_pages))
            for page_cid, value in state_pages.items():
                _check_receipt_deadline(deadline, cancel)
                require(readback_pages.get(page_cid) == value, D.REFUSED_DIGEST)
        else:
            for page_cid, value in state_pages.items():
                _check_receipt_deadline(deadline, cancel)
                require(disk.dyn_read_blob(binding, page_cid) == value, D.REFUSED_DIGEST)
    _check_receipt_deadline(deadline, cancel)
    readback = disk.dyn_read_blob(binding, cid)
    effect = fold_effect(q, heads)
    body = dict(v=1, **S.binding_of(binding), object_kind='fold', object_id=partition, q=q,
        replica=ids.peer_id(envelope.pubkey_of_seed(seed)), failure_domain=failure_domain,
        fsync=True, bytes_cid=ids.cid(readback), readback_digest=ids.sha256(readback), effect=effect)
    encoded = DURABILITY.encode(body)
    _check_receipt_deadline(deadline, cancel)
    return envelope.sign('durability-receipt', encoded, seed)


def receipt_set(binding, q, signed, *, partition='0'):
    bodies = [envelope.open_envelope(raw)['_body'] for raw in signed]
    require(len(bodies) > 0)
    return dict(v=1, **S.binding_of(binding), object_kind='fold', object_id=partition, q=q,
        effect_input_digest=ids.sha256(cbor.encode([b['effect'] for b in bodies])),
        receipt_bytes=signed, replica_ids=[b['replica'] for b in bodies],
        failure_domains=[b['failure_domain'] for b in bodies], count=len(bodies),
        cid=ids.cid(cbor.encode(signed)), state_digest=bodies[0]['readback_digest'], single_copy=False, term=1)


def relay_copy(row, peer, binding, fetch):
    require(row is not None, D.REFUSED_RECEIPT, 'replica has no local authenticated relay copy')
    copy = SOURCE_COPY.decode(row.value)
    require(copy['copy_kind'] == 'relay' and copy['source_domain'] == 'relays'
        and copy['source_lineage'] == binding['lineage_id']
        and copy['decision_digest'] == source_copy_digest(copy), D.REFUSED_RECEIPT)
    raw = fetch(copy['payload_cid'])
    require(ids.sha256(raw) == copy['payload_digest'], D.REFUSED_DIGEST)
    rec = cbor.decode(raw)
    require(rec.get('peer_id') == peer and rec.get('status') == 'active', D.REFUSED_RECEIPT)
    return rec


def validate_fold_receipts(raw_receipt, *, binding, partition, q, heads, frames, replica):
    """Original E two-copy byte/signature checks, with caller-owned source pins.

    E supplies its guarded local replica lookup. Accepted-cut observers supply
    their exact source proofs and cannot derive etcd revisions from this result.
    """
    receipt = RECEIPT_SET.decode(raw_receipt)
    require(S.binding_of(receipt) == S.binding_of(binding), D.WRONG_RUN)
    require(receipt['object_kind'] == 'fold' and receipt['object_id'] == partition and receipt.get('q') == q
        and 'attempt_id' not in receipt and 'version' not in receipt, D.REFUSED_BINDING)
    require(receipt['count'] == len(receipt['receipt_bytes']) == len(receipt['replica_ids'])
        == len(receipt['failure_domains']) == 2 and not receipt['single_copy']
        and 'degraded_decision_digest' not in receipt, D.REFUSED_RECEIPT,
        'normal two-domain receipt set required; no unverified degraded fallback')
    require(len(set(receipt['replica_ids'])) == len(set(receipt['failure_domains'])) == 2, D.REFUSED_RECEIPT)
    require(receipt['cid'] == ids.cid(cbor.encode(receipt['receipt_bytes'])), D.REFUSED_DIGEST)
    raw = cbor.encode(frames)
    effect = fold_effect(q, heads)
    for signed, peer, domain in zip(receipt['receipt_bytes'], receipt['replica_ids'], receipt['failure_domains']):
        # Stage 1 identities use the B1.7 Ed25519 identity PeerId. Verify
        # its self-contained public key AND the committed relay-copy scope.
        pub = peer[-32:]
        require(ids.peer_id(pub) == peer, D.REFUSED_RECEIPT)
        b = DURABILITY.validate(envelope.verify('durability-receipt', signed, pub).body)
        relay = replica(peer)
        require(S.binding_of(b) == S.binding_of(binding) and b['object_kind'] == 'fold'
            and b['object_id'] == partition and b.get('q') == q and b['replica'] == peer
            and b['failure_domain'] == domain == relay.get('failure_domain') and b['fsync']
            and b['effect'] == effect and b['bytes_cid'] == ids.cid(raw)
            and b['readback_digest'] == ids.sha256(raw)
            and 'attempt_id' not in b and 'version' not in b, D.REFUSED_RECEIPT)
    require(receipt['effect_input_digest'] == ids.sha256(cbor.encode([effect, effect]))
        and receipt['state_digest'] == ids.sha256(raw), D.REFUSED_DIGEST)
    require(all(h['durability_receipts'] == ids.cid(raw_receipt) for h in heads), D.REFUSED_RECEIPT)
    return receipt


def manifest_receipt_set(binding, attempt_id, signed):
    """B3.6.3/WIRE-3(b) assembly; I-handoff verifies signatures/authorization.

    Like receipt_set, this builder conveys no authority and writes no row.
    T-14 must also verify the envelope bytes against their CID and digest.
    """
    require(ids.is_hex32(attempt_id))
    bodies = [DURABILITY.validate(envelope.open_envelope(raw)['_body']) for raw in signed]
    require(len(bodies) >= 2, D.REFUSED_RECEIPT)
    require(len({b['replica'] for b in bodies}) == len(bodies)
        and len({b['failure_domain'] for b in bodies}) == len(bodies), D.REFUSED_RECEIPT)
    first = bodies[0]
    for b in bodies:
        require(S.binding_of(b) == S.binding_of(binding) and b['object_kind'] == 'manifest'
            and b.get('attempt_id') == attempt_id and 'version' not in b and 'q' not in b
            and b['fsync'] and set(b['effect']) == {'block', 'term', 'cut_fold_seq',
                'components', 'expected_by_n', 'consumed_vector_cid'}
            and b['object_id'] == str(b['effect']['block'])
            and (b['bytes_cid'], b['readback_digest'], b['effect']) ==
                (first['bytes_cid'], first['readback_digest'], first['effect'])
            and b['bytes_cid'] == ids.CID_PREFIX+b['readback_digest'], D.REFUSED_RECEIPT)
    return dict(v=1, **S.binding_of(binding), object_kind='manifest', object_id=first['object_id'],
        attempt_id=attempt_id, effect_input_digest=ids.sha256(cbor.encode([b['effect'] for b in bodies])),
        receipt_bytes=signed, replica_ids=[b['replica'] for b in bodies],
        failure_domains=[b['failure_domain'] for b in bodies], count=len(bodies),
        cid=ids.cid(cbor.encode(signed)), state_digest=first['readback_digest'], single_copy=False, term=1)


def _stage_handoff_receipt(disk, binding, values, deadline, cancel, **settings):
    from mesh.runtime.committed_reads import ReadBudget
    budget = None
    if deadline is not None or cancel is not None:
        budget = ReadBudget(float('inf') if deadline is None else deadline, cancel)
    disk.dyn_stage_preparations(binding, values, budget=budget, **settings)


def _manifest_body(binding, manifest, signer_pubkey, run_object=None):
    from mesh.runtime.promotion_adoption import HANDOFF_MANIFEST
    schema = HANDOFF_MANIFEST if run_object is None else S.ownership_schema('handoff-manifest', run_object)
    body = schema.validate(envelope.verify('handoff-manifest', manifest, signer_pubkey).body)
    require(S.binding_of(body) == S.binding_of(binding), D.WRONG_RUN)
    return body


def _check_receipt_deadline(deadline, cancel=None):
    require(cancel is None or not cancel.is_set(), D.RETRY_UNAVAILABLE)
    require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)


def _read_receipt_blob(disk, binding, cid, deadline, cancel):
    if deadline is None and cancel is None:
        return disk.dyn_read_blob(binding, cid)
    from mesh.runtime.committed_reads import ReadBudget
    budget = ReadBudget(float('inf') if deadline is None else deadline, cancel)
    return disk.dyn_read_blob(binding, cid, budget=budget)


def _sign_handoff_receipt(body, seed, deadline, cancel=None):
    encoded = DURABILITY.encode(body)
    _check_receipt_deadline(deadline, cancel)
    return envelope.sign('durability-receipt', encoded, seed)


def prepare_manifest(disk, binding, attempt_id, manifest, *, signer_pubkey, seed,
                     failure_domain, quota=STAGING_QUOTA, run_object=None, deadline=None, cancel=None):
    """B3.6.4: durably store a donor envelope, read back, sign one replica receipt.

    Trusted local producer, like prepare_fold. The caller must authorize the
    donor and replica; I-handoff verifies the two receipts before T-14. This
    attests the canonical Signed<handoff-manifest> bytes, not its body alone,
    component storage, an install, or an ownership transition.
    """
    require(isinstance(attempt_id, str))
    try:
        S.component(attempt_id)
    except ValueError:
        raise DynError(D.RECORD_REJECTED, 'invalid manifest attempt id') from None
    body = _manifest_body(binding, manifest, signer_pubkey, run_object)
    effect = {key: body[key] for key in ('block', 'term', 'cut_fold_seq', 'components',
                                        'expected_by_n', 'consumed_vector_cid')}
    cid = ids.cid(manifest)
    refs = [dict(domain='ownership', key=S.rest('root', kind, body['block']),
                 kind='manifest', cid=cid) for kind in ('xfer', 'last-manifest')]
    _check_receipt_deadline(deadline, cancel)
    _stage_handoff_receipt(disk, binding, [('manifest', manifest)], deadline, cancel,
        participant=ids.participant_id(signer_pubkey), quota=quota, refs=refs)
    _check_receipt_deadline(deadline, cancel)
    readback = _read_receipt_blob(disk, binding, cid, deadline, cancel)
    require(readback == manifest, D.REFUSED_DIGEST)
    receipt = dict(v=1, **S.binding_of(binding), object_kind='manifest',
        object_id=str(body['block']), attempt_id=attempt_id,
        replica=ids.peer_id(envelope.pubkey_of_seed(seed)), failure_domain=failure_domain,
        fsync=True, bytes_cid=ids.cid(readback), readback_digest=ids.sha256(readback), effect=effect)
    return _sign_handoff_receipt(receipt, seed, deadline, cancel)


def prepare_manifest_closure(disk, binding, attempt_id, manifest, *, read_component,
                             signer_pubkey, seed, failure_domain, quota=STAGING_QUOTA, run_object=None, deadline=None, cancel=None):
    """Copy, fsync and read back EVERY component before attesting the manifest."""
    body = _manifest_body(binding, manifest, signer_pubkey, run_object)
    values = []
    def read_before_deadline(cid):
        _check_receipt_deadline(deadline, cancel)
        return read_component(cid)

    if body['v'] == 3:
        from mesh.runtime.fleet_native_manifest import load
        from mesh.runtime.owner_assignment import BlockGeometry
        g = run_object['geometry']
        geometry = BlockGeometry(tuple((n%g['B'],l,e) for n,(l,e) in enumerate(
            (l,e) for l in range(g['layers']) for e in range(g['experts']))),1,2)
        state,pages = load(body,read_before_deadline,run_object=run_object,geometry=geometry,
            deadline=deadline,cancel=cancel)
        values.extend(('block-state-page',raw) for raw in pages.values())
        vector_raw = next(raw for l,e,raw in state._rows(state.component('consumed_sequences')) if l is None)
    else:
        for component in body['components']:
            raw = read_before_deadline(component['cid'])
            require(type(raw) is bytes and len(raw) == component['byte_len']
                    and ids.cid(raw) == component['cid'], D.REFUSED_DIGEST, 'manifest component differs')
            values.append(('manifest-component', raw))
        vector_raw = read_before_deadline(body['consumed_vector_cid'])
    require(ids.cid(vector_raw) == body['consumed_vector_cid'], D.REFUSED_DIGEST)
    vector(decode(vector_raw))
    values.append(('consumed-vector', vector_raw))
    # Load all bytes before preparing anything: missing closure signs nothing.
    _check_receipt_deadline(deadline, cancel)
    _stage_handoff_receipt(disk, binding, values, deadline, cancel, participant=ids.participant_id(signer_pubkey),
        quota=quota, refs=[dict(domain='ownership', key=S.rest('root', 'xfer', body['block']),
                                kind='manifest', cid=ids.cid(manifest))])
    for _, raw in values:
        _check_receipt_deadline(deadline, cancel)
        require(_read_receipt_blob(disk, binding, ids.cid(raw), deadline, cancel) == raw, D.REFUSED_DIGEST)
    return prepare_manifest(disk, binding, attempt_id, manifest, signer_pubkey=signer_pubkey,
                            seed=seed, failure_domain=failure_domain, quota=quota, run_object=run_object, deadline=deadline, cancel=cancel)


def prepare_ready(disk, binding, attempt_id, ready, *, signer_pubkey, seed, failure_domain,
                  quota=STAGING_QUOTA, run_object=None, deadline=None, cancel=None):
    from mesh.runtime.promotion_adoption import READY_RECORD
    from mesh.runtime.dyn_ownership.receipts import effect_for
    schema = READY_RECORD if run_object is None else S.ownership_schema('ready', run_object)
    body = schema.validate(envelope.verify('ready', ready, signer_pubkey).body)
    require(S.binding_of(body) == S.binding_of(binding) and body['attempt_id'] == attempt_id
            and ids.participant_id(signer_pubkey) == body['target_pid'], D.REFUSED_BINDING)
    _check_receipt_deadline(deadline, cancel)
    _stage_handoff_receipt(disk, binding, [('ready', ready)], deadline, cancel, participant=body['target_pid'],
        quota=quota, refs=[dict(domain='ownership', key=S.rest('root', 'xfer', body['block']),
                                       kind='manifest', cid=ids.cid(ready))])
    _check_receipt_deadline(deadline, cancel)
    require(_read_receipt_blob(disk, binding, ids.cid(ready), deadline, cancel) == ready, D.REFUSED_DIGEST)
    receipt = dict(v=1, **S.binding_of(binding),
        object_kind='ready', object_id=str(body['block']), attempt_id=attempt_id,
        replica=ids.peer_id(envelope.pubkey_of_seed(seed)), failure_domain=failure_domain,
        fsync=True, bytes_cid=ids.cid(ready), readback_digest=ids.sha256(ready), effect=effect_for('ready', body))
    return _sign_handoff_receipt(receipt, seed, deadline, cancel)


def ready_receipt_set(binding, attempt_id, signed):
    bodies = [DURABILITY.validate(envelope.open_envelope(raw)['_body']) for raw in signed]
    require(len(bodies) == 2 and len({b['replica'] for b in bodies}) == 2
            and len({b['failure_domain'] for b in bodies}) == 2, D.REFUSED_RECEIPT)
    first = bodies[0]
    for b in bodies:
        require(S.binding_of(b) == S.binding_of(binding) and b['object_kind'] == 'ready'
            and b.get('attempt_id') == attempt_id and b['fsync'] and 'q' not in b and 'version' not in b
            and (b['object_id'], b['bytes_cid'], b['readback_digest'], b['effect']) ==
                (first['object_id'], first['bytes_cid'], first['readback_digest'], first['effect']), D.REFUSED_RECEIPT)
    return dict(v=1, **S.binding_of(binding), object_kind='ready', object_id=first['object_id'], attempt_id=attempt_id,
        effect_input_digest=ids.sha256(cbor.encode([b['effect'] for b in bodies])), receipt_bytes=signed,
        replica_ids=[b['replica'] for b in bodies], failure_domains=[b['failure_domain'] for b in bodies],
        count=2, cid=ids.cid(cbor.encode(signed)), state_digest=first['readback_digest'], single_copy=False, term=1)


def prepare_faa_state(disk, binding, metadata, payload, *, service_pubkey, seed, failure_domain,
                      before_sign=None):
    body = S.FAA_STATE_METADATA.validate(envelope.verify('faa-state', metadata, service_pubkey).body)
    require(S.binding_of(body) == S.binding_of(binding), D.WRONG_RUN)
    require(type(payload) is bytes and ids.cid(payload) == body['state_cid']
            and ids.sha256(payload) == body['state_digest'], D.REFUSED_DIGEST)
    disk.dyn_stage_preparations(binding, [('faa-state', payload), ('faa-metadata', metadata)],
        participant=ids.participant_id(service_pubkey), quota=STAGING_QUOTA, refs=[])
    require(disk.dyn_read_blob(binding, body['state_cid']) == payload, D.REFUSED_DIGEST)
    require(disk.dyn_read_blob(binding, ids.cid(metadata)) == metadata, D.REFUSED_DIGEST)
    if before_sign is not None:before_sign()
    return _faa_durability(body, seed, failure_domain)


def _faa_durability(body, seed, failure_domain):
    effect = {k: body[k] for k in ('name', 'version', 'state_cid', 'accepted_set_digest')}
    return envelope.sign('durability-receipt', DURABILITY.encode(dict(v=1, **S.binding_of(body),
        object_kind='faa', object_id=body['name'], version=body['version'],
        replica=ids.peer_id(envelope.pubkey_of_seed(seed)), failure_domain=failure_domain,
        fsync=True, bytes_cid=body['state_cid'], readback_digest=body['state_digest'], effect=effect)), seed)


def faa_receipt_set(binding, metadata, signed):
    body = S.FAA_STATE_METADATA.validate(envelope.open_envelope(metadata)['_body'])
    effect = {k: body[k] for k in ('name', 'version', 'state_cid', 'accepted_set_digest')}
    receipts = [DURABILITY.validate(envelope.open_envelope(raw)['_body']) for raw in signed]
    require(len(receipts) == 2 and len({b['replica'] for b in receipts}) == 2
            and len({b['failure_domain'] for b in receipts}) == 2, D.REFUSED_RECEIPT)
    for r in receipts:
        require(S.binding_of(r) == S.binding_of(binding) and r['object_kind'] == 'faa'
            and r['object_id'] == body['name'] and r.get('version') == body['version']
            and 'attempt_id' not in r and 'q' not in r and r['fsync']
            and (r['bytes_cid'], r['readback_digest'], r['effect']) ==
                (body['state_cid'], body['state_digest'], effect), D.REFUSED_RECEIPT)
    return dict(v=1, **S.binding_of(binding), object_kind='faa', object_id=body['name'], version=body['version'],
        effect_input_digest=ids.sha256(cbor.encode([effect, effect])), receipt_bytes=signed,
        replica_ids=[r['replica'] for r in receipts], failure_domains=[r['failure_domain'] for r in receipts],
        count=2, cid=ids.cid(cbor.encode(signed)), state_digest=body['state_digest'], single_copy=False, term=1)


def source_copy_digest(copy):
    return ids.sha256(cbor.encode({k: copy[k] for k in ('copy_kind', 'source_domain',
        'source_partition', 'source_lineage', 'source_generation', 'source_revision', 'payload_cid')}))


@runtime_checkable
class PublicationReader(Protocol):
    """L3 trusted reader contract; transport responses alone confer no authority.

    A trainer implementation verifies the signed ControlHead and its CID-pinned
    OwnRow/HeadRecord/EVL/ReceiptSet closure, lineage and current holder at one
    verified revision, frame listing/binding/chain/signature, consumed vector,
    and monotone committed G clock before calling install. It never reads etcd.
    Missing closure: REFUSED_PREDECESSOR; stale term: REFUSED_TERM; wrong context:
    WRONG_RUN; bad bytes: REFUSED_DIGEST/BAD_SIGNATURE; unavailable verification:
    RETRY_UNAVAILABLE. The A heads/L3 closure provider supplies that implementation.
    """
    binding: Mapping[str, str]

    def coverage(self, block: int, *, expected_holder: tuple[str, int, int] | None = None) -> dict | None: ...

    def install(self, frame: bytes, *, signer_pubkey: bytes,
                expected_holder: tuple[str, int, int] | None = None,
                install: Callable[[bytes], Any]) -> Any: ...


@dataclass(frozen=True, init=False)
class OwnerPolicy:
    """Authenticated v2 opt-in, shared by E and F; never a policy boolean.

    Construct from the offline-signed artifacts through schema's verifier.
    Keep immutable bytes so mutation of the caller's plan cannot change the
    identity against which a later live policy/CAS is checked.
    """
    raw: bytes
    signed: bytes
    cluster_id: str
    root_pubkey: bytes
    cluster_genesis: bytes

    def __init__(self):
        raise DynError(D.REFUSED_AUTH, 'use OwnerPolicy.authenticate')

    @classmethod
    def authenticate(cls, run_object_env, route_spec, **authority):
        from mesh.control.genesis import verify_plan
        plan = verify_plan(run_object_env, route_spec,
                           supported_run_versions=(1, 2), **authority)
        result = object.__new__(cls)
        object.__setattr__(result, 'raw', S.RUN_OBJECTS.encode(plan.run_object))
        object.__setattr__(result, 'signed', bytes(plan.run_object_env))
        object.__setattr__(result, 'cluster_id', plan.cluster_genesis['etcd_cluster_id'])
        object.__setattr__(result, 'root_pubkey', bytes(authority['root_pubkey']))
        object.__setattr__(result, 'cluster_genesis', S.CLUSTER_GENESIS.encode(plan.cluster_genesis))
        return result

    def check(self, run_object, policy_row, fetch):
        from mesh.control.heads import validate_v2_policy_closure
        require(S.RUN_OBJECTS.encode(run_object) == self.raw, D.REFUSED_POLICY)
        require(policy_row is not None, D.REFUSED_POLICY)
        policy = S.POLICY_COPIES.decode(policy_row.value)
        S.validate_policy_binding(policy, run_object, self.signed)
        if run_object['v'] == 2:
            validate_v2_policy_closure(run_object, policy, fetch,
                expected_etcd_cluster_id=self.cluster_id, root_pubkey=self.root_pubkey,
                expected_cluster_genesis=S.CLUSTER_GENESIS.decode(self.cluster_genesis))
        return policy


def owner_run_object(run_object, policy):
    # Dispatch is explicit and v1 remains strict at the legacy boundary.
    if run_object.get('v') == 1:
        return S.RUN_OBJECT.decode(S.RUN_OBJECT.encode(run_object))
    require(type(policy) is OwnerPolicy, D.REFUSED_POLICY,
            'v2 E/F requires authenticated plan and policy closure')
    require(S.RUN_OBJECTS.encode(run_object) == policy.raw, D.REFUSED_POLICY)
    return S.RUN_OBJECTS.decode(policy.raw)


def candidate_binding(run_object, head, verifier):
    """Check envelope binding first; the full same-CAS conjunct follows below."""
    if 'verification_policy' in run_object:
        require(verifier is not None, D.REFUSED_RECEIPT, 'candidate verifier row missing')
        require('verifier_digest' in head, D.REFUSED_RECEIPT, 'candidate verifier field missing')
        require(head['verifier_digest'] == ids.sha256(verifier.value), D.REFUSED_DIGEST,
                'candidate must bind the full signed verifier envelope')
        return
    require(verifier is None and 'verifier_digest' not in head, D.REFUSED_RECEIPT,
            'disabled verification requires both row and candidate-field absence')


def candidate_proof(run_object, head, verifier):
    candidate_binding(run_object, head, verifier)
    require('verification_policy' not in run_object, D.REFUSED_RECEIPT,
            'enabled publication requires the full W6 candidate proof bundle')


class PublicationService:
    """Relay-local composition seam. Callers supply G's *committed* clock.

    OwnRow and receipt imports belong to I and A's T-58. E never fabricates
    those rows, renews AuthKeys, elects an ownership leader, or writes grants.
    """
    def __init__(self, store, disk, binding, run_object, *, committed_clock,
                 owner_policy=None, home=None, guard_factory=None, service='publication',
                 candidate_source=None, fleet_screen=None, expert_fold=None,
                 placement_home=None, placement_guard_factory=None, source_blob=None,
                 immutable_source=None):
        self.store, self.disk, self.binding = store, disk, dict(binding)
        self.ro = owner_run_object(run_object, owner_policy)
        self.owner_policy = owner_policy
        require(source_blob is None or callable(source_blob),D.REFUSED_POLICY)
        require(immutable_source is None or callable(immutable_source),D.REFUSED_POLICY)
        self.source_blob = source_blob
        self.immutable_source = immutable_source
        from mesh.runtime.fleet_native_owner_decode import OwnerDecode
        from mesh.control.native_training_policy import BLOCK_POLICY
        from mesh.runtime.fleet_native_fold_transport import PackedFoldInputs
        native_block = self.ro.get('native_training') == BLOCK_POLICY
        self.native_owner_decode = OwnerDecode() if native_block else None
        self.native_packed_inputs = PackedFoldInputs() if native_block else None
        self.cpu_ownership = None
        self.cpu_trained_async = None
        self.cpu_trained_screen = None
        self.cpu_trained_consumer = self.cpu_trained_fold = None
        if 'cpu_ownership' in self.ro:
            from mesh.control.services.cpu_ownership import CpuOwnership
            self.cpu_ownership = CpuOwnership(self.ro, owner_policy=owner_policy,
                read_blob=self._cpu_source_blob)
            from mesh.runtime.cpu_trained_screen import CpuTrainedScreenSource
            self.cpu_trained_screen = CpuTrainedScreenSource(self.ro,ownership=self.cpu_ownership,fetch=self._cpu_source_blob)
            if 'async_policy' in self.ro:
                from mesh.runtime.cpu_trained_async import CpuTrainedAsyncSource
                from mesh.runtime.fleet_async import FleetAsync
                self.cpu_trained_async = FleetAsync(self.ro,owner_policy=owner_policy,
                    fetch_blob=self._cpu_source_blob,source=CpuTrainedAsyncSource(self.ro,
                        ownership=self.cpu_ownership,fetch=self._cpu_source_blob))
                from mesh.runtime.cpu_trained_fold import consumer
                self.cpu_trained_consumer,self.cpu_trained_fold = consumer(self.ro,ownership=self.cpu_ownership,
                    fetch=self._cpu_source_blob,source=self.cpu_trained_screen,asynchronous=self.cpu_trained_async,
                    disk=disk,binding=self.binding)
        self.candidate_source, self.fleet_screen, self.expert_fold = candidate_source, fleet_screen, expert_fold
        if self.cpu_ownership is not None and fleet_screen is None and expert_fold is None:
            from mesh.runtime.cpu_initial_fold import consumers
            self.fleet_screen, self.expert_fold = consumers(self.ro, ownership=self.cpu_ownership,
                disk=disk, binding=self.binding)
        require(S.binding_of(self.ro) == S.binding_of(binding), D.WRONG_RUN)
        self.p = S.Partition(binding['run_id'], 'ownership')
        self.home, self.guard_factory, self.service = home, guard_factory, service
        if home is not None:
            require(callable(guard_factory) and home.partition.domain == 'ownership'
                and home.partition.run_id == binding['run_id'], D.REFUSED_BINDING)
            require(S.RUN_OBJECTS.encode(home.router.ro) == S.RUN_OBJECTS.encode(self.ro), D.REFUSED_POLICY)
            self.p, self.store = home.partition, home.store
        self.placement = S.Partition(binding['run_id'], 'placement')
        self.placement_home, self.placement_guard_factory = placement_home, placement_guard_factory
        if placement_home is not None:
            require(placement_home.partition.domain == 'placement' and callable(placement_guard_factory)
                and S.RUN_OBJECTS.encode(placement_home.router.ro) == S.RUN_OBJECTS.encode(self.ro), D.REFUSED_BINDING)
            self.placement = placement_home.partition
        self.placement_store = self.store if placement_home is None else placement_home.store
        self.clock = committed_clock
        if self.ro.get('native_initialization', {}).get('v') == 3 and candidate_source is None:
            from mesh.runtime.native_first_proof import NativeFirstProofSource
            self.candidate_source = NativeFirstProofSource(self)
        self.last_op_count = 0
        self.staging_quota = self.ro.get('state_paging', {}).get('staging_quota_bytes', STAGING_QUOTA)
        t_ready_s = int((self.ro.get('timing') or {}).get('T_ready', 0)) // 1000
        self.staging_ttl_s = max(STAGING_TTL_S, t_ready_s)
        self._next_staging_reclaim = 0
        T.seal_limits(self.p.run_id, max_txn_ops=self.ro['limits']['max_txn_ops'],
                      replay_window_keys=self.ro['replay_window_keys'])

    def _cpu_source_blob(self, cid, *, budget=None):
        options = {} if budget is None else {'budget': budget}
        try:
            return self.disk.dyn_read_blob(self.binding,cid, **options)
        except DynError as exc:
            if exc.status != D.REFUSED_PREDECESSOR or self.source_blob is None:
                raise
        # The runtime resolves only exact original immutable source bytes.
        # These bytes confer no authority: CpuOwnership still validates and
        # compares every current source/cursor/term/lease/fence in E's CAS.
        raw = self.source_blob(cid)
        require(type(raw) is bytes,D.RETRY_UNAVAILABLE,'original CPU source bytes unavailable')
        require(ids.cid(raw) == cid,D.REFUSED_DIGEST,'original CPU source CID differs')
        require(len(raw) <= BULK_LIMIT,D.REFUSED_LIMIT)
        if self.immutable_source is not None and self.immutable_source(cid):
            return raw
        stage_kind = (
            'cpu-source'
            if (hasattr(self.disk, '_relay_blob_gc_enabled') and self.disk._relay_blob_gc_enabled())
            else 'accepted-closure'
        )
        self.disk.dyn_stage_blob(self.binding, stage_kind, raw, **options)
        return self.disk.dyn_read_blob(self.binding,cid, **options)

    def _clock(self, sample, committed=None):
        committed = self.clock.sample() if committed is None else committed
        require(sample['clock_seq'] <= committed['clock_seq'] and sample['served'] <= committed['served'],
                D.REFUSED_PREDECESSOR, 'publication clock is ahead of committed G clock')
        require(sample['clock_seq'] != committed['clock_seq'] or sample['served'] == committed['served'],
                D.REFUSED_BINDING, 'same clock sequence with different served count')

    def _read(self, partition, suffixes):
        # Routed byte preparation must see genesis/route at the authorization
        # cut too; an unguarded preparation never becomes publication authority.
        routed = self.home is not None or (partition == self.placement and self.placement_home is not None)
        extra = ['genesis', 'route'] if routed else []
        store = self.placement_store if partition == self.placement else self.store
        return T.read(store, partition, [*suffixes, *extra])

    def _base(self, r, partition):
        row = r.get('lineage')
        require(row is not None and row.value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        policy = r.decoded('policy', S.POLICY_COPIES)
        require(policy is not None and policy['v'] == self.ro['v']
            and policy['run_object_digest'] == ids.sha256(S.RUN_OBJECTS.encode(self.ro)),
                D.REFUSED_POLICY, 'publication service has a different sealed RunObject')
        if self.owner_policy is not None:
            self.owner_policy.check(self.ro, r.get('policy'),
                lambda cid: self.disk.dyn_read_blob(self.binding, cid))
        if partition == self.placement and self.placement_home is not None:
            return self.placement_home.transaction(r, self.placement_guard_factory(), service='home-mbox')
        if self.home is not None:
            require(partition == self.p, D.REFUSED_BINDING,
                    'routed publication cannot borrow another home authority')
            return self.home.transaction(r, self.guard_factory(), service=self.service)
        return T.Txn(partition).lineage(self.binding).policy(r.get('policy'),
                                                        supported_versions=(self.ro['v'],))

    def _block_home(self, block):
        if self.home is not None:
            routes = self.home.router.route_spec
            if routes is None and self.ro['v'] == 1:
                routes = [dict(domain='ownership', partition='0', ranges=[0])]
            require(routes is not None and S.ownership_home(self.ro, routes, block) == self.p.partition,
                    D.REFUSED_BINDING, 'block belongs to another publication home')

    def _candidate_keys(self, head):
        if 'verification_policy' not in self.ro or self.candidate_source is None:
            return ()
        keys = tuple(self.candidate_source.read_keys(head))
        return (*keys, *self._initial_parent_keys(head))

    def _initial_parent_keys(self, head):
        from mesh.runtime.native_initial_fold import has_candidate_parent
        if has_candidate_parent(self.ro, head):
            return self._expert_components(head)[1].parent_keys()
        return ()

    def _candidate(self, tx, reads, head, model=None, screen_plan=None, *, preverified=None):
        from mesh.runtime.native_trained_effect import pending_key
        key = pending_key(self.ro, head)
        candidate_binding(self.ro, head, reads.get(key))
        if 'verification_policy' not in self.ro:
            tx.absent(key)
            return
        require(self.candidate_source is not None, D.REFUSED_RECEIPT,
                'enabled publication requires the full W6 candidate proof bundle')
        if preverified is not None:
            guard = self.candidate_source.resolve(head, reads, preverified=preverified)
        else:
            guard = self.candidate_source.resolve(head, reads)
        self._check_candidate(tx, reads, head, model, screen_plan, guard, preverified=preverified)

    def _check_candidate(self, tx, reads, head, model, screen_plan, guard, *, preverified=None):
        key = f'verifier/{head["block"]}'
        require(type(guard) is T.CandidateGuard, D.REFUSED_RECEIPT, 'full proof guard required')
        verified_identity = getattr(guard.inputs.prepared, '_verified_identity', None)
        if preverified is not None and verified_identity is not None:
            require(type(model) is bytes and model == preverified['expected_model'],
                    D.REFUSED_DIGEST, 'candidate full captured state differs')
            require(head['consumed_vector_cid'] == ids.cid(cbor.encode(head['consumed_vector']))
                    and guard.inputs.consumed_vector_bytes == cbor.encode(head['consumed_vector']),
                    D.REFUSED_DIGEST)
            if screen_plan is not None:
                filtered = cbor.encode(sorted({ids.cid(x.raw) for x in screen_plan.result.accepted}))
                evidence = cbor.encode(sorted({ids.CID_PREFIX+d.packet_digest for d in screen_plan.result.decisions}))
                require((guard.inputs.filtered_set_bytes, guard.inputs.evidence_bytes) == (filtered, evidence),
                        D.REFUSED_DIGEST, 'full proof differs from actual screened set')
            candidate = dict(state_digest=verified_identity.owner_state,
                             rank_digests=list(verified_identity.ranks),
                             verifier_digest=head['verifier_digest'])
            from types import SimpleNamespace
            from mesh.runtime.native_initial_fold import has_candidate_parent
            parent_key = f'head/{head["block"]}'
            if has_candidate_parent(self.ro, head):
                parent_key = self._expert_components(head)[1].candidate_parent(
                    tx, reads, SimpleNamespace(state_digest=verified_identity.owner_state))
            T.candidate_effect(tx, reads, run_object=self.ro, candidate=candidate, kind='fold',
                object_id=str(head['block']), term=head['term'], sequence=head['fold_seq'],
                parent_key=parent_key, proof=guard, verifier_key=key)
            return
        if self.ro.get('state_paging',{}).get('v') == 4:
            from mesh.runtime.fleet_native_candidate_pages import resolve
            model = resolve(self,head,model)
        # Full output bytes are supplied by the actual capture/committed frame,
        # independently of the proof. Never copy state/rank hashes from it.
        require(type(model) is bytes and model == guard.inputs.prepared.raw,
                D.REFUSED_DIGEST, 'candidate full captured state differs')
        from mesh.runtime.promotion_adoption import BlockInstallState
        b = decode(model)
        require(type(b) is dict and set(b) == {'block', 'components'}
                and b['block'] == head['block'], D.REFUSED_BINDING)
        state = BlockInstallState(guard.inputs.prepared.geometry, b['block'], tuple(b['components']))
        state.check_consumed_vector(head['consumed_vector_cid'])
        require(guard.inputs.consumed_vector_bytes == cbor.encode(head['consumed_vector']), D.REFUSED_DIGEST)
        if screen_plan is not None:
            filtered = cbor.encode(sorted({ids.cid(x.raw) for x in screen_plan.result.accepted}))
            evidence = cbor.encode(sorted({ids.CID_PREFIX+d.packet_digest for d in screen_plan.result.decisions}))
            require((guard.inputs.filtered_set_bytes, guard.inputs.evidence_bytes) == (filtered, evidence),
                    D.REFUSED_DIGEST, 'full proof differs from actual screened set')
        candidate = dict(state_digest=state.state_digest, rank_digests=list(state.rank_digests()),
                         verifier_digest=head['verifier_digest'])
        from mesh.runtime.native_initial_fold import has_candidate_parent
        parent_key = f'head/{head["block"]}'
        if has_candidate_parent(self.ro, head):
            parent_key = self._expert_components(head)[1].candidate_parent(tx, reads, state)
        T.candidate_effect(tx, reads, run_object=self.ro, candidate=candidate, kind='fold',
            object_id=str(head['block']), term=head['term'], sequence=head['fold_seq'],
            parent_key=parent_key, proof=guard, verifier_key=key)

    def _expert_keys(self, head):
        from mesh.runtime.native_initial_fold import selected
        from mesh.runtime import native_trained_effect
        if native_trained_effect.selected(self.ro,head):
            return (S.rest('aggregation',head['block'],2),)
        if 'aggregation_policy' not in self.ro or (not selected(self.ro,head) and
                (self.fleet_screen is None or self.expert_fold is None)):
            return ()
        screen,fold = self._expert_components(head)
        packets = tuple(fold.packet_hints(head))
        return (*fold.read_keys(head), *screen.read_keys(packets, str(head['block'])),
                S.rest('aggregation', head['block'], head['fold_seq']))

    def _expert_components(self,head):
        from mesh.runtime.native_initial_fold import selected, components
        if selected(self.ro,head):
            return components(self,head)
        if self.cpu_trained_consumer is not None and (head['block'],head['term'],head['fold_seq']) == (0,1,2):
            return self.cpu_trained_consumer,self.cpu_trained_fold
        return self.fleet_screen,self.expert_fold

    def _expert(self, tx, reads, head, body, previous, *, preverified=None):
        from mesh.runtime import native_trained_effect
        if native_trained_effect.selected(self.ro,head):
            return native_trained_effect.apply(self,tx,reads,head,body,previous)
        if self.cpu_trained_consumer is not None and (head['block'],head['term'],head['fold_seq']) == (0,1,2):
            from mesh.runtime.fleet_cpu_contribution import decoded_scope
            from mesh.runtime.cpu_trained_fold import reference_scope
            with decoded_scope(),reference_scope():
                return self._expert_impl(tx,reads,head,body,previous,preverified=preverified)
        return self._expert_impl(tx,reads,head,body,previous,preverified=preverified)

    def _expert_impl(self, tx, reads, head, body, previous, *, preverified=None):
        if 'aggregation_policy' not in self.ro:
            return None
        from mesh.runtime.fleet_owner import OwnerSetConsumer
        screen,fold = self._expert_components(head)
        require(type(screen) is OwnerSetConsumer and fold is not None,
                D.REFUSED_POLICY, 'v2 expert sum requires its authenticated set/numerical producer')
        require(S.RUN_OBJECTS.encode(screen.ro) == S.RUN_OBJECTS.encode(self.ro), D.REFUSED_POLICY)
        packets = tuple(fold.packets(head, reads))
        plan = screen.plan(packets, tx=tx, reads=reads, object_id=str(head['block']),
            round_id=head['fold_seq'], now_ms=int(time.time()*1000))
        prior = None
        if previous is not None:
            old = self.disk.dyn_read_blob(self.binding, previous['frame_cids'][0])
            n = struct.unpack('>I', old[:4])[0]
            prior = _payload(old[4+n:])['model']
        # The numerical producer is called only after whole-set screening. It
        # consumes accepted clipped vectors and terminal weights, not packets.
        from mesh.runtime.native_initial_fold import NativeInitialFold
        if preverified is not None and type(fold) is NativeInitialFold:
            model = fold.fold(plan.result.accepted, prior, reads, preverified=preverified)
        else:
            model = fold.fold(plan.result.accepted, prior, reads)
        require(type(model) is bytes and model == body['model'], D.REFUSED_DIGEST,
                'expert sum differs from actual screened output')
        require(fold.contribution_ids(plan, reads) == body['contribution_ids'], D.REFUSED_BINDING)
        if self.cpu_trained_fold is fold:
            require(head['consumed_vector'] == sorted([dict(stream_id=item.contribution.participant_id,
                seq=item.contribution.sequence) for item in plan.result.accepted],key=lambda e:e['stream_id']),D.REFUSED_BINDING)
        screen.persist(plan, tx=tx, reads=reads, object_id=str(head['block']), round_id=head['fold_seq'])
        return plan

    def _committed_candidate(self, reads, head):
        """Validate a retained head against its original accepted parent cut.

        The producer must retain the original committed proof read set. A proof
        for a new candidate at today's parent cannot authorize a listed head.
        """
        candidate_binding(self.ro, head, reads.get(f'verifier/{head["block"]}'))
        if 'verification_policy' in self.ro:
            require(self.candidate_source is not None, D.REFUSED_RECEIPT, 'committed full proof source unavailable')
            from mesh.runtime.native_first_proof import NativeFirstProofSource
            source = self.candidate_source
            if type(source) is NativeFirstProofSource:
                require(source.service is self, D.REFUSED_BINDING)
                # This concrete resolver takes no caller-supplied guard or
                # historical Rows. Read every operand at E's physical home.
                guard, original = source.committed_guard(head, reads,
                    extra_keys=(*self._initial_parent_keys(head), f'verifier/{head["block"]}'))
            else:
                guard, revision = source.committed(head, reads)
                row = reads.get(f'head/{head["block"]}')
                require(type(guard) is T.CandidateGuard and type(revision) is int
                        and row is not None and 0 < revision < row.mod_revision, D.REFUSED_RECEIPT)
                # Fetch actual historical rows from this physical home, at ONE
                # revision. The source cannot pass a manufactured Reads snapshot.
                keys = tuple(dict.fromkeys((*guard.read_keys(), *self._initial_parent_keys(head), f'verifier/{head["block"]}')))
                from mesh.control.client import EtcdControlStore
                local = getattr(self.store, '_local', None)
                deadline = getattr(local, 'deadline', None)
                if (self.ro.get('state_paging', {}).get('v') == 4
                        and isinstance(self.store, EtcdControlStore) and deadline is not None):
                    from mesh.runtime.committed_reads import ReadBudget
                    from mesh.runtime.native_training_reads import read_rows
                    rows = read_rows(self.store, [self.p.key(k) for k in keys], revision=revision,
                        budget=ReadBudget(deadline, getattr(local, 'cancelled', None)))
                else:
                    rows = {self.p.key(k): self.store.get(self.p.key(k), revision=revision)[0] for k in keys}
                original = T.Reads(self.p, revision, rows)
            frame = self.disk.dyn_read_blob(self.binding, head['frame_cids'][0])
            n = struct.unpack('>I', frame[:4])[0]
            model = _payload(frame[4+n:])['model']
            if type(source) is NativeFirstProofSource:
                from mesh.runtime.native_trained_effect import pending_key
                candidate_binding(self.ro, head, original.get(pending_key(self.ro,head)))
                self._check_candidate(T.Txn(self.p), original, head, model, None, guard)
            else:
                require(source.resolve(head, original) == guard, D.REFUSED_RECEIPT)
                self._candidate(T.Txn(self.p), original, head, model)

    @staticmethod
    def auth_keys(pid, inc):
        return [S.rest('auth', pid, inc), S.rest('pterm', pid), S.rest('fence', pid, inc)]

    @staticmethod
    def authorize(tx, r, pid, inc):
        """A3/C-05 reusable F/J conjunction; never authorize from a watch."""
        ak, pk, fk = PublicationService.auth_keys(pid, inc)
        auth = r.decoded(ak, M.AUTH_KEY)
        pt = r.decoded(pk, M.PARTICIPANT_TERM)
        require(auth is not None and pt is not None and r.get(fk) is None, D.REFUSED_AUTH)
        require((pt['participant_id'], pt['incarnation'], pt['status']) == (pid, inc, 'live')
            and (auth['participant_id'], auth['incarnation'], auth['participant_term']) ==
            (pid, inc, pt['participant_term']) and r.get(ak).lease == int(auth['lease_id'])
            and r.get(ak).lease > 0, D.REFUSED_AUTH)
        require(pt['role'] == 'trainer' and pt['effect_scope'] == 'participant', D.REFUSED_ROLE)
        tx.row(ak, r.get(ak)).lease(ak, r.get(ak).lease).row(pk, r.get(pk)).absent(fk)
        return pt

    def _package(self, r, package_digest, committed=None):
        policy = r.decoded('policy', S.POLICY_COPIES)
        require(isinstance(package_digest, bytes) and len(package_digest) == 32, D.REFUSED_PACKAGE)
        require(package_digest not in policy['packages_revoked'], D.REFUSED_PACKAGE)
        item = next((entry for entry in policy['packages'] if entry['digest'] == package_digest), None)
        require(item is not None, D.REFUSED_PACKAGE)
        served = (self.clock.sample() if committed is None else committed)['served']
        require(item['valid_from_token'] <= served, D.REFUSED_PACKAGE)

    def stage_frame(self, frame, *, signer_pubkey, deadline=float('inf'), cancel=None):
        budget = self._preparation_budget(deadline, cancel)
        budget.check()
        h, payload = decode_frame(frame, signer_pubkey)
        self._block_home(h['block'])
        require(S.binding_of(h) == S.binding_of(self.binding), D.WRONG_RUN)
        self._model_pages(h, payload, budget=budget, retain_pages=False)
        pid = ids.participant_id(signer_pubkey)
        r = self._read(self.p, ['lineage', 'policy', f'pterm/{pid}',
                                      f'own/{h["block"]}', f'head/{h["block"]}'])
        pt = r.decoded(f'pterm/{pid}', M.PARTICIPANT_TERM)
        require(pt is not None, D.REFUSED_AUTH)
        # Re-read A(pid,inc) and OwnRow/HeadRecord at the authorization cut.
        inc = pt['incarnation']
        r = self._read(self.p, ['lineage', 'policy', *self.auth_keys(pid, inc),
                                      f'own/{h["block"]}', f'head/{h["block"]}'])
        self.authorize(self._base(r, self.p), r, pid, inc)
        require(h['block'] < self.ro['geometry']['B'], D.REFUSED_BINDING)
        if r.get(f'head/{h["block"]}') is not None:
            own = r.decoded(f'own/{h["block"]}', OWN)
            require(own is not None and own['state'] == 'ACTIVE' and
                (own['holder_pid'], own['holder_inc'], own['term']) == (pid, inc, h['term']), D.REFUSED_TERM)
        with budget.locked(self.disk._dyn_prepare_lock), budget.locked(self.disk._lock):
            self._maybe_reclaim_staging()
            budget.check()
            cid = self.disk.dyn_stage_preparations(self.binding, [('evl-frame', frame)],
                participant=pid, quota=self.staging_quota, refs=[])[0]
            budget.check()
            return cid

    def _descriptor_page_cids(self, header, payload, *, budget=None):
        """Return all page CIDs (index + data for v5, or page_cids for v2..v4) without re-reading data pages."""
        from mesh.runtime import fleet_state_pages as pages
        descriptor = pages.describe(_payload(payload)['model'], run_object=self.ro,
            block=header['block'], term=header['term'], fold_seq=header['fold_seq'])
        if descriptor is None:
            return []
        if descriptor.get('v') == 5:
            cids = []
            for index_cid in descriptor['page_cids']:
                cids.append(index_cid)
                raw = (self.disk.dyn_read_blob(self.binding, index_cid) if budget is None
                       else self.disk.dyn_read_blob(self.binding, index_cid, budget=budget))
                group = S.BLOCK_STATE_PAGE_V5.decode(raw)
                cids.extend(group['data_cids'])
            return cids
        return list(descriptor['page_cids'])

    def _model_pages(self, header, payload, *, deadline=None, cancel=None, budget=None, retain_pages=True):
        from mesh.runtime import fleet_state_pages as pages
        descriptor = pages.describe(_payload(payload)['model'], run_object=self.ro,
            block=header['block'], term=header['term'], fold_seq=header['fold_seq'])
        if descriptor is None:
            return {}
        if (not retain_pages and descriptor.get('v') == 5
                and hasattr(self.disk, 'dyn_resolve_blob_paths')):
            from mesh.runtime.fleet_native_pages import OFF_GIL_STATE_THRESHOLD_BYTES, verify_staged_off_gil
            if descriptor['byte_length'] >= OFF_GIL_STATE_THRESHOLD_BYTES:
                from mesh.control import cache_budget as _cb
                import time as _time
                page_cids = self._descriptor_page_cids(header, payload, budget=budget)
                blob_paths = self.disk.dyn_resolve_blob_paths(self.binding, page_cids, budget=budget)
                cache_key = ids.cid(S.BLOCK_STATE_PAGES_V5.encode(descriptor))
                fingerprint = tuple(
                    (cid, blob_paths[cid][0], blob_paths[cid][1], blob_paths[cid][2])
                    for cid in sorted(blob_paths)
                )
                desc_budget = _cb.cache_budget_bytes("v5_descriptors")
                fp_digest = _cb.v5_fingerprint_digest(fingerprint)
                dlock = _cb.disk_v5_cache_lock(self.disk)
                with dlock:
                    dcache = getattr(self.disk, '_verified_v5_descriptors', None)
                    if not isinstance(dcache, _cb.ByteBoundedOrderedDict):
                        dcache = self.disk._verified_v5_descriptors = _cb.ByteBoundedOrderedDict("v5_descriptors")
                    if desc_budget <= 0 and len(dcache) > 0:
                        dcache.clear()
                    cached_val = dcache.get(cache_key) if desc_budget > 0 else None
                cached_fp = (
                    cached_val[0]
                    if (isinstance(cached_val, tuple) and len(cached_val) == 2 and isinstance(cached_val[1], (int, float)))
                    else cached_val
                )
                cached_match = (
                    (cached_fp == fp_digest)
                    if (isinstance(cached_fp, bytes) and len(cached_fp) == 32)
                    else (cached_fp == fingerprint)
                )
                if cached_match:
                    import os as _os
                    present = True
                    for _, _path, _, _nbytes in fingerprint:
                        try:
                            if _os.path.getsize(_path) != _nbytes:
                                present = False
                                break
                        except OSError:
                            present = False
                            break
                    if present:
                        with dlock:
                            dcache.touch(cache_key)
                        return {}
                    with dlock:
                        dcache.pop(cache_key, None)
                verify_staged_off_gil(
                    descriptor,
                    self.ro,
                    blob_paths,
                    deadline=budget.deadline if budget is not None else deadline,
                    cancel=budget.cancel if budget is not None else cancel,
                )
                if desc_budget > 0:
                    with dlock:
                        dcache.put_sized(
                            cache_key,
                            (fp_digest, _time.monotonic()),
                            _cb.V5_DIGEST_ENTRY_BYTES,
                            max_bytes=desc_budget,
                            max_entries=32,
                        )
                return {}
        if budget is None:
            def _fetch(cid):
                return self.disk.dyn_read_blob(self.binding, cid)
            if hasattr(self.disk, 'dyn_read_blobs_batch'):
                _fetch.read_batch = lambda cids: self.disk.dyn_read_blobs_batch(self.binding, cids)
            return pages.read(descriptor, _fetch,
                              run_object=self.ro, deadline=deadline, cancel=cancel, retain_pages=retain_pages)[1]
        def _fetch_budget(cid):
            return self.disk.dyn_read_blob(self.binding, cid, budget=budget)
        if hasattr(self.disk, 'dyn_read_blobs_batch'):
            _fetch_budget.read_batch = lambda cids: self.disk.dyn_read_blobs_batch(self.binding, cids, budget=budget)
        return pages.read(descriptor, _fetch_budget,
            run_object=self.ro, deadline=budget.deadline, cancel=budget.cancel, retain_pages=retain_pages)[1]

    def stage_state_pages(self, raw_pages, *, pid, inc, package_digest, deadline=float('inf'), cancel=None):
        """Batch-authorize and durably stage a list of block-state pages with identical checks."""
        from mesh.runtime.fleet_state_pages import policy, page_schema
        budget = self._preparation_budget(deadline, cancel)
        budget.check()
        policy(self.ro)
        schema = page_schema(self.ro)
        decoded = []
        by_block = {}
        for raw in raw_pages:
            page = schema.decode(raw)
            block = page['block']
            self._block_home(block)
            require(S.binding_of(page) == S.binding_of(self.binding), D.WRONG_RUN)
            decoded.append((raw, page))
            by_block.setdefault(block, []).append(page)
        for block, pages in by_block.items():
            budget.check()
            need_xfer = any(p['v'] == 5 for p in pages)
            r = self._read(self.p, ['lineage', 'policy', *self.auth_keys(pid, inc),
                                   f'own/{block}', f'head/{block}',
                                   *([f'xfer/{block}'] if need_xfer else [])])
            self.authorize(self._base(r, self.p), r, pid, inc)
            self._package(r, package_digest)
            if r.get(f'head/{block}') is not None:
                own = r.decoded(f'own/{block}', OWN)
                for page in pages:
                    if page['v'] == 5 and own is not None and own['state'] == 'HANDOFF':
                        x = r.decoded(f'xfer/{block}', S.ownership_schema('xfer', self.ro))
                        head = r.decoded(f'head/{block}', HEAD)
                        require(x is not None and x['kind'] == 'handoff' and x['status'] == 'OPEN'
                            and x['attempt_active'] and own.get('xfer_attempt') == x['attempt_id']
                            and (own['holder_pid'], own['holder_inc']) == (x['from_pid'], x['from_inc']) == (pid, inc)
                            and own['term'] == x['expected_own_term'] == head['term']+1
                            and (page['term'], page['fold_seq']) == (head['term'], x['cut_fold_seq'])
                            and x['cut_fold_seq'] == head['fold_seq']
                            and x.get('head_digest') == ids.sha256(r.get(f'head/{block}').value)
                            and time.time_ns()//1_000_000 < x['deadline_unix_ms'], D.REFUSED_ATTEMPT)
                    else:
                        require(own is not None and (own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
                                (pid, inc, page['term'], 'ACTIVE'), D.REFUSED_TERM)
        with budget.locked(self.disk._dyn_prepare_lock):
            self._maybe_reclaim_staging()
            budget.check()
        cids = self.disk.dyn_stage_preparations(
            self.binding,
            [('block-state-page', raw) for raw, _ in decoded],
            participant=pid,
            quota=self.staging_quota,
            refs=[],
            budget=budget,
        )
        budget.check()
        return cids

    def stage_state_page(self, raw, *, pid, inc, package_digest, deadline=float('inf'), cancel=None):
        from mesh.runtime.fleet_state_pages import policy, page_schema
        budget = self._preparation_budget(deadline, cancel)
        budget.check()
        policy(self.ro)
        page = page_schema(self.ro).decode(raw)
        block = page['block']
        self._block_home(block)
        require(S.binding_of(page) == S.binding_of(self.binding), D.WRONG_RUN)
        r = self._read(self.p, ['lineage', 'policy', *self.auth_keys(pid, inc),
                               f'own/{block}', f'head/{block}',
                               *([f'xfer/{block}'] if page['v'] == 5 else [])])
        self.authorize(self._base(r, self.p), r, pid, inc)
        self._package(r, package_digest)
        if r.get(f'head/{block}') is not None:
            own = r.decoded(f'own/{block}', OWN)
            if page['v'] == 5 and own is not None and own['state'] == 'HANDOFF':
                x = r.decoded(f'xfer/{block}', S.ownership_schema('xfer', self.ro))
                head = r.decoded(f'head/{block}', HEAD)
                require(x is not None and x['kind'] == 'handoff' and x['status'] == 'OPEN'
                    and x['attempt_active'] and own.get('xfer_attempt') == x['attempt_id']
                    and (own['holder_pid'], own['holder_inc']) == (x['from_pid'], x['from_inc']) == (pid, inc)
                    and own['term'] == x['expected_own_term'] == head['term']+1
                    and (page['term'], page['fold_seq']) == (head['term'], x['cut_fold_seq'])
                    and x['cut_fold_seq'] == head['fold_seq']
                    and x.get('head_digest') == ids.sha256(r.get(f'head/{block}').value)
                    and time.time_ns()//1_000_000 < x['deadline_unix_ms'], D.REFUSED_ATTEMPT)
            else:
                require(own is not None and (own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
                        (pid, inc, page['term'], 'ACTIVE'), D.REFUSED_TERM)
        with budget.locked(self.disk._dyn_prepare_lock), budget.locked(self.disk._lock):
            self._maybe_reclaim_staging()
            budget.check()
            cid = self.disk.dyn_stage_preparations(self.binding, [('block-state-page', raw)],
                participant=pid, quota=self.staging_quota, refs=[])[0]
            budget.check()
            return cid

    def stage_cpu_contribution(self,signed,payload,*,pid,inc,signer_pubkey,package_digest,deadline):
        from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
        from mesh.runtime.fleet_cpu_contribution import PAYLOAD
        require(self.cpu_trained_consumer is not None,D.REFUSED_POLICY)
        require(ids.participant_id(signer_pubkey) == pid,D.REFUSED_SIGNATURE)
        body = CONTRIBUTION.decode(envelope.verify('trunk-contribution',signed,signer_pubkey).body_bytes)
        value = PAYLOAD.decode(payload)
        require(S.binding_of(body) == S.binding_of(value) == S.binding_of(self.ro)
            and (body['participant_id'],body['incarnation']) == (pid,inc)
            and (body['frag'],body['version'],body['base_version'],body['sequence']) == (0,2,1,1)
            and body['payload_cid'] == ids.cid(payload) and body['payload_digest'] == ids.sha256(payload),D.REFUSED_BINDING)
        require(time.time_ns()//1_000_000 < value['original_deadline_unix_ms']
            and time.monotonic() < deadline,D.REFUSED_DEADLINE)
        r = self._read(self.p,['lineage','policy',*self.cpu_ownership.keys(pid,inc),'own/0','head/0'])
        tx = self._base(r,self.p)
        self.authorize(tx,r,pid,inc)
        self._package(r,package_digest)
        self.cpu_ownership.authorize(tx,r,self.ro,pid,inc,now_ms=time.time_ns()//1_000_000)
        require(r.get('head/0') is not None and value['base_head'] == r.get('head/0').value,D.REFUSED_PREDECESSOR)
        # Staging authenticates the byte producer, never its admission/merge
        # weight. The full T2/T5 source check still occurs in E's actual CAS.
        with self.disk._dyn_prepare_lock:
            self._maybe_reclaim_staging()
            self.disk.dyn_cpu_contribution(self.binding,pid,inc,body['sequence'],prepared=(signed,payload),quota=self.staging_quota)
        require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
        return [ids.cid(signed),ids.cid(payload)]

    def _maybe_reclaim_staging(self):
        # [DECISION] Use the existing staging TTL as the scan interval; no new
        # timer/limit. Explicit maintenance remains immediately available.
        now = time.monotonic()
        if now >= self._next_staging_reclaim:
            self.reclaim_staging()
            self._next_staging_reclaim = now+self.staging_ttl_s

    def reclaim_staging(self, *, now=None):
        checked_lineage = False
        def committed(refs):
            nonlocal checked_lineage
            if not checked_lineage:
                lineage, _ = self.store.get(self.p.key('lineage'))
                require(lineage is not None and lineage.value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
                checked_lineage = True
            for ref in refs:
                p = (self.p if ref['domain'] == 'ownership' else self.placement
                     if ref['domain'] == 'placement' else S.Partition(self.binding['run_id'], ref['domain']))
                row, _ = self.store.get(p.key(ref['key']))
                if row is None:
                    continue
                if ref.get('kind') == 'mailbox':
                    if MAIL_COMMIT.decode(row.value)['row_cid'] == ref['row_cid']:
                        return True
                elif ref.get('kind') == 'manifest':
                    if S.RETENTION_ROOT.decode(row.value)['cid'] == ref['cid']:
                        return True
                elif ref.get('kind') == 'native-faa-work':
                    if ids.cid(row.value) == ref['certificate_cid']:
                        return True
                elif ref.get('kind') == 'native-faa-pages':
                    outcome = S.FAA_OUTCOME_V2.decode(row.value)
                    if (outcome['settlement'] == 'canonical' and outcome['dependencies'] == ref['dependencies']
                            and outcome['proposal_cid'] == ref['proposal_cid']):
                        return True
                elif ref.get('kind') == 'fold':
                    # Trusted replica preparations record q before signing.
                    # Ambiguous/obsolete replica drafts conservatively remain
                    # pinned when this operation committed; never expire them.
                    S.OPERATION_RECEIPT.decode(row.value)
                    return True
                elif S.OPERATION_RECEIPT.decode(row.value)['payload_hash'] == ref['payload_hash']:
                    return True
            return False
        return self.disk.dyn_reclaim_preparations(self.binding, ttl_s=self.staging_ttl_s,
            reference_committed=committed, now=now)

    def _replica(self, r, peer, tx, *, budget=None):
        key = S.rest('relay-copy', peer)
        row = r.get(key)
        def fetch(cid):
            if budget is None:
                return self.disk.dyn_read_blob(self.binding, cid)
            return self.disk.dyn_read_blob(self.binding, cid, budget=budget)
        record = relay_copy(row, peer, self.binding, fetch)
        tx.row(key, row)
        return record

    def _preparation_budget(self, deadline, cancel):
        from mesh.runtime.committed_reads import ReadBudget
        local = getattr(self.store, '_local', None)
        inherited_end = getattr(local, 'deadline', None)
        inherited_stop = getattr(local, 'cancelled', None)

        class Cancellation:
            def is_set(self):
                return ((cancel is not None and cancel.is_set())
                    or (inherited_stop is not None and inherited_stop.is_set()))

        return ReadBudget(deadline if inherited_end is None else min(deadline, inherited_end), Cancellation())

    def ack_manifest(self, pid, inc, attempt_id, manifest, *, signer_pubkey,
                     replica_seed, deadline, package_digest=None, cancel=None):
        """C-RC2-37(c) local Ack producer; returns one replica's signed bytes.

        B supplies the verified donor key; the relay supplies its private seed.
        The attestation prepares bytes only. I-handoff's verifier/T-14 retains
        every ownership compare; this method writes no quorum authority.
        """
        budget = self._preparation_budget(deadline, cancel)
        budget.check()
        body = _manifest_body(self.binding, manifest, signer_pubkey, self.ro)
        block = body['block']
        require(ids.participant_id(signer_pubkey) == pid, D.REFUSED_SIGNATURE)
        require(block < self.ro['geometry']['B'], D.REFUSED_BINDING)
        peer = ids.peer_id(envelope.pubkey_of_seed(replica_seed))
        r = self._read(self.p, ['lineage', 'policy', *self.auth_keys(pid, inc),
            f'own/{block}', f'xfer/{block}', f'head/{block}', S.rest('relay-copy', peer)])
        tx = self._base(r, self.p)
        pterm = self.authorize(tx, r, pid, inc)
        self._package(r, package_digest)
        own = r.decoded(f'own/{block}', OWN)
        xfer = r.decoded(f'xfer/{block}', S.ownership_schema('xfer',self.ro))
        head = r.decoded(f'head/{block}', HEAD)
        require(own is not None and own['block'] == block
            and (own['holder_pid'], own['holder_inc']) == (pid, inc), D.REFUSED_TERM)
        require(own['state'] == 'HANDOFF', D.REFUSED_STATE)
        require(xfer is not None and xfer['kind'] == 'handoff' and xfer['status'] == 'OPEN'
            and xfer['attempt_active'] and xfer['attempt_id'] == own.get('xfer_attempt') == attempt_id,
            D.REFUSED_ATTEMPT)
        require((xfer['from_pid'], xfer['from_inc'], xfer['expected_own_term'], xfer['source_term']) ==
            (pid, inc, own['term'], pterm['participant_term']), D.REFUSED_TERM)
        require(head is not None and head['block'] == block == xfer['block']
            and head['term'] == body['term']
            and head['fold_seq'] == xfer['cut_fold_seq'] == body['cut_fold_seq']
            and head['consumed_vector_cid'] == body['consumed_vector_cid']
            and xfer.get('head_digest') == ids.sha256(r.get(f'head/{block}').value),
            D.REFUSED_PREDECESSOR)
        replica = self._replica(r, peer, tx, budget=budget)
        with budget.locked(self.disk._dyn_prepare_lock):
            self._maybe_reclaim_staging()
            budget.check()
            producer = prepare_manifest_closure if self.ro['v'] == 2 else prepare_manifest
            extra = dict(read_component=lambda cid: self.disk.dyn_read_blob(self.binding, cid, budget=budget)) if self.ro['v'] == 2 else {}
            signed = producer(self.disk, self.binding, attempt_id, manifest,
                signer_pubkey=signer_pubkey, seed=replica_seed,
                failure_domain=replica['failure_domain'], quota=self.staging_quota, run_object=self.ro, deadline=budget.deadline, cancel=budget.cancel, **extra)
            budget.check()
            return signed

    def ack_ready(self, pid, inc, attempt_id, ready, *, signer_pubkey, replica_seed, deadline, package_digest, cancel=None):
        budget = self._preparation_budget(deadline, cancel)
        budget.check()
        b = S.ownership_schema('ready', self.ro).validate(envelope.verify('ready', ready, signer_pubkey).body)
        require(S.binding_of(b) == S.binding_of(self.binding) and ids.participant_id(signer_pubkey) == pid
                and (b['target_pid'], b['target_inc'], b['attempt_id']) == (pid, inc, attempt_id), D.REFUSED_BINDING)
        block = b['block']
        self._block_home(block)
        peer = ids.peer_id(envelope.pubkey_of_seed(replica_seed))
        installed_keys = ()
        if self.ro['v'] == 2 and callable(getattr(self.candidate_source, 'installed_keys', None)):
            installed_keys = tuple(self.candidate_source.installed_keys(block))
            require(all(type(k) is str and k and not k.startswith('/') for k in installed_keys), D.REFUSED_RECEIPT)
        from mesh.runtime import native_ready_publication as native_ready
        if native_ready.enabled(self.ro):
            installed_keys = (*installed_keys,*native_ready.keys(pid))
        r = self._read(self.p, ['lineage', 'policy', *self.auth_keys(pid, inc),
            f'own/{block}', f'xfer/{block}', f'head/{block}', S.rest('relay-copy', peer),
            S.rest('assignment', block, 1), S.rest('op', T.q_key('genesis-assignment', block, 1)), *installed_keys])
        tx = self._base(r, self.p)
        self.authorize(tx, r, pid, inc)
        self._package(r, package_digest)
        own, x = r.decoded(f'own/{block}', OWN), r.decoded(f'xfer/{block}', S.ownership_schema("xfer", self.ro))
        if self.ro['v'] == 2 and r.decoded('policy', S.POLICY_COPIES)['run_status'] == 'GENESIS':
            return self._ack_step0_ready(r, tx, own, x, b, ready, pid, inc, signer_pubkey,
                                        replica_seed, budget)
        require(own is not None and x is not None and own['state'] == 'SEALED'
            and x['kind'] == 'handoff' and x['status'] == 'OPEN' and x['attempt_active']
            and (x['to_pid'], x['to_inc'], x['attempt_id']) == (pid, inc, attempt_id)
            and own.get('xfer_attempt') == attempt_id and b['expected_own_term'] == own['term'] == x['expected_own_term']
            and b.get('manifest_cid') == x.get('manifest_cid')
            and b['cut_fold_seq'] == x['cut_fold_seq']
            and b['state_digest'] == x.get('state_digest')
            and ids.sha256(cbor.encode(b['rank_digests'])) == x.get('ready_digest'), D.REFUSED_ATTEMPT)
        require(int(time.time()*1000) < x['deadline_unix_ms'], D.REFUSED_DEADLINE)
        replica = self._replica(r, peer, tx, budget=budget)
        with budget.locked(self.disk._dyn_prepare_lock):
            signed = prepare_ready(self.disk, self.binding, attempt_id, ready, signer_pubkey=signer_pubkey,
                seed=replica_seed, failure_domain=replica['failure_domain'],
                quota=self.staging_quota, run_object=self.ro, deadline=budget.deadline, cancel=budget.cancel)
        budget.check()
        return signed

    def _ack_step0_ready(self, reads, tx, own, xfer, body, ready, pid, inc, signer_pubkey, seed, budget):
        """Durable step-zero bytes. T-46.G still imports/compares both receipts."""
        from mesh.runtime.fleet_formats.consumer import PreparedInstall
        from mesh.runtime.dyn_ownership.handoff import validate_exact_state
        from mesh.runtime.promotion_adoption import BlockInstallState
        block = body['block']
        head = reads.decoded(f'head/{block}', HEAD)
        require(own is not None and xfer is None and head is not None
                and (own['holder_pid'], own['holder_inc'], own['term'], own['state']) == (pid, inc, 1, 'ACTIVE')
                and body['expected_own_term'] == head['term'] == 1
                and body.get('head_digest') == ids.sha256(reads.get(f'head/{block}').value)
                and 'manifest_cid' not in body and body['cut_fold_seq'] == head['fold_seq'],
                D.REFUSED_ATTEMPT, 'step-zero READY differs from original owner/head')
        assignment = reads.decoded(S.rest('assignment', block, 1), S.OPENING_ASSIGNMENT)
        receipt = reads.decoded(S.rest('op', T.q_key('genesis-assignment', block, 1)), S.OPERATION_RECEIPT)
        require(assignment is not None and receipt is not None, D.REFUSED_RECEIPT, 'original assignment/receipt absent')
        semantic = {k: v for k, v in assignment.items() if k not in ('v', 'q')}
        decision = {k: receipt[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}
        now = int(time.time()*1000)
        require(S.binding_of(assignment) == S.binding_of(receipt) == S.binding_of(self.binding)
                and assignment['run_object_cid'] == ids.cid(self.owner_policy.signed)
                and (assignment['block'], assignment['holder_pid'], assignment['holder_inc'], assignment['own_term']) ==
                    (block, pid, inc, 1) and assignment['head_digest'] == body['head_digest']
                and assignment['q'] == receipt['q'] == T.q_key('genesis-assignment', block, 1)
                and receipt['result'] == 'OK' and receipt['payload_hash'] == T.payload_hash(semantic)
                and receipt['decision_digest'] == ids.sha256(cbor.encode(decision))
                and {f'own/{block}', f'head/{block}', S.rest('assignment', block, 1)} <= set(receipt['affected_keys']),
                D.REFUSED_RECEIPT, 'step-zero original assignment differs')
        require(assignment['assigned_unix_ms'] <= now < assignment['assigned_unix_ms'] + self.ro['timing']['T_ready'],
                D.REFUSED_DEADLINE, 'original step-zero READY window elapsed')
        from mesh.runtime import native_ready_publication as native_ready
        if native_ready.enabled(self.ro):
            preverified = native_ready.preverify_from_reads(
                self,
                reads,
                body,
                pid,
                inc,
                signer_pubkey,
                deadline=budget.deadline,
                cancel=budget.cancel,
            )
            installed = native_ready.validate(
                self,
                reads,
                tx,
                body,
                pid,
                inc,
                signer_pubkey,
                preverified=preverified,
            )
        elif self.cpu_ownership is not None:
            installed = self._cpu_initial_installed(reads, signer_pubkey)
        else:
            require(self.candidate_source is not None and callable(getattr(self.candidate_source, 'installed', None))
                    and callable(getattr(self.candidate_source, 'installed_keys', None)),
                    D.RETRY_UNAVAILABLE, 'independent installed step-zero state source unavailable')
            installed = self.candidate_source.installed(head, reads)
        if native_ready.enabled(self.ro) and getattr(installed, 'exact_state_verified', False):
            require(installed.state_digest == body['state_digest']
                    and list(installed.rank_digests) == body['rank_digests'], D.REFUSED_DIGEST,
                    'step-zero READY differs from complete installed state')
        else:
            require(type(installed) is PreparedInstall, D.REFUSED_RECEIPT, 'full prepared installed state required')
            state = BlockInstallState(installed.geometry, installed.block, installed.components)
            validate_exact_state(state, head_bytes=reads.get(f'head/{block}').value,
                                 binding=S.binding_of(self.binding), run_object=self.ro)
            require(state.to_bytes() == installed.raw and state.state_digest == body['state_digest']
                    and list(state.rank_digests()) == body['rank_digests'], D.REFUSED_DIGEST,
                    'step-zero READY differs from complete installed state')
        peer = ids.peer_id(envelope.pubkey_of_seed(seed))
        replica = self._replica(reads, peer, tx, budget=budget)
        budget.check()
        with budget.locked(self.disk._dyn_prepare_lock):
            signed = prepare_ready(self.disk, self.binding, body['attempt_id'], ready,
                signer_pubkey=signer_pubkey, seed=seed, failure_domain=replica['failure_domain'],
                quota=self.staging_quota, run_object=self.ro, deadline=budget.deadline, cancel=budget.cancel)
        budget.check()
        return signed

    def _cpu_initial_installed(self, reads, signer_pubkey):
        """Read and physically validate the original full E state on this disk."""
        from mesh.participant.backends.cpu_owner import CpuOwnerState
        from mesh.runtime import fleet_cpu_state as C, fleet_state_pages as P
        from mesh.runtime.fleet_formats.adapters import load_block
        from mesh.runtime.promotion_adoption import BlockInstallState, verify_committed_frames
        head = reads.decoded('head/0', HEAD)
        require(head is not None and (head['block'],head['term'],head['fold_seq']) == (0,1,1), D.REFUSED_PREDECESSOR)
        payloads = verify_committed_frames(reads.get('head/0').value, binding=S.binding_of(self.binding),
            pubkey=signer_pubkey, block=0, fetch_blob=self._cpu_source_blob)
        require(len(payloads) == 1, D.REFUSED_RECEIPT)
        raw = _payload(payloads[0])['model']
        descriptor = P.describe(raw,run_object=self.ro,block=0,term=1,fold_seq=1)
        if descriptor is not None:
            raw, _ = P.read(descriptor,self._cpu_source_blob,run_object=self.ro,collect=True)
        state = load_block(raw,geometry=C.geometry(self.ro),block=0,
            expected_digest=ids.sha256(raw),state_type=BlockInstallState)
        state = CpuOwnerState._pin(state,self.ro,reads.get('head/0').value)
        return C.prepare_initial_install(state,self.ro,head_bytes=reads.get('head/0').value,fetch=self._cpu_source_blob)

    def import_step0_ready(self, pid, inc, attempt_id, ready, signed, *, signer_pubkey,
                           package_digest, deadline, leader):
        """Original step-zero READY and its two physical copies, in one E CAS.

        This creates neither ownership nor training permission. T-46.G still
        consumes the committed READY, its receipt set, F and both FAA states.
        """
        from mesh.runtime.dyn_ownership.receipts import verify_set, replica_keys
        from mesh.runtime import native_ready_publication as native_ready
        if native_ready.enabled(self.ro):
            return native_ready.import_ready(self,pid,inc,attempt_id,ready,signed,signer_pubkey=signer_pubkey,
                package_digest=package_digest,deadline=deadline,leader=leader)
        require(self.cpu_ownership is not None, D.REFUSED_POLICY)
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        require(leader is not None, D.RETRY_NOT_LEADER)
        body = S.ownership_schema('ready',self.ro).decode(envelope.verify('ready',ready,signer_pubkey).body_bytes)
        require(ids.participant_id(signer_pubkey) == pid and body['attempt_id'] == attempt_id
            and (body['participant_id'],body['target_pid'],body['target_inc']) == (pid,pid,inc)
            and S.binding_of(body) == S.binding_of(self.binding), D.REFUSED_BINDING)
        rs = RECEIPT_SET.encode(ready_receipt_set(self.binding,attempt_id,signed))
        block = body['block']
        key, receipt_key = S.rest('ready',block,attempt_id), S.rest('receipt','ready',block,attempt_id)
        q = T.q_key('opening-ready',block,attempt_id)
        semantic = dict(ready=ready,receipt_set=rs)
        scope = T.q_key('opening-ready',pid,inc)
        replay = S.rest('replay','index',scope)
        keys = ['lineage','policy','own/0','head/0','xfer/0','assignment/0/1',
            'op/'+T.q_key('genesis-assignment',0,1),key,receipt_key,replay,
            *self.auth_keys(pid,inc),*self.cpu_ownership.keys(pid,inc),*replica_keys(rs)]

        def build(reads):
            tx = self._base(reads,self.p).leader(leader,service='publication')
            self.authorize(tx,reads,pid,inc)
            self.cpu_ownership.authorize(tx,reads,self.ro,pid,inc,now_ms=time.time_ns()//1_000_000)
            self._package(reads,package_digest)
            require(reads.decoded('policy',S.POLICY_COPIES)['run_status'] == 'GENESIS',D.REFUSED_STATE)
            # Re-run all full-state, original-window, term and head checks.
            # No new receipt is signed by this import; these are carried bytes.
            installed = self._cpu_initial_installed(reads,signer_pubkey)
            require(installed.raw and installed.rank_digests == tuple(body['rank_digests'])
                and ids.sha256(installed.raw) == body['state_digest'],D.REFUSED_DIGEST)
            own = reads.decoded('own/0',OWN)
            assignment = reads.decoded('assignment/0/1',S.OPENING_ASSIGNMENT)
            receipt = reads.decoded('op/'+T.q_key('genesis-assignment',0,1),S.OPERATION_RECEIPT)
            require(block == 0 and own is not None and assignment is not None and receipt is not None
                and (own['holder_pid'],own['holder_inc'],own['term'],own['state']) == (pid,inc,1,'ACTIVE')
                and reads.get('xfer/0') is None and body['expected_own_term'] == 1
                and body.get('head_digest') == assignment['head_digest'] == ids.sha256(reads.get('head/0').value)
                and body['cut_fold_seq'] == 1 and 'manifest_cid' not in body,D.REFUSED_ATTEMPT)
            require(assignment['assigned_unix_ms'] <= time.time_ns()//1_000_000
                < assignment['assigned_unix_ms']+self.ro['timing']['T_ready'],D.REFUSED_DEADLINE)
            require(S.binding_of(assignment) == S.binding_of(receipt) == S.binding_of(self.binding)
                and assignment['run_object_cid'] == ids.cid(self.owner_policy.signed)
                and (assignment['holder_pid'],assignment['holder_inc'],assignment['own_term']) == (pid,inc,1)
                and assignment['q'] == receipt['q'] == T.q_key('genesis-assignment',0,1)
                and receipt['result'] == 'OK' and receipt['payload_hash'] == T.payload_hash(
                    {k:v for k,v in assignment.items() if k not in ('v','q')})
                and receipt['decision_digest'] == T.payload_hash({k:receipt[k]
                    for k in ('q','payload_hash','result','affected_keys')})
                and {'assignment/0/1','head/0','own/0'} <= set(receipt['affected_keys']),D.REFUSED_RECEIPT)
            for k in ('own/0','head/0','xfer/0','assignment/0/1','op/'+assignment['q']):
                tx.row(k,reads.get(k))
            verify_set(reads,tx,key=receipt_key,receipt_set=rs,binding=S.binding_of(self.binding),
                kind='ready',block=block,attempt_id=attempt_id,raw=ready,body=body,read_blob=self._cpu_source_blob)
            tx.absent(key).put(key,ready)
            tx.charge_replay(scope,reads.get(replay),live_window=self.ro['replay_window_keys'],
                source_lineage=self.binding['lineage_id'])
            tx.receipt(q,T.payload_hash(semantic),'OK',self.binding)
            require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            return tx

        return T.commit(self.store,self.p,q=q,phash=T.payload_hash(semantic),read_suffixes=keys,build=build,attempts=1)

    def _receipts(self, r, tx, q, heads, frames, *, receipt_raw=None):
        key = S.rest('receipt', 'fold', q)
        row = r.get(key)
        require(row is not None or receipt_raw is not None, D.REFUSED_RECEIPT)
        raw_receipt = row.value if receipt_raw is None else receipt_raw
        require(row is None or row.value == raw_receipt, D.PAYLOAD_FORK)
        validate_fold_receipts(raw_receipt, binding=self.binding, partition=self.p.partition,
            q=q, heads=heads, frames=frames, replica=lambda peer: self._replica(r, peer, tx))
        tx.row(key, row)

    def import_fold_receipts(self, pid, inc, q, heads, frames, signed, *, signer_pubkey,
                             deadline, package_digest, leader=None):
        """T-58 local closure: two signed fsync/readbacks, own/auth/fence, E CAS.

        Receipt bytes alone confer no head authority. The subsequent Publish
        rechecks this exact row and all original live publication guards.
        """
        receipt = receipt_set(self.binding, q, signed, partition=self.p.partition)
        raw = RECEIPT_SET.encode(receipt)
        operation = T.q_key('import-fold', q)
        phash = T.payload_hash(dict(pid=pid, inc=inc, q=q, heads=heads, frames=frames, receipts=raw))
        key = S.rest('receipt', 'fold', q)
        scope = T.q_key('publication', pid, inc)
        replay = S.rest('replay', 'index', scope)
        keys = ['lineage', 'policy', *self.auth_keys(pid, inc), key,
                replay,
                *[S.rest('relay-copy', peer) for peer in receipt['replica_ids']],
                *[S.rest('own', h['block']) for h in heads]]
        if self.home is not None:
            keys += ['genesis', 'route']
        else:
            require(type(leader) is T.ElectionGuard, D.RETRY_NOT_LEADER)
            keys.append(leader.suffix)
        require(ids.participant_id(signer_pubkey) == pid and len(heads) == len(frames) > 0, D.REFUSED_BINDING)
        # Pre-verify immutable frame & state-page closures outside T.commit's
        # etcd read->CAS window so multi-GiB page verification does not collide
        # with 10s auth-freshness ticks or trigger duplicate multi-GiB passes.
        verified_frames = {}
        try:
            r0 = self._read(self.p, [*keys, S.rest('op', operation)])
            if r0.get(S.rest('op', operation)) is None:
                tx0 = self._base(r0, self.p)
                if self.home is None:
                    tx0.leader(leader, service='publication')
                self.authorize(tx0, r0, pid, inc)
                self._package(r0, package_digest)
                for head, frame in zip(heads, frames):
                    HEAD.validate(head)
                    self._block_home(head['block'])
                    own = r0.decoded(S.rest('own', head['block']), OWN)
                    require(own is not None and (own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
                            (pid, inc, head['term'], 'ACTIVE'), D.REFUSED_TERM)
                    fh, payload = decode_frame(frame, signer_pubkey)
                    require(S.binding_of(fh) == S.binding_of(self.binding) and
                        (fh['block'], fh['term'], fh['fold_seq']) == (head['block'], head['term'], head['fold_seq'])
                        and head['frame_cids'] == [ids.cid(frame)] and
                        head['frame_bindings'] == [frame_binding(fh)] and head['chain_hash'] == fh['chain_hash'], D.REFUSED_DIGEST)
                    self._model_pages(fh, payload, deadline=deadline, retain_pages=False)
                    verified_frames[head['frame_cids'][0]] = (fh, payload)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))

        def build(r):
            tx = self._base(r, self.p)
            if self.home is None:
                tx.leader(leader, service='publication')
            self.authorize(tx, r, pid, inc)
            self._package(r, package_digest)
            for head, frame in zip(heads, frames):
                HEAD.validate(head)
                self._block_home(head['block'])
                own = r.decoded(S.rest('own', head['block']), OWN)
                require(own is not None and (own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
                        (pid, inc, head['term'], 'ACTIVE'), D.REFUSED_TERM)
                cached = verified_frames.get(head['frame_cids'][0])
                if cached is None:
                    fh, payload = decode_frame(frame, signer_pubkey)
                    require(S.binding_of(fh) == S.binding_of(self.binding) and
                        (fh['block'], fh['term'], fh['fold_seq']) == (head['block'], head['term'], head['fold_seq'])
                        and head['frame_cids'] == [ids.cid(frame)] and
                        head['frame_bindings'] == [frame_binding(fh)] and head['chain_hash'] == fh['chain_hash'], D.REFUSED_DIGEST)
                    self._model_pages(fh, payload, deadline=deadline, retain_pages=False)
                tx.row(S.rest('own', head['block']), r.get(S.rest('own', head['block'])))
            self._receipts(r, tx, q, heads, frames, receipt_raw=raw)
            require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
            self.disk.dyn_stage_preparations(self.binding, [('evl-frame', f) for f in frames],
                participant=pid, quota=self.staging_quota,
                refs=[dict(domain='ownership', key=S.rest('fold-batch', q), kind='fold', q=q)])
            tx.put(key, raw)
            tx.charge_replay(scope, r.get(replay), live_window=self.ro['replay_window_keys'],
                            source_lineage=self.binding['lineage_id'])
            tx.receipt(operation, phash, 'OK', self.binding)
            return tx
        return T.commit(self.store, self.p, q=operation, phash=phash, read_suffixes=keys, build=build, attempts=2)

    def ack_fold(self, pid, inc, q, heads, *, signer_pubkey, replica_seed, deadline, package_digest, cancel=None):
        """Production signed fold readback producer on this authenticated home."""
        require(time.monotonic() < deadline and 0 < len(heads) <= self.ro['limits']['expert_publish_blocks'], D.REFUSED_LIMIT)
        budget = self._preparation_budget(deadline, cancel)
        budget.check()
        peer = ids.peer_id(envelope.pubkey_of_seed(replica_seed))
        keys = ['lineage', 'policy', *self.auth_keys(pid, inc), S.rest('relay-copy', peer),
                *[S.rest('own', h['block']) for h in heads]]
        r = self._read(self.p, keys)
        tx = self._base(r, self.p)
        self.authorize(tx, r, pid, inc)
        self._package(r, package_digest)
        replica = self._replica(r, peer, tx)
        frames = []
        page_cids = []
        require(ids.participant_id(signer_pubkey) == pid, D.REFUSED_SIGNATURE)
        for h in heads:
            HEAD.validate(h)
            self._block_home(h['block'])
            own = r.decoded(S.rest('own', h['block']), OWN)
            require(own is not None and (own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
                    (pid, inc, h['term'], 'ACTIVE'), D.REFUSED_TERM)
            frame = self.disk.dyn_read_blob(self.binding, h['frame_cids'][0])
            fh, payload = decode_frame(frame, signer_pubkey)
            require(S.binding_of(fh) == S.binding_of(self.binding) and
                    (fh['block'], fh['term'], fh['fold_seq']) == (h['block'], h['term'], h['fold_seq'])
                    and h['frame_bindings'] == [frame_binding(fh)] and h['chain_hash'] == fh['chain_hash'], D.REFUSED_DIGEST)
            # Validate full state without retaining all raw page bytes simultaneously with the reconstructed state buffer.
            self._model_pages(fh, payload, deadline=budget.deadline, cancel=budget.cancel, retain_pages=False)
            page_cids.extend(self._descriptor_page_cids(fh, payload, budget=budget))
            frames.append(frame)
        use_off_gil_pages = (
            bool(page_cids)
            and self.ro.get('state_paging', {}).get('v') == 4
            and hasattr(self.disk, 'dyn_attach_staged_refs')
            and hasattr(self.disk, 'dyn_resolve_blob_paths')
        )
        if use_off_gil_pages:
            signed = prepare_fold(self.disk, self.binding, q, heads, frames, seed=replica_seed,
                failure_domain=replica['failure_domain'], partition=self.p.partition,
                run_object=self.ro, quota=self.staging_quota, deadline=budget.deadline, cancel=budget.cancel,
                verified_page_cids=page_cids)
        else:
            if page_cids and hasattr(self.disk, 'dyn_read_blobs_batch'):
                verified_pages = self.disk.dyn_read_blobs_batch(self.binding, page_cids, budget=budget)
            else:
                verified_pages = {cid: self.disk.dyn_read_blob(self.binding, cid, budget=budget) for cid in dict.fromkeys(page_cids)}
            signed = prepare_fold(self.disk, self.binding, q, heads, frames, seed=replica_seed,
                failure_domain=replica['failure_domain'], partition=self.p.partition,
                run_object=self.ro, quota=self.staging_quota, deadline=budget.deadline, cancel=budget.cancel,
                state_pages=verified_pages)
        budget.check()
        return signed

    def _trained_inputs(self, head, body):
        """Original signed contribution, payload and page descriptor for each stream."""
        if self.cpu_trained_consumer is None or head['fold_seq'] != 2:
            return
        from mesh.runtime.fleet_cpu_contribution import PAYLOAD
        from mesh.runtime import fleet_state_pages as pages
        for entry in body['contribution_ids']:
            producer = entry['stream_id']
            signed, payload = self.disk.dyn_cpu_contribution(self.binding, producer, 1, entry['seq'])
            descriptor = pages.describe(PAYLOAD.decode(payload)['model'], run_object=self.ro,
                block=0, term=1, fold_seq=2)
            require(descriptor is not None, D.REFUSED_BINDING)
            yield producer, (ids.cid(signed), ids.cid(payload)), descriptor

    def _preverify_publish_frames(self, pid, inc, q, heads, *, deadline, signer_pubkey):
        """Pre-verify immutable frame & state-page closures outside _dyn_prepare_lock and T.commit's etcd CAS window."""
        if not (isinstance(heads, list) and 0 < len(heads) <= self.ro['limits']['expert_publish_blocks']):
            return {}
        if signer_pubkey is None or ids.participant_id(signer_pubkey) != pid:
            return {}
        for h in heads:
            HEAD.validate(h)
            self._block_home(h['block'])
        r0 = self._read(self.p, ['lineage', 'policy', *self.auth_keys(pid, inc),
                                 S.rest('op', q), *[f'own/{h["block"]}' for h in heads]])
        if r0.get(S.rest('op', q)) is not None:
            return {}
        tx0 = self._base(r0, self.p)
        self.authorize(tx0, r0, pid, inc)
        verified = {}
        for head in heads:
            block = head['block']
            own = r0.decoded(f'own/{block}', OWN)
            require(own is not None and own['block'] == block
                and (own['holder_pid'], own['holder_inc'], own['term']) == (pid, inc, head['term']), D.REFUSED_TERM)
            require(own['state'] == 'ACTIVE', D.REFUSED_STATE)
            frame = self.disk.dyn_read_blob(self.binding, head['frame_cids'][0])
            fh, payload = decode_frame(frame, signer_pubkey)
            self._model_pages(fh, payload, deadline=deadline, retain_pages=False)
            pcids = self._descriptor_page_cids(fh, payload)
            preverified_initial = None
            from mesh.runtime.native_first_proof import NativeFirstProofSource
            from mesh.runtime.native_initial_fold import selected as initial_selected
            from mesh.runtime.native_trained_effect import selected as trained_selected
            if (self.ro.get('state_paging', {}).get('v') == 4
                    and initial_selected(self.ro, head)
                    and not trained_selected(self.ro, head)):
                sink = getattr(self.immutable_source, '__self__', None)
                export_dirs = []
                if sink is not None:
                    for attr in ('_immutable_dir', 'directory'):
                        d = getattr(sink, attr, None)
                        if d is not None:
                            export_dirs.append(d)
                model_bytes = _payload(payload)['model']
                from mesh.runtime import fleet_native_pages as native_pages, fleet_state_pages as pages
                desc = pages.describe(model_bytes, run_object=self.ro,
                                      block=fh['block'], term=fh['term'], fold_seq=fh['fold_seq'])
                if (export_dirs and desc is not None and desc['v'] == 5
                        and desc['byte_length'] >= native_pages.OFF_GIL_STATE_THRESHOLD_BYTES):
                    need_w6 = ('verification_policy' in self.ro
                               and type(self.candidate_source) is NativeFirstProofSource)
                    initial = (self.candidate_source.initial if need_w6
                               else self._expert_components(head)[1].initialization)
                    root_cid = initial.owners[block]['cid']
                    local = getattr(self.store, '_local', None)
                    preverified_initial = native_pages.verify_initial_publish_off_gil(
                        self.ro, export_dirs, root_cid, block, model_bytes, head['consumed_vector_cid'],
                        include_w6=need_w6,
                        deadline=deadline, cancel=getattr(local, 'cancelled', None),
                    )
            verified[head['frame_cids'][0]] = (frame, fh, payload, pcids, preverified_initial)
        return verified

    def publish(self, pid, inc, q, heads, **kwargs):
        from mesh.runtime.committed_reads import ReadBudget
        with self.store.request_deadline(kwargs['deadline']), ExitStack() as scope:
            # The physical preparation lock protects both the quorum effect
            # and its durable references. An abandoned waiter owns neither.
            local = getattr(self.store, '_local', None)
            inherited = getattr(local, 'deadline', None)
            deadline = kwargs['deadline'] if inherited is None else min(kwargs['deadline'], inherited)
            budget = ReadBudget(deadline, getattr(local, 'cancelled', None))
            try:
                budget.check()
                verified_frames = self._preverify_publish_frames(
                    pid, inc, q, heads, deadline=deadline, signer_pubkey=kwargs.get('signer_pubkey'))
            except DynError as exc:
                return T.Outcome(exc.status, detail=str(exc))
            except (StoreUnavailable, StoreError) as exc:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            try:
                scope.enter_context(budget.locked(self.disk._dyn_prepare_lock))
            except DynError as exc:
                return T.Outcome(exc.status, detail=str(exc))
            outcome = self._publish(pid, inc, q, heads, _verified_frames=verified_frames, **kwargs)
            if outcome.ok:
                ref = dict(domain='ownership', key=S.rest('fold-batch', q),
                           payload_hash=T.payload_hash(dict(pid=pid, inc=inc, q=q, heads=heads)))
                from mesh.runtime import fleet_state_pages as pages
                prepared = {pid: [cid for head in heads for cid in head['frame_cids']+[ids.cid(HEAD.encode(head))]]}
                for head in heads:
                    cached = verified_frames.get(head['frame_cids'][0])
                    if cached is not None:
                        frame, _fh, payload, pcids, *_ = cached
                        prepared[pid].extend(pcids)
                    else:
                        frame = self.disk.dyn_read_blob(self.binding, head['frame_cids'][0])
                        size = struct.unpack('>I', frame[:4])[0]
                        payload = frame[4+size:]
                        prepared[pid].extend(self._descriptor_page_cids(head, payload))
                    for producer, packet, descriptor in self._trained_inputs(head, _payload(payload)):
                        prepared.setdefault(producer, []).extend(packet)
                        prepared[pid].extend(pages.read(descriptor, self._cpu_source_blob, run_object=self.ro)[1])
                for producer, cids in prepared.items():
                    self.disk.dyn_reference_preparations(self.binding, dict.fromkeys(cids), ref,
                        committed=True, participant=producer)
            return outcome

    def _publish(self, pid, inc, q, heads, *, deadline, signer_pubkey=None, package_digest=None, boundary=None, chunk=0, _verified_frames=None):
        """T-23.E/N atomic batch; receipt import is an A T-58 prerequisite.

        signer_pubkey is the verified B HandlerContext.signer_key.
        """
        try:
            require(isinstance(heads, list) and 0 < len(heads) <= self.ro['limits']['expert_publish_blocks'], D.REFUSED_LIMIT)
            check_iarray(heads, ('block',))
            for h in heads:
                HEAD.validate(h)
                self._block_home(h['block'])
            boundary = heads[0]['fold_seq'] if boundary is None else boundary
            require(type(boundary) is int and boundary >= 0 and type(chunk) is int and chunk >= 0
                and q == fold_q(pid, inc, boundary, chunk, partition=self.p.partition), D.REFUSED_BINDING,
                'T-23 q must bind holder/inc/boundary/partition/chunk')
            # B's participant id is SHA-256 of its key, not a reversible key.
            require(signer_pubkey is not None, D.REFUSED_SIGNATURE, 'publish requires B verified signer key')
            require(ids.participant_id(signer_pubkey) == pid, D.REFUSED_SIGNATURE)
            scope = T.q_key('publication', pid, inc)
            replay = S.rest('replay', 'index', scope)
            suffixes = ['lineage', 'policy', 'genesis', *self.auth_keys(pid, inc), f'owner-eligibility/{pid}',
                S.rest('receipt', 'fold', q), S.rest('fold-batch', q), replay]
            if self.cpu_ownership is not None:
                suffixes += self.cpu_ownership.keys(pid, inc)
                suffixes += ['assignment/0/1', 'op/'+T.q_key('genesis-assignment', 0, 1)]
            for h in heads:
                suffixes += [f'own/{h["block"]}', f'head/{h["block"]}', f'verifier/{h["block"]}']
                suffixes += list(self._candidate_keys(h))
                suffixes += list(self._expert_keys(h))
            # Discover receipt replica keys at one cut; build rechecks exact
            # ReceiptSet bytes and adds these rows to the same guarded txn.
            receipt_row, _ = self.store.get(self.p.key(S.rest('receipt', 'fold', q)))
            if receipt_row is not None:
                rs = RECEIPT_SET.decode(receipt_row.value)
                suffixes += [S.rest('relay-copy', peer) for peer in rs['replica_ids']]
            phash = T.payload_hash(dict(pid=pid, inc=inc, q=q, heads=heads))
            verified_publish_frames = dict(_verified_frames) if _verified_frames else {}

            def build(r):
                tx = self._base(r, self.p)
                committed_clock = self.clock.sample()
                self._package(r, package_digest, committed_clock)
                route = r.decoded('route', S.ROUTE_RECORD)
                require(route is not None and route['route_generation'] == self.ro['route_generation']
                    and (self.home is not None or route['ranges'] == [0]) and route['run_object_cid'] ==
                    S.POLICY_COPIES.decode(r.get('policy').value)['run_object_cid'], D.REFUSED_BINDING,
                    'Stage 1 sealed ownership range must be singleton range 0')
                pt = self.authorize(tx, r, pid, inc)
                ek = f'owner-eligibility/{pid}'
                eligibility = r.decoded(ek, M.OWNER_ELIGIBILITY)
                policy = S.POLICY_COPIES.decode(r.get('policy').value)
                cap_raw = self.disk.dyn_read_blob(self.binding, policy['capability_limits'])
                # T-06.E owns the sealed AT-1 measurements and class proof.
                # E pins that policy's exact bytes through Q(policy)'s CID;
                # it neither invents a class default nor redefines cap schema.
                cap = ids.sha256(cap_raw)
                if self.cpu_ownership is not None:
                    if self.source_blob is None:
                        self.cpu_ownership.authorize(tx, r, self.ro, pid, inc, now_ms=time.time_ns()//1_000_000)
                    else:
                        # The nested quorum byte lookup cannot extend this
                        # original publication deadline (ControlStore takes min).
                        with self.store.request_deadline(deadline):
                            self.cpu_ownership.authorize(tx, r, self.ro, pid, inc, now_ms=time.time_ns()//1_000_000)
                else:
                    require(eligibility is not None and eligibility['owner_eligibility']
                        and eligibility['participant_id'] == pid and eligibility['incarnation'] == inc
                        and eligibility['participant_term'] == pt['participant_term']
                        and eligibility['source_generation'] >= pt['source_generation']
                        and eligibility['source_digest'] == pt['source_digest']
                        and eligibility['capacity_class'] in self.ro['allowed_capacity_classes']
                        and eligibility['capability_policy_digest'] == cap, D.REFUSED_ROLE)
                    tx.row(ek, r.get(ek))
                frames = []
                prepared = {pid: []}
                assignment_receipts = 0
                for head in heads:
                    block = head['block']
                    require(block < self.ro['geometry']['B'], D.REFUSED_BINDING)
                    ok, relay_b, root = f'own/{block}', f'head/{block}', f'root/head/{block}'
                    own = r.decoded(ok, OWN)
                    require(own is not None and own['block'] == block
                        and (own['holder_pid'], own['holder_inc'], own['term']) == (pid, inc, head['term']), D.REFUSED_TERM)
                    require(own['state'] == 'ACTIVE', D.REFUSED_STATE)
                    previous = r.decoded(relay_b, HEAD)
                    require(head['fold_seq'] == (1 if previous is None else previous['fold_seq']+1)
                        and head['previous_head_digest'] == (ZERO if previous is None else ids.sha256(HEAD.encode(previous))), D.REFUSED_PREDECESSOR)
                    # C-RC2-55.4: only the sealed policy's presence enables
                    # this binding; pin the exact signed row in the same CAS.
                    from mesh.runtime.native_trained_effect import pending_key, selected as trained_round
                    proof_key = pending_key(self.ro,head)
                    candidate_binding(self.ro, head, r.get(proof_key))
                    if trained_round(self.ro,head):
                        require(previous is not None,D.REFUSED_PREDECESSOR)
                        candidate_binding(self.ro, previous, r.get(f'verifier/{block}'))
                        tx.row(proof_key,r.get(proof_key)).row(f'verifier/{block}',r.get(f'verifier/{block}'))
                        from mesh.runtime.native_trained_history import first_signature_key
                        archive = first_signature_key(block)
                        tx.absent(archive).put(archive, r.get(f'verifier/{block}').value)
                        tx.put(f'verifier/{block}',r.get(proof_key).value)
                    if 'verification_policy' in self.ro:
                        require(self.candidate_source is not None, D.REFUSED_RECEIPT,
                                'enabled publication requires the full W6 candidate proof bundle')
                    cached = verified_publish_frames.get(head['frame_cids'][0])
                    preverified_initial = None
                    if cached is not None:
                        frame, fh, payload, pcids, preverified_initial = cached
                        prepared[pid].extend(head['frame_cids'])
                        prepared[pid].extend(pcids)
                    else:
                        frame = self.disk.dyn_read_blob(self.binding, head['frame_cids'][0])
                        fh, payload = decode_frame(frame, signer_pubkey)
                        prepared[pid].extend(head['frame_cids'])
                        self._model_pages(fh, payload, deadline=deadline, retain_pages=False)
                        prepared[pid].extend(self._descriptor_page_cids(fh, payload))
                    b = _payload(payload)
                    screen_plan = self._expert(tx, r, head, b, previous, preverified=preverified_initial)
                    if not trained_round(self.ro, head):
                        self._candidate(tx, r, head, b['model'], screen_plan, preverified=preverified_initial)
                    if self.ro.get('native_initialization', {}).get('v') == 3 and (previous is None or trained_round(self.ro,head)):
                        from mesh.runtime.native_first_proof import NativeFirstProofSource
                        require(type(self.candidate_source) is NativeFirstProofSource, D.REFUSED_RECEIPT)
                        self.candidate_source.stage_time(tx, r, head, q=q, committed=committed_clock)
                    for producer, packet, descriptor in self._trained_inputs(head, b):
                        prepared.setdefault(producer, []).extend(packet)
                        prepared[pid].extend(descriptor['page_cids'])
                    require(S.binding_of(fh) == S.binding_of(self.binding), D.WRONG_RUN)
                    require((fh['block'], fh['term'], fh['fold_seq']) == (block, own['term'], head['fold_seq'])
                        and head['frame_bindings'] == [frame_binding(fh)] and head['chain_hash'] == fh['chain_hash'], D.REFUSED_TERM)
                    require(fh['prev_chain_hash'] == (ZERO if previous is None else previous['chain_hash']), D.REFUSED_PREDECESSOR)
                    require(b['prior_consumed_vector'] == ([] if previous is None else previous['consumed_vector'])
                        and b['new_consumed_vector'] == head['consumed_vector'], D.REFUSED_BINDING)
                    self._clock(b['clock'], committed_clock)
                    if not b['contribution_ids']:
                        require(b['prior_consumed_vector'] == b['new_consumed_vector'], D.REFUSED_BINDING)
                        if previous is not None:
                            old = self.disk.dyn_read_blob(self.binding, previous['frame_cids'][0])
                            n = struct.unpack('>I', old[:4])[0]
                            require(_payload(old[4+n:])['model'] == b['model'], D.REFUSED_DIGEST,
                                    'T-23.N must preserve model bytes')
                    frames.append(frame)
                    tx.row(ok, r.get(ok)).row(relay_b, r.get(relay_b))
                    if 'verification_policy' in self.ro:
                        tx.row(f'verifier/{block}', r.get(f'verifier/{block}'))
                    else:
                        tx.absent(f'verifier/{block}')
                    head_raw = HEAD.encode(head)
                    cid = self.disk.dyn_stage_preparations(self.binding, [('head', head_raw)],
                        participant=pid, quota=self.staging_quota,
                        refs=[dict(domain='ownership', key=S.rest('fold-batch', q), payload_hash=phash)])[0]
                    # A0-24: derive root generation/term from the guarded head;
                    # no independently incremented root predecessor authority.
                    tx.put(relay_b, head_raw).put(root, S.RETENTION_ROOT.encode(dict(v=1,
                        term=head['fold_seq'], object=str(block), root_kind='head',
                        cid=cid, source_decision=ids.sha256(head_raw), pin_generation=head['fold_seq'])))
                    if self.cpu_ownership is not None and previous is None:
                        # The first full E head completes the ORIGINAL planner
                        # assignment. Its clock belongs to CpuInitialOwnership;
                        # publishing/restarting must never restart T_ready.
                        origin = r.decoded('cpu-owner-bootstrap', S.CPU_OWNER_BOOTSTRAP)
                        require(origin is not None and (block, head['term'], head['fold_seq']) == (0, 1, 1)
                            and (origin['holder_pid'], origin['holder_inc'], origin['own_term']) == (pid, inc, 1),
                            D.REFUSED_RECEIPT)
                        assignment_key = S.rest('assignment', block, 1)
                        assignment_q = T.q_key('genesis-assignment', block, 1)
                        assignment = dict(v=2, **S.binding_of(self.binding),
                            run_object_cid=origin['run_object_cid'], block=block, holder_pid=pid,
                            holder_inc=inc, own_term=1, head_digest=ids.sha256(head_raw),
                            assigned_unix_ms=origin['assigned_unix_ms'], q=assignment_q)
                        tx.absent(assignment_key).put(assignment_key, S.OPENING_ASSIGNMENT.encode(assignment))
                        # Pin the OwnRow in this same effect, including its
                        # value in the assignment receipt's affected inventory.
                        tx.put(ok, r.get(ok).value)
                        tx.receipt(assignment_q, T.payload_hash({k:v for k,v in assignment.items()
                            if k not in ('v', 'q')}), 'OK', self.binding)
                        assignment_receipts += 1
                    from mesh.runtime.native_initial_fold import selected
                    if selected(self.ro,head):
                        require(previous is None,D.REFUSED_PREDECESSOR)
                        self._expert_components(head)[1].assignment(tx,r,head)
                        assignment_receipts += 1
                self._receipts(r, tx, q, heads, frames)
                # A lost quorum reply can precede every local committed mark.
                # Reclaim resolves each original preparation against this exact
                # fold receipt, including the input pages absent from its output.
                ref = dict(domain='ownership', key=S.rest('fold-batch', q), payload_hash=phash)
                for producer, cids in prepared.items():
                    self.disk.dyn_reference_preparations(self.binding, dict.fromkeys(cids), ref, participant=producer)
                tx.charge_replay(scope, r.get(replay), slots=1+assignment_receipts,
                                 live_window=self.ro['replay_window_keys'],
                                 source_lineage=self.binding['lineage_id'])
                tx.absent(S.rest('fold-batch', q))
                aliases = []
                if any(trained_round(self.ro, h) for h in heads):
                    from mesh.runtime.native_trained_history import receipt_key
                    require(len(heads) == 1, D.REFUSED_BINDING)
                    aliases.append(receipt_key(heads[0]['block']))
                receipt = tx.receipt(q, phash, 'OK', self.binding, extra_affected=[S.rest('fold-batch', q), *aliases])
                for alias in aliases:
                    tx.absent(alias).put(alias, S.OPERATION_RECEIPT.encode(receipt))
                tx.put(S.rest('fold-batch', q), S.OPERATION_RECEIPT.encode(receipt))
                require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
                if any(trained_round(self.ro, h) for h in heads):
                    from mesh.runtime.native_trained_effect import pin_publication
                    pin_publication(self.store, tx, r, q)
                elif self.ro.get('native_initialization', {}).get('v') in (2, 3):
                    # W6, the original assignment, and the replica reader each
                    # pin shared rows. Submit every distinct predicate once.
                    tx.compares[:] = list(dict.fromkeys(tx.compares))
                self.last_op_count = tx.op_count
                return tx

            return T.commit(self.store, self.p, q=q, phash=phash, read_suffixes=suffixes,
                            build=build, attempts=2)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except (StoreUnavailable, Compacted):
            return T.Outcome(D.RETRY_UNAVAILABLE)

    def coverage(self, block, *, expected_holder=None):
        """AT-22: a live same-revision OwnRow/HeadRecord/lineage read, no router."""
        r = self._read(self.p, ['lineage', 'policy', f'own/{block}', f'head/{block}', f'verifier/{block}'])
        require(r.get('lineage') is not None and r.get('lineage').value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        self._base(r, self.p)
        own, head = r.decoded(f'own/{block}', OWN), r.decoded(f'head/{block}', HEAD)
        if own is None or head is None:
            return None
        self._block_home(block)
        self._committed_candidate(r, head)
        holder = own['holder_pid'], own['holder_inc'], own['term']
        if own['state'] != 'ACTIVE' or head['term'] != own['term'] or (expected_holder is not None and holder != tuple(expected_holder)):
            return None
        return dict(binding=S.binding_of(self.binding), own=own, head=head, revision=r.revision)

    def install(self, frame, *, signer_pubkey, install, expected_holder=None, deadline=None, cancel=None):
        """L3 seam: verify committed coverage/context/term/G clock before callback."""
        h, payload = decode_frame(frame, signer_pubkey)
        require(S.binding_of(h) == S.binding_of(self.binding), D.WRONG_RUN)
        b = _payload(payload)
        from mesh.runtime import fleet_state_pages as pages
        model = b['model']
        descriptor = pages.describe(model, run_object=self.ro,
            block=h['block'], term=h['term'], fold_seq=h['fold_seq'])
        if descriptor is not None:
            def _install_fetch(cid):
                return self.disk.dyn_read_blob(self.binding, cid)
            if hasattr(self.disk, 'dyn_read_blobs_batch'):
                _install_fetch.read_batch = lambda cids: self.disk.dyn_read_blobs_batch(self.binding, cids)
            model, _ = pages.read(descriptor, _install_fetch,
                run_object=self.ro, deadline=deadline, cancel=cancel, collect=True)
        self._clock(b['clock'])
        # Last external read before the model callback: never apply a holder
        # map cached before a slow clock/blob fetch.
        budget = None
        if self.ro.get('native_initialization', {}).get('v') == 3:
            from mesh.runtime.committed_reads import ReadBudget
            outer_deadline, outer_cancel = self.store.request_context
            limits = [end for end in (deadline, outer_deadline) if end is not None]
            require(limits, D.REFUSED_DEADLINE)
            budget = ReadBudget(min(limits), cancel)
            budget.check()
            require(outer_cancel is None or not outer_cancel.is_set(), D.RETRY_UNAVAILABLE)
            with self.store.request_deadline(budget.deadline):
                proof = self.coverage(h['block'], expected_holder=expected_holder)
        else:
            proof = self.coverage(h['block'], expected_holder=expected_holder)
        require(proof is not None, D.REFUSED_PREDECESSOR, 'no current committed coverage')
        own, head = proof['own'], proof['head']
        require(ids.participant_id(signer_pubkey) == own['holder_pid'], D.REFUSED_SIGNATURE)
        require(h['term'] == own['term'] == head['term'] and h['fold_seq'] == head['fold_seq'], D.REFUSED_TERM)
        require(head['frame_cids'] == [ids.cid(frame)] and head['frame_bindings'] == [frame_binding(h)]
            and head['chain_hash'] == h['chain_hash'], D.REFUSED_DIGEST)
        require(b['new_consumed_vector'] == head['consumed_vector'], D.REFUSED_BINDING)
        if budget is not None:
            budget.check()
            require(outer_cancel is None or not outer_cancel.is_set(), D.RETRY_UNAVAILABLE)
        return install(model)

    def stage_mailbox(self, signed, payload, *, signer_pubkey):
        """B3.7.3 byte preparation only; never returns a durable append ACK.

        Both bytes of a stream fork remain pinned. Neither a local sequence
        nor an ACK cursor can manufacture the missing T-40 MailboxCommit.
        """
        b = MAIL_SIGNED.validate(envelope.verify('mailbox-row', signed, signer_pubkey).body)
        self._mailbox_policy(b['block'])
        require(S.binding_of(b) == S.binding_of(self.binding), D.WRONG_RUN)
        require(ids.participant_id(signer_pubkey) == b['producer_pid'], D.REFUSED_SIGNATURE)
        require(re.fullmatch('[a-z0-9-]{1,64}', b['stream_id']) and b['seq'] > 0
            and b['producer_inc'] > 0 and isinstance(payload, bytes) and len(payload) <= BULK_LIMIT, D.RECORD_REJECTED)
        require(ids.cid(payload) == b['payload_cid'], D.REFUSED_DIGEST)
        r = self._read(self.placement, ['lineage', 'policy',
                    *self.auth_keys(b['producer_pid'], b['producer_inc'])])
        tx = self._base(r, self.placement)
        self.authorize(tx, r, b['producer_pid'], b['producer_inc'])
        row = dict(b, producer_sig=signed)
        raw = MAIL_ROW.encode(row)
        require(len(payload) <= mailbox_payload_cap(row), D.RECORD_REJECTED,
                'mailbox payload must fit a complete bounded poll page')
        owner = self._read(self.p, ['lineage', f'own/{b["block"]}'])
        require(owner.get('lineage') is not None and owner.get('lineage').value ==
            S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        own = owner.decoded(f'own/{b["block"]}', OWN)
        require(own is not None, D.REFUSED_TERM)
        ref = dict(domain='placement', key=S.rest('mcommit', own['holder_pid'], b['stream_id'], b['seq']),
                   kind='mailbox', row_cid=ids.cid(raw))
        with self.disk._dyn_prepare_lock:
            self._maybe_reclaim_staging()
            _, cid = self.disk.dyn_stage_preparations(self.binding,
                [('mailbox-payload', payload), ('mailbox-row', raw)],
                participant=b['producer_pid'], quota=self.staging_quota, refs=[ref])
        self.disk.dyn_record(self.binding, 'mailbox',
            f'{b["stream_id"]}/{b["seq"]}/{cid.hex()}', raw, r.revision)
        require(len(self.disk.dyn_mailbox_candidates(self.binding, b['stream_id'], b['seq'])) == 1,
                D.PAYLOAD_FORK, 'both mailbox fork rows retained; stream cannot advance')
        return row, cid

    def _owner_copy(self, r, tx, block, pid, inc, term):
        key = f'owner-copy/{block}'
        row = r.get(key)
        require(row is not None, D.REFUSED_TERM)
        copy = SOURCE_COPY.decode(row.value)
        require(copy['copy_kind'] == 'owner' and copy['source_domain'] == 'ownership'
            and copy['source_partition'] == self.p.partition
            and copy['source_lineage'] == self.binding['lineage_id']
            and copy['decision_digest'] == source_copy_digest(copy), D.REFUSED_BINDING)
        raw = self.disk.dyn_read_blob(self.binding, copy['payload_cid'])
        require(ids.sha256(raw) == copy['payload_digest'], D.REFUSED_DIGEST)
        own = OWN.decode(raw)
        require((own['block'], own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
            (block, pid, inc, term, 'ACTIVE'), D.REFUSED_TERM)
        # AT-22: a delayed projection is a routing hint, not evidence authority.
        # Reject it against the live source before delivering any evidence.
        current = self._read(self.p, ['lineage', f'own/{block}'])
        require(current.get('lineage') is not None and current.get('lineage').value ==
            S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        require(current.get(f'own/{block}') is not None and current.get(f'own/{block}').value == raw
            and current.get(f'own/{block}').mod_revision == copy['source_revision'], D.REFUSED_TERM)
        tx.row(key, row)
        return own

    def _mailbox_policy(self, block):
        if 'aggregation_policy' in self.ro:
            from mesh.runtime.fleet_owner import OwnerSetConsumer
            require(type(self.fleet_screen) is OwnerSetConsumer and self.expert_fold is not None,
                    D.REFUSED_POLICY, 'enabled mailbox requires the mounted owner consumers')
        if 'verification_policy' in self.ro:
            require(self.coverage(block) is not None, D.REFUSED_RECEIPT, 'mailbox requires full committed proof')

    def _overlap_keys(self, owner):
        from .trunk import CURRENT_MOVE
        key = S.rest('current-move', 'mailbox', owner)
        row = self.placement_store.get(self.placement.key(key))[0]
        move = None if row is None else CURRENT_MOVE.decode(row.value)
        return [key, *([] if move is None else [S.rest('move', move['move_id'])])]

    def _home(self, r, tx, owner, epoch):
        key = S.rest('mbox', owner)
        home = r.decoded(key, MBOX)
        require(home is not None and home['owner_pid'] == owner and home['epoch'] == epoch, D.REFUSED_EPOCH)
        count = len(home['replicas'])
        require(count in (2, 3) and len(home['failure_domains']) == count
            and len(set(home['replicas'])) == len(set(home['failure_domains'])) == count
            and home.get('primary') in home['replicas'] and not home['degraded']
            and not home['single_copy'] and 'loss_incident_id' not in home, D.REFUSED_STATE)
        if count == 3:
            from .trunk import CURRENT_MOVE, SHARD_MOVE
            index_key = S.rest('current-move', 'mailbox', owner)
            index = r.decoded(index_key, CURRENT_MOVE)
            require(index is not None and (index['kind'], index['object_id']) == ('mailbox', owner), D.REFUSED_RECEIPT)
            move_key = S.rest('move', index['move_id'])
            require(r.partition.key(move_key) in r.rows, D.RETRY_UNAVAILABLE, 'overlap move omitted from cut')
            move = r.decoded(move_key, SHARD_MOVE)
            require(move is not None and (move['kind'], move['object_id'], move['move_id']) == ('mailbox', owner, index['move_id'])
                and move['stage'] in ('COPYING', 'CUT', 'READY') and move['old_epoch'] == epoch
                and len(set(move['source_set'])) == len(move['source_set']) == 2
                and len(set(move['target_set'])) == len(move['target_set']) == 2
                and len(set(move['source_set']) & set(move['target_set'])) == 1
                and int(time.time()*1000) < move['deadline_unix_ms']
                and set(home['replicas']) == set(move['source_set']) | set(move['target_set'])
                and not move['single_copy'], D.REFUSED_RECEIPT)
            tx.row(index_key, r.get(index_key)).row(move_key, r.get(move_key))
        tx.row(key, r.get(key))
        return home

    def poll(self, pid, inc, *, block, term, epoch, stream_id, after=0, limit=32):
        self._mailbox_policy(block)
        require(isinstance(stream_id, str) and re.fullmatch('[a-z0-9-]{1,64}', stream_id) and type(after) is int and after >= 0
            and type(limit) is int and 1 <= limit <= 128)
        require(type(block) is int and 0 <= block < self.ro['geometry']['B']
            and type(term) is int and term > 0 and type(epoch) is int and epoch > 0)
        keys = ['lineage', 'policy', *self.auth_keys(pid, inc), f'mbox/{pid}', f'owner-copy/{block}', *self._overlap_keys(pid)]
        r = self._read(self.placement, keys)
        tx = self._base(r, self.placement)
        self.authorize(tx, r, pid, inc)
        self._home(r, tx, pid, epoch)
        # Read bounded exact sequence keys: decimal lexical ordering would
        # otherwise put seq 10 before 2. Missing committed rows end the page.
        result = []
        for seq in range(after+1, after+limit+1):
            require(len(self.disk.dyn_mailbox_candidates(self.binding, stream_id, seq)) <= 1,
                    D.PAYLOAD_FORK, 'mailbox stream has conflicting retained rows')
            row, _ = self.placement_store.get(self.placement.key(S.rest('mcommit', pid, stream_id, seq)), revision=r.revision)
            if row is None:
                break
            commit = MAIL_COMMIT.decode(row.value)
            require((commit['owner_pid'], commit['home_id'], commit['block'], commit['term'], commit['stream_id'], commit['durable_seq']) ==
                (pid, pid, block, term, stream_id, seq), D.REFUSED_BINDING)
            require(commit['epoch'] <= epoch and not commit['single_copy'], D.REFUSED_EPOCH)
            raw = self.disk.dyn_read_blob(self.binding, commit['row_cid'])
            require(ids.sha256(raw) == commit['row_digest'], D.REFUSED_DIGEST)
            mail = MAIL_ROW.decode(raw)
            require((mail['stream_id'], mail['seq'], mail['block'], mail['producer_pid'], mail['producer_inc']) ==
                (stream_id, seq, block, commit['sender_pid'], commit['sender_inc'])
                and S.binding_of(mail) == S.binding_of(self.binding), D.REFUSED_BINDING)
            payload = self.disk.dyn_read_blob(self.binding, mail['payload_cid'])
            item = dict(row=mail, payload=payload, commit=commit)
            page = dict(binding=S.binding_of(self.binding), revision=r.revision, rows=result+[item])
            if len(cbor.encode(page)) > BULK_LIMIT:
                require(result, D.RECORD_REJECTED, 'mailbox item exceeds bounded poll page')
                break
            result.append(item)
        self._owner_copy(r, tx, block, pid, inc, term)
        return dict(binding=S.binding_of(self.binding), revision=r.revision, rows=result)

    def ack(self, pid, inc, *, block, term, epoch, stream_id, seq, leader, deadline, package_digest=None):
        """T-41: advances cursor only; rows, roots and payloads remain pinned."""
        try:
            self._mailbox_policy(block)
            require(isinstance(stream_id, str) and re.fullmatch('[a-z0-9-]{1,64}', stream_id) and type(seq) is int and seq > 0)
            require(type(block) is int and 0 <= block < self.ro['geometry']['B']
                and type(term) is int and term > 0 and type(epoch) is int and epoch > 0)
            T.require_service(leader, self.placement, 'home-mbox')
            cursor = S.rest('mcur', pid, pid, stream_id)
            commit = S.rest('mcommit', pid, stream_id, seq)
            # [DECISION] Fail closed on placement/consumed-copy until the T-41
            # extra conjunct and B3.7 vs T-42 key conflict are resolved by Review.
            consumed = S.rest('consumed-copy', block)
            scope = T.q_key('mailbox', pid, inc)
            replay = S.rest('replay', 'index', scope)
            q = T.q_key('ack', pid, inc, stream_id, seq, term, epoch)
            request = dict(pid=pid, inc=inc, block=block, term=term, epoch=epoch, stream_id=stream_id, seq=seq)
            phash = T.payload_hash(request)
            suffixes = ['lineage', 'policy', leader.suffix, *self.auth_keys(pid, inc), f'mbox/{pid}',
                        f'owner-copy/{block}', cursor, commit, consumed, replay, *self._overlap_keys(pid)]

            def build(r):
                tx = self._base(r, self.placement).leader(leader, service='home-mbox')
                committed_clock = self.clock.sample()
                self._package(r, package_digest, committed_clock)
                self.authorize(tx, r, pid, inc)
                self._home(r, tx, pid, epoch)
                self._owner_copy(r, tx, block, pid, inc, term)
                durable = r.decoded(commit, MAIL_COMMIT)
                require(durable is not None and (durable['owner_pid'], durable['block'], durable['term'],
                    durable['stream_id'], durable['durable_seq']) == (pid, block, term, stream_id, seq), D.REFUSED_PREDECESSOR)
                floor = r.decoded(consumed, CONSUMED)
                require(floor is not None and floor['block'] == block and floor['term'] == term, D.REFUSED_PREDECESSOR)
                v = vector(floor['consumed_vector'])
                vector_raw = cbor.encode(floor['consumed_vector'])
                require(floor['consumed_vector_cid'] == ids.cid(vector_raw)
                    and floor['consumed_vector_digest'] == ids.sha256(vector_raw), D.REFUSED_DIGEST)
                old = r.decoded(cursor, MAIL_CURSOR)
                if old is not None:
                    ov = vector(old['consumed_vector'])
                    require(all(v.get(k, -1) >= value for k, value in ov.items()), D.REFUSED_PREDECESSOR)
                record = dict(v=1, stream_id=stream_id, seq=max(seq, old['seq'] if old else 0),
                    consumer_pid=pid, consumer_inc=inc, term=term,
                    **{k: floor[k] for k in ('source_head_digest', 'source_fold_seq', 'consumed_vector',
                        'consumed_vector_cid', 'consumed_vector_digest', 'source_revision')})
                tx.row(cursor, r.get(cursor)).row(commit, r.get(commit)).row(consumed, r.get(consumed))
                tx.put(cursor, MAIL_CURSOR.encode(record))
                tx.charge_replay(scope, r.get(replay), live_window=self.ro['replay_window_keys'], source_lineage=self.binding['lineage_id'])
                tx.receipt(q, phash, 'OK', self.binding)
                require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
                return tx
            return T.commit(self.placement_store, self.placement, q=q, phash=phash, read_suffixes=suffixes, build=build, attempts=2)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except (StoreUnavailable, Compacted):
            return T.Outcome(D.RETRY_UNAVAILABLE)

    def sync(self, blocks):
        # One read-only txn gives one page revision. Reduce the page rather
        # than splitting its authorization view into independent revisions.
        limit = min(self.ro['geometry']['B'], (self.ro['limits']['max_txn_ops']-4)//3)
        require(isinstance(blocks, list) and len(blocks) <= limit, D.REFUSED_LIMIT)
        require(all(type(b) is int and 0 <= b < self.ro['geometry']['B'] for b in blocks)
                and len(blocks) == len(set(blocks)))
        # One quorum cut for the complete page (A7-01/03).
        r = self._read(self.p, ['lineage', 'policy', *[k for b in blocks for k in (f'own/{b}', f'head/{b}', f'verifier/{b}')]])
        require(r.get('lineage') is not None and r.get('lineage').value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        result = []
        self._base(r, self.p)
        for b in blocks:
            self._block_home(b)
            own, head = r.decoded(f'own/{b}', OWN), r.decoded(f'head/{b}', HEAD)
            if own is not None and head is not None and own['state'] == 'ACTIVE' and own['term'] == head['term']:
                self._committed_candidate(r, head)
                result.append(dict(own=own, head=head))
        return dict(binding=S.binding_of(self.binding), revision=r.revision, entries=result)


def mailbox_payload_cap(row):
    """C-RC2-36: row and bounded page metadata are reserved before any write."""
    return BULK_LIMIT-len(MAIL_ROW.encode(row))-MAIL_PAGE_OVERHEAD


def _service(ctx):
    service = getattr(ctx.context, 'publication_service', None)
    require(service is not None, D.RETRY_UNAVAILABLE, 'E publication dependencies are not composed')
    require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
    require(S.binding_of(vars(ctx.binding)) == S.binding_of(service.binding), D.WRONG_RUN)
    return service


def PublishState(ctx, body):
    request = decode(body)
    require(isinstance(request, dict) and set(request) == {'q', 'heads', 'boundary', 'chunk'})
    service = _service(ctx)
    from mesh.runtime.native_trained_effect import publication
    with publication(ctx):
        result = service.publish(ctx.participant_id, ctx.incarnation, request['q'], request['heads'],
            deadline=ctx.deadline, signer_pubkey=ctx.signer_key, package_digest=ctx.package_digest,
            boundary=request['boundary'], chunk=request['chunk'])
    return HandlerResult(result.status, cbor.encode(dict(revision=result.revision)) if result.ok else b'')


def SyncExperts(ctx, body):
    b = decode(body)
    require(isinstance(b, dict) and set(b) == {'blocks'})
    service = _service(ctx)
    if service.ro.get('native_initialization', {}).get('v') == 3:
        with service.store.request_deadline(ctx.deadline), service.store.request_cancellation(getattr(ctx, 'cancel', None)):
            return HandlerResult(D.OK, cbor.encode(service.sync(b['blocks'])))
    return HandlerResult(D.OK, cbor.encode(service.sync(b['blocks'])))


def FetchBlob(ctx, body):
    b = decode(body)
    require(isinstance(b, dict) and set(b) == {'cid'} and ids.is_cid(b['cid']))
    service = _service(ctx)
    if b['cid'] == ids.cid(cbor.encode([])):
        service.disk.dyn_stage_blob(service.binding, 'empty', cbor.encode([]))
    try:
        raw = service.disk.dyn_read_blob(service.binding, b['cid'])
    except DynError as exc:
        if exc.status != D.REFUSED_PREDECESSOR or service.source_blob is None:
            raise
        raw = service.source_blob(b['cid'])
        if type(raw) is not bytes:
            raise exc
        require(ids.cid(raw) == b['cid'], D.REFUSED_DIGEST)
    require(len(raw) <= BULK_LIMIT, D.RECORD_REJECTED)
    return HandlerResult(D.OK, frames=(pb.Frame(payload=raw),))


def FetchFaaVersion(ctx, body, *, page=None):
    """Schema-dispatched exact identity; the shared Get never reads latest(name).

    Guardfinish supplies read_exact/verify_state over the committed FAA source,
    outcome and two-copy closure. Missing identity-bearing source refuses.
    """
    request = S.FAA_VERSION_GET.decode(body)
    require(S.binding_of(request) == S.binding_of(vars(ctx.binding)), D.WRONG_RUN)
    reader = getattr(ctx.context, 'faa_version_reader', None)
    require(reader is not None and callable(getattr(reader, 'read_exact', None))
            and callable(getattr(reader, 'verify_state', None)), D.RETRY_UNAVAILABLE,
            'exact FAA version/source reader unavailable')
    require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
    if page is not None:
        from mesh.runtime.native_faa_reader import NativeCommittedReader
        if type(reader) is NativeCommittedReader:
            require(page['selector'] == request, D.REFUSED_BINDING)
            header, payload = reader.read_page(page, deadline=ctx.deadline, cancel=ctx.cancel)
            frames = (pb.Frame(payload=cbor.encode(header)), pb.Frame(payload=payload))
            require(all(len(f.payload) <= BULK_LIMIT for f in frames), D.REFUSED_LIMIT)
            return HandlerResult(D.OK, frames=frames)
    result, signed = reader.read_exact(request, deadline=ctx.deadline)
    verified = reader.verify_state(signed, deadline=ctx.deadline)
    require(isinstance(verified, envelope.Verified), D.REFUSED_SIGNATURE)
    metadata = S.FAA_STATE_METADATA.validate(verified.body)
    require(S.binding_of(metadata) == S.binding_of(request), D.WRONG_RUN)
    for field in ('name', 'term', 'version', 'round', 'cohort_digest', 'proposal_cid', 'proposal_digest'):
        require(metadata[field] == request[field], D.REFUSED_BINDING, 'FAA exact ' + field + ' differs')
    require(result.record['settlement'] == 'canonical' and all(result.record[k] == metadata[k]
        for k in ('name', 'term', 'version', 'state_cid', 'state_digest', 'accepted_set_cid', 'accepted_set_digest')),
        D.REFUSED_PREDECESSOR)
    require(ids.cid(result.blob) == metadata['state_cid'] and ids.sha256(result.blob) == metadata['state_digest'],
            D.REFUSED_DIGEST)
    require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
    payload = result.blob
    if page is not None:
        from mesh.runtime.native_faa_pages import selected_page
        payload = selected_page(result.record, reader.run_object, reader.read_blob, page)
        require(time.monotonic() < ctx.deadline and not (ctx.cancel and ctx.cancel.is_set()), D.REFUSED_DEADLINE)
    frames = (pb.Frame(payload=cbor.encode(dict(record=result.record, revision=result.revision, metadata=signed))),
              pb.Frame(payload=payload))
    require(all(len(f.payload) <= BULK_LIMIT for f in frames), D.REFUSED_LIMIT)
    return HandlerResult(D.OK, frames=frames)


def Deliver(ctx, body):
    b = decode(body)
    if isinstance(b, dict) and b.get('kind') == 'native-faa-packet-page':
        from mesh.runtime.native_faa_packet_pages import copy
        return HandlerResult(D.OK, copy(ctx, b, seal=False))
    if isinstance(b, dict) and b.get('kind') in ('native-checkpoint-manifest', 'native-checkpoint-part', 'native-checkpoint-parts'):
        from mesh.runtime.native_checkpoint_publication import ingress
        return HandlerResult(D.OK, ingress(ctx, b))
    if isinstance(b, dict) and b.get('kind') == 'native-replay-fragment':
        from mesh.runtime.native_replay_jobs import fragment
        return HandlerResult(D.OK, fragment(ctx, b, writing=True))
    if isinstance(b,dict) and b.get('kind')=='cpu-faa-work-copy':
        from mesh.runtime.cpu_faa_ingress import ingress
        return HandlerResult(D.OK,ingress(ctx,S.CPU_FAA_WORK_COPY.validate(b),kind='copy'))
    if isinstance(b,dict) and b.get('kind') == 'cpu-faa-work':
        from mesh.runtime.cpu_faa_ingress import ingress
        return HandlerResult(D.OK,ingress(ctx,b,kind='put'))
    if isinstance(b,dict) and b.get('kind') == 'cpu-contribution':
        require(set(b) == {'kind','signed','payload'} and type(b['signed']) is bytes and type(b['payload']) is bytes)
        cids = _service(ctx).stage_cpu_contribution(b['signed'],b['payload'],pid=ctx.participant_id,inc=ctx.incarnation,
            signer_pubkey=ctx.signer_key,package_digest=ctx.package_digest,deadline=ctx.deadline)
        return HandlerResult(D.OK,cbor.encode(dict(cids=cids)))
    if isinstance(b, dict) and b.get('kind') == 'block-state-pages':
        from mesh.runtime.fleet_state_pages import policy
        service = _service(ctx)
        page_policy = policy(service.ro)
        require(set(b) == {'kind','pages'} and type(b['pages']) is list
            and 1 <= len(b['pages']) <= min(128,8*BULK_LIMIT//page_policy['page_bytes'])
            and len(body) <= 8*BULK_LIMIT and all(type(raw) is bytes and len(raw) <= BULK_LIMIT for raw in b['pages']))
        # Each page retains the original run/schema/authorization/quota/durable
        # staging checks. Partial preparation grants no publication permission;
        # retries retain this exact normalized signed stream and page order.
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
        cids = service.stage_state_pages(
            b['pages'],
            pid=ctx.participant_id,
            inc=ctx.incarnation,
            package_digest=ctx.package_digest,
            deadline=ctx.deadline,
            cancel=ctx.cancel,
        )
        require(time.monotonic() < ctx.deadline,D.REFUSED_DEADLINE)
        return HandlerResult(D.OK,cbor.encode(dict(cids=cids)))
    if isinstance(b, dict) and b.get('kind') == 'block-state-page':
        require(set(b) == {'kind', 'page'} and type(b['page']) is bytes)
        cid = _service(ctx).stage_state_page(b['page'], pid=ctx.participant_id, inc=ctx.incarnation,
                                           package_digest=ctx.package_digest, deadline=ctx.deadline, cancel=ctx.cancel)
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
        return HandlerResult(D.OK, cbor.encode(dict(cid=cid)))
    if isinstance(b, dict) and b.get('kind') == 'evl-frame':
        require(set(b) == {'kind', 'frame'} and type(b['frame']) is bytes)
        cid = _service(ctx).stage_frame(b['frame'], signer_pubkey=ctx.signer_key,
                                        deadline=ctx.deadline, cancel=getattr(ctx, 'cancel', None))
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
        return HandlerResult(D.OK, cbor.encode(dict(cid=cid)))
    if isinstance(b,dict) and b.get('kind')=='cpu-faa-candidate-copy':
        return _candidate_copy(ctx,S.CPU_FAA_CANDIDATE_COPY.validate(b))
    if isinstance(b,dict) and b.get('kind')=='cpu-faa-candidate':
        request=S.CPU_FAA_CANDIDATE_PUT.validate(b)
        service,metadata,verified=_faa_preparation(ctx,request['metadata'],
            source_revision=request['source_revision'])
        require(ids.cid(request['payload'])==metadata['state_cid']
            and ids.sha256(request['payload'])==metadata['state_digest'],D.REFUSED_DIGEST)
        service.disk.dyn_stage_preparations(service.binding,
            [('faa-state',request['payload']),('faa-metadata',request['metadata'])],
            participant=ctx.participant_id,quota=service.staging_quota,refs=[])
        require(time.monotonic()<ctx.deadline,D.REFUSED_DEADLINE)
        return HandlerResult(D.OK)
    if isinstance(b, dict) and b.get('kind') == 'native-faa-part':
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.native_faa_pages import stage_part
        require(set(b) == {'kind','metadata','role','raw'}, D.REFUSED_BINDING)
        service, metadata, _ = _faa_preparation(ctx, b['metadata'], page_upload=True)
        cid = stage_part(service, metadata, b['role'], b['raw'], participant=ctx.participant_id,
                         boundary=ReadBudget(ctx.deadline, ctx.cancel).check)
        return HandlerResult(D.OK, cbor.encode(dict(cid=cid)))
    if isinstance(b, dict) and b.get('kind') == 'faa-state':
        require(set(b) == {'kind', 'metadata', 'payload'})
        service, metadata, verified = _faa_preparation(ctx, b['metadata'])
        require('native_faa_paging' not in service.ro, D.REFUSED_POLICY)
        require(ids.cid(b['payload']) == metadata['state_cid'] and
                ids.sha256(b['payload']) == metadata['state_digest'], D.REFUSED_DIGEST)
        service.disk.dyn_stage_preparations(service.binding,
            [('faa-state', b['payload']), ('faa-metadata', b['metadata'])], participant=ctx.participant_id,
            quota=service.staging_quota, refs=[])
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
        return HandlerResult(D.OK)
    require(isinstance(b, dict) and set(b) == {'producer_sig', 'payload'})
    service = _service(ctx)
    signed = MAIL_SIGNED.validate(envelope.verify('mailbox-row', b['producer_sig'], ctx.signer_key).body)
    require((signed['producer_pid'], signed['producer_inc']) == (ctx.participant_id, ctx.incarnation), D.REFUSED_BINDING)
    service.stage_mailbox(b['producer_sig'], b['payload'], signer_pubkey=ctx.signer_key)
    # The contract has no append ReceiptSet/DurabilityReceipt schema (B3.6.3/4
    # closed kinds exclude append). Byte preparation cannot issue a T-40 ACK.
    return HandlerResult(D.REFUSED_RECEIPT)


def _candidate_copy(ctx,request):
    from mesh.runtime import cpu_lifecycle as L
    from mesh.runtime.cpu_faa_replay import replay_scope
    with replay_scope():
        L.work_policy(_service(ctx).ro)
        service,metadata,verified=_faa_preparation(ctx,request['metadata'],
            source_revision=request['source_revision'])
        # Keep the original caller's staging quota as well as the ACK
        # producer's complete physical fsync/readback and replica proof.
        require(ids.cid(request['payload'])==metadata['state_cid']
            and ids.sha256(request['payload'])==metadata['state_digest'],D.REFUSED_DIGEST)
        service.disk.dyn_stage_preparations(service.binding,
            [('faa-state',request['payload']),('faa-metadata',request['metadata'])],
            participant=ctx.participant_id,quota=service.staging_quota,refs=[])
        # Repeat the original ACK's COMPLETE current/historical source,
        # numerical, signature, policy, lease and fence verification AFTER the
        # physical Put. Only private arithmetic shares this ONE original effect.
        second,again,again_verified=_faa_preparation(ctx,request['metadata'],
            source_revision=request['source_revision'])
        require(second is service and again==metadata and
            again_verified.body_bytes==verified.body_bytes,D.REFUSED_PREDECESSOR)
        runtime=getattr(ctx.context,'relay_runtime',None)
        require(runtime is not None,D.RETRY_UNAVAILABLE)
        peer=ids.peer_id(runtime.node.node_pubkey)
        def current_replica():
            require(time.monotonic()<ctx.deadline,D.REFUSED_DEADLINE)
            require(not (ctx.cancel and ctx.cancel.is_set()),D.RETRY_UNAVAILABLE)
            require(not runtime._stop.is_set(),D.RETRY_NOT_LEADER)
            reads=service._read(service.p,['lineage','policy',*service.auth_keys(
                ctx.participant_id,ctx.incarnation),S.rest('relay-copy',peer)])
            tx=service._base(reads,service.p)
            service.authorize(tx,reads,ctx.participant_id,ctx.incarnation)
            service._package(reads,ctx.package_digest)
            return service._replica(reads,peer,tx)
        replica=current_replica()
        def closing():
            require(current_replica()==replica,D.REFUSED_PREDECESSOR)
        signed=prepare_faa_state(service.disk,service.binding,request['metadata'],
            service.disk.dyn_read_blob(service.binding,metadata['state_cid']),
            service_pubkey=verified.signer_pubkey,seed=runtime.node.seed,
            failure_domain=replica['failure_domain'],before_sign=closing)
        require(time.monotonic()<ctx.deadline,D.REFUSED_DEADLINE)
        return HandlerResult(D.OK,signed)


def _faa_preparation(ctx, signed, *, source_revision=None, page_upload: bool = False):
    service = _service(ctx)
    reader = getattr(ctx.context, 'faa_version_reader', None)
    require(reader is not None and callable(getattr(reader, 'verify_state', None)),
            D.RETRY_UNAVAILABLE, 'certified FAA state/source verifier unavailable')
    extra={} if source_revision is None else dict(source_revision=source_revision)
    from mesh.runtime.native_faa_reader import NativeCommittedReader
    if type(reader) is NativeCommittedReader and 'native_faa_seed' in service.ro and source_revision is None:
        verified = reader.verify_preparation(
            signed, deadline=ctx.deadline, cancel=ctx.cancel, page_upload=page_upload,
        )
    else:
        verified = reader.verify_state(signed, deadline=ctx.deadline,**extra)
    require(isinstance(verified, envelope.Verified), D.REFUSED_SIGNATURE)
    b = S.FAA_STATE_METADATA.validate(verified.body)
    require(S.binding_of(b) == S.binding_of(service.binding), D.WRONG_RUN)
    r = service._read(service.p, ['lineage', 'policy', *service.auth_keys(ctx.participant_id, ctx.incarnation)])
    service.authorize(service._base(r, service.p), r, ctx.participant_id, ctx.incarnation)
    service._package(r, ctx.package_digest)
    require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
    return service, b, verified


def Poll(ctx, body):
    b = decode(body)
    require(isinstance(b, dict) and set(b) == {'block', 'term', 'epoch', 'stream_id', 'after', 'limit'})
    return HandlerResult(D.OK, cbor.encode(_service(ctx).poll(ctx.participant_id, ctx.incarnation, **b)))


def Ack(ctx, body):
    b = decode(body)
    require(isinstance(b, dict))
    if b.get('kind') == 'native-faa-round-copy':
        from mesh.runtime.native_faa_round_replica import copy_request
        return copy_request(ctx, b)
    if b.get('kind') == 'native-trunk-initial-copy':
        from mesh.runtime.native_trunk_replication import ack
        return ack(ctx, b)
    if b.get('kind') == 'native-trunk-initial-install':
        from mesh.runtime.native_trunk_seed import ingress
        return ingress(ctx, b)
    if b.get('kind') in ('native-faa-seed', 'native-faa-seed-import', 'native-faa-first-proof',
                         'native-faa-round-inputs', 'native-faa-round-candidate', 'native-faa-round-proof', 'native-faa-round-import'):
        from mesh.runtime.native_faa_origin import ingress
        return ingress(ctx, b)
    if b.get('kind') == 'native-trained-proof-pages':
        from mesh.runtime.native_trained_w6 import ingress
        return HandlerResult(D.OK, cbor.encode(ingress(ctx, b, page_query=True)))
    if b.get('kind') in ('native-first-proof', 'native-fold-packet', 'native-fold-observation', 'native-trained-proof'):
        if b['kind'] == 'native-first-proof':
            from mesh.runtime.native_first_proof import ingress
        elif b['kind'] == 'native-fold-packet':
            from mesh.runtime.native_fold_packet import ingress
        elif b['kind'] == 'native-fold-observation':
            from mesh.runtime.native_fold_observation_store import ingress
        else:
            from mesh.runtime.native_trained_w6 import ingress
        result = ingress(ctx, b)
        return HandlerResult(D.OK if result.ok else result.status,
            cbor.encode(dict(revision=result.revision, receipt=result.receipt)) if result.ok else b'')
    if b.get('kind') in ('native-trained-set', 'native-productive-observation'):
        from mesh.runtime.native_trained_set import ingress
        return HandlerResult(D.OK, ingress(ctx, b))
    if b.get('kind') in ('native-training-record','native-training-commit'):
        from mesh.runtime.native_training import ingress
        return HandlerResult(D.OK, ingress(ctx, b))
    if b.get('kind') == 'native-checkpoint-publish':
        from mesh.runtime.native_checkpoint_publication import ingress
        return HandlerResult(D.OK, ingress(ctx, b))
    if b.get('kind') in ('native-verification-issue', 'native-verification-read', 'native-verification-complete'):
        from mesh.runtime.native_verification import ingress
        return HandlerResult(D.OK, ingress(ctx, b))
    if b.get('kind') == 'native-replay-clock':
        from mesh.runtime.native_replay_clock import sample
        return HandlerResult(D.OK, sample(ctx, b))
    if b.get('kind') == 'native-scheduled-worker':
        from mesh.runtime.native_scheduled_worker import ingress
        return HandlerResult(D.OK, ingress(ctx, b))
    if b.get('kind') == 'native-grant-route':
        from mesh.runtime.native_grant_route import ingress
        return HandlerResult(D.OK, ingress(ctx, b))
    if b.get('kind') == 'native-replay-inbox':
        from mesh.runtime.native_replay_jobs import inbox
        return HandlerResult(D.OK, inbox(ctx, b))
    if b.get('kind') in ('native-replay-submit', 'native-replay-fetch', 'native-replay-result', 'native-replay-observed'):
        from mesh.runtime.native_replay_jobs import ingress
        return HandlerResult(D.OK, ingress(ctx, b))
    if b.get('kind') in ('cpu-drain-retire','cpu-drain-proof'):
        from mesh.runtime.cpu_departure import retire_ingress,proof_ingress
        handler = retire_ingress if b['kind'] == 'cpu-drain-retire' else proof_ingress
        start = time.monotonic()
        try:
            result = handler(ctx, b)
        except DynError as exc:
            logging.getLogger(__name__).info('%s sequence=%s refused=%s elapsed=%.3f', b['kind'],
                ctx.sequence, exc.status.name, time.monotonic()-start)
            raise
        logging.getLogger(__name__).info('%s sequence=%s status=%s revision=%s elapsed=%.3f', b['kind'],
            ctx.sequence, result.status.name, result.revision, time.monotonic()-start)
        return HandlerResult(result.status,cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind') == 'native-drain-proof':
        from mesh.runtime.native_retirement import proof_ingress
        result = proof_ingress(ctx, b)
        return HandlerResult(result.status, cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind') == 'native-drain-retire':
        from mesh.runtime.native_retirement import retire_ingress
        result = retire_ingress(ctx, b)
        return HandlerResult(result.status, cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind') == 'cpu-handoff':
        from mesh.runtime.cpu_handoff import ingress
        return HandlerResult(D.OK, cbor.encode(ingress(ctx, b)))
    if b.get('kind') == 'cpu-handoff-reserve':
        from mesh.runtime.cpu_handoff import reserve_ingress
        result = reserve_ingress(ctx, b)
        return HandlerResult(result.status, cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind') in ('seal', 'activate'):
        from mesh.runtime.native_ready_publication import enabled
        if enabled(_service(ctx).ro):
            from mesh.runtime.fleet_native_effects import participant_effect
        else:
            from mesh.runtime.cpu_handoff import participant_effect
        result = participant_effect(ctx, b)
        return HandlerResult(result.status, cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind') == 'native-faa-work-import':
        from mesh.runtime.native_faa_work_import import request
        result = request(ctx, b)
        return HandlerResult(result.status, S.OPERATION_RECEIPT.encode(result.receipt) if result.ok else b'')
    if b.get('kind') == 'native-faa-packet-seal':
        from mesh.runtime.native_faa_packet_pages import copy
        return HandlerResult(D.OK, copy(ctx, b, seal=True))
    if b.get('kind') in ('cpu-faa-packet','cpu-faa-work-import'):
        from mesh.runtime.cpu_faa_ingress import ingress
        return HandlerResult(D.OK,ingress(ctx,b,kind='ack' if b['kind'] == 'cpu-faa-packet' else 'import'))
    if b.get('kind')=='cpu-faa-candidate' and 'name' in b:
        request=S.CPU_FAA_CANDIDATE_QUERY.validate(b)
        service=_service(ctx)
        runtime=getattr(ctx.context,'relay_runtime',None)
        require(runtime is not None,D.RETRY_UNAVAILABLE)
        from mesh.runtime.cpu_faa_seeds import CpuFaaSeeds
        source=runtime.composition.inputs.faa.canonical_source
        require(type(source) is CpuFaaSeeds and source.rounds is not None,D.REFUSED_POLICY)
        reads=service._read(service.p,['lineage','policy',*service.auth_keys(ctx.participant_id,ctx.incarnation)])
        service.authorize(service._base(reads,service.p),reads,ctx.participant_id,ctx.incarnation)
        service._package(reads,ctx.package_digest)
        from mesh.runtime.backbone.dyn_relay.forward import forward_cpu_candidate
        forwarded=forward_cpu_candidate(runtime,ctx,body,request['name'])
        if forwarded is not None:return forwarded
        value=source.rounds.bundle(request['name'],deadline=ctx.deadline)
        return HandlerResult(D.OK,cbor.encode({key:value[key] for key in
            ('raw','parent','record','metadata','source_revision')}))
    if b.get('kind') in ('cpu-faa-round','cpu-faa-round-import'):
        from mesh.runtime.cpu_faa_seeds import CpuFaaSeeds
        request=(S.CPU_FAA_ROUND_REQUEST if b['kind'] == 'cpu-faa-round' else S.CPU_FAA_ROUND_IMPORT_REQUEST).validate(b)
        service=_service(ctx)
        runtime=getattr(ctx.context,'relay_runtime',None)
        require(runtime is not None,D.RETRY_UNAVAILABLE)
        source=runtime.composition.inputs.faa.canonical_source
        require(type(source) is CpuFaaSeeds and source.rounds is not None,D.REFUSED_POLICY)
        reads=service._read(service.p,['lineage','policy',*service.auth_keys(ctx.participant_id,ctx.incarnation)])
        service.authorize(service._base(reads,service.p),reads,ctx.participant_id,ctx.incarnation)
        service._package(reads,ctx.package_digest)
        if b['kind'] == 'cpu-faa-round':
            value=source.rounds.bundle(request['name'],deadline=ctx.deadline)
            return HandlerResult(D.OK,cbor.encode({k:value[k] for k in ('raw','parent','record','metadata')}))
        elected=runtime.composition.faa_services.get(request['name'])
        authority=None if elected is None else elected.authority
        require(authority is not None,D.RETRY_NOT_LEADER)
        result=source.rounds.import_receipts(authority,request['metadata'],request['receipts'],deadline=ctx.deadline)
        return HandlerResult(result.status,cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind') in ('cpu-faa-seed','cpu-faa-import'):
        from mesh.runtime.cpu_faa_seeds import CpuFaaSeeds
        request = (S.CPU_FAA_SEED_REQUEST if b['kind'] == 'cpu-faa-seed' else S.CPU_FAA_IMPORT_REQUEST).validate(b)
        service = _service(ctx)
        runtime = getattr(ctx.context,'relay_runtime',None)
        require(runtime is not None,D.RETRY_UNAVAILABLE)
        inputs = runtime.composition.inputs.faa
        source = None if inputs is None else inputs.canonical_source
        require(type(source) is CpuFaaSeeds,D.REFUSED_POLICY)
        # Both preparation and import retain the original participant auth,
        # current package, lease and fence checks from the publication path.
        reads = service._read(service.p,['lineage','policy',*service.auth_keys(ctx.participant_id,ctx.incarnation)])
        service.authorize(service._base(reads,service.p),reads,ctx.participant_id,ctx.incarnation)
        service._package(reads,ctx.package_digest)
        if b['kind'] == 'cpu-faa-seed':
            while True:
                require(time.monotonic()<ctx.deadline,D.REFUSED_DEADLINE)
                result = source.preparation(request['name'],deadline=ctx.deadline)
                current = service._read(service.p,
                    ['lineage','policy',*service.auth_keys(ctx.participant_id,ctx.incarnation)])
                if current.rows == reads.rows:break
                # R1/T-07 may replace the receiving cut during this pure
                # preparation. Reauthorize it fully, then rebuild the source
                # under the same signed request and original RPC deadline.
                reads=current
                service.authorize(service._base(reads,service.p),reads,ctx.participant_id,ctx.incarnation)
                service._package(reads,ctx.package_digest)
            # N's services authorization and E's receiving authorization are
            # distinct original T-07 leases. A live services source cannot
            # keep E's nearly expired lease usable through the next NEW Ack.
            # This pure query renews neither lease; wait for genuine R1/T-07
            # input before a receipt identity/deadline is created.
            service.authorize(service._base(current,service.p),current,ctx.participant_id,ctx.incarnation)
            service._package(current,ctx.package_digest)
            auth = current.get(S.rest('auth',ctx.participant_id,ctx.incarnation))
            horizon = (service.ro['limits']['rpc_submit_deadline_ms']+service.ro['timing']['max_skew'])/1000+1
            require(service.store.lease_ttl(auth.lease) > horizon,D.RETRY_UNAVAILABLE,
                'original FAA receiving authorization is closing')
            require(time.monotonic() < ctx.deadline,D.REFUSED_DEADLINE)
            return HandlerResult(D.OK,cbor.encode(result))
        elected = runtime.composition.faa_services.get(request['name'])
        authority = None if elected is None else elected.authority
        require(authority is not None,D.RETRY_NOT_LEADER)
        result = source.import_receipts(authority,request['metadata'],request['receipts'],deadline=ctx.deadline)
        return HandlerResult(result.status,cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind') == 'ready-import':
        request = S.READY_IMPORT_REQUEST.validate(b)
        service = _service(ctx)
        runtime = getattr(ctx.context,'relay_runtime',None)
        require(runtime is not None,D.RETRY_UNAVAILABLE)
        lead = runtime.leaders.get(('ownership','publication'))
        result = service.import_step0_ready(ctx.participant_id,ctx.incarnation,
            request['attempt_id'],request['ready'],request['receipts'],signer_pubkey=ctx.signer_key,
            package_digest=ctx.package_digest,deadline=ctx.deadline,leader=None if lead is None else lead.guard)
        return HandlerResult(result.status,cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind') in ('fold', 'fold-import'):
        kind = b['kind']
        require(set(b) == ({'kind', 'q', 'heads'} if kind == 'fold' else {'kind', 'q', 'heads', 'receipts'}))
        service = _service(ctx)
        runtime = getattr(ctx.context, 'relay_runtime', None)
        require(runtime is not None, D.RETRY_UNAVAILABLE)
        if kind == 'fold':
            return HandlerResult(D.OK, service.ack_fold(ctx.participant_id, ctx.incarnation, b['q'], b['heads'],
                signer_pubkey=ctx.signer_key, replica_seed=runtime.node.seed, deadline=ctx.deadline,
                package_digest=ctx.package_digest, cancel=ctx.cancel))
        lead = runtime.leaders.get(('ownership', 'publication')) if service.home is None else None
        frames = [service.disk.dyn_read_blob(service.binding, h['frame_cids'][0]) for h in b['heads']]
        result = service.import_fold_receipts(ctx.participant_id, ctx.incarnation, b['q'], b['heads'], frames,
            b['receipts'], signer_pubkey=ctx.signer_key, deadline=ctx.deadline, package_digest=ctx.package_digest,
            leader=None if lead is None else lead.guard)
        return HandlerResult(result.status, cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    if b.get('kind')=='cpu-faa-candidate':
        request=S.CPU_FAA_CANDIDATE_ACK.validate(b)
        service,metadata,verified=_faa_preparation(ctx,request['metadata'],
            source_revision=request['source_revision'])
        runtime=getattr(ctx.context,'relay_runtime',None)
        require(runtime is not None,D.RETRY_UNAVAILABLE)
        peer=ids.peer_id(runtime.node.node_pubkey)
        reads=service._read(service.p,['lineage','policy',S.rest('relay-copy',peer)])
        replica=service._replica(reads,peer,service._base(reads,service.p))
        signed=prepare_faa_state(service.disk,service.binding,request['metadata'],
            service.disk.dyn_read_blob(service.binding,metadata['state_cid']),
            service_pubkey=verified.signer_pubkey,seed=runtime.node.seed,failure_domain=replica['failure_domain'])
        require(time.monotonic()<ctx.deadline,D.REFUSED_DEADLINE)
        return HandlerResult(D.OK,signed)
    if b.get('kind') == 'faa-state':
        require(set(b) == {'kind', 'metadata'})
        service, metadata, verified = _faa_preparation(ctx, b['metadata'])
        runtime = getattr(ctx.context, 'relay_runtime', None)
        require(runtime is not None, D.RETRY_UNAVAILABLE)
        peer = ids.peer_id(runtime.node.node_pubkey)
        r = service._read(service.p, ['lineage', 'policy', S.rest('relay-copy', peer)])
        replica = service._replica(r, peer, service._base(r, service.p))
        if 'native_faa_paging' in service.ro:
            from mesh.runtime.native_faa_pages import replica_receipt
            from mesh.runtime.committed_reads import ReadBudget
            budget = ReadBudget(ctx.deadline, ctx.cancel)
            def current():
                budget.check()
                checked_service, checked, signer = _faa_preparation(ctx, b['metadata'])
                require(checked_service is service and checked == metadata and
                        signer.signer_pubkey == verified.signer_pubkey, D.REFUSED_PREDECESSOR)
                rows = service._read(service.p, ['lineage', 'policy', S.rest('relay-copy', peer)])
                require(service._replica(rows, peer, service._base(rows, service.p)) == replica, D.REFUSED_PREDECESSOR)
                budget.check()
            current()
            signed = replica_receipt(service, b['metadata'], service_pubkey=verified.signer_pubkey,
                seed=runtime.node.seed, failure_domain=replica['failure_domain'], participant=ctx.participant_id,
                boundary=budget.check)
            current()
        else:
            signed = prepare_faa_state(service.disk, service.binding, b['metadata'],
                service.disk.dyn_read_blob(service.binding, metadata['state_cid']),
                service_pubkey=verified.signer_pubkey, seed=runtime.node.seed, failure_domain=replica['failure_domain'])
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
        return HandlerResult(D.OK, signed)
    if b.get('kind') == 'ready':
        request = S.READY_ACK_REQUEST.validate(b)
        runtime = getattr(ctx.context, 'relay_runtime', None)
        require(runtime is not None, D.RETRY_UNAVAILABLE)
        signed = _service(ctx).ack_ready(ctx.participant_id, ctx.incarnation,
            request['attempt_id'], request['ready'], signer_pubkey=ctx.signer_key,
            replica_seed=runtime.node.seed, deadline=ctx.deadline, package_digest=ctx.package_digest,
            cancel=getattr(ctx, 'cancel', None))
        return HandlerResult(D.OK, signed)
    if 'kind' in b:
        require(set(b) == {'kind', 'attempt_id', 'manifest'} and b['kind'] == 'manifest')
        require(ids.is_hex32(b['attempt_id']) and isinstance(b['manifest'], bytes))
        runtime = getattr(ctx.context, 'relay_runtime', None)
        require(runtime is not None, D.REFUSED_STATE)
        signed = _service(ctx).ack_manifest(ctx.participant_id, ctx.incarnation,
            b['attempt_id'], b['manifest'], signer_pubkey=ctx.signer_key,
            replica_seed=runtime.node.seed, deadline=ctx.deadline, package_digest=ctx.package_digest,
            cancel=getattr(ctx, 'cancel', None))
        return HandlerResult(D.OK, signed)
    require(isinstance(b, dict) and set(b) == {'block', 'term', 'epoch', 'stream_id', 'seq'})
    service = _service(ctx)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    lead = None if runtime is None else runtime.leaders.get(('placement', 'home-mbox'))
    require(lead is not None, D.RETRY_NOT_LEADER)
    result = service.ack(ctx.participant_id, ctx.incarnation, **b, leader=lead.guard,
                         deadline=ctx.deadline, package_digest=ctx.package_digest)
    return HandlerResult(result.status, cbor.encode(dict(revision=result.revision)) if result.ok else b'')


def _validate_wire(raw, descriptor):
    """Strict B6.5.1 validation of Frame and nested Header, before hashing."""
    pos, seen = 0, set()

    def varint():
        nonlocal pos
        value, start = 0, pos
        for shift in range(0, 70, 7):
            require(pos < len(raw), D.BAD_CANONICAL)
            byte = raw[pos]
            pos += 1
            value |= (byte & 127) << shift
            if not byte & 128:
                require(value < 1 << 64 and (pos-start == 1 or byte != 0), D.BAD_CANONICAL)
                return value
        raise DynError(D.BAD_CANONICAL, 'varint overflow')

    while pos < len(raw):
        tag = varint()
        number, wire = tag >> 3, tag & 7
        field = descriptor.fields_by_number.get(number)
        require(field is not None and number not in seen, D.BAD_CANONICAL)
        seen.add(number)
        expected = 1 if field.type == field.TYPE_DOUBLE else (2 if field.type in
            (field.TYPE_STRING, field.TYPE_BYTES, field.TYPE_MESSAGE) else 0)
        require(wire == expected, D.BAD_CANONICAL)
        if wire == 0:
            value = varint()
            require(value <= (1 if field.type == field.TYPE_BOOL else
                (0xffffffff if field.type == field.TYPE_UINT32 else (1 << 64)-1)), D.BAD_CANONICAL)
        else:
            size = 8 if wire == 1 else varint()
            end = pos+size
            require(end <= len(raw), D.BAD_CANONICAL)
            if field.type == field.TYPE_MESSAGE:
                _validate_wire(raw[pos:end], field.message_type)
            pos = end


def normalize_put(raw_frames, deadline, *, build_payload=True):
    """Bounded, effect-free B6.5.1 normalization; preserve refusal precedence.

    [DECISION] At most 128 frames / 8 MiB per request. Each nonempty payload
    contains a complete canonical CBOR item; no item spans a frame boundary.
    Negotiated protocol_version is excluded from the semantic Header map.
    """
    from google.protobuf.message import DecodeError
    first, semantic, payloads, count, errors = None, {}, [], 0, []
    pages = []
    total = 0
    for raw in raw_frames:
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        count += 1
        if count > 128 or total+len(raw) > 8*BULK_LIMIT+128*4096:
            errors.append(D.RECORD_REJECTED)
            break
        try:
            frame = pb.Frame.FromString(raw)
        except DecodeError:
            errors.append(D.BAD_CANONICAL)
            break
        try:
            _validate_wire(raw, pb.Frame.DESCRIPTOR)
        except DynError as exc:
            errors.append(exc.status)
        if first is None:
            require(frame.HasField('header'), D.BAD_CANONICAL, 'first frame requires Header')
            first = frame.header
            for field, value in first.ListFields():
                if field.number >= 30:
                    continue
                if field.type == field.TYPE_DOUBLE:
                    try:
                        value = cbor.f64be(value)
                    except cbor.CanonicalError as exc:
                        errors.append(exc.status)
                        continue
                semantic[field.name] = value
        elif frame.HasField('header') and frame.header != first:
            errors.append(D.BAD_CANONICAL)
        chunk = frame.payload
        if len(raw) > BULK_LIMIT+4096 or len(chunk) > BULK_LIMIT:
            errors.append(D.RECORD_REJECTED)
        if chunk:
            try:
                item = cbor.decode(chunk)
            except cbor.CanonicalError:
                errors.append(D.BAD_CANONICAL)
            else:
                if (type(item) is dict and set(item) == {'kind','page'}
                        and item['kind'] == 'block-state-page' and type(item['page']) is bytes):
                    pages.append(item['page'])
        payloads.append(chunk)
        total += len(chunk)
        if total > 8*BULK_LIMIT:
            errors.append(D.RECORD_REJECTED)
            break
    require(first is not None, D.BAD_CANONICAL, 'empty stream')
    if count > 1 and not errors and not all(payloads):
        raise cbor.CanonicalError('empty CBOR item in multi-frame Put')
    if count > 1 and len(pages) == count and not errors:
        # The signature binds the original wire payloads in order. Feed
        # those bytes to SHA-256 before allocating the grouped handler body.
        digest = hashlib.sha256()
        for chunk in payloads:
            digest.update(chunk)
        payload_digest = digest.digest()
        payloads.clear()
        payload = cbor.encode(dict(kind='block-state-pages',pages=pages)) if build_payload else b''
    else:
        payload = b''.join(payloads)
        payload_digest = ids.sha256(payload)
        if not build_payload:
            payload = b''
    preimage = cbor.encode(dict(frame_count=count, header=semantic, payload_digest=payload_digest))
    request = StreamRequest(first.signed_rpc_auth, first.protocol_version, preimage, payload)
    try:
        auth = envelope.open_envelope(first.signed_rpc_auth)['_body']
        if first.run_id != auth.get('run_id') or first.protocol_version != auth.get('protocol_version'):
            errors.append(D.BAD_CANONICAL)
    except DynError as exc:
        errors.append(exc.status)
    if first.total_bytes != total:
        errors.append(D.BAD_CANONICAL)
    if errors:
        # Step-1 framing failures precede limits, even with a valid signature.
        exc = DynError(D.BAD_CANONICAL if D.BAD_CANONICAL in errors else errors[0])
        exc.request = request
        raise exc
    return request


def register(dispatcher, context):
    """WIRE-2 and C-RC2-35 mounts through E0, with control-class mutations."""
    if (getattr(context, 'publication_service', None) is None
            and getattr(context, 'relay_runtime', None) is None
            and not os.environ.get('MESH_DYN_RUN_DIR')):
        return  # E0 embedders may supply their own bulk registry.

    owned = None

    def start():
        nonlocal owned
        if getattr(context, 'publication_service', None) is not None:
            return
        runtime = getattr(context, 'relay_runtime', None)
        require(runtime is not None and context.store is not None and context.control_store is not None,
                D.REFUSED_STATE, 'dynamic publication requires relay runtime, BackboneStore and control_store')
        from mesh.data.clock import ClockReader
        # v2 publication checks the authenticated plan, not a caller-supplied flag.
        owner_policy = None
        if runtime.ro.get('v') == 2:
            run_dir = runtime.config.run_dir
            def read(name):
                try:
                    return (run_dir / name).read_bytes()
                except OSError as exc:
                    raise DynError(D.REFUSED_POLICY, 'v2 publication plan missing ' + name) from exc
            geneses = run_dir / 'cluster-geneses.cbor'
            owner_policy = OwnerPolicy.authenticate(
                runtime.plan.run_object_env, runtime.plan.route_spec,
                root_pubkey=read('root.pub'),
                cluster_genesis_env=read('cluster-genesis.cbor'),
                control_service_cert_env=read('control-service-cert.cbor'),
                now_ms=runtime.clock(),
                capability_limits=read('capability-limits.cbor'),
                cluster_map=runtime.plan.cluster_map,
                cluster_geneses=read('cluster-geneses.cbor') if geneses.is_file() else None)
        context.publication_service = PublicationService(context.control_store, context.store,
            runtime.binding, runtime.ro, committed_clock=ClockReader.from_store(context.control_store,
                S.Partition(runtime.binding['run_id'], 'grants'), runtime.binding, ro=runtime.ro),
            owner_policy=owner_policy,source_blob=(runtime._cpu_source_blob
                if 'cpu_ownership' in runtime.ro or 'native_exports_cid' in runtime.ro else None),
            immutable_source=(runtime.sink.is_immutable
                if 'native_exports_cid' in runtime.ro else None))
        owned = context.publication_service

    def stop():
        nonlocal owned
        if owned is not None and getattr(context, 'publication_service', None) is owned:
            context.publication_service = None
        owned = None

    dispatcher.register_lifecycle(start, stop)

    def get(ctx, body):
        b = decode(body)
        require(isinstance(b, dict))
        if b.get('kind') == 'native-checkpoint-parts':
            from mesh.runtime.fleet_native_checkpoint_source import relay_parts
            return HandlerResult(D.OK, frames=(pb.Frame(payload=relay_parts(ctx, b)),))
        if b.get('kind') == 'native-replay-manifest':
            from mesh.runtime.native_replay_jobs import fragment
            return HandlerResult(D.OK, frames=(pb.Frame(payload=fragment(ctx, b, writing=False)),))
        if b.get('kind') == 'faa-version-page':
            from mesh.runtime.native_faa_pages import page_selection
            return FetchFaaVersion(ctx, S.FAA_VERSION_GET.encode(page_selection(b)), page=b)
        if b.get('kind') == 'faa-version':
            return FetchFaaVersion(ctx, S.FAA_VERSION_GET.encode(b))
        kind = b.pop('kind', 'fetch')
        normalized = cbor.encode(b)
        if kind == 'fetch':
            return FetchBlob(ctx, normalized)
        if kind == 'sync':
            result = SyncExperts(ctx, normalized)
        elif kind == 'poll':
            result = Poll(ctx, normalized)
        else:
            raise DynError(D.RECORD_REJECTED, 'unknown Get kind')
        require(len(result.body) <= BULK_LIMIT, D.RECORD_REJECTED)
        return HandlerResult(D.OK, frames=(pb.Frame(payload=result.body),))
    dispatcher.register_stream_handler('DynBlob', 'Get', get, max_body=65536)
    dispatcher.register_stream_handler('DynBlob', 'Put', Deliver, max_body=65536, normalizer=normalize_put)
    dispatcher.register_handler('DynPublication', 'PublishState', PublishState, max_body=65536)
    dispatcher.register_handler('DynPublication', 'Ack', Ack, max_body=65536)
