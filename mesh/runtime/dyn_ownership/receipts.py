"""B3.6.3/4 manifest and READY receipt verification (producer belongs to E)."""

from mesh.control import projection as P, schema as S
from mesh.runtime.backbone.dyn_handlers.publication import (
    RECEIPT_SET, DURABILITY, manifest_receipt_set, source_copy_digest,
)
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

from .protocol import require


def effect_for(kind, body):
    if kind == 'manifest':
        return {k: body[k] for k in ('block', 'term', 'cut_fold_seq', 'components',
                                     'expected_by_n', 'consumed_vector_cid')}
    require(kind == 'ready', 'unsupported handoff receipt kind')
    result = {k: v for k, v in body.items() if k not in ('v', 'participant_id', 'expected_own_term')}
    result['term'] = body['expected_own_term']
    return result


def replica_keys(raw):
    """Read hints only; verify_set pins and verifies them inside the final CAS."""
    return [S.rest('relay-copy', peer) for peer in RECEIPT_SET.decode(raw)['replica_ids']]


def collect_manifest_receipts(binding, attempt_id, manifest, *, relays):
    """WIRE-3(b) donor driver: two Ack seams, E's single aggregate encoding.

    Each relay callable sends Ack(kind=manifest) or calls the local authorized
    PublicationService.ack_manifest; it must return Signed<durability-receipt>.
    No receipt row exists until T-14 verifies and commits these carried bytes.
    """
    require(len(relays) == 2, 'two manifest relay Ack seams required', D.REFUSED_RECEIPT)
    signed = [ack(attempt_id, manifest) for ack in relays]
    return RECEIPT_SET.encode(manifest_receipt_set(binding, attempt_id, signed))


def verify_set(reads, tx, *, key, receipt_set, binding, kind, block, attempt_id, raw, body, read_blob):
    rs,copies = _validate_set(reads,receipt_set=receipt_set,binding=binding,kind=kind,
        block=block,attempt_id=attempt_id,raw=raw,body=body,read_blob=read_blob)
    for copy_key,copyrow in copies:
        tx.row(copy_key,copyrow)
    # [DECISION] pending C-RC2-40: R(receipt) verifies carried bytes;
    # T-14/T-16 alone create the row in the ownership success set. Replay is
    # handled by the identical q/phash, never by importing a T-58 receipt row.
    require(reads.get(key) is None, 'receipt row already exists', D.REFUSED_RECEIPT)
    tx.absent(key).put(key, receipt_set)
    return rs


def validate_set(reads, *, receipt_set, binding, kind, block, attempt_id, raw, body, read_blob):
    """Verify bytes only. The caller must authenticate their complete source.

    Accepted-cut observers have source proofs, never per-row etcd revisions.
    They cannot create CAS guards from a snapshot revision. Effect owners MUST
    use verify_set, which retains every original fresh-row compare and write.
    """
    return _validate_set(reads,receipt_set=receipt_set,binding=binding,kind=kind,
        block=block,attempt_id=attempt_id,raw=raw,body=body,read_blob=read_blob)[0]


def _validate_set(reads, *, receipt_set, binding, kind, block, attempt_id, raw, body, read_blob):
    rs = RECEIPT_SET.decode(receipt_set)
    require(S.binding_of(rs) == binding and rs['object_kind'] == kind and rs['object_id'] == str(block)
            and rs.get('attempt_id') == attempt_id and 'version' not in rs and 'q' not in rs,
            'receipt context/object/attempt mismatch', D.REFUSED_RECEIPT)
    require(rs['count'] == len(rs['receipt_bytes']) == len(rs['replica_ids']) == len(rs['failure_domains']) == 2
            and not rs['single_copy'] and 'degraded_decision_digest' not in rs
            and len(set(rs['replica_ids'])) == len(set(rs['failure_domains'])) == 2,
            'exact two-replica two-domain set required', D.REFUSED_RECEIPT)
    effect = effect_for(kind, body)
    require(rs['cid'] == ids.cid(cbor.encode(rs['receipt_bytes']))
            and rs['effect_input_digest'] == ids.sha256(cbor.encode([effect, effect]))
            and rs['state_digest'] == ids.sha256(raw),
            'receipt set digest mismatch', D.REFUSED_DIGEST)
    if kind == 'manifest':
        expected = manifest_receipt_set(binding, attempt_id, rs['receipt_bytes'])
        require(rs == expected, 'manifest set differs from E aggregate', D.REFUSED_RECEIPT)
    copies = []
    for signed, peer, domain in zip(rs['receipt_bytes'], rs['replica_ids'], rs['failure_domains'], strict=True):
        pubkey = peer[-32:]
        require(ids.peer_id(pubkey) == peer, 'receipt replica is not an identity PeerId', D.REFUSED_SIGNATURE)
        b = DURABILITY.validate(envelope.verify('durability-receipt', signed, pubkey).body)
        copy_key = S.rest('relay-copy', peer)
        copyrow = reads.get(copy_key)
        require(copyrow is not None, 'replica authorization copy absent', D.REFUSED_RECEIPT)
        copy = P.SOURCE_COPY.decode(copyrow.value)
        require(copy['copy_kind'] == 'relay' and copy['source_domain'] == 'relays'
                and copy['source_lineage'] == binding['lineage_id']
                and copy['decision_digest'] == source_copy_digest(copy),
                'replica authorization copy binding mismatch', D.REFUSED_RECEIPT)
        relay_bytes = read_blob(copy['payload_cid'])
        require(ids.cid(relay_bytes) == copy['payload_cid'] and ids.sha256(relay_bytes) == copy['payload_digest'],
                'replica authorization payload mismatch', D.REFUSED_DIGEST)
        relay = cbor.decode(relay_bytes)
        require(relay.get('peer_id') == peer and relay.get('status') == 'active'
                and relay.get('failure_domain') == domain,
                'replica is unauthorized or in another failure domain', D.REFUSED_RECEIPT)
        require(S.binding_of(b) == binding and b['object_kind'] == kind and b['object_id'] == str(block)
                and b.get('attempt_id') == attempt_id and 'version' not in b and 'q' not in b
                and b['replica'] == peer and b['failure_domain'] == domain and b['fsync']
                and b['bytes_cid'] == ids.cid(raw) and b['readback_digest'] == ids.sha256(raw)
                and b['effect'] == effect,
                'durability receipt differs from exact signed envelope/effect', D.REFUSED_RECEIPT)
        copies.append((copy_key,copyrow))
    return rs,tuple(copies)
