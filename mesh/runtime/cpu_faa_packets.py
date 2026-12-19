"""Original participant FAA packets and two physical durable packet copies.

Bulk preparation grants no admission or canonical credit. Source projection
and N must recheck this exact signed effect with current member/lease/fences.
"""
from mesh.control import projection as P,schema as S
from mesh.runtime import cpu_lifecycle as L,cpu_faa_work as W
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


def metadata_request(raw):
    body=S.FAA_PACKET_METADATA.decode(envelope.open_envelope(raw)['body'])
    return S.FAA_SUBMIT.validate(dict(body,v=1))


def certificate(signed_work,signed_metadata):
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(signed_work)['body'])
    return S.CPU_FAA_WORK_CERT.encode(dict(v=1,**S.binding_of(work),work_id=work['work_id'],
        work=signed_work,metadata=signed_metadata))


def verify_certificate(raw,*,run):
    """Immutable provenance, independent of current effect authorization."""
    cert=S.CPU_FAA_WORK_CERT.decode(raw)
    L.work_policy(run)
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(cert['work'])['body'])
    subject=next((s for s in run['cpu_execution']['subjects'] if s['participant_id'] == work['participant_id']),None)
    require(subject is not None and subject['node_pubkey'] == work['producer_pubkey']
        and S.binding_of(cert) == S.binding_of(work) == S.binding_of(run)
        and cert['work_id'] == work['work_id']
        and (work['incarnation'],work['seq'],work['base_version'],work['capture_seq'],
            work['input_tokens'],work['productive_unmasked_tokens']) == (1,1,0,3,24,21),D.REFUSED_BINDING)
    envelope.verify('productive-work-evidence',cert['work'],subject['node_pubkey'])
    meta=S.FAA_PACKET_METADATA.decode(envelope.verify('faa-packet',cert['metadata'],subject['node_pubkey']).body_bytes)
    require(S.binding_of(meta) == S.binding_of(work) and all(meta[k] == work[k]
        for k in ('name','participant_id','incarnation','seq','base_version','rng_context'))
        and (meta['work_cid'],meta['work_digest'],meta['packet_cid'],meta['packet_digest'],meta['actual_tokens']) ==
            (ids.cid(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work)),ids.sha256(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work)),
             work['payload_cid'],work['payload_digest'],work['productive_unmasked_tokens']),D.REFUSED_BINDING)
    return cert,work,meta


def validate_packet(signed_work,signed_metadata,packet,*,run,batch_raw,policy_raw,fetch,control_key,now_ms):
    """A node signature cannot invent aggregate gradients or productive mass."""
    L.work_policy(run)
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(signed_work)['body'])
    require(ids.cid(batch_raw) == work['assignment_cid'],D.REFUSED_RECEIPT)
    def original(cid):return batch_raw if cid == work['assignment_cid'] else fetch(cid)
    produced=W.verify_signed(signed_work,run=run,fetch=original,control_key=control_key,
        policy_raw=policy_raw,now_ms=now_ms)
    verified=envelope.verify('faa-packet',signed_metadata,work['producer_pubkey'])
    metadata=S.FAA_PACKET_METADATA.decode(verified.body_bytes)
    require(S.binding_of(metadata) == S.binding_of(run) and metadata['name'] == work['name']
        and (metadata['participant_id'],metadata['incarnation'],metadata['seq'],metadata['base_version'],
             metadata['actual_tokens'],metadata['rng_context'],metadata['packet_cid'],metadata['packet_digest'],
             metadata['work_cid'],metadata['work_digest'],metadata['grant_context']) ==
            (work['participant_id'],work['incarnation'],1,0,21,work['rng_context'],
             work['payload_cid'],work['payload_digest'],ids.cid(produced.work),ids.sha256(produced.work),
             ids.sha256(cbor.encode(produced.batch['grant_cids'])))
        and produced.packet == packet,D.REFUSED_BINDING,
        'FAA original signed packet differs from complete replayed G work')
    return produced,metadata


def packet_effect(work,metadata):
    return dict(name=work['name'],participant_id=work['participant_id'],incarnation=work['incarnation'],
        seq=work['seq'],work_id=work['work_id'],work_cid=ids.cid(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work)),
        metadata_cid=ids.cid(metadata),packet_cid=work['payload_cid'])


def prepare_copy(disk,binding,signed_work,signed_metadata,packet,*,participant,quota):
    """Caller authenticates current source; this only stages exact disk bytes."""
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(signed_work)['body'])
    S.FAA_PACKET_METADATA.decode(envelope.verify('faa-packet',signed_metadata,work['producer_pubkey']).body_bytes)
    envelope.verify('productive-work-evidence',signed_work,work['producer_pubkey'])
    require(S.binding_of(work) == S.binding_of(binding) and work['participant_id'] == participant
        and ids.cid(packet) == work['payload_cid'] and ids.sha256(packet) == work['payload_digest'],D.REFUSED_DIGEST)
    items=[('faa-packet',packet),('faa-packet-metadata',signed_metadata),('productive-work-evidence',signed_work)]
    disk.dyn_stage_preparations(binding,items,participant=participant,quota=quota,refs=[])
    for _,raw in items:require(disk.dyn_read_blob(binding,ids.cid(raw)) == raw,D.REFUSED_DIGEST)


def receipt(disk,binding,signed_work,signed_metadata,*,seed,failure_domain,before_sign=None):
    """Sign only the original prepared physical readbacks, after fsync."""
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(signed_work)['body'])
    envelope.verify('productive-work-evidence',signed_work,work['producer_pubkey'])
    metadata=S.FAA_PACKET_METADATA.decode(envelope.verify('faa-packet',signed_metadata,work['producer_pubkey']).body_bytes)
    require(S.binding_of(work) == S.binding_of(metadata) == S.binding_of(binding)
        and metadata['work_cid'] == ids.cid(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work))
        and metadata['packet_cid'] == work['payload_cid'],D.REFUSED_BINDING)
    packet=disk.dyn_read_blob(binding,work['payload_cid'])
    require(type(packet) is bytes and ids.cid(packet) == work['payload_cid']
        and ids.sha256(packet) == work['payload_digest']
        and disk.dyn_read_blob(binding,ids.cid(signed_work)) == signed_work
        and disk.dyn_read_blob(binding,ids.cid(signed_metadata)) == signed_metadata,D.REFUSED_RECEIPT,
        'full original FAA packet/work/metadata lacks physical prepared readback')
    if before_sign is not None:before_sign()
    return envelope.sign('durability-receipt',E.DURABILITY.encode(dict(v=1,**S.binding_of(binding),
        object_kind='faa-packet',object_id=work['work_id'].hex(),version=0,
        replica=ids.peer_id(envelope.pubkey_of_seed(seed)),failure_domain=failure_domain,fsync=True,
        bytes_cid=work['payload_cid'],readback_digest=work['payload_digest'],
        effect=packet_effect(work,signed_metadata))),seed)


def receipt_set(binding,signed_work,signed_metadata,signed):
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(signed_work)['body'])
    envelope.verify('productive-work-evidence',signed_work,work['producer_pubkey'])
    metadata=S.FAA_PACKET_METADATA.decode(envelope.verify('faa-packet',signed_metadata,work['producer_pubkey']).body_bytes)
    require(S.binding_of(work) == S.binding_of(metadata) == S.binding_of(binding)
        and metadata['work_cid'] == ids.cid(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work))
        and metadata['packet_cid'] == work['payload_cid'],D.REFUSED_BINDING)
    effect=packet_effect(work,signed_metadata)
    require(type(signed) is list and len(signed) == 2 and all(type(s) is bytes for s in signed),D.REFUSED_RECEIPT)
    bodies=[]
    for raw in signed:
        opened=E.DURABILITY.decode(envelope.open_envelope(raw)['body'])
        peer=opened['replica']
        body=E.DURABILITY.decode(envelope.verify('durability-receipt',raw,ids.pubkey_from_peer_id(peer)).body_bytes)
        require(S.binding_of(body) == S.binding_of(binding) and body['object_kind'] == 'faa-packet'
            and body['object_id'] == work['work_id'].hex() and body.get('version') == 0
            and 'q' not in body and 'attempt_id' not in body and body['fsync']
            and (body['bytes_cid'],body['readback_digest'],body['effect']) ==
                (work['payload_cid'],work['payload_digest'],effect),D.REFUSED_RECEIPT)
        bodies.append(body)
    require(len({b['replica'] for b in bodies}) == len({b['failure_domain'] for b in bodies}) == 2,D.REFUSED_RECEIPT)
    return E.RECEIPT_SET.encode(dict(v=1,**S.binding_of(binding),object_kind='faa-packet',
        object_id=work['work_id'].hex(),version=0,effect_input_digest=ids.sha256(cbor.encode([effect,effect])),
        receipt_bytes=signed,replica_ids=[b['replica'] for b in bodies],failure_domains=[b['failure_domain'] for b in bodies],
        count=2,cid=ids.cid(cbor.encode(signed)),state_digest=work['payload_digest'],single_copy=False,term=1))


def verify_receipts(reads,rs_raw,signed_work,signed_metadata,*,binding,fetch):
    rs=E.RECEIPT_SET.decode(rs_raw)
    require(receipt_set(binding,signed_work,signed_metadata,rs['receipt_bytes']) == rs_raw,D.REFUSED_RECEIPT)
    keys=[]
    for peer,domain in zip(rs['replica_ids'],rs['failure_domains'],strict=True):
        key=S.rest('relay-copy',peer)
        row=reads.get(key)
        require(row is not None,D.REFUSED_RECEIPT)
        copy=P.SOURCE_COPY.decode(row.value)
        require((copy['copy_kind'],copy['source_domain'],copy['source_partition'],copy['source_lineage']) ==
            ('relay','relays','0',binding['lineage_id']) and copy['decision_digest'] == E.source_copy_digest(copy),D.REFUSED_RECEIPT)
        raw=fetch(copy['payload_cid'])
        require(type(raw) is bytes and ids.cid(raw) == copy['payload_cid']
            and ids.sha256(raw) == copy['payload_digest'],D.REFUSED_DIGEST)
        relay=S.RELAY_RECORD.decode(raw)
        require((relay['peer_id'],relay['status'],relay['failure_domain']) == (peer,'active',domain),D.REFUSED_RECEIPT)
        keys.append(key)
    return tuple(keys)
