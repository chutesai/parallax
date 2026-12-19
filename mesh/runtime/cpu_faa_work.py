"""Original CPU G work to a deterministic, independently replayed FAA packet.

The three Complete receipts are the work source. Their final grant is only a
selector; productive mass comes from every original masked backward. Nothing
here authorizes an import, admission, canonical commit or installation.
"""
from dataclasses import dataclass
import math
import struct

from mesh.control import schema as S
from mesh.control.services.cpu_work_batch import verify_batch
from mesh.data.fleet_stream import TokenBatch
from mesh.data.grants import RANGE
from mesh.data.tiles import CorpusManifest
from mesh.participant.backends.cpu import CpuEmbedding
from mesh.runtime import cpu_lifecycle as L,indexer_faa,router_faa
from mesh.runtime.cpu_faa_capture import CpuFaaCapture
from mesh.runtime.cpu_faa_replay import current_replays
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


KERNELS={'indexer':indexer_faa,'router':router_faa}


def measure_norm(name,raw):
    require(name in KERNELS,D.REFUSED_BINDING)
    packet=KERNELS[name].decode_packet(raw)
    gradients=packet['gradient_sums' if name == 'indexer' else 'G_lm']
    norm=math.sqrt(math.fsum(float(t.double().square().sum()) for t in gradients.values()))
    require(math.isfinite(norm) and norm >= 0,D.REFUSED_DIGEST)
    return norm


def work_identity(run,name,pid,work_cids):
    L.work_policy(run)
    require(name in KERNELS and type(work_cids) is list and len(set(work_cids)) == 3
        and all(ids.is_cid(cid) for cid in work_cids),D.REFUSED_BINDING)
    require(pid in {s['participant_id'] for s in run['cpu_execution']['subjects']},D.REFUSED_ROLE)
    return ids.sha256(cbor.encode(dict(v=1,**S.binding_of(run),name=name,
        participant_id=pid,incarnation=1,seq=1,work_cids=work_cids)))


@dataclass(frozen=True)
class CpuFaaWork:
    batch: dict
    capture: CpuFaaCapture
    packet: bytes
    work: bytes
    objects: dict


def from_batch(raw,*,name,run,fetch,control_key,policy_raw):
    """Replay signed corpus/main/auxiliary state, including both packet codecs.

    The imported batch retains the original accepted head and every G receipt.
    No caller-chosen packet ID, source head, norm, count, RNG or certificate
    lifetime can create another work identity from the same original G facts.
    """
    L.work_policy(run)
    require(name in KERNELS,D.REFUSED_BINDING)
    batch=verify_batch(raw,run=run,fetch=fetch,control_key=control_key)
    policy=S.POLICY_COPIES.decode(policy_raw)
    require(S.binding_of(policy) == S.binding_of(run)
        and policy['run_object_digest'] == ids.sha256(S.RUN_OBJECTS.encode(run)),D.REFUSED_POLICY)
    objects,labels={},{}
    def add(data,label):
        require(type(data) is bytes and len(data) <= S.BULK_BYTES,D.REFUSED_LIMIT)
        cid=ids.cid(data)
        require(cid not in labels or labels[cid] == label,D.REFUSED_BINDING)
        objects[cid],labels[cid]=data,label
        return cid
    def blob(cid,label):
        data=fetch(cid)
        require(type(data) is bytes and ids.cid(data) == cid,D.REFUSED_DIGEST)
        add(data,label)
        return data
    for dep in cbor.decode(fetch(batch['dependencies'])):
        blob(dep['cid'],dep['record'])
    add(raw,'cpu-work-batch')
    recipe_raw=blob(run['model']['recipe_cid'],'training-recipe')
    manifest=CorpusManifest(blob(run['corpus_manifest_cid'],'corpus-manifest'),control_key)
    require(S.binding_of(manifest.body) == S.binding_of(run)
        and len(manifest.body['tiles']) == 1,D.REFUSED_POLICY)
    states={n:kernel.decode_state(L.faa_seed(run,n,fetch)) for n,kernel in KERNELS.items()}
    # N checks the same work through evidence, admission, replication and
    # queue construction in ONE original effect. Repeat every source fetch,
    # signature/schema/binding check; share only its private deterministic
    # numerical execution, keyed by the exact original numerical boundaries,
    # run, recipe and seed bytes. Two distinct contributors can have the SAME
    # numerical inputs: their batch IDs/signatures are not arithmetic inputs.
    # verify_batch has authenticated every original result above; this lookup
    # grants nothing, and ALL original per-contributor verifiers below repeat.
    replays=current_replays()
    numerical_source=raw
    if replays is not None:
        numerical_source=[]
        for cid in batch['work_cids']:
            result=S.CPU_WORK_RESULT.decode(fetch(cid))
            report=envelope.open_envelope(result['report'])['_body']
            if report.get('v')!=3 or type(report.get('faa_step')) is not bytes:
                numerical_source=raw  # Preserve original unsupported-report refusal.
                break
            numerical_source.append(report['faa_step'])
    if type(numerical_source) is list:numerical_source=tuple(numerical_source)
    replay_key=(numerical_source,S.RUN_OBJECTS.encode(run),recipe_raw,
        tuple((n,KERNELS[n].encode_state(states[n])) for n in KERNELS))
    previous=None if replays is None else replays.get(replay_key)
    if previous is None:
        backend=CpuEmbedding(run,recipe_raw=recipe_raw)
        capture=backend.faa_capture=CpuFaaCapture(backend,states)
        numerical=[]
    else:
        capture,numerical,snapshot=previous
        require(capture.snapshot()==snapshot,D.REFUSED_DIGEST,'private CPU replay changed')
    pid,inc=batch['participant_id'],batch['incarnation']
    subject=next(s for s in run['cpu_execution']['subjects'] if s['participant_id'] == pid)
    measurement=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        subject['measurement'],subject['node_pubkey']).body_bytes)
    masks=[]
    for i,(wc,gc) in enumerate(zip(batch['work_cids'],batch['grant_cids']),1):
        result=S.CPU_WORK_RESULT.decode(fetch(wc))
        report=S.validate_cpu_work_report(run,S.CPU_WORK_REPORTS.decode(envelope.verify(
            'cpu-work-report',result['report'],subject['node_pubkey']).body_bytes))
        grant=RANGE.decode(fetch(gc))
        require((grant['participant_id'],grant['incarnation'],grant['range_id'],grant['token_count'],
            grant['part_count'],grant['remaining_tokens']) == (pid,inc,batch['range_ids'][i-1],8,1,8),D.REFUSED_BINDING)
        parts=manifest.parts(grant['visit_interval'])
        require(len(parts) == 1 and (parts[0]['tokens'],parts[0]['tile_part']) == (8,0),D.REFUSED_BINDING)
        tile=manifest.tile(parts[0]['tile_index'])
        # G's signed capture already carries these exact input bytes. Bind
        # their CID to the independently signed corpus instead of opening a
        # second unauthenticated corpus fetch path in a supervisor.
        tokens_raw=S.CPU_FAA_STEP.decode(report['faa_step'])['inputs']
        require(len(tokens_raw) == 32 and ids.cid(tokens_raw) == tile['cid'],D.REFUSED_DIGEST)
        tokens=struct.unpack('<8I',tokens_raw)
        inputs=TokenBatch(1,tokens_raw,struct.pack('<8I',*(tokens[1:]+(0,))),bytes([1]*7+[0]),
            1,8,8,7,8,((grant['range_id'],0,8,1),),'o200k-d1',201216)
        if previous is None:
            measured=backend.step(inputs)
            # The private auxiliary producer already captured the complete
            # numerical/optimizer/RNG bytes at BOTH actual step boundaries.
            # Reuse those independently generated bytes, not the untrusted
            # G report or CpuStep's parameter-only change digests. snapshot()
            # below still compares the final physical backend with this row.
            boundary=S.CPU_FAA_STEP.decode(capture.rows[-1])
            actual=(boundary['before_digest'],boundary['after_digest'],
                cbor.f64be(measured.loss),capture.rows[-1])
            numerical.append(actual)
        else:actual=numerical[i-1]
        require(report['v'] == 3 and report['capture_seq'] == i
            and report['package_digest'] == measurement['package_digest']
            and report['recipe_cid'] == run['model']['recipe_cid']
            and (report['before_digest'],report['after_digest'],report['loss'],report['faa_step']) ==
                actual,D.REFUSED_DIGEST,
            'CPU FAA work differs from independent original full-state/backward replay')
        masks.append(report['mask'])
    work_id=work_identity(run,name,pid,batch['work_cids'])
    node_id=sorted(s['participant_id'] for s in run['cpu_execution']['subjects']).index(pid)
    # No caller receives this private arithmetic until the complete physical
    # backend is compared with its original last G boundary below. Check AFTER
    # packet construction, so mutation there cannot hide behind an earlier
    # snapshot. Reuse ONLY those immutable verified bytes for RNG/cache IDs.
    packet=capture._packet(name,node_id=node_id,packet_id=work_id.hex())
    snapshot=capture.snapshot()
    if previous is not None:
        require(snapshot==previous[2],D.REFUSED_DIGEST,'private CPU replay changed during packet construction')
    packet_cid=add(packet,'faa-packet-data')
    mask_cid=add(b''.join(masks),'productive-mask')
    deps=S.dependency_vector_bytes(cbor.sorted_iarray([
        dict(cid=cid,record=label) for cid,label in labels.items()],('cid',)))
    objects[ids.cid(deps)]=deps
    # This certificate's immutable lifetime is the ORIGINAL node-signed CPU
    # measurement expiry. It neither extends a G report deadline nor any RPC:
    # each later effect still requires its own original five-second request,
    # current policy/member/lease/fence and this unexpired measured source.
    value=dict(v=2,**S.binding_of(run),name=name,participant_id=pid,incarnation=inc,
        seq=1,base_version=0,rng_context=ids.sha256(snapshot),
        payload_cid=packet_cid,payload_digest=ids.sha256(packet),
        grant_cid=batch['grant_cids'][-1],completion_cid=batch['completion_cids'][-1],
        assignment_cid=ids.cid(raw),policy_cid=ids.cid(policy_raw),work_class='training',
        input_tokens=batch['input_tokens'],productive_unmasked_tokens=batch['productive_unmasked_tokens'],
        norm=cbor.f64be(measure_norm(name,packet)),source_generation=batch['source_generation'],
        source_revision=batch['source_revision'],dependencies=ids.cid(deps),work_id=work_id,
        producer_pubkey=subject['node_pubkey'],capture_seq=3,measurement_cid=mask_cid,
        source_head_cid=batch['source_head_cid'],source_vector_cid=batch['source_vector_cid'],
        dependency_vector_cid=ids.cid(deps),original_deadline_unix_ms=measurement['expiry_unix_ms'])
    result=CpuFaaWork(batch,capture,packet,S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(value),objects)
    if replays is not None and previous is None:
        if len(replays)>=8:replays.popitem(last=False)
        replays[replay_key]=(capture,tuple(numerical),snapshot)
    return result


def verify_signed(signed,*,run,fetch,control_key,policy_raw,now_ms):
    """The signature and every independently derived field must agree."""
    from mesh.data.work_proof import validate_measured_work
    opened=envelope.open_envelope(signed)
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(opened['body'])
    L.work_policy(run)
    value=from_batch(fetch(work['assignment_cid']),name=work['name'],run=run,fetch=fetch,
        control_key=control_key,policy_raw=policy_raw)
    require(value.work == opened['body'],D.REFUSED_DIGEST,
        'CPU FAA measured source differs from its original complete G chain')
    validate_measured_work(work,value.work,signed,read_blob=lambda cid:value.objects.get(cid) or fetch(cid),now_ms=now_ms)
    return value
