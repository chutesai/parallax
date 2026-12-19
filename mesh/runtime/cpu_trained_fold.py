"""First CPU trained fold through the ordinary T2/T5 accepted-set consumer.

The certified tiny recipe has one document and three deterministic AdamW
boundaries. Positive contributors must carry that exact independently replayed
numerical trajectory. Their weighted mean is therefore the same exact vector;
the selected original full capture preserves its warm/timing bytes. Clipped or
different trajectories are refused, never installed under an invented codec.
    A first trained publication requires positive terminal weight. Zero-weight
    work cannot become a trained head or roll a live optimizer back to step 0.
"""
import math
import struct
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction

from mesh.control import schema as S
from mesh.data.fleet_stream import TokenBatch
from mesh.data.tiles import CorpusManifest
from mesh.participant.backends.cpu import CpuEmbedding
from mesh.participant.backends.cpu_owner import CpuOwnerState
from mesh.runtime import fleet_cpu_state as C, fleet_state_pages as P
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.fleet_cpu_contribution import decode_payload
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.fleet_screen import AuthenticatedContribution
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS, BlockInstallState
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


_references = ContextVar('cpu_trained_original_reference', default=None)


@contextmanager
def reference_scope():
    """One E consumer shares immutable reference numerics, never authority."""
    token = _references.set({})
    try: yield
    finally: _references.reset(token)


def with_intake(state,run,streams):
    vector = cbor.encode(cbor.sorted_iarray(streams,('stream_id',)))
    components = list(state.components)
    for name in ('consumed_sequences','evidence_watermarks'):
        # Replace only the global row. Any extraneous slot must still reach
        # the full CPU inventory check, even when its data equals the vector.
        slots = [row for row in state._rows(state.component(name)) if row[0] is not None]
        components[BLOCK_COMPONENTS.index(name)] = state._encode_rows([(None,None,vector),*slots])
    output = BlockInstallState(C.geometry(run),0,tuple(components))
    C.validate(output,run)
    return output


class CpuTrainedFold:
    def __init__(self,run,*,ownership,fetch,source,packet_for):
        require(S.RUN_OBJECTS.encode(run) == ownership.raw,D.REFUSED_POLICY)
        self.run,self.ownership,self.fetch,self.source = S.RUN_OBJECTS.decode(ownership.raw),ownership,fetch,source
        self.packet_for = packet_for

    def blob(self,cid):
        raw = self.fetch(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid,D.REFUSED_DIGEST)
        require(len(raw) <= S.BULK_BYTES,D.REFUSED_LIMIT)
        return raw

    def packet_hints(self,head):
        require((head['block'],head['term'],head['fold_seq']) == (0,1,2),D.REFUSED_PREDECESSOR)
        require(len(head['frame_cids']) == 1,D.REFUSED_BINDING)
        holder = self.run['cpu_ownership']['initial_holder']
        subject = next(s for s in self.run['cpu_execution']['subjects'] if s['participant_id'] == holder)
        frame = self.blob(head['frame_cids'][0])
        fh,payload = E.decode_frame(frame,subject['node_pubkey'])
        require((fh['block'],fh['term'],fh['fold_seq'],fh['chain_hash']) ==
            (0,1,2,head['chain_hash']),D.REFUSED_BINDING)
        body = E._payload(payload)
        entries = body['contribution_ids']
        require(0 < len(entries) <= len(self.run['cpu_execution']['subjects']),D.REFUSED_BINDING)
        packets = []
        for entry in entries:
            require(any(s['participant_id'] == entry['stream_id'] for s in self.run['cpu_execution']['subjects'])
                and entry['seq'] == 1,D.REFUSED_BINDING)
            signed,_ = self.packet_for(entry['stream_id'],1,entry['seq'])
            packet = CONTRIBUTION.decode(envelope.open_envelope(signed)['body'])
            require((packet['participant_id'],packet['incarnation'],packet['sequence']) ==
                (entry['stream_id'],1,entry['seq']),D.REFUSED_BINDING)
            packets.append(signed)
        return tuple(packets)

    def read_keys(self,head):
        self.packet_hints(head)
        return ('own/0','head/0',*self.source.keys())

    def packets(self,head,reads):
        prior = reads.decoded('head/0',E.HEAD)
        require(prior is not None and (prior['block'],prior['term'],prior['fold_seq']) == (0,1,1)
            and head['previous_head_digest'] == ids.sha256(reads.get('head/0').value),D.REFUSED_PREDECESSOR)
        return self.packet_hints(head)

    def authenticate(self,raw,reads):
        body = CONTRIBUTION.decode(envelope.open_envelope(raw)['body'])
        require(S.binding_of(body) == S.binding_of(self.run),D.WRONG_RUN)
        pid,inc = body['participant_id'],body['incarnation']
        from mesh.control import members as M
        member_source = reads.decoded('src/member/'+pid,M.SOURCE_MEMBER)
        require(member_source is not None,D.REFUSED_AUTH)
        member = M.PARTICIPANT_RECORD.decode(self.blob(ids.CID_PREFIX+member_source['source_digest']))
        body = CONTRIBUTION.decode(envelope.verify('trunk-contribution',raw,member['node_pubkey']).body_bytes)
        require((member['participant_id'],member['incarnation'],body['frag'],body['base_version'],body['version'],body['sequence']) ==
            (pid,inc,0,1,2,1),D.REFUSED_BINDING)
        payload = self.blob(body['payload_cid'])
        require(ids.sha256(payload) == body['payload_digest'],D.REFUSED_DIGEST)
        # T5 independently checks all original G evidence and full state.
        return AuthenticatedContribution(pid,inc,body['sequence'],payload,cbor.from_f64be(body['norm']),
            body['actual_tokens'],Fraction(1,1))

    def decode(self,payload): return decode_payload(payload,run=self.run,fetch=self.blob)[3]
    def norm(self,payload): return decode_payload(payload,run=self.run,fetch=self.blob)[4]

    def _canonical_inputs(self):
        # The manifest's original signature authenticates the reference input.
        # No received contribution or initial parameter direction supplies it.
        kid = envelope.open_envelope(self.ownership.policy.signed)['signer_key_id']
        cluster = S.CLUSTER_GENESIS.decode(self.ownership.policy.cluster_genesis)
        from mesh.control import genesis as G
        cert = G.CONTROL_SERVICE_CERT.decode(envelope.verify('control-service-cert',
            self.blob(cluster['control_service_cert_cid']),self.ownership.policy.root_pubkey).body_bytes)
        require(ids.kid(cert['subject_pubkey']) == kid,D.REFUSED_SIGNATURE)
        manifest = CorpusManifest(self.blob(self.run['corpus_manifest_cid']),cert['subject_pubkey'])
        require(manifest.cid == self.run['corpus_manifest_cid'] and len(manifest.body['tiles']) == 1,D.REFUSED_POLICY)
        tile = manifest.body['tiles'][0]
        require(tile['token_count'] == 8 and tile['part_tokens'] == [8],D.REFUSED_POLICY)
        raw = self.blob(tile['cid'])
        require(len(raw) == 32,D.REFUSED_DIGEST)
        tokens = struct.unpack('<8I',raw)
        batch = TokenBatch(1,raw,struct.pack('<8I',*(tokens[1:]+(0,))),bytes([1]*7+[0]),
            1,8,8,7,8,(),'o200k-d1',201216)
        return raw,batch,self.blob(self.run['model']['recipe_cid'])

    def _canonical_backend(self,batch,recipe_raw):
        backend = CpuEmbedding(self.run,recipe_raw=recipe_raw)
        require(backend.recipe['steps'] == S.cpu_qualification_steps(self.run),D.REFUSED_POLICY)
        for _ in range(backend.recipe['steps']): backend.step(batch)
        return backend

    def canonical(self):
        _,batch,recipe_raw = self._canonical_inputs()
        return self._canonical_backend(batch,recipe_raw)

    def canonical_values(self):
        # Authenticate the original certificate/manifest/CIDs on EVERY call.
        # Only the deterministic vector and digest enter this request-local
        # cache, keyed by the full run, recipe and original token bytes. No
        # mutable backend or validation result survives a numerical replay.
        raw,batch,recipe_raw = self._canonical_inputs()
        key = (S.RUN_OBJECTS.encode(self.run),recipe_raw,raw)
        references = _references.get()
        if references is not None and key in references:return references[key]
        backend = self._canonical_backend(batch,recipe_raw)
        delta = backend.contribution()
        vector = struct.unpack(f'={len(delta) // 4}f', delta)
        del delta
        result = vector, backend.work_digest()
        if references is not None:references[key] = result
        return result

    def reference(self,reads):
        return self.canonical_values()[0]

    def full_state(self,accepted,prior,reads):
        require(accepted and type(prior) is bytes,D.REFUSED_BINDING)
        require(any(item.weight > 0 for item in accepted),D.REFUSED_STATE,
            'a first trained CPU head requires original positive admission weight')
        old = reads.get('head/0')
        require(old is not None,D.REFUSED_PREDECESSOR)
        head = E.HEAD.decode(old.value)
        require((head['block'],head['term'],head['fold_seq']) == (0,1,1),D.REFUSED_PREDECESSOR)
        descriptor = P.describe(prior,run_object=self.run,block=0,term=1,fold_seq=1)
        require(descriptor is not None,D.REFUSED_BINDING)
        raw,_ = P.read(descriptor,self.blob,run_object=self.run,collect=True, retain_pages=False)
        base = load_block(raw, geometry=C.geometry(self.run), block=0,
            expected_digest=descriptor['state_digest'], state_type=BlockInstallState)
        values,_ = C.validate(base,self.run)
        require(all(v['optimizer_steps']['steps'] == 0 for v in values.values()),D.REFUSED_PREDECESSOR)
        base = CpuOwnerState._pin(base,self.run,old.value)
        reference,canonical_digest = self.canonical_values()
        states,streams = [],[]
        for item in accepted:
            c = item.contribution
            value,state,candidate,vector,norm = decode_payload(c.payload,run=self.run,fetch=self.blob)
            require(type(item.weight) is int and 0 <= item.weight <= c.actual_tokens == 7*S.cpu_qualification_steps(self.run)
                and item.clipped == vector == reference and math.isfinite(norm),D.REFUSED_DIGEST,
                'CPU first fold requires the exact certified unclipped trajectory')
            require(value['base_head'] == old.value and candidate.work_digest() == canonical_digest,D.REFUSED_DIGEST)
            streams.append(dict(stream_id=c.participant_id,seq=c.sequence))
            if item.weight: states.append((c.participant_id,state))
        require(len({e['stream_id'] for e in streams}) == len(streams),D.REFUSED_REPLAY)
        # A mean of identical exact updates equals that update. Keep an actual
        # original capture's full optimizer/RNG/timing bytes; never regenerate
        # installed warm state from a deterministic digest.
        output = min(states,key=lambda item:item[0])[1] if states else base
        return with_intake(output,self.run,streams)

    def fold(self,accepted,prior,reads):
        output = self.full_state(accepted,prior,reads)
        return P.prepare(output.to_bytes(),run_object=self.run,block=0,term=1,fold_seq=2)[0]

    @staticmethod
    def contribution_ids(plan,reads):
        require(plan.result.accepted and all(d.status == D.OK for d in plan.result.decisions),D.REFUSED_BINDING)
        return cbor.sorted_iarray([dict(stream_id=item.contribution.participant_id,seq=item.contribution.sequence)
            for item in plan.result.accepted],('stream_id','seq'))


def consumer(run,*,ownership,fetch,source,asynchronous,disk,binding):
    from mesh.runtime.fleet_owner import OwnerSetConsumer, OwnerDiskBlobs
    from mesh.runtime.fleet_screen import FleetScreen
    fold = CpuTrainedFold(run,ownership=ownership,fetch=fetch,source=source,
        packet_for=lambda pid,inc,seq:disk.dyn_cpu_contribution(binding,pid,inc,seq))
    screen = FleetScreen(run,owner_policy=ownership.policy,fetch_blob=fetch,authenticate=fold.authenticate,
        decode=fold.decode,payload_norm=fold.norm,reference=fold.reference,source=source)
    return OwnerSetConsumer(screen,blobs=OwnerDiskBlobs(disk,binding),asynchronous=asynchronous),fold
