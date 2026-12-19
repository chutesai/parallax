"""Independent live signed-cut evidence reader for the CPU M1 oracle.

Full M1 acceptance additionally needs actual physical installation exports,
all causal links, and original post-departure request denial. This reader
never treats a local label, a historical timestamp or a digest as that proof.
"""
from dataclasses import dataclass
import time
from types import MappingProxyType

from mesh.control import heads as H, schema as S
from mesh.participant.session import ParticipantTrust, TrustAnchors, crl_trust
from mesh.runtime.accepted_cut_export import unpack
from mesh.runtime.committed_reads import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError,DynStatus as D


@dataclass(frozen=True,init=False)
class CheckedCut:
    head_env: bytes
    run_env: bytes
    anchors: TrustAnchors
    blobs: object
    rows: object
    control_pubkey: bytes
    trust_store: object
    native_subjects: tuple = ()
    native_source_digest: bytes = b''
    native_reads: tuple = ()

    def __init__(self,*args,**kwargs):
        raise DynError(D.REFUSED_AUTH,'use SignedCutOracle.verify')

    @property
    def head_cid(self):return ids.cid(self.head_env)

    @property
    def run(self):return S.RUN_OBJECTS.decode(envelope.open_envelope(self.run_env)['body'])

    def blob(self,cid):
        raw = self.blobs.get(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST,'incomplete causal export')
        return raw

    def row(self,domain,partition,key,schema):
        raw = self.rows.get((domain,partition,key))
        require(type(raw) is bytes, D.REFUSED_RECEIPT,'causal source row absent')
        schema.decode(raw)
        return raw

    def owner_state(self, *, expected_fold_q=None):
        """Original full E frame/page and independent two-copy receipt checks."""
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.cpu_handoff import state_from_head
        run = self.run
        matches = [(p,raw) for (d,p,k),raw in self.rows.items() if (d,k) == ('ownership','head/0')]
        require(len(matches) == 1, D.REFUSED_RECEIPT)
        partition,head_raw = matches[0]
        head = E.HEAD.decode(head_raw)
        state = state_from_head(run,head_raw,self.blob)
        control_head = S.CONTROL_HEAD.decode(envelope.open_envelope(self.head_env)['body'])
        receipt_raw = verify_fold_replicas(run, control_head, self.control_pubkey, self.rows, self.blob,
            partition, head, expected_fold_q=expected_fold_q)
        return state,head_raw,receipt_raw


def verify_fold_replicas(run, control_head, control_pubkey, rows, fetch, partition, head, *, expected_fold_q):
    """Verify the fold's original frames, receipts and signer authorizations at one signed cut."""
    from mesh.control.projection import SOURCE_COPY
    from mesh.runtime.backbone.dyn_handlers import publication as E

    if expected_fold_q is None:
        receipt_raw = fetch(head['durability_receipts'])
    else:
        # E may publish the receipt set inline in the signed snapshot.
        key = S.rest('receipt', 'fold', expected_fold_q)
        receipt_raw = rows.get(('ownership', partition, key))
        require(type(receipt_raw) is bytes and ids.cid(receipt_raw) == head['durability_receipts'],
            D.REFUSED_RECEIPT, 'committed fold lacks its original imported replica receipts')
    receipt = E.RECEIPT_SET.decode(receipt_raw)
    require(expected_fold_q is None or receipt.get('q') == expected_fold_q, D.REFUSED_RECEIPT)
    relay_set = S.RELAY_SET.decode(envelope.verify('relay-set', fetch(control_head['relay_set_cid']),
        control_pubkey).body_bytes)
    relays = {row['peer_id']: row for row in relay_set['entries']}

    def replica(peer):
        require(peer in relays, D.NOT_IN_RELAY_SET)
        record = rows.get(('ownership', partition, S.rest('relay-copy', peer)))
        require(type(record) is bytes, D.REFUSED_RECEIPT, 'fold replica authorization absent')
        copy = SOURCE_COPY.decode(record)
        require(copy['copy_kind'] == 'relay' and copy['source_domain'] == 'relays'
            and copy['source_lineage'] == run['lineage_id']
            and copy['decision_digest'] == E.source_copy_digest(copy), D.REFUSED_RECEIPT)
        raw = fetch(copy['payload_cid'])
        require(ids.sha256(raw) == copy['payload_digest'], D.REFUSED_DIGEST)
        row = S.RELAY_RECORD.decode(raw)
        require(row == relays[peer] and row['status'] == 'active', D.REFUSED_RECEIPT)
        return row

    E.validate_fold_receipts(receipt_raw, binding=S.binding_of(run), partition=partition, q=receipt['q'],
        heads=[head], frames=[fetch(cid) for cid in head['frame_cids']], replica=replica)
    return receipt_raw


class SignedCutOracle:
    """Own root/run/clock, original verifier and monotone floor across exports.

    `served_by` must come from the caller's actual observed transport; it is
    deliberately absent from the untrusted artifact. Exports cannot select a
    root, observation clock, CRL baseline, reduced-diversity mode or new floor.
    Historical/offline acceptance is intentionally not inferred by backdating
    the original receiver's freshness checks to an exported head timestamp.
    """
    def __init__(self,*,root_pubkey,cluster_genesis_env,control_service_cert_env,run_object_env):
        self.anchors = TrustAnchors.from_envelopes(root_pubkey,cluster_genesis_env,control_service_cert_env,
            now_ms=time.time_ns()//1_000_000)
        self.run_env = run_object_env
        self.run = S.RUN_OBJECTS.decode(envelope.verify('run-object',run_object_env,self.anchors.control_pubkey).body_bytes)
        require(S.binding_of(self.run) == self.anchors.binding and self.run['v'] == 2
            and self.run['execution_profile'] in ('cpu','sim'), D.REFUSED_POLICY)
        self.acceptor = None
        self.baseline = None
        self._previous_blobs = {}

    def verify(self,raw,*,served_by):
        head_env,blobs = unpack(raw)
        head = S.CONTROL_HEAD.decode(envelope.verify('control-head',head_env,self.anchors.control_pubkey).body_bytes)
        require(S.binding_of(head) == self.anchors.binding and head['run_object_cid'] == ids.cid(self.run_env), D.WRONG_RUN)
        require(blobs.get(head['run_object_cid']) == self.run_env, D.REFUSED_DIGEST)
        def current(cid):
            value = blobs.get(cid)
            require(type(value) is bytes and ids.cid(value) == cid, D.REFUSED_RECEIPT,'incomplete current export')
            return value
        for field in (*S.SNAPSHOT_FIELDS,'head_bundle_cid'):current(head[field])
        bundle = S.HEAD_BUNDLE.decode(current(head['head_bundle_cid']))
        for field in ('snapshot_cid','source_vector_cid','dependency_vector_cid'):current(bundle[field])
        # The original successor validator also reads the PREVIOUS accepted
        # bundle/source vectors. Retain that one independently verified cut;
        # current dependencies must still be physically present in this export.
        def fetch(cid):return blobs.get(cid,self._previous_blobs.get(cid))
        now_ms = time.time_ns()//1_000_000
        crl = blobs.get(head['crl_cid'])
        require(crl is not None, D.REFUSED_RECEIPT)
        floor = None if self.acceptor is None else self.acceptor.floor
        below = (floor is not None and head['lineage_id'] == floor.lineage_id and head['seq'] <= floor.seq
            and ids.cid(head_env) != floor.head_cid)
        # Match HeadKeeper: an old/equivocating head is offered under today's
        # accepted CRL. A stale embedded CRL must not hide signed equivocation
        # evidence or replace the receiver's original floor classification.
        trust_crl,trust_time = self.baseline if below else (crl,head['time_unix_ms'])
        trust = ParticipantTrust(crl_trust(self.anchors,None if below else self.baseline,trust_crl,trust_time,
            clock=lambda:time.time_ns()//1_000_000,max_skew_ms=self.run['timing']['max_skew']),self.anchors,fetch)
        if self.acceptor is None:
            self.acceptor = H.HeadAcceptor(trust,run_genesis_id=self.run['run_genesis_id'],
                t_stale_ms=self.run['timing']['T_stale'],max_skew_ms=self.run['timing']['max_skew'],
                supported_run_versions=(2,),root_pubkey=self.anchors.root_pubkey)
        else:self.acceptor.trust = trust
        # Availability of every declared dependency is mandatory even if a
        # narrower production reader did not need its particular full bytes.
        dependencies = cbor.decode(blobs[bundle['dependency_vector_cid']])
        S.dependency_vector_bytes(dependencies)
        H.validate_dependency_availability(dependencies,blobs.get)
        accepted = self.acceptor.offer(head_env,fetch=fetch,served_by=set(served_by),receipt_ms=now_ms)
        combined = cbor.decode(blobs[bundle['snapshot_cid']])
        rows = {(r['domain'],r['partition'],r['k']):r['row'] for r in combined}
        # E receipt sets can be original inline snapshot rows. Resolve those
        # exact signed-cut bytes by CID; no receipt or source is manufactured.
        for row in rows.values():blobs.setdefault(ids.cid(row),row)
        # CPU tile payloads are likewise carried inside the original bounded
        # manifest-bound dependency. Reuse its owning validator/bytes rather
        # than asking replay to invent corpus inputs or fetch outside the cut.
        if 'cpu_execution' in self.run:
            from mesh.data.cpu_corpus import payloads
            for cid,value in payloads(self.run,dependencies,current,self.anchors.control_pubkey).items():
                require(cid not in blobs or blobs[cid] == value,D.REFUSED_DIGEST)
                blobs[cid] = value
        self.baseline = (crl,head['time_unix_ms'])
        self._previous_blobs = blobs
        result = object.__new__(CheckedCut)
        for name,value in dict(head_env=accepted.head_env,run_env=self.run_env,anchors=self.anchors,
                blobs=MappingProxyType(blobs),rows=MappingProxyType(rows),control_pubkey=self.anchors.control_pubkey,
                trust_store=trust.store).items():
            object.__setattr__(result,name,value)
        return result

    def verify_attested(self,raw,*,deadline=None):
        """Use original signed native transcripts, without caller-supplied peers."""
        from mesh.runtime.native_cut_oracle import verify
        from mesh.runtime.accepted_cut_export import unpacking_scope
        # All original native transcripts share this one immutable signed
        # cut. Reuse only bounded pure byte work within this observation;
        # every signature, source, live lease/fence, floor, freshness and
        # caller deadline check still runs in the original verifier.
        with cbor.decoding_scope(), unpacking_scope():
            return verify(self,raw,deadline=deadline)

    def committed_cut(self,checked,*,participant_id,incarnation,deadline):
        """Repeat the owning live source reader under the caller's budget.

        The externally rooted export supplies original bytes, never a source
        adapter's verdict. Construction rechecks the actual accepted floor,
        full policy/closure/source cover, participant term, fences and clock.
        """
        from mesh.runtime.committed_reads import CommittedReadCut,ReadBudget
        from mesh.runtime.native_cut_oracle import _EvidenceKeeper, _AttestedKeeper
        require(type(checked) is CheckedCut and self.acceptor is not None
            and self.acceptor.adopted is not None
            and checked.run_env == self.run_env
            and checked.head_env == self.acceptor.adopted.head_env,D.HEAD_BELOW_FLOOR)
        keeper = (_AttestedKeeper(self, checked, participant_id, incarnation)
            if checked.native_reads else _EvidenceKeeper(self, checked))
        return CommittedReadCut(keeper,binding=self.anchors.binding,
            participant_id=participant_id,incarnation=incarnation,
            budget=ReadBudget(deadline),fetch=checked.blob)
