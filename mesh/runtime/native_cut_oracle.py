"""Authenticate original native serving provenance and repeat the full reader.

The relay identities entering HeadAcceptor come from certified signatures over
the exact request/response/head. Exported peer labels and local cache entries
never grant eligibility. Original source, lease, fence, freshness, policy and
request authentication validators run again using the oracle's own clock.
"""
import threading
import time

from mesh.control import schema as S
from mesh.identity.signing import RpcAuthenticator,KeyEntry
from mesh.participant.relay_reads import verify_relay_read
from mesh.participant.session import HeadKeeper,ParticipantTrust,crl_trust
from mesh.runtime.accepted_cut_export import unpack_with_reads
from mesh.runtime.backbone.dyn_relay.runtime import PolicySnapshot
from mesh.runtime.committed_reads import CommittedReadCut,ReadBudget,require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


class _EvidenceKeeper:
    # Use the owning keeper's full current-floor/disqualification/clock check.
    current=HeadKeeper.current

    def __init__(self,oracle,checked):
        self._lock=threading.RLock()
        self.acceptor=oracle.acceptor
        self.accepted=oracle.acceptor.adopted
        self.trust=checked.trust_store
        self.clock=lambda:time.time_ns()//1_000_000
        self.t_stale_ms=oracle.run['timing']['T_stale']
        self.max_skew_ms=oracle.run['timing']['max_skew']


class _CutKeys:
    def __init__(self,cut):self.cut=cut

    def lookup(self,pid,inc):
        member=self.cut.current_participant(pid).value
        session=self.cut.session(pid,inc).value
        self.cut._participant_fences()
        require((pid,inc)==(self.cut.participant_id,self.cut.incarnation)
            and member['incarnation']==inc and member['status']=='live'
            and not member.get('pending_revoke_id') and int(session['lease_id'])>0,D.REFUSED_AUTH)
        return KeyEntry(member['node_pubkey'],live=True,fenced=False)


def _authenticated_read(cut, item, request, result):
    require((request['participant_id'], request['incarnation']) == (cut.participant_id, cut.incarnation),
        D.WRONG_INCARNATION)
    policy=PolicySnapshot(cut.policy().value,cut.binding,committed_token_clock=cut.clock_source()['served'])
    hint=envelope.open_envelope(item['auth'])['_body']
    auth=RpcAuthenticator(_CutKeys(cut),binding=cut.binding,policy=policy.negotiation()).authenticate(
        item['auth'],service='DynRead',method='Get',payload_preimage=item['request'],
        pb_protocol_version=hint.get('protocol_version'),join_node_pubkey=None)
    require((auth.participant_id,auth.incarnation)==(request['participant_id'],request['incarnation']),D.WRONG_INCARNATION)
    return verify_relay_read(cut,request,hint,result,
        serving_peer=item['serving_peer'],now_ms=time.time_ns()//1_000_000)


class _AttestedKeeper(_EvidenceKeeper):
    """Replay original signed reads under today's cut, subject, clock and caller budget."""

    def __init__(self, oracle, checked, participant_id, incarnation):
        super().__init__(oracle, checked)
        self.checked = checked
        self.participant_id, self.incarnation = participant_id, incarnation
        self.binding = oracle.anchors.binding

    def verify_relay_read(self, peer, **context):
        return self.verify_relay_reads((peer,), **context)[peer]

    def verify_relay_reads(self, peers, *, head_cid, deadline, cancel=None):
        cut = CommittedReadCut(self, binding=self.binding, participant_id=self.participant_id,
            incarnation=self.incarnation, budget=ReadBudget(deadline, cancel), fetch=self.checked.blob)
        return self.verify_relay_reads_at_cut(cut, peers, head_cid=head_cid, deadline=deadline, cancel=cancel)

    def verify_relay_read_at_cut(self, cut, peer, **context):
        return self.verify_relay_reads_at_cut(cut, (peer,), **context)[peer]

    def verify_relay_reads_at_cut(self, cut, peers, *, head_cid, deadline, cancel=None):
        return self._read(cut, peers, head_cid, deadline, cancel, exact=False)

    def verify_exact_relay_reads_at_cut(self, cut, peers, *, head_cid, deadline, cancel=None):
        return self._read(cut, peers, head_cid, deadline, cancel, exact=True)

    def _read(self, cut, peers, head_cid, deadline, cancel, *, exact):
        budget = ReadBudget(min(cut.budget.deadline, deadline), cancel)
        budget.check()
        require(cut.keeper is self and cut.head_cid == head_cid == self.checked.head_cid,
            D.HEAD_BELOW_FLOOR)
        require((cut.participant_id, cut.incarnation) == (self.participant_id, self.incarnation),
            D.WRONG_INCARNATION)
        proofs = {}
        for encoded in self.checked.native_reads:
            item = cbor.decode(encoded)
            request = S.READ_REQUEST_V2.decode(item['request'])
            peer = request['selector']['peer_id']
            if (peer not in peers or (exact and item['serving_peer'] != peer)
                    or (request['participant_id'], request['incarnation']) !=
                        (self.participant_id, self.incarnation)):
                continue
            budget.check()
            result = S.READ_RESULT_V2.decode(item['result'])
            proofs[peer] = _authenticated_read(cut, item, request, result)
        require(set(proofs) == set(peers), D.REFUSED_RECEIPT, 'original relay read missing for requested replica')
        cut._check_current()
        budget.check()
        return proofs


def verify(oracle,raw,*,deadline=None):
    if deadline is not None:
        require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
    head_env,blobs,reads=unpack_with_reads(raw)
    require(reads,D.REFUSED_RECEIPT,'original native relay reads absent')
    head=S.CONTROL_HEAD.decode(envelope.verify('control-head',head_env,oracle.anchors.control_pubkey).body_bytes)
    require(S.binding_of(head)==oracle.anchors.binding and head['run_object_cid']==ids.cid(oracle.run_env),D.WRONG_RUN)
    def fetch(cid):
        value=blobs.get(cid)
        require(type(value) is bytes and ids.cid(value)==cid,D.REFUSED_DIGEST)
        return value
    trust=ParticipantTrust(crl_trust(oracle.anchors,oracle.baseline,fetch(head['crl_cid']),head['time_unix_ms'],
        clock=lambda:time.time_ns()//1_000_000,max_skew_ms=oracle.run['timing']['max_skew']),oracle.anchors,fetch)
    relays=S.RELAY_SET.decode(envelope.verify('relay-set',fetch(head['relay_set_cid']),oracle.anchors.control_pubkey).body_bytes)
    trust.relay_operators(relays)  # Original root/operator/RoleCert/CRL chain.
    records={row['peer_id']:row for row in relays['entries']}
    transcripts=[]
    serving=set()
    for encoded in reads:
        item=cbor.decode(encoded)
        require(type(item) is dict and set(item)=={'request','auth','result','serving_peer'}
            and all(type(item[k]) is bytes and 0<len(item[k])<=cap for k,cap in
                (('request',64<<10),('auth',4096),('result',64<<10))),D.RECORD_REJECTED)
        peer=item['serving_peer']
        require(type(peer) is bytes and peer in records and records[peer]['status']=='active',D.NOT_IN_RELAY_SET)
        request=S.READ_REQUEST_V2.decode(item['request'])
        result=S.READ_RESULT_V2.decode(item['result'])
        require(request['kind']=='relay-eligibility' and 'relay_read' in result,D.REFUSED_RECEIPT)
        att=S.RELAY_READ_ATTESTATION.decode(envelope.verify('relay-read-attestation',result['relay_read'],
            ids.pubkey_from_peer_id(peer)).body_bytes)
        auth=envelope.open_envelope(item['auth'])['_body']
        base={k:v for k,v in result.items() if k!='relay_read'}
        require(S.binding_of(att)==oracle.anchors.binding
            and att['head_cid']==request['head_cid']==ids.cid(head_env)
            and att['request_cid']==ids.cid(item['request'])
            and att['request_auth_digest']==ids.sha256(cbor.encode(auth))
            and att['result_digest']==ids.sha256(S.READ_RESULT_V2.encode(base))
            and (att['serving_peer'],att['role_cert_cid'])==(peer,records[peer]['role_cert_cid']),D.REFUSED_BINDING)
        require(peer not in serving,D.REFUSED_DUPLICATE)
        serving.add(peer);transcripts.append((item,request,result))
    checked=oracle.verify(raw,served_by=serving)
    keeper=_EvidenceKeeper(oracle,checked)
    # New independent read-only verification budget; no mutation/retry or
    # historical clock enters it. Every original producer budget is unchanged.
    end=time.monotonic()+oracle.run['limits']['rpc_query_deadline_ms']/1000
    budget=ReadBudget(end if deadline is None else min(end,deadline))
    for item,request,result in transcripts:
        cut=CommittedReadCut(keeper,binding=oracle.anchors.binding,participant_id=request['participant_id'],
            incarnation=request['incarnation'],budget=budget,fetch=checked.blob)
        _authenticated_read(cut,item,request,result)
    source_digest=ids.sha256(raw)
    budget.check()
    # This immutable fact comes only from the ORIGINAL request signatures,
    # live-key/source validation and physical relay attestations above.
    # Plain signed-cut exports cannot set it through a serialized label.
    object.__setattr__(checked,'native_subjects',tuple(sorted({
        (request['participant_id'],request['incarnation']) for _,request,_ in transcripts})))
    object.__setattr__(checked,'native_source_digest',source_digest)
    object.__setattr__(checked,'native_reads',tuple(reads))
    return checked
