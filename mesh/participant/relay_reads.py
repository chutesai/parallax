"""Request-bound current relay read over existing DynRead.Get and v2 sources.

The serving relay signs only after the original live quorum eligibility reader
matches the exact accepted auth/session/role/source rows. A participant verifies
that statement AND the independent signed head/source proof. No trainer etcd,
cached membership boolean, unsigned status or read dataclass grants an effect.
"""
import time
import logging
import os
import threading
from dataclasses import replace
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor,as_completed

from mesh.control import schema as S,heads as H
from mesh.runtime.committed_reads import CommittedReadCut,ReadBudget,require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError,DynStatus as D


def attest_relay_read(runtime,request,auth,result,*,deadline,cancel=None):
    budget = ReadBudget(deadline,cancel)
    budget.check()
    require(request['v'] == 2 and request['kind'] == 'relay-eligibility'
        and 'relay_read' not in result,D.REFUSED_BINDING)
    require(auth['payload_digest'] == ids.sha256(S.READ_REQUEST_V2.encode(request))
        and auth['method'] == 'Get' and (auth['participant_id'],auth['incarnation']) ==
            (request['participant_id'],request['incarnation']),D.REFUSED_BINDING)
    target = runtime.verify_relay_read(request['selector']['peer_id'],head_cid=request['head_cid'],
        deadline=deadline,cancel=cancel)
    serving = runtime.verify_relay_read(runtime.node.peer_id,head_cid=request['head_cid'],deadline=deadline,cancel=cancel)
    require(target.source_revision == result['proof']['revision'] and serving.head_cid == target.head_cid,
        D.REFUSED_RECEIPT)
    body = dict(v=2,**S.binding_of(request),head_cid=request['head_cid'],
        request_cid=ids.cid(S.READ_REQUEST_V2.encode(request)),request_auth_digest=ids.sha256(cbor.encode(auth)),
        result_digest=ids.sha256(S.READ_RESULT_V2.encode(result)),serving_peer=serving.peer_id,
        role_cert_cid=serving.role_cert_cid,peer_id=target.peer_id,term=target.term,
        lease_id=str(target.lease_id),source_revision=target.source_revision,observed_unix_ms=runtime.clock())
    S.RELAY_READ_ATTESTATION.validate(body)
    budget.check()
    require(runtime.current_head().head_cid == request['head_cid'],D.HEAD_BELOW_FLOOR)
    signed = envelope.sign('relay-read-attestation',body,runtime.node.seed)
    budget.check()
    return signed


def verify_relay_read(cut,request,auth,result,*,serving_peer,now_ms):
    from mesh.control.relay_sessions import RELAY_AUTH,RELAY_SESSION
    from mesh.runtime.backbone.dyn_relay.projection import EligibleRelay
    cut._check_current()
    require(request['v'] == 2 and request['kind'] == 'relay-eligibility' and 'relay_read' in result,
        D.REFUSED_RECEIPT)
    raw = H.verify_read_result(result,request=request,acceptor=cut.keeper.acceptor,fetch=cut.blob)
    base = {k:v for k,v in result.items() if k != 'relay_read'}
    peer = request['selector']['peer_id']
    relays = S.RELAY_SET.decode(envelope.verify('relay-set',cut.blob(cut._head['relay_set_cid']),
        lambda kid:cut.keeper.trust.control_service_key(cut.binding['lineage_id'],kid)).body_bytes)
    records = {r['peer_id']:r for r in relays['entries']}
    require(peer in records and serving_peer in records,D.NOT_IN_RELAY_SET)
    serving = records[serving_peer]
    pubkey = ids.pubkey_from_peer_id(serving_peer)
    cut.keeper.trust.verify_role(cut.blob(serving['role_cert_cid']),node_pubkey=pubkey,
        handshake_peer_id=serving_peer,role='relay')
    att = S.RELAY_READ_ATTESTATION.decode(envelope.verify('relay-read-attestation',result['relay_read'],pubkey).body_bytes)
    require(S.binding_of(att) == cut.binding and att['head_cid'] == request['head_cid'] == cut.head_cid
        and att['request_cid'] == ids.cid(S.READ_REQUEST_V2.encode(request))
        and att['request_auth_digest'] == ids.sha256(cbor.encode(auth))
        and att['result_digest'] == ids.sha256(S.READ_RESULT_V2.encode(base))
        and (att['serving_peer'],att['role_cert_cid'],att['peer_id'],att['term'],att['source_revision']) ==
            (serving_peer,serving['role_cert_cid'],peer,records[peer]['term'],result['proof']['revision']),D.REFUSED_BINDING)
    timing = cut._run['timing']
    require(-timing['max_skew'] <= now_ms-att['observed_unix_ms'] <=
        cut._run['limits']['rpc_query_deadline_ms']+timing['max_skew'],D.HEAD_STALE)
    source = S.RELAY_ELIGIBILITY_SOURCE.decode(raw)
    require(source['binding'] == cut.binding and source['peer_id'] == peer and source['status'] == 'live'
        and source['fence'] == bytes(32) and source['term'] == att['term']
        and source['role_cert_cid'] == records[peer]['role_cert_cid'] and source['lease_id'] == att['lease_id']
        and ids.peer_id(source['pubkey']) == peer and source['source_revision'] <= att['source_revision'],D.REFUSED_AUTH)
    for current in {peer,serving_peer}:
        auth_row = cut.record('relays',S.rest('relay-auth',current),RELAY_AUTH).value
        session = cut.record('relays',S.rest('relay-sess',current),RELAY_SESSION).value
        require(records[current]['status'] == 'active' and
            ('relays','0','fence/relay/'+current.hex()) not in cut._rows
            and auth_row['peer_id'] == session['peer_id'] == current
            and ids.peer_id(auth_row['pubkey']) == current
            and auth_row['term'] == session['term'] == records[current]['term']
            and auth_row['lease_id'] == session['lease_id'] and int(auth_row['lease_id']) > 0,D.REFUSED_AUTH)
        if current == peer:
            require(auth_row['pubkey'] == source['pubkey'] and auth_row['lease_id'] == att['lease_id'],D.REFUSED_AUTH)
    cut._participant_fences()
    cut._check_current()
    return EligibleRelay(peer,source['pubkey'],att['term'],int(att['lease_id']),att['source_revision'],
        cut.head_cid,records[peer]['role_cert_cid'])


class ExactRelayFloorMismatch(DynError):
    """Identify the physical recipient of a refused exact read for local scheduling."""

    def __init__(self, peer_id):
        super().__init__(D.HEAD_BELOW_FLOOR, 'exact relay read disagrees with the accepted floor')
        self.peer_id = peer_id


class ParticipantRelayReads:
    def __init__(self,reads,pool,signer,*,request_refresh=None):
        self.reads,self.pool,self.signer = reads,pool,signer
        require(request_refresh is None or callable(request_refresh),D.REFUSED_BINDING)
        self.request_refresh = request_refresh
        self._evidence_lock = threading.Lock()
        self._evidence = OrderedDict()
        self._last_exact_refusal = None

    def evidence(self,head_cid):
        """Original successful CPU read bytes only; never an eligibility cache."""
        with self._evidence_lock:
            return tuple(raw for (head,_),raw in self._evidence.items() if head == head_cid)

    def verify_many(self,peers,*,head_cid,deadline,cancel=None):
        """All original request-bound proofs under ONE original read budget."""
        peers = tuple(peers)
        require(bool(peers) and len(set(peers)) == len(peers),D.REFUSED_BINDING)
        ReadBudget(deadline,cancel).check()
        cut = self.reads.cut(deadline=deadline,cancel=cancel)
        return self._verify_many(cut,peers,head_cid=head_cid,deadline=deadline,cancel=cancel)

    def verify_many_at_cut(self,cut,peers,*,head_cid,deadline,cancel=None):
        """The set consumer has already validated this exact original cut."""
        self._check_cut(cut,deadline,cancel)
        return self._verify_many(cut,peers,head_cid=head_cid,deadline=deadline,cancel=cancel)

    def verify_exact_many_at_cut(self,cut,peers,*,head_cid,deadline,cancel=None):
        """Require each physical recipient's own current signed read proof."""
        self._check_cut(cut,deadline,cancel)
        return self._verify_many(cut,peers,head_cid=head_cid,deadline=deadline,
            cancel=cancel,exact_only=True)

    def _verify_many(self,cut,peers,*,head_cid,deadline,cancel=None,exact_only=False):
        peers = tuple(peers)
        require(bool(peers) and len(set(peers)) == len(peers),D.REFUSED_BINDING)
        ReadBudget(deadline,cancel).check()
        # The batch consumes one accepted source cut, just as relay_set does.
        # Rebuilding that same complete closure in every worker competes with
        # adoption and can exhaust the original budget before native IO. Each
        # original signed response and live floor is still verified separately.
        require(cut.head_cid == head_cid,D.HEAD_BELOW_FLOOR)
        stopped = threading.Event()
        class Cancel:
            def is_set(self):return stopped.is_set() or bool(cancel and cancel.is_set())
        combined = Cancel()
        def read(peer):
            try:
                return self._verify_read(peer,head_cid=head_cid,deadline=deadline,
                    cancel=combined,cut=cut,direct=True,exact_only=exact_only)
            except DynError as exc:
                if exact_only and exc.status == D.HEAD_BELOW_FLOOR:
                    self._last_exact_refusal = (head_cid, peer)
                    raise ExactRelayFloorMismatch(peer) from exc
                raise

        result = {}
        try:
            # A previous refusal only orders NEW Gets. A still-displaced
            # replica can refuse before spending two other relay signatures.
            # Once it recovers, every requested peer must answer this call.
            hint = self._last_exact_refusal if exact_only else None
            if hint is not None and hint[0] == head_cid and hint[1] in peers:
                result[hint[1]] = read(hint[1])
                if self._last_exact_refusal == hint:
                    self._last_exact_refusal = None
            remaining = [peer for peer in peers if peer not in result]
            if remaining:
                with ThreadPoolExecutor(max_workers=min(3,len(remaining)),thread_name_prefix='current-relay-read') as pool:
                    jobs = {pool.submit(read, peer):peer for peer in remaining}
                    try:
                        for job in as_completed(jobs):
                            result[jobs[job]] = job.result()
                    except BaseException:
                        stopped.set()
                        raise
            ReadBudget(deadline,cancel).check()
            return result
        finally:stopped.set()

    def verify_read(self,peer,*,head_cid,deadline,cancel=None):
        return self._verify_read(peer,head_cid=head_cid,deadline=deadline,cancel=cancel)

    def verify_at_cut(self,cut,peer,*,head_cid,deadline,cancel=None):
        """Use the caller's fully validated original source, with no new cut.

        This is one request's immutable input, not a reusable authorization
        cache. The native response, current source lease/fences, signatures,
        accepted floor and original budget are still checked by _verify_read.
        """
        self._check_cut(cut,deadline,cancel)
        return self._verify_read(peer,head_cid=head_cid,deadline=deadline,cancel=cancel,cut=cut,direct=True)

    def _check_cut(self,cut,deadline,cancel):
        require(type(cut) is CommittedReadCut and cut.keeper is self.reads.keeper
            and cut.binding == self.reads.binding
            and (cut.participant_id,cut.incarnation) ==
                (self.reads.participant_id,self.reads.incarnation),D.REFUSED_AUTH)
        require(deadline <= cut.budget.deadline and cancel is cut.budget.cancel,
            D.REFUSED_BINDING,'relay read changed the original cut budget/cancellation')
        cut._check_current()

    def _verify_read(self,peer,*,head_cid,deadline,cancel=None,cut=None,direct=False,exact_only=False):
        with cbor.decoding_scope():
            return self._verify_read_request(peer,head_cid=head_cid,deadline=deadline,cancel=cancel,
                cut=cut,direct=direct,exact_only=exact_only)

    def _verify_read_request(self,peer,*,head_cid,deadline,cancel=None,cut=None,direct=False,exact_only=False):
        budget = ReadBudget(deadline,cancel)
        budget.check()
        if cut is None:cut = self.reads.cut(deadline=deadline,cancel=cancel)
        cut._check_current()
        require(cut.head_cid == head_cid,D.HEAD_BELOW_FLOOR)
        request = cut.request('relay-eligibility',dict(peer_id=peer),version=2)
        raw = S.READ_REQUEST_V2.encode(request)
        signed = self.signer.sign('Get',raw)
        auth = envelope.open_envelope(signed)['_body']
        nudged = False
        def stale(status):
            nonlocal nudged
            if not nudged and self.request_refresh is not None and status in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE):
                nudged = True
                self.request_refresh()
        try:
            def invoke(client,timeout,cn):
                from mesh.participant.rpc import TransportFailure
                class IoCancel:
                    def is_set(self):
                        if cn is not None and cn.is_set():return True
                        # A different irreversible local floor makes this
                        # pinned read unusable. This lock-free identity is
                        # ONLY a conservative IO cancellation signal, never
                        # source/lease/role evidence. The original locked cut
                        # check below still classifies the actual refusal.
                        floor=getattr(cut.keeper.acceptor,'floor',None)
                        return floor is not None and floor.head_cid != cut.head_cid
                budget.check()
                cut._check_current()
                try:
                    reply = client.read(signed,raw,timeout_s=min(timeout,deadline-time.monotonic()),cancel=IoCancel())
                except TransportFailure:
                    # Surface an obsolete original cut immediately, without
                    # charging another endpoint for a locally cancelled read.
                    # Other transport failures keep the normal pool fallback.
                    cut._check_current()
                    raise
                if os.environ.get('MESH_DYN_TRACE')=='1':
                    logging.getLogger(__name__).warning('native.read sequence=%s head_seq=%s target=%s status=%s',
                        auth['sequence'],cut._head['seq'],peer.hex(),reply.status.name)
                stale(reply.status)
                return reply
            started = time.monotonic()
            exact = getattr(self.pool, 'call_peer', None)
            require(not exact_only or callable(exact),D.RETRY_UNAVAILABLE,
                'physical recipient read unavailable')
            routed = None
            tried_peer = None
            if direct and callable(exact):
                # One independently authenticated replica per batch worker.
                # Sending every proof through one primary serializes them
                # behind its adoption lock. Exact selection still uses the
                # original RelaySet, busy windows and pool observations.
                from mesh.participant.session import RETRYABLE
                tried_peer = peer
                try:
                    # Ordinary eligibility can reserve time for its existing
                    # standby path. Physical readiness has no standby: all
                    # recipients must independently answer inside this SAME
                    # original query budget, with no substituted signer.
                    count = len(cut._relay_candidates()['entries'])
                    budget.check()
                    remaining = deadline-time.monotonic()
                    routed = exact(peer, invoke, budget_s=remaining,
                        attempt_s=min(self.reads.timeout_s,remaining if exact_only else remaining/max(1,count)),cancel=cancel)
                    if not exact_only and routed[1].status in (*RETRYABLE,D.HEAD_BELOW_FLOOR,D.HEAD_STALE):
                        routed = None
                except DynError as exc:
                    if exact_only or exc.status not in (*RETRYABLE,D.HEAD_BELOW_FLOOR,D.HEAD_STALE):
                        raise
            require(not exact_only or routed is not None,D.RETRY_UNAVAILABLE)
            if routed is None:
                budget.check()
                # Same request/auth bytes and ORIGINAL remaining budget.
                # A bad signature/authority/proof never takes this fallback.
                # The exact peer may also be the primary: do not spend that
                # remaining budget repeating the same refused pinned read.
                routed = self.pool.call(invoke,budget_s=deadline-time.monotonic(),
                    attempt_s=min(self.reads.timeout_s,deadline-time.monotonic()),cancel=cancel,tick=False,
                    retry_head_mismatch=True,**(dict(exclude_peers=(tried_peer,)) if tried_peer is not None else {}))
            serving,reply = routed
            require(not exact_only or serving == peer,D.REFUSED_BINDING,
                'readiness proof came from a different physical recipient')
            logging.getLogger(__name__).info('current relay read response status=%s elapsed=%.3f',
                reply.status.name,time.monotonic()-started)
            budget.check()
            require(reply.ok,reply.status)
            verified = verify_relay_read(cut,request,auth,S.READ_RESULT_V2.decode(reply.body),
                serving_peer=serving,now_ms=time.time_ns()//1_000_000)
            native_evidence = False
            if cut._run.get('native_departure', {}).get('v') == 2:
                from mesh.control.native_departure_policy import BOUNDED_POLICY, validate
                native_evidence = validate(cut._run) == BOUNDED_POLICY
            if cut._run.get('cpu_lifecycle',{}).get('v') == 2 or native_evidence:
                evidence = cbor.encode(dict(request=raw,auth=signed,result=reply.body,serving_peer=serving))
                budget.check();cut._check_current()
                with self._evidence_lock:
                    key=(cut.head_cid,serving)
                    self._evidence[key]=evidence;self._evidence.move_to_end(key)
                    while len(self._evidence)>64:self._evidence.popitem(last=False)
                verified = replace(verified, native_transcript=evidence)
                budget.check();cut._check_current()
            return verified
        except DynError as exc:
            stale(exc.status)
            raise
        finally:
            self.signer.forget_reply('Get',auth['sequence'])
