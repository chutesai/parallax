"""K's grant/READY adapters through L1/Y's relay selection and failover."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from contextlib import contextmanager
from types import SimpleNamespace

import grpc

from mesh.data.trainer import GrpcGrantTransport
from mesh.participant.rpc import RpcReply, TransportFailure, reply_from_pb
from mesh.runtime.backbone import dyn_pb2 as pb, dyn_pb2_grpc as rpc
from mesh.wire import cbor
from mesh.wire.status import SUCCESS, DynError, DynStatus as D, parse_status


class GrantChannelWaitExpired(DynError):
    """The local attempt ended before a grant could be submitted to gRPC."""


class PooledJoinRpc:
    def __init__(self, pool, *, timeout_s):
        self.pool, self.timeout = pool, timeout_s
        self._channels = {}
        self._lock = threading.Lock()
        self._scope = threading.local()
        self.complete_fanout=False
        self.faa_submit_fanout=False
        self.departure_fanout=False

    def _complete_dispatch(self,invoke,*,deadline,cancel):
        """One original effect identity, racing at most three current Y choices.

        The elected service resolves duplicate signed requests at its original q/CAS. A
        positive original result settles that ONE operation; a refusal or
        absence cannot resolve any unknown send. Join cancelled transports
        before returning or releasing the caller's original auth identity.
        """
        peers=tuple(self.pool.selected_peers())
        if not 0<len(peers)<=3 or len(set(peers))!=len(peers):
            raise DynError(D.RETRY_UNAVAILABLE,'bounded current grant recipients unavailable')
        stop=threading.Event()
        cancellation=SimpleNamespace(is_set=lambda:stop.is_set() or bool(cancel and cancel.is_set()))
        def send(peer):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise DynError(D.UNKNOWN_COMMIT,'original completion window ended')
            return self.pool.call_peer(peer,invoke,budget_s=remaining,
                attempt_s=min(self.timeout,remaining),cancel=cancellation)
        failures=[];replies=[]
        with ThreadPoolExecutor(max_workers=len(peers),thread_name_prefix='grant-complete') as workers:
            pending={workers.submit(send,peer) for peer in peers}
            try:
                while pending:
                    remaining=deadline-time.monotonic()
                    if remaining<=0 or (cancel and cancel.is_set()):
                        failures.append(DynError(D.UNKNOWN_COMMIT,'original completion outcome unresolved'))
                        break
                    ready,pending=wait(pending,timeout=min(.05,remaining),return_when=FIRST_COMPLETED)
                    for job in ready:
                        try:result=job.result()
                        except Exception as exc:failures.append(exc)
                        else:
                            if result[1].ok:return result
                            replies.append(result)
            finally:stop.set()
        if any(not isinstance(exc,DynError) or exc.status==D.UNKNOWN_COMMIT for exc in failures):
            raise DynError(D.UNKNOWN_COMMIT,'original completion outcome unresolved')
        if replies:return replies[0]
        if failures:raise failures[0]
        raise DynError(D.RETRY_UNAVAILABLE,'current grant recipients refused')

    @contextmanager
    def scope(self, *, deadline=None, cancel=None, peer_id=None):
        old = getattr(self._scope, 'value', (None, None))
        old_peer = getattr(self._scope, 'peer_id', None)
        self._scope.value = deadline, cancel
        self._scope.peer_id = peer_id
        try:
            yield
        finally:
            self._scope.value = old
            self._scope.peer_id = old_peer

    @contextmanager
    def recording_grant_dispatch(self, before_send, after_reply):
        previous = getattr(self._scope, 'grant_record', None)
        self._scope.grant_record = before_send, after_reply
        try:
            yield
        finally:
            self._scope.grant_record = previous

    def _dispatch(self, invoke, **budget):
        peer = getattr(self._scope, 'peer_id', None)
        return (self.pool.call(invoke, **budget) if peer is None else
                self.pool.call_peer(peer, invoke, **budget))

    @property
    def request_context(self):
        """Original thread-local caller budget; observing it grants no effect."""
        return getattr(self._scope, 'value', (None, None))

    @property
    def last_reply(self):
        """Verified pool recipient of this thread's last returned RPC only."""
        return getattr(self._scope,'last_reply',None)

    def call(self, service, method, auth, raw):
        self._scope.last_reply=None
        deadline, request_cancel = getattr(self._scope, 'value', (None, None))
        if service == 'DynPublication':
            deadline = deadline if deadline is not None else time.monotonic() + 3 * self.timeout
        else:
            deadline = min(deadline, time.monotonic()+3*self.timeout) if deadline is not None else time.monotonic()+3*self.timeout
        if time.monotonic() >= deadline or (request_cancel is not None and request_cancel.is_set()):
            raise DynError(D.REFUSED_DEADLINE, 'join data request expired')
        request = pb.Rpc(signed_rpc_auth=auth, protocol_version=1, body=raw)
        # Capture the caller before relay selection hands a Complete to other threads.
        record = getattr(self._scope, 'grant_record', None) if service == 'DynGrant' else None

        possible_effect = threading.Event() if service == 'DynGrant' else None

        def exchange(send, timeout, cancel):
            future = send(request, timeout=timeout)
            while True:
                if (cancel is not None and cancel.is_set()) or (request_cancel is not None and request_cancel.is_set()):
                    future.cancel()
                    raise TransportFailure('cancelled')
                try:
                    frame = future.result(timeout=0.05)
                    if service == 'DynGrant':
                        # A normalized refusal could otherwise release a signed
                        # mutation whose actual response was contradictory.
                        try:
                            status = parse_status(frame.status)
                        except ValueError:
                            raise DynError(D.UNKNOWN_COMMIT, 'unrecognized grant response') from None
                        if status not in SUCCESS and frame.body:
                            raise DynError(D.UNKNOWN_COMMIT, 'grant refusal carried a reply body')
                        if record is not None:
                            record[1](status)
                    return reply_from_pb(frame)
                except grpc.FutureTimeoutError:
                    continue
                except (grpc.RpcError, grpc.FutureCancelledError):
                    raise TransportFailure('join data RPC transport failure') from None

        def invoke(client, timeout, cancel):
            attempt_end = min(deadline, time.monotonic() + timeout)
            budget = None
            if service == 'DynGrant':
                from mesh.runtime.committed_reads import ReadBudget
                stopped = SimpleNamespace(is_set=lambda: bool(cancel and cancel.is_set())
                    or bool(request_cancel and request_cancel.is_set()))
                budget = ReadBudget(attempt_end, stopped)
            try:
                with self._lock if budget is None else budget.locked(self._lock):
                    channel = self._channels.get(client.endpoint)
                    if channel is None:
                        from mesh.runtime.backbone.tls import make_grpc_channel
                        channel = self._channels[client.endpoint] = make_grpc_channel(client.endpoint)
                stub = getattr(rpc, service+'Stub')(channel)
                send = getattr(stub, method).future
                if budget is not None:
                    # Relay selection and channel construction spent part of this attempt.
                    budget.check()
                    timeout = attempt_end - time.monotonic()
                    if timeout <= 0:
                        raise DynError(D.REFUSED_DEADLINE)
            except DynError as exc:
                if budget is not None and exc.status == D.REFUSED_DEADLINE:
                    raise GrantChannelWaitExpired(exc.status, 'grant channel allocation expired') from exc
                raise
            if record is not None:
                # The claim and any journal contention spend this same attempt.
                timeout = record[0](method, raw, auth, attempt_end, budget.cancel)
            try:
                reply = exchange(send, timeout, cancel)
            except Exception:
                if possible_effect is not None:
                    possible_effect.set()
                raise
            if possible_effect is not None and (reply.ok or reply.status in (D.PENDING, D.UNKNOWN_COMMIT)):
                possible_effect.set()
            return reply

        try:
            operation = service, method
            unpinned = getattr(self._scope, 'peer_id', None) is None
            fanout = (self.complete_fanout and operation == ('DynGrant', 'Complete')
                or self.faa_submit_fanout and unpinned and operation == ('DynFAA', 'Submit'))
            if self.departure_fanout and unpinned and operation == ('DynPublication', 'Ack'):
                # Reservation and retirement belong to the elected members service.
                # Other publication Acks can require a particular physical copy.
                try:
                    body = cbor.decode(raw)
                except cbor.CanonicalError:
                    body = None
                fanout = isinstance(body, dict) and body.get('kind') in ('cpu-handoff-reserve', 'cpu-drain-retire', 'cpu-drain-proof')
            if fanout and callable(getattr(self.pool, 'selected_peers', None)):
                peer,reply=self._complete_dispatch(invoke,deadline=deadline,cancel=request_cancel)
            else:
                rem = max(0, deadline - time.monotonic())
                attempt_cap = max(self.timeout, 180.0) if service == 'DynPublication' else self.timeout
                peer, reply = self._dispatch(invoke, budget_s=rem, attempt_s=min(attempt_cap, rem), cancel=request_cancel)
        except Exception as exc:
            if isinstance(exc, TransportFailure) or (possible_effect is not None and possible_effect.is_set()):
                raise DynError(D.UNKNOWN_COMMIT, 'join data RPC outcome unknown') from exc
            raise
        # Relay selection may have lost an earlier response before reaching
        # this standby. Only success for the same signed operation settles it.
        if (possible_effect is not None and possible_effect.is_set()
                and not reply.ok and reply.status not in (D.PENDING, D.UNKNOWN_COMMIT)):
            raise DynError(D.UNKNOWN_COMMIT, 'another relay may have applied this grant')
        self._scope.last_reply = service, method, raw, peer
        return reply

    def close(self):
        with self._lock:
            for channel in self._channels.values():
                channel.close()
            self._channels.clear()


class GrantProxyChannel:
    """The unary channel interface used by G's stub, over an existing K route."""
    def __init__(self, invoke):
        self.invoke = invoke

    def unary_unary(self, path, **kwargs):
        method = path.rsplit('/', 1)[-1]
        def call(request, timeout=None, **kw):
            return self.invoke(method, request)
        return call


class PoolGrantTransport(GrpcGrantTransport):
    """G's checkpoint/acknowledge semantics, same auth on each selected relay."""
    def __init__(self, wire, signer, *, learner_proof_provider=None):
        self.wire = wire

        def invoke(method, request):
            reply = wire.call('DynGrant', method, request.signed_rpc_auth, request.body)
            return pb.StatusReply(
                status=int(reply.status),
                body=reply.body,
                refusal_reason=int(getattr(reply, 'refusal_reason', 0)),
            )
        super().__init__(
            GrantProxyChannel(invoke),
            signer.sign,
            timeout_s=wire.timeout,
            learner_proof_provider=learner_proof_provider,
        )

    def acknowledge(self, method, body):
        from mesh.runtime.committed_reads import ReadBudget

        deadline, cancel = getattr(self.wire, 'request_context', (None, None))
        if deadline is None and cancel is None:
            return super().acknowledge(method, body)
        now = time.monotonic()
        if deadline is None:
            deadline = now + self.timeout
        budget = ReadBudget(now + .8 * (deadline - now), cancel)
        return super().acknowledge(method, body, budget=budget)


class PooledBlobSource:
    """Existing authenticated DynBlob.Get, bounded by the original read deadline."""
    def __init__(self, pool, signer, *, timeout_s, spread: bool = False):
        self.pool, self.signer, self.timeout = pool, signer, timeout_s
        self.spread = bool(spread)
        self._watch_lock = threading.Lock()
        self._active_streams = {}
        self._watcher_started = False

    def _ensure_watcher(self):
        with self._watch_lock:
            if self._watcher_started:
                return
            self._watcher_started = True
            def watch_loop():
                import time
                while True:
                    time.sleep(0.02)
                    with self._watch_lock:
                        items = list(self._active_streams.items())
                    if not items:
                        continue
                    now = time.monotonic()
                    for sid, (stream, cn, dl) in items:
                        if (cn is not None and cn.is_set()) or now >= dl:
                            try:
                                stream.cancel()
                            except Exception:
                                pass
            threading.Thread(target=watch_loop, name='corpus-read-cancel', daemon=True).start()

    def __call__(self, cid, *, head_cid, deadline, cancel, max_bytes=1 << 20):
        from mesh.wire import cbor, ids
        from mesh.runtime.join_control_pack import require
        peer, result = self._get(cbor.encode(dict(cid=cid)), deadline, cancel, max_bytes)
        require(result and ids.cid(result) == cid, D.REFUSED_DIGEST)
        return peer, result

    def replay_checkpoint_parts(self, original, *, head, cids, deadline, cancel):
        from mesh.control import schema as S
        from mesh.runtime.join_control_pack import require
        from mesh.wire import cbor, ids
        request = dict(kind='native-checkpoint-parts', original=original, head=head, cids=cids)
        peer, encoded = self._get(cbor.encode(request), deadline, cancel, S.BULK_BYTES)
        values = cbor.decode(encoded)
        require(type(values) is list and len(values) == len(cids) and
            all(type(raw) is bytes and ids.cid(raw) == cid for raw, cid in zip(values, cids)),
            D.REFUSED_DIGEST)
        return peer, values

    def checkpoint_parts(self, *, head_cid, sequence, source, cids, deadline, cancel):
        from mesh.runtime.join_control_pack import require
        from mesh.wire import cbor, ids
        request = dict(kind='native-checkpoint-parts', head=head_cid, sequence=sequence,
                       source=source, cids=cids)
        peer, result = self._get(cbor.encode(request), deadline, cancel, 1 << 20)
        values = cbor.decode(result)
        require(type(values) is list and len(values) == len(cids) and
                all(type(raw) is bytes and ids.cid(raw) == cid for raw, cid in zip(values, cids)),
                D.REFUSED_DIGEST)
        return peer, values

    def _get(self, raw, deadline, cancel, max_bytes):
        import time
        from mesh.wire import envelope
        from mesh.runtime.join_control_pack import require
        require(type(max_bytes) is int and 0 < max_bytes <= 1 << 20, D.REFUSED_LIMIT)
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
        auth = self.signer.sign('Get', raw)
        seq = envelope.open_envelope(auth)['_body']['sequence']
        def invoke(client, timeout, cn):
            require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
            stream = rpc.DynBlobStub(client._channel).Get(pb.Rpc(signed_rpc_auth=auth,
                protocol_version=1, body=raw), timeout=min(timeout, deadline-time.monotonic()))
            sid = id(stream)
            if cn is not None:
                self._ensure_watcher()
                with self._watch_lock:
                    self._active_streams[sid] = (stream, cn, deadline)
            try:
                out = bytearray()
                for frame in stream:
                    require(time.monotonic() < deadline and not (cn and cn.is_set()), D.REFUSED_DEADLINE)
                    require(not frame.HasField('header'), D.REFUSED_BINDING)
                    require(len(out)+len(frame.payload) <= max_bytes, D.REFUSED_LIMIT)
                    out.extend(frame.payload)
                try:
                    metadata = dict(stream.trailing_metadata())
                    status = parse_status(int(metadata['dyn-status']))
                    retry_after_ms = int(metadata.get('dyn-retry-after-ms', '0'))
                    require(0 <= retry_after_ms <= 0xffffffff, D.RECORD_REJECTED)
                except (KeyError, TypeError, ValueError):
                    return RpcReply(D.RECORD_REJECTED, 0, b'')
                return RpcReply(status, retry_after_ms, bytes(out) if status == D.OK else b'')
            except grpc.RpcError:
                # A stream aborted after emitting bytes is still a transport
                # failure, even with trailing OK metadata. Sample ok=False and
                # try a standby under this exact auth/body/deadline. Never turn
                # partial transport output into a successful tile.
                raise TransportFailure('corpus RPC transport failure') from None
            finally:
                if cn is not None:
                    with self._watch_lock:
                        self._active_streams.pop(sid, None)
                stream.cancel()
        try:
            call_kwargs = dict(budget_s=max(0, deadline-time.monotonic()),
                attempt_s=min(self.timeout, max(0, deadline-time.monotonic())), cancel=cancel)
            try:
                peer, reply = self.pool.call(invoke, spread=True, tick=False, retry_head_mismatch=True, **call_kwargs)
            except TypeError:
                try:
                    peer, reply = self.pool.call(invoke, spread=True, tick=False, **call_kwargs)
                except TypeError:
                    peer, reply = self.pool.call(invoke, **call_kwargs)
            require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
            require(reply.status == D.OK, reply.status)
            # Deliberate terminal content refusal: transport success with the
            # wrong CID is corrupt, not a retryable network failure. No standby
            # is attempted for this arm; all received bytes are discarded.
            return peer, reply.body
        finally:
            self.signer.forget_reply('Get', seq)
