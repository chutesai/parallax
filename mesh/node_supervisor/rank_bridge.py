"""Bounded authenticated supervisor/rank duplex transport (NODE-IPC).

The two inherited descriptors carry a socket and an in-memory bootstrap key.
Neither node credentials nor network authority is delivered to a rank. Node
owns passing/closing the child descriptors and calling close on rank death.
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import json
import logging
import os
import secrets
import selectors
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D, parse_status

SOCKET_ENV = 'PARALLAX_DYN_RPC_FD'
BOOTSTRAP_ENV = 'PARALLAX_DYN_RPC_BOOTSTRAP_FD'
MAX_FRAME = (1 << 20) + (64 << 10)
MAX_OUTSTANDING = 4
MAX_DEADLINE_S = 600.0


def max_outstanding() -> int:
    """Concurrent requests between one rank and its supervisor.

    MAX_OUTSTANDING unless the learner chose a higher export read parallelism for itself
    (learner-local option; one slot stays free for the rank's control requests).
    """
    from mesh.participant import local_options
    return max(MAX_OUTSTANDING, int(local_options.get('source_read_parallelism') or 0) + 1)
_DOMAIN = b'mesh-participant-rank-v1\x00'
# These operations durably reserve signed work or persist a physical readback.
# Their original allocation is the query budget. Losing the reply is ambiguous.
_QUERY_MUTATIONS = frozenset(('NativeTrunkInstalled', 'NativeFaaFirstSign','NativeFaaRoundSign','NativeFaaRoundWork', 'NativeFirstProofSign', 'NativeTrainedProofSign', 'NativeFoldObservationSign',
    'NativeReplayClockBind', 'NativeReplayJobSign', 'NativeReplayObservationSign', 'NativeTrainingSign','NativeFaaWorkSign',
    'NativeTrainingCommitSign', 'NativeContributionPrepare', 'NativeBlockContributionPrepare',
    'OwnerPrepare', 'OwnerPrepareUploadPages', 'NativeStateInstalled'))
_SUBMIT_OPERATIONS = frozenset(('CpuGrantDispatch', 'Issue', 'Complete', 'Abandon', 'OwnerSend', 'OwnerSendMany', 'OwnerFrame', 'OwnerRetire', 'OpeningReady',
                       'CpuDrainFinish', 'Acknowledge', 'NativeDrainFinish', 'NativeHandoffInstalled', 'NativeBootstrapInstalled',
                       'CpuHydrate', 'NativeHydrate',
                       'OpeningReadyPaged', 'StatePageStage', 'CpuWorkSign', 'OwnerPrepareUpload',
                       'CpuInitialInstalled', 'CpuTrainedInstalled', 'CpuTrainedCapture', 'CpuContributionPrepare',
                       'CpuFaaInstalled', 'CpuFaaTrainedInstalled', 'CpuFaaWorkPrepare', 'CpuHandoffPrepare', 'CpuHandoffInstalled'))
_MUTATIONS = _SUBMIT_OPERATIONS | _QUERY_MUTATIONS
_TIMED_OPERATIONS = _MUTATIONS | frozenset(('NativeContributionRead','NativeContributionPending','NativeBlockContributionRead','NativeBlockContributionPending','NativeReport','OpeningObserve','OwnerHead','OwnerRelays',
    'CpuCohortStep','CpuContributionPending','CpuDrainControls','CpuDrainObserve','CpuFaaRoundContext','CpuFaaSeedAuthority',
    'CpuFaaSnapshot','CpuFaaTrainedSnapshot','CpuFaaWorkContext','CpuFaaWorkImported','CpuFoldCandidate',
    'CpuHandoffSnapshot','CpuInitialObserve','CpuInitialSnapshot','CpuOpeningReadyObserve','CpuRecipe',
    'CpuTrainedObserve','CpuTrainedSnapshot','CpuTrainedCaptureContext',
    'CpuCausalNativeExport','StatePageInventory','StatePageRead'))


# A refusal of one of these is logged with its status, detail and raising site. The grant
# operations are included because a refused receipt read ends the learner (first real
# dynamic run: REFUSED_AUTH with no trace of which check refused).
_LOGGED_REFUSAL_OPERATIONS = frozenset((
    'OwnerFrame', 'OwnerSend', 'OwnerSendMany', 'OwnerRelays', 'OpeningObserve',
    'CpuFaaSeedAuthority', 'CpuFaaWorkPrepare', 'CpuFaaWorkContext', 'CpuInitialObserve',
    'CpuInitialSnapshot', 'CpuTrainedInstalled',
    'NativeClass', 'NativeClassCheck', 'NativeSource', 'NativeSourceRead',
    'NativeBootstrap', 'NativeBootstrapInstalled', 'NativeStateSnapshot', 'NativeStateInstalled',
    'CpuGrantDispatch', 'Issue', 'IssueReceipt', 'Complete', 'CompleteReceipt', 'Abandon',
))


def require(ok, status=D.REFUSED_BINDING):
    if not ok:
        raise DynError(status, 'rank bridge refused')


class _EitherCancel:
    def __init__(self, first, second):
        self.first, self.second = first, second

    def is_set(self):
        return self.first.is_set() or self.second.is_set()

    def wait(self, timeout=None):
        if self.is_set():
            return True
        if timeout is not None and timeout <= 0:
            return self.is_set()
        end = None if timeout is None else time.monotonic() + float(timeout)
        while not self.is_set():
            step = 0.02
            if end is not None:
                rem = end - time.monotonic()
                if rem <= 0:
                    return self.is_set()
                step = min(step, rem)
            if self.first.wait(step):
                return True
        return True


class _UnsentFrame(DynError):
    """The local caller stopped before the socket accepted any of this frame."""


class RankBridgeSlotLimitError(DynError):
    """Pre-send rank-bridge saturation (raised before seq allocation or wire write)."""

    def __init__(self, message: str = 'rank bridge refused: MAX_OUTSTANDING'):
        super().__init__(D.REFUSED_LIMIT, message, origin='bridge_limit')


def _recv(sock, size, deadline, cancel):
    out = bytearray()
    while len(out) < size:
        require(not cancel.is_set(), D.RETRY_UNAVAILABLE)
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        try:
            chunk = sock.recv(size-len(out))
        except socket.timeout:
            continue
        require(bool(chunk), D.RETRY_UNAVAILABLE)
        if len(chunk) == size:
            return chunk
        out.extend(chunk)
    return bytes(out)


def _receive(sock, cancel):
    # Idle sockets may wait; a partial header/body has a fixed bound.
    while True:
        require(not cancel.is_set(), D.RETRY_UNAVAILABLE)
        try:
            first = sock.recv(4)
            break
        except socket.timeout:
            continue
    require(bool(first), D.RETRY_UNAVAILABLE)
    end = time.monotonic()+MAX_DEADLINE_S
    header = first if len(first) == 4 else first + _recv(sock, 4-len(first), end, cancel)
    size = struct.unpack('!I', header)[0]
    require(0 < size <= MAX_FRAME, D.REFUSED_LIMIT)
    return _recv(sock, size, end, cancel)


class _Endpoint:
    def __init__(self, sock, key, context, cancel, *, supervisor_cancel=None):
        self.sock, self.key, self.context, self.cancel = sock, key, context, cancel
        self.request_cancel = cancel if supervisor_cancel is None else _EitherCancel(cancel, supervisor_cancel)
        self.sock.settimeout(0.05)
        self._send_lock = threading.Lock()

    def encode(self, direction, correlation, deadline_ns, payload):
        raw = cbor.encode(dict(v=1, **self.context, direction=direction,
            correlation=correlation, deadline_ns=deadline_ns, payload=payload))
        mac = hmac.digest(self.key, _DOMAIN+raw, hashlib.sha256)
        packet = cbor.encode(dict(body=raw, mac=mac))
        require(len(packet) <= MAX_FRAME, D.REFUSED_LIMIT)
        return struct.pack('!I', len(packet))+packet

    def decode(self, packet, direction):
        wire = cbor.decode(packet, max_size=MAX_FRAME)
        require(type(wire) is dict and set(wire) == {'body', 'mac'})
        require(type(wire['body']) is bytes and type(wire['mac']) is bytes)
        require(hmac.compare_digest(hmac.digest(self.key, _DOMAIN+wire['body'], hashlib.sha256),
                                    wire['mac']), D.BAD_SIGNATURE)
        msg = cbor.decode(wire['body'], max_size=MAX_FRAME)
        require(type(msg) is dict and set(msg) == set(self.context) |
                {'v', 'direction', 'correlation', 'deadline_ns', 'payload'})
        require(type(msg['v']) is int and msg['v'] == 1 and msg['direction'] == direction)
        require(all(type(msg[k]) is type(v) and msg[k] == v for k, v in self.context.items()),
                D.WRONG_INCARNATION)
        require(type(msg['correlation']) is int and msg['correlation'] > 0)
        require(type(msg['deadline_ns']) is int and type(msg['payload']) is dict)
        return msg

    def _write_wait(self, deadline_ns, cancel, *, unsent=False):
        require(not self.cancel.is_set(), D.RETRY_UNAVAILABLE)
        refusal = _UnsentFrame if unsent else DynError
        if cancel and cancel.is_set():
            raise refusal(D.RETRY_UNAVAILABLE, 'rank write cancelled')
        remaining = (deadline_ns - time.monotonic_ns()) / 1e9
        if remaining <= 0:
            raise refusal(D.REFUSED_DEADLINE, 'rank write deadline expired', origin='remote')
        return min(remaining, .05)

    @contextmanager
    def write_turn(self, deadline_ns, cancel=None):
        while not self._send_lock.acquire(timeout=self._write_wait(deadline_ns, cancel)):
            pass
        try:
            self._write_wait(deadline_ns, cancel)
            yield
        finally:
            self._send_lock.release()

    def send(self, direction, correlation, deadline_ns, payload):
        packet = self.encode(direction, correlation, deadline_ns, payload)
        with self.write_turn(deadline_ns):
            self.write_packet(packet, deadline_ns)

    def write_packet(self, packet, deadline_ns, cancel=None):
        # The reader polls the same nonblocking file description with a
        # Python socket timeout. An independent socket object lets the
        # writer track partial progress without changing the reader's mode.
        data = memoryview(packet)
        try:
            with self.sock.dup() as writer, ExitStack() as stack:
                writer.setblocking(False)
                selector = None
                while data:
                    unsent = len(data) == len(packet)
                    self._write_wait(deadline_ns, cancel, unsent=unsent)
                    try:
                        count = writer.send(data)
                    except BlockingIOError:
                        if selector is None:
                            selector = stack.enter_context(selectors.DefaultSelector())
                            selector.register(writer, selectors.EVENT_WRITE)
                        selector.select(self._write_wait(deadline_ns, cancel, unsent=unsent))
                        continue
                    require(count > 0, D.RETRY_UNAVAILABLE)
                    data = data[count:]
                self._write_wait(deadline_ns, cancel)
        except OSError as exc:
            # A local writer or selector may need a descriptor. A partial
            # frame still belongs to the original ambiguous operation.
            if exc.errno in (errno.EMFILE, errno.ENFILE) and len(data) == len(packet):
                raise _UnsentFrame(D.RETRY_UNAVAILABLE, 'rank writer descriptor unavailable') from exc
            raise

    def close(self):
        self.cancel.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


@dataclass(frozen=True)
class RankAttachment:
    socket_fd: int
    bootstrap_fd: int

    @property
    def fds(self):
        return self.socket_fd, self.bootstrap_fd

    @property
    def env(self):
        return {SOCKET_ENV: str(self.socket_fd), BOOTSTRAP_ENV: str(self.bootstrap_fd)}

    def close(self):
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass


class RankBridge:
    def __init__(self, service, *, binding, participant_id, incarnation, control_key, cancel, query_budget_s=10.0, submit_budget_s=10.0):
        self.service = service
        self.binding = {k: binding[k] for k in ('run_genesis_id', 'run_id', 'lineage_id')}
        self.pid, self.inc, self.control_key = participant_id, incarnation, bytes(control_key)
        require(len(self.control_key) == 32)
        self.cancel = cancel
        self.query_budget_s = min(float(query_budget_s), MAX_DEADLINE_S)
        self.submit_budget_s = min(float(submit_budget_s), MAX_DEADLINE_S)
        require(self.query_budget_s > 0 and self.submit_budget_s > 0)
        self._lock = threading.Lock()
        self._generation = -1
        self._endpoint = None
        self._reader = None
        self._closed = False
        self._native = None
        self._native_floor = (0, 0)
        self._opening = None
        self._workers = ThreadPoolExecutor(max_workers=max_outstanding(), thread_name_prefix='rank-rpc')
        self._slots = threading.BoundedSemaphore(max_outstanding())

    def attach(self, rank, generation):
        require(type(rank) is int and rank == 0 and type(generation) is int and generation >= 0)
        with self._lock:
            require(not self._closed and not self.cancel.is_set() and generation > self._generation,
                    D.WRONG_INCARNATION)
            if self._endpoint is not None:
                self._endpoint.close()
            if self._reader is not None:
                self._reader.join(timeout=1)
            parent, child = socket.socketpair()
            rfd = wfd = None
            try:
                rfd, wfd = os.pipe()
                key = secrets.token_bytes(32)
                context = dict(**self.binding, participant_id=self.pid, incarnation=self.inc,
                               rank=rank, generation=generation)
                raw = cbor.encode(dict(key=key, context=context, control_key=self.control_key,
                    query_budget_us=int(self.query_budget_s*1e6), submit_budget_us=int(self.submit_budget_s*1e6)))
                require(len(raw) < 4096)
                require(os.write(wfd, struct.pack('!I', len(raw))+raw) == len(raw)+4)
                endpoint = _Endpoint(parent, key, context, threading.Event(), supervisor_cancel=self.cancel)
                self._endpoint, self._generation = endpoint, generation
                self._native = None
                self._opening = None
                self._reader = threading.Thread(target=self._serve, args=(endpoint,),
                                                name='rank-rpc-reader', daemon=True)
                self._reader.start()
                return RankAttachment(child.detach(), rfd)
            except BaseException:
                parent.close()
                child.close()
                if rfd is not None:
                    os.close(rfd)
                raise
            finally:
                if wfd is not None:
                    os.close(wfd)

    def _serve(self, ep):
        last = 0
        try:
            while not self.cancel.is_set() and not ep.cancel.is_set():
                # _receive observes supervisor cancellation while idle, too.
                ep.sock.settimeout(0.05)
                try:
                    first = ep.sock.recv(1)
                except socket.timeout:
                    continue
                require(bool(first), D.RETRY_UNAVAILABLE)
                end = time.monotonic()+MAX_DEADLINE_S
                size = struct.unpack('!I', first+_recv(ep.sock, 3, end, ep.request_cancel))[0]
                require(0 < size <= MAX_FRAME, D.REFUSED_LIMIT)
                msg = ep.decode(_recv(ep.sock, size, end, ep.request_cancel), 'request')
                require(msg['correlation'] > last, D.REPLAY)
                last = msg['correlation']
                remaining = (msg['deadline_ns']-time.monotonic_ns())/1e9
                require(0 < remaining <= MAX_DEADLINE_S, D.REFUSED_DEADLINE)
                require(set(msg['payload']) == {'op', 'body'} and
                        type(msg['payload']['op']) is str and type(msg['payload']['body']) is dict)
                # A completed response can already be visible while its worker
                # still owns the slot. Keep at most one decoded waiter here.
                while not self._slots.acquire(timeout=min(.05, remaining)):
                    require(not self.cancel.is_set() and not ep.cancel.is_set(), D.RETRY_UNAVAILABLE)
                    remaining = (msg['deadline_ns'] - time.monotonic_ns()) / 1e9
                    require(remaining > 0, D.REFUSED_DEADLINE)
                try:
                    self._workers.submit(self._dispatch, ep, msg)
                except BaseException:
                    self._slots.release()
                    raise
        except (DynError, OSError, ValueError):
            pass
        finally:
            ep.close()

    def _dispatch(self, ep, msg):
        op=msg['payload']['op']
        trace=os.environ.get('MESH_DYN_TRACE')=='1' and op in _TIMED_OPERATIONS
        # Diagnostic metadata only. No payload, auth, handle, reply bytes or
        # credentials enter this log, and tracing changes no operation budget.
        started=time.monotonic_ns() if trace else 0
        started_unix=time.time_ns() if trace else 0
        payload=None
        response_sent=False
        try:
            require(not self.cancel.is_set() and not ep.cancel.is_set(), D.RETRY_UNAVAILABLE)
            require(time.monotonic_ns() < msg['deadline_ns'], D.REFUSED_DEADLINE)
            try:
                # Pure decoding belongs to this exact authenticated request;
                # no live check, original budget or MAC/correlation rule is
                # cached or changed. Parallel proof workers scope their own
                # immutable bytes independently.
                with cbor.decoding_scope():
                    if msg['payload']['op'] == 'NativeReport':
                        body = self._native_report(ep, msg['payload']['body'], deadline_ns=msg['deadline_ns'])
                    else:
                        body = self.service.request(msg['payload']['op'], msg['payload']['body'],
                            deadline=msg['deadline_ns']/1e9, cancel=ep.request_cancel)
                # Canonical CBOR has no null. These optional local fields are
                # omitted on the wire and restored by the rank API.
                optional = {'Fence': 'revoke_id', 'Permission': 'reason', 'Describe': 'member_table_env',
                            'NativeFirstProofWork': 'block'}
                if msg['payload']['op'] == 'NativeFirstProofWork':
                    require('block' in body, D.REFUSED_BINDING)
                field = optional.get(msg['payload']['op'])
                if field is not None and body.get(field, object()) is None:
                    body = {k: v for k, v in body.items() if k != field}
                payload = dict(status=int(D.OK), body=body)
            except DynError as exc:
                if msg['payload']['op'] in _LOGGED_REFUSAL_OPERATIONS:
                    import traceback
                    logging.getLogger(__name__).warning('%s refused %s (%s) at %s',
                        msg['payload']['op'], exc.status.name, getattr(exc, 'detail', ''),
                        [(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)])
                payload = dict(status=int(exc.status), body={})
                reason = int(getattr(exc, 'refusal_reason', 0))
                if reason:
                    payload['refusal_reason'] = reason
            require(time.monotonic_ns() < msg['deadline_ns'], D.REFUSED_DEADLINE)
            ep.send('response', msg['correlation'], msg['deadline_ns'], payload)
            response_sent=True
            observation = None
            if payload['status'] == int(D.OK):
                if msg['payload']['op'] == 'OpeningObserve':
                    observation = body
                elif (msg['payload']['op'] in ('OwnerRelays','CpuInitialObserve','NativeBootstrap')
                        and msg['payload']['body'].get('opening') is True):
                    # Paired source queries validate the SAME full opening
                    # source in their original current cut. Count that actual
                    # completed MAC observation, just as the standalone query;
                    # plain target reads and refused queries convey no phase.
                    observation = body['opening']
            if observation is not None:
                require(time.monotonic_ns() < msg['deadline_ns'],D.REFUSED_DEADLINE)
                self._record_opening(ep, observation)
        except (DynError, OSError) as exc:
            provider_status = 'unavailable' if payload is None else D(payload['status']).name
            logging.getLogger(__name__).warning('rank response %s failed: %s provider_status=%s',
                op, getattr(exc, 'status', type(exc).__name__), provider_status)
            ep.close()
        except Exception as exc:
            import traceback
            frames = [(frame.name, frame.lineno) for frame in traceback.extract_tb(exc.__traceback__)]
            logging.getLogger(__name__).error('rank operation %s failed: %s at %s',
                msg['payload']['op'],type(exc).__name__,frames)
            ep.close()  # no traceback or arbitrary service exception crosses the boundary
        finally:
            self._slots.release()
            if trace:
                row=dict(op=op,start_unix_ns=started_unix,elapsed_ns=time.monotonic_ns()-started,
                    status=None if payload is None else payload['status'],response_sent=response_sent)
                if op=='NativeReport' and payload is not None and payload['status']==int(D.OK):
                    row['reported_steps']=msg['payload']['body']['steps']
                logging.getLogger(__name__).warning('rank.rpc %s',json.dumps(row,separators=(',',':')))

    def _record_opening(self, ep, observation):
        # This is the supervisor's authenticated committed policy
        # response, not a rank's claimed phase or step counter.
        require(observation.get('run_status') in ('OPENING','GENESIS','TRAINING','DRAINING','CLOSED'))
        from mesh.runtime.opening_provider import signed_training_start
        epoch = signed_training_start(observation, observation.get('run_object', {}), self.control_key)
        with self._lock:
            require(ep is self._endpoint and not self._closed,D.WRONG_INCARNATION)
            first_training = (self._opening or {}).get('training_started_ns',0)
            original_epoch = (self._opening or {}).get('training_started_unix_ms')
            if original_epoch is not None and observation['run_status'] in ('TRAINING', 'DRAINING'):
                require(epoch == original_epoch, D.REFUSED_DEADLINE)
            # GENESIS can legitimately return to OPENING before release.
            # After release, an older worker cannot reopen the watchdog.
            phases = {'OPENING': 0, 'GENESIS': 0, 'TRAINING': 1, 'DRAINING': 2, 'CLOSED': 3}
            if self._opening and phases[observation['run_status']] < phases[self._opening['run_status']]:
                return
            if (observation['run_status'] == 'TRAINING' or
                    (epoch is not None and observation['run_status'] == 'DRAINING')) and not first_training:
                if epoch is None:
                    first_training = time.monotonic_ns()
                else:
                    # Map the ORIGINAL signed release with an actual
                    # paired local clock sample, independent of source
                    # query/IPC latency. Sample monotonic first so pair
                    # uncertainty cannot move the epoch later. Preserve
                    # it across every later source/R1 observation.
                    mono, unix = time.monotonic_ns(), time.time_ns()
                    first_training = mono-max(0, unix-epoch*1_000_000)
            self._opening = dict(run_status=observation['run_status'],observed_ns=time.monotonic_ns(),
                generation=self._generation,training_started_ns=first_training)
            if epoch is not None or original_epoch is not None:
                self._opening['training_started_unix_ms'] = epoch if epoch is not None else original_epoch

    def _native_report(self, ep, body, *, deadline_ns=None):
        """Advisory rank telemetry on the existing MAC'd generation channel.

        These are observed productive counters, never class qualification,
        grant completion, owner eligibility or a permission to publish.
        """
        require(set(body) == {'steps', 'tokens', 'elapsed_ns', 'healthy', 'phase'})
        require(all(type(body[k]) is int and 0 <= body[k] <= cbor.UINT64_MAX
                    for k in ('steps', 'tokens', 'elapsed_ns')))
        require(type(body['healthy']) is bool and type(body['phase']) is str
                and 0 < len(body['phase']) <= 64
                and all(c.isascii() and (c.isalnum() or c in '_-') for c in body['phase']))
        learner = getattr(self.service, 'learner', None)
        require(learner is not None, D.RETRY_UNAVAILABLE)
        for attempt in range(6):
            require(not self.cancel.is_set() and not ep.cancel.is_set(), D.RETRY_UNAVAILABLE)
            if deadline_ns is not None:
                require(time.monotonic_ns() < deadline_ns, D.REFUSED_DEADLINE)
            try:
                learner._check()  # A MAC holder cannot refresh liveness after withdrawal/fencing.
                break
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE) or attempt >= 5:
                    raise
                wait_s = 0.1 * (attempt + 1)
                if deadline_ns is not None:
                    rem_s = (deadline_ns - time.monotonic_ns()) / 1e9
                    if rem_s <= 0:
                        raise DynError(D.REFUSED_DEADLINE) from exc
                    wait_s = min(wait_s, rem_s)
                ep.request_cancel.wait(wait_s)
        with self._lock:
            require(not self._closed and not self.cancel.is_set() and not ep.cancel.is_set()
                    and ep is self._endpoint, D.WRONG_INCARNATION)
            steps, tokens = self._native_floor
            require(body['steps'] >= steps and body['tokens'] >= tokens, D.REFUSED_PREDECESSOR)
            if self._native is not None:
                require(body['elapsed_ns'] >= self._native['elapsed_ns'], D.REFUSED_PREDECESSOR)
                require(self._native['healthy'] or not body['healthy'], D.REFUSED_STATE)
            self._native_floor = body['steps'], body['tokens']
            self._native = dict(body, generation=self._generation)
        return {}

    def native_snapshot(self):
        with self._lock:
            if (self._native is None or self._closed or self.cancel.is_set()
                    or self._endpoint is None or self._endpoint.cancel.is_set()):
                return None
        learner = getattr(self.service, 'learner', None)
        try:
            require(learner is not None, D.RETRY_UNAVAILABLE)
            learner._check()  # Previously accepted telemetry also expires with authority.
        except (DynError, OSError):
            return None
        with self._lock:
            if (self._native is None or self._closed or self.cancel.is_set()
                    or self._endpoint.cancel.is_set()):
                return None
            return dict(self._native)

    def opening_progress(self):
        """Actual successful opening protocol observations, never numerical credit.

        B3.5.4 expects no training advance in OPENING/GENESIS. The local watchdog
        still requires a live rank to complete new authenticated observations
        within T_rank. A stopped rank cannot refresh this clock.
        """
        with self._lock:
            if (self._opening is None or self._closed or self.cancel.is_set()
                    or self._endpoint is None or self._endpoint.cancel.is_set()):
                return None
            return dict(self._opening)

    def close(self):
        """Final bridge teardown. Generation replacement uses attach instead.

        Node delegates final Session/pool teardown to this hook when a bridge
        is mounted. Replacing a rank generation must call attach, never close.
        A successful graceful departure must complete before this final hook.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._endpoint is not None:
                self._endpoint.close()
        if self._reader is not None:
            self._reader.join(timeout=1)
        self._workers.shutdown(wait=False, cancel_futures=True)
        learner = getattr(self.service, 'learner', None)
        close = getattr(self.service, 'close', None)
        try:
            if learner is not None:
                learner.close()
        finally:
            try:
                if callable(close):
                    close()
            finally:
                if learner is not None:
                    learner.session.stop()


class RankClient:
    def __init__(self, attachment, *, timeout_s=None):
        boot_timeout = 10.0 if timeout_s is None else timeout_s
        require(0 < boot_timeout <= MAX_DEADLINE_S)
        # Read a bounded bootstrap from an inherited pipe, then close it.
        import select
        deadline = time.monotonic()+boot_timeout
        def read(size):
            raw = bytearray()
            while len(raw) < size:
                left = deadline-time.monotonic()
                require(left > 0 and bool(select.select([attachment.bootstrap_fd], [], [], left)[0]),
                        D.REFUSED_DEADLINE)
                chunk = os.read(attachment.bootstrap_fd, size-len(raw))
                require(bool(chunk), D.RETRY_UNAVAILABLE)
                raw.extend(chunk)
            return bytes(raw)
        try:
            size = struct.unpack('!I', read(4))[0]
            require(0 < size < 4096, D.REFUSED_LIMIT)
            boot = cbor.decode(read(size))
            require(type(boot) is dict and set(boot) ==
                    {'key', 'context', 'control_key', 'query_budget_us', 'submit_budget_us'}
                    and type(boot['key']) is bytes and len(boot['key']) == 32
                    and type(boot['control_key']) is bytes and len(boot['control_key']) == 32
                    and type(boot['context']) is dict
                    and all(type(boot[k]) is int and 0 < boot[k] <= MAX_DEADLINE_S*1e6
                            for k in ('query_budget_us', 'submit_budget_us')))
        except BaseException:
            os.close(attachment.socket_fd)
            raise
        finally:
            os.close(attachment.bootstrap_fd)
        self.endpoint = _Endpoint(socket.socket(fileno=attachment.socket_fd), boot['key'],
                                  boot['context'], threading.Event())
        self.query_budget = boot['query_budget_us']/1e6
        self.submit_budget = boot['submit_budget_us']/1e6
        require(0 < self.query_budget <= MAX_DEADLINE_S and 0 < self.submit_budget <= MAX_DEADLINE_S)
        rpc_timeout = max(self.query_budget, self.submit_budget) if timeout_s is None else timeout_s
        self.control_key, self.context, self.timeout = boot['control_key'], boot['context'], rpc_timeout
        self._operation_end = ContextVar('rank_operation_end', default=None)
        self._lock = threading.Lock()
        self._pending = {}
        self._sequence = 0
        self._reader = threading.Thread(target=self._read, name='rank-response', daemon=True)
        self._reader.start()

    @classmethod
    def from_environment(cls, environ):
        return cls(RankAttachment(int(environ[SOCKET_ENV]), int(environ[BOOTSTRAP_ENV])))

    def _fail(self):
        self.endpoint.close()
        with self._lock:
            for event, _, _ in self._pending.values():
                event.set()
        fleet = getattr(self, 'fleet', None)
        if fleet is not None:
            try:
                fleet.close()
            except Exception as exc:
                # Reader failure still wakes every RPC. Explicit close retries
                # retained worker handles and surfaces a cleanup failure.
                self._fleet_cleanup_error = exc

    def _read(self):
        try:
            while True:
                msg = self.endpoint.decode(_receive(self.endpoint.sock, self.endpoint.cancel), 'response')
                with self._lock:
                    pending = self._pending.get(msg['correlation'])
                    require(pending is not None, D.REPLAY)
                    event, box, deadline = pending
                    require(msg['deadline_ns'] == deadline and time.monotonic_ns() < deadline,
                            D.REFUSED_DEADLINE)
                    keys = set(msg['payload'])
                    require(
                        keys in ({'status', 'body'}, {'status', 'body', 'refusal_reason'})
                        and type(msg['payload']['body']) is dict
                    )
                    parse_status(msg['payload']['status'])
                    require(not box, D.REPLAY)
                    box.update(msg['payload'])
                    event.set()
        except (DynError, OSError, ValueError):
            pass
        finally:
            self._fail()

    @contextmanager
    def operation_deadline(self, deadline):
        """Carry the caller's absolute horizon through synchronous backend callbacks."""
        require(type(deadline) in (float, int) and time.monotonic() < deadline < float('inf'),
                D.REFUSED_DEADLINE)
        outer = self._operation_end.get()
        end = deadline if outer is None else min(deadline, outer)
        token = self._operation_end.set(end)
        try:
            yield end
        finally:
            self._operation_end.reset(token)

    def request(self, op, body, *, timeout_s=None, cancel=None, deadline=None):
        require(type(op) is str and type(body) is dict)
        budget = self.timeout if timeout_s is None else min(timeout_s, self.timeout)
        require(0 < budget <= MAX_DEADLINE_S, D.REFUSED_DEADLINE)
        budget = min(budget, self.submit_budget if op in _SUBMIT_OPERATIONS else self.query_budget)
        require(cancel is None or not cancel.is_set(), D.RETRY_UNAVAILABLE)
        deadline_ns = time.monotonic_ns()+int(budget*1e9)
        operation = self._operation_end.get()
        if operation is not None:
            deadline_ns = min(deadline_ns, int(operation*1e9))
        if deadline is not None:
            require(type(deadline) in (int, float) and 0 < deadline < float('inf'), D.REFUSED_DEADLINE)
            deadline_ns = min(deadline_ns, int(deadline*1e9))
        require(deadline_ns > time.monotonic_ns(), D.REFUSED_DEADLINE)
        deadline = deadline_ns
        event, box = threading.Event(), {}
        # Allocate correlations in wire order. The response reader must
        # still be able to deliver an earlier reply during a large write.
        with self.endpoint.write_turn(deadline, cancel):
            with self._lock:
                require(not self.endpoint.cancel.is_set(), D.RETRY_UNAVAILABLE)
                if len(self._pending) >= max_outstanding():
                    raise RankBridgeSlotLimitError('rank bridge refused: MAX_OUTSTANDING')
                self._sequence += 1
                seq = self._sequence
            # write_turn owns correlation allocation and serializes new requests.
            # The reader can deliver earlier replies while this frame is encoded.
            packet = self.endpoint.encode('request', seq, deadline, dict(op=op, body=body))
            with self._lock:
                require(not self.endpoint.cancel.is_set(), D.RETRY_UNAVAILABLE)
                self._pending[seq] = event, box, deadline
            try:
                self.endpoint.write_packet(packet, deadline, cancel)
            except BaseException as exc:
                with self._lock:
                    self._pending.pop(seq, None)
                if isinstance(exc, _UnsentFrame):
                    raise
                self.endpoint.close()
                raise DynError(D.UNKNOWN_COMMIT if op in _MUTATIONS else D.RETRY_UNAVAILABLE) from None
        try:
            while not event.wait(0.01):
                if time.monotonic_ns() >= deadline or (cancel is not None and cancel.is_set()):
                    self._fail()
                    break
            if not box or self.endpoint.cancel.is_set():
                raise DynError(D.UNKNOWN_COMMIT if op in _MUTATIONS else D.RETRY_UNAVAILABLE)
            if time.monotonic_ns() >= deadline:
                raise DynError(
                    D.UNKNOWN_COMMIT if op in _MUTATIONS else D.REFUSED_DEADLINE,
                    'rank request deadline expired',
                    origin='remote',
                )
            status = parse_status(box['status'])
            if status != D.OK:
                from mesh.wire.status import parse_refusal_reason
                reason = parse_refusal_reason(int(box.get('refusal_reason', 0)))
                raise DynError(status, 'rank request refused', origin='remote', refusal_reason=reason)
            body = box['body']
            field = {'Fence': 'revoke_id', 'Permission': 'reason', 'NativeFirstProofWork': 'block'}.get(op)
            if field is not None:
                body.setdefault(field, None)
            return body
        finally:
            with self._lock:
                self._pending.pop(seq, None)

    def close(self):
        try:
            fleet = getattr(self, 'fleet', None)
            if fleet is not None:
                fleet.close()
        finally:
            self._fail()
            if threading.current_thread() is not self._reader:
                self._reader.join(timeout=1)


def open(ctx, result):
    """Node hook: one JoinedLearner/service per authenticated BootResult."""
    from mesh.runtime.fleet_provider import supervisor_service
    service, session = supervisor_service(ctx, result)
    return RankBridge(service, binding=session.anchors.binding,
        participant_id=result.participant_id, incarnation=result.incarnation,
        control_key=session.anchors.control_pubkey, cancel=ctx.cancel,
        query_budget_s=service.learner.run_object['limits']['rpc_query_deadline_ms']/1000,
        submit_budget_s=service.learner.run_object['limits']['rpc_submit_deadline_ms']/1000)
