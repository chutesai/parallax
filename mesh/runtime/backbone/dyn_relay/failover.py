"""C-RC2-52: peer liveness selects a route; the ordinary election fences effects."""

import time
import threading
import uuid
import ipaddress
from contextlib import contextmanager

import grpc

from mesh.control import schema as S
from mesh.wire.status import DynError, DynStatus as D

from .. import backbone_pb2 as pb, backbone_pb2_grpc as rpc


# C-RC2-58: min_reconnect also bounds C-core's minimum connection-attempt
# timeout (otherwise 20 s). The nominal 5 s backoff plus 20% jitter is <10 s.
RECONNECT_OPTIONS = (
    ("grpc.initial_reconnect_backoff_ms", 250),
    ("grpc.min_reconnect_backoff_ms", 250),
    ("grpc.max_reconnect_backoff_ms", 5000),
    ("grpc.use_local_subchannel_pool", 1),
)


def reconnect_options(connect_deadline_ms=None):
    """RECONNECT_OPTIONS, with the sealed connection deadline (relay_tier_policy.wide_area) in the place of
    the 250 ms one attempt is given; the wait between attempts stays 250 ms to 5 s."""
    if connect_deadline_ms is None:
        return RECONNECT_OPTIONS
    return tuple((k, int(connect_deadline_ms)) if k == "grpc.min_reconnect_backoff_ms" else (k, v)
                 for k, v in RECONNECT_OPTIONS)


class _Generation:
    def __init__(self, target, connect_deadline_ms=None):
        from ..tls import make_grpc_channel
        # Both local pooling and a distinct argument prevent C-core from
        # reusing an aged subchannel, including across runtimes in one process.
        self.channel = make_grpc_channel(target, options=reconnect_options(connect_deadline_ms) + (
            ("mesh.dyn_relay.channel_generation", uuid.uuid4().hex),))
        self.users = 0
        self.retired = False


class RelayChannel:
    """One target's serialized generations; retired handles drain before close."""

    # Sealed relay_tier_policy.relay_capacity.forward_close_grace_ms only (0.0: closed at once, as before): a
    # retired channel is closed this long after its last user returned it, when the network library's
    # connectivity thread for that user's last readiness question has ended (it dies on a closed channel
    # with a traceback of its own otherwise: tests/dyn/test_forward_channel_close.py).
    close_grace_s = 0.0

    def _close_retired(self, channel):
        grace = float(self.close_grace_s)
        if grace <= 0.0:
            channel.close()
            return
        timer = threading.Timer(grace, channel.close)
        timer.daemon = True
        timer.start()

    def __init__(self, target, *, connect_deadline_ms=None):
        self.target = target
        self._connect_deadline_ms = connect_deadline_ms
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._current = _Generation(target, connect_deadline_ms)
        self._closed = False
        self._refresh_after = 0.0

    @contextmanager
    def borrow(self):
        with self._lock:
            if self._closed:
                raise DynError(D.RETRY_UNAVAILABLE, "forward channel closed")
            generation = self._current
            generation.users += 1
        try:
            yield generation.channel
        finally:
            with self._lock:
                generation.users -= 1
                close = generation.retired and not generation.users
            if close:
                self._close_retired(generation.channel)

    def ready(self, deadline, *, observe_failure=False, refused=None):
        with self.borrow() as channel:
            if observe_failure:
                # Give the isolated generation the full bounded observation
                # window. Its first 250 ms attempt can time out on a healthy
                # high-latency link; TRANSIENT_FAILURE alone is not peer death.
                done, states = threading.Event(), []
                def changed(state):
                    states.append(state)
                    done.set()
                channel.subscribe(changed, try_to_connect=True)
                try:
                    while time.monotonic() < deadline:
                        done.clear()
                        if grpc.ChannelConnectivity.READY in states:
                            return True
                        if states and states[-1] == grpc.ChannelConnectivity.TRANSIENT_FAILURE:
                            if refused is not None and refused(channel):
                                return False
                        done.wait(max(0, deadline - time.monotonic()))
                    if grpc.ChannelConnectivity.READY in states:
                        return True
                    if states and states[-1] == grpc.ChannelConnectivity.TRANSIENT_FAILURE:
                        return False  # Fresh attempts failed throughout the window.
                    raise grpc.FutureTimeoutError()  # Unknown/CONNECTING never fences.
                finally:
                    channel.unsubscribe(changed)
            future = grpc.channel_ready_future(channel)
            try:
                future.result(timeout=max(0, deadline - time.monotonic()))
                return True
            finally:
                future.cancel()

    def probe(self, deadline):
        """A real read-only Backbone reply, without a readiness callback queue.

        This is connectivity evidence only. It cannot fence a peer or supply
        an authenticated grant, membership, source or lease to any consumer.
        """
        with self.borrow() as channel:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise grpc.FutureTimeoutError()
            rpc.BackboneStub(channel).Ping(pb.PingRequest(), timeout=remaining)
            return True

    def refresh(self, failed, deadline, *, observe_failure=False, refused=None, window=None, probe=False):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self._refresh_lock.acquire(timeout=remaining):
            raise grpc.FutureTimeoutError()
        try:
            close = None
            with self._lock:
                if self._closed:
                    raise DynError(D.RETRY_UNAVAILABLE, "forward channel closed")
                if time.monotonic() >= deadline:
                    raise grpc.FutureTimeoutError()
                old = self._current
                # Concurrent failures of one generation share its replacement.
                # Even a failing replacement cannot spin up channels faster
                # than the sealed initial/minimum reconnect interval.
                if old.channel is failed and time.monotonic() >= self._refresh_after:
                    self._current = _Generation(self.target, self._connect_deadline_ms)
                    self._refresh_after = time.monotonic() + .250
                    old.retired = True
                    if not old.users:
                        close = old.channel
            if close is not None:
                self._close_retired(close)
            if window is not None:
                # Lock contention is not fresh-generation observation time.
                deadline = min(deadline, time.monotonic() + window)
            if probe:
                return self.probe(deadline)
            return self.ready(deadline, observe_failure=observe_failure, refused=refused)
        finally:
            self._refresh_lock.release()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            generation = self._current
            generation.retired = True
            close = not generation.users
        if close:
            self._close_retired(generation.channel)


def channel_for(runtime, target):
    with runtime._lock:
        if runtime._stop.is_set():
            raise DynError(D.RETRY_UNAVAILABLE, "forward runtime stopped")
        channel = runtime._forward_channels.get(target)
        if channel is None:
            from mesh.control import wide_area
            channel = RelayChannel(target, connect_deadline_ms=wide_area.value(
                getattr(runtime, "ro", None), "connect_deadline_ms"))
            runtime._forward_channels[target] = channel
        return channel


def _connection_refused(exc, target):
    # An explicit refusal at a single verified IP endpoint permits an early
    # result. Other connection failures require the full C-RC2-58.2 window.
    try:
        ipaddress.ip_address(target.rsplit(":", 1)[0].strip("[]"))
    except ValueError:
        return False
    details = getattr(exc, "details", lambda: "")()
    return isinstance(details, str) and "connection refused" in details.lower()


def _refused_probe(runtime, target, deadline):
    request = pb.PingRequest()
    def refused(channel):
        # Only an actual fresh-generation refusal shortens the observation.
        # All other TF diagnostics keep waiting for the full window.
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            runtime.traffic.add("egress", request.ByteSize())
            reply = rpc.BackboneStub(channel).Ping(request, timeout=min(.05, remaining))
            runtime.traffic.add("ingress", reply.ByteSize())
        except grpc.RpcError as exc:
            return exc.code() == grpc.StatusCode.UNAVAILABLE and _connection_refused(exc, target)
        return False
    return refused


def probe_floor_s(runtime) -> float:
    """The least time a first probe of a peer relay is given: 0.25 s, or the sealed
    relay_tier_policy.wide_area.peer_probe_ms (a relay in another region answers a first request on a new
    connection after four round trips: 0.92 s at 230 ms)."""
    from mesh.control import wide_area
    sealed = wide_area.value(getattr(runtime, "ro", None), "peer_probe_ms")
    return .25 if sealed is None else sealed / 1000.0


def first_ping_timeout(half, remaining, query_window, floor):
    """The first Ping's time: half of what is left, but no more than what leaves a full query window (and a
    quarter second) for a fresh connection afterwards, and never under ``floor``. A longer floor takes from
    that reserve: the outcome can then be "unknown" (the caller retries), never "dead" sooner."""
    return min(half, max(floor, remaining - query_window - .25))


def peer_alive(runtime, accepted, peer, deadline, *, recovery=None, require_fresh=True):
    from .forward import grpc_target, select_bulk_endpoint, verify_roles

    entries = accepted.relay_set["entries"]
    local = next((r for r in entries if r["peer_id"] == runtime.node.peer_id), None)
    remote = next((r for r in entries if r["peer_id"] == peer and r["status"] == "active"), None)
    if local is None or remote is None:
        raise DynError(D.NOT_IN_RELAY_SET)
    verify_roles(runtime, local, remote)
    if peer == runtime.node.peer_id:
        return not runtime._stop.is_set()
    endpoint = select_bulk_endpoint(local, remote,
                                    configured_network_ids=runtime.config.backend_network_ids)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DynError(D.RETRY_UNAVAILABLE, "peer heartbeat observation deadline")
    request = pb.PingRequest()
    target = grpc_target(endpoint)
    transport = channel_for(runtime, target)
    query_window = runtime.ro["limits"]["rpc_query_deadline_ms"] / 1000
    refused = _refused_probe(runtime, target, deadline)
    unreachable = False
    if recovery is None:
        recovery = dict(refreshed=False, refreshed_target=None, fresh_reads=False)
    for attempt in range(2):
        details = ""
        try:
            with transport.borrow() as channel:
                # The forwarder already observed this target's deadline in
                # this logical call. Go directly to the fresh generation.
                if attempt or not (require_fresh and recovery.get("timed_out_target") == target):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise DynError(D.RETRY_UNAVAILABLE, "peer heartbeat observation deadline")
                    runtime.traffic.add("egress", request.ByteSize())
                    probe_timeout = remaining / 2
                    if not recovery["refreshed"] or recovery["refreshed_target"] == target:
                        # Reserve a full fresh Ping and fence/readback only
                        # when this target can still receive a fresh probe.
                        probe_timeout = first_ping_timeout(probe_timeout, remaining, query_window,
                                                           probe_floor_s(runtime))
                    reply = rpc.BackboneStub(channel).Ping(request, timeout=min(
                        probe_timeout if attempt == 0 else remaining,
                        query_window))
                    runtime.traffic.add("ingress", reply.ByteSize())
                    return True
        except grpc.RpcError as exc:
            if exc.code() not in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                # UNIMPLEMENTED is a mount error, never evidence of death.
                raise DynError(D.RETRY_UNAVAILABLE, "peer heartbeat: " + exc.code().name) from None
            details = getattr(exc, "details", lambda: "")()
            if attempt:
                # [DECISION] C-RC2-58.2 campaign clarification: fail closed
                # only on UNKNOWN. A fresh generation refused, failing to reach
                # READY for one full query window, or a READY Ping exceeding
                # its full query deadline satisfies C-RC2-52. Every window is
                # clipped to the ORIGINAL request deadline, never restarted.
                if (exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED and
                        isinstance(details, str) and bool(details)):
                    return False  # Final Ping follows READY and uses the full window.
                if exc.code() == grpc.StatusCode.UNAVAILABLE and (
                        not require_fresh or _connection_refused(exc, target) or
                        (unreachable and isinstance(details, str) and bool(details))):
                    return False
                raise DynError(D.RETRY_UNAVAILABLE, "peer heartbeat response deadline") from None
        try:
            # A cached TRANSIENT_FAILURE cannot authorize a lease fence.
            # Probe an isolated generation with a bounded connection wait;
            # an already refreshed forward uses that same generation.
            if not recovery["refreshed"]:
                recovery["refreshed"] = recovery["fresh_reads"] = True
                connected = transport.refresh(channel, deadline, window=query_window,
                                              observe_failure=True, refused=refused)
                recovery["refreshed_target"] = target
            elif recovery["refreshed_target"] == target:
                if recovery.get("unreachable_target") == target:
                    if not require_fresh or (isinstance(details, str) and bool(details)):
                        return False
                    raise DynError(D.RETRY_UNAVAILABLE, "peer connection outcome unknown") from None
                connected = transport.ready(min(deadline, time.monotonic() + query_window),
                                            observe_failure=True, refused=refused)
            else:
                if require_fresh:
                    raise DynError(D.RETRY_UNAVAILABLE, "peer liveness refresh allowance spent")
                return False  # Candidate selection alone confers no death fence.
            if not connected:
                unreachable = True
                recovery["unreachable_target"] = target
                if not require_fresh:
                    return False
                # Confirm a transport diagnostic after the full failed
                # window (or early refusal); missing diagnostics are UNKNOWN.
        except grpc.FutureTimeoutError:
            if require_fresh:
                raise DynError(D.RETRY_UNAVAILABLE, "peer connection observation deadline") from None
            return False


def next_live(runtime, accepted, deadline, *, exclude=(), recovery=None):
    """Walk the committed projection's canonical order, never configured endpoints."""
    candidates = [relay for relay in accepted.relay_set["entries"]
                  if relay["peer_id"] not in exclude and relay["status"] == "active"
                  and relay["peer_id"] in runtime.voters
                  and runtime.relays[relay["peer_id"]].get("head_signer_certs")]
    if recovery is None:
        recovery = dict(refreshed=False, refreshed_target=None, fresh_reads=False)
    for index, relay in enumerate(candidates):
        peer = relay["peer_id"]
        end = min(deadline, time.monotonic() + max(0, deadline - time.monotonic()) /
                  (len(candidates) - index))
        if peer_alive(runtime, accepted, peer, end, recovery=recovery, require_fresh=False):
            return peer
    raise DynError(D.RETRY_UNAVAILABLE, "no live members candidate in committed projection")


def campaign_turn(runtime):
    # Bootstrap has no accepted head yet. Once published, all contenders use
    # the same projection order; a follower never acquires another service name.
    with runtime._head_lock:
        accepted = runtime.accepted
    if accepted is None:
        return True
    deadline = time.monotonic() + runtime.ro["limits"]["rpc_query_deadline_ms"] / 1000
    return next_live(runtime, accepted, deadline) == runtime.node.peer_id


def recover_route(runtime, observed, accepted, deadline, *, recovery=None):
    """Fence only the failed, immutable members lease, then await T-56.X/T-55.

    [DECISION] C-RC2-52's missing peer heartbeat authorizes early revocation of
    that dedicated service lease. It confers no members authority: existing
    effect guards become false, T-56.X terminalizes the old floor, and T-55
    acquires the successor. Never borrow the dead leader's guard for an effect,
    rewrite its LeaderRecord, revoke participant leases, or synthesize success.
    """
    leader = S.LEADER_RECORD.decode(observed.value)
    peer = leader["principal_peer_id"]
    if peer == runtime.node.peer_id:
        return False
    # [DECISION] C-RC2-58.2: fund the FULL per-call fresh-generation probe from
    # the original client attempt deadline (10 s by default), including
    # fence/readback. Never halve the query window or restart the budget here.
    end = deadline
    if recovery is None:
        recovery = dict(refreshed=False, refreshed_target=None, fresh_reads=False)
    if peer_alive(runtime, accepted, peer, end, recovery=recovery):
        return False  # A slow/refused Heartbeat alone never proves peer death.
    if time.monotonic() >= end:
        raise DynError(D.RETRY_UNAVAILABLE, "members recovery original deadline")
    next_live(runtime, accepted, end, exclude=(peer,), recovery=recovery)
    runtime._assert_relay()
    key = runtime.members_partition.key(S.svc_key("members", runtime.members_partition))
    with runtime.store.request_deadline(end):
        current, _ = runtime.store.get(key)
        if current == observed:
            # Lease IDs are unique. Even if T-56/T-55 races this read, revoking
            # this exact old lease cannot remove a successor's LeaderRecord.
            if observed.lease != int(leader["lease_id"]) or not observed.lease:
                raise DynError(D.RECORD_REJECTED, "members lease binding")
            runtime.store.lease_revoke(observed.lease)
        while not runtime._stop.is_set() and time.monotonic() < end:
            current, _ = runtime.store.get(key)
            if current is not None and current != observed:
                record = S.LEADER_RECORD.decode(current.value)
                if record["principal_peer_id"] == peer:
                    return False  # A new generation requires a fresh observation.
                # The committed T-55 winner is authority even if another
                # candidate won the race. Forwarding re-reads and verifies its
                # endpoint/roles; an aged route does not invalidate its lease.
                if record["principal_peer_id"] != runtime.node.peer_id:
                    return True
                with runtime._lock:
                    if runtime.members_service is not None:
                        return True
            runtime._stop.wait(min(.025, max(0, end - time.monotonic())))
    raise DynError(D.RETRY_UNAVAILABLE, "members successor observation deadline")
