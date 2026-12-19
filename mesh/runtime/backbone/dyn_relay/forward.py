"""INV-2 relay-to-relay forwarding preserves the trainer's original signed RPC."""

from __future__ import annotations

import ipaddress
import time
from contextlib import nullcontext

import grpc

from mesh.control import schema as S
from mesh.wire import cbor, envelope
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

from .. import dyn_pb2, dyn_pb2_grpc
from ..dyn_service import HandlerResult


def grpc_target(endpoint):
    """Decode a service-tagged TCP multiaddr; never infer another service port."""
    if (
        endpoint["family"] not in ("public", "backend")
        or endpoint["service"] != "bulk"
        or endpoint["transport"] not in ("tcp", "tls")
    ):
        raise DynError(D.RECORD_REJECTED, "unsupported bulk gRPC endpoint")
    try:
        raw = endpoint["multiaddr"]
        if raw[:1] in (b"\x04", b"\x29"):
            size = 4 if raw[0] == 4 else 16
            if len(raw) != size + 4 or raw[1 + size] != 6:
                raise ValueError
            host = str(ipaddress.ip_address(raw[1:1 + size]))
            port = int.from_bytes(raw[-2:], "big")
            if not port:
                raise ValueError
            return f"[{host}]:{port}" if size == 16 else f"{host}:{port}"
        parts = raw.decode("ascii").split("/")
        if (
            len(parts) != 5
            or parts[0]
            or parts[1] not in ("ip4", "ip6", "dns", "dns4", "dns6")
            or parts[3] != "tcp"
        ):
            raise ValueError
        host, port = parts[2], int(parts[4])
        if not 1 <= port <= 65535 or not host:
            raise ValueError
        if parts[1] in ("ip4", "ip6"):
            address = ipaddress.ip_address(host)
            if address.version != int(parts[1][-1]):
                raise ValueError
        return f"[{host}]:{port}" if parts[1] == "ip6" else f"{host}:{port}"
    except (UnicodeError, ValueError):
        raise DynError(D.RECORD_REJECTED, "invalid bulk multiaddr") from None


def select_bulk_endpoint(local, remote, *, configured_network_ids):
    """B3.2.4: intersect configured AND advertised IDs for this service only."""
    S.RELAY_RECORD.validate(local)
    S.RELAY_RECORD.validate(remote)

    def advertised(record):
        return {
            e["backend_network_id"]
            for e in record.get("backend_endpoints", [])
            if e["service"] == "bulk"
        }

    common = (
        set(configured_network_ids)
        & set(local["configured_backend_network_ids"])
        & set(remote["configured_backend_network_ids"])
        & advertised(local)
        & advertised(remote)
    )
    if common:
        network = cbor.sorted_set(list(common))[0]
        choices = [
            e
            for e in remote.get("backend_endpoints", [])
            if e["service"] == "bulk"
            and e["backend_network_id"] == network
            and e["transport"] in ("tcp", "tls")
        ]
        if not choices:
            raise DynError(
                D.BACKEND_DIAL_FORBIDDEN,
                "shared backend has no supported gRPC endpoint",
            )
        return choices[0]
    choices = [
        e
        for e in remote["public_endpoints"]
        if e["service"] == "bulk" and e["transport"] in ("tcp", "tls")
    ]
    if not choices:
        raise DynError(D.RETRY_UNAVAILABLE, "no public bulk endpoint")
    return choices[0]


class PassiveFailures:
    """B5.2.1 transport/timeout window: 30 continuous seconds, >=3 failures."""

    def __init__(self):
        self.since = None
        self.count = 0

    def failed(self, now):
        if self.since is None:
            self.since = now
        self.count += 1

    def succeeded(self):
        self.since = None
        self.count = 0

    def public_allowed(self, now):
        return self.since is not None and self.count >= 3 and now - self.since >= 30


def verify_roles(runtime, *entries):
    for entry in entries:
        data = runtime.sink.required_get(entry["role_cert_cid"])
        if data is None:
            raise DynError(D.CERT_INVALID)
        role = envelope.open_envelope(data)["_body"]
        runtime.trust.verify_role(
            data, node_pubkey=role["subject_pubkey"],
            handshake_peer_id=entry["peer_id"], role="relay",
        )


def forward_cpu_candidate(runtime,ctx,body,name):
    """Reach the original FAA producer using the SAME authenticated query.

    T55 selects a transport destination only. The recipient still repeats
    its original RPC/caller/package/current-source checks; no routing hint
    supplies candidate, admission, durability or commit authority.
    """
    from mesh.runtime.committed_reads import ReadBudget
    deadline=ctx.deadline
    inherited=getattr(getattr(runtime.store,'_local',None),'deadline',None)
    if inherited is not None:deadline=min(deadline,inherited)
    budget=ReadBudget(deadline,ctx.cancel)
    with runtime.store.request_deadline(deadline),budget.locked(runtime._head_lock):
        budget.check()
        partition=runtime.services_partition
        row,_=runtime.store.get(partition.key(S.svc_key('faa-'+name,partition)))
        if row is None:raise DynError(D.RETRY_NOT_LEADER,'original FAA producer unavailable')
        leader=S.LEADER_RECORD.decode(row.value)
        if ((leader['service'],leader['partition'])!=('faa-'+name,partition.partition)
                or row.lease<=0 or str(row.lease)!=leader['lease_id']):
            raise DynError(D.REFUSED_BINDING,'FAA producer route differs from original T55')
        peer=leader['principal_peer_id']
        if peer==runtime.node.peer_id:return None
        accepted=runtime.current_head()
        entries={entry['peer_id']:entry for entry in accepted.relay_set['entries']}
        if peer not in entries or runtime.node.peer_id not in entries:
            raise DynError(D.NOT_IN_RELAY_SET)
        local,remote=entries[runtime.node.peer_id],entries[peer]
        endpoint=select_bulk_endpoint(local,remote,configured_network_ids=runtime.config.backend_network_ids)
        verify_roles(runtime,local,remote)
        with runtime._lock:
            state=runtime._forward_paths.setdefault(peer,PassiveFailures())
            if endpoint['family']=='backend' and state.public_allowed(time.monotonic()):
                public=[e for e in remote['public_endpoints']
                    if e['service']=='bulk' and e['transport'] in ('tcp','tls')]
                if not public:raise DynError(D.RETRY_UNAVAILABLE,'forward public fallback unavailable')
                endpoint=public[0]
        budget.check()
    request=dyn_pb2.Rpc(signed_rpc_auth=ctx.auth.signed_rpc_auth,
        protocol_version=ctx.protocol_version,body=body)
    from .failover import channel_for
    transport=channel_for(runtime,grpc_target(endpoint))
    try:
        with transport.borrow() as channel:
            budget.check()
            runtime.traffic.add('egress',request.ByteSize())
            pending=dyn_pb2_grpc.DynPublicationStub(channel).Ack.future(request,
                timeout=deadline-time.monotonic())
            try:
                while True:
                    budget.check()
                    if runtime._stop.is_set():raise DynError(D.RETRY_UNAVAILABLE,'forward runtime stopped')
                    try:reply=pending.result(timeout=min(.02,max(0,deadline-time.monotonic())))
                    except grpc.FutureTimeoutError:continue
                    break
            finally:pending.cancel()
        runtime.traffic.add('ingress',reply.ByteSize())
        budget.check()
        if endpoint['family']=='backend':
            with runtime._lock:state.succeeded()
        return HandlerResult(reply.status,reply.body,reply.retry_after_ms)
    except grpc.RpcError as exc:
        if endpoint['family']=='backend':
            with runtime._lock:state.failed(time.monotonic())
        raise DynError(D.RETRY_UNAVAILABLE,'candidate forward transport: '+exc.code().name) from None


def forward_members(runtime, ctx, method, body):
    trace = getattr(runtime, "trace", None)
    scope = trace.stage("forward", participant=ctx.participant_id,
                        sequence=ctx.sequence, method=method,
                        deadline=ctx.deadline) if trace is not None and trace.fd is not None else nullcontext({})
    with scope as row:
        recovery = dict(refreshed=False, refreshed_target=None, fresh_reads=False, route_recovered=False,
                        pending=None, deadline=ctx.deadline if method == "Heartbeat" else min(
            ctx.deadline, time.monotonic() + runtime.ro["limits"]["rpc_query_deadline_ms"] / 1000))
        for attempt in range(3):
            try:
                route_scope = (runtime.store.request_deadline(recovery["deadline"])
                               if method == "PullView" else nullcontext())
                with route_scope:
                    result = _forward_members(runtime, ctx, method, body, row, recovery)
            except DynError as exc:
                if exc.status != D.RETRY_UNAVAILABLE or not _retry_heartbeat(runtime, ctx, method, attempt):
                    raise
            else:
                if result.status != D.RETRY_UNAVAILABLE or not _retry_heartbeat(
                    runtime, ctx, method, attempt, result.retry_after_ms
                ):
                    return result
            # [DECISION] At most two paced recovery attempts reuse the SAME
            # signed bytes and deadline. Re-read leader/RelaySet/role authority
            # each time; A2 receipts resolve a possibly committed first send.
            # Backpressure and permanent refusals never enter this path.
            row["recovery_attempts"] = attempt + 1


def _retry_heartbeat(runtime, ctx, method, attempt, retry_after_ms=0):
    if method != "Heartbeat" or attempt >= 2 or runtime._stop.is_set():
        return False
    # Honor the leader's pacing advice in full or return its refusal unchanged
    # if the original caller budget cannot accommodate it.
    delay = max(0.025 * (attempt + 1), retry_after_ms / 1000)
    if ctx.deadline - time.monotonic() <= delay:
        return False
    return not runtime._stop.wait(delay)


def _view_head(runtime, budget):
    with budget.locked(runtime._head_lock), runtime.store.request_deadline(budget.deadline):
        head = runtime.current_head()
        budget.check()
        return head


def _verify_forwarded_view(runtime, budget, ctx, peer, raw):
    from mesh.participant.session import verify_trainer_view

    accepted = _view_head(runtime, budget)

    def fetch(cid):
        budget.check()
        return runtime.sink.required_get(cid)

    # Snapshot and policy bytes are immutable under the accepted head CID.
    # A successor can publish while these files and the relay signature verify.
    with cbor.decoding_scope():
        verify_trainer_view(raw, relay_peer_id=peer, accepted=accepted, fetch=fetch,
                            participant_id=ctx.participant_id, incarnation=ctx.incarnation)
    if _view_head(runtime, budget).head_cid != accepted.head_cid:
        raise DynError(D.HEAD_BELOW_FLOOR, "forwarded view overtaken during verification")


def _forward_members(runtime, ctx, method, body, trace, recovery):
    # C-RC2-18: S1 uses trainer dyn gRPC with end-to-end signed payloads.
    # The committing members leader owns liveness; no relay metadata is added.
    remaining = ctx.deadline - time.monotonic()
    if remaining <= 0:
        raise DynError(D.REFUSED_DEADLINE)
    route_deadline = recovery["deadline"]
    view_budget = None
    if method == "PullView":
        from mesh.runtime.committed_reads import ReadBudget
        inherited = getattr(getattr(runtime.store, "_local", None), "deadline", None)
        if inherited is not None:
            route_deadline = min(route_deadline, inherited)
        view_budget = ReadBudget(route_deadline, getattr(ctx, "cancel", None))
        view_budget.check()
    # Relays without a signing key still route from the members partition leader.
    def read(key):
        projection = getattr(runtime, "heartbeat_projection", None)
        fetch = lambda: runtime.store.get(key)
        if method == "Heartbeat" and projection is not None and not recovery["fresh_reads"]:
            return projection.read(("route", key), fetch)
        return fetch()

    leader_key = runtime.members_partition.key(S.svc_key("members", runtime.members_partition))
    while True:
        row, _ = read(leader_key)
        peer = S.LEADER_RECORD.decode(row.value)["principal_peer_id"] if row else None
        if peer is not None and peer != runtime.node.peer_id:
            break
        if peer == runtime.node.peer_id and method in ("Heartbeat","PullView") and getattr(runtime, "members_service", None) is not None:
            return runtime.heartbeat(ctx, body) if method == 'Heartbeat' else runtime.pull_view(ctx,body)
        # C-RC2-52: concurrent requests may arrive between the lease fence and
        # T-55, or between T-55 and local service installation. Keep their
        # original budgets instead of exposing an avoidable all-relay refusal.
        remaining = route_deadline - time.monotonic()
        if method != "Heartbeat" or remaining <= 0 or runtime._stop.wait(min(.025, remaining)):
            raise DynError(D.RETRY_NOT_LEADER)
    leader_row = row
    trace["leader"] = peer.hex()
    row, _ = read(
        S.Partition(runtime.binding["run_id"], "relays").key("relay/" + peer.hex())
    )
    if row is None:
        raise DynError(D.NOT_IN_RELAY_SET)
    relay = S.RELAY_RECORD.decode(row.value)
    if relay["status"] != "active":
        raise DynError(D.NOT_IN_RELAY_SET)
    # Membership and endpoint bytes must be committed in the accepted RelaySet.
    accepted = _view_head(runtime, view_budget) if view_budget else runtime.current_head()
    if relay not in accepted.relay_set["entries"]:
        raise DynError(D.RETRY_UNAVAILABLE, "leader endpoint not yet published")
    local = next(
        (
            r
            for r in accepted.relay_set["entries"]
            if r["peer_id"] == runtime.node.peer_id
        ),
        None,
    )
    if local is None:
        raise DynError(D.NOT_IN_RELAY_SET)
    endpoint = select_bulk_endpoint(
        local, relay, configured_network_ids=runtime.config.backend_network_ids
    )
    verify_roles(runtime, local, relay)
    with runtime._lock:
        state = runtime._forward_paths.setdefault(peer, PassiveFailures())
        if endpoint["family"] == "backend" and state.public_allowed(time.monotonic()):
            choices = [
                e
                for e in relay["public_endpoints"]
                if e["service"] == "bulk" and e["transport"] in ("tcp", "tls")
            ]
            if not choices:
                raise DynError(D.RETRY_UNAVAILABLE, "forward public fallback unavailable")
            endpoint = choices[0]
    if method == "Join":
        parts = cbor.decode(body)
        request = dyn_pb2.JoinReq(
            signed_rpc_auth=ctx.auth.signed_rpc_auth,
            protocol_version=ctx.protocol_version,
            join_request=parts["join_request"],
            join_token=parts["join_token"],
        )

        def invoke(channel, timeout):
            return dyn_pb2_grpc.DynJoinStub(channel).Join(request, timeout=timeout)
    elif method in ("Heartbeat","PullView"):
        request = dyn_pb2.Rpc(
            signed_rpc_auth=ctx.auth.signed_rpc_auth,
            protocol_version=ctx.protocol_version,
            body=body,
        )

        def invoke(channel, timeout):
            call = getattr(dyn_pb2_grpc.DynSessionStub(channel), method)
            if view_budget is None:
                return call(request, timeout=timeout)
            view_budget.check()
            pending = call.future(request, timeout=min(timeout, view_budget.deadline - time.monotonic()))
            try:
                while True:
                    view_budget.check()
                    try:
                        return pending.result(timeout=.02)
                    except grpc.FutureTimeoutError:
                        continue
            finally:
                pending.cancel()
    else:
        raise DynError(D.RECORD_REJECTED)
    # A public fallback is attempted at most once, with the SAME signed request.
    for attempt in range(2):
        try:
            remaining = ctx.deadline - time.monotonic()
            if remaining <= 0:
                raise DynError(D.RETRY_UNAVAILABLE, "forward deadline before send")
            target = grpc_target(endpoint)
            from .failover import channel_for, _refused_probe
            transport = channel_for(runtime, target)
            # C-RC2-52: reserve the original heartbeat budget for a live
            # successor instead of spending T_hb_max on a dead peer.
            cap = (
                min(runtime.ro["timing"]["T_hb_max"],
                    runtime.ro["limits"]["rpc_submit_deadline_ms"],
                    runtime.ro["limits"]["rpc_query_deadline_ms"] / 2) / 1000
                if method == "Heartbeat" else runtime.ro['limits']['rpc_query_deadline_ms']/1000
                if method == 'PullView' else 10
            )
            trace.update(target=target, remaining_s=remaining, query_cap_s=cap)
            recorder = getattr(runtime, "trace", None)
            scope = recorder.stage("forward.rpc", target=target, method=method) if recorder else nullcontext({})
            with scope as span:
                pending = recovery["pending"]
                if pending is not None:
                    recovery["pending"] = None
                    # Authority was freshly read and verified above. If the
                    # leader moved, isolate its current target instead.
                    with transport.borrow() as channel:
                        failed = pending[1] if pending[0] == target else channel
                    # C-RC2-58.2: a full query window from the original heartbeat
                    # budget, not the shorter ordinary forward-send cap.
                    connected = transport.refresh(failed, route_deadline,
                        window=runtime.ro["limits"]["rpc_query_deadline_ms"] / 1000,
                        observe_failure=True, refused=_refused_probe(runtime, target, route_deadline))
                    recovery["refreshed_target"] = target
                    trace["channel_refresh"] = target
                    if not connected:
                        recovery["unreachable_target"] = target
                        # Enter the ordinary missing-peer path, with proof from
                        # this isolated connection attempt and no second refresh.
                        from .failover import recover_route
                        if method == "Heartbeat" and recover_route(
                                runtime, leader_row, accepted, route_deadline, recovery=recovery):
                            recovery["fresh_reads"] = True
                            recovery["route_recovered"] = True
                            return _forward_members(runtime, ctx, method, body, trace, recovery)
                        raise DynError(D.RETRY_UNAVAILABLE, "forward isolated connection unavailable")
                    # Connectivity is not authority. A lease/leader may have
                    # changed while dialing; route again from its committed row.
                    current, _ = runtime.store.get(leader_key)
                    if current != leader_row:
                        recovery["route_recovered"] = True
                        return _forward_members(runtime, ctx, method, body, trace, recovery)
                elif recovery["route_recovered"] and recovery["refreshed_target"] != target:
                    # The one generation refresh may have observed the dead
                    # predecessor. Let the committed winner's bounded channel
                    # reconnect using the ORIGINAL remaining heartbeat budget,
                    # without a second generation or a lease fence on this route.
                    transport.ready(ctx.deadline)
                    current, _ = runtime.store.get(leader_key)
                    if current != leader_row:
                        return _forward_members(runtime, ctx, method, body, trace, recovery)
                with transport.borrow() as channel:
                    remaining = ctx.deadline - time.monotonic()
                    if remaining <= 0:
                        raise DynError(D.RETRY_UNAVAILABLE, "forward deadline before send")
                    runtime.traffic.add("egress", request.ByteSize())
                    reply = invoke(channel, min(remaining, cap))
                span["status"] = int(reply.status)
            trace["status"] = int(reply.status)
            runtime.traffic.add("ingress", reply.ByteSize())
            if endpoint["family"] == "backend":
                with runtime._lock:
                    state.succeeded()
            if method == 'PullView' and reply.status == int(D.OK):
                _verify_forwarded_view(runtime, view_budget, ctx, peer, reply.body)
            return HandlerResult(reply.status, reply.body, reply.retry_after_ms)
        except (grpc.RpcError, grpc.FutureTimeoutError) as exc:
            code = exc.code() if isinstance(exc, grpc.RpcError) else grpc.StatusCode.UNAVAILABLE
            trace["transport"] = code.name
            if endpoint["family"] == "backend":
                with runtime._lock:
                    state.failed(time.monotonic())
            if code == grpc.StatusCode.UNAVAILABLE and not recovery["refreshed"]:
                # ONE refresh for the entire logical call, including paced
                # Heartbeat retries. Re-read committed authority/endpoint and
                # rebuild only the transport; signed bytes/deadline stay exact.
                recovery["refreshed"] = True
                recovery["fresh_reads"] = True
                recovery["pending"] = (target, channel)
                return _forward_members(runtime, ctx, method, body, trace, recovery)
            if endpoint["family"] == "backend":
                with runtime._lock:
                    fallback = state.public_allowed(time.monotonic())
                if fallback and attempt == 0:
                    choices = [
                        e
                        for e in relay["public_endpoints"]
                        if e["service"] == "bulk" and e["transport"] in ("tcp", "tls")
                    ]
                    if choices:
                        endpoint = choices[0]
                        continue
            # An effect can have committed despite transport loss. Exact retry is
            # resolved by A2's durable receipt, never by a synthesized OK reply.
            if method == "Heartbeat" and code in (
                    grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                from .failover import recover_route
                if code == grpc.StatusCode.DEADLINE_EXCEEDED:
                    recovery["timed_out_target"] = target
                recovery["fresh_reads"] = True
                if recover_route(runtime, leader_row, accepted, route_deadline,
                                 recovery=recovery):
                    recovery["fresh_reads"] = True
                    recovery["route_recovered"] = True
                    trace["peer_failover"] = peer.hex()
                    return _forward_members(runtime, ctx, method, body, trace, recovery)
            raise DynError(D.RETRY_UNAVAILABLE, "forward transport: " + code.name) from None
