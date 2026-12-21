"""Trainer-side dyn gRPC client: Join, Heartbeat, PullView, Probe (B6.5, B6.3, C-RC2-18).

Every request carries a ``Signed<RpcAuth>`` built by package B's ``RpcSigner``.
Every reply is a ``StatusReply``: a closed DynStatus, ``retry_after_ms`` and a
body. The reply frame itself is unsigned, so it grants no authority here:

* a Join reply body is a control-service-signed ``join-reply`` envelope and is
  accepted only through :func:`verify_join_reply` (signature, schema, effect
  context, subject, and the embedded JoinCertificate through B's TrustStore);
* a Heartbeat reply is advisory; liveness truth is the signed head/TrainerView;
* a PullView body is a relay-signed ``trainer-view`` envelope that the session
  verifies under B3.3.2 before anything uses it.

Transport failures (connection refused, deadline, unavailable stream) raise
:class:`TransportFailure`, a ``DynError`` with ``RETRY_UNAVAILABLE`` that callers
can tell apart from a completed RPC with a nonzero status (B6.3).
"""

from __future__ import annotations

import functools
import ipaddress
import time
from dataclasses import dataclass

from mesh.identity import certificates as C
from mesh.identity.join import JOIN_REPLY_SCHEMA
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import SUCCESS, DynError, DynStatus, RefusalReason, parse_refusal_reason, parse_status

PROTOCOL_VERSION = 1
# B4.5 per-dial bound (10 s); Join and PullView attempts use at most this and the caller's deadline.
MAX_RPC_TIMEOUT_S = 10.0


class TransportFailure(DynError):
    """The RPC did not complete (B6.3: retry the same RpcAuth sequence)."""

    def __init__(self, detail: str = ""):
        super().__init__(DynStatus.RETRY_UNAVAILABLE, detail)


@dataclass(frozen=True)
class RpcReply:
    status: DynStatus
    retry_after_ms: int
    body: bytes
    discarded_body_size: int = 0
    refusal_reason: RefusalReason = RefusalReason.UNSPECIFIED

    @property
    def ok(self) -> bool:
        return self.status in SUCCESS


def reply_from_pb(reply) -> RpcReply:
    """Closed status parse. An unknown numeric status is a failure, never a success.

    [DECISION] An unknown code (B6.3 "unknown numeric values are failures") is
    reported as RECORD_REJECTED: it is a completed RPC whose result cannot be
    classified, so no retry with the same bytes can change it.
    """
    try:
        status = parse_status(int(reply.status))
    except ValueError:
        return RpcReply(DynStatus.RECORD_REJECTED, 0, b"", len(reply.body))
    body = bytes(reply.body)
    if status not in SUCCESS:
        reason = parse_refusal_reason(int(getattr(reply, "refusal_reason", 0)))
        # Keep the original framing observable without exposing refusal payloads.
        return RpcReply(status, int(reply.retry_after_ms), b"", len(body), refusal_reason=reason)
    return RpcReply(status, int(reply.retry_after_ms), body)


def multiaddr_hostport(multiaddr: bytes) -> str:
    """``host:port`` of a TCP endpoint multiaddr (text ``/ip4/a/tcp/p`` or binary).

    [DECISION] RelayRecord endpoints are bstr multiaddrs. The S1 genesis
    registry writes the text form; libp2p writes the binary form. Both are
    accepted for ip4/ip6 + tcp only. DNS, quic, circuit or any trailing
    protocol is RECORD_REJECTED (a trainer dials exactly the signed address).
    """
    if not isinstance(multiaddr, (bytes, bytearray)) or not multiaddr:
        raise DynError(DynStatus.RECORD_REJECTED, "endpoint multiaddr")
    data = bytes(multiaddr)
    if data.startswith(b"/"):
        try:
            parts = data.decode("ascii").split("/")
        except UnicodeDecodeError:
            raise DynError(DynStatus.RECORD_REJECTED, "endpoint multiaddr text") from None
        if len(parts) != 5 or parts[0] != "" or parts[1] not in ("ip4", "ip6") or parts[3] != "tcp":
            raise DynError(DynStatus.RECORD_REJECTED, "endpoint must be /ip4|ip6/<addr>/tcp/<port>")
        try:
            addr = ipaddress.ip_address(parts[2])
            port = int(parts[4], 10)
        except ValueError:
            raise DynError(DynStatus.RECORD_REJECTED, "endpoint address/port") from None
        if (addr.version == 4) != (parts[1] == "ip4") or str(port) != parts[4]:
            raise DynError(DynStatus.RECORD_REJECTED, "endpoint address family/port")
    else:
        code = data[0]
        if code == 0x04 and len(data) == 1 + 4 + 3:
            addr = ipaddress.ip_address(data[1:5])
            rest = data[5:]
        elif code == 0x29 and len(data) == 1 + 16 + 3:
            addr = ipaddress.ip_address(data[1:17])
            rest = data[17:]
        else:
            raise DynError(DynStatus.RECORD_REJECTED, "endpoint must be binary ip4|ip6 + tcp")
        if rest[0] != 0x06:
            raise DynError(DynStatus.RECORD_REJECTED, "endpoint transport must be tcp")
        port = int.from_bytes(rest[1:3], "big")
    if not 1 <= port <= 65535:
        raise DynError(DynStatus.RECORD_REJECTED, "endpoint port")
    host = f"[{addr}]" if addr.version == 6 else str(addr)
    return f"{host}:{port}"


class DynRpcClient:
    """One relay's dyn services over plaintext gRPC (C-RC2-18: application-signed payloads)."""

    def __init__(self, endpoint: str, *, connect_deadline_ms: int | None = None, extra_options=()):
        import grpc

        from mesh.runtime.backbone import dyn_pb2_grpc
        from mesh.runtime.backbone.tls import make_grpc_channel

        self.endpoint = endpoint
        self._grpc = grpc
        options = [
            # C-RC2-58.3: returned relays must reconnect in seconds, not minutes.
            ("grpc.initial_reconnect_backoff_ms", 250),
            ("grpc.min_reconnect_backoff_ms", 250),
            ("grpc.max_reconnect_backoff_ms", 5000),
        ]
        if connect_deadline_ms is not None:
            # The library takes the time ONE connection attempt is given from the "min" value above and
            # the wait between attempts from the other two: the sealed connection deadline replaces only
            # the first (relay_tier_policy.wide_area, mesh/control/wide_area.py). A refused connection is
            # still tried again after 250 ms.
            options[1] = ("grpc.min_reconnect_backoff_ms", int(connect_deadline_ms))
        options.extend(extra_options)       # the run's sealed keepalive (relay_tier_policy.wide_area), if any
        self._channel = make_grpc_channel(endpoint, options=options)
        self._join = dyn_pb2_grpc.DynJoinStub(self._channel)
        self._session = dyn_pb2_grpc.DynSessionStub(self._channel)
        self._probe = dyn_pb2_grpc.DynProbeStub(self._channel)
        read_stub = getattr(dyn_pb2_grpc, 'DynReadStub', None)
        self._read = read_stub(self._channel) if read_stub is not None else None

    def close(self) -> None:
        self._channel.close()

    @property
    def channel(self):
        """This client's channel: a caller may put another service's stub on it (one connection per relay)."""
        return self._channel

    def wait_ready(self, timeout_s: float) -> bool:
        """Start connecting now and wait at most ``timeout_s`` for the connection (true when it is up)."""
        future = self._grpc.channel_ready_future(self._channel)
        try:
            future.result(timeout=max(0.0, float(timeout_s)))
            return True
        except self._grpc.FutureTimeoutError:
            return False
        finally:
            future.cancel()

    def _call(self, method, message, timeout_s: float, cancel=None) -> RpcReply:
        """One unary call bounded by ``timeout_s``; ``cancel`` aborts the in-flight RPC (P1-4)."""
        if timeout_s <= 0:
            raise TransportFailure("no time left for the RPC")
        if cancel is not None and cancel.is_set():
            raise TransportFailure("cancelled")
        grpc = self._grpc
        future = method.future(message, timeout=timeout_s)
        while True:
            try:
                return reply_from_pb(future.result(timeout=0.05))
            except grpc.FutureTimeoutError:
                if cancel is not None and cancel.is_set():
                    future.cancel()
                    raise TransportFailure(f"{self.endpoint}: cancelled") from None
            except grpc.FutureCancelledError:
                raise TransportFailure(f"{self.endpoint}: cancelled") from None
            except grpc.RpcError as exc:
                code = exc.code() if hasattr(exc, "code") else None
                raise TransportFailure(f"{self.endpoint}: {getattr(code, 'name', code)}") from None

    def join(self, signed_rpc_auth: bytes, join_request: bytes, join_token: bytes, *, timeout_s: float,
             cancel=None) -> RpcReply:
        from mesh.runtime.backbone import dyn_pb2 as pb

        msg = pb.JoinReq(signed_rpc_auth=signed_rpc_auth, protocol_version=PROTOCOL_VERSION,
                         join_request=join_request, join_token=join_token)
        return self._call(self._join.Join, msg, timeout_s, cancel)

    def heartbeat(self, signed_rpc_auth: bytes, body: bytes, *, timeout_s: float, cancel=None) -> RpcReply:
        return self._rpc(self._session.Heartbeat, signed_rpc_auth, body, timeout_s, cancel)

    def pull_view(self, signed_rpc_auth: bytes, body: bytes, *, timeout_s: float, cancel=None) -> RpcReply:
        return self._rpc(self._session.PullView, signed_rpc_auth, body, timeout_s, cancel)

    def read(self, signed_rpc_auth: bytes, body: bytes, *, timeout_s: float, cancel=None) -> RpcReply:
        """READ-CLIENT, using only the schema-generated descriptor when installed."""
        if self._read is None:
            raise DynError(DynStatus.RETRY_UNAVAILABLE, 'READ-RPC schema mount unavailable')
        return self._rpc(self._read.Get, signed_rpc_auth, body, timeout_s, cancel)

    def probe(self, signed_rpc_auth: bytes, *, timeout_s: float, cancel=None) -> RpcReply:
        return self._rpc(self._probe.Probe, signed_rpc_auth, b"", timeout_s, cancel)

    def _rpc(self, method, signed_rpc_auth: bytes, body: bytes, timeout_s: float, cancel) -> RpcReply:
        from mesh.runtime.backbone import dyn_pb2 as pb

        msg = pb.Rpc(signed_rpc_auth=signed_rpc_auth, protocol_version=PROTOCOL_VERSION, body=body)
        return self._call(method, msg, timeout_s, cancel)


def client_factory(run_object):
    """The relay client class for a run: ``DynRpcClient`` itself unless the run seals a connection deadline
    (relay_tier_policy.wide_area.connect_deadline_ms), in which case every client is built with it."""
    from mesh.control import wide_area

    deadline_ms = wide_area.value(run_object, "connect_deadline_ms")
    keepalive = wide_area.keepalive_options(run_object)
    if deadline_ms is None and not keepalive:
        return DynRpcClient
    return functools.partial(DynRpcClient, connect_deadline_ms=deadline_ms, extra_options=tuple(keepalive))


def join_preimage(join_request: bytes, join_token: bytes) -> bytes:
    """B6.5.1 JoinReq hash input: canonical ``{join_request, join_token}``."""
    return cbor.encode({"join_request": join_request, "join_token": join_token})


def pull_view_body(participant_id: str) -> bytes:
    """PullView request map (R0's closed ``{v: 1, participant_id}``)."""
    return cbor.encode({"v": 1, "participant_id": participant_id})


@dataclass(frozen=True)
class JoinOutcome:
    reply: dict
    certificate: dict
    reply_envelope: bytes


def verify_join_reply(reply_env: bytes, *, control_pubkey: bytes, trust: C.TrustStore, binding: dict,
                      participant_id: str, node_pubkey: bytes, launch_generation: int,
                      capacity_classes: set[str], fenced: set[tuple[str, int]]) -> JoinOutcome:
    """Authority of a Join is the control-service-signed reply and JoinCertificate (C-RC2-18).

    Fails closed with one DynStatus. The unsigned StatusReply around it is not trusted.
    """
    v = envelope.verify("join-reply", reply_env, control_pubkey)
    body = v.body
    C.schema(body, JOIN_REPLY_SCHEMA)
    if any(body[k] != binding[k] for k in ("run_genesis_id", "run_id", "lineage_id")):
        raise DynError(DynStatus.WRONG_RUN, "join reply is for another run")
    if body["participant_id"] != participant_id:
        raise DynError(DynStatus.RECORD_REJECTED, "join reply names another participant")
    if body["launch_generation"] != launch_generation:
        raise DynError(DynStatus.RECORD_REJECTED, "join reply binds another launch generation")
    if body["incarnation"] < 1 or body["composer_count"] < 1:
        raise DynError(DynStatus.RECORD_REJECTED, "join reply incarnation/composers")
    if not ids.is_cid(body["head_cid"]):
        raise DynError(DynStatus.RECORD_REJECTED, "join reply head cid")
    cert = trust.verify_join_certificate(body["join_cert"], node_pubkey=node_pubkey,
                                         incarnation=body["incarnation"],
                                         capacity_classes=set(capacity_classes), fenced=set(fenced))
    if cert.body["participant_id"] != participant_id or cert.body["peer_id"] != ids.peer_id(node_pubkey):
        raise DynError(DynStatus.CERT_INVALID, "JoinCertificate subject")
    return JoinOutcome(body, cert.body, bytes(reply_env))


def now_ms() -> int:
    return time.time_ns() // 1_000_000
