"""Trainer-side backbone client. The only WAN code a GPU node runs.

Outbound only
-------------
Every RPC here is opened BY the trainer. Nothing in this module binds a
socket, and `assert_no_inbound_listeners()` is called at construction to keep
it that way -- GPU nodes sit behind NAT and inbound firewalls, so a design
that quietly reintroduced a listener would work in a lab and fail on
permissionless hardware.

Two surfaces, one transport
---------------------------
`BackboneCollective` implements `all_reduce_mean(tensor, *, weight,
round_key)`, which is exactly the interface `TreeMeanPlane` and
`TreeSharedBasisLowRankPlane` already consume -- so every plane keeps its
windows, fragments, error feedback, low-rank basis, drain and checkpoint
logic unchanged. Only where the bytes go changes.

`BackboneExpertMesh` implements the controller-facing mesh surface
(`send_evidence`, `send_evidence_batch`, `send_state`, `attach_controller`,
...) on top of the backbone mailbox. The difference that matters: a send
completes when the BACKBONE has durably stored the item, not when every
destination composer has acknowledged over gossip. One ack instead of N.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

from collections import deque
import logging
import os
import re
import secrets
import threading
import json
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mesh.runtime.backbone.dyn_handlers.publication import PublicationReader

import grpc
import torch

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.aggregate import decode_payload, encode_payload
from mesh.runtime.backbone import evl_transport as _evlt
from mesh.runtime.backbone.mailbox_homes import MailboxHomes
from mesh.runtime.backbone.shm_index import ShmDirIndex
from mesh.runtime.backbone.outage import (
    OutageClock,
    OutageRetry,
    backoff_delay,
    classify_relay_nack,
    is_drop_nack,
    is_transient_nack,
    is_transient_rpc_error,
    rpc_details,
    rpc_status_name,
)
from mesh.runtime.fabric.digest import contrib_digest, inclusion_of
from mesh.runtime.active_assignment import physical_owner, publishing_owner


def _to_wire(tensor: torch.Tensor, dtype: str) -> bytes:
    """torch -> wire. The backbone is numpy-only, so conversion happens here."""
    return encode_payload(
        tensor.detach().to("cpu", torch.float32).contiguous().numpy(), dtype
    )


def _from_wire(payload: bytes, dtype: str) -> torch.Tensor:
    """wire -> torch, via the same numpy codec the backbone uses."""
    return torch.from_numpy(decode_payload(payload, dtype).copy())

logger = logging.getLogger(__name__)

_MAX_MESSAGE = 256 * 1024 * 1024
_CHUNK = 4 * 1024 * 1024


def faa_version_request(signer, selector, *, deadline=None):
    """One canonical Get preimage shared with E's schema-dispatched handler."""
    from mesh.control import schema as S
    from mesh.runtime.backbone import dyn_pb2
    from mesh.wire import envelope
    if selector.get('kind') == 'faa-version-page':
        from mesh.runtime.native_faa_pages import page_selection
        from mesh.wire import cbor
        page_selection(selector)
        raw = cbor.encode(selector)
    else:
        raw = S.FAA_VERSION_GET.encode(selector)
    signed = signer.sign('Get', raw, **({} if deadline is None else dict(deadline=deadline)))
    version = envelope.open_envelope(signed)['_body']['protocol_version']
    return dyn_pb2.Rpc(signed_rpc_auth=signed, protocol_version=version, body=raw)


def fetch_faa_version_exact(stub, request, *, deadline, verify_state, cancel=None):
    """Read exact bytes under the ORIGINAL budget, before any model install.

    verify_state is the participant's certified accepted-source verifier. This
    transport performs no installation and never substitutes a latest(name) read.
    Retry by passing the identical request and deadline.
    """
    from mesh.control import schema as S
    from mesh.wire import cbor, envelope, ids
    from mesh.wire.status import DynError, DynStatus as D
    from mesh.runtime.backbone.dyn_handlers.publication import require
    query = cbor.decode(request.body)
    page = type(query) is dict and query.get('kind') == 'faa-version-page'
    if page:
        from mesh.runtime.native_faa_pages import page_selection
        selector = page_selection(query)
    else:
        selector = S.FAA_VERSION_GET.validate(query)
    require(callable(verify_state) and time.monotonic() < deadline, D.REFUSED_DEADLINE)
    call = stub.Get(request, timeout=deadline-time.monotonic())
    frames = []
    try:
        for frame in call:
            require(time.monotonic() < deadline and not (cancel is not None and cancel.is_set()), D.REFUSED_DEADLINE)
            require(len(frames) < 2 and len(frame.payload) <= 1 << 20, D.REFUSED_LIMIT)
            frames.append(frame.payload)
        metadata = dict(call.trailing_metadata() or ())
        status = int(metadata.get('dyn-status', D.RETRY_UNAVAILABLE))
        require(status == D.OK, D(status))
    except grpc.RpcError:
        raise DynError(D.RETRY_UNAVAILABLE, 'FAA exact Get unavailable') from None
    finally:
        call.cancel()
    require(len(frames) == 2, D.REFUSED_RECEIPT)
    header = cbor.decode(frames[0])
    require(type(header) is dict and set(header) == {'record', 'revision', 'metadata'}, D.RECORD_REJECTED)
    verified = verify_state(header['metadata'], deadline=deadline)
    require(isinstance(verified, envelope.Verified), D.REFUSED_SIGNATURE)
    body = S.FAA_STATE_METADATA.validate(verified.body)
    require(S.binding_of(body) == S.binding_of(selector), D.WRONG_RUN)
    require(all(body[k] == selector[k] for k in
        ('name', 'term', 'version', 'round', 'cohort_digest', 'proposal_cid', 'proposal_digest')), D.REFUSED_BINDING)
    if page:
        require(ids.cid(frames[1]) == query['page_cid'], D.REFUSED_DIGEST)
    else:
        require(ids.cid(frames[1]) == body['state_cid'] and ids.sha256(frames[1]) == body['state_digest'], D.REFUSED_DIGEST)
    require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
    return header, frames[1]
# Mirrors server._FANOUT_ALL_SLOT: "every registered composer but the sender".
_FANOUT_ALL_SLOT = 1_000_000 - 1
# Governor heartbeats ride a dedicated pub/sub topic (own cursor, nobody
# acks) so they cannot sit behind evidence/state HOL in the composer
# mailbox. The 2026-08-14 C=32 resume had box-B free-run ~110 steps ahead
# with reason=no_data while A/C/D braked each other -- the mailbox poller
# was draining 32-wide evidence pages and heartbeats never arrived fresh.
_STEP_HEARTBEAT_TOPIC = "step_heartbeat"
_PUBSUB_PAGE = 256
_PUBSUB_MAX_DRAIN_PAGES = 64


class CommittedResultEvicted(ValueError):
    """A round WAS committed but its bytes are past the server retention
    window -- only the durable terminal marker remains (store.py keeps
    "expired" markers for the csrda AND gdn2c lanes instead of bare row
    deletion; gridlock defect #6).

    Deliberately a ValueError subclass: the canonical mirror's
    deterministic-verdict lane (the gen-15 lockstep-miss fix) already maps
    every ValueError from classification to a fleet-lockstep miss -- the
    marker is durable server state, so every box reads the same verdict
    and settles the same miss (EF re-offers, ledger blocks a late
    re-apply). The alternative -- NOT_READY forever -- held a slow box's
    proven-commit heads eternally (C=24 box-B, step 230: pending=45, 602s
    of zero settlement)."""


class BackboneError(RuntimeError):
    pass


class BackboneRefused(BackboneError):
    """Relay NACK on PublishState (terminal for that frame).

    Distinct from retry exhaustion, which stays a bare ``BackboneError``
    (``PublishState failed after retries: ...``). Typical ``ack.error``
    values: ownership_fenced, term_regression, evl_unsupported_kind,
    stale_generation.
    """


class BackboneOutage(BackboneError):
    """The relay stayed unreachable (UNAVAILABLE / DEADLINE_EXCEEDED /
    connection refused, or a boot/shutdown-only NACK) past the outage
    budget (``MESH_BACKBONE_OUTAGE_BUDGET_S``, default 600 s).

    Distinct from ``BackboneRefused`` (a verdict from a live relay). Every
    training-thread caller treats it like retry exhaustion: the drain keeps
    its frame, the publishers requeue, nobody exits. Message prefixes are
    unchanged from the pre-2026-09-20 exhaustion strings for greps.
    """


def should_register_plane_home(
    channel: str, *, composer_id: int, rank: int
) -> bool:
    """Which ranks JOIN a plane home.

    ctl is already registered at connect. ckpt JOIN is rank-0 only
    (aa24/aa25: 8x4x45s drowned Relay_c). owner JOIN is the node
    leader only -- NODE_LEVEL_STATE fans out to min-cid per node, so
    4 JOINs (not 32) is the membership the mailbox needs. aa30's 32
    concurrent Relay_m JOINs never completed and taxed A/B to ~35k
    tok/s while C/D ran 140k.
    """
    name = (channel or "").strip().lower()
    if name in ("", "ctl"):
        return False
    if name == "ckpt":
        return int(rank) == 0
    if name == "owner":
        span = max(
            1,
            int(os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8") or 8),
        )
        return int(composer_id) % span == 0
    return True


def assert_no_inbound_listeners(allow_ports: set[int] | None = None) -> None:
    """Fail loudly if this trainer is listening for inbound WAN connections.

    The whole point of the backbone topology is that GPU nodes never accept
    connections: their inbound is unreliable or blocked, and anything that
    depends on it works until it silently does not. This is cheap and runs
    once, so the invariant is enforced rather than documented.

    Loopback listeners are fine (torchrun's rendezvous, local sidecars); only
    externally-bound sockets are a violation.
    """
    if os.environ.get("MESH_BACKBONE_ALLOW_INBOUND", "0") == "1":
        return
    allow = allow_ports or set()
    offenders: list[str] = []
    try:
        with open("/proc/net/tcp", "r") as handle:
            lines = handle.readlines()[1:]
    except OSError:
        return  # not Linux; the fleet check runs where it matters
    for line in lines:
        parts = line.split()
        if len(parts) < 4 or parts[3] != "0A":  # 0A == TCP_LISTEN
            continue
        local = parts[1]
        addr_hex, port_hex = local.split(":")
        port = int(port_hex, 16)
        if port in allow:
            continue
        # Little-endian hex; 0100007F is 127.0.0.1, 00000000 is 0.0.0.0.
        if addr_hex.upper() == "0100007F":
            continue
        offenders.append(f"port {port}")
    if not offenders:
        return
    # WARN, do not raise -- /proc/net/tcp is SYSTEM-wide, not per-process.
    #
    # This check was written as belt-and-braces and, as first shipped, was
    # simply wrong: it flagged sshd on port 22 and every ephemeral listener
    # torchrun/NCCL/gloo bind for INTRA-NODE rendezvous, none of which are
    # this module's doing and none of which accept mesh WAN traffic. It
    # killed the first real backbone launch on a false positive.
    #
    # Scoping it to this process's own fds would still flag NCCL's bootstrap
    # sockets, so no cheap version of this check can separate "mesh WAN
    # listener" from "collective bootstrap listener" without a port
    # allowlist that would rot.
    #
    # The invariant is enforced ARCHITECTURALLY instead, which is stronger
    # than a probe: nothing in this module binds a socket, and every RPC is
    # client-initiated. This stays as an observability signal.
    message = (
        "backbone_inbound_listeners=" + ",".join(sorted(set(offenders)))
        + " -- expected for sshd and NCCL/torchrun rendezvous; the backbone "
        "client itself binds nothing. Set MESH_BACKBONE_STRICT_INBOUND=1 to "
        "make this fatal in a controlled test."
    )
    logger.warning(message)
    if os.environ.get("MESH_BACKBONE_STRICT_INBOUND", "0") == "1":
        raise BackboneError(message)


_DIAL_MAP: dict[str, str] | None = None
_DIAL_MAP_LOGGED: set[str] = set()


def _dial_address(endpoint: str) -> str:
    """Map a canonical relay endpoint to a regional entry address.

    MESH_BACKBONE_DIAL_MAP="ip:port=entry_ip:entry_port,..." rewrites the
    WIRE address only (GLOBAL_FLEET_PLAN.md v4.1 regional-entry proxies:
    trainer -> nearest relay's L4 proxy -> lane home over the GCP private
    VPC). Canonical endpoint strings everywhere else are untouched, so the
    csrda topology digest, channel homes, and committer choice stay
    byte-identical fleet-wide; unmapped endpoints dial direct (the
    fallback path if an entry proxy dies is: remove the map entry)."""
    global _DIAL_MAP
    if _DIAL_MAP is None:
        raw = os.environ.get("MESH_BACKBONE_DIAL_MAP", "")
        mapping: dict[str, str] = {}
        for pair in raw.split(","):
            if "=" in pair:
                canonical, entry = pair.split("=", 1)
                if canonical.strip() and entry.strip():
                    mapping[canonical.strip()] = entry.strip()
        _DIAL_MAP = mapping
    mapped = _DIAL_MAP.get(endpoint)
    if mapped is None:
        return endpoint
    if endpoint not in _DIAL_MAP_LOGGED:
        _DIAL_MAP_LOGGED.add(endpoint)
        logger.warning(
            "backbone dial map: %s dials via regional entry %s",
            endpoint, mapped,
        )
    return mapped


def _grpc_intercepted(channel: "grpc.Channel") -> "grpc.Channel":
    return grpc.intercept_channel(channel, _STALE_INTERCEPTOR)


# --- stale-generation terminal latch (b010 wedge fix, client half) ------
# The relay now terminally rejects any RPC from a non-live generation with
# FAILED_PRECONDITION 'stale_generation:...'. A process that sees it is a
# zombie of an old generation: it must go QUIET (stop register/poll/fetch/
# heartbeat/hose retries), not hammer the relay forever. Process-wide event;
# every long-lived WAN loop checks it at iteration top.
import threading as _threading

STALE_GENERATION_EVENT = _threading.Event()
_STALE_GEN_LOGGED = _threading.Event()


def note_possible_stale_generation(exc: BaseException) -> bool:
    """Latch the terminal event when exc is the relay's stale-gen reject.

    Returns True when latched (callers may exit their loops immediately).
    """
    try:
        code = exc.code()  # type: ignore[attr-defined]
        detail = exc.details() or ""  # type: ignore[attr-defined]
    except Exception:
        return False
    if code == grpc.StatusCode.FAILED_PRECONDITION and detail.startswith(
        "stale_generation:"
    ):
        STALE_GENERATION_EVENT.set()
        if not _STALE_GEN_LOGGED.is_set():
            _STALE_GEN_LOGGED.set()
            logger.error(
                "TERMINAL: relay rejected this process as a stale "
                "generation (%s). All WAN lanes stop retrying; this "
                "trainer is a zombie of an old generation and should be "
                "torn down.", detail,
            )
        return True
    return False


class _StaleGenInterceptor(
    grpc.UnaryUnaryClientInterceptor,
    grpc.UnaryStreamClientInterceptor,
    grpc.StreamUnaryClientInterceptor,
    grpc.StreamStreamClientInterceptor,
):
    """Latch STALE_GENERATION_EVENT on any terminal stale-gen status."""

    def _wrap(self, continuation, client_call_details, request_or_iterator):
        response = continuation(client_call_details, request_or_iterator)
        # NEVER call response.code() inline: on streaming RPCs it BLOCKS
        # until the stream terminates, which serialized every Poll/Fetch
        # behind its own deadline (caught by test_state_batch going
        # 1.5s -> 111s). A done-callback observes the terminal status
        # without touching call progress.
        def _on_done(call):
            try:
                if call.code() == grpc.StatusCode.FAILED_PRECONDITION:
                    note_possible_stale_generation(call)
            except Exception:
                pass

        try:
            response.add_done_callback(_on_done)
        except Exception:
            pass
        return response

    def intercept_unary_unary(self, continuation, details, request):
        return self._wrap(continuation, details, request)

    def intercept_unary_stream(self, continuation, details, request):
        return self._wrap(continuation, details, request)

    def intercept_stream_unary(self, continuation, details, request_iterator):
        return self._wrap(continuation, details, request_iterator)

    def intercept_stream_stream(self, continuation, details, request_iterator):
        return self._wrap(continuation, details, request_iterator)


_STALE_INTERCEPTOR = _StaleGenInterceptor()


def _channel(endpoint: str, *, dial_address: str | None = None) -> grpc.Channel:
    from .tls import make_grpc_channel

    target = dial_address if dial_address is not None else endpoint
    return _grpc_intercepted(make_grpc_channel(
        target,
        apply_dial_map=(dial_address is None),
        options=[
            ("grpc.max_send_message_length", _MAX_MESSAGE),
            ("grpc.max_receive_message_length", _MAX_MESSAGE),
            # 60s/30s (was 20s/10s): on the saturated NAT uplinks a
            # keepalive ping-ack queued behind a ~9MB Poll page regularly
            # exceeded 10s, tearing down healthy streams mid-transfer --
            # measured 2026-08-08 as ~10s stalls every ~20s on box-A/box-B
            # (poll_stream_interrupted +28/100 steps). Partial-delivery
            # salvages the items, but each teardown still costs a
            # reconnect + refetch; the aggressive values bought nothing on
            # this fleet (real hangs are caught by deadlines + the drain
            # loop's own retry).
            (
                "grpc.keepalive_time_ms",
                int(os.environ.get("MESH_BACKBONE_KEEPALIVE_TIME_MS", "60000")),
            ),
            (
                "grpc.keepalive_timeout_ms",
                int(
                    os.environ.get(
                        "MESH_BACKBONE_KEEPALIVE_TIMEOUT_MS", "30000"
                    )
                ),
            ),
            ("grpc.keepalive_permit_without_calls", 1),
            # Reconnect fast: a trainer that loses its backbone should retry
            # in seconds, not back off into minutes, because every round it
            # misses is a round of local progress that has to error-feed.
            ("grpc.initial_reconnect_backoff_ms", 200),
            ("grpc.max_reconnect_backoff_ms", 5000),
        ],
    ))


class BackboneConnection:
    """Shared gRPC channel + registration for one trainer process."""

    def __init__(
        self,
        *,
        endpoint: str,
        run_id: str,
        composer_id: int,
        node_id: int,
        weight: float,
        region: str,
        world_size: int,
        node_count: int = 0,
        timeout_s: float = 120.0,
        membership_epoch: int = 0,
        bus=None,
        register_metadata_fn=None,
        register_auth_fn=None,
    ) -> None:
        assert_no_inbound_listeners()
        # Optional request metadata for Register (an expert owner host proves
        # it holds its slot); None at defaults.
        self.register_metadata_fn = register_metadata_fn
        # ``register_auth_fn(request) -> bytes``: the statement by which this
        # process proves it owns the composer id it registers (a relay of a run
        # with open admission refuses a registration without it).
        self.register_auth_fn = register_auth_fn
        self.endpoint = endpoint
        self.run_id = run_id
        self.composer_id = int(composer_id)
        self.node_id = int(node_id)
        self.weight = float(weight)
        self.region = region
        self.world_size = int(world_size)
        # Declared separately from world_size (composers): the backbone judges
        # round completion per node, and needs the node count to know when it
        # has heard from everyone. Left 0 by callers that do not span nodes.
        self.node_count = int(node_count)
        # The FLEET-GENERATION epoch (mesh/runtime/fleet_generation.py) -- the
        # same quantity every state/evidence manifest carries and the
        # controller-side shm reader keys its fanout dir with
        # (federated_relora_controller.py `e{bridge.membership_epoch}`).
        # It must come from the caller. Until 2026-08-10 register() OVERWROTE
        # this with the relay's Register counter -- a per-registrant ARRIVAL
        # NUMBER (server.py increments once per new composer, per relay), so
        # every composer held a different "epoch": _artifact_identity_ok
        # compared unrelated quantities (near-always False -> false epoch
        # NACKs, state never spooled to shm), and the shm writer keyed its
        # dir by the counter while readers keyed by generation -- writers and
        # readers never agreed on a directory.
        self.membership_epoch = int(membership_epoch)
        # The relay's Register counter, kept ONLY as telemetry (it is a
        # useful "how many composers had the relay seen when I arrived").
        self.relay_member_seq = 0
        self.timeout_s = float(timeout_s)
        self.metrics: dict[str, float] = {}
        self._metrics_lock = threading.Lock()
        self.bus = bus
        self._stop_bus = False
        from mesh.runtime.fabric.flags import fabric_wan_enabled

        if self.bus is not None or fabric_wan_enabled():
            if self.bus is None:
                from mesh.runtime.fabric.bus import SidecarBus
                from mesh.runtime.fabric.identity import NodeIdentity, Role

                ident = NodeIdentity(
                    node_id=self.node_id,
                    peer_id=f"trainer-{self.node_id}-{self.composer_id}",
                    role=Role.TRAINER,
                    region=self.region,
                    composers=(self.composer_id,),
                    weight=max(self.weight, 1e-6),
                )
                self.bus = SidecarBus.from_env(ident)
            from mesh.runtime.fabric.stub import FabricStub

            self.channel = None
            self.stub = FabricStub(self.bus)
            if not os.environ.get("MESH_FABRIC_SYNCER_PEER"):
                pinned = (
                    os.environ.get("MESH_FABRIC_SYNCER_PEER_RELAY_C", "")
                    if self.region == "relay_c"
                    else os.environ.get("MESH_FABRIC_SYNCER_PEER_RELAY_D", "")
                )
                if pinned:
                    self.bus._syncer_peer = pinned
            self._bus_pump = _mesh_threads.Thread(
                target=self._pump_bus,
                name=f"fabric-bus-{self.composer_id}",
                daemon=True,
            )
            self._bus_pump.start()
            logger.info(
                "backbone_transport=fabric composer=%d", self.composer_id
            )
        else:
            self.channel = _channel(endpoint)
            self.stub = pb_grpc.BackboneStub(self.channel)
            logger.info(
                "backbone_transport=grpc composer=%d endpoint=%s",
                self.composer_id, endpoint,
            )
        self.register()

    def record(self, name: str, value: float = 1.0) -> None:
        with self._metrics_lock:
            self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    def record_wire(self, direction: str, lane: str, nbytes: int) -> None:
        """Per-lane WAN byte accounting -- the ONLY measured (not modeled)
        source of cross-box bandwidth attribution. Every path that puts bytes
        on the relay socket tags them here; the trainer dumps the snapshot as
        `wan_lanes=` every telemetry interval. Added after the 08-06 analysis
        found every persistent-store view of lane traffic off by >100x
        (transient streams never persist; mailboxes delete on ack)."""
        self.record(f"wan_{direction}_bytes.{lane}", float(nbytes))

    @staticmethod
    def lane_of_round(round_key: str) -> str:
        # "-pr" rounds are the gdn2c prereduce arm's reduced-payload hop;
        # a distinct lane suffix keeps its savings MEASURED (wan_lanes=)
        # rather than blended into the base lane's fan-in.
        suffix = "_pr" if round_key.endswith("-pr") else ""
        key = round_key
        if key.startswith("rda-gather"):
            # "rda-gather-gdn2c-g0-r7" -> "gdn2c"; bare "rda-gather-r7" ->
            # "rda_gather". The namespace, not the transport, is the lane.
            key = key[len("rda-gather"):].lstrip("-")
            if (
                not key
                or key.startswith("r")
                or re.match(r"[0-9a-f]{12,}(?:-|$)", key)
            ):
                # Bare rounds ("rda-gather-r7") and v2 BARE namespaces
                # ("rda-gather-<launch id>-r42" -- the outer lane passes
                # _px_round_ns with no plane prefix) are one lane.
                return "rda_gather" + suffix
        head = key.split("-g", 1)[0]
        if head == key:
            # b018 round-namespace v2 (MESH_PX_ROUND_NS_V2, default on):
            # the namespace is "-<launch hex id>" with NO g<start_step>
            # component, so the legacy "-g" anchor never matches. Cut at
            # the first hex-id segment instead (real launch ids are
            # 16/32 hex chars; no family name is 12+ pure-hex). Without
            # this every v2 round key became its OWN wan_lanes metric --
            # unbounded metric-dict growth and useless per-round
            # attribution. Legacy keys carry "-g<step>" and keep their
            # lanes byte-identical via the anchor split above.
            head = re.split(r"-[0-9a-f]{12,}(?=-|$)", key, maxsplit=1)[0]
        return (head if head else key[:16]) + suffix

    def _with_register_auth(self, metadata, request):
        """``metadata`` plus this process's signed statement for ``request`` (when it has a key for it)."""
        fn = getattr(self, "register_auth_fn", None)
        if not callable(fn):
            return metadata
        try:
            auth = fn(request)
        except Exception:  # noqa: BLE001 - a relay that requires the statement refuses the call
            auth = None
        if not auth:
            return metadata
        from mesh.runtime.backbone import mailbox_auth as _MA

        return tuple(metadata or ()) + ((_MA.REGISTER_AUTH_METADATA_KEY, bytes(auth)),)

    def register(self) -> None:
        request = pb.MembershipRequest(
            run_id=self.run_id,
            composer_id=self.composer_id,
            node_id=self.node_id,
            weight=self.weight,
            region=self.region,
            world_size=self.world_size,
            node_count=self.node_count,
        )
        last_exc: Exception | None = None
        response = None
        # Outage policy (2026-09-20): a relay restarting while a box boots
        # refuses the connection INSTANTLY, so "5 attempts" used to burn out
        # in ~6 s. Retry with capped backoff for the outage budget (default
        # 600 s); RPC deadlines are capped by the remaining budget. A gRPC
        # verdict (UNIMPLEMENTED, FAILED_PRECONDITION stale generation, ...)
        # raises at once; a non-gRPC transport error (fabric bus) counts as
        # transient, as every exception did before.
        retry = OutageRetry(
            "register",
            clock=OutageClock(),  # rejoin owns its budget regardless of other lanes
            record=self.record,
            stagger_s=0.05 * (int(self.composer_id) % 8),
        )
        while True:
            if retry.failures and retry.budget_exhausted():
                break
            try:
                # A connection built without the constructor (older callers, tests) has no such attribute.
                _reg_fn = getattr(self, "register_metadata_fn", None)
                _reg_md = _reg_fn() if callable(_reg_fn) else None
                _reg_md = self._with_register_auth(_reg_md, request)
                response = self.stub.Register(
                    request,
                    timeout=min(max(180.0, min(300.0, float(self.timeout_s) or 180.0)),
                                max(0.001, retry.remaining)),
                    **({"metadata": _reg_md} if _reg_md else {}),
                )
                break
            except Exception as exc:  # noqa: BLE001 - classified below
                last_exc = exc
                if STALE_GENERATION_EVENT.is_set():
                    break
                if rpc_status_name(exc) and not retry.retryable_rpc(exc):
                    break
                if not retry.failed(f"{rpc_status_name(exc) or type(exc).__name__}"):
                    break
                retry.wait()
        if response is None:
            if retry.failures and retry.exhausted_by:
                raise BackboneOutage(
                    f"backbone register failed: {last_exc} "
                    f"(outage budget {retry.budget_s:.0f}s exhausted after "
                    f"{retry.failures} attempts)"
                ) from last_exc
            raise BackboneError(f"backbone register failed: {last_exc}") from last_exc
        retry.succeeded()
        if not response.accepted:
            raise BackboneError(f"backbone refused registration: {response.error}")
        # NEVER adopt response.membership_epoch as self.membership_epoch:
        # it is the relay's arrival counter, not the fleet-generation epoch
        # (see __init__). Telemetry only.
        self.relay_member_seq = int(response.membership_epoch)
        # v24: the fleet's relay set, needed by cross-region barrier
        # routing (the Barrier RPC is region-split server-side; see
        # fleet_barrier below).
        self.peer_backbones = [str(p) for p in response.peer_backbones]
        self.record("registrations")
        # Launch envelope: MESH_FABRIC, MESH_NODE_ROLE, MESH_PX_LISTEN,
        # MESH_PX_CTL. Trainers dial the sidecar only; pxp2p must not listen.
        logger.info(
            "backbone registered: composer=%d region=%s world=%d peers=%s",
            self.composer_id, self.region, response.world_size,
            list(response.peer_backbones),
        )
        self._register_plane_homes(request)

    def _register_plane_homes(self, request) -> None:
        """Join every plane home, not just ctl.

        State fan-out walks `state.members`. Plane-split dests Relora
        to Relay_c (owner) and CSRDA to Relay_m (ckpt); if those
        syncers never see Register they store fan-out to nobody
        (accepted=True, stored=0) and evidence-only mailboxes fill
        until they evict.
        """
        if self.bus is None:
            return
        thread = _mesh_threads.Thread(
            target=self._register_plane_homes_loop,
            args=(request,),
            name=f"plane-home-reg-{self.composer_id}",
            daemon=True,
        )
        thread.start()

    def _register_plane_homes_loop(self, request) -> None:
        sidecar = getattr(self.bus, "sidecar", None)
        for addr in os.environ.get("MESH_FABRIC_BOOTSTRAP", "").split(","):
            addr = addr.strip()
            if not addr or sidecar is None:
                continue
            try:
                sidecar.connect(addr)
            except Exception:
                pass
        rank = int(os.environ.get("RANK", "0") or 0)
        # Stagger the first wave: 32 concurrent 45s JOINs drowned
        # Relay_m (aa29: 40 timeouts, 0 successes) and left checkpoint
        # + Relora islanded.
        time.sleep(0.25 * (rank % 8))
        delays = (0.5, 2.0, 5.0, 10.0, 20.0)
        pending = None
        for delay in delays:
            time.sleep(delay)
            pending = self._register_plane_homes_once(request)
            if not pending:
                return
        logger.error(
            "plane-home register still pending after retries: %s", pending
        )
        # Never give up. A late JOIN is how Relora/state/checkpoint
        # recover mid-run instead of folding local-only forever.
        interval = float(
            os.environ.get("MESH_PLANE_HOME_RETRY_S", "15") or 15
        )
        while True:
            time.sleep(interval + 1.5 * (rank % 8))
            pending = self._register_plane_homes_once(request)
            if not pending:
                logger.info("plane-home register recovered")
                return

    def _register_plane_homes_once(self, request) -> list:
        from mesh.runtime.fabric.channels import channel_peers
        from mesh.runtime.fabric.stub import FabricStub, resolve_fabric_peer

        seen = set()
        try:
            seen.add(self.stub._syncer("ctl"))
        except Exception:
            pass
        failed = []
        rank = int(os.environ.get("RANK", "0") or 0)
        for channel, peer in channel_peers().items():
            if not peer:
                continue
            if not should_register_plane_home(
                channel,
                composer_id=int(self.composer_id),
                rank=rank,
            ):
                continue
            dest = resolve_fabric_peer(peer) or peer
            if not dest or dest in seen:
                continue
            seen.add(dest)
            extra = FabricStub(self.bus, dest_peer=dest)
            try:
                join_s = float(
                    os.environ.get("MESH_PLANE_HOME_JOIN_S", "20") or 20
                )
                ack = extra.Register(request, timeout=join_s, dest=dest)
                if ack.accepted:
                    self.record("plane_home_registrations")
                    logger.info(
                        "plane-home registered channel=%s dest=%s",
                        channel,
                        dest,
                    )
                    continue
                failed.append(f"{channel}:{ack.error}")
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{channel}:{exc}")
        if failed:
            logger.warning("plane-home register incomplete: %s", failed)
        return failed

    def _pump_bus(self) -> None:
        while not self._stop_bus:
            if STALE_GENERATION_EVENT.is_set():
                return
            try:
                self.bus.drain()
            except Exception:
                pass
            time.sleep(0.01)

    def close(self) -> None:
        self._stop_bus = True
        if self.bus is not None:
            try:
                from mesh.runtime.fabric.planes import Plane
                from mesh.runtime.fabric.protocol import Envelope, Kind

                self.bus.send(
                    Envelope(
                        plane=Plane.MEMBERSHIP,
                        kind=Kind.LEAVE,
                        src_peer=self.bus.peer_id,
                        dst_peer=self.bus.preferred_syncer(),
                        roster_epoch=self.membership_epoch,
                        payload=b"{}",
                    )
                )
            except Exception:
                pass
        if self.channel is not None:
            self.channel.close()


class BackboneCollective:
    """Drop-in replacement for `TreeCollective` in every tree plane."""

    def __init__(
        self,
        connection: BackboneConnection,
        *,
        wire_dtype: str = "bf16",
        deadline_s: float = 300.0,
        poll_wait_ms: int = 2000,
    ) -> None:
        self.conn = connection
        self.wire_dtype = wire_dtype
        self.deadline_s = float(deadline_s)
        self.poll_wait_ms = int(poll_wait_ms)
        # Dtype of the most recent READY result header (see _await_result).
        self.last_result_dtype = ""
        # Inclusion verdict of the most recent round. Tree planes run
        # several fragment reduces concurrently on one collective; a
        # plain instance attribute let fragment A read fragment B's
        # verdict. The verdict is read on the thread that ran the round,
        # so the thread-local value wins; the instance-wide copy is a
        # fallback for observers that never ran a round themselves
        # (exactly the old, racy-but-informative behavior for them).
        self._inclusion_tls = threading.local()
        self._inclusion_shared: bool | None = None
        self.last_digest = b""

    @property
    def last_inclusion(self) -> bool | None:
        local = getattr(self._inclusion_tls, "value", None)
        if local is not None:
            return local
        return self._inclusion_shared

    @last_inclusion.setter
    def last_inclusion(self, value: bool | None) -> None:
        self._inclusion_tls.value = value
        self._inclusion_shared = value

    def all_reduce_mean(
        self, tensor: torch.Tensor, *, weight: float = 1.0, round_key: str = "r0"
    ) -> torch.Tensor:
        """Weighted mean across the fleet, contracted at the backbone.

        Blocking by contract: the planes call this from their own worker
        threads and already handle a raised TimeoutError by re-queueing the
        round, so failing here is safe and loses nothing.
        """
        if weight < 0.0:
            raise ValueError("weight must be non-negative")
        flat = tensor.detach().to("cpu", torch.float32).contiguous().reshape(-1)
        payload = _to_wire(flat, self.wire_dtype)
        started = time.monotonic()
        digest = contrib_digest(
            payload, round_key=round_key, composer_id=self.conn.composer_id
        )
        self.last_digest = digest

        # Per-round inclusion state (code-review r1, Review #6): a missing
        # inclusion blob must fail closed for THIS round, never inherit a
        # prior round's verdict.
        self.last_inclusion = None
        if float(weight) == 0.0:
            # PASSIVE FETCH (Review re-review P0#3, learner contract): a
            # weight-0 contribution adds nothing to the mean but BIRTHS the
            # round and starts its deadline — an ahead learner could mint a
            # zero-content round and have it tombstoned before the owners
            # arrive. Weight zero therefore never contributes at all: wait
            # for the owners' committed result and apply the plain mean
            # (never included → never mean-minus-own; no tree-apply race).
            self.conn.record("collective_fetch_only_rounds")
            blob, _included_blob = self._await_result(round_key, started)
            self.last_inclusion = False
            out = _from_wire(blob, self.wire_dtype)
            if out.numel() != flat.numel():
                raise BackboneError(
                    f"backbone returned {out.numel()} elements for "
                    f"{round_key}, expected {flat.numel()}"
                )
            self.conn.record("collective_rounds")
            self.conn.record(
                "collective_seconds", time.monotonic() - started
            )
            return out.reshape(tensor.shape).to(tensor.device, tensor.dtype)
        self._contribute(round_key, payload, weight, flat.numel(), digest=digest)
        blob, included_blob = self._await_result(round_key, started)
        if included_blob:
            self.last_inclusion = inclusion_of(digest, included_blob)
        elif self.last_inclusion is None:
            # v7 §9.2 fail-closed: absent inclusion metadata defaults to
            # EXCLUDED (apply the plain mean). Defaulting to included
            # applied mean-minus-own for rows the merge never contained --
            # silently subtracting learning. Excluded-by-default at worst
            # overweights own delta (n-1)/n for one round, which the next
            # fold reabsorbs.
            self.conn.record("collective_inclusion_unknown")
            self.last_inclusion = False

        out = _from_wire(blob, self.wire_dtype)
        if out.numel() != flat.numel():
            raise BackboneError(
                f"backbone returned {out.numel()} elements for {round_key}, "
                f"expected {flat.numel()}"
            )
        self.conn.record("collective_rounds")
        self.conn.record("collective_seconds", time.monotonic() - started)
        return out.reshape(tensor.shape).to(tensor.device, tensor.dtype)

    def _contribute(
        self,
        round_key: str,
        payload: bytes,
        weight: float,
        numel: int,
        *,
        digest: bytes = b"",
    ) -> None:
        def frames():
            head = pb.Header(
                run_id=self.conn.run_id,
                membership_epoch=self.conn.membership_epoch,
                round_key=round_key,
                weight=float(weight),
                composer_id=self.conn.composer_id,
                node_id=self.conn.node_id,
                total_bytes=len(payload),
                dtype=self.wire_dtype,
                contrib_digest=digest,
            )
            first = True
            for offset in range(0, len(payload), _CHUNK):
                piece = payload[offset : offset + _CHUNK]
                if first:
                    yield pb.Frame(header=head, payload=piece)
                    first = False
                else:
                    yield pb.Frame(payload=piece)
            if first:
                yield pb.Frame(header=head, payload=b"")

        try:
            ack = self.conn.stub.Contribute(frames(), timeout=self.deadline_s)
        except grpc.RpcError as exc:
            self.conn.record("contribute_failures")
            raise TimeoutError(
                f"backbone contribute failed for {round_key}: {exc.code()}"
            ) from exc
        if ack.error:
            if "already committed" in ack.error:
                # Not a failure. The round closed before this contribution
                # landed -- so this node's delta simply stays in
                # (param - reference) and re-offers next window, which is the
                # error-feedback contract the planes already rely on. It must
                # still APPLY the fleet's committed result, so fall through to
                # the fetch rather than raising and re-queueing the round.
                # inclusion 2/3 = excluded; 1 = we were in after all.
                code = int(getattr(ack, "inclusion", 0) or 0)
                if code == 1:
                    self.last_inclusion = True
                elif code in (2, 3):
                    self.last_inclusion = False
                self.conn.record("contribute_late")
                return
            self.conn.record("contribute_errors")
            raise BackboneError(f"backbone rejected {round_key}: {ack.error}")
        self.conn.record("contributions")
        self.conn.record("contribution_bytes", float(len(payload)))
        self.conn.record_wire("tx", self.conn.lane_of_round(round_key), len(payload))

    def _await_result(self, round_key: str, started: float) -> tuple[bytes, bytes]:
        # Outage policy (2026-09-20): a relay restart mid-round used to be
        # polled every 0.25 s flat. The round deadline stays the budget
        # (the relay tombstones the round past its own envelope, so a
        # longer wait cannot help) and the failure stays a TimeoutError
        # (every plane re-queues on it); only the cadence and the
        # accounting change. A non-transient status is an answer from a
        # live relay and is not retried.
        retry = OutageRetry(
            "result_fetch",
            budget_s=self.deadline_s,
            base_s=0.25,
            cap_s=4.0,
            record=self.conn.record,
        )
        while True:
            remaining = self.deadline_s - (time.monotonic() - started)
            if remaining <= 0:
                self.conn.record("result_timeouts")
                raise TimeoutError(
                    f"backbone result for {round_key} did not arrive in "
                    f"{self.deadline_s:.0f}s"
                    + (f" (relay unreachable: {retry.last_reason})"
                       if retry.failures else "")
                )
            wait_ms = int(min(self.poll_wait_ms, remaining * 1000))
            try:
                stream = self.conn.stub.FetchResult(
                    pb.ResultRequest(
                        run_id=self.conn.run_id,
                        round_key=round_key,
                        composer_id=self.conn.composer_id,
                        wait_ms=wait_ms,
                    ),
                    timeout=max(5.0, remaining),
                )
                blob = b""
                status = pb.ResultChunk.NOT_READY
                result_dtype = ""
                included_blob = b""
                for chunk in stream:
                    if chunk.HasField("header") or chunk.status != 0:
                        status = chunk.status
                    if chunk.HasField("header") and chunk.header.dtype:
                        result_dtype = chunk.header.dtype
                    if getattr(chunk, "included_digests", b""):
                        included_blob = bytes(chunk.included_digests)
                    blob += chunk.payload
                if status == pb.ResultChunk.READY and str(
                    result_dtype or ""
                ).startswith("terminal:"):
                    # v7: durably UNCOMMITTED, served with a reason. For a
                    # round participant this is a structural drop -- the
                    # snapshot's delta rides (param - reference) into the
                    # next window.
                    self.conn.record("results_terminal")
                    raise BackboneError(
                        f"round {round_key} is terminal "
                        f"({result_dtype}): dropped, delta rides forward"
                    )
                if status == pb.ResultChunk.READY:
                    # Stashed for callers that must decode by the SERVER's
                    # declared encoding rather than assume their own (the
                    # gather lane's "u8" vs legacy "f32" rounds). Instances
                    # used that way are constructed per call, so this is not
                    # shared mutable state across rounds.
                    self.last_result_dtype = result_dtype
                    self.conn.record_wire(
                        "rx", self.conn.lane_of_round(round_key), len(blob)
                    )
                    retry.succeeded()
                    return blob, included_blob
                if status == pb.ResultChunk.UNKNOWN_ROUND:
                    self.conn.record("unknown_round")
                    raise TimeoutError(
                        f"backbone does not know round {round_key} (evicted?)"
                    )
                # Syncer Fetch is now a non-blocking check (wait_ms=0) so
                # the pump cannot sit on the server Event. Sleep here or
                # every NOT_READY becomes another gossip immediately.
                time.sleep(min(0.25, max(0.05, remaining)))
            except grpc.RpcError as exc:
                # A dropped connection mid-wait is normal on these links; the
                # contribution is already durable at the backbone, so retry
                # the FETCH rather than resubmitting and risking a duplicate.
                if not is_transient_rpc_error(exc):
                    self.conn.record("result_fetch_failures")
                    raise TimeoutError(
                        f"backbone result fetch for {round_key} failed: "
                        f"{rpc_status_name(exc) or exc!r}"
                    ) from exc
                logger.debug("result fetch retry for %s: %s", round_key, exc.code())
                if not retry.failed(rpc_status_name(exc)):
                    # The round deadline is the budget; the loop head
                    # raises the TimeoutError with the reason attached.
                    time.sleep(min(0.25, max(0.0, remaining)))
                    continue
                retry.wait()

    def close(self) -> None:
        pass  # the connection is shared and owned by the caller


def _shm_fanout_dir(base: str, run_id: str, membership_epoch: int):
    """Generation-scoped shm hand-off directory."""
    from pathlib import Path as _Path

    return (
        _Path(base)
        / "mesh_state_fanout"
        / run_id
        / f"e{int(membership_epoch)}"
    )


def _purge_foreign_generation_dirs(shm_dir) -> int:
    """Delete every OTHER hand-off dir: sibling epochs of this run AND other
    runs' dirs under the same root (start023 row 99: three dead generations,
    3.4 GB, survived on n8 because only sibling epochs were purged). Returns
    dirs removed."""
    import shutil

    purged = 0
    try:
        run_dir = shm_dir.parent
        for sibling in run_dir.iterdir():
            if sibling == shm_dir or not sibling.is_dir():
                continue
            shutil.rmtree(sibling, ignore_errors=True)
            purged += 1
        root = run_dir.parent
        if root.name == "mesh_state_fanout":
            for other_run in root.iterdir():
                if other_run == run_dir or not other_run.is_dir():
                    continue
                shutil.rmtree(other_run, ignore_errors=True)
                purged += 1
    except OSError:
        pass
    return purged


def _purge_stale_same_generation_files(shm_dir, floor_ns: int) -> int:
    """start023 ledger row 99: delete hand-off files that predate THIS process.

    The directory is scoped by run id + membership epoch, and both are
    identical across from-zero restarts of one generation, so a restart used
    to replay the previous run's in-flight artifacts as fresh deliveries
    (owner boxes re-installed their own dead keyframes and minted the next
    version on top of them). Anything older than the process start can never
    be for this process. Returns files removed."""
    removed = 0
    try:
        for entry in shm_dir.glob("*.bin"):
            try:
                if entry.stat().st_mtime_ns < int(floor_ns):
                    entry.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
    except OSError:
        pass
    return removed


def _mail_encode(header, payload: bytes, sequence: int) -> bytes:
    import struct

    hb = header.SerializeToString()
    return struct.pack(">IQ", len(hb), int(sequence)) + hb + payload


def _mail_decode(raw: bytes):
    import struct

    if len(raw) < 12:
        raise ValueError("mail shm record too short")
    n, seq = struct.unpack(">IQ", raw[:12])
    n = int(n)
    if n < 0 or 12 + n > len(raw):
        raise ValueError("mail shm header length invalid")
    header = pb.Header()
    header.ParseFromString(raw[12 : 12 + n])
    return int(seq), header, raw[12 + n :]


_EVL_LAZY_INIT_LOCK = threading.Lock()


class _NoRedirect(__import__("urllib.request").request.HTTPRedirectHandler):
    """Blob GETs never follow redirects (Review EVL-client r6 #5)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _seen_lock_of(mesh) -> threading.Lock:
    """Lock guarding the shm hand-off seen-set (Review EVL-client r1 #3).
    Module-level so stub meshes (tests bind individual methods onto a
    SimpleNamespace) get one lazily too."""
    lock = getattr(mesh, "_shm_seen_lock", None)
    if lock is None:
        lock = threading.Lock()
        try:
            mesh._shm_seen_lock = lock
        except Exception:  # noqa: BLE001 - immutable stub: unguarded but working
            pass
    return lock


def _env_seconds(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "") or default))
    except ValueError:
        return default


# The relay's exact refusal while its EVL applier lags (expert_log
# ``ingest_busy`` via PublishState's "evl_refused:<reasons>"). Only this
# exact string is healthy backpressure; a mixed reason list is not.
_EVL_INGEST_BUSY_NACK = "evl_refused:ingest_busy"


# zeta perf (2026-09-23): cadence bounds for the node hand-off directory.
# _SHM_SCAN_INTERVAL_S: min spacing of the decode-thread state scan (its old
# idle cadence was the 0.25 s queue timeout). _SHM_CLEANUP_INTERVAL_S: leader
# pruning of files older than 900 s. _SHM_STAGED_MAX_AGE_S: how stale the
# directory snapshot may be for EXTERNAL changes when the sibling sweep computes staged-through (own writes and unlinks are applied
# to the index immediately). The non-leader mail scan stays exact.
_SHM_SCAN_INTERVAL_S = _env_seconds("MESH_BACKBONE_SHM_SCAN_INTERVAL_S", 0.2)
_SHM_CLEANUP_INTERVAL_S = _env_seconds("MESH_BACKBONE_SHM_CLEANUP_INTERVAL_S", 5.0)
_SHM_STAGED_MAX_AGE_S = _env_seconds("MESH_BACKBONE_SHM_STAGED_MAX_AGE_S", 0.25)


_STATE_ITEM_KINDS = frozenset(("state", "state_batch", "state_keyframe"))


def _is_state_item(header) -> bool:
    """Mailbox items whose install order vs SHM hand-off files matters."""
    return getattr(header, "kind", None) in _STATE_ITEM_KINDS


def _shm_index_of(mesh, directory=None) -> ShmDirIndex:
    directory = mesh._shm_dir if directory is None else directory
    indexes = getattr(mesh, "_shm_indexes", None)
    if indexes is None:
        indexes = mesh._shm_indexes = {}
    key = os.fspath(directory)
    if key not in indexes:
        indexes.setdefault(key, ShmDirIndex(directory))
    return indexes[key]


class BackboneExpertMesh:
    """Owner-routed expert traffic over the backbone mailbox."""

    def __init__(
        self,
        connection: BackboneConnection,
        *,
        world_size: int,
        poll_interval_s: float = 0.05,
        poll_wait_ms: int = 1000,
        deliver_timeout_s: float = 120.0,
        defer_evidence_ack: bool | None = None,
        owned_keys: Iterable[str] | Callable[[Any], bool] | None = None,
        expert_lane_policy=None,
        expert_lane_config: Mapping[str, Any] | None = None,
        evidence_guard=None,
        require_signed_evidence: bool = False,
        participant_composer_map: Mapping[str, int] | None = None,
    ) -> None:
        from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

        self.conn = connection
        self.world_size = int(world_size)
        self.poll_interval_s = float(poll_interval_s)
        self.poll_wait_ms = int(poll_wait_ms)
        self.deliver_timeout_s = float(deliver_timeout_s)
        self._expert_policy = extract_expert_lane_policy(
            expert_lane_policy if expert_lane_policy is not None else expert_lane_config
        )
        self._defer_evidence_ack = (
            bool(self._expert_policy.defer_evidence_ack)
            if defer_evidence_ack is None
            else bool(defer_evidence_ack)
        )
        self._evidence_guard = evidence_guard
        self._require_signed_evidence = bool(require_signed_evidence)
        # An owner that verifies evidence authors asks the member directory of its guard
        # (the control store) who holds a composer id of the existing tier.  A trusted
        # owner host replaces this with its own reading of the same directory.
        _guard_lookup = getattr(evidence_guard, "member_key_lookup", None)
        if callable(_guard_lookup):
            self.evidence_member_key_lookup = _guard_lookup
        self._participant_composer_map: dict[str, int] = (
            {str(k): int(v) for k, v in participant_composer_map.items()}
            if participant_composer_map
            else {}
        )
        if callable(owned_keys):
            self._owned_keys = owned_keys
        elif owned_keys is not None:
            self._owned_keys = frozenset(str(k) for k in owned_keys)
        else:
            self._owned_keys = None
        self._evidence_ack_lock = threading.Lock()
        self._pending_evidence_seqs: dict[int, set[tuple[str, int, str]]] = {}
        self._deferred_ack_key_versions: dict[str, int] = {}
        self._max_completed_seq = 0
        self.writer_auth_fn = None
        self.record_recent_evidence_for_failover: bool = False
        self._recent_evidence_replay: dict[int, deque[tuple[float, Any]]] = {}
        self._recent_evidence_lock = threading.Lock()
        self._unowned_evidence_queue: dict[Any, deque[Any]] = {}
        self._unowned_evidence_lock = threading.Lock()
        self._unowned_evidence_max_per_key: int = 64
        self._unowned_evidence_max_total: int = 512
        self._controller = None
        self._poller: threading.Thread | None = None
        # EXPERT_VERSION_LOG.md Stage A2: the leader's sibling sweep on its
        # own thread (None = legacy in-loop sweep).
        self._sibling_poller: threading.Thread | None = None
        # EXPERT_VERSION_LOG.md Stage B §3.4: pull-based expert state sync.
        self._evl_enabled = os.environ.get("MESH_EVL", "0").strip() == "1"
        self._evl_syncer: threading.Thread | None = None
        self._evl_last_relay_root = ""
        # baseskew (2026-09-20): a NON-LEADER rank's gap syncer. Node-mates
        # take the leader's shm hand-off on the happy path; this thread
        # only asks the relay for the keys this rank demonstrably missed
        # (see _evl_mate_sync_once).
        self._evl_mate_syncer: threading.Thread | None = None
        # wire_key -> (version, checksum) of the last publication the relay
        # ACKED for a key this composer owns: the probe root is computed
        # over these instead of the self-staged tail so an owner with a
        # fold in flight root-matches like a learner (owner sync tax).
        self._evl_published_heads: dict[str, tuple[int, str]] = {}
        # wire_key -> (cid, chain signature) of the last served item this
        # receiver refused / already held with intake OPEN: not re-fetched
        # while the key's chain signature is unchanged.
        self._evl_skip_items: dict[str, tuple[str, tuple]] = {}
        # wire_key -> highest version another local rank handed off through
        # shm (parsed by _shm_scan); the sibling gap detector compares it
        # with this rank's chain tail.
        self._shm_head: dict[str, int] = {}
        self._evl_mate_gap_seen: dict[str, int] = {}
        self._evl_mate_last_req: dict[str, tuple[float, int]] = {}
        # Stage A4: consumer-side repair requests (per-key cooldown ledger).
        self._repair_request_last_pass = 0.0
        self._repair_request_sent_at: dict[str, float] = {}
        self._repair_pump: threading.Thread | None = None
        self._evl_stub_lock = threading.Lock()
        self._evl_pace_lock = threading.Lock()
        self._evl_closed = False
        self._evl_channel = None
        self._evl_stub_obj = None
        self._wire_key_index: dict[str, object] = {}
        # Review r1 #3: the hand-off seen-set is touched by the decode thread
        # (scan/compact), the EVL thread and the publish path (writes).
        self._shm_seen_lock = threading.Lock()
        self._stop = threading.Event()
        self._cursor = 0
        self._installed_through = 0
        # Finding #3: the ack watermark FREEZES at the first item the
        # controller refuses during a checkpoint-drain intake close.
        # Acking a refused item lets the relay delete the only copy; the
        # mailbox is the retry buffer, so refused (and any later) items
        # stay unacked until the drain ends -- then the cursor rewinds and
        # they are redelivered (installs are idempotent).
        self._ack_frozen_at: int | None = None
        # WS-B F7 (MESH_STATE_RECV_SPLIT=1): the network drain and the
        # decode/install work split onto two threads. The poll thread only
        # pulls frames off the Poll RPC and feeds a bounded staged queue; a
        # dedicated decode thread runs from_bytes (sha verify) + stage().
        # A full queue blocks the poller -- the mailbox then holds items,
        # which is the crash-safe backpressure (ack lags install as ever).
        # Default OFF: single poll thread, byte-identical behavior.
        self._recv_split = os.environ.get(
            "MESH_STATE_RECV_SPLIT",
            "1" if os.environ.get("MESH_FABRIC", "0") == "1" else "0",
        ) == "1"
        self._decode_queue: "queue.Queue | None" = None
        self._decoder: threading.Thread | None = None
        # Byte bound on the staged queue (item count alone could admit
        # gigabytes at the 64 MiB artifact limit). Producer blocks past
        # this; the mailbox holds the rest.
        self._decode_pending_bytes = 0
        self._decode_bytes_lock = threading.Lock()
        self._decode_max_bytes = int(
            os.environ.get(
                "MESH_STATE_RECV_SPLIT_MAX_BYTES", str(256 << 20)
            )
        )
        # CSRDA_FIREHOSE.md §3: RAM cap then disk, so Poll does not stall
        # when the decode queue is full. Ack still advances only on install.
        self._relora_spill = os.environ.get("MESH_PX_RELORA_HOSE_SPILL", "0") == "1"
        self._relora_spill_dir = None
        self._relora_spill_owned = False
        self._relora_spill_paths: dict[int, object] = {}
        self._relora_spill_bytes = 0
        self._relora_spill_cap = int(
            os.environ.get("MESH_PX_RELORA_HOSE_DISK_BYTES", str(512 << 20))
        )
        self._relora_spill_lock = threading.Lock()
        # Windowed, self-superseding evidence publish (atlas-f live
        # attribution, 2026-08-09): the per-batch BLOCKING unary Deliver
        # pinned all publish workers in RTT waits, backing the queue up
        # 64-362 deep -- which both starved sibling lanes of wire time and
        # fed the skew governor arrival-stale observations (the phantom
        # brake). Per OWNER: a supersede queue keyed by (expert, composer)
        # where a newer capture replaces an UNSENT older one (EF and
        # cadence already tolerate skipped snapshots -- shipping superseded
        # evidence is pure waste), pumped into K in-flight async Delivers
        # within a byte window. Workers block only on window ADMISSION
        # (bandwidth), never on RTT. Health alarms on head-of-line AGE, not
        # depth. Kill switch restores the legacy blocking path.
        self._evidence_windowed = os.environ.get(
            "MESH_EVIDENCE_PUBLISH_WINDOWED", "1"
        ) == "1"
        self._evidence_outbox_lock = threading.Lock()
        # owner -> {"pending": OrderedDict[key, (artifact, first_enqueued_s,
        # attempts)], "inflight": list[dict]}
        self._evidence_outboxes: dict[int, dict[str, object]] = {}
        self._evidence_window_bytes = int(
            float(os.environ.get("MESH_EVIDENCE_PUBLISH_WINDOW_MB", "12"))
            * (1 << 20)
        )
        self._evidence_window_inflight = max(
            1, int(os.environ.get("MESH_EVIDENCE_PUBLISH_INFLIGHT", "4"))
        )
        self._evidence_batch_items = max(
            1, int(os.environ.get("MESH_EVIDENCE_PUBLISH_BATCH_ITEMS", "32"))
        )
        self._evidence_hol_alarm_s = float(
            os.environ.get("MESH_EVIDENCE_PUBLISH_HOL_ALARM_S", "30")
        )
        self._evidence_hol_alarmed_at = 0.0
        # Owner-region mailbox homes (mailbox_homes.py, 2026-09-20): a
        # composer whose node is in MESH_BACKBONE_OWNER_REGION_MAP has its
        # mailbox on its REGION relay -- every Deliver addressed to it
        # (evidence_batch, repair_request, fold_policy_response,
        # epoch_nack) dials that relay, and it Polls that relay. One
        # canonical plane home held 125k evidence rows / 19.8 GB while
        # three identical relays held none. Unmapped composers (learners,
        # spare-slot joiners, every box under the old env) keep the
        # connection's relay: an absent map is the legacy path. A bad map
        # raises here, at boot, never mid-run.
        self._mailbox_homes = MailboxHomes.from_env()
        self._mailbox_channels: dict[str, object] = {}
        self._mailbox_stubs: dict[str, object] = {}
        self._mailbox_stub_lock = threading.Lock()
        if self._mailbox_homes:
            own_region = self._mailbox_homes.region_of(self.conn.composer_id)
            logger.info(
                "mailbox homes: composer=%d own_region=%s own_endpoint=%s "
                "mapped_nodes=%d regions=%s conn=%s",
                self.conn.composer_id, own_region,
                self._mailbox_homes.endpoint_of(self.conn.composer_id),
                len(self._mailbox_homes.owner_regions),
                sorted(self._mailbox_homes.regions()), self.conn.endpoint,
            )
        # Node-level state fan-in (D1a downlink dedup): with
        # MESH_FEDERATED_RELORA_STATE_SHM=1, only the node leader (LOCAL_RANK
        # 0) receives fold-state payloads from the wire; it hands them to the
        # other local ranks through a shared-memory directory. Paired with
        # MESH_BACKBONE_NODE_LEVEL_STATE=1 on the relays, the state downlink
        # per box drops from 8 identical copies to 1. Publishers also write
        # their OWN artifacts here so their node-mates never need the wire
        # copy (the server excludes the sender's whole node from fan-out).
        self._shm_dir: "Path | None" = None
        self._mail_shm_dir: "Path | None" = None
        self._node_poll = os.environ.get(
            "MESH_FABRIC_NODE_POLL",
            "1" if os.environ.get("MESH_FABRIC", "0") == "1" else "0",
        ) == "1"
        # Leader identity MUST come from the composer id, never LOCAL_RANK:
        # torchrun_isolate_local_device.py sets LOCAL_RANK=0 for EVERY rank
        # (per-rank device isolation), which made all 8 ranks believe they
        # were the leader -- nobody read the spool, the relay's node-level
        # fan-out only fed the true leader cid, and 7/8 ranks trained on
        # frozen expert bases (the 2026-08-06 c24shake trajectory deficit).
        # The relay picks min-cid-per-node as the recipient; mirror exactly
        # that: leader <=> composer_id is the smallest on its node span.
        _node_span = max(
            1,
            int(os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8")),
        )
        self._is_node_leader = (
            int(self.conn.composer_id) % _node_span
        ) == 0
        self._shm_seen: set[str] = set()
        if os.environ.get(
            "MESH_FEDERATED_RELORA_STATE_SHM",
            "1" if os.environ.get("MESH_FABRIC", "0") == "1" else "0",
        ) == "1":
            from pathlib import Path as _Path

            base = os.environ.get(
                "MESH_FEDERATED_RELORA_STATE_SHM_DIR", "/dev/shm"
            )
            # GENERATION-scoped (atlas-g 2026-08-09): a run-scoped dir let
            # the new generation inherit the dead generation's hand-off
            # files; the scan re-offered them every tick forever (800k+
            # identity drops per rank, fleet stalled at step 40). Epoch in
            # the path makes cross-generation contamination structurally
            # impossible; leftovers of OTHER generations are purged at boot.
            self._shm_dir = _shm_fanout_dir(
                base, self.conn.run_id, self.conn.membership_epoch
            )
            self._shm_dir.mkdir(parents=True, exist_ok=True)
            purged = _purge_foreign_generation_dirs(self._shm_dir)
            if purged:
                self.conn.record("state_shm_foreign_dirs_purged", float(purged))
            # start023 row 99: same-generation leftovers of a PREVIOUS process
            # (a from-zero restart keeps run id + epoch) are purged at boot and
            # fenced by an mtime floor in every scan.
            self._shm_floor_ns = int(time.time_ns()) - 30 * 1_000_000_000
            stale = _purge_stale_same_generation_files(self._shm_dir, self._shm_floor_ns)
            if stale:
                self.conn.record("state_shm_stale_files_purged", float(stale))
        self._mail_shm_dir = self._shm_dir
        if self._node_poll and self._mail_shm_dir is None:
            from pathlib import Path as _Path

            base = os.environ.get(
                "MESH_FEDERATED_RELORA_STATE_SHM_DIR", "/dev/shm"
            )
            self._mail_shm_dir = _shm_fanout_dir(
                base, self.conn.run_id, self.conn.membership_epoch
            )
            self._mail_shm_dir.mkdir(parents=True, exist_ok=True)
            _purge_foreign_generation_dirs(self._mail_shm_dir)
            if getattr(self, "_shm_floor_ns", None) is None:
                self._shm_floor_ns = int(time.time_ns()) - 30 * 1_000_000_000
            stale = _purge_stale_same_generation_files(self._mail_shm_dir, self._shm_floor_ns)
            if stale:
                self.conn.record("state_shm_stale_files_purged", float(stale))
        # Zombie-lineage defenses (atlas-g class): epoch-NACK bookkeeping and
        # the supervisor's CURRENT_LAUNCH beacon.
        self._epoch_nack_sent: dict[tuple[int, int], float] = {}
        self._epoch_nackers: dict[int, set[int]] = {}
        self._launch_beacon_checked = 0.0
        # Fix D STEP HEARTBEAT: a few-byte (node, step, stamp_ms) row
        # published from STEP 0 by the node-driving rank. 2026-08-14: the
        # mailbox fan-out lane sat behind evidence HOL (box-B
        # reason=no_data, 110-step sprint). Heartbeats now ride the
        # dedicated pub/sub topic -- own cursor, nobody acks, cannot be
        # blocked by evidence pages. note_local_step is a plain attribute
        # store (zero step-path cost); a daemon publishes at most every
        # MESH_STEP_HEARTBEAT_S (default 5s) and polls the topic every
        # second so a 45s freshness window actually sees peers.
        self._heartbeat_step: int | None = None
        # WP F additive heartbeat fields: the box's measured complete-
        # iteration period (the relay's cadence feed, PHASE_TRANSITION.md
        # 2.8) and its bounded ``transitioning`` record (2.6). Set by the
        # trainer through set_heartbeat_period / set_transitioning; absent
        # from the wire until set (older relays ignore them).
        self._heartbeat_step_s: float | None = None
        self._heartbeat_transition: dict | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_every_s = float(
            os.environ.get("MESH_STEP_HEARTBEAT_S", "5") or 5.0
        )

    # ---- lifecycle -------------------------------------------------------
    def start_server(self) -> None:
        """No inbound server exists by design; delivery is pull-based."""

    def connect_peers(self) -> None:
        # 180s (was 30): on a COLD gossip mesh (freshly restarted pxp2p
        # daemons fleet-wide, ae86/ae87 boot deaths) trainer daemons sit
        # outside the relay's topic mesh until grafted, and replies fall
        # back to lazy IHAVE/IWANT delivery. Register already survives
        # cold boot because its budget is minutes; Health's hard 30s was
        # the only boot-fatal short fuse. Warm-mesh boots still return in
        # milliseconds -- this is a ceiling, not a delay.
        response = self.conn.stub.Health(
            pb.HealthRequest(run_id=self.conn.run_id),
            timeout=float(
                os.environ.get("MESH_BACKBONE_HEALTH_TIMEOUT_S", "180")
            ),
        )
        if not response.healthy:
            raise BackboneError("backbone reports unhealthy")
        self.conn.record("backbone_health_ok")

    def attach_controller(self, controller) -> None:
        self._controller = controller
        try:
            setattr(controller, "_expert_mesh", self)
        except Exception:  # noqa: BLE001 - frozen/slotted mock controllers
            pass
        # Ingest heartbeats even if this box has not yet published a
        # step (the trailer, or a test receiver). The publisher still
        # starts lazily from note_local_step as well.
        self._ensure_heartbeat_thread()
        if self._recv_split:
            import queue as _queue

            self._decode_queue = _queue.Queue(maxsize=256)
            self._decoder = _mesh_threads.Thread(
                target=self._decode_loop,
                name=f"backbone-decode-{self.conn.composer_id}",
                daemon=True,
            )
            self._decoder.start()
        if self._relora_spill:
            from pathlib import Path as _Path
            import tempfile as _tempfile

            raw = os.environ.get("MESH_PX_RELORA_HOSE_SPILL_DIR", "").strip()
            if raw:
                self._relora_spill_dir = _Path(raw)
                self._relora_spill_dir.mkdir(parents=True, exist_ok=True)
                self._relora_spill_owned = False
            else:
                self._relora_spill_dir = _Path(
                    _tempfile.mkdtemp(prefix="mesh_relora_hose_")
                )
                self._relora_spill_owned = True
        # Review EVL-client r1 #1: every worker thread is CONSTRUCTED AND
        # ASSIGNED before the poller starts, so `_poll_loop` can never run
        # its legacy in-loop sibling sweep concurrently with the sweep
        # thread (it checks `_sibling_poller is None`).
        if (
            self._node_poll
            and self._is_node_leader
            and os.environ.get("MESH_BACKBONE_SIBLING_POLL_THREAD", "1") != "0"
        ):
            self._sibling_poller = _mesh_threads.Thread(
                target=self._sibling_poll_loop,
                name=f"backbone-siblings-{self.conn.composer_id}",
                daemon=True,
            )
        if getattr(self, "_evl_enabled", False) and (
            self._is_node_leader or not self._node_poll or self._shm_dir is None
        ):
            # EVL §3.4: pull-based state sync. Leader only when node-mates
            # take the shm hand-off; every rank otherwise (Review r1 #7).
            self._evl_lane_started_at = time.monotonic()
            self._evl_syncer = _mesh_threads.Thread(
                target=self._evl_sync_loop,
                name=f"backbone-evl-sync-{self.conn.composer_id}",
                daemon=True,
            )
        elif (
            getattr(self, "_evl_enabled", False)
            and os.environ.get("MESH_EVL_MATE_GAP_SYNC", "1") != "0"
        ):
            # baseskew: a node-mate has no sync of its own -- the leader's
            # page is planned against the LEADER's have-vector, so a rank
            # that fell one version behind could only heal through an
            # owner-minted keyframe (minutes). This thread asks the relay
            # for exactly the keys this rank missed, nothing on the happy
            # path.
            self._evl_mate_syncer = _mesh_threads.Thread(
                target=self._evl_mate_loop,
                name=f"backbone-evl-mate-{self.conn.composer_id}",
                daemon=True,
            )
        # Stage A4: the repair-request pump is its own thread on EVERY rank
        # (Review r1 #5: 64 synchronous, retried Delivers must never sit on
        # the poll thread between two mailbox drains).
        self._repair_pump = _mesh_threads.Thread(
            target=self._repair_request_loop,
            name=f"backbone-repair-rq-{self.conn.composer_id}",
            daemon=True,
        )
        self._poller = _mesh_threads.Thread(
            target=self._poll_loop,
            name=f"backbone-poll-{self.conn.composer_id}",
            daemon=True,
        )
        if self._sibling_poller is not None:
            self._sibling_poller.start()
        if self._evl_syncer is not None:
            self._evl_syncer.start()
        if self._evl_mate_syncer is not None:
            self._evl_mate_syncer.start()
        self._repair_pump.start()
        self._poller.start()

    # ---- step heartbeat (fix D) ------------------------------------------
    def note_local_step(self, step: int) -> None:
        """Record the local training step for heartbeat publication.

        Plain attribute store -- zero cost on the step path. The trainer
        calls this every step from the node-driving rank; the daemon
        (spawned lazily on first note) publishes at most every
        MESH_STEP_HEARTBEAT_S so the WAN sees a few bytes per interval,
        never per step.
        """
        self._heartbeat_step = int(step)

    def set_heartbeat_period(self, step_s: float | None) -> None:
        """The box's measured complete-iteration period, carried on every
        step heartbeat (the relay scales its clocks by the fleet p50;
        PHASE_TRANSITION.md 2.8). None clears it. Transition steps must
        not be fed here (2.7): the trainer's aligner skips them and the
        relay drops samples from a transitioning box anyway."""
        if step_s is None or not (float(step_s) > 0.0):
            self._heartbeat_step_s = None
        else:
            self._heartbeat_step_s = float(step_s)

    def set_transitioning(self, record) -> None:
        """Announce / clear this box's bounded ``transitioning`` state
        (mesh/runtime/transition_liveness.TransitionRecord or its payload
        dict; None = not transitioning). Carried on every heartbeat until
        cleared; the relay, governor and syncer treat the box as alive but
        excused until the record's deadline, failed past it."""
        if record is None:
            self._heartbeat_transition = None
            return
        payload = record.to_payload() if hasattr(record, "to_payload") else dict(record)
        self._heartbeat_transition = payload
        self._ensure_heartbeat_thread()

    def _ensure_heartbeat_thread(self) -> None:
        if self._heartbeat_thread is not None or self._stop.is_set():
            return
        self._heartbeat_thread = _mesh_threads.Thread(
            target=self._heartbeat_loop,
            name=f"backbone-heartbeat-{self.conn.composer_id}",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def _periodic_reregister(self) -> dict:
        """LIGHT re-register (Review confirm regressions #3/#4; final2 P0#5):
        short direct RPCs -- never the full register() ladder (blocks
        heartbeats for a whole outage) nor its plane-home thread spawner.
        It must renew on EVERY plane home this composer JOINed (ctl AND
        owner/ckpt homes): the default stub routes to ctl only, so a
        bounced owner/ckpt relay's recovered rows were never healed.
        accepted=False is a NACK, not success (final2 P3).

        start022 (2026-09-09): every box counted 2 failures per cycle --
        the owner and ckpt plane-home registers -- while the ctl register
        succeeded 57/57. Those two rode the gossip retransmit lane with a
        hard 10 s budget, below both the JOIN budget the start-up path uses
        for the same RPC (MESH_PLANE_HOME_JOIN_S, 20 s) and the fabric's
        own ACK budget (MESH_FABRIC_RPC_ACK_S, 25 s), and the exception
        was swallowed. Now: the JOIN budget, one rate-limited log line per
        destination with the exception text, and per-channel counters.
        Returns {"ok": n, "nacks": n, "failures": n, "dests": n}."""
        from mesh.runtime.fabric.channels import channel_peers as _rr_channel_peers
        from mesh.runtime.fabric.stub import (
            FabricStub as _RRStub,
            resolve_fabric_peer as _rr_resolve,
        )

        _rereg = pb.MembershipRequest(
            run_id=self.conn.run_id,
            composer_id=self.conn.composer_id,
            node_id=self.conn.node_id,
            weight=self.conn.weight,
            region=self.conn.region,
            world_size=self.conn.world_size,
            node_count=self.conn.node_count,
        )
        try:
            join_s = float(os.environ.get("MESH_PLANE_HOME_JOIN_S", "20") or 20)
        except ValueError:
            join_s = 20.0
        try:
            ctl_s = float(os.environ.get("MESH_BACKBONE_REREGISTER_CTL_S", "10") or 10)
        except ValueError:
            ctl_s = 10.0
        dests: list[tuple[str, str | None, float]] = [("ctl", None, ctl_s)]
        try:
            _rr_rank = int(os.environ.get("RANK", "0") or 0)
            _rr_seen = set()
            for _ch, _peer in _rr_channel_peers().items():
                if not _peer or not should_register_plane_home(
                    _ch, composer_id=int(self.conn.composer_id), rank=_rr_rank,
                ):
                    continue
                _dest = _rr_resolve(_peer) or _peer
                if _dest and _dest not in _rr_seen:
                    _rr_seen.add(_dest)
                    dests.append((str(_ch), _dest, join_s))
        except Exception:  # noqa: BLE001 - fabric off
            pass
        counts = {"ok": 0, "nacks": 0, "failures": 0, "dests": len(dests)}
        logged = getattr(self, "_reregister_failures_logged", None)
        if logged is None:
            logged = self._reregister_failures_logged = {}
        for channel, dest, budget in dests:
            try:
                if dest is None:
                    _rr_fn = getattr(self.conn, "register_metadata_fn", None)
                    _rr_md = _rr_fn() if callable(_rr_fn) else None
                    _rr_with = getattr(self.conn, "_with_register_auth", None)
                    if callable(_rr_with):
                        _rr_md = _rr_with(_rr_md, _rereg)
                    ack = self.conn.stub.Register(
                        _rereg, timeout=budget, **({"metadata": _rr_md} if _rr_md else {})
                    )
                else:
                    ack = _RRStub(self.conn.bus, dest_peer=dest).Register(
                        _rereg, timeout=budget, dest=dest,
                    )
                if getattr(ack, "accepted", False):
                    counts["ok"] += 1
                    self.conn.record(f"periodic_reregister_ok:{channel}")
                else:
                    counts["nacks"] += 1
                    self.conn.record("periodic_reregister_nacks")
                    self.conn.record(f"periodic_reregister_nacks:{channel}")
            except Exception as exc:  # noqa: BLE001
                counts["failures"] += 1
                self.conn.record("periodic_reregister_failures")
                self.conn.record(f"periodic_reregister_failures:{channel}")
                n = int(logged.get(channel, 0)) + 1
                logged[channel] = n
                if n == 1 or n % 16 == 0:
                    logger.warning(
                        "periodic re-register failed channel=%s dest=%s budget=%.0fs "
                        "(%d so far): %s: %s",
                        channel, (dest or "default")[-12:], budget, n,
                        type(exc).__name__, str(exc)[:200],
                    )
        if counts["ok"]:
            self.conn.record("periodic_reregisters")
        return counts

    def _heartbeat_loop(self) -> None:
        """Publish + ingest (node, step, stamp_ms) on the dedicated topic.

        Off-thread: a relay hiccup costs the heartbeat interval, never a
        training step. The topic is a reserved mailbox slot with a
        per-subscriber cursor and no ack, so evidence HOL cannot hide a
        beat. Fail-open -- receivers age silent peers out of
        peer_fleet_steps, so a dead publisher can slow nobody down.
        """
        import json as _json

        bus = BackbonePubSub(self.conn, wait_ms=0)
        # The beat carries this client's sender statement (its learner session or its
        # member's node key): a relay serving learners takes no control item without one.
        bus.sign_fn = lambda dest, payload, idem: self._sign_sender_statement(
            dest=dest, payload=payload, idem=idem, kind="pubsub")
        bus.subscribe(_STEP_HEARTBEAT_TOPIC)
        last_publish = 0.0
        poll_s = min(1.0, max(0.25, self._heartbeat_every_s))
        # Fabric: 8 ranks share one sidecar drain. Only the node leader
        # publishes and reads step_hb.{node} topics so a sibling cannot
        # steal the governor's beats (aa18: hb_received never moved,
        # peers_known=0, box A free-ran +200 steps).
        _hb_bus = getattr(self.conn, "bus", None)
        sidecar = getattr(_hb_bus, "sidecar", None)
        own_hb_topic = f"mesh/step_hb/{int(self.conn.node_id)}"
        if sidecar is not None and self._is_node_leader:
            # ensure_topic (not bare subscribe): heartbeat topics must be
            # in the replay registry or a sidecar restart silently
            # deafens the governor to every peer (B3+ P1 — bare
            # subscribes were invisible to the recovery coordinator).
            _hb_ensure = getattr(_hb_bus, "ensure_topic", None)
            _hb_sub = _hb_ensure if callable(_hb_ensure) else sidecar.subscribe
            try:
                _hb_sub(own_hb_topic)
                for peer_node in range(32):
                    if peer_node != int(self.conn.node_id):
                        _hb_sub(f"mesh/step_hb/{peer_node}")
            except Exception:  # noqa: BLE001
                sidecar = None
        elif not self._is_node_leader:
            sidecar = None
        try:
            from mesh.runtime.fleet_generation import fleet_generation_id

            _own_gen = str(fleet_generation_id() or "")
        except Exception:  # noqa: BLE001
            _own_gen = ""
        _reregister_s = float(
            os.environ.get("MESH_BACKBONE_REREGISTER_S", "180") or 180.0
        )
        _last_reregister = time.monotonic()
        while not self._stop.wait(poll_s):
            if STALE_GENERATION_EVENT.is_set():
                logger.error("heartbeat/register loop stopping: stale generation")
                return
            now_mono = time.monotonic()
            # ae95: reap completed deliver futures on the heartbeat tick,
            # not only when a lane sends again (quiet lanes left acked
            # sends "inflight" for minutes).
            try:
                self._reap_all_evidence_outboxes()
            except Exception:  # noqa: BLE001
                pass
            # PERIODIC RE-REGISTER (Review confirm #1/#2): a relay that
            # crash-restarted mid-run recovers members as non-live rows
            # that ordinary contact deliberately cannot heal — only a
            # fresh Register re-admits (and now re-propagates). Clients
            # historically registered once at construction, so a bounced
            # relay left the fleet expected-empty until generation roll.
            # Idempotent and cheap; same-generation registers are always
            # accepted.
            if (
                _reregister_s > 0
                and now_mono - _last_reregister >= _reregister_s
            ):
                _last_reregister = now_mono
                try:
                    self._periodic_reregister()
                except Exception:  # noqa: BLE001 - fail-open, retry next
                    self.conn.record("periodic_reregister_failures")
            step = self._heartbeat_step
            if (
                step is not None
                and (now_mono - last_publish) >= self._heartbeat_every_s
            ):
                stamp_ms = int(time.time() * 1000.0)
                _hb_doc = {
                    # Generation scoping: two fleets sharing relays
                    # (e.g. parallel diagnostic arms) must not feed
                    # each other's governors. Rows without a gen are
                    # accepted for compatibility.
                    "gen": _own_gen,
                    "node": int(self.conn.node_id),
                    "step": int(step),
                    "stamp_ms": stamp_ms,
                }
                _hb_step_s = self._heartbeat_step_s
                if _hb_step_s is not None and float(_hb_step_s) > 0.0:
                    _hb_doc["step_s"] = float(_hb_step_s)
                _hb_tr = self._heartbeat_transition
                if _hb_tr:
                    _hb_doc["transitioning"] = dict(_hb_tr)
                wire = _json.dumps(_hb_doc, sort_keys=True)
                try:
                    posted = False
                    if sidecar is not None:
                        try:
                            sidecar.publish(own_hb_topic, wire)
                            posted = True
                        except Exception:  # noqa: BLE001
                            pass
                    posted = bus.publish(_STEP_HEARTBEAT_TOPIC, wire) or posted
                    # Mailbox fan-out is the ORIGINAL receiver path and is
                    # now off by default: it wrote one mailbox row per
                    # composer per beat (33.8k rows for one ae47 generation
                    # on the ctl home) and those rows sit in the very
                    # mailbox the exact/tree round lane must Poll. ae51/ae52
                    # starved on exactly that lane -- norms_residual
                    # submitted=33 applied=8 failed=23, router/gdn2_scalars
                    # timing out at 300s -- while the topic lane delivered
                    # fine (`step_heartbeat_telemetry lane=pubsub
                    # received=6492`). Both topic publishes above stay, and
                    # observe_peer_step is stamp-ordered so a duplicate beat
                    # was always a no-op. Set
                    # MESH_STEP_HEARTBEAT_MAILBOX_FANOUT=1 to restore.
                    if os.environ.get(
                        "MESH_STEP_HEARTBEAT_MAILBOX_FANOUT", "0"
                    ) == "1":
                        try:
                            self._deliver(
                                dest=_FANOUT_ALL_SLOT,
                                payload=wire.encode("utf-8"),
                                kind="step_heartbeat",
                                idem=(
                                    f"hb:{self.conn.node_id}:"
                                    f"{self.conn.composer_id}:{stamp_ms}"
                                ),
                            )
                            posted = True
                        except Exception:  # noqa: BLE001
                            pass
                    if posted:
                        self.conn.record("step_heartbeats_sent")
                    else:
                        self.conn.record("step_heartbeat_failures")
                    # B3 (round-2): advance the schedule on FAILURE too.
                    # Leaving last_publish stale made the loop retry every
                    # tick — with a blocking transport that head-of-line
                    # starved RX indefinitely (the b010 send_failures-
                    # forever shape). One attempt per cadence, always.
                    last_publish = now_mono
                except Exception:  # noqa: BLE001 - fail-open by design
                    self.conn.record("step_heartbeat_failures")
                    last_publish = now_mono
            try:
                if sidecar is not None:
                    for peer_node in range(32):
                        if peer_node == int(self.conn.node_id):
                            continue
                        for raw in sidecar.messages(f"mesh/step_hb/{peer_node}") or []:
                            try:
                                if isinstance(raw, dict):
                                    row = raw
                                else:
                                    row = _json.loads(raw)
                                row_gen = str(row.get("gen", "") or "")
                                if row_gen and _own_gen and row_gen != _own_gen:
                                    continue
                                observe = getattr(
                                    self._controller, "observe_peer_step", None
                                )
                                if observe is not None:
                                    observe(
                                        node=int(row["node"]),
                                        step=int(row["step"]),
                                        stamp_ms=int(row.get("stamp_ms", 0) or 0),
                                    )
                                self.conn.record("step_heartbeats_received")
                            except Exception:  # noqa: BLE001
                                self.conn.record("step_heartbeat_decode_failures")
                for raw in bus.messages(_STEP_HEARTBEAT_TOPIC):
                    try:
                        row = _json.loads(raw)
                        row_gen = str(row.get("gen", "") or "")
                        if row_gen and _own_gen and row_gen != _own_gen:
                            continue
                        peer = int(row["node"])
                        if peer == int(self.conn.node_id):
                            continue
                        observe = getattr(
                            self._controller, "observe_peer_step", None
                        )
                        if observe is not None:
                            observe(
                                node=peer,
                                step=int(row["step"]),
                                stamp_ms=int(row.get("stamp_ms", 0) or 0),
                            )
                        self.conn.record("step_heartbeats_received")
                    except Exception:  # noqa: BLE001
                        self.conn.record("step_heartbeat_decode_failures")
            except Exception:  # noqa: BLE001 - fail-open
                # B3 (round-2): RX failures get their OWN counter — b010
                # telemetry conflated them into send_failures, hiding
                # which direction of the heartbeat plane was dead.
                self.conn.record("step_heartbeat_rx_failures")
            if now_mono - getattr(self, "_hb_telemetry_at", 0.0) >= 60.0:
                self._hb_telemetry_at = now_mono
                print(
                    "step_heartbeat_telemetry="
                    + _json.dumps(
                        {
                            "node": int(self.conn.node_id),
                            "step": int(step) if step is not None else None,
                            "lane": "pubsub",
                            "topic": _STEP_HEARTBEAT_TOPIC,
                            "sent": int(
                                self.conn.metrics.get(
                                    "step_heartbeats_sent", 0
                                )
                            ),
                            "send_failures": int(
                                self.conn.metrics.get(
                                    "step_heartbeat_failures", 0
                                )
                            ),
                            "received": int(
                                self.conn.metrics.get(
                                    "step_heartbeats_received", 0
                                )
                            ),
                            "rx_failures": int(
                                self.conn.metrics.get(
                                    "step_heartbeat_rx_failures", 0
                                )
                            ),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    def close(self) -> None:
        self._stop.set()
        # Give the evidence window one bounded drain: queued rows are
        # regenerable, but flushing what is already packed is free.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with self._evidence_outbox_lock:
                for owner in list(self._evidence_outboxes):
                    self._pump_evidence_outbox(owner)
                remaining = sum(
                    len(outbox["pending"]) + len(outbox["inflight"])
                    for outbox in self._evidence_outboxes.values()
                )
            if remaining == 0:
                break
            time.sleep(0.05)
        if self._poller is not None:
            self._poller.join(timeout=5.0)
        if self._sibling_poller is not None:
            self._sibling_poller.join(timeout=5.0)
        if self._evl_syncer is not None:
            self._evl_syncer.join(timeout=5.0)
        if getattr(self, "_evl_mate_syncer", None) is not None:
            self._evl_mate_syncer.join(timeout=5.0)
        if getattr(self, "_repair_pump", None) is not None:
            self._repair_pump.join(timeout=5.0)
        lock = getattr(self, "_evl_stub_lock", None)
        if lock is None:
            lock = self._evl_stub_lock = threading.Lock()
        with lock:
            self._evl_closed = True
            channel = getattr(self, "_evl_channel", None)
            self._evl_channel = None
            self._evl_stub_obj = None
        if channel is not None:
            try:
                channel.close()   # cancels active calls on this channel
            except Exception:  # noqa: BLE001
                pass
        pool = getattr(self, "_evl_pool", None)
        if pool is not None:
            pool.close()
        mailbox_lock = getattr(self, "_mailbox_stub_lock", None)
        if mailbox_lock is not None:
            with mailbox_lock:
                extra = list(self._mailbox_channels.values())
                self._mailbox_channels.clear()
                self._mailbox_stubs.clear()
            for extra_channel in extra:
                try:
                    extra_channel.close()
                except Exception:  # noqa: BLE001
                    pass
        if self._decoder is not None:
            self._decoder.join(timeout=5.0)
        if getattr(self, "_relora_spill_owned", False) and getattr(
            self, "_relora_spill_dir", None
        ) is not None:
            import shutil as _shutil

            _shutil.rmtree(self._relora_spill_dir, ignore_errors=True)

    def metrics(self) -> dict[str, float]:
        return dict(self.conn.metrics)

    def _queue_unowned_evidence(self, artifacts) -> int:
        """Bounded queue for evidence targeting currently unowned (FROZEN) blocks."""
        queued = 0
        evicted = 0
        with self._unowned_evidence_lock:
            total = sum(len(q) for q in self._unowned_evidence_queue.values())
            for art in artifacts:
                key = getattr(getattr(art, "manifest", None), "key", None)
                q = self._unowned_evidence_queue.get(key)
                if q is None:
                    q = deque(maxlen=self._unowned_evidence_max_per_key)
                    self._unowned_evidence_queue[key] = q
                if len(q) >= self._unowned_evidence_max_per_key:
                    evicted += 1
                    total = max(0, total - 1)
                elif total >= self._unowned_evidence_max_total:
                    # Evict oldest item from the largest key queue.
                    largest_k = max(self._unowned_evidence_queue, key=lambda k: len(self._unowned_evidence_queue[k]))
                    if self._unowned_evidence_queue[largest_k]:
                        self._unowned_evidence_queue[largest_k].popleft()
                        evicted += 1
                        total = max(0, total - 1)
                q.append(art)
                queued += 1
                total += 1
        if queued:
            self.conn.record("evidence_unowned_queued", float(queued))
        if evicted:
            self.conn.record("evidence_unowned_evicted", float(evicted))
        return queued

    def flush_unowned_evidence_for_keys(self, keys) -> int:
        """Deliver queued unowned-block evidence for ``keys`` once an owner is ACTIVE."""
        key_set = set(keys)
        if not key_set:
            return 0
        to_send: list[Any] = []
        with self._unowned_evidence_lock:
            for k in list(self._unowned_evidence_queue.keys()):
                if k in key_set:
                    q = self._unowned_evidence_queue.pop(k)
                    to_send.extend(q)
        flushed = 0
        for art in to_send:
            try:
                res = self.send_evidence(art)
                if isinstance(res, dict) and res.get("status") != "retryable_block_unowned":
                    flushed += 1
            except Exception:  # noqa: BLE001
                self.conn.record("evidence_unowned_flush_failures")
        if flushed:
            self.conn.record("evidence_unowned_flushed", float(flushed))
        return flushed

    # ---- send ------------------------------------------------------------
    def send_evidence(self, artifact) -> object:
        return self.send_evidence_batch([artifact])

    def send_evidence_batch(self, artifacts) -> object:
        artifacts = list(artifacts)
        if not artifacts:
            return {"status": "empty"}
        if getattr(self, "record_recent_evidence_for_failover", False):
            from mesh.runtime.active_assignment import publishing_owner as _pub_owner

            unowned_arts = []
            owned_arts = []
            for a in artifacts:
                pub_cid = _pub_owner(
                    a.manifest.key.expert_id,
                    self.world_size,
                    layer_index=a.manifest.key.layer_index,
                )
                if pub_cid < 0:
                    unowned_arts.append(a)
                else:
                    owned_arts.append(a)
            if unowned_arts and not owned_arts:
                queued = self._queue_unowned_evidence(unowned_arts)
                return {
                    "status": "retryable_block_unowned",
                    "count": len(unowned_arts),
                    "queued": queued,
                    "retryable": True,
                }
            if unowned_arts:
                self._queue_unowned_evidence(unowned_arts)
                artifacts = owned_arts
        owners = {
            physical_owner(
                a.manifest.key.expert_id,
                self.world_size,
                layer_index=a.manifest.key.layer_index,
            )
            for a in artifacts
        }
        if len(owners) != 1:
            raise BackboneError(f"evidence batch spans owners {sorted(owners)}")
        owner = owners.pop()
        if owner == self.conn.composer_id:
            # Local fold: never touch the network for our own evidence.
            for artifact in artifacts:
                self._controller.receive_evidence(
                    artifact.manifest.composer_id, artifact
                )
            self.conn.record("evidence_local", float(len(artifacts)))
            return {"status": "local", "count": len(artifacts)}

        # Keep bounded recent-evidence replay buffer per remote owner (only when
        # dynamic ownership epochs are active) so if an owner dies and a failover
        # epoch reassigns its blocks within the window, learners resend recent
        # un-folded evidence to the new writer.
        if getattr(self, "record_recent_evidence_for_failover", False):
            now_mono = time.monotonic()
            with self._recent_evidence_lock:
                buf = self._recent_evidence_replay.get(int(owner))
                if buf is None:
                    buf = deque(maxlen=64)
                    self._recent_evidence_replay[int(owner)] = buf
                for artifact in artifacts:
                    buf.append((now_mono, artifact))

        if self._evidence_windowed:
            return self._send_evidence_windowed(owner, artifacts)
        payload, idem = self._pack_evidence_payload(artifacts)
        ack = self._deliver(
            dest=owner, payload=payload, kind="evidence_batch", idem=idem
        )
        if (not ack.accepted and is_drop_nack(ack.error)
                and self._owner_locally_dead(owner, ack.error)):
            # Queue identities BEFORE returning a completion: the controller
            # skips upload commits and releases these captures on its poll.
            for artifact in artifacts:
                self._controller._drop_unspoolable_delta(artifact)
            self._note_evidence_dropped_dead_owner(owner, len(artifacts), ack.error)
            return {
                "status": "dropped_dead_owner",
                "count": len(artifacts),
                "owner": int(owner),
                "error": str(ack.error)[:200],
            }
        if (not ack.accepted and str(ack.error or "").startswith("retryable:block_unowned")
                and getattr(self, "record_recent_evidence_for_failover", False)):
            queued = self._queue_unowned_evidence(artifacts)
            return {
                "status": "retryable_block_unowned",
                "count": len(artifacts),
                "queued": queued,
                "retryable": True,
                "error": str(ack.error)[:200],
            }
        if not ack.accepted:
            raise BackboneError(f"backbone refused evidence for {owner}: {ack.error}")
        self.conn.record("evidence_sent", float(len(artifacts)))
        self.conn.record("evidence_sent_bytes", float(len(payload)))
        return {
            "status": "duplicate" if ack.duplicate else "stored",
            "count": len(artifacts),
        }

    @staticmethod
    def _pack_evidence_payload(artifacts) -> tuple[bytes, str]:
        from mesh.runtime.federated_relora_evidence_batch import (
            pack_evidence_batch,
        )

        payload = pack_evidence_batch(a.to_bytes() for a in artifacts)
        import hashlib as _hashlib

        # Identity binds EVERY member (Review round-2 #9): first+count let
        # [A,B] and [A,C] alias at the relay's dedup window, silently
        # dropping the second batch's unique member.
        membership = _hashlib.blake2b(
            "\n".join(
                a.manifest.idempotency_key for a in artifacts
            ).encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        idem = (
            artifacts[0].manifest.idempotency_key
            + f"+{len(artifacts)}:{membership}"
        )
        return payload, idem

    def _send_evidence_windowed(self, owner: int, artifacts) -> dict:
        """Enqueue-supersede-pump; block only on window admission."""
        self._check_launch_beacon()
        now = time.monotonic()
        superseded = 0
        with self._evidence_outbox_lock:
            outbox = self._evidence_outboxes.setdefault(
                owner, {"pending": {}, "inflight": []}
            )
            pending = outbox["pending"]
            for artifact in artifacts:
                manifest = artifact.manifest
                slot = (
                    manifest.key.layer_index,
                    manifest.key.expert_id,
                    int(manifest.composer_id),
                )
                held = pending.get(slot)
                if held is not None:
                    if (
                        int(manifest.snapshot_sequence)
                        < int(held[0].manifest.snapshot_sequence)
                    ):
                        continue  # an even newer capture is already queued
                    superseded += 1
                    # Newest capture wins; the superseded row keeps the
                    # ORIGINAL enqueue time so head-of-line age stays honest.
                    pending[slot] = (artifact, held[1], 0)
                else:
                    pending[slot] = (artifact, now, 0)
            self._pump_evidence_outbox(owner)
        if superseded:
            self.conn.record("evidence_superseded_unsent", float(superseded))
        # Admission backpressure: bandwidth-bound, never RTT-bound. Wait
        # only while MORE than a full extra window is queued.
        waited_since = time.monotonic()
        while True:
            with self._evidence_outbox_lock:
                outbox = self._evidence_outboxes.get(owner)
                pending_bytes = sum(
                    entry[0].wire_bytes
                    for entry in outbox["pending"].values()
                )
                if pending_bytes <= self._evidence_window_bytes:
                    break
                self._pump_evidence_outbox(owner)
            if time.monotonic() - waited_since > 5.0:
                self.conn.record("evidence_window_admission_timeouts")
                break
            time.sleep(0.02)
        return {"status": "windowed", "count": len(artifacts)}

    def _reap_all_evidence_outboxes(self) -> None:
        """Background reaper (ae95 postmortem): completed deliver futures
        were only collected when the SAME owner lane sent again, so a
        quiet lane left finished sends 'inflight' for minutes -- inflating
        HOL alarm ages, my rtt instrumentation, and triggering timeout
        retries of already-acked batches. Tick every lane on the
        heartbeat cadence instead."""
        with self._evidence_outbox_lock:
            for owner in list(self._evidence_outboxes):
                try:
                    self._pump_evidence_outbox(owner)
                except Exception:  # noqa: BLE001 - reaper must not die
                    logger.exception("evidence outbox reap failed o=%d", owner)

    def _pump_evidence_outbox(self, owner: int) -> None:
        """Reap finished sends and refill the in-flight window.

        Caller holds ``_evidence_outbox_lock``.
        """
        outbox = self._evidence_outboxes.get(owner)
        if outbox is None:
            return
        pending = outbox["pending"]
        inflight = outbox["inflight"]
        still: list[dict] = []
        for entry in inflight:
            future = entry["future"]
            if not future.done():
                still.append(entry)
                continue
            try:
                ack = future.result()
            except grpc.RpcError as exc:
                self.conn.record("deliver_retries")
                # ae94 diagnosis: acks reach the mux yet futures time out.
                # Name the failing idem so the miss is greppable against
                # the relay's TRACE and the mux log.
                _fl = getattr(self, "_deliver_fail_logged", 0)
                if _fl < 40:
                    self._deliver_fail_logged = _fl + 1
                    print(
                        "deliver_ack_MISS "
                        f"idem={str(entry.get('idem'))[:80]} "
                        f"age_s={time.monotonic() - float(entry.get('sent_at') or 0):.0f} "
                        f"err={exc.code()}",
                        flush=True,
                    )
                self._requeue_evidence_entry(
                    pending, entry, f"rpc {exc.code()}"
                )
                continue
            if (not ack.accepted and is_drop_nack(ack.error)
                    and self._owner_locally_dead(owner, ack.error)):
                # A relay restart alone is not evidence that the owner died.
                self._note_evidence_dropped_dead_owner(
                    owner, len(entry["artifacts"]), ack.error
                )
                continue
            if not ack.accepted:
                self._requeue_evidence_entry(
                    pending, entry, str(ack.error)
                )
                continue
            _ok = getattr(self, "_deliver_ok_logged", 0)
            if _ok < 20 or _ok % 100 == 0:
                self._deliver_ok_logged = _ok + 1
                print(
                    "deliver_ack_OK "
                    f"rtt_s={time.monotonic() - float(entry.get('sent_at') or 0):.1f} "
                    f"idem={str(entry.get('idem'))[:60]}",
                    flush=True,
                )
            else:
                self._deliver_ok_logged = _ok + 1
            self.conn.record("evidence_sent", float(len(entry["artifacts"])))
            self.conn.record("evidence_sent_bytes", float(entry["bytes"]))
            self.conn.record_wire(
                "tx", "relora_evidence_batch", entry["bytes"]
            )
        outbox["inflight"] = still
        inflight = still
        inflight_bytes = sum(entry["bytes"] for entry in inflight)
        while (
            pending
            and len(inflight) < self._evidence_window_inflight
            and inflight_bytes < self._evidence_window_bytes
        ):
            batch_slots = list(pending.keys())[: self._evidence_batch_items]
            batch_entries = [pending.pop(slot) for slot in batch_slots]
            batch_artifacts = [entry[0] for entry in batch_entries]
            payload, idem = self._pack_evidence_payload(batch_artifacts)
            frames = list(
                self._deliver_frames(
                    dest=owner,
                    payload=payload,
                    kind="evidence_batch",
                    idem=idem,
                )
            )
            future = self._mailbox_stub_for(owner).Deliver.future(
                iter(frames), timeout=self.deliver_timeout_s
            )
            inflight.append(
                {
                    "future": future,
                    "sent_at": time.monotonic(),
                    "idem": idem,
                    "artifacts": batch_artifacts,
                    "entries": batch_entries,
                    "bytes": len(payload),
                    "sent_at": time.monotonic(),
                }
            )
            inflight_bytes += len(payload)
        # Health rides head-of-line AGE, never depth: a deep-but-moving
        # queue is bandwidth doing its job; an OLD head is a stall.
        oldest = min(
            [entry[1] for entry in pending.values()]
            + [
                min(inner[1] for inner in entry["entries"])
                for entry in inflight
            ],
            default=None,
        )
        if oldest is not None:
            age = time.monotonic() - oldest
            self.conn.metrics["evidence_publish_hol_age_s"] = age
            if (
                age > self._evidence_hol_alarm_s
                and time.monotonic() - self._evidence_hol_alarmed_at > 30.0
            ):
                self._evidence_hol_alarmed_at = time.monotonic()
                self.conn.record("evidence_publish_hol_alarms")
                print(
                    "evidence_publish_hol_ALARM="
                    f"{{'owner': {owner}, 'age_s': {age:.1f}, "
                    f"'pending': {len(pending)}, "
                    f"'inflight': {len(inflight)}}}",
                    flush=True,
                )

    def _owner_locally_dead(self, owner: int, error: object) -> bool:
        """Require a known local heartbeat older than the relay's horizon.

        Heartbeats are keyed by physical node, not composer. Missing local
        history (including startup) cannot corroborate a retirement verdict.
        """
        match = re.search(r"no liveness for ([0-9]+(?:\.[0-9]+)?)s", str(error))
        controller = getattr(self, "_controller", None)
        snapshot = getattr(controller, "peer_step_rows", None)
        if match is None or snapshot is None:
            return False
        span = max(1, int(os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8")))
        row = snapshot().get(int(owner) // span)
        if row is None:
            return False
        try:
            stamp = float(row[1])
            horizon = float(match.group(1))
            return stamp > 0 and horizon > 0 and time.time() - stamp >= horizon
        except (TypeError, ValueError, IndexError):
            return False

    def _note_evidence_dropped_dead_owner(
        self, owner: int, count: int, error: object
    ) -> None:
        """Count + one log line per owner per minute for a mailbox_retired
        drop (evidence for an owner the relay no longer serves)."""
        self.conn.record("evidence_publish_dropped", float(count))
        self.conn.record("evidence_dropped_dead_owner", float(count))
        logged = getattr(self, "_dead_owner_drop_logged_at", None)
        if logged is None:
            logged = self._dead_owner_drop_logged_at = {}
        now = time.monotonic()
        if now - logged.get(int(owner), -1e9) < 60.0:
            return
        logged[int(owner)] = now
        print(
            "evidence_dropped_dead_owner="
            + json.dumps(
                {"owner": int(owner), "rows": int(count),
                 "error": str(error)[:160]},
                sort_keys=True,
            ),
            flush=True,
        )

    def _requeue_evidence_entry(
        self, pending: dict, entry: dict, reason: str
    ) -> None:
        """Failed window send: re-supersede its artifacts or drop at cap."""
        dropped = 0
        for artifact, enqueued_at, attempts in entry["entries"]:
            if attempts + 1 >= 3:
                dropped += 1
                continue
            manifest = artifact.manifest
            slot = (
                manifest.key.layer_index,
                manifest.key.expert_id,
                int(manifest.composer_id),
            )
            held = pending.get(slot)
            if held is not None and int(
                held[0].manifest.snapshot_sequence
            ) >= int(manifest.snapshot_sequence):
                continue  # a newer capture superseded this row meanwhile
            pending[slot] = (artifact, enqueued_at, attempts + 1)
        if dropped:
            # Evidence is regenerable: the unacked-delta valve forces the
            # next capture ABSOLUTE, so a dropped row is one cadence of
            # delay, not loss.
            self.conn.record("evidence_publish_dropped", float(dropped))
            _logged = getattr(self, "_evidence_drop_logged", 0)
            self._evidence_drop_logged = _logged + 1
            # First 24 drops verbatim, then one line per 60 s (planehome
            # review D2c): a permanent per-owner refusal (relay/client
            # map mismatch: mailbox_home_refused on the relay) must stay
            # visible in the log, not go quiet after 24 lines. The
            # counter `evidence_publish_dropped` is the watcher signal.
            _now = time.monotonic()
            _last = getattr(self, "_evidence_drop_logged_at", 0.0)
            if _logged < 24 or _now - _last >= 60.0:
                self._evidence_drop_logged_at = _now
                print(
                    f"[evidence-publish-drop {_logged + 1}] {dropped} "
                    f"row(s) after retries (total dropped so far: "
                    f"{int(self.conn.metrics.get('evidence_publish_dropped', 0))}): "
                    f"{reason[:200]}",
                    flush=True,
                )

    def evidence_received_watermark(self) -> int:
        """Return the highest mailbox sequence whose intake completed."""
        with self._evidence_ack_lock:
            return int(self._max_completed_seq)

    def pending_evidence_ack_count(self) -> int:
        """Return the number of polled evidence mailbox rows awaiting durable fold commit."""
        with self._evidence_ack_lock:
            return len(self._pending_evidence_seqs)

    def _is_owned_evidence_key(self, key) -> bool:
        """Return True iff this owner is responsible for folding/publishing ``key``."""
        wk = str(getattr(key, "wire_key", key))
        owned = getattr(self, "_owned_keys", None)
        if callable(owned):
            try:
                return bool(owned(key))
            except Exception:  # noqa: BLE001
                return False
        if owned is not None:
            return wk in owned
        ctrl = self._controller
        if ctrl is not None:
            owns_fn = getattr(ctrl, "owns_evidence_key", None)
            if callable(owns_fn):
                try:
                    return bool(owns_fn(key))
                except Exception:  # noqa: BLE001
                    return False
            bridge = getattr(ctrl, "bridge", None)
            if bridge is not None:
                locs = getattr(bridge, "_locations", None)
                if locs is not None and key not in locs:
                    return False
                try:
                    from mesh.runtime.active_assignment import (
                        physical_owner as _physical_owner_of,
                    )

                    world = int(getattr(ctrl, "world_size", self.world_size) or self.world_size)
                    cid = int(getattr(ctrl, "composer_id", self.conn.composer_id))
                    return (
                        int(
                            _physical_owner_of(
                                int(key.expert_id),
                                world,
                                layer_index=int(key.layer_index),
                            )
                        )
                        == cid
                    )
                except Exception:  # noqa: BLE001
                    return False
        try:
            from mesh.runtime.active_assignment import (
                physical_owner as _physical_owner_of,
            )

            return (
                int(
                    _physical_owner_of(
                        int(key.expert_id),
                        max(1, int(self.world_size)),
                        layer_index=int(key.layer_index),
                    )
                )
                == int(self.conn.composer_id)
            )
        except Exception:  # noqa: BLE001
            return False

    def _current_key_version_for_defer_ack(self, key) -> int | None:
        wk = str(getattr(key, "wire_key", key))
        best: int | None = self._deferred_ack_key_versions.get(wk)
        head = self._evl_published_heads.get(wk)
        if head is not None:
            best = max(best, int(head[0])) if best is not None else int(head[0])
        ctrl = self._controller
        bridge = getattr(ctrl, "bridge", None) if ctrl is not None else None
        if bridge is not None and hasattr(bridge, "_runtime_for"):
            try:
                _ri, eid, rt = bridge._runtime_for(key)
                rv = int(rt.base_versions[eid])
                best = max(best, rv) if best is not None else rv
            except Exception:  # noqa: BLE001
                pass
        return best

    def _reanchor_lag_limit_for_defer_ack(self, key) -> int:
        ctrl = self._controller
        bridge = getattr(ctrl, "bridge", None) if ctrl is not None else None
        if bridge is not None and hasattr(bridge, "reanchor_lag_limit"):
            try:
                return max(0, int(bridge.reanchor_lag_limit(key)))
            except Exception:  # noqa: BLE001
                pass
        return 0

    def _recompute_installed_through_locked(self) -> None:
        if not self._pending_evidence_seqs:
            target = self._max_completed_seq
        else:
            first_pending = min(self._pending_evidence_seqs)
            target = max(self._installed_through, first_pending - 1)
        self._installed_through = max(self._installed_through, int(target))

    def release_evidence_ack(
        self,
        wire_keys: str | list[str] | tuple[str, ...] | set[str],
        *,
        through_base_version: int | None = None,
        through_sequence: int | None = None,
        idempotency_keys: Iterable[str] | None = None,
    ) -> int:
        """Release pending deferred-ack rows for ``wire_keys`` so ``ack_through`` may advance.

        Called when evidence is durably folded and published, OR when it is
        rejected, retired, purged, or superseded by a newer state version.
        When ``idempotency_keys`` is supplied, ONLY those exact evidence rows
        (and optional ``seq <= through_sequence``) are released, preventing any
        post-snapshot arrival on the same ``base_version`` from being acked
        before it is folded.
        """
        if not self._defer_evidence_ack:
            return int(self._installed_through)
        keys = {wire_keys} if isinstance(wire_keys, str) else {str(k) for k in wire_keys}
        if not keys:
            return int(self._installed_through)
        idem_set = (
            frozenset(str(ik) for ik in idempotency_keys)
            if idempotency_keys is not None
            else None
        )
        with self._evidence_ack_lock:
            for seq in list(self._pending_evidence_seqs.keys()):
                # The sequence bound guards a release by base version.  A
                # release by exact identity names rows the fold really
                # consumed, whatever their sequence: a row can be folded while
                # its mailbox sequence is still above the watermark the fold
                # read before taking its roster.
                if idem_set is None and through_sequence is not None and seq > int(through_sequence):
                    continue
                entries = self._pending_evidence_seqs[seq]
                keep: set[tuple[str, int, str]] = set()
                for entry in entries:
                    wk, bv, ik = entry
                    if wk not in keys:
                        keep.add(entry)
                        continue
                    if idem_set is not None:
                        matched = ik in idem_set
                    else:
                        matched = (
                            through_base_version is None
                            or bv <= int(through_base_version)
                        )
                    if not matched:
                        keep.add(entry)
                if keep:
                    self._pending_evidence_seqs[seq] = keep
                else:
                    del self._pending_evidence_seqs[seq]
            self._recompute_installed_through_locked()
            return int(self._installed_through)

    def reconcile_deferred_evidence_acks(self) -> int:
        """Release every pending row none of whose evidence the owner still holds.

        The pending set is read BEFORE the owner's held set: a row recorded
        pending had already been offered to the inbox, so anything pending at
        that moment and absent from the later held set has left the owner for
        good.  Rows that arrive in between are not considered this time.
        """
        if not self._defer_evidence_ack:
            return 0
        ctrl = self._controller
        held_fn = getattr(ctrl, "evidence_ack_held_keys", None)
        if not callable(held_fn):
            return 0
        with self._evidence_ack_lock:
            if not self._pending_evidence_seqs:
                snapshot = {}
            else:
                snapshot = {seq: set(entries) for seq, entries in self._pending_evidence_seqs.items()}
        if not snapshot:
            forget = getattr(ctrl, "forget_evidence_ack_inflight", None)
            if callable(forget):
                forget(())
            return 0
        held = held_fn()
        released = 0
        still_pending: set[str] = set()
        with self._evidence_ack_lock:
            for seq, entries in snapshot.items():
                cur = self._pending_evidence_seqs.get(seq)
                if cur is None:
                    continue
                keep = {e for e in cur if e not in entries or e[2] in held}
                released += len(cur) - len(keep)
                if keep:
                    self._pending_evidence_seqs[seq] = keep
                else:
                    del self._pending_evidence_seqs[seq]
            for entries in self._pending_evidence_seqs.values():
                still_pending.update(e[2] for e in entries)
            self._recompute_installed_through_locked()
        forget = getattr(ctrl, "forget_evidence_ack_inflight", None)
        if callable(forget):
            forget(still_pending)
        if released:
            self.conn.record("deferred_ack_released_not_held", float(released))
        return released

    def commit_evidence_fold(
        self,
        wire_keys: str | list[str] | tuple[str, ...] | set[str],
        *,
        through_base_version: int | None = None,
        through_sequence: int | None = None,
        folded_evidence_keys: Iterable[str] | None = None,
    ) -> int:
        """Mark pending evidence for ``wire_keys`` durably folded so ``ack_through`` may advance.

        When ``folded_evidence_keys`` is provided (the kit controller path),
        only the exact evidence items included in the fold snapshot (up to
        ``through_sequence`` if supplied) are released. Otherwise rows with
        ``seq <= through_sequence`` and ``base_version <= through_base_version``
        are released.
        """
        if through_base_version is not None:
            keys = {wire_keys} if isinstance(wire_keys, str) else {str(k) for k in wire_keys}
            new_v = int(through_base_version) + 1
            with self._evidence_ack_lock:
                for wk in keys:
                    prev = self._deferred_ack_key_versions.get(wk, -1)
                    if new_v > prev:
                        self._deferred_ack_key_versions[wk] = new_v
        if folded_evidence_keys is None and callable(
            getattr(self._controller, "evidence_ack_held_keys", None)
        ):
            # A publish with no fold record (a repair or promotion keyframe)
            # says nothing about which evidence was folded.  Releasing by base
            # version here acknowledged rows still waiting in the inbox.  The
            # owner's reconcile releases exactly the rows it no longer holds.
            return int(self._installed_through)
        return self.release_evidence_ack(
            wire_keys,
            through_base_version=through_base_version,
            through_sequence=through_sequence,
            idempotency_keys=folded_evidence_keys,
        )

    def send_state(
        self,
        artifact,
        *,
        attempts: int | None = None,
        timeout_s: float | None = None,
        commit_through_sequence: int | None = None,
        folded_evidence_keys: Iterable[str] | None = None,
    ) -> object:
        """Fan authoritative state to every other composer.

        The backbone stores one copy per destination and each consumer pulls
        on its own schedule, so a slow peer cannot stall this publisher -- the
        failure mode that produced 20k re-announcements and multi-minute
        stalls on the peer-to-peer transport.

        Upload path: ONE fan-out delivery (the server writes every mailbox
        row itself and relays once per peer region). The legacy loop streamed
        the identical payload world_size-1 times from every owner -- at C=24
        that alone was the largest avoidable upload on the expert plane. An
        old server rejects the fan-out slot as an unknown destination, in
        which case this falls back to the per-destination loop, so mixed
        deployments degrade instead of failing.
        """
        payload = artifact.to_bytes()
        idem = artifact.manifest.idempotency_key
        # EVL Stage A3: keyframes travel under their own kind so the relay
        # can evict them LAST (a keyframe is the only thing that repairs a
        # broken patch chain; evicting it with the patches was the 51f4
        # repair black hole).
        kind = (
            "state_keyframe"
            if str(getattr(artifact.manifest, "kind", "")) == "keyframe"
            else "state"
        )
        if self._shm_dir is not None:
            # The owner's node-mates take this copy through the shm hand-off;
            # a node-level relay excludes the sender's node from wire fan-out.
            try:
                self._shm_write(idem or "own", payload)
            except OSError:
                self.conn.record("state_shm_errors")
        if getattr(self, "_evl_enabled", False):
            published = self._evl_publish(
                payload=payload, kind=kind, idem=idem,
                attempts=attempts, timeout_s=timeout_s,
                head=self._evl_head_of(artifact.manifest),
            )
            if published is not None:
                if getattr(self, "_defer_evidence_ack", False):
                    self.commit_evidence_fold(
                        artifact.manifest.key.wire_key,
                        through_base_version=int(artifact.manifest.new_version) - 1,
                        through_sequence=commit_through_sequence,
                        folded_evidence_keys=folded_evidence_keys,
                    )
                return published
        # MESH_BACKBONE_STATE_FANOUT=0 restores the legacy per-destination
        # sends -- the A/B lever for the 2026-08-06 trajectory hunt (the
        # fan-out is new code on every arm's state critical path).
        if os.environ.get("MESH_BACKBONE_STATE_FANOUT", "1") == "1":
            ack = self._deliver(
                dest=_FANOUT_ALL_SLOT, payload=payload, kind=kind, idem=idem
            )
        else:
            ack = type("A", (), {"accepted": False, "sequence": 0})()
        if ack.accepted:
            # _deliver already wire-tagged the single upload.
            self.conn.record("state_sent", 1.0)
            self.conn.record("state_sent_bytes", float(len(payload)))
            if getattr(self, "_defer_evidence_ack", False):
                self.commit_evidence_fold(
                    artifact.manifest.key.wire_key,
                    through_base_version=int(artifact.manifest.new_version) - 1,
                    through_sequence=commit_through_sequence,
                    folded_evidence_keys=folded_evidence_keys,
                )
            return {
                "status": "stored",
                "destinations": int(ack.sequence),
                "fanout": True,
            }
        self.conn.record("state_fanout_fallbacks")
        destinations = [
            c for c in range(self.world_size) if c != self.conn.composer_id
        ]
        stored = 0
        failures: list[str] = []
        for dest in destinations:
            ack = self._deliver(
                dest=dest, payload=payload, kind=kind, idem=idem
            )
            if ack.accepted:
                stored += 1
            else:
                failures.append(f"{dest}:{ack.error}")
        if failures:
            self.conn.record("state_deliver_failures", float(len(failures)))
            raise BackboneError(
                f"backbone refused state for {len(failures)} destination(s): "
                f"{failures[:4]}"
            )
        self.conn.record("state_sent", 1.0)
        self.conn.record("state_sent_bytes", float(len(payload) * stored))
        return {"status": "stored", "destinations": stored}

    def send_state_batch(
        self,
        artifacts,
        *,
        commit_through_sequences: Mapping[str, int | None] | None = None,
        folded_evidence_keys_by_artifact: Mapping[str, Iterable[str] | None] | None = None,
    ) -> object:
        """Fan several authoritative state artifacts out in ONE Deliver RPC.

        WS-B F4, capability = MESH_BACKBONE_STATE_BATCH=1 probed on BOTH
        sides (client here, relay in `_accept_fanout`; deploy-coordinated:
        flip relays in every region first, then trainers). The relay unpacks
        the container and stores per-artifact `state` mailbox rows, so
        consumers and per-destination dedup see exactly the legacy shape.
        Any NACK -- relay flag off, unpack failure, fan-out relay failure --
        falls back to identity-preserving per-artifact `send_state` calls.
        """
        artifacts = list(artifacts)
        if not artifacts:
            return {"status": "empty"}
        seq_map = commit_through_sequences or {}
        keys_map = folded_evidence_keys_by_artifact or {}

        def _send_one(a):
            ak = str(a.manifest.idempotency_key)
            return self.send_state(
                a,
                commit_through_sequence=seq_map.get(ak),
                folded_evidence_keys=keys_map.get(ak),
            )

        # EVL Stage A3: keyframes never ride inside a batch container -- a
        # batch row is one mailbox item and would be evicted with the
        # patches around it. Ship them as single "state_keyframe" frames.
        if any(str(getattr(a.manifest, "kind", "")) == "keyframe" for a in artifacts):
            # ORDER-PRESERVING (Review r3 #5): a same-key patch published
            # after its keyframe must still arrive after it, or the older
            # patch invalidates the queued keyframe at the receiver. Runs of
            # patches batch; each keyframe flushes the run before it.
            results: list = []
            run: list = []

            def _flush():
                if run:
                    out = self.send_state_batch(
                        list(run),
                        commit_through_sequences=commit_through_sequences,
                        folded_evidence_keys_by_artifact=folded_evidence_keys_by_artifact,
                    )
                    results.extend(out if isinstance(out, list) else [out])
                    run.clear()

            for a in artifacts:
                if str(getattr(a.manifest, "kind", "")) == "keyframe":
                    _flush()
                    results.append(_send_one(a))
                else:
                    run.append(a)
            _flush()
            return results
        if (
            os.environ.get("MESH_BACKBONE_STATE_BATCH", "0") != "1"
            or len(artifacts) == 1
            or os.environ.get("MESH_BACKBONE_STATE_FANOUT", "1") != "1"
        ):
            return [_send_one(artifact) for artifact in artifacts]
        if getattr(self, "_evl_enabled", False):
            # EVL: one PublishState per artifact (no container: the relay's
            # log is per artifact). Falls back to the legacy batch below only
            # when the relay lacks the RPC.
            published = [
                self._evl_publish(
                    payload=a.to_bytes(), kind="state",
                    idem=a.manifest.idempotency_key,
                    head=self._evl_head_of(a.manifest),
                )
                for a in artifacts
            ]
            if all(r is not None for r in published):
                for a in artifacts:
                    if getattr(self, "_defer_evidence_ack", False):
                        ak = str(a.manifest.idempotency_key)
                        self.commit_evidence_fold(
                            a.manifest.key.wire_key,
                            through_base_version=int(a.manifest.new_version) - 1,
                            through_sequence=seq_map.get(ak),
                            folded_evidence_keys=keys_map.get(ak),
                        )
                    if self._shm_dir is not None:
                        try:
                            self._shm_write(
                                a.manifest.idempotency_key or "own", a.to_bytes()
                            )
                        except OSError:
                            self.conn.record("state_shm_errors")
                return published

        from mesh.runtime.federated_relora_state_batch import (
            MAX_BATCH_BYTES,
            StateBatchError,
            pack_state_batch,
        )

        items = []
        for artifact in artifacts:
            payload = artifact.to_bytes()
            idem = artifact.manifest.idempotency_key
            if self._shm_dir is not None:
                # Node-mates take their copy through the shm hand-off,
                # exactly as the per-artifact path does.
                try:
                    self._shm_write(idem or "own", payload)
                except OSError:
                    self.conn.record("state_shm_errors")
            items.append((idem, payload))
        try:
            blob = pack_state_batch(items)
        except StateBatchError:
            self.conn.record("state_batch_fallbacks")
            return [_send_one(artifact) for artifact in artifacts]
        if len(blob) > MAX_BATCH_BYTES:
            self.conn.record("state_batch_fallbacks")
            return [_send_one(artifact) for artifact in artifacts]
        import hashlib as _hashlib

        # Identity binds every member: two batches sharing a first artifact
        # must never dedup against each other at the relay.
        membership = _hashlib.blake2b(
            "\n".join(idem for idem, _frame in items).encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        batch_idem = (
            f"stb:{self.conn.composer_id}:{items[0][0]}"
            f"+{len(items)}:{membership}"
        )
        ack = self._deliver(
            dest=_FANOUT_ALL_SLOT,
            payload=blob,
            kind="state_batch",
            idem=batch_idem,
        )
        if ack.accepted:
            self.conn.record("state_sent", float(len(items)))
            self.conn.record("state_sent_bytes", float(len(blob)))
            self.conn.record("state_batches_sent")
            if getattr(self, "_defer_evidence_ack", False):
                for a in artifacts:
                    ak = str(a.manifest.idempotency_key)
                    self.commit_evidence_fold(
                        a.manifest.key.wire_key,
                        through_base_version=int(a.manifest.new_version) - 1,
                        through_sequence=seq_map.get(ak),
                        folded_evidence_keys=keys_map.get(ak),
                    )
            return {
                "status": "duplicate" if ack.duplicate else "stored",
                "count": len(items),
                # Per-item results, as counted by the ORIGIN-REGION relay:
                # mailbox rows it stored locally (peer regions store their
                # own on relay; duplicates dedup silently, exactly like the
                # per-artifact path).
                "stored_rows": int(ack.sequence),
                "batched": True,
            }
        # NACK: relay flag off / unpack failed / a peer-region relay leg
        # failed. Per-artifact fallback preserves identity semantics; the
        # relay's per-destination idempotency dedupes rows already written.
        self.conn.record("state_batch_fallbacks")
        return [_send_one(artifact) for artifact in artifacts]

    def _artifact_identity_ok(self, manifest) -> bool:
        return (
            str(getattr(manifest, "run_id", "")) == self.conn.run_id
            and int(getattr(manifest, "membership_epoch", -1))
            == self.conn.membership_epoch
        )

    def _maybe_send_epoch_nack(self, manifest) -> None:
        """Tell a stale-lineage sender its epoch is dead (atlas-g fix a).

        Consumers drop foreign-epoch items correctly, but a zombie publisher
        never learns and republishes forever. One rate-limited NACK per
        (origin, stale epoch) per minute; the origin fail-stops on a quorum
        of distinct nackers (see _record_epoch_nack).
        """
        if os.environ.get("MESH_EPOCH_NACK", "1") != "1":
            return
        # Evidence manifests name their sender; STATE manifests do not --
        # authoritative state is only ever published by the key's owner.
        origin = int(getattr(manifest, "composer_id", -1))
        if origin < 0:
            key = getattr(manifest, "key", None)
            if key is None:
                return
            origin = physical_owner(
                key.expert_id,
                max(1, int(self.world_size)),
                layer_index=getattr(key, "layer_index", None),
            )
        stale_epoch = int(getattr(manifest, "membership_epoch", -1))
        if origin < 0 or origin == self.conn.composer_id:
            return
        now = time.monotonic()
        slot = (origin, stale_epoch)
        if now - self._epoch_nack_sent.get(slot, 0.0) < 60.0:
            return
        self._epoch_nack_sent[slot] = now
        import json as _json

        body = _json.dumps(
            {
                "run_id": self.conn.run_id,
                "stale_epoch": stale_epoch,
                "expected_epoch": self.conn.membership_epoch,
                "from_composer": self.conn.composer_id,
            },
            sort_keys=True,
        ).encode()
        try:
            self._deliver(
                dest=origin,
                payload=body,
                kind="epoch_nack",
                budget_s=30.0,
                # Time-bucketed identity: repeated nacks must re-deliver
                # past relay dedup while the zombie persists.
                idem=(
                    f"epoch-nack-{self.conn.composer_id}-{origin}-"
                    f"{stale_epoch}-{int(now // 60.0)}"
                ),
            )
            self.conn.record("epoch_nacks_sent")
        except Exception:  # noqa: BLE001 - a nack must never hurt the nacker
            self.conn.record("epoch_nack_send_failures")

    def _record_epoch_nack(self, payload: bytes) -> None:
        """Fail-stop when a quorum of peers declares THIS epoch stale.

        A zombie lineage is dead by definition -- the supervisor re-barriers
        the box into the correct epoch. Quorum (default world//2 + 1) keeps
        the healthy fleet safe: the zombie's own nacks of healthy senders
        can never reach it. Nacks about OTHER epochs (relay leftovers from
        an earlier churn) are ignored.
        """
        import json as _json

        try:
            body = _json.loads(bytes(payload).decode())
            stale_epoch = int(body["stale_epoch"])
            expected_epoch = int(body["expected_epoch"])
            nacker = int(body["from_composer"])
            run_id = str(body.get("run_id", ""))
        except (KeyError, TypeError, ValueError):
            self.conn.record("epoch_nack_malformed")
            return
        if run_id != self.conn.run_id:
            return
        if stale_epoch != self.conn.membership_epoch:
            return  # about some OTHER lineage, not us
        if expected_epoch == self.conn.membership_epoch:
            return  # nonsensical: our epoch cannot be both stale and live
        nackers = self._epoch_nackers.setdefault(expected_epoch, set())
        nackers.add(nacker)
        self.conn.record("epoch_nacks_received")
        quorum = max(
            2,
            int(
                os.environ.get(
                    "MESH_EPOCH_NACK_QUORUM",
                    str(self.world_size // 2 + 1),
                )
            ),
        )
        if len(nackers) < quorum:
            return
        print(
            "EPOCH_NACK_QUORUM_FAILSTOP="
            + __import__("json").dumps(
                {
                    "my_epoch": self.conn.membership_epoch,
                    "fleet_epoch": expected_epoch,
                    "nackers": sorted(nackers),
                    "quorum": quorum,
                    "verdict": (
                        "this process is a zombie lineage; exiting so the "
                        "supervisor re-barriers it into the live generation"
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if os.environ.get("MESH_EPOCH_NACK_FAILSTOP", "1") == "1":
            # os._exit, deliberately: the main thread may be parked inside a
            # CUDA-graph NCCL collective (the atlas-g stall) and a raise on
            # this poller thread would never reach it.
            os._exit(78)

    def _check_launch_beacon(self) -> None:
        """Refuse to publish past a superseded launch (atlas-g fix d).

        The supervisor atomically writes CURRENT_LAUNCH at every arm; a
        publisher whose MESH_FLEET_GENERATION no longer matches is a zombie
        lineage regardless of transport health. Checked at most every 30 s,
        on the publish path.
        """
        now = time.monotonic()
        if now - self._launch_beacon_checked < 30.0:
            return
        self._launch_beacon_checked = now
        beacon_path = os.environ.get("MESH_CURRENT_LAUNCH_FILE", "")
        own = os.environ.get("MESH_FLEET_GENERATION", "")
        if not beacon_path or not own:
            return
        try:
            current = (
                open(beacon_path, "r", encoding="utf-8").read().strip()
            )
        except OSError:
            return
        if not current or current == own:
            return
        print(
            "LAUNCH_BEACON_FAILSTOP="
            + __import__("json").dumps(
                {
                    "my_launch": own,
                    "current_launch": current,
                    "verdict": (
                        "a newer generation is armed on this box; this "
                        "process is a zombie lineage and must not publish"
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if os.environ.get("MESH_EPOCH_NACK_FAILSTOP", "1") == "1":
            os._exit(79)

    def replay_recent_evidence_for_keys(self, keys, *, max_age_s: float = 30.0) -> tuple[int, int]:
        """Resend buffered recent evidence for ``keys`` to their current epoch writer.

        Returns ``(replayed_count, expired_count)`` and records metrics so the
        failover loss bound is observable and enforced.
        """
        key_set = set(keys)
        if not key_set:
            return 0, 0
        now_mono = time.monotonic()
        to_resend: list[Any] = []
        expired = 0
        with self._recent_evidence_lock:
            for owner_cid, buf in list(self._recent_evidence_replay.items()):
                kept = deque(maxlen=buf.maxlen)
                for ts, art in buf:
                    if getattr(getattr(art, "manifest", None), "key", None) in key_set:
                        if (now_mono - ts) <= float(max_age_s):
                            to_resend.append(art)
                        else:
                            expired += 1
                    else:
                        if (now_mono - ts) <= float(max_age_s):
                            kept.append((ts, art))
                self._recent_evidence_replay[owner_cid] = kept
        if expired:
            self.conn.record("evidence_expired_before_failover", float(expired))
        replayed = 0
        for art in to_resend:
            try:
                self.send_evidence(art)
                replayed += 1
            except Exception:  # noqa: BLE001
                self.conn.record("evidence_replay_failures")
        if replayed:
            self.conn.record("evidence_replayed_on_failover", float(replayed))
        return replayed, expired

    # Mailbox items other than evidence and state that a relay serving learners takes only
    # with the sender's statement (the relay binds the statement to the composer id named).
    _SIGNED_CONTROL_KINDS = ("fold_policy_response", "epoch_nack", "repair_request", "step_heartbeat", "pubsub")

    def _sign_sender_statement(self, *, dest: int, payload: bytes, idem: str, kind: str) -> bytes:
        """The sender's statement for one mailbox item: for evidence the author's statement
        (with the sealed sequence number where one is sealed), for a control item the same
        statement without a sequence number (control items are not evidence and must not
        use evidence sequence numbers up).  b'' for other kinds and for a sender with no key."""
        if str(kind) == "evidence_batch":
            return self._sign_evidence_batch_auth(dest=dest, payload=payload, idem=idem)
        if str(kind) in self._SIGNED_CONTROL_KINDS:
            return self._sign_evidence_batch_auth(dest=dest, payload=payload, idem=idem, with_seq=False)
        return b""

    def _sign_evidence_batch_auth(self, *, dest: int, payload: bytes, idem: str, with_seq: bool = True) -> bytes:
        proof_fn = getattr(self, "learner_proof_provider", None)
        learner_seed = getattr(self, "learner_seed", None)
        if callable(proof_fn) and isinstance(learner_seed, (bytes, bytearray)) and len(learner_seed) == 32:
            proof_bytes = proof_fn()
            if proof_bytes:
                import hashlib as _hashlib
                from mesh.control import learner_tier as _LT
                from mesh.wire import envelope as _env, ids as _ids

                pid = str(getattr(self, "learner_participant_id", "") or "")
                if not pid:
                    pid = _ids.participant_id(_env.pubkey_of_seed(bytes(learner_seed)))
                return _LT.sign_expert_evidence_auth(
                    run_id=self.conn.run_id,
                    participant_id=pid,
                    incarnation=int(getattr(self, "learner_incarnation", 1) or 1),
                    dest_composer=int(dest),
                    idempotency_key=idem,
                    payload_digest=_hashlib.sha256(payload).digest(),
                    learner_seed=bytes(learner_seed),
                    learner_proof=bytes(proof_bytes),
                    **(self._evidence_seq_kwargs(pid, dest) if with_seq else {}),
                )
        return self._sign_member_deliver_auth(dest=dest, payload=payload, idem=idem)

    def _owner_evidence_author_refusal(self, header, payload: bytes, *, has_guard: bool,
                                       guard=None) -> str:
        """'' when this owner may go on to check an evidence batch, else why it refuses it unread.

        Applies where the owner requires signed evidence (``require_signed_evidence``: every
        trusted owner host) and wherever it holds a learner evidence guard.  A batch with no
        author statement is refused.  A learner's statement is verified by the guard right
        after (so there must be one).  A statement of a member of the existing tier is verified
        here: signature, binding to this delivery, and that the signing key is the admitted
        member that holds every composer id the batch names, by the member directory read
        from the control store (``evidence_member_key_lookup``).  A relay is trusted to be
        available, not to say who wrote something: an owner with no directory to ask refuses
        every member statement, because the statement alone proves only that SOME key signed.
        """
        if not (bool(getattr(self, "_require_signed_evidence", False)) or has_guard):
            return ""
        auth = bytes(getattr(header, "signed_rpc_auth", b"") or b"")
        if not auth:
            return "missing_author_statement"
        from mesh.runtime.backbone import mailbox_auth as _MA

        if _MA.peek_delivery_auth(auth)[0] != "member":
            return "" if has_guard else "no_learner_verifier"
        import hashlib as _hashlib

        from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
        from mesh.runtime.federated_relora_evidence_batch import unpack_evidence_batch

        run_id = str(getattr(header, "run_id", "") or self.conn.run_id)
        src_cid = int(getattr(header, "composer_id", 0) or 0)
        try:
            body = _MA.verify_member_deliver_auth(
                auth, run_id=run_id, composer_id=src_cid,
                dest_composer=int(getattr(header, "dest_composer", 0) or getattr(self._controller, "composer_id", 0)),
                idempotency_key=str(getattr(header, "idempotency_key", "") or ""),
                payload_digest=_hashlib.sha256(payload).digest(), max_age_ms=1 << 62,
            )
        except _MA.MailboxAuthError as exc:
            return f"member_{exc.reason}"
        lookup = getattr(self, "evidence_member_key_lookup", None)
        if not callable(lookup):
            lookup = getattr(guard, "member_key_lookup", None)
        if not callable(lookup):
            return "member_no_directory"
        signer = bytes(body["node_pubkey"])
        named = {src_cid}
        try:
            for raw in unpack_evidence_batch(payload):
                man = FederatedHeadEvidence.from_bytes(raw).manifest
                named.add(int(man.composer_id))
                named.update(int(p) for p in (man.participants or ()))
        except Exception:  # noqa: BLE001
            return "member_malformed_batch"
        for cid in sorted(named):
            try:
                holder = lookup(run_id, int(cid))
            except Exception:  # noqa: BLE001
                holder = None
            if holder is None or bytes(holder) != signer:
                return "member_not_the_member_named"
        return ""

    # ---- fold policy responses: signed by the owner, verified by the receiver ----
    _OWNER_HOST_MAP_B64_MAX = 1 << 20

    def _send_fold_policy_response(self, *, dest: int, outcome, idem: str):
        """An owner's answer about its fold cadence.  ``_deliver`` signs it with the
        owner's key.  A trusted owner host (``owner_host_map_provider``) sends the
        validator-signed owner host map with it: that map is what lets a receiver that
        cannot read the control store know which key holds the slot."""
        import json as _json

        doc = outcome
        provider = getattr(self, "owner_host_map_provider", None)
        if callable(provider) and isinstance(outcome, dict):
            try:
                raw = bytes(provider() or b"")
            except Exception:  # noqa: BLE001 - sent without: receivers that need the map refuse it
                raw = b""
            if raw:
                import base64 as _b64

                doc = dict(outcome, owner_host_map=_b64.b64encode(raw).decode("ascii"))
        return self._deliver(dest=int(dest), payload=_json.dumps(doc).encode(), kind="fold_policy_response",
                             budget_s=10.0, idem=idem)

    def _fold_policy_response_refusal(self, header, payload: bytes, response) -> str:
        """'' when a fold policy response may be adopted, else why not.

        A relay is trusted to be available, not to say who wrote something, so the header's
        composer id proves nothing.  The owner's key comes from a source this client can
        verify itself:

        * trusted owner hosts sealed, and this client holds the run object (every learner):
          the owner host map signed by the run's sealed validator quorum, carried in the
          response; the newest map seen is kept and an older one never replaces it;
        * otherwise, a member directory read from the control store
          (``evidence_member_key_lookup``), where this client has one.

        The response must carry the statement of that key over exactly this item.  With
        neither source: a learner (it holds a session) adopts nothing, so its cadence stays
        the sealed one; a client of the existing tier that is no learner adopts as before
        (counted as ``fold_policy_response_unverified``): that last case is not closed.
        """
        import hashlib as _hashlib

        from mesh.runtime import expert_owner_hosts as _OH
        from mesh.runtime.backbone import mailbox_auth as _MA

        run_id = str(getattr(header, "run_id", "") or self.conn.run_id)
        src_cid = int(getattr(header, "composer_id", 0) or 0)
        ro = self._sealed_ro()
        pol = _OH.owner_hosting_policy(ro) if isinstance(ro, dict) else None
        if pol is not None:
            raw_b64 = response.get("owner_host_map") if isinstance(response, dict) else None
            if isinstance(raw_b64, str) and 0 < len(raw_b64) <= self._OWNER_HOST_MAP_B64_MAX:
                import base64 as _b64

                try:
                    raw_map = _b64.b64decode(raw_b64, validate=True)
                except Exception:  # noqa: BLE001
                    return "owner_host_map_refused"
                if self._note_owner_host_map(raw_map, pol=pol) is None:
                    return "owner_host_map_refused"
            seen = getattr(self, "_owner_host_map_seen", None)
            if seen is None:
                return "no_owner_host_map"
            holder = bytes(seen.holder(src_cid)[0]) or None
        else:
            lookup = getattr(self, "evidence_member_key_lookup", None)
            if not callable(lookup):
                if callable(getattr(self, "learner_proof_provider", None)):
                    # A learner (it holds a session) with no verified source of the owner's key:
                    # the only cadence it can be sure of is the sealed one.  It adopts nothing
                    # from a response it cannot verify, so nothing forged is kept either.
                    return "no_verified_owner_key"
                self.conn.record("fold_policy_response_unverified")
                return ""
            try:
                holder = lookup(run_id, src_cid)
            except Exception:  # noqa: BLE001
                holder = None
        if holder is None:
            return "sender_holds_nothing"
        try:
            body = _MA.verify_member_deliver_auth(
                bytes(getattr(header, "signed_rpc_auth", b"") or b""), run_id=run_id, composer_id=src_cid,
                dest_composer=int(getattr(header, "dest_composer", 0) or self.conn.composer_id),
                idempotency_key=str(getattr(header, "idempotency_key", "") or ""),
                payload_digest=_hashlib.sha256(payload).digest(), max_age_ms=1 << 62,
            )
        except _MA.MailboxAuthError as exc:
            return f"statement_{exc.reason}"
        if bytes(body["node_pubkey"]) != bytes(holder):
            return "not_the_owner"
        return ""

    # ---- expert state: signed by the slot's host, verified by the learner ----
    _OWNER_HOST_MAPS_KEPT = 16
    _EVL_WRITER_STMTS_KEPT = 16384

    def _note_owner_host_map(self, raw: bytes, *, pol=None):
        """Take an owner host map a relay or an owner showed: verified against the run's sealed
        validator quorum with this client's run object, or not taken (None).  The newest map
        seen is ``_owner_host_map_seen`` (an older one never replaces it); the last few verified
        maps are kept by digest, because a version written before a slot moved is signed by
        the holder of that time.  THE one place a map enters this client."""
        import hashlib as _hashlib

        from mesh.runtime import expert_owner_hosts as _OH

        ro = self._sealed_ro()
        if pol is None:
            pol = _OH.owner_hosting_policy(ro) if isinstance(ro, dict) else None
        if pol is None or not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= (self._OWNER_HOST_MAP_B64_MAX * 3) // 4:
            return None
        sha = _hashlib.sha256(bytes(raw)).hexdigest()
        with self._evl_lazy_lock():
            kept = getattr(self, "_owner_host_maps", None)
            if kept is None:
                kept = self._owner_host_maps = {}
            got = kept.get(sha)
        if got is None:
            try:
                got = _OH.verify_map_bytes(bytes(raw), run_object=ro, slots=int(pol.owner_host_slots))
            except Exception:  # noqa: BLE001
                self.conn.record("owner_host_map_refused")
                return None
        with self._evl_lazy_lock():
            kept[sha] = got
            while len(kept) > self._OWNER_HOST_MAPS_KEPT:
                oldest = min(kept, key=lambda k: int(kept[k].seq))
                if oldest == sha:
                    break
                kept.pop(oldest, None)
            seen = getattr(self, "_owner_host_map_seen", None)
            if seen is None or int(got.seq) >= int(seen.seq):
                self._owner_host_map_seen = got
        # Every slot's term in a map the validators signed is a floor for that slot from now on, kept
        # across a restart: a relay that later shows only an older map cannot bring a deposed holder back.
        self._raise_author_slot_floors({i: int(t) for i, t in enumerate(got.terms)})
        return got

    # ---- who may write a slot: the floors (review F3.1) ----------------------------------
    # ``author_floor_path``: a file on the learner's durable volume (set by the binding when the learner
    # has one). Without it the floors live in this process only, as before.
    author_floor_path = None

    def _author_floors(self) -> dict:
        """{"slots": slot -> highest term this learner has verified for the slot (from a validator-signed
        map, or from a statement it installed), "unreadable": why the kept file could not be used}. Read
        once from ``author_floor_path``; a kept file that cannot be read or is of another run refuses
        every install (the floors are unknown), it is never taken as "no floors"."""
        st = getattr(self, "_author_floor_state", None)
        if st is not None:
            return st
        st = {"slots": {}, "unreadable": ""}
        path = getattr(self, "author_floor_path", None)
        if path is not None:
            from pathlib import Path as _Path
            try:
                fp = _Path(path)
                if fp.exists():
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    if not isinstance(doc, dict) or doc.get("v") != 1 or str(doc.get("run_id")) != str(self.conn.run_id) \
                            or not isinstance(doc.get("slot_terms"), dict):
                        raise ValueError("not this run's floors")
                    st["slots"] = {int(k): int(v) for k, v in doc["slot_terms"].items()}
            except Exception as exc:  # noqa: BLE001 - fail closed, counted
                st["unreadable"] = f"{type(exc).__name__}"
                self.conn.record("expert_author_floors_unreadable")
        self._author_floor_state = st
        return st

    def _raise_author_slot_floors(self, terms) -> None:
        """Raise the per-slot floors (never lower) and write them to the durable file before returning."""
        with self._evl_lazy_lock():
            st = self._author_floors()
            changed = False
            for slot, term in terms.items():
                if slot is not None and int(term) > int(st["slots"].get(int(slot), 0)):
                    st["slots"][int(slot)] = int(term)
                    changed = True
            path = getattr(self, "author_floor_path", None)
            if path is None or st["unreadable"] or not (changed or st.get("not_written")):
                return
            from pathlib import Path as _Path
            fp = _Path(path)
            try:
                fp.parent.mkdir(parents=True, exist_ok=True)
                tmp = fp.with_name(fp.name + f".{os.getpid()}.tmp")
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump({"v": 1, "run_id": str(self.conn.run_id),
                               "slot_terms": {str(k): int(v) for k, v in sorted(st["slots"].items())}}, fh, sort_keys=True)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, fp)
                # the rename is durable only when the directory entry is: sync the directory too
                dfd = os.open(str(fp.parent), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
                st["not_written"] = ""
            except OSError as exc:
                # FAIL CLOSED: floors that are raised in this process but not on the volume would be
                # forgotten by a restart.  Until a later write succeeds (it is tried again at every
                # check) nothing is installed (``_expert_state_author_refusal``).
                st["not_written"] = type(exc).__name__
                self.conn.record("expert_author_floors_not_written")

    # The refusals after which the expert is marked for repair: the version served is one the slot's
    # present holder has not stated (it was written before the slot moved, or it carries no usable
    # statement).  The learner then asks the present holder for a keyframe through the existing
    # bounded repair pump, and its next plan asks the relay for an absolute of that expert.
    _AUTHOR_REFUSALS_MARKED_FOR_REPAIR = frozenset({"deposed_writer", "no_writer_statement", "not_slot_holder"})

    def _mark_repair_after_author_refusal(self, manifest, why: str) -> None:
        if str(why) not in self._AUTHOR_REFUSALS_MARKED_FOR_REPAIR:
            return
        try:
            receiver = getattr(self._controller, "state_receiver", None)
            required = getattr(receiver, "_repair_required", None)
            if not isinstance(required, set):
                return
            key = manifest.key
            known = getattr(receiver, "active_versions", None)
            if known is not None and key not in known:
                return      # only an expert this receiver holds: a relay's made-up keys mark nothing
            lock = getattr(receiver, "_lock", None)
            if lock is not None:
                with lock:
                    fresh = key not in required
                    required.add(key)
            else:
                fresh = key not in required
                required.add(key)
            if fresh:
                self.conn.record("expert_state_refused_marked_for_repair")
        except Exception:  # noqa: BLE001 - marking is help for liveness, never a reason to fail the sync
            self.conn.record("expert_state_refused_mark_errors")

    def _sealed_ro(self):
        """The run's sealed run object as this client holds it: ``run_object`` (set for a learner
        with a session provider, where it also switches the update-guards hooks) or
        ``sealed_run_object`` (set by the binding for EVERY client, and read only by the checks
        of who wrote something).  None when the client was given neither."""
        ro = getattr(self, "run_object", None)
        if not isinstance(ro, dict):
            ro = getattr(self, "sealed_run_object", None)
        return ro if isinstance(ro, dict) else None

    def _owner_hosting_sealed(self) -> bool:
        from mesh.runtime import expert_owner_hosts as _OH

        ro = self._sealed_ro()
        return isinstance(ro, dict) and _OH.owner_hosting_policy(ro) is not None

    def _evl_writer_stmt_metadata(self):
        """Request metadata that asks a relay for the writers' statements (and says which owner
        host maps this client already holds); None when trusted owner hosting is not sealed."""
        from mesh.runtime import expert_owner_hosts as _OH
        from mesh.runtime.backbone import evl_writer_statements as _EWS

        ro = self._sealed_ro()
        if not isinstance(ro, dict) or _OH.owner_hosting_policy(ro) is None:
            return None
        md = [(_EWS.REQUEST_METADATA_KEY, "1")]
        kept = list(getattr(self, "_owner_host_maps", None) or ())[-_EWS.MAX_KNOWN_MAPS:]
        if kept:
            md.append((_EWS.KNOWN_MAPS_METADATA_KEY, ",".join(kept)))
        census = self.expert_census_view()
        if census is not None:
            # the census epoch this client holds: the relay sends a newer record at the head of its answer
            from mesh.runtime import expert_census as _EC

            md.append((_EC.REQUEST_METADATA_KEY, str(int(census.current().epoch))))
        return md

    def expert_census_view(self):
        """This client's verified view of the validators' learner census (the records its relays
        showed it, checked against the sealed validator quorum with this client's run object);
        None unless the sealed expert profile selects the census."""
        view = getattr(self, "_expert_census_view_obj", None)
        if view is not None:
            return view or None
        from mesh.runtime import expert_census as _EC

        ro = self._sealed_ro()
        view = _EC.CensusView(None, ro) if isinstance(ro, dict) and _EC.census_policy(ro) is not None else False
        self._expert_census_view_obj = view
        return view or None

    def expert_census(self):
        """The newest census this client verified (epoch 0 while none), or None without the key."""
        view = self.expert_census_view()
        return None if view is None else view.current()

    def _evl_take_special_item(self, it) -> bool:
        """True when ``it`` is not expert state but something sent beside it: an owner host map
        (verified here) or a writer's statement (kept until the item it speaks for is installed;
        it is verified there, against the manifest actually received)."""
        from mesh.runtime.backbone import evl_writer_statements as _EWS

        kind = str(getattr(it, "kind", "") or "")
        if kind == "expert_census":
            # the validators' learner census: kept when its quorum verifies and it is newer
            census = self.expert_census_view()
            if census is None or census.take(bytes(getattr(it, "payload", b"") or b"")) is None:
                self.conn.record("expert_census_refused")
            else:
                self.conn.record("expert_census_shown")
            return True
        if kind not in _EWS.SPECIAL_KINDS:
            return False
        payload = bytes(getattr(it, "payload", b"") or b"")
        if kind == _EWS.KIND_OWNER_MAP:
            self._note_owner_host_map(payload)
            return True
        if 0 < len(payload) <= 1024:
            with self._evl_lazy_lock():
                stash = getattr(self, "_evl_writer_stmts", None)
                if stash is None:
                    stash = self._evl_writer_stmts = {}
                key = (str(it.wire_key), int(it.new_version), str(it.new_checksum))
                stash.pop(key, None)
                stash[key] = payload
                while len(stash) > self._EVL_WRITER_STMTS_KEPT:
                    stash.pop(next(iter(stash)))
        return True

    def _expert_state_author_refusal(self, manifest) -> str:
        """'' when expert state with this manifest may be handed to the controller, else why not.

        A relay is trusted to be available, not to say who wrote something, and a learner is
        served frames the relay BUILT (absolutes, consolidations).  Where trusted owner hosts
        are sealed, a version is installed only with the statement of the slot's host for
        exactly this expert, version, state checksum and acted-on manifest fields
        (``expert_owner_hosts.verify_version_head``, the one check, shared with the relay),
        by a key that a validator-signed owner host map this client verified names as the
        slot's holder at the statement's term; and never at a term below the HIGHEST of: a term
        already verified for that expert, a term already verified for any expert of its slot, the
        slot's term in the newest validator-signed map this client has verified (a host that lost
        the slot signs nothing for it any more: not for a sibling expert, not after a restart of
        this learner when the floors are kept on its volume).  The receiver recomputes the state
        checksum from the tensors it decodes, so a frame that installs to anything else is
        refused there.  Without trusted owner hosting nothing can be checked (counted)."""
        from mesh.runtime import expert_owner_hosts as _OH

        ro = self._sealed_ro()
        pol = _OH.owner_hosting_policy(ro) if isinstance(ro, dict) else None
        if pol is None:
            self.conn.record("expert_state_author_unverified")
            return ""
        wire_key = str(manifest.key.wire_key)
        slot = _OH.slot_of_wire_key(wire_key, int(pol.owner_host_slots))
        with self._evl_lazy_lock():
            head = (getattr(self, "_evl_writer_stmts", None) or {}).get(
                (wire_key, int(manifest.new_version), str(manifest.new_checksum)))
            maps = list((getattr(self, "_owner_host_maps", None) or {}).values())
            terms = getattr(self, "_expert_state_author_terms", None)
            if terms is None:
                terms = self._expert_state_author_terms = {}
            floors = self._author_floors()
            if floors["unreadable"]:
                return "author_floors_unreadable"
        if floors.get("not_written"):
            self._raise_author_slot_floors({})          # try the write again
            if floors.get("not_written"):
                return "author_floors_not_written"
        with self._evl_lazy_lock():
            seen = getattr(self, "_owner_host_map_seen", None)
            map_term = int(seen.holder(slot)[1]) if (seen is not None and slot is not None) else 0
            floor = max(int(terms.get(wire_key, 0)), int(floors["slots"].get(slot, 0)) if slot is not None else 0, map_term)
        why, term = _OH.verify_version_head(
            head, run_id=self.conn.run_id, slots=int(pol.owner_host_slots), manifest=manifest, maps=maps)
        if why:
            return why
        if term < floor:
            return "deposed_writer"
        with self._evl_lazy_lock():
            if term > int(terms.get(wire_key, 0)):
                terms[wire_key] = term
        self._raise_author_slot_floors({slot: int(term)})
        if floors.get("not_written"):
            return "author_floors_not_written"
        return ""

    def _sign_member_deliver_auth(self, *, dest: int, payload: bytes, idem: str) -> bytes:
        """A member of the existing tier (no learner session) signs the delivery
        with its node key (``mailbox_auth_seed``).  A relay with a learner
        verifier accepts no evidence without the author's signature."""
        seed = getattr(self, "mailbox_auth_seed", None)
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
            return b""
        import hashlib as _hashlib
        from mesh.runtime.backbone import mailbox_auth as _MA

        return _MA.sign_member_deliver_auth(
            run_id=self.conn.run_id,
            composer_id=int(self.conn.composer_id),
            dest_composer=int(dest),
            idempotency_key=idem,
            payload_digest=_hashlib.sha256(payload).digest(),
            seed=bytes(seed),
        )

    def _evidence_seq_kwargs(self, pid: str, dest: int | None = None) -> dict:
        """update_guards hook: the signed per-identity sequence number (``{}`` unless sealed)."""
        ro = getattr(self, "run_object", None)
        if not isinstance(ro, dict):
            return {}
        from mesh.guards.evidence_auth import evidence_grant_ids, next_evidence_seq
        inc = int(getattr(self, "learner_incarnation", 1) or 1)
        seq = next_evidence_seq(ro, pid, inc)
        if seq is None:
            return {}
        gids = evidence_grant_ids(ro, pid, inc, f"owner:{int(dest) if dest is not None else -1}")
        return {"evidence_seq": seq, **({"grant_ids": gids} if gids else {})}

    def _deliver_frames(self, *, dest: int, payload: bytes, kind: str, idem: str,
                        signed_rpc_auth: bytes = b""):
        signed_auth = bytes(signed_rpc_auth) if signed_rpc_auth else b""
        if not signed_auth:
            signed_auth = self._sign_sender_statement(dest=dest, payload=payload, idem=idem, kind=str(kind))
        if not signed_auth:
            auth_fn = getattr(self, "writer_auth_fn", None)
            if callable(auth_fn) and (
                str(kind) in _STATE_ITEM_KINDS or str(kind) in ("keyframe", "patch")
            ):
                raw_auth = auth_fn(payload, "evl-state")
                if raw_auth:
                    signed_auth = bytes(raw_auth)
        if not signed_auth and str(kind) in _STATE_ITEM_KINDS:
            # An expert state item with no writer statement of another scheme carries
            # its sender's statement (b'' for a sender with no key): a relay that
            # serves learners takes no state item without a verifiable author.
            signed_auth = self._sign_evidence_batch_auth(dest=dest, payload=payload, idem=idem, with_seq=False)
        head = pb.Header(
            run_id=self.conn.run_id,
            membership_epoch=self.conn.membership_epoch,
            composer_id=self.conn.composer_id,
            node_id=self.conn.node_id,
            dest_composer=int(dest),
            idempotency_key=idem,
            kind=kind,
            total_bytes=len(payload),
            dtype="opaque",
            signed_rpc_auth=signed_auth,
        )
        first = True
        for offset in range(0, len(payload), _CHUNK):
            piece = payload[offset : offset + _CHUNK]
            if first:
                yield pb.Frame(header=head, payload=piece)
                first = False
            else:
                yield pb.Frame(payload=piece)
        if first:
            yield pb.Frame(header=head, payload=b"")

    def _mailbox_stub_for(self, composer_id: int):
        """The stub that reaches ``composer_id``'s mailbox: its region relay
        when its node is mapped (MESH_BACKBONE_OWNER_REGION_MAP), else the
        connection's own stub. gRPC only -- the fabric stub has no
        per-endpoint channel, so a fabric transport keeps the legacy home.
        Channels are cached per canonical endpoint and dialed through
        ``_channel`` so the regional-entry dial map applies."""
        homes = getattr(self, "_mailbox_homes", None)
        if not homes or getattr(self.conn, "channel", None) is None:
            return self.conn.stub
        endpoint = homes.endpoint_of(int(composer_id))
        if endpoint is None or endpoint == self.conn.endpoint:
            return self.conn.stub
        with self._mailbox_stub_lock:
            stub = self._mailbox_stubs.get(endpoint)
            if stub is None:
                channel = _channel(endpoint)
                self._mailbox_channels[endpoint] = channel
                stub = pb_grpc.BackboneStub(channel)
                self._mailbox_stubs[endpoint] = stub
                self.conn.record("mailbox_home_channels")
                logger.info(
                    "mailbox home channel: composer=%d dest_region=%s endpoint=%s",
                    self.conn.composer_id,
                    homes.region_of(int(composer_id)), endpoint,
                )
        return stub

    def _deliver(self, *, dest: int, payload: bytes, kind: str, idem: str,
                 budget_s: float | None = None):
        self._check_launch_beacon()
        stub = self._mailbox_stub_for(dest)

        def frames(signed_auth: bytes = b""):
            yield from self._deliver_frames(
                dest=dest,
                payload=payload,
                kind=kind,
                idem=idem,
                signed_rpc_auth=signed_auth,
            )

        last_error = None
        # Outage policy (2026-09-20): UNAVAILABLE here is either the relay
        # channel saturating under the state fan-out burst (aad1: the LAST
        # destinations lost every retry while the burst drained) or the
        # relay itself down/restarting -- against a refused connection the
        # old five attempts burned out in seconds. Retry with capped
        # backoff for the outage budget instead; RPC deadlines are capped
        # by its remaining time. Deterministic per-destination stagger de-synchronizes
        # the retry herd without RNG. A NACK the relay only produces while
        # booting/shutting down (peer leg down, log not open) is retried
        # inside the same budget; every other NACK is returned to the
        # caller unchanged. Exhaustion is a refused ack, never a raise
        # (callers requeue: evidence/state publishers, repair pump).
        retry = OutageRetry(
            "deliver",
            budget_s=budget_s,
            record=self.conn.record,
            stagger_s=0.05 * (int(dest) % 8),
            stop=getattr(self, "_stop", None),
        )
        while True:
            if retry.failures and retry.budget_exhausted():
                break
            try:
                # Signed per attempt: the statement carries its signing time.
                signed_auth = self._sign_sender_statement(dest=dest, payload=payload, idem=idem, kind=str(kind))
                ack = stub.Deliver(
                    frames(signed_auth),
                    timeout=min(self.deliver_timeout_s, max(0.001, retry.remaining)),
                )
            except grpc.RpcError as exc:
                last_error = f"{rpc_status_name(exc) or exc!r}"
                if not retry.retryable_rpc(exc):
                    self.conn.record("deliver_failures")
                    return pb.DeliverAck(
                        accepted=False,
                        error=f"deliver failed: {last_error}",
                    )
                if not retry.failed(last_error):
                    break
                retry.wait()
                continue
            self.conn.record_wire("tx", f"relora_{kind}", len(payload))
            if not ack.accepted and is_transient_nack(ack.error):
                last_error = f"relay refused transiently: {ack.error}"
                self.conn.record("deliver_transient_nacks")
                if not retry.failed(last_error):
                    self.conn.record("deliver_failures")
                    return ack
                retry.wait()
                continue
            retry.succeeded()
            return ack
        self.conn.record("deliver_failures")
        return pb.DeliverAck(
            accepted=False,
            error=f"deliver failed after retries: {last_error or '?'}",
        )

    # ---- receive ---------------------------------------------------------
    def _scan_shm_handoff(self, *, force: bool = False) -> None:
        """CPU-ONLY INVARIANT: runs on the recv-split decode thread (poll
        thread in non-split mode) and must issue no CUDA -- installs are
        from_bytes + stage() bookkeeping; the GPU applies happen later on the
        TRAINING thread in the receiver's poll(). Deliberately not under
        CAPTURE_GATE.background(): holding the gate across filesystem
        traversal and controller locks stalls captures for nothing
        (capture_gate.py). If this ever grows a CUDA section, gate THAT
        section. Pinned by tests/runtime/test_capture_gate_worker_wiring.py.
        """
        if getattr(self, '_dyn_publication_enabled', False) or os.environ.get('MESH_DYN_ENABLE') == '1':
            return
        if self._shm_dir is None:
            return
        try:
            # EVERY rank scans: the relay picks the node leader as its
            # lowest REGISTERED cid, which under churn may not be the
            # mod-span rank -- whoever received the wire copy writes
            # shm, and everyone else (including the nominal leader)
            # must pick it up (2026-08-07 audit). Leaders additionally
            # prune consumed files.
            #
            # zeta perf: bounded cadence. The decode loop called this before
            # EVERY queue item (>=4 Hz idle, per item under load); each call
            # re-read a ~7k-file directory while holding the GIL. At most
            # one scan per _SHM_SCAN_INTERVAL_S (the idle cadence it already
            # had) and one cleanup per _SHM_CLEANUP_INTERVAL_S (files age out
            # at 900 s, so seconds of pruning delay change nothing). Paths
            # that need an immediate scan (EVL recovery) call _shm_scan
            # directly; `force` (a STATE item is about to install: its
            # predecessor may already sit on SHM, and installing the newer
            # patch first would be refused for a base mismatch and acked
            # away) scans unconditionally, exactly as before.
            now = time.monotonic()
            if force or now >= float(getattr(self, "_shm_scan_due", 0.0) or 0.0):
                self._shm_scan_due = now + _SHM_SCAN_INTERVAL_S
                self._shm_scan()
            if self._is_node_leader and now >= float(
                getattr(self, "_shm_cleanup_due", 0.0) or 0.0
            ):
                self._shm_cleanup_due = now + _SHM_CLEANUP_INTERVAL_S
                self._shm_cleanup()
        except Exception:  # noqa: BLE001
            self.conn.record("state_shm_errors")
            logger.exception("state shm hand-off failed")

    def _try_relora_spill(self, entry: tuple, entry_bytes: int) -> bool:
        """Write a mailbox item to disk and enqueue a stub. Ack still waits
        on install. False = stall Poll (mailbox holds)."""
        if not self._relora_spill or self._relora_spill_dir is None:
            return False
        sequence, header, payload = entry
        with self._relora_spill_lock:
            if (
                self._relora_spill_cap > 0
                and self._relora_spill_bytes + entry_bytes > self._relora_spill_cap
            ):
                return False
            path = self._relora_spill_dir / f"{int(sequence)}.bin"
            path.write_bytes(payload)
            self._relora_spill_paths[int(sequence)] = path
            self._relora_spill_bytes += entry_bytes
        import queue as _queue

        if self._decode_queue is None:
            return False
        try:
            self._decode_queue.put((sequence, header, b""), timeout=0.2)
        except _queue.Full:
            with self._relora_spill_lock:
                self._relora_spill_paths.pop(int(sequence), None)
                self._relora_spill_bytes = max(
                    0, self._relora_spill_bytes - entry_bytes
                )
            try:
                path.unlink()
            except OSError:
                pass
            return False
        self.conn.record("relora_hose_spills")
        self.conn.record("relora_hose_spill_bytes", float(entry_bytes))
        return True

    def _load_relora_spill(self, sequence: int, payload: bytes) -> bytes:
        with self._relora_spill_lock:
            path = self._relora_spill_paths.pop(int(sequence), None)
        if path is None:
            return payload
        blob = path.read_bytes()
        try:
            path.unlink()
        except OSError:
            pass
        with self._relora_spill_lock:
            self._relora_spill_bytes = max(
                0, self._relora_spill_bytes - len(blob)
            )
        return blob

    def _decode_loop(self) -> None:
        """WS-B F7 decode thread: from_bytes (sha verify) + stage/install.

        Drains the staged queue the poll thread feeds; also owns the shm
        hand-off scan in split mode (it is decode work too). Keeps draining
        after stop is set until the queue is empty so accepted items are
        never dropped on shutdown.
        """
        import queue as _queue

        staged = self._decode_queue
        assert staged is not None
        while not self._stop.is_set() or not staged.empty():
            self._scan_shm_handoff()
            try:
                sequence, header, payload = staged.get(timeout=0.25)
            except _queue.Empty:
                continue
            if _is_state_item(header):
                # Pre-throttle ordering for state: SHM predecessors first.
                self._scan_shm_handoff(force=True)
            queued_bytes = len(payload)
            payload = self._load_relora_spill(sequence, payload)
            try:
                self._install_item(sequence, header, payload)
                self.conn.record("relora_decode_items")
            finally:
                with self._decode_bytes_lock:
                    self._decode_pending_bytes -= queued_bytes

    def _poll_loop(self) -> None:
        import queue as _queue

        while not self._stop.is_set():
            if self._ack_frozen_at is not None and not self._intake_closed():
                # Intake reopened (drain finished without a restart):
                # rewind to the ack watermark so every retained item --
                # the refused one and everything after it -- is
                # redelivered. Duplicates dedup at the controller.
                #
                # Review round-2 #6 (split mode): items fetched BEFORE the
                # freeze may still sit in the decode queue; clearing the
                # freeze first would let their installs advance the
                # watermark past the refused row and ack it away. Rewind
                # only once the decoder is fully drained.
                decoder_idle = True
                if self._decode_queue is not None:
                    with self._decode_bytes_lock:
                        decoder_idle = (
                            self._decode_queue.empty()
                            and self._decode_pending_bytes == 0
                        )
                if decoder_idle:
                    self._cursor = self._installed_through
                    self._ack_frozen_at = None
                    self.conn.record("drain_refused_replays")
                    # Review review 2026-08-23 (P0 #3): a NON-LEADER replays
                    # from SHM, not the wire, and `_scan_poll_mail` marks a
                    # file seen BEFORE install. Rewinding only `_cursor`
                    # left the refused row's filename in `_mail_shm_seen`,
                    # so the scan skipped it forever and the leader (who
                    # saw it staged) never re-fetched it -- a permanently
                    # lost state/evidence row. Forget everything above the
                    # installed watermark so the rescan re-offers it.
                    _seen = getattr(self, "_mail_shm_seen", None)
                    if _seen:
                        _own = int(self.conn.composer_id)
                        _pfx = f"mail-{_own}-"
                        _keep = set()
                        for _n in _seen:
                            try:
                                _seq = int(_n[len(_pfx):-4]) if _n.startswith(_pfx) else None
                            except ValueError:
                                _seq = None
                            if _seq is not None and _seq <= int(self._installed_through):
                                _keep.add(_n)
                        self._mail_shm_seen = _keep
            if self._node_poll and not self._is_node_leader:
                try:
                    items = self._scan_poll_mail()
                except Exception:  # noqa: BLE001
                    self.conn.record("poll_errors")
                    logger.exception("node-poll shm scan failed")
                    time.sleep(0.5)
                    continue
                self._ingest_poll_items(items)
                continue
            try:
                items = self._drain_once()
            except grpc.RpcError as exc:
                self.conn.record("poll_failures")
                logger.debug("backbone poll retry: %s", exc.code())
                time.sleep(0.5)
                continue
            except Exception:  # noqa: BLE001
                self.conn.record("poll_errors")
                logger.exception("backbone poll loop iteration failed")
                time.sleep(0.5)
                continue
            if (
                self._node_poll
                and self._is_node_leader
                and getattr(self, "_sibling_poller", None) is None
            ):
                # Legacy in-loop sweep (MESH_BACKBONE_SIBLING_POLL_THREAD=0).
                try:
                    self._leader_poll_siblings()
                except Exception:  # noqa: BLE001
                    self.conn.record("node_poll_sibling_failures")
                    logger.exception("node-poll sibling sweep failed")
            self._ingest_poll_items(items)

    def _sibling_poll_loop(self) -> None:
        """EVL Stage A2: the leader's sibling-mailbox sweep on its own thread.

        In-loop, the sweep (7 evidence mailboxes, MBs per item) ran between
        two drains of the leader's OWN mailbox, so on owner boxes evidence
        won and the leader's state mailbox starved behind it. The sweep
        touches only the grpc stub, the per-sibling ack files and the shm
        staging files; the own-mailbox drain owns cursor/ack state -- no
        shared mutable state between the two threads.
        """
        while not self._stop.is_set():
            wrote = 0
            try:
                wrote = int(self._leader_poll_siblings() or 0)
            except Exception:  # noqa: BLE001
                self.conn.record("node_poll_sibling_failures")
                logger.exception("node-poll sibling sweep failed")
            self.conn.record("sibling_poll_sweeps")
            if wrote:
                # More may be waiting: a short breath, not a long-poll.
                self._stop.wait(0.05)
            else:
                self._stop.wait(max(0.05, self.poll_wait_ms / 1000.0))

    def _ingest_poll_items(self, items) -> None:
        import queue as _queue

        if self._recv_split:
            # WS-B F7: feed the staged queue; the decode thread owns
            # from_bytes + install + shm work. A full queue (items OR
            # bytes) blocks HERE (the network drain), never the decoder
            # -- and the mailbox keeps undelivered items because the
            # ack watermark only advances on install.
            if not items:
                time.sleep(max(0.05, self.poll_wait_ms / 1000.0))
                return
            for entry in items:
                entry_bytes = len(entry[2])
                while not self._stop.is_set():
                    with self._decode_bytes_lock:
                        over = (
                            self._decode_pending_bytes > 0
                            and self._decode_pending_bytes + entry_bytes
                            > self._decode_max_bytes
                        )
                    if over:
                        if self._try_relora_spill(entry, entry_bytes):
                            break
                        self.conn.record("recv_split_backpressure")
                        time.sleep(0.05)
                        continue
                    try:
                        self._decode_queue.put(entry, timeout=0.2)
                    except _queue.Full:
                        self.conn.record("recv_split_backpressure")
                        continue
                    with self._decode_bytes_lock:
                        self._decode_pending_bytes += entry_bytes
                    break
            return
        self._scan_shm_handoff(
            force=any(_is_state_item(item[1]) for item in items)
        )
        if not items:
            # Adapter used to clamp Poll wait_ms to 50ms, so an empty
            # mailbox tight-looped 32 composer Polls onto gossipsub
            # (ae42 Send Queue full). Sleep the configured long-poll
            # even if the relay returned immediately.
            time.sleep(max(0.05, self.poll_wait_ms / 1000.0))
            return
        for sequence, header, payload in items:
            self._install_item(sequence, header, payload)
            self.conn.record("relora_decode_items")

    def _intake_closed(self) -> bool:
        """Whether the controller is refusing intake (checkpoint drain)."""
        controller = self._controller
        if controller is None:
            return False
        probe = getattr(controller, "_drain_intake_closed", None)
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:  # noqa: BLE001
            return False

    def _install_item(self, sequence, header, payload) -> None:
        """Decode + install ONE mailbox item; never raises.

        CPU-ONLY INVARIANT: runs on the recv-split decode thread
        (MESH_STATE_RECV_SPLIT=1) or the poll thread in non-split mode, and
        must issue no CUDA -- from_bytes (sha verify) + receive_state/stage
        are CPU bookkeeping; the GPU applies happen later on the TRAINING
        thread in the receiver's poll(). Deliberately not under
        CAPTURE_GATE.background(): holding the gate across controller calls
        stalls captures for nothing (capture_gate.py). If this ever grows a
        CUDA section, gate THAT section. Pinned by
        tests/runtime/test_capture_gate_worker_wiring.py.
        """
        if getattr(self, '_dyn_publication_enabled', False) or os.environ.get('MESH_DYN_ENABLE') == '1':
            # A1 I-02: legacy mailbox bytes have no committed coverage proof.
            self.conn.record('dyn_unsigned_mailbox_refused')
            return
        from mesh.runtime.async_expert_state import ExpertStateArtifact
        from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
        from mesh.runtime.federated_relora_evidence_batch import (
            unpack_evidence_batch,
        )

        refused = False
        admitted_evidence_keys: set[tuple[str, int]] = set()
        try:
            if header.kind in ("state", "state_batch", "state_keyframe") and self._owner_hosting_sealed():
                # Trusted owner hosting: expert state enters a relay only through
                # PublishState and reaches a learner only through SyncExperts, where
                # each version comes with its writer's statement.  A mailbox item
                # carries none, so it is whatever the relay says it is: acked and
                # dropped, never handed to the controller.
                self.conn.record("state_item_refused_owner_hosting")
                header_kind = None
            elif self._evl_active() and header.kind in (
                "state", "state_batch", "state_keyframe"
            ):
                # EVL §3.4: state arrives through SyncExperts; a legacy
                # fan-out row (a relay still on the old lane) is acked and
                # ignored -- never installed twice, never retained.
                self.conn.record("evl_legacy_state_ignored")
                header_kind = None
            else:
                header_kind = header.kind
            if header_kind is None:
                pass
            elif header.kind == "step_heartbeat":
                # Fix D: feed the governor's fleet-step store directly --
                # same stamp-ordered semantics as evidence observations,
                # available from step 0 (evidence first publishes ~step
                # 130; the governor free-ran blind until then -- gen-14:
                # 69-step spread at step ~170 with governor=10). Never
                # refused, never retained: a heartbeat is a point sample.
                import json as _json

                try:
                    row = _json.loads(payload.decode("utf-8"))
                    row_gen = str(row.get("gen", "") or "")
                    if row_gen:
                        try:
                            from mesh.runtime.fleet_generation import (
                                fleet_generation_id,
                            )

                            _own = str(fleet_generation_id() or "")
                        except Exception:  # noqa: BLE001
                            _own = ""
                        if _own and row_gen != _own:
                            raise ValueError("foreign-generation heartbeat")
                    observe = getattr(
                        self._controller, "observe_peer_step", None
                    )
                    if observe is not None:
                        observe(
                            node=int(row["node"]),
                            step=int(row["step"]),
                            stamp_ms=int(row.get("stamp_ms", 0) or 0),
                        )
                    self.conn.record("step_heartbeats_received")
                except Exception:  # noqa: BLE001 - fail-open by design
                    self.conn.record("step_heartbeat_decode_failures")
            elif header.kind == "evidence_batch":
                admitted = 0
                owner_guard = getattr(self._controller, "owner_learner_evidence_guard", None)
                if owner_guard is None:
                    owner_guard = getattr(self, "_evidence_guard", None)
                verified_l = None
                signer_may_name = None
                batch_auth = bytes(getattr(header, "signed_rpc_auth", b"") or b"")
                batch_digest = None
                owner_auth_verified = False
                owner_auth_rejected = False
                _author_why = self._owner_evidence_author_refusal(
                    header, payload, has_guard=owner_guard is not None, guard=owner_guard)
                if _author_why:
                    # The owner itself refuses evidence whose author it cannot verify: a relay is
                    # trusted to be available, not to say who wrote an update.
                    self.conn.record("owner_evidence_refused_unverified_author")
                    self.conn.record(f"owner_evidence_refused_{_author_why}")
                    if _author_why == "missing_author_statement":
                        self.conn.record("owner_evidence_refused_missing_auth")   # the counter this refusal always had
                    print(
                        f"OWNER_EVIDENCE_GUARD_REJECTED seq={sequence} "
                        f"src_cid={int(getattr(header, 'composer_id', 0) or 0)} author={_author_why}",
                        flush=True,
                    )
                    owner_auth_rejected = True
                if owner_guard is not None and not owner_auth_rejected:
                    from mesh.control import learner_tier as _LT
                    src_cid = int(getattr(header, "composer_id", 0) or 0)
                    member_statement = False
                    if batch_auth and src_cid < _LT.TIER_COMPOSER_BASE_START:
                        # A member of the existing tier signs with its node key; the
                        # relay checked that key against the member's admitted row.
                        # Here the signature and its binding to this delivery are
                        # checked again (no age limit: the row may have waited).
                        from mesh.runtime.backbone import mailbox_auth as _MA
                        if _MA.peek_delivery_auth(batch_auth)[0] == "member":
                            member_statement = True
                            import hashlib as _hashlib
                            try:
                                _MA.verify_member_deliver_auth(
                                    batch_auth,
                                    run_id=str(getattr(header, "run_id", "") or self.conn.run_id),
                                    composer_id=src_cid,
                                    dest_composer=int(getattr(header, "dest_composer", 0) or getattr(self._controller, "composer_id", 0)),
                                    idempotency_key=str(getattr(header, "idempotency_key", "") or ""),
                                    payload_digest=_hashlib.sha256(payload).digest(),
                                    max_age_ms=1 << 62,
                                )
                                self.conn.record("owner_member_evidence_verified")
                            except Exception as exc:  # noqa: BLE001
                                self.conn.record("owner_member_evidence_rejected")
                                print(
                                    f"OWNER_EVIDENCE_GUARD_REJECTED seq={sequence} src_cid={src_cid} member err={exc!r}",
                                    flush=True,
                                )
                                owner_auth_rejected = True
                            batch_auth = b""
                    if not member_statement and (src_cid >= _LT.TIER_COMPOSER_BASE_START or batch_auth):
                        import hashlib as _hashlib
                        batch_digest = _hashlib.sha256(payload).digest()
                        try:
                            verified_l = owner_guard.verify_signed_evidence(
                                auth_bytes=batch_auth,
                                run_id=str(getattr(header, "run_id", "") or self.conn.run_id),
                                dest_composer=int(getattr(header, "dest_composer", 0) or getattr(self._controller, "composer_id", 0)),
                                idempotency_key=str(getattr(header, "idempotency_key", "") or ""),
                                payload_digest=batch_digest,
                            )
                            signer_may_name = getattr(owner_guard, "signer_may_name", None)
                            if callable(signer_may_name) and not signer_may_name(verified_l, src_cid):
                                self.conn.record("owner_evidence_refused_signer_mismatch")
                                raise ValueError("evidence signer is not the named participant")
                            owner_auth_verified = True
                            self.conn.record("owner_learner_evidence_verified")
                            if owner_guard.verified_count <= 5 or (owner_guard.verified_count % 25) == 0:
                                print(
                                    f"OWNER_EVIDENCE_GUARD_VERIFIED pid={verified_l.participant_id[:12]} "
                                    f"src_cid={src_cid} verified={owner_guard.verified_count} rejected={owner_guard.rejected_count}",
                                    flush=True,
                                )
                        except Exception as exc:  # noqa: BLE001
                            self.conn.record("owner_learner_evidence_rejected")
                            if not batch_auth:
                                self.conn.record("owner_evidence_refused_missing_auth")
                            elif verified_l is None:
                                self.conn.record("owner_evidence_refused_invalid_session")
                            print(
                                f"OWNER_EVIDENCE_GUARD_REJECTED seq={sequence} src_cid={src_cid} "
                                f"verified={owner_guard.verified_count} rejected={owner_guard.rejected_count} err={exc!r} "
                                f"naming={getattr(owner_guard, 'last_naming_detail', '')}",
                                flush=True,
                            )
                            owner_auth_rejected = True
                frames = [] if owner_auth_rejected else list(unpack_evidence_batch(payload))
                for raw in frames:
                    try:
                        artifact = FederatedHeadEvidence.from_bytes(raw)
                        if owner_auth_verified and callable(signer_may_name):
                            _m_cid = int(artifact.manifest.composer_id)
                            _parts = artifact.manifest.participants
                            if not signer_may_name(verified_l, _m_cid) or (
                                _parts and any(not signer_may_name(verified_l, int(_p)) for _p in _parts)
                            ):
                                self.conn.record("owner_evidence_refused_signer_mismatch")
                                continue
                        if batch_auth:
                            # The artifact is a frozen dataclass: plain attribute
                            # assignment raises and the frame would be dropped as a
                            # decode failure.
                            object.__setattr__(artifact, "signed_rpc_auth", batch_auth)
                            object.__setattr__(artifact, "_evidence_payload_digest", batch_digest)
                            object.__setattr__(
                                artifact, "_evidence_idempotency_key",
                                str(getattr(header, "idempotency_key", "") or ""),
                            )
                            object.__setattr__(
                                artifact, "_evidence_dest_composer",
                                int(getattr(header, "dest_composer", 0) or 0),
                            )
                            object.__setattr__(artifact, "_owner_evidence_auth_verified", owner_auth_verified)
                        if not self._artifact_identity_ok(artifact.manifest):
                            self._maybe_send_epoch_nack(artifact.manifest)
                        if (
                            getattr(getattr(self, "_expert_policy", None), "open_fleet_sparse_fold", False)
                            and not self._is_owned_evidence_key(artifact.manifest.key)
                        ):
                            self.conn.record("owner_evidence_refused_not_owned")
                            continue
                        outcome = self._controller.receive_evidence(
                            artifact.manifest.composer_id, artifact
                        )
                        if (isinstance(outcome, dict) and outcome.get("fold_cadence")
                                and (outcome["status"] != "accepted"
                                     or outcome["fold_cadence"]["policies"][-1]["policy_version"] > artifact.manifest.fold_policy_version)):
                            self._send_fold_policy_response(
                                dest=int(artifact.manifest.composer_id), outcome=outcome,
                                idem=(f"fold-policy:{artifact.manifest.idempotency_key}:"
                                      f"{outcome['fold_cadence']['policies'][-1]['policy_version']}:"
                                      f"{outcome['fold_cadence']['committed_version']}"))
                            if outcome.get("status") != "accepted":
                                continue
                        if outcome == "draining":
                            # Drain-close refusal: the batch stays in the
                            # mailbox (already-accepted members dedup on
                            # redelivery).
                            refused = True
                        else:
                            is_admitted = (
                                outcome in ("admitted", "accepted")
                                or outcome is True
                                or (
                                    isinstance(outcome, dict)
                                    and outcome.get("status") == "accepted"
                                    and outcome.get("admitted", True) is not False
                                )
                            )
                            if is_admitted:
                                admitted += 1
                                if getattr(self, "_defer_evidence_ack", False):
                                    ek = artifact.manifest.key
                                    bv = int(artifact.manifest.base_version)
                                    if not self._is_owned_evidence_key(ek):
                                        self.conn.record("deferred_ack_skipped_non_owned")
                                        self.conn.record("owner_evidence_refused_not_owned")
                                    else:
                                        cur_v = self._current_key_version_for_defer_ack(ek)
                                        lag_lim = self._reanchor_lag_limit_for_defer_ack(ek)
                                        if cur_v is not None and bv < (cur_v - lag_lim):
                                            self.conn.record("deferred_ack_skipped_superseded")
                                            self.conn.record("owner_evidence_refused_stale")
                                        else:
                                            admitted_evidence_keys.add(
                                                (
                                                    str(ek.wire_key),
                                                    bv,
                                                    str(artifact.manifest.idempotency_key),
                                                )
                                            )
                            elif outcome == "duplicate":
                                self.conn.record("owner_evidence_refused_replay")
                            else:
                                if getattr(self, "_defer_evidence_ack", False):
                                    self.conn.record("deferred_ack_skipped_rejected")
                    except Exception as exc:  # noqa: BLE001
                        print(
                            "evidence_frame_decode_failed "
                            f"seq={sequence} err={exc!r}",
                            flush=True,
                        )
                        self.conn.record("evidence_frame_failures")
                if admitted == 0 and not refused and frames:
                    print(
                        "evidence_batch_zero_admit "
                        f"seq={sequence} frames={len(frames)}",
                        flush=True,
                    )
                self.conn.record("evidence_received")
            elif header.kind in ("state", "state_keyframe"):
                # Whoever the relay addressed installs and (in shm
                # mode) republishes for its node-mates. Gating this on
                # SELF-computed leadership discarded artifacts whenever
                # the relay's leader choice (lowest registered cid)
                # differed from the mod-span rank (2026-08-07 audit);
                # duplicates are cheap -- the controller and the shm
                # writer are both idempotent.
                artifact = ExpertStateArtifact.from_bytes(payload)
                identity_ok = self._artifact_identity_ok(artifact.manifest)
                # Review round-2 #5: read the gate BEFORE the call too --
                # intake reopening between receive_state() and the check
                # would classify a drain-refused artifact as a duplicate
                # and ack it away. Retaining a real duplicate is harmless.
                closed_before = self._intake_closed()
                accepted = self._controller.receive_state(artifact)
                if not accepted and (closed_before or self._intake_closed()):
                    # Refused by the drain (a duplicate seen while closed
                    # retains too, harmlessly: redelivery dedups).
                    refused = True
                elif not identity_ok:
                    # Stale-lineage item: acked (the mailbox advances) but
                    # NEVER written into the shm hand-off -- that write is
                    # how one bounded backlog seeded an infinite local
                    # replay on every rank (atlas-g). Tell the sender.
                    self._maybe_send_epoch_nack(artifact.manifest)
                else:
                    self.conn.record("state_received")
                    if getattr(self, "_defer_evidence_ack", False):
                        ek = artifact.manifest.key
                        nv = int(artifact.manifest.new_version)
                        lag_lim = self._reanchor_lag_limit_for_defer_ack(ek)
                        with self._evidence_ack_lock:
                            prev = self._deferred_ack_key_versions.get(str(ek.wire_key), -1)
                            if nv > prev:
                                self._deferred_ack_key_versions[str(ek.wire_key)] = nv
                        superseded_v = nv - 1 - lag_lim
                        if superseded_v >= 0:
                            self.release_evidence_ack(
                                str(ek.wire_key),
                                through_base_version=superseded_v,
                            )
                    if self._shm_dir is not None:
                        self._shm_write(
                            header.idempotency_key
                            or f"seq{sequence}",
                            payload,
                        )
            elif header.kind == "state_batch":
                # Defensive: relays with MESH_BACKBONE_STATE_BATCH=1
                # unpack batches into per-item `state` rows, so this
                # only triggers when an unflipped relay stored the
                # container verbatim (mixed deploy). Installing it
                # here turns that skew into extra work, not loss.
                from mesh.runtime.federated_relora_state_batch import (
                    unpack_state_batch,
                )

                for item_idem, frame in unpack_state_batch(payload):
                    # Per-frame isolation: one bad member must not skip
                    # the rest of an already-ACKed container.
                    try:
                        artifact = ExpertStateArtifact.from_bytes(frame)
                        identity_ok = self._artifact_identity_ok(
                            artifact.manifest
                        )
                        closed_before = self._intake_closed()
                        accepted = self._controller.receive_state(artifact)
                        if not accepted and (
                            closed_before or self._intake_closed()
                        ):
                            refused = True
                            continue
                        if not identity_ok:
                            # Ack the member, never spool it (atlas-g).
                            self._maybe_send_epoch_nack(artifact.manifest)
                            continue
                        if self._shm_dir is not None:
                            self._shm_write(
                                item_idem or f"seq{sequence}", frame
                            )
                    except Exception:  # noqa: BLE001
                        self.conn.record("state_batch_item_failures")
                        logger.exception(
                            "failed installing state batch member %s",
                            item_idem,
                        )
                self.conn.record("state_batches_received")
            elif header.kind == "fold_policy_response":
                import json
                response = json.loads(payload)
                resp_layer = response.get("layer_index")
                if int(header.composer_id) != physical_owner(
                    int(response["expert_id"]),
                    self.world_size,
                    layer_index=int(resp_layer) if resp_layer is not None else None,
                ):
                    raise ValueError("fold policy response is not from the expert owner")
                _fpr_why = self._fold_policy_response_refusal(header, payload, response)
                if _fpr_why:
                    # The relay is not believed about who wrote this: the owner's
                    # signature did not verify, so nothing is adopted.
                    self.conn.record("fold_policy_response_refused")
                    self.conn.record(f"fold_policy_response_refused_{_fpr_why}")
                else:
                    if isinstance(response, dict):
                        response.pop("owner_host_map", None)
                    self._controller.receive_fold_policy_response(response)
            elif header.kind == "epoch_nack":
                self._record_epoch_nack(payload)
            elif header.kind == "repair_request":
                self._handle_repair_request(payload)
            else:
                self.conn.record("unknown_kind")
                logger.warning(
                    "backbone item %d has unknown kind %r",
                    sequence, header.kind,
                )
        except Exception:  # noqa: BLE001
            # Never let one bad item stop the poller: the fleet keeps
            # producing, and a wedged consumer is how a mailbox grows
            # without bound.
            self.conn.record("item_install_failures")
            logger.exception(
                "failed installing backbone item %d (%s)",
                sequence, header.kind,
            )
        if refused:
            # Finding #3: refusal is backpressure, not consumption. Freeze
            # the ack watermark at the FIRST refused sequence; the relay
            # keeps everything from here on, and _poll_loop rewinds the
            # cursor for redelivery once intake reopens.
            if self._ack_frozen_at is None or sequence < self._ack_frozen_at:
                self._ack_frozen_at = sequence
            self.conn.record("drain_refused_retained")
            return
        if self._ack_frozen_at is not None:
            # Later items may install, but the watermark must not advance
            # past an unacked refused item ("ack through" semantics).
            return
        # Acknowledge through this sequence otherwise: a poisoned
        # item that is retried forever blocks every later item behind
        # it. It is counted above so the loss is visible.
        if getattr(self, "_defer_evidence_ack", False):
            with self._evidence_ack_lock:
                if header.kind == "evidence_batch" and admitted_evidence_keys:
                    self._pending_evidence_seqs[int(sequence)] = admitted_evidence_keys
                self._max_completed_seq = max(self._max_completed_seq, int(sequence))
                self._recompute_installed_through_locked()
        else:
            self._installed_through = max(self._installed_through, sequence)
        if (
            getattr(self, "_node_poll", False)
            and not getattr(self, "_is_node_leader", False)
            and getattr(self, "_mail_shm_dir", None) is not None
        ):
            self._write_mail_ack(
                int(self.conn.composer_id), self._installed_through
            )

    # ---- EVL Stage A4: repair requests over the backbone lane -------------
    def _repair_request_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._pump_repair_requests(time.monotonic())
            except Exception:  # noqa: BLE001
                self.conn.record("repair_requests_pump_errors")
                logger.exception("repair request pump failed")
            self._stop.wait(1.0)

    def _pump_repair_requests(self, now: float) -> None:
        """Ask each owner for a keyframe for every key whose patch chain
        broke here (EXPERT_VERSION_LOG.md A4). Every rank runs this (each
        rank's receiver has its own chain state). Bounded: one pass per
        MESH_BACKBONE_REPAIR_REQUEST_S, <=64 keys per pass, per-key cooldown
        MESH_BACKBONE_REPAIR_REQUEST_COOLDOWN_S. The request is a tiny
        mailbox item addressed to the OWNER composer; the owner answers
        through schedule_repair_keyframe (the one minting door)."""
        controller = self._controller
        if controller is None:
            return
        interval = float(
            os.environ.get("MESH_BACKBONE_REPAIR_REQUEST_S", "30") or 30.0
        )
        if (
            interval <= 0
            or now - getattr(self, "_repair_request_last_pass", 0.0) < interval
        ):
            return
        self._repair_request_last_pass = now
        if not hasattr(self, "_repair_request_sent_at"):
            self._repair_request_sent_at = {}
        receiver = getattr(controller, "state_receiver", None)
        required = getattr(receiver, "_repair_required", None)
        if not required:
            return
        lock = getattr(receiver, "_lock", None)
        if lock is not None:
            with lock:
                keys = list(required)
        else:
            keys = list(required)
        cooldown = float(
            os.environ.get("MESH_BACKBONE_REPAIR_REQUEST_COOLDOWN_S", "120")
            or 120.0
        )
        own = int(self.conn.composer_id)
        world = max(1, int(self.world_size))
        budget = 64
        # Oldest-first (never-asked first): a stable set order must not
        # starve the keys at the back (Review r1 #5).
        sent_at = self._repair_request_sent_at
        attempted_at = getattr(self, "_repair_request_attempt_at", None)
        if attempted_at is None:
            attempted_at = self._repair_request_attempt_at = {}
        # Least-recently ATTEMPTED first (r2 #5): a key whose send failed is
        # charged an attempt like any other, so a failing prefix can never
        # monopolize the 64-key budget of every pass.
        keys.sort(key=lambda k: attempted_at.get(str(getattr(k, "wire_key", k)), -1.0))
        # start021 (2026-09-08, relay_d relay convoy): ONE mailbox item per
        # OWNER per pass carrying every key it is asked for, not one item
        # per key. With thousands of keys in debt on the slow-uplink boxes
        # the per-key form put ~55 tiny persisted mails/s (73k rows in 40
        # min) on one relay; every put is a store-lock + WAL commit, and the
        # convoy behind that lock starved the relay's own trunk home. The
        # owner handler accepts both shapes (``wire_key`` / ``wire_keys``).
        batches: dict = {}
        for key in keys:
            if budget <= 0 or self._stop.is_set():
                break
            wire_key = str(getattr(key, "wire_key", key))
            last = sent_at.get(wire_key)
            if last is not None and now - last < cooldown:
                continue
            owner = physical_owner(
                int(key.expert_id),
                world,
                layer_index=getattr(key, "layer_index", None),
            )
            attempted_at[wire_key] = now
            budget -= 1
            if owner == own:
                # Our own key in debt cannot happen for an owner's folds, but
                # if it ever does the one minting door is local.
                scheduler = getattr(controller, "schedule_repair_keyframe", None)
                if scheduler is not None:
                    try:
                        scheduler(key)
                        self.conn.record("repair_requests_local")
                        sent_at[wire_key] = now
                    except Exception:  # noqa: BLE001
                        self.conn.record("repair_requests_errors")
                continue
            batches.setdefault(int(owner), []).append(wire_key)
        bucket = int(now // max(1.0, cooldown))
        for owner, wire_keys in batches.items():
            if self._stop.is_set():
                break
            payload = json.dumps(
                {"wire_keys": wire_keys, "requester": own}, sort_keys=True
            ).encode("utf-8")
            idem = f"rq:{own}:{owner}:{bucket}"
            ack = self._deliver(
                dest=int(owner), payload=payload, kind="repair_request",
                idem=idem, budget_s=30.0,
            )
            if getattr(ack, "accepted", False):
                for wire_key in wire_keys:
                    sent_at[wire_key] = now
                self.conn.record("repair_requests_sent")
                self.conn.record("repair_requests_keys_sent", float(len(wire_keys)))
            else:
                # A failed send must not consume the cooldown: the keys are
                # eligible again on the next pass (the pass interval is the
                # backoff).
                self.conn.record("repair_requests_failed")
        for ledger in (self._repair_request_sent_at, attempted_at):
            if len(ledger) > 65536:
                stale = [k for k, t in ledger.items() if now - t > cooldown]
                for k in stale:
                    ledger.pop(k, None)

    def _resolve_wire_key(self, wire_key: str):
        """wire_key -> ExpertStateKey via the controller bridge's location
        map (cached; rebuilt on a miss so promotions/new keys resolve)."""
        controller = self._controller
        if controller is None:
            return None
        index = getattr(self, "_wire_key_index", None)
        if index is None:
            index = self._wire_key_index = {}
        key = index.get(wire_key)
        if key is not None:
            return key
        bridge = getattr(controller, "bridge", None)
        locations = getattr(bridge, "_locations", None)
        if not locations:
            return None
        self._wire_key_index = {k.wire_key: k for k in list(locations)}
        return self._wire_key_index.get(wire_key)

    def _handle_repair_request(self, payload: bytes) -> None:
        """Owner side of A4: schedule a fenced repair keyframe for the key."""
        controller = self._controller
        try:
            data = json.loads(bytes(payload).decode("utf-8"))
            requester = int(data["requester"])
            # Batched form (start021): ``wire_keys`` list; legacy single
            # ``wire_key`` still accepted so mixed-version fleets interoperate.
            if "wire_keys" in data:
                wire_keys = [str(k) for k in data["wire_keys"]]
                if not wire_keys or len(wire_keys) > 4096:
                    raise ValueError("repair batch size")
            else:
                wire_keys = [str(data["wire_key"])]
        except Exception:  # noqa: BLE001
            self.conn.record("repair_requests_malformed")
            return
        if not 0 <= requester < max(1, int(self.world_size)):
            self.conn.record("repair_requests_malformed")
            return
        scheduler = getattr(controller, "schedule_repair_keyframe", None)
        if scheduler is None:
            self.conn.record("repair_requests_unhandled")
            return
        for wire_key in wire_keys:
            key = self._resolve_wire_key(wire_key)
            if key is None:
                self.conn.record("repair_requests_unknown_key")
                continue
            try:
                enqueued = bool(scheduler(key))
            except Exception:  # noqa: BLE001
                self.conn.record("repair_requests_errors")
                logger.exception("repair request for %s failed", wire_key)
                continue
            # schedule_repair_keyframe is append-only: True = enqueued for the
            # poll thread (which dedups at adoption), False = not our key.
            self.conn.record(
                "repair_requests_enqueued" if enqueued
                else "repair_requests_not_owner"
            )

    # ---- EVL Stage B §3.4: pull-based expert state sync -------------------
    def _evl_active(self) -> bool:
        """EVL gating of the legacy state kinds applies only once this
        relay has ANSWERED a SyncExperts (Review r1 #8 / r2 #7: a generated
        stub always has the method; only a successful response proves the
        relay serves it). Never discard legacy rows while the pull lane
        cannot replace them."""
        if not getattr(self, "_evl_enabled", False):
            return False
        if getattr(self, "_evl_confirmed", False):
            return True
        # Review r7 #1: only the rank that syncs learns the relay serves EVL;
        # its node-mates read the leader's shm marker so no rank keeps
        # installing legacy rows on top of EVL tails.
        path = self._evl_marker_path()
        if path is not None:
            try:
                if path.exists():
                    self._evl_confirmed = True
                    self.conn.record("evl_confirmed_via_marker")
                    return True
            except OSError:
                pass
        return False

    def _evl_stub(self):
        """The EVL RPC surface: a DIRECT gRPC stub to the EVL relay
        (MESH_EVL_RELAY, default this connection's entry relay). The
        fabric transport's FabricStub has no EVL RPCs (Review r4 #3), and
        INV-2 already lets trainers dial relays directly (fleet_barrier).
        A connection whose stub is a raw gRPC BackboneStub serving
        SyncExperts is reused as-is (tests inject one)."""
        override = getattr(self, "_evl_stub_obj", None)
        if override is not None:
            return override
        stub = self.conn.stub
        explicit = os.environ.get("MESH_EVL_RELAY", "").strip()
        physical = os.environ.get("MESH_EVL_DIAL_ADDRESS", "").strip()
        # An expert-only measured ingress must not be rewritten through the
        # backbone plane's geographic proxy map. Keep the relay identity and
        # all generation interceptors; this changes only its socket address.
        # Review r5 #2: an explicit MESH_EVL_RELAY always wins; only without
        # it is a capable transport stub reused.
        if not explicit and not physical and callable(getattr(stub, "SyncExperts", None)):
            return stub
        endpoint = explicit or getattr(self.conn, "endpoint", "")
        if not endpoint or not hasattr(pb_grpc, "BackboneStub"):
            return stub
        lock = getattr(self, "_evl_stub_lock", None)
        if lock is None:
            lock = self._evl_stub_lock = threading.Lock()
        with lock:
            if getattr(self, "_evl_closed", False):
                # Review r6 #6: after close() nothing may redial -- a fetch
                # worker outliving shutdown must fail, not leak a channel.
                raise BackboneError("EVL client closed")
            if getattr(self, "_evl_stub_obj", None) is None:
                self._evl_channel = (_channel(endpoint, dial_address=physical)
                                     if physical else _channel(endpoint))
                self._evl_stub_obj = pb_grpc.BackboneStub(self._evl_channel)
                self.conn.record("evl_stub_dialed")
        return self._evl_stub_obj

    def _evl_pace(self, nbytes: int) -> None:
        """Thread-safe pacing governor (Review r5 #4): EVERY received byte --
        inline pages, HTTP chunks, retries, fallbacks, bodies later refused
        -- advances one rolling deadline; the caller waits it out
        (interruptible). Target, never a cap: MESH_EVL_MAX_MBPS=0 = off."""
        mbps = float(os.environ.get("MESH_EVL_MAX_MBPS", "0") or 0.0)
        if mbps <= 0 or nbytes <= 0:
            return 0.0
        lock = getattr(self, "_evl_pace_lock", None)
        if lock is None:
            lock = self._evl_pace_lock = threading.Lock()
        with lock:
            now = time.monotonic()
            deadline = max(getattr(self, "_evl_pace_deadline", now), now)
            deadline += nbytes * 8 / (mbps * 1e6)
            self._evl_pace_deadline = deadline
        t0 = time.monotonic()
        while not self._stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._stop.wait(min(1.0, remaining))
        return time.monotonic() - t0   # slept seconds: NOT I/O time

    def _evl_stub_has(self, name: str) -> bool:
        return callable(getattr(self._evl_stub(), name, None)) and hasattr(
            pb, "SyncExpertsRequest"
        )

    # ---- EVL consumer transport (b129 RCA part B: F-B2) ----------------------
    # Learners 200-300 ms from their EVL relay paid ~80 s per page (0.4 s on
    # 25 ms boxes): one non-keep-alive urllib connection per blob, 4-8 fixed
    # workers and a fixed 192 MiB / 120 s page. (Their relay is chosen by
    # measured RTT at render time -- ops/fleet/measure_relay_homes.py -- and
    # sealed like every other home.) These helpers are lazily created so
    # stub meshes (tests build objects with object.__new__) work unchanged.

    def _evl_lazy_lock(self) -> threading.Lock:
        # Module-level: the sync and mate threads may race the first use,
        # and stub meshes never run __init__ (Review r1 P2).
        return _EVL_LAZY_INIT_LOCK

    def _evl_http_pool(self) -> "_evlt.KeepAlivePool":
        """ONE keep-alive connection pool per mesh, shared by every fetch
        worker and reused across pages (F-B2): a blob on a warm connection
        costs one round trip, not connect + request + slow start."""
        pool = getattr(self, "_evl_pool", None)
        if pool is not None:
            return pool
        with self._evl_lazy_lock():
            pool = getattr(self, "_evl_pool", None)
            if pool is None:
                pool = _evlt.KeepAlivePool(
                    idle_s=_evlt.env_float("MESH_EVL_HTTP_IDLE_S", 30.0),
                    max_idle_per_host=max(
                        8, _evlt.env_int("MESH_EVL_BLOB_WORKERS_MAX", 64) * 2
                    ),
                    record=self.conn.record,
                )
                self._evl_pool = pool
        return pool

    def _evl_monitor(self) -> "_evlt.EvlCapacityMonitor":
        mon = getattr(self, "_evl_capacity", None)
        if mon is not None:
            return mon
        with self._evl_lazy_lock():
            mon = getattr(self, "_evl_capacity", None)
            if mon is None:
                mon = _evlt.EvlCapacityMonitor(
                    window_s=_evlt.env_float("MESH_EVL_CAPACITY_WINDOW_S", 300.0),
                    alarm_ratio=_evlt.env_float("MESH_EVL_CAPACITY_ALARM_RATIO", 1.2),
                    falling_ratio=_evlt.env_float("MESH_EVL_CAPACITY_FALLING_RATIO", 0.9),
                    alarm_after_s=_evlt.env_float("MESH_EVL_CAPACITY_ALARM_S", 300.0),
                    root_match_alarm_s=_evlt.env_float(
                        "MESH_EVL_ROOT_MATCH_ALARM_S", 900.0
                    ),
                    page_target_s=_evlt.env_float("MESH_EVL_PAGE_TARGET_S", 10.0),
                )
                self._evl_capacity = mon
        return mon

    def _evl_gauge(self, name: str, value: float) -> None:
        """Set a gauge in the (additive) connection metrics dict."""
        conn = self.conn
        lock = getattr(conn, "_metrics_lock", None)
        try:
            if lock is not None:
                with lock:
                    conn.metrics[name] = float(value)
            else:
                conn.metrics[name] = float(value)
        except Exception:  # noqa: BLE001 - telemetry never fails a sync
            pass

    @staticmethod
    def _evl_page_ceiling() -> int:
        return int(
            os.environ.get("MESH_EVL_SYNC_MAX_BYTES", str(192 << 20)) or 0
        ) or (192 << 20)

    def _evl_page_request(self) -> tuple[int, float]:
        """(max_bytes, stream deadline) for the next SyncExperts call.
        ``MESH_EVL_SYNC_MAX_BYTES`` is the CEILING and
        ``MESH_EVL_SYNC_TIMEOUT_S`` the deadline FLOOR; the page asked for
        is what the measured link moves in ``MESH_EVL_PAGE_TARGET_S`` and
        the deadline stretches (up to ``MESH_EVL_SYNC_TIMEOUT_MAX_S``) to
        3x the page's measured transfer time -- no all-or-nothing page."""
        ceiling = self._evl_page_ceiling()
        floor_s = _evlt.env_float("MESH_EVL_SYNC_TIMEOUT_S", 120.0)
        max_s = max(floor_s, _evlt.env_float("MESH_EVL_SYNC_TIMEOUT_MAX_S", 600.0))
        mon = self._evl_monitor()
        page = mon.page_bytes(ceiling)
        deadline = mon.deadline_s(page, floor_s=floor_s, ceiling_s=max_s)
        self._evl_gauge("evl_page_request_bytes", float(page))
        self._evl_gauge("evl_page_deadline_s", float(deadline))
        return page, deadline

    def _evl_fetch_workers(self, remote: int) -> int:
        """Fetch concurrency for a page (F-B2): Little's law on the measured
        per-item latency, so the bandwidth-delay product of a 300 ms link
        is filled. ``MESH_EVL_BLOB_WORKERS`` is the floor (default 4),
        ``MESH_EVL_BLOB_WORKERS_MAX`` the ceiling (default 64)."""
        mon = self._evl_monitor()
        workers = _evlt.littles_law_workers(
            remote_items=remote,
            item_latency_s=mon.item_latency_s(),
            target_drain_s=_evlt.env_float("MESH_EVL_PAGE_TARGET_S", 10.0),
            publish_items_per_s=mon.publish_rate(),
            headroom=_evlt.env_float("MESH_EVL_CAPACITY_HEADROOM", 2.0),
            floor=max(1, _evlt.env_int("MESH_EVL_BLOB_WORKERS", 4)),
            cap=max(1, _evlt.env_int("MESH_EVL_BLOB_WORKERS_MAX", 64)),
        )
        self._evl_gauge("evl_fetch_workers", float(workers))
        return workers

    def _evl_capacity_tick(self) -> dict:
        """Publish capacity gauges; log the download-capacity alarm on its
        transitions (plus one reminder per alarm period), never per key."""
        snap = self._evl_monitor().evaluate()
        ratio = snap["capacity_ratio"]
        self._evl_gauge("evl_capacity_ratio", 99.0 if ratio == float("inf") else min(99.0, ratio))
        self._evl_gauge("evl_capacity_items_per_s", snap["capacity_items_per_s"])
        self._evl_gauge("evl_capacity_peak_items_per_s", snap["peak_items_per_s"])
        self._evl_gauge("evl_publish_items_per_s", snap["publish_items_per_s"])
        self._evl_gauge("evl_sync_duty", snap["duty"])
        self._evl_gauge("evl_root_match_age_s", snap["root_match_age_s"])
        self._evl_gauge("evl_header_age_s", snap["header_age_s"])
        self._evl_gauge("evl_item_latency_ms", snap["item_latency_s"] * 1000.0)
        self._evl_gauge("evl_page_throughput_mbps", snap["throughput_bps"] * 8 / 1e6)
        self._evl_gauge("evl_capacity_alarm", 1.0 if snap["alarm"] else 0.0)
        transition = snap["transition"]
        if transition in ("raise", "repeat"):
            if transition == "raise":
                self.conn.record("evl_capacity_alarms")
            # The named alarm fires on the transition only; a reminder
            # while it stays raised carries a distinct tag.
            logger.warning(
                ("EVL_DOWNLOAD_CAPACITY_ALARM" if transition == "raise"
                 else "EVL_DOWNLOAD_CAPACITY_STILL_LOW") + " reason=%s capacity=%.2f items/s "
                "publish=%.2f items/s ratio=%.2f duty=%.2f root_match_age=%.0fs "
                "item_latency=%.0fms relay=%s -- this box cannot keep up with "
                "the fleet's expert publications (re-measure its home: "
                "ops/fleet/measure_relay_homes.py)",
                snap["reason"], snap["capacity_items_per_s"],
                snap["publish_items_per_s"], min(ratio, 99.0), snap["duty"],
                snap["root_match_age_s"], snap["item_latency_s"] * 1000.0,
                (os.environ.get("MESH_EVL_DIAL_ADDRESS", "").strip()
                 or os.environ.get("MESH_EVL_RELAY", "").strip()
                 or str(getattr(self.conn, "endpoint", "") or "?")),
            )
        elif transition == "clear":
            logger.warning(
                "EVL_DOWNLOAD_CAPACITY_ALARM cleared capacity=%.2f publish=%.2f ratio=%.2f",
                snap["capacity_items_per_s"], snap["publish_items_per_s"], min(ratio, 99.0),
            )
        return snap

    @staticmethod
    def _evl_head_of(manifest) -> tuple[str, int, str] | None:
        try:
            return (
                str(manifest.key.wire_key),
                int(manifest.new_version),
                str(manifest.new_checksum),
            )
        except Exception:  # noqa: BLE001 - a stub manifest in a test
            return None

    def _evl_note_published(self, head) -> None:
        """Remember the highest (version, checksum) the relay ACKED for a
        key this composer publishes. The probe root substitutes it for the
        self-staged tail (see _evl_probe_view)."""
        if not head:
            return
        wire_key, version, checksum = head
        heads = getattr(self, "_evl_published_heads", None)
        if heads is None:
            heads = self._evl_published_heads = {}
        prev = heads.get(wire_key)
        if prev is None or int(version) >= int(prev[0]):
            heads[wire_key] = (int(version), str(checksum))

    def _evl_publish(
        self,
        *,
        payload: bytes,
        kind: str,
        idem: str,
        attempts: int | None = None,
        timeout_s: float | None = None,
        head=None,
    ):
        """Owner publish under MESH_EVL=1: ONE copy to the entry relay via
        PublishState (the relay logs it and replicates over the VPC). Returns
        None when the relay lacks the RPC so the caller falls back to the
        legacy fan-out (transition safety).

        ``attempts`` / ``timeout_s`` override the default 5 tries at
        ``deliver_timeout_s`` (120s). The restart drain passes 1 / 30 so a
        stalled relay cannot pin the training thread; its poll() replay is
        the retry.
        """
        stub = self._evl_stub()
        if not callable(getattr(stub, "PublishState", None)):
            # Review r1 #8: a legacy fan-out here would be ACK-discarded by
            # every EVL consumer -- silent state loss. MESH_EVL=1 is a
            # deploy contract (relays first); refuse loudly instead.
            self.conn.record("evl_publish_unsupported")
            raise BackboneError(
                "MESH_EVL=1 but the relay stub has no PublishState: deploy "
                "the EVL relay before enabling EVL on trainers"
            )
        self._check_launch_beacon()

        def frames():
            yield from self._deliver_frames(
                dest=_FANOUT_ALL_SLOT, payload=payload, kind=kind, idem=idem
            )

        timeout = self.deliver_timeout_s if timeout_s is None else float(timeout_s)
        # Outage policy (2026-09-20, epsilon n8/n5/n7): the fixed five
        # attempts burned out in seconds against a refused connection, and
        # a NACK the relay only produces while booting
        # ("evl_append_failed: ExpertVersionLog.append() before start()")
        # or shutting down ("Cannot operate on a closed database") was a
        # terminal BackboneRefused. Now: UNAVAILABLE / DEADLINE_EXCEEDED /
        # CANCELLED and transient NACKs retry with capped backoff for the
        # outage budget (MESH_BACKBONE_OUTAGE_BUDGET_S, default 600 s);
        # ``attempts`` stays an optional CAP (the restart drain passes 1 and
        # replays from its poll); RPC deadlines honor the remaining budget. A NACK
        # from a healthy relay (ownership_fenced, term_regression,
        # stale_generation, ...) is still BackboneRefused at once.
        # Exhaustion raises BackboneOutage (a BackboneError, same message
        # prefix as before) -- every caller treats that as retry exhaustion.
        retry = OutageRetry(
            "evl_publish",
            attempts=attempts,
            record=self.conn.record,
            stagger_s=0.05 * (int(self.conn.composer_id) % 8),
            stop=getattr(self, "_stop", None),
        )
        last_error = None
        stop = getattr(self, "_stop", None)
        busy_waits = 0
        busy_since = None
        while True:
            if retry.failures and retry.budget_exhausted():
                break
            try:
                ack = stub.PublishState(
                    frames(), timeout=min(timeout, max(0.001, retry.remaining))
                )
            except grpc.RpcError as exc:
                last_error = exc
                code = rpc_status_name(exc)
                if code == "UNIMPLEMENTED":
                    self.conn.record("evl_publish_unsupported")
                    raise BackboneError(
                        "MESH_EVL=1 but the relay answered UNIMPLEMENTED for "
                        "PublishState: deploy the EVL relay first"
                    ) from exc
                if not retry.retryable_rpc(exc):
                    # An answer from a live relay (FAILED_PRECONDITION
                    # stale generation, evl_disabled, INVALID_ARGUMENT...):
                    # waiting cannot change it.
                    self.conn.record("evl_publish_failures")
                    raise BackboneError(
                        f"PublishState failed: {code or '?'} "
                        f"{rpc_details(exc)[:160]}"
                    ) from exc
                if not retry.failed(code):
                    break
                retry.wait()
                continue
            self.conn.record_wire("tx", f"relora_{kind}", len(payload))
            if ack.accepted:
                retry.succeeded()
                self.conn.record("evl_published")
                self.conn.record("evl_published_bytes", float(len(payload)))
                self.conn.record("state_sent", 1.0)
                self.conn.record("state_sent_bytes", float(len(payload)))
                # Stored OR duplicate: either way the relay holds this head.
                self._evl_note_published(head)
                return {
                    "status": "duplicate" if ack.duplicate else "stored",
                    "destinations": int(ack.sequence),
                    "evl": True,
                }
            if str(ack.error or "").strip() == _EVL_INGEST_BUSY_NACK:
                # Healthy backpressure (the relay's applier lags; S1): a
                # live answer, never an outage. Own capped wait, NOT charged
                # to the outage budget or the process outage clock; only a
                # generous ceiling for the pathological case. A capped call
                # (the restart drain) replays from its poll instead.
                self.conn.record("evl_publish_ingest_busy")
                last_error = f"relay applier busy: {ack.error}"
                if attempts is not None:
                    break
                now = time.monotonic()
                busy_since = now if busy_since is None else busy_since
                if now - busy_since >= _env_seconds("MESH_EVL_INGEST_BUSY_MAX_S", 3600.0):
                    self.conn.record("evl_publish_ingest_busy_ceiling")
                    break
                if stop is not None and stop.is_set():
                    break
                retry.clock.note_success()
                delay = min(
                    _env_seconds("MESH_EVL_INGEST_BUSY_CAP_S", 10.0),
                    _env_seconds("MESH_EVL_INGEST_BUSY_BASE_S", 0.5) * (2.0 ** min(busy_waits, 10)),
                )
                busy_waits += 1
                if stop is not None:
                    stop.wait(delay)
                else:
                    time.sleep(delay)
                # The wait is not outage time: the call's own budget resumes.
                retry.started += time.monotonic() - now
                continue
            if classify_relay_nack(ack.error) == "transient":
                self.conn.record("evl_publish_transient_nacks")
                last_error = f"relay refused transiently: {ack.error}"
                if not retry.failed(last_error):
                    break
                retry.wait()
                continue
            self.conn.record("evl_publish_nacks")
            raise BackboneRefused(f"relay refused state publication: {ack.error}")
        self.conn.record("evl_publish_failures")
        raise BackboneOutage(
            f"PublishState failed after retries: {last_error!r} "
            f"(outage budget {retry.budget_s:.0f}s, {retry.failures} attempts, "
            f"exhausted={retry.exhausted_by})"
        )

    def _evl_sync_loop(self) -> None:
        if not self._evl_stub_has("SyncExperts"):
            self.conn.record("evl_sync_unsupported")
            logger.warning(
                "MESH_EVL=1 but the relay stub has no SyncExperts; the legacy "
                "state lane is being IGNORED -- deploy the relay first"
            )
        base_s = float(os.environ.get("MESH_EVL_SYNC_S", "5") or 5.0)
        while not self._stop.is_set():
            if STALE_GENERATION_EVENT.is_set():
                # Terminally stale generation (r7 #5): nothing to sync for.
                self.conn.record("evl_sync_stale_generation_exit")
                return
            wait = base_s
            if getattr(self, "evl_pull_disabled", False):
                # A dedicated expert owner holds only the experts it writes:
                # it publishes versions and pulls none.
                self._stop.wait(base_s)
                continue
            try:
                got, truncated = self._evl_sync_once()
                if got or truncated:
                    wait = min(base_s, 1.0)
            except grpc.RpcError as exc:
                self.conn.record("evl_sync_failures")
                logger.debug("EVL sync retry: %s", exc)
                wait = min(base_s, 2.0)
            except Exception:  # noqa: BLE001
                self.conn.record("evl_sync_errors")
                logger.exception("EVL sync iteration failed")
            try:
                self._evl_capacity_tick()
            except Exception:  # noqa: BLE001 - telemetry never stops the sync loop
                self.conn.record("evl_capacity_tick_errors")
                logger.exception("EVL capacity telemetry failed")
            self._stop.wait(max(0.2, wait))

    def _evl_read_stream(self, stream) -> tuple[object, list, object]:
        """Consume ONE server-streamed SyncExperts reply completely
        (relay contract: header message first, then one message per
        ServeItem, then a done trailer; a root match ends at the header
        with done=true). Returns (header, items, trailer). Everything is
        parsed before anything is trusted."""
        header = None
        trailer = None
        items: list = []
        for msg in stream:
            if header is None:
                if not getattr(msg, "header", False):
                    raise BackboneError("SyncExperts stream did not start with a header")
                header = msg
                if getattr(msg, "done", False):
                    trailer = msg
                    break
                continue
            for it in list(getattr(msg, "items", []) or []):
                if self._evl_take_special_item(it):
                    continue
                items.append(it)
            if getattr(msg, "done", False):
                trailer = msg
                break
        if header is None:
            raise BackboneError("SyncExperts stream was empty")
        if trailer is None:
            raise BackboneError("SyncExperts stream ended without a done trailer")
        return header, items, trailer

    def set_routed_experts(self, wire_keys) -> None:
        """Update the set of recently-routed expert wire keys for demand-driven EVL pulls."""
        self._evl_routed_keys = frozenset(str(k) for k in wire_keys) if wire_keys else frozenset()

    def _evl_download_budget(self):
        from mesh.runtime.expert_sync_scale import (
            ExpertDownloadBudget,
            configured_download_bytes_per_hour,
        )

        budget = getattr(self, "_evl_budget_obj", None)
        want_cap = configured_download_bytes_per_hour(getattr(self, "_expert_policy", None))
        if budget is None or budget.max_bytes_per_hour != want_cap:
            budget = ExpertDownloadBudget(max_bytes_per_hour=want_cap)
            self._evl_budget_obj = budget
        return budget

    def _evl_sync_once(self) -> tuple[int, bool]:
        """One SyncExperts round: root-only probe, then the have-vector.
        Returns (items installed, truncated)."""
        controller = self._controller
        receiver = getattr(controller, "state_receiver", None)
        if controller is None or receiver is None:
            return 0, False
        if not self._evl_stub_has("SyncExperts"):
            return 0, False
        sync_started = time.monotonic()
        local_root, root, have, revision = self._evl_probe_view(receiver)
        # F-B2: page size and stream deadline follow the measured link
        # (MESH_EVL_SYNC_MAX_BYTES, default 192 MiB -- headroom under the
        # 256 MiB gRPC receive ceiling, Review r4 #4 -- is the ceiling;
        # MESH_EVL_SYNC_TIMEOUT_S the deadline floor).
        max_bytes, timeout = self._evl_page_request()
        dl_budget = self._evl_download_budget()
        if dl_budget.enabled:
            max_bytes = dl_budget.cap_page_bytes(max_bytes)
            if max_bytes <= 0:
                self.conn.record("evl_download_budget_throttled")
                return 0, False
        stub = self._evl_stub()
        monitor = self._evl_monitor()

        _ws_md = self._evl_writer_stmt_metadata()

        def _call(request, *, metadata=None):
            if _ws_md:
                metadata = list(metadata or ()) + list(_ws_md)
            try:
                if metadata:
                    try:
                        stream = stub.SyncExperts(request, timeout=timeout, metadata=metadata)
                    except TypeError:
                        stream = stub.SyncExperts(request, timeout=timeout)
                else:
                    stream = stub.SyncExperts(request, timeout=timeout)
                return self._evl_read_stream(stream)
            except grpc.RpcError as exc:
                code = None
                detail = ""
                try:
                    code = exc.code()
                    detail = str(exc.details() or "")
                except Exception:  # noqa: BLE001
                    pass
                if code == grpc.StatusCode.DEADLINE_EXCEEDED:
                    # The page did not arrive inside its deadline: ask for
                    # half as much next time instead of repeating it.
                    monitor.note_deadline()
                    self.conn.record("evl_page_deadline_exceeded")
                if code == grpc.StatusCode.UNIMPLEMENTED or (
                    code == grpc.StatusCode.UNAVAILABLE
                    and detail.startswith("evl_")
                ):
                    # Old relay, or a relay with MESH_BACKBONE_EVL off:
                    # keep installing legacy rows (gating stays off).
                    if getattr(self, "_evl_confirmed", False):
                        logger.error("relay stopped serving EVL (%s); EVL gating OFF", detail or code)
                    self._evl_confirmed = False
                    self.conn.record(
                        "evl_sync_unimplemented" if code == grpc.StatusCode.UNIMPLEMENTED
                        else "evl_sync_unavailable"
                    )
                    return None
                raise

        # Call 1: root-only probe (have empty, want_all false).
        probe = _call(pb.SyncExpertsRequest(
            run_id=self.conn.run_id,
            composer_id=int(self.conn.composer_id),
            root=root,
            want_all=False,
            max_bytes=max_bytes,
            accept_jump_patches=True,
        ))
        if probe is None:
            return 0, False
        header, _probe_items, _trailer = probe
        del _probe_items   # never used (r6 #3)
        if not getattr(self, "_evl_confirmed", False):
            # A fully parsed reply proves the relay serves this lane.
            self._evl_confirmed = True
            self.conn.record("evl_confirmed")
            self._evl_mark_confirmed_for_node_mates()
        self.conn.record("evl_syncs")
        self._evl_last_relay_root = str(getattr(header, "relay_root", ""))
        try:
            monitor.note_header(int(getattr(header, "relay_lsn", 0) or 0))
        except (TypeError, ValueError):
            pass
        if getattr(header, "root_match", False):
            monitor.note_root_match()
            self._evl_caught_up_at = sync_started   # held everything the relay had (evl_lag_s)
            self.conn.record("evl_root_matches")
            # Chain head == relay latest for every key: any repair debt is
            # stale (Review r1 #9b) -- clear it, CAS'd on the receiver
            # revision the request carried (r2 #3 / r3 #3).
            clear = getattr(receiver, "clear_repair_debt", None)
            if clear is not None and root == local_root:
                try:
                    cleared = int(clear(local_root, revision) or 0)
                except TypeError:
                    cleared = int(clear(local_root) or 0)
                if cleared:
                    self.conn.record("evl_debt_cleared_on_root_match", float(cleared))
            return 0, False
        # Call 2: the full have-vector with want_all=true so keys this bank
        # never listed (fresh joiner, promotion) are served as absolutes;
        # keys equal to the relay's tail are omitted by the relay.
        # r38 (Review #1): a key in repair debt refuses every owner patch --
        # a logged chain would install nothing -- so the PLAN request
        # reports no usable base for it (version -1: the relay serves the
        # absolute, which re-roots it). The root probe above still uses
        # the real tail, so a debt key at the relay's tail is cleared by a
        # root match for free, as before.
        receiver_lock = getattr(receiver, "_lock", None)
        debt_keys = getattr(receiver, "_repair_required", None)
        debt_wire: set = set()
        if debt_keys:
            try:
                if receiver_lock is not None:
                    with receiver_lock:
                        debt_wire = {k.wire_key for k in debt_keys}
                else:
                    debt_wire = {k.wire_key for k in debt_keys}
            except Exception:  # noqa: BLE001
                debt_wire = set()
        if debt_wire:
            have = [
                (k, -1, "") if k in debt_wire else (k, v, c)
                for k, v, c in have
            ]
            self.conn.record("evl_debt_keys_no_base", float(sum(1 for k, _v, _c in have if k in debt_wire)))
        plan_started = time.monotonic()
        from mesh.runtime.expert_sync_scale import (
            configured_max_staleness_seconds,
            configured_max_staleness_versions,
            encode_sync_metadata,
            routed_sync_enabled,
        )

        _pol = getattr(self, "_expert_policy", None)
        max_staleness = configured_max_staleness_versions(_pol)
        max_staleness_s = configured_max_staleness_seconds(_pol)
        routed_on = routed_sync_enabled(_pol)
        routed_keys = getattr(self, "_evl_routed_keys", None) or frozenset()
        req_want_all = True
        req_have = have
        sync_md = (
            encode_sync_metadata(
                max_staleness_versions=max_staleness,
                max_staleness_seconds=max_staleness_s,
                priority_keys=routed_keys if routed_keys else None,
            )
            if (max_staleness > 0 or max_staleness_s > 0.0 or (routed_on and routed_keys))
            else None
        )
        full = _call(pb.SyncExpertsRequest(
            run_id=self.conn.run_id,
            composer_id=int(self.conn.composer_id),
            root=local_root,
            want_all=req_want_all,
            max_bytes=max_bytes,
            accept_jump_patches=True,
            have=[
                pb.StateHave(wire_key=k, version=int(v), checksum=str(c))
                for k, v, c in req_have
            ],
        ), metadata=sync_md)
        if full is None:
            return 0, False
        _header2, items, trailer = full
        self.conn.record("evl_plan_stream_ms", (time.monotonic() - plan_started) * 1000.0)
        self.conn.record("evl_pages")
        self.conn.record("evl_syncs")
        page_stats: dict = {}
        addressed, have_versions = self._evl_admit_page(
            items, have, max_bytes, ceiling=self._evl_page_ceiling(), stats=page_stats
        )
        installed = self._evl_install_page(addressed, have_versions, stats=page_stats)
        # Bytes actually RECEIVED (failed fetches excluded, Review r2 P2):
        # the link estimate must not grow the next page during an outage.
        page_bytes = int(page_stats.get("rx_bytes", 0))
        if page_bytes > 0:
            dl_budget.record_downloaded(page_bytes)
        truncated = bool(getattr(trailer, "truncated", False))
        monitor.note_page(
            items=int(installed or 0), nbytes=page_bytes,
            busy_s=time.monotonic() - plan_started,
            saturated=truncated or page_bytes * 2 >= max_bytes,
        )
        complete = not truncated and not page_stats.get("deferred") and not page_stats.get("failed")
        # An EMPTY untruncated plan is complete too: the relay contract
        # (expert_log.plan) marks any page that leaves a differing key
        # unserved -- unencodable absolute, page bounds -- truncated, and a
        # key the consumer is AHEAD on misses nothing of this relay
        # (Review r17 P2: requiring a root match here left an ahead-only
        # consumer's lag growing forever).
        if complete:
            # The whole plan (everything the relay had at the call-2 header, which
            # came after ``plan_started``) resolved: installed or a benign held outcome.
            # Anything refused, unfetched, deferred or omitted leaves the clock.
            self._evl_caught_up_at = plan_started
            # Same proof for the capacity monitor (Review r16 P2): a fully
            # resolved page is caught up even when publications keep the
            # root probe from matching exactly.
            monitor.note_root_match()
        return installed, truncated

    def evl_lag_s(self) -> float | None:
        """Seconds since this process's EVL lane last PROVABLY held every expert
        version the relay had (a root match, or a complete untruncated page with no
        deferred or failed item) -- the adopter-readiness EVL lag
        (mesh/runtime/promotion_trigger ``sync_sources['evl_lag_s']``, gated at
        ``owner_loss.adopter_max_evl_lag_s``). Before the first catch-up it counts
        from the lane's start. None when this process runs no EVL sync (EVL off,
        or a node-mate fed through the leader's shm hand-off): unknown, never 0."""
        if getattr(self, "_evl_syncer", None) is None:
            return None
        ref = getattr(self, "_evl_caught_up_at", None)
        if ref is None:
            ref = getattr(self, "_evl_lane_started_at", None)
            if ref is None:
                return None
        return max(0.0, time.monotonic() - float(ref))

    def enable_dynamic_publication(self, publication: "PublicationReader", *, binding):
        """L3 calls before attach_controller starts any receive workers."""
        from mesh.wire.status import DynError, DynStatus
        from mesh.runtime.backbone.dyn_handlers.publication import PublicationReader
        from mesh.control.schema import binding_of
        if (not isinstance(publication, PublicationReader)
                or binding_of(publication.binding) != binding_of(binding)
                or binding['run_id'] != self.conn.run_id):
            raise DynError(DynStatus.REFUSED_BINDING)
        self._dyn_publication = publication
        self._dyn_publication_enabled = True

    def committed_coverage(self, publication: "PublicationReader", block, *, expected_holder):
        """L3 read seam; publication is a trusted committed-coverage reader.

        The relay implementation is PublicationService. A trainer transport
        must supply its verified ControlHead snapshot reader at this seam;
        an unsigned relay response or physical_owner is never a substitute.
        """
        return publication.coverage(block, expected_holder=expected_holder)

    def install_committed_publication(self, publication: "PublicationReader", frame, *, signer_pubkey,
                                      expected_holder, install):
        """L3 calls before mutating CPU state; validation owns the callback."""
        return publication.install(frame, signer_pubkey=signer_pubkey,
                                   expected_holder=expected_holder, install=install)

    def _evl_probe_view(self, receiver):
        """Return the real have-vector and a root-only owner optimization.

        Only currently owned keys may substitute an ACKed publication for
        an in-flight fold. Plans always use the real receiver base; a
        substituted match cannot prove repair debt stale.
        """
        if hasattr(receiver, "sync_view"):
            root, have, revision = receiver.sync_view()
        elif hasattr(receiver, "root_and_snapshot"):
            root, have = receiver.root_and_snapshot()
            revision = None
        else:
            root, have, revision = "", [], None
        if getattr(self, '_dyn_publication_enabled', False) or os.environ.get('MESH_DYN_ENABLE') == '1':
            # AT-22: even an optimization must not infer holders by hash.
            return root, root, have, revision
        heads = getattr(self, "_evl_published_heads", None)
        if not heads or not have:
            return root, root, have, revision
        substituted = 0
        probe_have = []
        for wire_key, version, checksum in have:
            acked = heads.get(str(wire_key))
            match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wire_key))
            owned = match is not None and publishing_owner(
                int(match.group(2)),
                max(1, int(self.world_size)),
                layer_index=int(match.group(1)),
            ) == int(self.conn.composer_id)
            if not owned:
                heads.pop(str(wire_key), None)
            if owned and acked is not None and int(version) > int(acked[0]):
                probe_have.append((str(wire_key), int(acked[0]), str(acked[1])))
                substituted += 1
            else:
                probe_have.append((str(wire_key), int(version), str(checksum)))
        if not substituted:
            return root, root, have, revision
        from mesh.runtime.async_expert_state import active_state_root

        self.conn.record("evl_probe_own_keys_substituted", float(substituted))
        return root, active_state_root(probe_have), have, revision

    def _evl_item_known_refused(self, item, signatures: dict) -> bool:
        """True when this exact item (key, cid) was refused / already held
        with intake open and the key's chain signature has not changed
        since: fetching it again is guaranteed to end the same way."""
        memo = getattr(self, "_evl_skip_items", None)
        if not memo:
            return False
        wire_key = str(getattr(item, "wire_key", "") or "")
        entry = memo.get(wire_key)
        if entry is None:
            return False
        cid, signature = entry
        if cid != str(getattr(item, "cid", "") or ""):
            memo.pop(wire_key, None)
            return False
        now = signatures.get(wire_key)
        if now is None or now != signature:
            memo.pop(wire_key, None)
            return False
        return True

    def _evl_admit_page(self, items, have, max_bytes: int, *, ceiling: int | None = None,
                        stats: dict | None = None):
        """Admit the complete, trailer-validated page before fetching. The
        install phase has one writer, with ordering required per expert;
        an unrelated slow HTTP object must not hold the whole page.
        Returns (addressed items, have_versions)."""
        have_versions = {k: int(v) for k, v, _c in have}
        addressed = []
        page_cap = max_bytes if max_bytes > 0 else (192 << 20)
        budget = page_cap
        # ``max_bytes`` is the ADAPTIVE page request; ``ceiling`` the
        # operator's MESH_EVL_SYNC_MAX_BYTES. An item is oversize only
        # against the ceiling, and the first admissible item of a page is
        # always taken even when it alone exceeds the adaptive request --
        # otherwise a shrunken page could refuse the same valid blob on
        # every sync and stall hydration (Review r1 P1).
        hard_cap = max(page_cap, int(ceiling)) if ceiling else page_cap
        max_items = max(1, int(os.environ.get("MESH_EVL_SYNC_MAX_ITEMS", "4096") or 4096))
        if len(items) > max_items:
            self.conn.record("evl_items_deferred", float(len(items) - max_items))
            if stats is not None:
                stats["deferred"] = stats.get("deferred", 0) + len(items) - max_items
            items = items[:max_items]
        signatures: dict = {}
        if items and getattr(self, "_evl_skip_items", None):
            receiver = getattr(self._controller, "state_receiver", None)
            sig = getattr(receiver, "chain_signatures", None)
            if sig is not None:
                try:
                    signatures = sig(
                        [str(getattr(it, "wire_key", "") or "") for it in items]
                    )
                except Exception:  # noqa: BLE001
                    signatures = {}
        omitted: dict = {}

        def omit(item, counter):
            # r38 (Review #3/#7): a link left out of the page -- unaddressed,
            # memoised refusal, malformed, oversize, over budget -- makes
            # every later link of its key that chains from it (base == its
            # new version, transitively) uninstallable; drop those too. An
            # item that does not depend on it (a keyframe, a consolidation
            # from the receiver's real base) is judged on its own.
            self.conn.record(counter)
            if stats is not None:
                # evl_lag_s: the relay serves only keys whose have differs from its
                # tail, so a served item the page leaves out (unaddressed, malformed,
                # oversize, a memoised REFUSAL) keeps its key behind the relay -- except
                # a memoised item whose outcome this receiver already HOLDS (benign)
                wire = str(getattr(item, "wire_key", "") or "")
                held = (counter == "evl_items_skipped_known"
                        and bool((getattr(self, "_evl_skip_benign", None) or {}).get(wire)))
                if counter == "evl_items_deferred":
                    stats["deferred"] = stats.get("deferred", 0) + 1
                elif not held:
                    stats["failed"] = stats.get("failed", 0) + 1
            omitted.setdefault(str(getattr(item, "wire_key", "") or ""), set()).add(
                int(getattr(item, "new_version", -2))
            )

        for item in items:
            _wk = str(getattr(item, "wire_key", "") or "")
            _dead = omitted.get(_wk)
            if _dead and int(getattr(item, "base_version", -1)) in _dead:
                _dead.add(int(getattr(item, "new_version", -2)))
                self.conn.record("evl_chain_tail_skipped")
                if stats is not None:
                    stats["failed"] = stats.get("failed", 0) + 1
                continue
            if not str(getattr(item, "cid", "") or ""):
                # Review r1 #11: every item is content-addressed; an
                # unaddressed payload is refused, never installed.
                omit(item, "evl_items_unaddressed")
                continue
            if signatures and self._evl_item_known_refused(item, signatures):
                # Refused (or already held) last time with intake open and
                # nothing about the key changed: the relay re-serves it
                # every sync; we do not re-fetch it.
                omit(item, "evl_items_skipped_known")
                continue
            size = int(getattr(item, "nbytes", 0) or 0)
            inline = bool(getattr(item, "inline", False))
            carried = len(item.payload or b"")
            if carried:
                # Bytes already received on this page are paced as such
                # (r6 #3), whatever the item claims.
                self._evl_pace(carried)
            if inline and not carried:
                omit(item, "evl_items_malformed")
                continue
            if not inline and carried:
                # A non-inline item must not carry a payload: refuse it.
                omit(item, "evl_items_malformed")
                budget -= carried
                continue
            if inline:
                size = carried
            if size <= 0 or size > hard_cap:
                # Review r5 #3: page limits are enforced here, not advisory.
                omit(item, "evl_items_oversize")
                continue
            if size > budget and (addressed or not ceiling):
                # Aggregate cap (r7 #3: checked BEFORE debiting, charged
                # once): the rest of the page waits for the next sync (the
                # relay re-serves it); nothing is silently lost.
                omit(item, "evl_items_deferred")
                continue
            budget -= size
            addressed.append(item)
        return addressed, have_versions

    def _evl_install_page(self, addressed, have_versions, *, handoff_tag="",
                          stats: dict | None = None) -> int:
        """Install verified objects as they arrive, preserving per-key order.

        The relay emits one item per expert, but preserve ordering even for
        duplicate keys instead of trusting that property of remote input.
        All receiver mutations happen on this caller thread. A failed fetch
        releases its position without inventing an ACK: normal receiver
        version/checksum fences decide whether a later item can install.
        Payload memory remains bounded by the page's admitted byte budget.
        """
        if getattr(self, '_dyn_publication_enabled', False) or os.environ.get('MESH_DYN_ENABLE') == '1':
            return 0  # L3 must use install_committed_publication.
        from collections import defaultdict, deque
        from concurrent.futures import ThreadPoolExecutor, as_completed

        started = time.monotonic()
        installed = 0
        attempts = 0
        waiting = defaultdict(deque)
        completed = {}
        remote = []
        for i, item in enumerate(addressed):
            waiting[str(item.wire_key)].append(i)
            if getattr(item, "inline", False) and item.payload:
                completed[i] = bytes(item.payload)  # paced during admission
                if stats is not None:
                    stats["rx_bytes"] = stats.get("rx_bytes", 0) + len(completed[i])
            else:
                remote.append(i)

        def cut(key, pending, failed):
            # r38 (Review #3): a link that did not resolve -- failed fetch,
            # cid mismatch, decode/install exception, refusal -- leaves the
            # receiver's tail behind it, so every later link of this key
            # that CHAINS FROM it (base == its new version, transitively)
            # would be offered as a base mismatch and invalidate a healthy
            # tail into repair debt. Drop those dependents; an item that
            # does not depend on it (a keyframe, a consolidation from the
            # receiver's real base) keeps its place in the page.
            dead = {int(getattr(failed, "new_version", -2))}
            keep = deque()
            skipped = 0
            while pending:
                i = pending.popleft()
                cand = addressed[i]
                if int(getattr(cand, "base_version", -1)) in dead:
                    dead.add(int(getattr(cand, "new_version", -2)))
                    completed.pop(i, None)
                    skipped += 1
                else:
                    keep.append(i)
            pending.extend(keep)
            if skipped:
                self.conn.record("evl_chain_tail_skipped", float(skipped))

        def failed():
            # evl_lag_s: an unresolved link means the page did not bring this rank current
            if stats is not None:
                stats["failed"] = stats.get("failed", 0) + 1

        def drain(key):
            nonlocal installed, attempts
            pending = waiting[key]
            while pending and pending[0] in completed and not self._stop.is_set():
                i = pending.popleft()
                payload = completed.pop(i)
                item = addressed[i]
                if payload is None:  # failed fetch; next sync requests it again
                    failed()
                    cut(key, pending, item)
                    continue
                try:
                    if not self._evl_cid_ok(str(item.cid), payload):
                        self.conn.record("evl_cid_mismatches")
                        failed()
                        cut(key, pending, item)
                        continue
                    if handoff_tag:
                        accepted = self._evl_install(payload, item, have_versions, handoff_tag=handoff_tag)
                    else:
                        accepted = self._evl_install(payload, item, have_versions)
                    attempts += 1
                    if attempts == 1:
                        self.conn.record("evl_page_first_delivery_attempt_ms",
                                         (time.monotonic() - started) * 1000.0)
                        self.conn.record("evl_pages_with_delivery_attempt")
                    if accepted:
                        # Only a real install counts as progress: a page of
                        # refused/duplicate items must not keep the sync
                        # loop on its 1 s "more is coming" cadence.
                        installed += 1
                    elif not getattr(self, "_evl_last_install_benign", False):
                        failed()   # a refused link leaves this key behind the relay (evl_lag_s)
                        cut(key, pending, item)
                except Exception:  # counted and re-requested, not acknowledged
                    self.conn.record("evl_item_failures")
                    failed()
                    cut(key, pending, item)
                    logger.exception("EVL item %s failed", getattr(item, "wire_key", "?"))

        for key in waiting:
            drain(key)
        if remote and not self._stop.is_set():
            workers = self._evl_fetch_workers(len(remote))
            with _mesh_threads.ThreadPoolExecutor(max_workers=max(1, min(workers, len(remote))),
                                    thread_name_prefix="backbone-evl-fetch") as pool:
                futures = {pool.submit(self._evl_fetch_blob, addressed[i]): i for i in remote}
                for future in as_completed(futures):
                    if self._stop.is_set():
                        for pending in futures:
                            pending.cancel()
                        break
                    i = futures[future]
                    try:
                        completed[i] = future.result()
                        if stats is not None and completed[i] is not None:
                            stats["rx_bytes"] = stats.get("rx_bytes", 0) + len(completed[i])
                    except Exception as exc:  # fetch path counts; retry next sync
                        completed[i] = None
                        logger.debug("EVL blob fetch failed for %s: %s",
                                     getattr(addressed[i], "wire_key", "?"), exc)
                    drain(str(addressed[i].wire_key))
        self.conn.record("evl_page_fetch_install_ms", (time.monotonic() - started) * 1000.0)
        return installed

    # ---- node-mate gap sync (baseskew, 2026-09-20) --------------------------
    def _evl_node_path(self, name):
        # _shm_dir is already scoped by run and generation in production.
        return self._shm_dir / f"evl-{self.conn.membership_epoch}-{name}"

    def _evl_node_read(self, path):
        try:
            data = json.loads(path.read_text())
            if (data.get("run"), data.get("epoch")) == (
                self.conn.run_id, self.conn.membership_epoch
            ):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def _evl_node_write(self, path, data):
        data.update(run=self.conn.run_id, epoch=self.conn.membership_epoch)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, sort_keys=True))
        tmp.replace(path)

    def _shm_publish_head(self, manifest):
        """Persistent leader heads survive artifact pruning and restart floors.

        Separate flock + atomic replace serialize the leader's decode and
        EVL writers. The manifest is generation-scoped and never age-pruned.
        """
        if not getattr(self, "_is_node_leader", False) or self._shm_dir is None:
            return
        import fcntl

        path = self._evl_node_path("heads.json")
        with self._evl_node_path("heads.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self._evl_node_read(path)
            heads = data.setdefault("heads", {})
            key, version = manifest.key.wire_key, int(manifest.new_version)
            if version > int(heads.get(key, -1)):
                heads[key] = version
                self._evl_node_write(path, data)

    def _shm_note_head(self, manifest) -> None:
        try:
            wire_key = str(manifest.key.wire_key)
            version = int(manifest.new_version)
        except Exception:  # noqa: BLE001
            return
        heads = getattr(self, "_shm_head", None)
        if heads is None:
            heads = self._shm_head = {}
        with _seen_lock_of(self):
            if version > int(heads.get(wire_key, -1)):
                heads[wire_key] = version

    def _evl_mate_confirmations(self) -> dict:
        """Per-rank consecutive-gap counts; request pacing lives in shm."""
        seen = getattr(self, "_evl_mate_gap_seen", None)
        if seen is None:
            seen = self._evl_mate_gap_seen = {}
        return seen

    def _evl_mate_gap_keys(self, receiver, now: float, blocked=()) -> list[str]:
        """Confirm and bound debt, forced resyncs and persistent leader gaps.

        Shared worker cooldowns are applied before the page limit so a
        failing prefix cannot starve the remaining keys.
        """
        sig = getattr(receiver, "chain_signatures", None)
        debt = getattr(receiver, "debt_wire_keys", None)
        if sig is None or debt is None:
            return []
        with _seen_lock_of(self):
            heads = dict(getattr(self, "_shm_head", {}) or {})
        if getattr(self, "_shm_dir", None) is not None:
            published = self._evl_node_read(self._evl_node_path("heads.json"))
            for key, version in published.get("heads", {}).items():
                heads[key] = max(int(version), int(heads.get(key, -1)))
        candidates = set(heads)
        try:
            candidates.update(debt())
            candidates.update(receiver.reroot_wire_keys())
        except Exception:  # noqa: BLE001
            return []
        if not candidates:
            self._evl_mate_confirmations().clear()
            return []
        try:
            signatures = sig(sorted(candidates))
        except Exception:  # noqa: BLE001
            return []
        confirm = max(1, int(os.environ.get("MESH_EVL_MATE_GAP_CONFIRM", "2") or 2))
        max_keys = max(1, int(os.environ.get("MESH_EVL_MATE_GAP_MAX_KEYS", "256") or 256))
        seen = self._evl_mate_confirmations()
        gapped: list[tuple[int, str]] = []
        for wire_key, signature in signatures.items():
            tail, _checksum, in_debt, reroot, _revision = signature
            head = int(heads.get(wire_key, -1))
            lag = head - int(tail)
            if not reroot and not in_debt and lag <= 0:
                seen.pop(wire_key, None)
                continue
            count = seen.get(wire_key, 0) + 1
            seen[wire_key] = count
            if count < confirm or wire_key in blocked:
                continue
            gapped.append((max(lag, 1 if in_debt else 0), wire_key))
        for wire_key in list(seen):
            if wire_key not in signatures:
                seen.pop(wire_key, None)
        gapped.sort(key=lambda entry: (-entry[0], entry[1]))
        chosen = [wire_key for _lag, wire_key in gapped[:max_keys]]
        if len(gapped) > max_keys:
            self.conn.record("evl_mate_gap_deferred", float(len(gapped) - max_keys))
        return chosen

    def _evl_mate_sync_once(self) -> int:
        """Elect one shm-backed recovery worker; consume shared results first.

        All recovery asks for absolutes: one downloaded copy serves ranks
        with different bases, repair debt or pending resyncs. A kernel flock
        owns the entire request/fetch/install pass and releases on process
        death. Shared per-key backoff and node pacing survive worker changes.
        """
        if getattr(self, '_dyn_publication_enabled', False) or os.environ.get('MESH_DYN_ENABLE') == '1':
            return 0  # node-mate transport is not publication authority.
        import fcntl

        receiver = getattr(self._controller, "state_receiver", None)
        if (receiver is None or self._shm_dir is None or not self._evl_active()
                or not self._evl_stub_has("SyncExperts") or self._intake_closed()):
            return 0
        with self._evl_node_path("recovery.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0
            # Another worker may have finished since our decode thread last
            # scanned. Install its shared absolute before deciding to fetch.
            self._shm_scan()
            now = time.monotonic()
            path = self._evl_node_path("recovery.json")
            state = self._evl_node_read(path)
            deadlines = {k: t for k, t in state.get("deadlines", {}).items() if t > now}
            state["deadlines"] = deadlines
            keys = self._evl_mate_gap_keys(receiver, now, blocked=deadlines)
            if not keys or now < float(state.get("next_at", 0)):
                return 0
            # -1 preserves forced reroot and bypasses logged owner patches
            # for debt. Disabling jumps guarantees an absolute even at v0.
            have = [(k, -1, "") for k in keys]
            cooldown = float(os.environ.get("MESH_EVL_MATE_GAP_COOLDOWN_S", "30") or 30)
            interval = max(0.2, float(os.environ.get("MESH_EVL_MATE_GAP_S", "5") or 5))
            deadlines.update({k: now + cooldown for k in keys})
            state["next_at"] = now + interval
            # Reserve before dialing, including if this worker crashes.
            self._evl_node_write(path, state)
            return self._evl_mate_fetch(have, path, state, interval)

    def _evl_mate_fetch(self, have, path, state, interval) -> int:
        self.conn.record("evl_mate_gap_syncs")
        self.conn.record("evl_mate_gap_keys", float(len(have)))
        max_bytes, timeout = self._evl_page_request()
        monitor = self._evl_monitor()
        nbytes = 0
        try:
            started = time.monotonic()
            try:
                _ws_md = self._evl_writer_stmt_metadata()
                _header, items, trailer = self._evl_read_stream(self._evl_stub().SyncExperts(
                    pb.SyncExpertsRequest(
                        run_id=self.conn.run_id,
                        composer_id=int(self.conn.composer_id),
                        root="", want_all=False, max_bytes=max_bytes,
                        accept_jump_patches=False,
                        have=[pb.StateHave(wire_key=k, version=v, checksum=c) for k, v, c in have],
                    ), timeout=timeout, **({"metadata": _ws_md} if _ws_md else {}),
                ))
            except grpc.RpcError as exc:
                # Same adaptation as the main sync (Review r9 P2): a page
                # lost to its deadline halves the next request.
                code = None
                try:
                    code = exc.code()
                except Exception:  # noqa: BLE001
                    pass
                if code == grpc.StatusCode.DEADLINE_EXCEEDED:
                    monitor.note_deadline()
                    self.conn.record("evl_page_deadline_exceeded")
                raise
            nbytes = sum(max(int(getattr(it, "nbytes", 0)), len(it.payload or b"")) for it in items)
            addressed, have_versions = self._evl_admit_page(
                items, have, max_bytes, ceiling=self._evl_page_ceiling()
            )
            page_stats: dict = {}
            installed = self._evl_install_page(
                addressed, have_versions, handoff_tag=f"recovery-{secrets.token_hex(8)}",
                stats=page_stats,
            )
            rx = int(page_stats.get("rx_bytes", 0))
            monitor.note_page(
                items=int(installed or 0), nbytes=rx, busy_s=time.monotonic() - started,
                saturated=bool(getattr(trailer, "truncated", False)) or rx * 2 >= max_bytes,
            )
            if installed:
                self.conn.record("evl_mate_gap_installed", float(installed))
            if getattr(trailer, "truncated", False):
                self.conn.record("evl_mate_gap_truncated")
                served = {str(it.wire_key) for it in items}
                # Pagination is not a failed attempt. Unserved keys remain
                # eligible on the next paced page, on ANY sibling worker.
                for key, _version, _checksum in have:
                    if key not in served:
                        state["deadlines"].pop(key, None)
            return installed
        finally:
            now = time.monotonic()
            cooldown = float(os.environ.get("MESH_EVL_MATE_GAP_COOLDOWN_S", "30") or 30)
            for key, _version, _checksum in have:
                if key in state["deadlines"]:
                    state["deadlines"][key] = now + cooldown
            mbps = float(os.environ.get("MESH_EVL_MAX_MBPS", "0") or 0)
            # Reserve a node-wide byte interval even when the next pass is
            # won by a different rank; advancing tails cannot bypass it.
            state["next_at"] = now + max(interval, nbytes * 8 / (mbps * 1e6) if mbps > 0 else 0)
            self._evl_node_write(path, state)

    def _evl_mate_loop(self) -> None:
        base_s = float(os.environ.get("MESH_EVL_MATE_GAP_S", "5") or 5.0)
        while not self._stop.is_set():
            if STALE_GENERATION_EVENT.is_set():
                self.conn.record("evl_mate_stale_generation_exit")
                return
            wait = base_s
            try:
                got = self._evl_mate_sync_once()
                if got:
                    wait = min(base_s, 1.0)
            except grpc.RpcError as exc:
                self.conn.record("evl_mate_sync_failures")
                logger.debug("EVL mate sync retry: %s", exc)
            except Exception:  # noqa: BLE001
                self.conn.record("evl_mate_sync_errors")
                logger.exception("EVL mate sync iteration failed")
            self._stop.wait(max(0.2, wait))

    # ---- node-mate confirmation marker (Review r7 #1) -----------------------
    def _evl_marker_path(self):
        base = getattr(self, "_shm_dir", None)
        if base is None:
            return None
        return base / f"evl-confirmed-{self.conn.membership_epoch}.marker"

    def _evl_mark_confirmed_for_node_mates(self) -> None:
        path = self._evl_marker_path()
        if path is None:
            return
        try:
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(b"1")
            tmp.replace(path)
        except OSError:
            self.conn.record("evl_marker_errors")

    @staticmethod
    def _evl_cid_ok(cid: str, payload: bytes) -> bool:
        import hashlib as _hashlib

        # Canonical, prefixed forms only (Review r2 #8): the relay's BlobStore
        # mints "b2:<blake2b-256>"; "sha256:" is accepted for a future store.
        if cid.startswith("b2:"):
            return _hashlib.blake2b(payload, digest_size=32).hexdigest() == cid[3:]
        if cid.startswith("sha256:"):
            return _hashlib.sha256(payload).hexdigest() == cid[7:]
        return False

    def _evl_url_allowed(self, url: str) -> bool:
        from urllib.parse import urlsplit

        try:
            parts = urlsplit(url)
        except ValueError:
            return False
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return False
        allowed = {
            h.strip().lower()
            for h in os.environ.get("MESH_EVL_BLOB_HOSTS", "").split(",")
            if h.strip()
        }
        relay = os.environ.get("MESH_EVL_RELAY", "").strip() or str(
            getattr(self.conn, "endpoint", "") or ""
        )
        if relay:
            host = relay.rsplit(":", 1)[0].strip("[]").lower()
            if host:
                allowed.add(host)
                mapped = _dial_address(relay)
                if mapped:
                    allowed.add(mapped.rsplit(":", 1)[0].strip("[]").lower())
        return parts.hostname.lower() in allowed

    def _evl_http_opener(self):
        """ONE urllib opener per mesh, built lazily and shared by every
        fetch worker. ``build_opener`` instantiates an HTTPSHandler whose
        constructor creates a fresh SSL context and reloads the system
        certificate store; doing that per blob fetch (2026-09-05, EVL
        fleet soak) cost ~10 ms idle and ~2 s under thread contention for
        EVERY item, so a 128-item page took longer than the settle window
        and learners fell versions behind. The opener's handlers are
        stateless (no cookie processor), so concurrent ``open`` calls are
        safe; redirects stay refused (Review r6 #5)."""
        opener = getattr(self, "_evl_opener", None)
        if opener is not None:
            return opener
        lock = getattr(self, "_evl_pace_lock", None)
        if lock is None:
            lock = self._evl_pace_lock = threading.Lock()
        with lock:
            opener = getattr(self, "_evl_opener", None)
            if opener is None:
                import urllib.request as _urlreq

                opener = _urlreq.build_opener(_NoRedirect())
                self._evl_opener = opener
        return opener

    def _evl_fetch_blob(self, item) -> bytes:
        """Fetch one non-inline ServeItem's bytes (EXPERT_VERSION_LOG.md
        Stage C data plane): HTTP GET of the relay's pre-signed nginx
        secure_link ``url`` (no credentials on the trainer; one retry;
        MESH_EVL_BLOB_TIMEOUT_S), verified by length == nbytes and
        blake2b-256 == cid; on ANY failure the gRPC ``FetchBlob(cid)`` on
        the EVL stub; if that fails too the item is skipped and the next
        sync re-requests it. Runs on a fetch worker thread: touches only the
        stub, urllib and counters."""
        cid = str(getattr(item, "cid", "") or "")
        want = int(getattr(item, "nbytes", 0) or 0)
        url = str(getattr(item, "url", "") or "")   # pb2 skew: field may be absent
        timeout = float(os.environ.get("MESH_EVL_BLOB_TIMEOUT_S", "60") or 60.0)
        last_error: str = ""
        if want <= 0:
            self.conn.record("evl_blob_fetch_failed")
            raise BackboneError(f"blob {cid[:16]}: nbytes must be positive")

        _pub_cache = getattr(self, "_published_blob_cache", None)
        if _pub_cache is not None and cid:
            _cached = _pub_cache.get_b2(cid, namespace="expert", max_bytes=want)
            if _cached is not None and len(_cached) == want and self._evl_cid_ok(cid, _cached):
                self.conn.record("evl_blob_cache_hits")
                self.conn.record("evl_blob_cache_hit_bytes", float(len(_cached)))
                return _cached

        def _read_bounded(read_chunk, source: str) -> bytes:
            # Review r5 #3 / r6 #2,#4: read at most remaining+1 bytes per
            # chunk (an oversized body is detected at the first excess
            # byte, never buffered), under ONE wall deadline for I/O that
            # pacing sleeps do not consume; every chunk is paced.
            deadline = time.monotonic() + timeout
            buf = bytearray()
            while True:
                if self._stop.is_set():
                    raise BackboneError("stopping")
                if time.monotonic() > deadline:
                    raise BackboneError(f"{source} {cid[:16]}: wall deadline exceeded")
                piece = read_chunk(min(1 << 20, want - len(buf) + 1))
                if not piece:
                    break
                buf += piece
                if len(buf) > want:
                    raise BackboneError(f"{source} {cid[:16]}: body exceeds nbytes {want}")
                deadline += self._evl_pace(len(piece))
            return bytes(buf)

        if url and not self._evl_url_allowed(url):
            # Review r6 #5: a relay-supplied URL is data. Only http(s) to the
            # EVL relay's host (or MESH_EVL_BLOB_HOSTS) is followed; never a
            # redirect. Anything else goes straight to the gRPC fallback.
            self.conn.record("evl_blob_url_rejected")
            url = ""
        if url:
            import urllib.request as _urlreq

            # F-B2: a persistent keep-alive connection per relay host,
            # shared by every worker (one round trip per blob on a warm
            # socket). The urllib opener (Connection: close) stays only
            # for an environment that routes the URL through a proxy.
            pool = self._evl_http_pool()
            if pool.proxied(url):
                pool = None
            for attempt in range(2):
                try:
                    fetch_started = time.monotonic()
                    if pool is not None:
                        opened = pool.open(url, timeout=timeout)
                    else:
                        opened = self._evl_http_opener().open(
                            _urlreq.Request(url, headers={"User-Agent": "mesh-evl"}),
                            timeout=timeout,
                        )
                    with opened as resp:
                        declared = resp.headers.get("Content-Length")
                        if declared is not None and int(declared) != want:
                            raise BackboneError(
                                f"blob {cid[:16]} Content-Length {declared} != nbytes {want}"
                            )
                        data = _read_bounded(resp.read, "blob")
                    if want and len(data) != want:
                        raise BackboneError(
                            f"blob {cid[:16]} length {len(data)} != nbytes {want}"
                        )
                    if not self._evl_cid_ok(cid, data):
                        raise BackboneError(f"blob {cid[:16]} content does not match its cid")
                    if _pub_cache is not None and cid:
                        _pub_cache.put_b2(cid, data, namespace="expert")
                    self._evl_monitor().note_item(time.monotonic() - fetch_started)
                    self.conn.record("evl_blob_fetch_ok")
                    self.conn.record("evl_blob_fetch_bytes", float(len(data)))
                    self.conn.record_wire("rx", "relora_evl_blob", len(data))
                    return data
                except Exception as exc:  # noqa: BLE001 - counted, fallback below
                    last_error = f"{type(exc).__name__}: {exc}"[:160]
                    if attempt == 0:
                        self.conn.record("evl_blob_fetch_retries")
                        continue
                    self.conn.record("evl_blob_fetch_http_failures")
        # gRPC fallback on the EVL stub. Outage policy 2026-09-20: a relay
        # restart during a page used to fail every item of the page at
        # once; UNAVAILABLE / DEADLINE_EXCEEDED here retries with capped
        # backoff for a SHORT per-item budget (MESH_EVL_BLOB_OUTAGE_BUDGET_S,
        # default 30 s -- a fetch worker pinned for the full 600 s would
        # stall the whole page; the sync loop re-requests the item every
        # MESH_EVL_SYNC_S anyway). Non-fatal either way: the raise below is
        # caught by the fetch worker and the item is skipped this sync.
        stub = self._evl_stub()
        if callable(getattr(stub, "FetchBlob", None)) and hasattr(pb, "BlobRequest"):
            try:
                blob_budget = float(
                    os.environ.get("MESH_EVL_BLOB_OUTAGE_BUDGET_S", "30") or 30.0
                )
            except ValueError:
                blob_budget = 30.0
            retry = OutageRetry(
                "evl_blob_fetch", budget_s=blob_budget, base_s=0.5, cap_s=4.0,
                record=self.conn.record, stop=self._stop,
            )
            while True:
                try:
                    stream = iter(stub.FetchBlob(
                        pb.BlobRequest(run_id=self.conn.run_id, cid=cid), timeout=timeout
                    ))

                    def _next_chunk(_limit):
                        try:
                            return bytes(next(stream).payload)
                        except StopIteration:
                            return b""

                    data = _read_bounded(_next_chunk, "FetchBlob")
                    if want and len(data) != want:
                        raise BackboneError(
                            f"FetchBlob {cid[:16]} length {len(data)} != nbytes {want}"
                        )
                    if not self._evl_cid_ok(cid, data):
                        raise BackboneError(f"FetchBlob {cid[:16]} content does not match its cid")
                    if _pub_cache is not None and cid:
                        _pub_cache.put_b2(cid, data, namespace="expert")
                    retry.succeeded()
                    self.conn.record("evl_blob_fetch_fallback")
                    self.conn.record("evl_blob_fetch_bytes", float(len(data)))
                    self.conn.record_wire("rx", "relora_evl_blob", len(data))
                    return data
                except grpc.RpcError as exc:
                    last_error = f"{type(exc).__name__}: {rpc_status_name(exc) or exc}"[:160]
                    if is_transient_rpc_error(exc) and retry.failed(last_error):
                        retry.wait()
                        continue
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = f"{type(exc).__name__}: {exc}"[:160]
                    break
        self.conn.record("evl_blob_fetch_failed")
        raise BackboneError(f"blob {cid[:16]} unavailable ({last_error or 'no source'})")

    def _evl_remember_refused(self, manifest, item, before) -> None:
        """Memo only a refusal spanning no receiver mutation (including ABA).

        The pre-attempt signature and this snapshot both contain the locked
        receiver revision. Later mutations invalidate the memo at admission.
        """
        receiver = getattr(self._controller, "state_receiver", None)
        sig = getattr(receiver, "chain_signatures", None)
        if sig is None:
            return
        wire_key = str(manifest.key.wire_key)
        try:
            signature = sig([wire_key]).get(wire_key)
        except Exception:  # noqa: BLE001
            return
        if signature is None or before is None or signature != before:
            return
        memo = getattr(self, "_evl_skip_items", None)
        if memo is None:
            memo = self._evl_skip_items = {}
        memo[wire_key] = (str(getattr(item, "cid", "") or ""), signature)

    def _evl_install(self, payload: bytes, item, have_versions: dict, *, handoff_tag="") -> bool:
        """Install ONE served item. Returns True only when the receiver
        ACCEPTED it (duplicates, refusals and rejections return False)."""
        if getattr(self, '_dyn_publication_enabled', False) or os.environ.get('MESH_DYN_ENABLE') == '1':
            return False
        from mesh.runtime.async_expert_state import ExpertStateArtifact

        # r38: chain continuity for the page drain. False until this item
        # is ACCEPTED or proven benign (identity duplicate, or the receiver
        # already holds this link's outcome); every early return leaves it
        # False so a later link of the same key is never offered on top of
        # an unresolved predecessor (Review #3).
        self._evl_last_install_benign = False
        artifact = ExpertStateArtifact.from_bytes(payload)
        manifest = artifact.manifest
        self.conn.record_wire("rx", f"relora_evl_{manifest.kind}", len(payload))
        # Review r1 #11: bind the ServeItem metadata to the artifact -- a
        # relay must not be able to relabel one key's frame as another's.
        bound = (
            str(item.wire_key) == manifest.key.wire_key
            and str(item.kind) == manifest.kind
            and int(item.base_version) == int(manifest.base_version)
            and int(item.new_version) == int(manifest.new_version)
            and str(item.new_checksum) == str(manifest.new_checksum)
            and int(item.nbytes) == len(payload)
        )
        if not bound:
            self.conn.record("evl_metadata_mismatches")
            return False
        _author_why = self._expert_state_author_refusal(manifest)
        if _author_why:
            # The relay is not believed about who wrote this version: nothing reaches the
            # controller, nothing is installed or kept, node-mates are handed nothing.
            self.conn.record("expert_state_refused_author")
            self.conn.record(f"expert_state_refused_{_author_why}")
            self._mark_repair_after_author_refusal(manifest, _author_why)
            return False
        if not self._artifact_identity_ok(manifest):
            self.conn.record("evl_identity_rejected")
            self._maybe_send_epoch_nack(manifest)
            return False
        receiver = getattr(self._controller, "state_receiver", None)
        sig = getattr(receiver, "chain_signatures", None)
        before = sig([manifest.key.wire_key]).get(manifest.key.wire_key) if sig else None
        closed_before = self._intake_closed()
        accepted = self._controller.receive_state(artifact)
        self.conn.record("evl_items")
        self.conn.record("evl_bytes", float(len(payload)))
        if manifest.kind == "keyframe":
            self.conn.record("evl_absolutes")
        else:
            self.conn.record("evl_consolidated")
        had = have_versions.get(manifest.key.wire_key)
        if had is not None and int(had) >= 0:
            lag = int(manifest.new_version) - int(had)
            prev = float(self.conn.metrics.get("evl_lag_versions_max", 0.0))
            if lag > prev:
                self.conn.record("evl_lag_versions_max", float(lag - prev))
        self._evl_last_install_benign = bool(accepted)
        if not accepted and (closed_before or self._intake_closed()):
            # Drain-refused: the next sync re-serves it (nothing is acked
            # on this lane); never hand a refused frame to node-mates.
            self.conn.record("evl_items_refused")
            return False
        forward = accepted
        if not accepted:
            # Duplicate / superseded / refused here. Node-mates may still
            # need a BENIGN duplicate (same identity, same bytes -- Review r1
            # #12), but a refused frame (poisoned, same-version conflict,
            # stale consolidation) must never be handed to a lagging mate
            # that might accept it (Review r7 #2).
            receiver = getattr(self._controller, "state_receiver", None)
            known = getattr(receiver, "_known", None)
            benign = (
                known is not None
                and known.get(manifest.idempotency_key) == manifest.payload_sha256
            )
            self.conn.record("evl_items_duplicate" if benign else "evl_items_refused")
            # Chain continuity (Review #2): a link the receiver already holds
            # the OUTCOME of -- the same (version, checksum) reached under
            # another identity by a concurrent lane -- is benign for the
            # rest of the chain even though it was not accepted here. It is
            # still never forwarded to node-mates (Review r7 #2).
            holds = getattr(receiver, "holds_at_least", None)
            content_benign = False
            if not benign and holds is not None:
                try:
                    content_benign = bool(holds(
                        manifest.key, int(manifest.new_version), str(manifest.new_checksum),
                    ))
                except Exception:  # noqa: BLE001
                    content_benign = False
                if content_benign:
                    self.conn.record("evl_items_held_outcome")
            self._evl_last_install_benign = bool(benign or content_benign)
            forward = benign
            # Either way the receiver will answer the same while this key's
            # chain is where it is: do not fetch this cid again until then.
            self._evl_remember_refused(manifest, item, before)
            # evl_lag_s: whether that memo is a HELD outcome (benign) or a refusal
            _benign_memo = getattr(self, "_evl_skip_benign", None)
            if _benign_memo is None:
                _benign_memo = self._evl_skip_benign = {}
            _benign_memo[str(manifest.key.wire_key)] = bool(benign or content_benign)
        else:
            self.conn.record("state_received")
            memo = getattr(self, "_evl_skip_items", None)
            if memo:
                memo.pop(str(manifest.key.wire_key), None)
        if forward and self._shm_dir is not None:
            try:
                name = manifest.idempotency_key or "evl"
                # A forced resync may need an absolute previously consumed
                # under this identity. Give each shared recovery result a new
                # handoff name so every waiting sibling sees this fetch.
                if handoff_tag:
                    name = f"{name}-{handoff_tag}"
                self._shm_write(name, payload)
            except OSError:
                self.conn.record("state_shm_errors")
        return bool(accepted)

    def _local_composer_ids(self) -> list[int]:
        span = max(
            1, int(os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8"))
        )
        cid = int(self.conn.composer_id)
        start = cid - (cid % span)
        return list(range(start, start + span))

    def _mail_home_tag(self, composer_id: int) -> str:
        """The relay endpoint that homes ``composer_id``'s mailbox: the
        mapped region relay, else the connection's relay."""
        homes = getattr(self, "_mailbox_homes", None)
        endpoint = homes.endpoint_of(int(composer_id)) if homes else None
        return str(endpoint or self.conn.endpoint)

    def _write_mail_ack(self, composer_id: int, seq: int) -> None:
        if self._mail_shm_dir is None:
            return
        path = self._mail_shm_dir / f"mailack-{int(composer_id)}"
        tmp = self._mail_shm_dir / f".mailack-{int(composer_id)}.{os.getpid()}.tmp"
        # Keyed by the mailbox HOME (planehome review D1): a same-generation
        # restart that newly enables MESH_BACKBONE_OWNER_REGION_MAP must not
        # replay a plane-home-era ack against the region relay -- mailbox
        # sequences are per relay, and a long-lived home whose mailbox
        # floor is older would ack every new row away unread.
        tmp.write_text(f"{int(seq)} {self._mail_home_tag(composer_id)}")
        tmp.replace(path)

    def _read_mail_ack(self, composer_id: int) -> int:
        if self._mail_shm_dir is None:
            return 0
        path = self._mail_shm_dir / f"mailack-{int(composer_id)}"
        try:
            raw = path.read_text().strip()
        except OSError:
            return 0
        if not raw:
            return 0
        parts = raw.split()
        try:
            seq = int(parts[0])
        except ValueError:
            return 0
        home = self._mail_home_tag(composer_id)
        tagged = parts[1] if len(parts) > 1 else None
        if tagged is None:
            # Legacy untagged file: written against the connection's relay.
            # Valid only while that is still the composer's home.
            tagged = str(self.conn.endpoint)
        if tagged != home:
            self.conn.record("mail_ack_home_mismatch")
            _warned = getattr(self, "_mail_ack_home_warned", set())
            if int(composer_id) not in _warned:
                _warned.add(int(composer_id))
                self._mail_ack_home_warned = _warned
                logger.warning(
                    "mail ack for composer %d was taken at %s; mailbox home is "
                    "now %s -- restarting that sibling cursor from 0 (rows "
                    "re-fetched, dedup at install)",
                    int(composer_id), tagged, home,
                )
            return 0
        return seq

    def _sibling_staged_through(self, composer_id: int, ack: int) -> int:
        """Highest CONTIGUOUS sequence already staged on SHM above `ack`.

        The leader used to poll each sibling from that sibling's install
        ACK, so every row was re-downloaded over the WAN on every poll
        until the sibling's decoder installed it -- and each repeat was
        counted as received (`record_wire("rx", ...)`). On n1 that was
        ~39.6 Mbps of pure duplicate fetch.

        Derived from the filesystem rather than memory on purpose: if a
        staged file is lost (pruned, tmpfs cleared, leader restarted), the
        run is self-healing -- the gap simply reappears and that sequence
        is fetched again. CONTIGUITY is what makes that safe: a hole means
        we rewind to it instead of stranding it forever.
        """
        if self._mail_shm_dir is None:
            return int(ack)
        # zeta perf: O(run) against the partitioned name index -- no per-
        # sibling directory enumeration or per-file lexists (that was the
        # owner GIL hog). The index applies this process's own writes/unlinks
        # immediately and re-reads the directory at most every
        # _SHM_STAGED_MAX_AGE_S, so a file lost externally (a restarting
        # rank's boot purge, tmpfs cleared) still rewinds us to the hole --
        # one sweep later at worst, and the relay retains until install ack.
        return _shm_index_of(self, self._mail_shm_dir).mail_staged_through(
            composer_id, int(ack), max_age_s=_SHM_STAGED_MAX_AGE_S
        )

    def _write_poll_mail(self, composer_id, sequence, header, payload) -> None:
        if self._mail_shm_dir is None:
            return
        name = f"mail-{int(composer_id)}-{int(sequence)}.bin"
        final = self._mail_shm_dir / name
        if final.exists():
            _shm_index_of(self, self._mail_shm_dir).note(final)
            return
        tmp = self._mail_shm_dir / f".{name}.{os.getpid()}.tmp"
        tmp.write_bytes(_mail_encode(header, payload, sequence))
        tmp.replace(final)
        _shm_index_of(self, self._mail_shm_dir).note(final)

    def _scan_poll_mail(self) -> list:
        items = []
        if self._mail_shm_dir is None:
            return items
        own = int(self.conn.composer_id)
        seen = getattr(self, "_mail_shm_seen", None)
        if seen is None:
            self._mail_shm_seen = set()
            seen = self._mail_shm_seen
        # NUMERIC order (Review review 2026-08-23): lexicographic sorted() gave
        # 1,10,11,...,2 -- out-of-order state patches invalidate the patch
        # tail at the receiver. Sort by the sequence embedded in the name.
        def _seq_of(entry):
            try:
                return int(entry.name[len(f"mail-{own}-"):-4])
            except ValueError:
                return -1

        _floor_ns = int(getattr(self, "_shm_floor_ns", 0) or 0)
        index = _shm_index_of(self, self._mail_shm_dir)
        # zeta perf: only this composer's UNSEEN names, straight from the
        # partitioned index (no directory-wide lexists). Iterating the unseen
        # subset in numeric order is the same order the full sorted walk
        # visited them in (seen names were skipped there).
        def _deliver(names) -> None:
            for entry in sorted(
                (self._mail_shm_dir / n for n in names), key=_seq_of
            ):
                if entry.name in seen:
                    continue
                try:
                    if _floor_ns and 0 < entry.stat().st_mtime_ns < _floor_ns:
                        # start023 row 99: a previous process's mail (same
                        # generation, from-zero restart) is never ours.
                        entry.unlink(missing_ok=True)
                        index.discard(entry)
                        self.conn.record("state_shm_stale_files_purged")
                        continue
                except OSError:
                    continue
                try:
                    seq, header, payload = _mail_decode(entry.read_bytes())
                except (OSError, ValueError):
                    continue
                items.append((seq, header, payload))
                seen.add(entry.name)
                self._cursor = max(self._cursor, seq)

        # Exact (stamp-validated) snapshot, as glob was: a bounded-stale
        # cache could deliver a later sequence while an earlier one the
        # leader just (re)staged is already on disk (Review perf r3 P0).
        # Still no per-file syscalls for names already seen.
        _deliver(index.mail_minus(own, seen))
        if len(seen) > 65536:
            live = index.mail_group(own)
            self._mail_shm_seen &= live
        return items

    def _leader_poll_siblings(self) -> None:
        """Drain sibling mailboxes onto SHM. One box, one standing Poll.

        Own mailbox is the long-poll (`_drain_once`). Siblings are
        wait_ms=0 opportunistic drains so 7 extra RPCs never sit in
        gossip. Cursor == sibling ack: unacked rows re-fetch.
        """
        if self._mail_shm_dir is None:
            return 0
        total_wrote = 0
        own = int(self.conn.composer_id)
        for cid in self._local_composer_ids():
            if cid == own:
                continue
            ack = self._read_mail_ack(cid)
            # cursor = what we already STAGED; ack_through = what the
            # sibling has INSTALLED. Sending `ack` as the cursor re-pulled
            # every staged-but-uninstalled row on each poll. The relay must
            # still retain until installed, so ack_through stays the ack.
            staged = self._sibling_staged_through(cid, ack)
            try:
                items = self._drain_once(
                    composer_id=cid,
                    cursor=staged,
                    ack_through=ack,
                    wait_ms=0,
                    advance_self=False,
                )
            except Exception:  # noqa: BLE001
                self.conn.record("node_poll_sibling_failures")
                logger.debug("node-poll sibling %s failed", cid, exc_info=True)
                continue
            # Review review 2026-08-23 (P0 #7): these writes were OUTSIDE the
            # handler above, and the caller of this method is unguarded. An
            # ENOSPC / transient OSError on /dev/shm would have escaped and
            # permanently killed the one thread that polls for all 8 ranks
            # (non-leaders never wire-poll). Stage what we can; a row we
            # could not stage is simply re-fetched next poll because the
            # staged high-water (filesystem-derived) will not include it.
            wrote = 0
            for seq, header, payload in items:
                try:
                    self._write_poll_mail(cid, seq, header, payload)
                    wrote += 1
                except OSError:
                    self.conn.record("node_poll_sibling_stage_errors")
                    logger.warning(
                        "node-poll: failed to stage mail cid=%s seq=%s",
                        cid, seq, exc_info=True,
                    )
                    break  # keep the prefix contiguous; stop at the gap
            if wrote:
                self.conn.record("node_poll_sibling_items", float(wrote))
                total_wrote += wrote
        return total_wrote

    def _mailbox_poll_metadata(self, *, composer_id: int, cursor: int, ack_through: int):
        """Signed statement that this caller owns the mailbox it polls.

        Attached when the sealed expert profile requires it, and whenever the
        run object this client holds is of a run open to the public (the relay
        requires the statement on the same condition, by the same definition:
        ``mailbox_auth.run_object_is_public``).  A learner signs with its node
        key and attaches its session proof; an owner host or a member of the
        existing tier signs with its node key (``mailbox_auth_seed``).  A
        client with no key sends none and a relay of a public run refuses it.
        """
        from mesh.runtime.backbone import mailbox_auth as _MA

        if not bool(getattr(getattr(self, "_expert_policy", None), "poll_auth", False)):
            # ``poll_auth_run_object``: set by a process that hands this client its run object
            # for this question alone (an owner host).
            _ro = self._sealed_ro()
            if _ro is None:
                _ro = getattr(self, "poll_auth_run_object", None)
            if not _MA.run_object_is_public(_ro):
                return None

        proof = b""
        pid = ""
        inc = 0
        seed = getattr(self, "learner_seed", None)
        proof_fn = getattr(self, "learner_proof_provider", None)
        if callable(proof_fn) and isinstance(seed, (bytes, bytearray)) and len(seed) == 32:
            proof = bytes(proof_fn() or b"")
            pid = str(getattr(self, "learner_participant_id", "") or "")
            if not pid:
                from mesh.wire import envelope as _env, ids as _ids

                pid = _ids.participant_id(_env.pubkey_of_seed(bytes(seed)))
            inc = int(getattr(self, "learner_incarnation", 1) or 1)
        else:
            seed = getattr(self, "mailbox_auth_seed", None)
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
            return None
        auth = _MA.sign_mailbox_poll_auth(
            run_id=self.conn.run_id,
            composer_id=int(composer_id),
            cursor=int(cursor),
            ack_through=int(ack_through),
            seed=bytes(seed),
            participant_id=pid,
            incarnation=inc,
            learner_proof=proof,
        )
        return ((_MA.POLL_AUTH_METADATA_KEY, auth),)

    def _drain_once(
        self,
        *,
        composer_id=None,
        cursor=None,
        ack_through=None,
        wait_ms=None,
        advance_self: bool = True,
    ):
        composer_id = int(
            self.conn.composer_id if composer_id is None else composer_id
        )
        cursor = self._cursor if cursor is None else int(cursor)
        ack_through = (
            self._installed_through if ack_through is None else int(ack_through)
        )
        wait_ms = self.poll_wait_ms if wait_ms is None else int(wait_ms)
        # Own mailbox and sibling mailboxes (same node, same region) are
        # polled at the composer's mailbox home, not blindly at the
        # connection's relay.
        _poll_md = self._mailbox_poll_metadata(
            composer_id=composer_id, cursor=cursor, ack_through=ack_through
        )
        stream = self._mailbox_stub_for(composer_id).Poll(
            pb.PollRequest(
                run_id=self.conn.run_id,
                composer_id=composer_id,
                cursor=cursor,
                max_items=max(
                    1,
                    int(os.environ.get("MESH_BACKBONE_POLL_MAX_ITEMS", "16") or 16),
                ),
                wait_ms=wait_ms,
                ack_through=ack_through,
            ),
            timeout=max(30.0, wait_ms / 1000.0 * 3),
            **({"metadata": _poll_md} if _poll_md else {}),
        )
        items = []
        current_header = None
        current_payload = b""
        current_sequence = 0
        try:
            for chunk in stream:
                if chunk.HasField("header"):
                    current_header = chunk.header
                    current_payload = b""
                    current_sequence = chunk.sequence
                current_payload += chunk.payload
                if chunk.last_chunk and current_header is not None:
                    items.append(
                        (current_sequence, current_header, current_payload)
                    )
                    self.conn.record_wire(
                        "rx",
                        f"relora_{current_header.kind or 'mail'}",
                        len(current_payload),
                    )
                    if advance_self and composer_id == int(self.conn.composer_id):
                        self._cursor = max(self._cursor, current_sequence)
                    current_header = None
                    current_payload = b""
                    self.conn.record("relora_poll_items")
        except grpc.RpcError:
            # The cursor already advanced for every COMPLETED item above; if
            # this exception propagated, those fetched-but-uninstalled items
            # would be skipped forever on the retry poll. On the NAT'd boxes
            # Poll streams break mid-response under checkpoint-replay load,
            # and each lost `state` row pinned its key in repair_required
            # until the next resume (c32allon: 800-1400-step frozen bases on
            # box-A/box-B). Deliver the partial batch instead -- the incomplete
            # trailing item never advanced the cursor, so the retry refetches
            # exactly from the break point. Re-raise only when nothing was
            # fetched, preserving the caller's down-relay backoff.
            if not items:
                raise
            self.conn.record("poll_stream_interrupted")
        return items

    # ---- node-level state hand-off (shared memory) -----------------------
    def _shm_write(self, name: str, payload: bytes) -> None:
        """Atomically publish one state payload for the other local ranks."""
        if getattr(self, "_is_node_leader", False):
            from mesh.runtime.async_expert_state import ExpertStateArtifact

            try:
                manifest = ExpertStateArtifact.from_bytes(payload).manifest
            except ValueError:
                manifest = None
            if manifest is not None and self._artifact_identity_ok(manifest):
                self._shm_publish_head(manifest)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        final = self._shm_dir / f"{safe}.bin"
        if final.exists():
            return
        tmp = self._shm_dir / f".{safe}.{os.getpid()}.tmp"
        tmp.write_bytes(payload)
        tmp.replace(final)
        _shm_index_of(self).note(final)
        # EVL Stage A1: the writer already holds this artifact (it installed
        # it from the wire, or it is the owner's own publication). Re-reading
        # its own file every scan was the 51f4 duplicate storm (16.8M
        # duplicate offers on n3, 39.8M on n25: the decode thread hashed its
        # own hand-off files 4x/s for 900s each and the mailbox backed up).
        with _seen_lock_of(self):
            self._shm_seen.add(final.name)


    def _shm_scan(self) -> None:
        """Install any state another local rank handed off.

        Ordering: publish (mtime) order, NOT filename order -- idempotency
        keys embed unpadded version numbers, so lexicographic order runs v10
        before v9 and one inverted pair invalidates the receiver's patch tail
        until a keyframe (2026-08-07 audit). A name enters _shm_seen only
        AFTER a successful install: a refused artifact (e.g. checkpoint-drain
        intake closed) must be retried on a later scan, matching the wire
        path's redelivery contract.
        """
        if getattr(self, '_dyn_publication_enabled', False) or os.environ.get('MESH_DYN_ENABLE') == '1':
            return
        from mesh.runtime.async_expert_state import ExpertStateArtifact

        _floor = int(getattr(self, "_shm_floor_ns", 0) or 0)
        index = _shm_index_of(self)
        # zeta perf: stat only the UNSEEN state names (the index already
        # partitions out mail). Sorting that subset by mtime visits it in the
        # same relative order the old stat-everything walk did; seen names
        # were skipped there anyway. Seen names can never predate the floor
        # (they were written/installed by this process), so the floor purge
        # below loses nothing by not looking at them.
        # Refresh/copy OUTSIDE the seen lock (a rescan must not block the
        # poll thread's _shm_write); the difference itself is C-level.
        state_names = index.other_names()
        with _seen_lock_of(self):
            unseen = state_names - self._shm_seen
        candidates = []
        for name in unseen:
            entry = self._shm_dir / name
            try:
                candidates.append((entry, entry.stat().st_mtime_ns))
            except OSError:
                continue  # removed since the snapshot (cleanup/purge)
        for entry, mtime in sorted(candidates, key=lambda item: item[1]):
            if _floor and 0 < mtime < _floor:
                # start023 row 99: written before this process existed (a
                # previous run of the same generation) -- never installable.
                entry.unlink(missing_ok=True)
                index.discard(entry)
                self.conn.record("state_shm_stale_files_purged")
                continue
            with _seen_lock_of(self):
                seen = entry.name in self._shm_seen
            if seen:
                continue
            try:
                payload = entry.read_bytes()
                artifact = ExpertStateArtifact.from_bytes(payload)
            except (OSError, ValueError):
                # A deleted-under-us file: retry next scan.
                continue
            if self._controller is None:
                continue
            if not self._artifact_identity_ok(artifact.manifest):
                # A foreign-generation file can NEVER become installable in
                # this process (its epoch is fixed): retrying it every scan
                # was the atlas-g infinite-churn loop. Purge it; any rank
                # may (idempotent), not just the leader.
                entry.unlink(missing_ok=True)
                index.discard(entry)
                with _seen_lock_of(self):
                    self._shm_seen.add(entry.name)
                self.conn.record("state_shm_foreign_purged")
                continue
            # baseskew: remember the highest version a node-mate handed off
            # for this key. A file this rank REFUSES below is still the
            # leader's head; the gap detector (_evl_mate_gap_keys) compares
            # it with this rank's chain tail.
            _note_head = getattr(self, "_shm_note_head", None)
            if _note_head is not None:   # stub meshes bind single methods
                _note_head(artifact.manifest)
            # Review r1 #4: read the gate BEFORE the call too -- intake
            # reopening between receive_state() and the check would classify
            # a drain-refused file as consumed and this rank would never
            # install it.
            _probe = getattr(self, "_intake_closed", None)
            closed_before = bool(_probe()) if _probe is not None else False
            try:
                result = self._controller.receive_state(artifact)
            except Exception:  # noqa: BLE001
                self.conn.record("state_shm_install_failures")
                logger.exception("shm state install failed; will retry")
                continue
            if result is False:
                closed_after = bool(_probe()) if _probe is not None else False
                if closed_before or closed_after:
                    # Controller refused (intake closed): keep unseen so a
                    # later scan retries once intake reopens.
                    self.conn.record("state_shm_deferred")
                    continue
                # EVL Stage A1: False with intake OPEN means consumed --
                # duplicate identity, superseded version, repair-required
                # drop. None of these can ever install on a retry; offering
                # the file again every scan was the 51f4 storm.
                with _seen_lock_of(self):
                    self._shm_seen.add(entry.name)
                self.conn.record("state_shm_duplicates")
                continue
            with _seen_lock_of(self):
                self._shm_seen.add(entry.name)
            self.conn.record("state_received_shm")
            publish_head = getattr(self, "_shm_publish_head", None)
            if publish_head is not None:
                try:
                    publish_head(artifact.manifest)
                except OSError:
                    self.conn.record("state_shm_errors")
        with _seen_lock_of(self):
            oversize = len(self._shm_seen) > 65536
        if oversize:
            # Names of long-deleted files serve no purpose; keep the set
            # bounded on multi-week runs. Enumerate and intersect under the lock
            # so a marker written meanwhile is never erased (Review r1 #3).
            with _seen_lock_of(self):
                live = index.names()
                self._shm_seen &= live

    def _shm_cleanup(self, max_age_s: float = 900.0) -> None:
        """Leader-side pruning of consumed hand-off files.

        `mail-<cid>-<seq>.bin` is pruned ONLY at or below that sibling's
        install ACK. Age-pruning unacked mail deleted real work: the row
        was already counted against the relay cursor, so nothing refetched
        it and the sibling silently never installed it.
        """
        now = time.time()
        acks: dict[int, int] = {}
        index = _shm_index_of(self)
        # Names only (no per-entry lexists): the stat below validates, and a
        # file removed since the snapshot just fails it.
        for name in sorted(index.names()):
            entry = self._shm_dir / name
            if name.startswith("mail-"):
                try:
                    _, cid_s, seq_s = name[:-4].split("-", 2)
                    cid, seq = int(cid_s), int(seq_s)
                except ValueError:
                    cid = seq = None
                if cid is not None:
                    if cid not in acks:
                        acks[cid] = self._read_mail_ack(cid)
                    if seq > acks[cid]:
                        continue
            try:
                if now - entry.stat().st_mtime > max_age_s:
                    entry.unlink(missing_ok=True)
                    index.discard(entry)
            except OSError:
                pass


def fleet_barrier(
    connection: BackboneConnection,
    *,
    barrier_key: str,
    value: bytes = b"",
    wait_s: float = 900.0,
):
    """Cross-region fleet barrier: ONE designated relay for every entry.

    THE v23 STRUCTURAL FINDING: `Barrier` state lives in the per-relay
    run-state and registrations NEVER cross relays — a fleet split
    relay_c/relay_d can each only ever see its own region's arrivals
    (box-C eternally 8/32, relay_d 24/32), so a home-relay barrier can
    never release. Every caller of a FLEET-scoped barrier must route to
    the SAME relay: env MESH_PRESAVE_BARRIER_RELAY when set, else the
    lexicographically FIRST endpoint of {own} | peers — deterministic
    for identical relay sets, which registration guarantees. Cross-
    region connectivity already exists (csrda committer pulls); this
    routes the Barrier RPC itself."""
    endpoints = {connection.endpoint}
    endpoints.update(getattr(connection, "peer_backbones", []) or [])
    designated = os.environ.get("MESH_PRESAVE_BARRIER_RELAY", "").strip() or (
        sorted(endpoints)[0]
    )
    if not getattr(connection, "_fleet_barrier_relay_printed", False):
        connection._fleet_barrier_relay_printed = True
        logger.info("presave_barrier_relay=%s (of %s)", designated,
                    sorted(endpoints))
        print(f"presave_barrier_relay={designated}", flush=True)
    if designated == connection.endpoint:
        stub = connection.stub
    else:
        cache = getattr(connection, "_barrier_stubs", None)
        if cache is None:
            cache = {}
            connection._barrier_stubs = cache
        stub = cache.get(designated)
        if stub is None:
            from mesh.runtime.fabric.flags import fabric_wan_enabled
            from mesh.runtime.fabric.stub import FabricStub, resolve_fabric_peer

            if connection.bus is not None or fabric_wan_enabled():
                dest = resolve_fabric_peer(designated)
                stub = FabricStub(connection.bus, dest_peer=dest or designated)
            else:
                stub = pb_grpc.BackboneStub(_channel(designated))
            cache[designated] = stub
    response = stub.Barrier(
        pb.BarrierRequest(
            run_id=connection.run_id,
            barrier_key=barrier_key,
            composer_id=connection.composer_id,
            wait_ms=int(wait_s * 1000),
            value=value,
        ),
        timeout=wait_s + 30.0,
        **_barrier_call_kwargs(connection, barrier_key, value, stub),
    )
    connection.record("barriers")
    return response


def _barrier_call_kwargs(connection, barrier_key: str, value: bytes, stub=None) -> dict:
    """The caller's statement for one Barrier call, as call metadata: a member of
    the existing tier that holds its node key (``mailbox_auth_seed`` on the
    connection) signs the barrier name and its value.  ``{}`` for a caller with
    no key (nothing changes for it; a relay that serves learners refuses it)."""
    seed = getattr(connection, "mailbox_auth_seed", None)
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        return {}
    if stub is not None and type(stub).__name__ == "FabricStub":
        return {}       # the fabric stub's Barrier takes no call metadata (and its relay side sees none)
    from mesh.runtime.backbone import mailbox_auth as _MA

    auth = _MA.sign_mailbox_poll_auth(
        run_id=connection.run_id, composer_id=int(connection.composer_id), cursor=_MA.BARRIER_CURSOR,
        ack_through=_MA.barrier_binding(barrier_key, value), seed=bytes(seed),
    )
    return {"metadata": ((_MA.POLL_AUTH_METADATA_KEY, auth),)}


def barrier(
    connection: BackboneConnection,
    *,
    barrier_key: str,
    value: bytes = b"",
    wait_s: float = 900.0,
):
    """SINGLE-REGION barrier through the home relay. Region-split by
    server design — use `fleet_barrier` for anything fleet-scoped (the
    v23 finding: home-relay barriers can never release across regions)."""
    response = connection.stub.Barrier(
        pb.BarrierRequest(
            run_id=connection.run_id,
            barrier_key=barrier_key,
            composer_id=connection.composer_id,
            wait_ms=int(wait_s * 1000),
            value=value,
        ),
        timeout=wait_s + 30.0,
        **_barrier_call_kwargs(connection, barrier_key, value, connection.stub),
    )
    connection.record("barriers")
    return response


class BackboneSparseRDA:
    """Backbone lane (coupled Sparse-RDA) over the SAME transport.

    The tree families merge with a linear weighted mean; this lane does not.
    Its merge normalizes each peer's direction before averaging, so it cannot
    ride `all_reduce_mean` -- which is why it used to need a second, separate
    p2p transport. Two sync paths in production means two failure surfaces and
    a fleet that can be half-converged with nothing raising, so the merge now
    lives on the backbone (`aggregate.consensus_tempered_rda`, pinned against
    the torch original) and this class is the only thing the trainer needs.

    Split of responsibilities, deliberately:
      * HERE (per-node, must stay local): reference, debt/error feedback,
        momentum, top-k selection.
      * BACKBONE (cross-node): the tempered consensus reduction itself.

    Centralizing error feedback would be wrong -- it is each node's memory of
    what its own compression dropped.
    """

    def __init__(
        self,
        connection: BackboneConnection,
        *,
        deadline_s: float = 600.0,
        poll_wait_ms: int = 2000,
    ) -> None:
        self.conn = connection
        self.deadline_s = float(deadline_s)
        self.poll_wait_ms = int(poll_wait_ms)

    def merge_sparse(
        self,
        indices: torch.Tensor,
        values: torch.Tensor,
        *,
        numel: int,
        exact_norm: float,
        max_amplification: float,
        round_key: str,
    ) -> torch.Tensor:
        """Contribute a top-k direction; get the fleet's tempered merge.

        `exact_norm` must be the norm of the DENSE delta before selection --
        the merge rescales the consensus direction by the mean exact norm, so
        passing the post-selection norm would shrink every outer step by
        whatever fraction top-k discarded.
        """
        from mesh.runtime.backbone.aggregate import decode_payload, encode_sparse

        payload = encode_sparse(
            indices.detach().to("cpu", torch.int32).numpy(),
            values.detach().to("cpu", torch.float32).numpy(),
            numel=int(numel),
            exact_norm=float(exact_norm),
        )
        started = time.monotonic()

        def frames():
            head = pb.Header(
                run_id=self.conn.run_id,
                membership_epoch=self.conn.membership_epoch,
                round_key=round_key,
                composer_id=self.conn.composer_id,
                node_id=self.conn.node_id,
                total_bytes=len(payload),
                dtype="f32",
                merge="consensus_rda",
                max_amplification=float(max_amplification),
            )
            first = True
            for offset in range(0, len(payload), _CHUNK):
                piece = payload[offset : offset + _CHUNK]
                if first:
                    yield pb.Frame(header=head, payload=piece)
                    first = False
                else:
                    yield pb.Frame(payload=piece)
            if first:
                yield pb.Frame(header=head, payload=b"")

        try:
            ack = self.conn.stub.Contribute(frames(), timeout=self.deadline_s)
        except grpc.RpcError as exc:
            self.conn.record("rda_contribute_failures")
            raise TimeoutError(
                f"backbone RDA contribute failed for {round_key}: {exc.code()}"
            ) from exc
        if ack.error:
            raise BackboneError(f"backbone rejected {round_key}: {ack.error}")
        self.conn.record("rda_contributions")
        self.conn.record("rda_contribution_bytes", float(len(payload)))
        self.conn.record_wire("tx", self.conn.lane_of_round(round_key), len(payload))

        # The fetch must inherit THIS lane's deadline: the default-
        # constructed collective silently reimposed 300s on callers
        # that configured longer (manifest exchange) or shorter
        # (drain fetch bounds) budgets.
        collective = BackboneCollective(
            self.conn, wire_dtype="f32", deadline_s=self.deadline_s
        )
        blob, _included = collective._await_result(round_key, started)
        merged = torch.from_numpy(decode_payload(blob, "f32").copy())
        if merged.numel() != numel:
            raise BackboneError(
                f"backbone returned {merged.numel()} elements for {round_key}, "
                f"expected {numel}"
            )
        self.conn.record("rda_rounds")
        self.conn.record("rda_seconds", time.monotonic() - started)
        return merged


class BackboneRDACollective:
    """RDACollective-SHAPED transport for the backbone lane -- NOT opted in.

    Deliberately NOT a `coupled_sparse_rda.RDACollective` subclass and
    `is_rda_collective` is explicitly False: the csrda dispatch keys on that
    capability flag, and inheriting it silently rerouted the outer lane's
    ~255MB-per-fragment gathers onto the relay -- which was never sized for
    them -- wedging c32-atlas-c fleet-wide in the outer barrier at the first
    heavy sync (rank 0 in `_block_for_pending` for the full 900s deadline,
    every step). Relay-backed RDA must be an explicit opt-in.

    The gdn2 canonical mirror consumes this class DIRECTLY (all_gather with
    round tags, fence_round, fetch_committed) and is unaffected by the
    dispatch flag.

    Implements exactly the two primitives coupled Sparse-RDA needs
    (`world_size`, `rank`, `all_gather`), so `OuterBackboneSync` keeps its
    references, debts, momentum, top-k and consensus tempering UNCHANGED and
    only its wire changes. That is deliberate: re-implementing a tuned
    non-linear merge is how silent divergence gets introduced, and the point
    of this change is to remove a second transport, not to touch the recipe.

    Rank order is load-bearing -- peer weights are indexed positionally -- so
    the backbone returns packets in composer order and this class slices them
    in that same order.
    """

    # Explicit opt-OUT of the coupled_sparse_rda dispatch (see class
    # docstring; c32-atlas-c). Flip only with a deliberate, sized decision.
    is_rda_collective = False

    def __init__(
        self,
        connection: BackboneConnection,
        *,
        world_size: int,
        rank: int,
        deadline_s: float = 900.0,
        round_namespace: str = "",
    ) -> None:
        self.conn = connection
        self._world = int(world_size)
        self._rank = int(rank)
        self.deadline_s = float(deadline_s)
        self._round = 0
        # The counter restarts at 0 with the process while the backbone's
        # committed gather results persist across crashes -- unscoped, a
        # resumed incarnation re-enters the previous incarnation's rounds
        # and can be handed STALE pre-crash peer deltas as if they were
        # fresh. Deterministic (resumed generation), never random: peers
        # must land in the same slot.
        self._round_ns = str(round_namespace or "")
        # Thread-local round context (px/rda_collective contract): the
        # async Sparse-RDA worker binds (fragment, boundary) before each
        # collective so round keys derive from caller state, never from
        # the local invocation counter -- one node-local drop/defer would
        # otherwise permanently offset keys and merge size-matched
        # fragments across rounds.
        self._ctx = threading.local()

    def set_round_context(
        self, *, fragment_id: int, boundary_index: int
    ) -> None:
        """Bind this worker thread to a round. Called before the collective."""
        self._ctx.key = f"f{int(fragment_id)}b{int(boundary_index)}"
        self._ctx.calls = 0

    def world_size(self) -> int:
        return self._world

    def rank(self) -> int:
        return self._rank

    def round_key_for_tag(self, round_tag: str) -> str:
        return f"rda-gather{self._round_ns}-{round_tag}"

    def fetch_committed(
        self,
        round_tag: str,
        *,
        wait_s: float = 30.0,
    ) -> bytes | None:
        """Fetch-only probe of a round's committed result.

        The canonical lane's classification primitive: it must distinguish
        three server states without ever contributing --
          - committed: returns the RAW committed gather bytes (the caller
            owns the framing and parses per-contribution headers -- this
            layer never guesses at record boundaries);
          - no commit visible (clean NOT_READY/UNKNOWN past the wait
            budget): returns None;
          - transport failure: raises TimeoutError. A drain must ABORT on
            this rather than guess.
        """
        from mesh.runtime.backbone.aggregate import decode_payload

        round_key = self.round_key_for_tag(round_tag)
        deadline = time.monotonic() + float(wait_s)
        _fails = 0
        while True:
            remaining = deadline - time.monotonic()
            try:
                stream = self.conn.stub.FetchResult(
                    pb.ResultRequest(
                        run_id=self.conn.run_id,
                        round_key=round_key,
                        composer_id=self.conn.composer_id,
                        wait_ms=int(max(0.0, remaining) * 1000),
                    ),
                    timeout=max(5.0, remaining),
                )
                blob = b""
                status = pb.ResultChunk.NOT_READY
                result_dtype = ""
                for chunk in stream:
                    if chunk.HasField("header") or chunk.status != 0:
                        status = chunk.status
                    if chunk.HasField("header") and chunk.header.dtype:
                        result_dtype = chunk.header.dtype
                    blob += chunk.payload
            except grpc.RpcError as exc:
                self.conn.record("result_fetch_retries")
                _fails += 1
                if time.monotonic() >= deadline or not is_transient_rpc_error(exc):
                    raise TimeoutError(
                        f"fetch_committed transport failure for {round_key}: "
                        f"{exc.code()}"
                    ) from exc
                # Outage policy 2026-09-20: capped backoff inside the
                # caller's own wait budget (a relay restart is a burst of
                # instant refusals; 0.5 s flat hammered it).
                time.sleep(backoff_delay(_fails, remaining_s=deadline - time.monotonic()))
                continue
            if status == pb.ResultChunk.READY:
                if str(result_dtype or "").startswith("terminal:"):
                    # v7: the round is durably UNCOMMITTED (served with a
                    # reason instead of NOT_READY-forever). For this
                    # legacy caller that is the definitive "no commit"
                    # answer.
                    self.conn.record("results_fetched_terminal")
                    return None
                if result_dtype in ("expired", "poison"):
                    # Terminal marker: the commit EXISTED but its bytes are
                    # past the retention window (or poisoned). Returning
                    # the empty marker blob as "committed bytes" fed the
                    # decoder garbage; returning None looked like
                    # never-committed and held proven heads forever
                    # (defect #6). The typed verdict routes the caller's
                    # ValueError lane to a fleet-lockstep miss.
                    self.conn.record("results_fetched_evicted")
                    raise CommittedResultEvicted(
                        f"committed result for {round_key} is past the "
                        f"server retention window (marker {result_dtype!r}"
                        "); settle as a lockstep miss -- the bytes are "
                        "gone everywhere, durably"
                    )
                self.conn.record_wire(
                    "rx", self.conn.lane_of_round(round_key), len(blob)
                )
                if result_dtype == "u8":
                    # Opaque wire: the blob IS the committed gather bytes.
                    return blob
                # Legacy f32-widened round (or a header-less relay): every
                # wire float holds one payload byte; narrow it back.
                gathered = decode_payload(blob, result_dtype or "f32")
                return gathered.astype("uint8").tobytes()
            # NOT_READY / UNKNOWN_ROUND: no commit visible at this relay.
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.25)

    def fence_round(self, round_tag: str, *, wait_s: float = 30.0) -> bool:
        # NOTE (v7): inclusion=4 on the ack is FENCE_WAIT -- the round is
        # live at its authority; loop and re-observe, never report
        # tombstoned (code-review r1: canonical/prereduce callers
        # classified a live round as definitively uncommitted).
        """Atomic fence-vs-commit arbitration; returns True if a commit won.

        True: the round's committed result exists (fetch and apply it).
        False: the server wrote a persistent tombstone -- no commit can ever
        land for this key, on any relay, across restarts. Raises on
        transport failure: an unarbitrated round must ABORT the caller's
        drain, never default to a guess.
        """
        round_key = self.round_key_for_tag(round_tag)
        deadline = time.monotonic() + float(wait_s)
        _fails = 0
        frame = pb.Frame(
            header=pb.Header(
                run_id=self.conn.run_id,
                membership_epoch=self.conn.membership_epoch,
                round_key=round_key,
                composer_id=self.conn.composer_id,
                node_id=self.conn.node_id,
                merge="fence",
            )
        )
        while True:
            try:
                ack = self.conn.stub.Contribute(
                    iter([frame]),
                    timeout=max(5.0, deadline - time.monotonic()),
                )
            except grpc.RpcError as exc:
                self.conn.record("fence_failures")
                _fails += 1
                if time.monotonic() >= deadline or not is_transient_rpc_error(exc):
                    raise TimeoutError(
                        f"fence transport failure for {round_key}: "
                        f"{exc.code()}"
                    ) from exc
                time.sleep(backoff_delay(_fails, remaining_s=deadline - time.monotonic()))
                continue
            if ack.error:
                if (
                    "fence forward failed" in str(ack.error)
                    and time.monotonic() < deadline
                ):
                    # Transient committer-peer trouble: worth retrying.
                    time.sleep(0.5)
                    continue
                # Definitive refusal (e.g. storeless relay): retrying can
                # never change the answer.
                raise BackboneError(
                    f"fence refused for {round_key}: {ack.error}"
                )
            if int(getattr(ack, "inclusion", 0) or 0) == 4:
                # FENCE_WAIT: the round is live at its authority. Wait and
                # re-observe; on budget exhaustion raise (an unarbitrated
                # round must abort the caller's drain, never guess).
                self.conn.record("fence_waits")
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"fence for {round_key} still waiting on a live "
                        "round past the budget"
                    )
                time.sleep(0.5)
                continue
            self.conn.record("fences")
            return bool(ack.committed)

    def all_gather(
        self,
        out_list,
        tensor,
        *,
        round_tag: str | None = None,
        allow_partial: bool = False,
        contribute_timeout_s: float | None = None,
    ) -> tuple[int, bool]:
        """Gather across the fleet; returns (contributors, included).

        Strict mode (default, the RDA lane): behavior unchanged -- raises on
        any rejection and requires the full fleet in the result; returns
        (world, True).

        ``allow_partial`` (gdn2 canonical lane): implements the documented
        commit-once inclusion contract. A "round already committed"
        rejection means we were late -- the committed result is FETCHED and
        returned with included=False so the caller can error-feed its
        contribution. A deadline-committed subset is accepted; the first
        `contributors` slots of out_list are filled and the caller averages
        over that count. Without this, one lagging node made every survivor
        FAIL the round instead of degrading.
        """
        from mesh.runtime.backbone.aggregate import decode_payload

        # Opaque byte payloads (the gdn2c canonical mirror hands over an
        # ALREADY-PACKED buffer as a uint8 tensor) ship verbatim. The legacy
        # path widened every byte into a float32 -- a pure 4x on both wire
        # directions with zero information. Kill switch for a fleet whose
        # relays predate the "u8" dtype: MESH_BACKBONE_GATHER_U8=0.
        wire_dtype = "f32"
        if tensor.dtype == torch.uint8 and os.environ.get(
            "MESH_BACKBONE_GATHER_U8", "1"
        ) == "1":
            wire_dtype = "u8"
            flat = tensor.detach().to("cpu").contiguous().reshape(-1)
            payload = flat.numpy().tobytes()
        else:
            flat = (
                tensor.detach().to("cpu", torch.float32).contiguous()
                .reshape(-1)
            )
            payload = _to_wire(flat, "f32")
        numel = int(flat.numel())
        if round_tag is not None:
            # Caller-supplied round identity, for lanes where gathers are
            # issued from concurrent workers (gdn2 canonical mirror): the
            # unlocked invocation counter below binds rounds by THREAD
            # ORDER, and opposite orderings on two nodes would join
            # different windows to the same round. The tag must be derived
            # from fleet-agreed state (e.g. the boundary step).
            round_key = self.round_key_for_tag(round_tag)
        elif getattr(self._ctx, "key", None) is not None:
            # Bound round context (set_round_context): key derives from the
            # caller's (fragment, boundary) plus a per-round call ordinal.
            call = getattr(self._ctx, "calls", 0)
            self._ctx.calls = call + 1
            round_key = (
                f"rda-gather{self._round_ns}-{self._ctx.key}c{call}"
            )
        else:
            self._round += 1
            # Derived from the round counter alone, which every participant
            # advances in lockstep for this lane -- never from wall clock or
            # arrival order, which would put peers in different slots. Lanes
            # with concurrent or droppable rounds must use round_tag or
            # set_round_context instead.
            round_key = f"rda-gather{self._round_ns}-r{self._round}"
        started = time.monotonic()
        gather_digest = contrib_digest(
            payload, round_key=round_key, composer_id=self.conn.composer_id
        )

        def frames():
            head = pb.Header(
                run_id=self.conn.run_id,
                membership_epoch=self.conn.membership_epoch,
                round_key=round_key,
                composer_id=self.conn.composer_id,
                node_id=self.conn.node_id,
                total_bytes=len(payload),
                dtype=wire_dtype,
                merge="gather",
                contrib_digest=gather_digest,
            )
            first = True
            for offset in range(0, len(payload), _CHUNK):
                piece = payload[offset : offset + _CHUNK]
                if first:
                    yield pb.Frame(header=head, payload=piece)
                    first = False
                else:
                    yield pb.Frame(payload=piece)
            if first:
                yield pb.Frame(header=head, payload=b"")

        included = True
        try:
            # Partial-mode lanes cap the Contribute timeout at the caller's
            # terminality horizon: a Contribute that lands AFTER the round's
            # deadline+margin could CREATE the round late and let it commit
            # a result peers already classified as missed (a split). The
            # cap makes the drain's "not committed past horizon" reading
            # final up to the transport's own truth.
            ack = self.conn.stub.Contribute(
                frames(),
                timeout=(
                    min(self.deadline_s, float(contribute_timeout_s))
                    if allow_partial and contribute_timeout_s
                    else self.deadline_s
                ),
            )
        except grpc.RpcError as exc:
            self.conn.record("rda_gather_failures")
            if not allow_partial:
                raise TimeoutError(
                    f"backbone gather failed for {round_key}: {exc.code()}"
                ) from exc
            # UNKNOWN outcome is not a KNOWN miss: the contribution may or
            # may not have landed before the connection died. Fall through
            # to the result fetch -- the committed bytes carry the
            # contributor set, and inclusion is read off THAT (finding: an
            # RPC error classified locally double-credited included windows
            # and dropped excluded ones). If the fetch fails too, the
            # caller's exchange fails and the window error-feeds.
            included = False
            ack = None
        if ack is not None and ack.error:
            if (allow_partial or self._round_ns.startswith("-manifest-")) and "round already committed" in str(ack.error):
                # Commit-once inclusion contract: the round closed without
                # us (or a retry raced our own earlier fold -- the
                # contributor set in the result decides which). Fetch the
                # same committed bytes peers applied.
                included = False
                self.conn.record("rda_gather_late_commits")
            else:
                raise BackboneError(
                    f"backbone rejected {round_key}: {ack.error}"
                )

        # The fetch must inherit THIS lane's deadline: the default-
        # constructed collective silently reimposed 300s on callers
        # that configured longer (manifest exchange) or shorter
        # (drain fetch bounds) budgets.
        #
        # gen-20 measured terminal member of the gridlock family: the
        # slowest-starting box contributes ~100s late (compile/barrier
        # skew), gets 'already committed', and this fetch then sat in
        # NOT_READY -- the future neither completed nor failed within any
        # useful horizon, recovery never engaged (it only takes
        # failed/aged heads), and the box settled ZERO rounds from launch
        # (six gridlocks, pending == every round minted). A PROVEN-
        # committed round's bytes are fetchable NOW or never usefully:
        # patience is commit-deadline-scaled and counted from THIS point,
        # after which the typed retryable timeout fails the future so the
        # recovery worker takes the head and settles it (marker ->
        # lockstep miss; nothing durable -> horizon miss; EF re-offers
        # either way). The FIRST-contribution path (included=True) keeps
        # the full exchange deadline -- it too is bounded (_await_result
        # raises past deadline_s), so no fetch on this lane is ever
        # unbounded.
        # gen-22 belt: the WHOLE all_gather -- contribute included -- rides
        # one absolute wall bound of the exchange deadline, anchored at
        # entry. The Contribute stream already carries a gRPC timeout <=
        # deadline_s (grpc-python bounds the full stream, hung or not) and
        # the included-arm fetch anchors at `started`, so the remaining
        # hole was the proven-commit arm re-anchoring at the ack: its
        # patience is now ALSO capped by the wall remainder, so no
        # composition of contribute + fetch can exceed started +
        # deadline_s and every exchange future completes or fails inside
        # the budget the recovery ladder is sized against.
        wall_remaining_s = max(
            5.0, self.deadline_s - (time.monotonic() - started)
        )
        if included:
            fetch_deadline_s = self.deadline_s
            fetch_started = started
        else:
            _accept_s = float(
                os.environ.get(
                    "MESH_BACKBONE_GDN2C_DEADLINE_S",
                    os.environ.get("MESH_BACKBONE_ROUND_DEADLINE_S", "120"),
                )
                or 120.0
            )
            _commit_s = float(
                os.environ.get("MESH_BACKBONE_GDN2C_COMMIT_DEADLINE_S", "0")
                or 0.0
            ) or (_accept_s + min(45.0, _accept_s))
            # Margin scales like the lane's lag rule (full 60s at every
            # production commit deadline, proportional in harnesses) --
            # and the absolute wall remainder caps it (gen-22 belt).
            fetch_deadline_s = min(
                self.deadline_s,
                _commit_s + min(60.0, _commit_s),
                wall_remaining_s,
            )
            fetch_started = time.monotonic()
        collective = BackboneCollective(
            self.conn, wire_dtype=wire_dtype, deadline_s=fetch_deadline_s
        )
        try:
            blob, _included = collective._await_result(round_key, fetch_started)
        except TimeoutError as exc:
            if not included:
                self.conn.record("rda_proven_commit_fetch_timeouts")
                raise TimeoutError(
                    f"round {round_key} answered 'already committed' but "
                    f"its bytes never became fetchable within "
                    f"{fetch_deadline_s:.0f}s (commit-scaled patience); "
                    "failing the exchange so recovery classifies the head "
                    "instead of holding it forever (gen-20)"
                ) from exc
            raise
        # Decode by the SERVER's declared encoding, not by what this node
        # sent: a round's dtype is fixed by its first contributor, and a
        # mixed-version fleet (one peer widening to f32, one shipping raw
        # u8) must still parse the committed bytes correctly. Element
        # counts agree either way -- for uint8 tensors `numel` is the byte
        # count under both encodings.
        result_dtype = collective.last_result_dtype or "f32"
        gathered = decode_payload(blob, result_dtype)
        if allow_partial:
            if (
                gathered.size == 0
                or gathered.size % numel != 0
                or gathered.size > numel * len(out_list)
            ):
                raise BackboneError(
                    f"gather returned {gathered.size} elements for "
                    f"{round_key}, not a 1..{len(out_list)} multiple of "
                    f"{numel}"
                )
            contributors = gathered.size // numel
        else:
            expected = numel * len(out_list)
            if gathered.size != expected:
                raise BackboneError(
                    f"gather returned {gathered.size} elements for {round_key}, "
                    f"expected {expected} ({len(out_list)} peers x {numel})"
                )
            contributors = len(out_list)
        for index, target in enumerate(out_list[:contributors]):
            chunk = gathered[index * numel : (index + 1) * numel]
            target.copy_(
                torch.from_numpy(chunk.copy()).reshape(target.shape).to(
                    target.dtype
                )
            )
        if self._round_ns.startswith("-manifest-") and not allow_partial:
            # A transport retry may fetch a committed phase. It must contain
            # this owner's identical contribution, never an older payload.
            if not torch.equal(out_list[self._rank].cpu(), tensor.detach().cpu()):
                raise BackboneError("manifest retry differs from committed owner payload")
        self.conn.record("rda_gathers")
        self.conn.record("rda_gather_bytes", float(len(payload)))
        self.conn.record("rda_gather_seconds", time.monotonic() - started)
        self.conn.record_wire("tx", self.conn.lane_of_round(round_key), len(payload))
        return contributors, included

    def _u8_payload(self, tensor) -> bytes:
        """Packed-bytes wire for the prereduce hops -- u8 only, no widening.

        The prereduce arm exists to CUT bytes; silently widening to f32
        (the legacy non-u8 gather path) would 4x them back. A fleet whose
        relays predate the u8 dtype must not enable the arm."""
        if tensor.dtype != torch.uint8 or os.environ.get(
            "MESH_BACKBONE_GATHER_U8", "1"
        ) != "1":
            raise BackboneError(
                "the gdn2c prereduce arm requires packed uint8 payloads "
                "with MESH_BACKBONE_GATHER_U8=1"
            )
        return tensor.detach().to("cpu").contiguous().reshape(-1).numpy().tobytes()

    def _contribute_frames(self, round_key: str, payload: bytes, merge: str):
        head = pb.Header(
            run_id=self.conn.run_id,
            membership_epoch=self.conn.membership_epoch,
            round_key=round_key,
            composer_id=self.conn.composer_id,
            node_id=self.conn.node_id,
            total_bytes=len(payload),
            dtype="u8",
            merge=merge,
        )
        first = True
        for offset in range(0, len(payload), _CHUNK):
            piece = payload[offset : offset + _CHUNK]
            if first:
                yield pb.Frame(header=head, payload=piece)
                first = False
            else:
                yield pb.Frame(payload=piece)
        if first:
            yield pb.Frame(header=head, payload=b"")

    def contribute_only(
        self,
        round_tag: str,
        tensor,
        *,
        contribute_timeout_s: float | None = None,
    ) -> None:
        """Phase-1 contribute WITHOUT downloading the committed gather.

        The gdn2c prereduce arm's non-leader uplink: factors go onto the
        round, but the node fetches the leader's reduced "-pr" payload
        instead of the (N-1)-scaled gather. The ack outcome is deliberately
        NOT classified here -- inclusion is read off the committed bytes'
        contributor bitmap, never off a transport ack (acks lie). Raises on
        transport failure so the caller's exchange resolves through
        fetch/fence; "round already committed" is a normal late arrival
        (the window error-feeds) and does not raise.
        """
        payload = self._u8_payload(tensor)
        round_key = self.round_key_for_tag(round_tag)
        lane = self.conn.lane_of_round(round_key)
        try:
            ack = self.conn.stub.Contribute(
                self._contribute_frames(round_key, payload, "gather"),
                timeout=(
                    min(self.deadline_s, float(contribute_timeout_s))
                    if contribute_timeout_s
                    else self.deadline_s
                ),
            )
        except grpc.RpcError as exc:
            # The attempt's bytes went onto the socket whether or not the
            # ack arrived -- MEASURED accounting counts them (the ledger is
            # how the arm's savings are judged; undercounting failures
            # would flatter it).
            self.conn.record_wire("tx", lane, len(payload))
            self.conn.record("rda_gather_failures")
            raise TimeoutError(
                f"backbone contribute failed for {round_key}: {exc.code()}"
            ) from exc
        self.conn.record_wire("tx", lane, len(payload))
        if ack.error:
            if "round already committed" in str(ack.error):
                self.conn.record("rda_gather_late_commits")
            else:
                raise BackboneError(
                    f"backbone rejected {round_key}: {ack.error}"
                )
        self.conn.record("rda_contribute_only")

    def publish_round(
        self, round_tag: str, payload: bytes, *, timeout_s: float = 30.0
    ) -> str:
        """Commit-once single-writer publish (merge="publish").

        The gdn2c prereduce leader ships the reduced consensus through
        this; the round commits the moment the payload lands (no
        completion wait) and stays fence-arbitrable and durable like any
        gather round. Returns:
          - "committed": this call's bytes are the durable result;
          - "accepted":  folded, commit pending (cross-relay partial in
            flight) -- confirm via fetch_committed;
          - "already":   the key is terminal -- an earlier retry committed
            (fetch returns it) or a fence tombstoned it (fetch stays
            empty); fetch_committed distinguishes.
        Raises on transport failure, and LOUDLY on a relay that predates
        the publish merge mode (mixed deploy: redeploy relays with the
        prereduce build).
        """
        round_key = self.round_key_for_tag(round_tag)
        lane = self.conn.lane_of_round(round_key)
        deadline = time.monotonic() + float(timeout_s)
        _fails = 0
        while True:
            try:
                ack = self.conn.stub.Contribute(
                    self._contribute_frames(round_key, payload, "publish"),
                    timeout=max(5.0, deadline - time.monotonic()),
                )
                # Every attempt's bytes are MEASURED, retries included --
                # the wan_lanes ledger judges the arm, so failed attempts
                # must not flatter it.
                self.conn.record_wire("tx", lane, len(payload))
                break
            except grpc.RpcError as exc:
                self.conn.record_wire("tx", lane, len(payload))
                self.conn.record("publish_failures")
                _fails += 1
                if time.monotonic() >= deadline or not is_transient_rpc_error(exc):
                    raise TimeoutError(
                        f"publish transport failure for {round_key}: "
                        f"{exc.code()}"
                    ) from exc
                time.sleep(backoff_delay(_fails, remaining_s=deadline - time.monotonic()))
        if ack.error:
            if "round already committed" in str(ack.error):
                self.conn.record("publish_already_committed")
                return "already"
            if "unknown merge mode" in str(ack.error):
                raise BackboneError(
                    f"relay refused publish for {round_key}: {ack.error} "
                    "-- the relay predates the gdn2c prereduce build; "
                    "redeploy relays and trainers together"
                )
            raise BackboneError(
                f"backbone rejected publish {round_key}: {ack.error}"
            )
        self.conn.record("publishes")
        return "committed" if ack.committed else "accepted"


def topic_slot(topic: str) -> int:
    """Reserved mailbox slot for a pub/sub topic.

    Topics live in a high id range that real composers never occupy, so a
    topic can reuse the mailbox machinery (durable, ordered, cursored) without
    colliding with owner-routed expert traffic. blake2b, not hash(), because
    every node must derive the SAME slot for a topic name and Python
    randomizes str hashing per process.
    """
    import hashlib

    digest = hashlib.blake2b(topic.encode("utf-8"), digest_size=4).digest()
    return 1_000_000 + (int.from_bytes(digest, "big") % 100_000)


class BackbonePubSub:
    """Fleet coordination over the backbone -- `subscribe/publish/messages`.

    The fleet supervisor's barrier used a px gossip topic between GPU boxes.
    On this fleet those boxes CANNOT reach each other (the two same-provider
    hosts only route over private addresses, and cross-site there is no path
    at all) -- which is the entire reason the CPU backbone exists. A barrier
    that gossips peer-to-peer therefore never forms, and the fleet sits in
    `ready:[1]` vs `ready:[0,2]` forever.

    Implemented on the mailbox rather than a new RPC: a topic is a reserved
    mailbox slot that subscribers read with their own cursors and NOBODY acks,
    so every subscriber sees every message. Retention is the store's TTL,
    which suits coordination traffic -- small, frequent, and only interesting
    while fresh.
    """

    def __init__(self, connection: BackboneConnection, *, wait_ms: int = 0) -> None:
        self.conn = connection
        self.wait_ms = int(wait_ms)
        self._cursors: dict[str, int] = {}
        self._seq = 0
        # Consecutive failed polls, readable by the consumer. `messages()`
        # swallows RpcError and returns [] -- correct for the caller's control
        # flow, but it makes a dead backbone indistinguishable from a quiet
        # topic. The fleet supervisor uses this to LOG that its peers went
        # silent because polling is failing, not because they stopped beating;
        # in the 2026-08-04 incident that distinction had to be reconstructed
        # from log gaps after the fleet had already killed itself.
        self.consecutive_poll_failures = 0
        # Per-INCARNATION nonce. The dedup window is persisted by the backbone
        # store, so a bare counter restarts at 1 after every supervisor restart
        # and collides with the previous incarnation's keys: the server answers
        # `accepted=True, duplicate=True` and stores nothing. The topic then
        # freezes on the first incarnation's beats, which age past the barrier's
        # staleness bound, and the fleet never forms -- with both backbones
        # showing identical, and unchanging, mailbox counts.
        self._session = secrets.token_hex(8)

    # Consumers that ship content-addressed records (the fleet checkpoint
    # coordinator) publish the record BYTES inline on the topic when this is
    # set, pre-seeding every peer's local store -- so `Swarm.ensure_from`
    # resolves locally and no GPU box ever fetches from another GPU box.
    carries_blobs = True

    def subscribe(self, topic: str) -> bool:
        self._cursors.setdefault(topic, 0)
        return True

    def announce(self, cid: str) -> None:
        """px announces CIDs to a DHT; the backbone has none.

        Content rides the topic itself (`carries_blobs`), so there is nothing
        to advertise and nobody to advertise to -- but the checkpoint
        coordinator calls this unconditionally, and it must be a no-op rather
        than an AttributeError.
        """
        return None

    def find_providers(self, cid: str) -> list:
        """No DHT to query; content only ever rides the topic.

        `Swarm._do_fetch` re-queries providers every retry round. Raising
        here poisoned every round's `last_err` with an AttributeError and
        turned a doomed fallback into a full fetch-deadline stall (aa45
        step-256 commit). An empty answer lets the caller fail fast and
        keeps blame on the topic, where recovery actually happens.
        """
        return []

    def checkpoint_heads_put(self, key: str, record: str) -> None:
        """Dedicated, non-TTL checkpoint records; never use mailbox delivery."""
        if not key.startswith(("fleet_checkpoint:", "fleet_snapshot_active:")):
            raise ValueError("not a checkpoint head key")
        response = self.conn.stub.PutPromotionHeads(
            pb.PromotionHeadPut(run_id=self.conn.run_id, items=[
                pb.PromotionHeadItem(key=key, record_json=record)]), timeout=15.0)
        standing = {item.key: item.record_json for item in response.items}
        if standing.get(key) != record:
            raise ValueError(f"immutable checkpoint head conflict: {key}")

    def checkpoint_heads_get(self, keys: list[str]) -> list[tuple[str, str]]:
        if not keys or any(not key.startswith(("fleet_checkpoint:", "fleet_snapshot_active:")) for key in keys):
            raise ValueError("checkpoint head reads require explicit checkpoint keys")
        response = self.conn.stub.GetPromotionHeads(
            pb.PromotionHeadQuery(run_id=self.conn.run_id, keys=keys), timeout=10.0)
        return [(item.key, item.record_json) for item in response.items]

    def publish(self, topic: str, wire: str, **_ignored) -> bool:
        payload = wire.encode("utf-8") if isinstance(wire, str) else bytes(wire)
        self._seq += 1
        _idem = f"{topic}:{self.conn.composer_id}:{self._session}:{self._seq}"
        # A publisher with a signer (``sign_fn``, set by the client that owns this bus) or
        # with its member's node key (``mailbox_auth_seed`` on this object or on its
        # connection) signs the message; a relay serving learners binds the statement to
        # the composer id named.
        _signed = b""
        _sign_fn = getattr(self, "sign_fn", None)
        _seed = getattr(self, "mailbox_auth_seed", None) or getattr(self.conn, "mailbox_auth_seed", None)
        if callable(_sign_fn):
            try:
                _signed = bytes(_sign_fn(int(topic_slot(topic)), payload, _idem) or b"")
            except Exception:  # noqa: BLE001 - an unsigned beat is refused or bounded by the relay
                _signed = b""
        elif isinstance(_seed, (bytes, bytearray)) and len(_seed) == 32:
            import hashlib as _hashlib

            from mesh.runtime.backbone import mailbox_auth as _MA

            _signed = _MA.sign_member_deliver_auth(
                run_id=self.conn.run_id, composer_id=int(self.conn.composer_id),
                dest_composer=int(topic_slot(topic)), idempotency_key=_idem,
                payload_digest=_hashlib.sha256(payload).digest(), seed=bytes(_seed),
            )
        head = pb.Header(
            run_id=self.conn.run_id,
            composer_id=self.conn.composer_id,
            node_id=self.conn.node_id,
            dest_composer=topic_slot(topic),
            # Unique per message: coordination messages are NOT idempotent by
            # content -- two identical "ready" beats from the same node are
            # two distinct heartbeats and both must be visible.
            idempotency_key=_idem,
            kind="pubsub",
            total_bytes=len(payload),
            dtype="opaque",
            signed_rpc_auth=_signed,
        )
        try:
            # 10s, not 30: the supervise loop is single-threaded, so every
            # second spent waiting on a starved backbone is a second of NOT
            # heartbeating -- which is how the fleet manufactured its own
            # peer-staleness and killed itself. Better to drop one beat and
            # publish the next than to block through the staleness budget.
            ack = self.conn.stub.Deliver(
                iter([pb.Frame(header=head, payload=payload)]), timeout=10.0
            )
        except Exception as exc:  # noqa: BLE001
            # SidecarError (HTTP 502 on push) is not a grpc.RpcError.
            # Catching only RpcError let 502s kill the fleet checkpoint
            # publish path and look like a silent pubsub miss.
            self.conn.record("pubsub_publish_failures")
            logger.debug("pubsub publish failed on %s: %s", topic, exc)
            return False
        self.conn.record("pubsub_published")
        return bool(ack.accepted)

    def messages(self, topic: str):
        """Every message since this subscriber's own cursor, drained to the tail.

        Coordination consumers judge freshness on what a single call returns, so
        stopping at one `max_items` page would hand the barrier a stale prefix of
        a backlog and hide the live beats sitting behind it. Loop until the slot
        is caught up; the bound is a runaway guard, not a page size.
        """
        out: list = []
        for _ in range(_PUBSUB_MAX_DRAIN_PAGES):
            page = self._poll_once(topic)
            out.extend(page)
            if len(page) < _PUBSUB_PAGE:
                break
        if out:
            self.conn.record("pubsub_received", float(len(out)))
        return out

    def _poll_once(self, topic: str) -> list:
        """One page of new messages, advancing this subscriber's cursor."""
        slot = topic_slot(topic)
        cursor = self._cursors.get(topic, 0)
        out: list = []
        try:
            stream = self.conn.stub.Poll(
                pb.PollRequest(
                    run_id=self.conn.run_id,
                    composer_id=slot,
                    cursor=cursor,
                    max_items=_PUBSUB_PAGE,
                    wait_ms=self.wait_ms,
                    # Never ack: every subscriber must see every message, so
                    # retention is left to the store's TTL rather than to
                    # whichever reader happened to consume first.
                    ack_through=0,
                ),
                # 10s, not 60: two back-to-back 60s poll timeouts blocked the
                # supervise loop for the ENTIRE 120s staleness budget -- no
                # heartbeats out, no beats read -- on every node at once.
                timeout=10.0,
            )
            buf = b""
            seq = 0
            for chunk in stream:
                if chunk.HasField("header"):
                    buf = b""
                    seq = chunk.sequence
                buf += chunk.payload
                if chunk.last_chunk:
                    out.append(buf.decode("utf-8", errors="replace"))
                    self._cursors[topic] = max(self._cursors.get(topic, 0), seq)
                    buf = b""
        except grpc.RpcError as exc:
            self.conn.record("pubsub_poll_failures")
            self.consecutive_poll_failures += 1
            logger.debug("pubsub poll failed on %s: %s", topic, exc.code())
            # Same mid-stream loss as _drain_once (Review 2026-08-08): the
            # topic cursor already advanced for every COMPLETE message in
            # `out`; returning [] would skip them forever for this
            # subscriber. Deliver what completed -- the interrupted trailing
            # message never advanced the cursor and is refetched next poll.
            return out
        self.consecutive_poll_failures = 0
        return out
