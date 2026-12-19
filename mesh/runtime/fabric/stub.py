"""gRPC-shaped stub that speaks fabric envelopes.

BackboneCollective / ExpertMesh / RDA keep their call sites. Only the
bytes' path changes: put+push the payload, gossip the header, pull the
result. Trainers still never listen.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import json
import logging
import os
import threading
import time

import grpc

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.fabric.bus import Bus
from mesh.runtime.fabric.channels import peer_for_channel, route_block_push
from mesh.runtime.fabric.planes import Plane
from mesh.runtime.fabric.protocol import Envelope, Kind

logger = logging.getLogger("fabric.stub")


def contribute_idem(round_key: str) -> str:
    return f"c:{round_key}"


def fetch_idem(round_key: str) -> str:
    return f"f:{round_key}"


def partial_idem(round_key: str) -> str:
    return f"p:{round_key or 'partial'}"


class FabricRpcError(grpc.RpcError):
    """Same except-path as gRPC so ship/retry loops keep working."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self._message = message

    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return self._message


def resolve_fabric_peer(endpoint: str) -> str:
    """Map a configured logical key to a libp2p peer id (B3.2.4).

    MESH_FABRIC_PEERS matches the full key, or a host key as a ``host:``
    prefix. Address substrings are not selectors. A value that already
    looks like a PeerId (``12...``) is returned as itself. Region suffixes
    read MESH_FABRIC_SYNCER_PEER_<REGION> and nothing else: an unset region
    resolves to empty so the caller keeps its own dial string.
    [DECISION] No baked-in PeerId. relay_a and relay_b use the same env form as
    relay_d, relay_c, and relay_m.
    """
    raw = os.environ.get("MESH_FABRIC_PEERS", "")
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if "=" not in chunk:
            continue
        logical, peer = chunk.split("=", 1)
        logical = logical.strip()
        peer = peer.strip()
        if not logical or not peer:
            continue
        if endpoint == logical or endpoint.startswith(logical + ":"):
            return peer
    if endpoint.startswith("12"):
        return endpoint
    for region in ("relay_d", "relay_c", "relay_a", "relay_b", "relay_m"):
        if endpoint.endswith(region):
            return os.environ.get(f"MESH_FABRIC_SYNCER_PEER_{region.upper()}", "").strip()
    return ""


def _header_and_payload(frames) -> tuple:
    header = None
    chunks: list[bytes] = []
    for frame in frames:
        if frame.HasField("header"):
            header = frame.header
        if frame.payload:
            chunks.append(frame.payload)
    if header is None:
        raise FabricRpcError("stream carried no header")
    return header, b"".join(chunks)


class _ThreadFuture:
    """gRPC-shaped ``Method.future()`` so fabric Deliver is non-blocking."""

    def __init__(self, fn) -> None:
        self._err: BaseException | None = None
        self._val = None
        self._done = threading.Event()

        def _run() -> None:
            try:
                self._val = fn()
            except BaseException as exc:  # noqa: BLE001
                self._err = exc
            self._done.set()

        _mesh_threads.Thread(target=_run, daemon=True, name="fabric-rpc").start()

    def done(self) -> bool:
        return self._done.is_set()

    def result(self, timeout=None):
        if not self._done.wait(timeout):
            raise TimeoutError("fabric rpc future timed out")
        if self._err is not None:
            raise self._err
        return self._val


class _BoundRpc:
    """``stub.Deliver(...)`` plus ``stub.Deliver.future(...)`` like grpc."""

    def __init__(self, fn) -> None:
        self._fn = fn

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def future(self, *args, **kwargs) -> _ThreadFuture:
        return _ThreadFuture(lambda: self._fn(*args, **kwargs))


class FabricStub:
    """Subset of ``BackboneStub`` used by the trainer client."""

    def __init__(self, bus: Bus, *, dest_peer: str | None = None) -> None:
        self.bus = bus
        self._dest_peer = dest_peer
        # gRPC stubs expose Method.future(); the evidence window pump
        # calls Deliver.future. A raw function has no .future -- aa15
        # logged AttributeError("'function' object has no attribute
        # 'future'") on every expert/state publish (~2900 requeues/box).
        self.Deliver = _BoundRpc(self._deliver)
        self.Contribute = _BoundRpc(self._contribute)

    def _syncer(self, channel: str | None = None) -> str:
        # Plane homes (MESH_FABRIC_CHANNEL_PEERS) win over a pinned dest
        # so Contribute/Fetch/Deliver of different families do not share
        # one gather. Unset mapping falls through to dest_peer / preferred.
        if channel:
            mapped = peer_for_channel(channel)
            if mapped:
                return resolve_fabric_peer(mapped) or mapped
        if self._dest_peer:
            resolved = resolve_fabric_peer(self._dest_peer) or self._dest_peer
            return resolved
        return self.bus.preferred_syncer()

    def _rpc(
        self,
        kind: Kind,
        payload: bytes,
        *,
        plane: Plane,
        timeout: float,
        contrib_digest: bytes = b"",
        idem: str = "",
        expect: Kind,
        channel: str | None = None,
        dest: str | None = None,
        resend: bool = True,
    ) -> Envelope:
        dest = dest or self._syncer(channel)
        env = Envelope(
            plane=plane,
            kind=kind,
            src_peer=self.bus.peer_id,
            dst_peer=dest,
            roster_epoch=0,
            payload=payload,
            contrib_digest=contrib_digest,
            idempotency_key=idem,
        )
        # REQUEST-RESPONSE LANE FIRST (2026-08-25, ae86-ae88 boot deaths):
        # the aa32 verdict named RPC-over-gossip as a root cause, and the
        # Aug-24 rework scaffolded the full stream lane -- sidecar.rpc on
        # the client, GET /rpc_inbox + rpc_id + sidecar.rpc_reply on the
        # syncer -- but the send-side switch was never thrown: bus.rpc()
        # had ZERO callers, so every control RPC still rode gossip. On
        # freshly restarted daemons the relay->trainer gossip reply path
        # simply never delivered (requests arrived, replies vanished; 180s
        # budgets exhausted), killing three generations at Health. The
        # stream lane rides the established daemon connections directly --
        # no topic mesh involved. Gossip retransmit below stays as the
        # fallback, so a failed stream attempt degrades to exactly the
        # old behavior.
        # Default OFF (2026-08-25): the deployed Aug-22 pxp2p daemon's
        # /rpc lane 504s even relay-to-relay (its rust source predates
        # the lane; the binary's half-implementation was never proven).
        # A failed rr attempt burns the caller's full timeout before the
        # gossip fallback, so rr must be opt-in until a daemon build
        # actually answers it.
        _rr = (
            os.environ.get("MESH_FABRIC_RPC_RR", "0") == "1"
            and getattr(self.bus, "sidecar", None) is not None
        )
        if _rr:
            try:
                reply = self.bus.rpc(
                    env, timeout=float(timeout), channel=channel
                )
            except Exception as exc:  # noqa: BLE001 - lane fallback
                logger.warning(
                    "rr rpc failed kind=%s idem=%s dest=%s: %s "
                    "(falling back to gossip retransmit)",
                    kind.value,
                    idem,
                    dest[-12:] if dest else "",
                    exc,
                )
            else:
                if reply is not None and reply.kind is expect:
                    return reply
                logger.warning(
                    "rr rpc unexpected reply kind=%s (want %s) idem=%s "
                    "(falling back to gossip retransmit)",
                    getattr(getattr(reply, "kind", None), "value", None),
                    expect.value,
                    idem,
                )
        # Gossip is fire-once and drop-oldest. Retransmit the same
        # idempotent envelope until the deadline so one lost 1 KB
        # publish is not a 300 s timeout (F1-interim). Two hard-won
        # constraints:
        #   - a publish FAILURE (InsufficientPeers on a cold mesh, a
        #     sidecar hiccup) is exactly the lost-message case this loop
        #     exists for -- it must never raise out of the RPC, the next
        #     resend IS the retry;
        #   - the cadence backs off exponentially or a 300 s Fetch fires
        #     ~150 duplicate envelopes, each one a full server-side
        #     execution on the relay pump.
        # Poll is a standing long-poll. Mid-wait resend of 32 composer
        # Polls filled gossipsub send queues (ae42 n0 → relay_m
        # AllQueuesFull) so Relora Deliver never reached relay_c.
        resend_s = float(os.environ.get("MESH_FABRIC_RPC_RESEND_S", "2") or 2)
        resend_s = max(0.25, resend_s)
        resend_cap_s = max(
            resend_s,
            float(os.environ.get("MESH_FABRIC_RPC_RESEND_CAP_S", "30") or 30),
        )
        deadline = time.monotonic() + float(timeout)
        interval = resend_s if resend else max(float(timeout), resend_s)
        next_send = 0.0
        send_errors = 0
        # PRODUCTION reply fencing (B3+ P0 fix): expected peer + nonce +
        # send-time session epoch on EVERY wait — the optional-kwargs form
        # left this path unfenced, so a wrong-peer or old-session
        # look-alike could satisfy the RPC. A session-epoch abort returns
        # None fast and the loop retransmits: retry, not failure.
        sent_epoch = self.bus.session_epoch
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_send:
                try:
                    self.bus.send(env)
                except Exception as exc:  # noqa: BLE001 - transient by contract
                    send_errors += 1
                    if send_errors == 1:
                        logger.warning(
                            "rpc publish failed kind=%s idem=%s: %s "
                            "(retransmitting until deadline)",
                            kind.value,
                            idem,
                            exc,
                        )
                next_send = now + interval
                interval = min(interval * 2.0, resend_cap_s)
            remaining = max(0.01, deadline - now)
            epoch_now = self.bus.session_epoch
            if epoch_now != sent_epoch:
                # Transport session died mid-RPC; the request may be gone
                # with it. Re-arm the fence and retransmit immediately.
                sent_epoch = epoch_now
                next_send = 0.0
                continue
            reply = self.bus.wait(
                lambda e, exp=expect, key=idem: e.kind is exp
                and (not key or e.idempotency_key == key),
                timeout_s=min(max(0.05, next_send - now), remaining),
                poll_s=0.005,
                expect_peer=dest or None,
                nonce=idem or None,
                session_epoch=sent_epoch,
            )
            if reply is not None:
                return reply
        raise FabricRpcError(
            f"{kind.value} timed out after {timeout:.1f}s"
            + (f" ({send_errors} publish failures)" if send_errors else "")
        )

    def Register(self, request, timeout=30.0, dest=None):
        reply = self._rpc(
            Kind.JOIN,
            request.SerializeToString(),
            plane=Plane.MEMBERSHIP,
            timeout=timeout,
            idem=(
                f"reg:{request.run_id}:{request.composer_id}"
                + (f":{dest[-12:]}:{time.time_ns()}" if dest else "")
            ),
            expect=Kind.VIEW,
            channel=None if dest else "ctl",
            dest=dest,
        )
        return pb.MembershipResponse.FromString(reply.payload)

    def _push_retry(
        self,
        dest: str,
        cid: str,
        payload: bytes,
        *,
        channel: str | None = None,
        owner: int | None = None,
    ) -> None:
        attempts = max(1, int(os.environ.get("MESH_PX_PUSH_RETRIES", "3") or 3))
        push_timeout = float(os.environ.get("MESH_PX_PUSH_TIMEOUT_S", "25") or 25)
        last: BaseException | None = None
        for attempt in range(attempts):
            try:
                self.bus.push(
                    dest, cid, payload, channel=channel, owner=owner,
                    timeout=push_timeout,
                )
                return
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(0.15 * (attempt + 1))
        assert last is not None
        raise last

    def _route_header(self, header) -> tuple[str, int | None]:
        return route_block_push(
            kind=getattr(header, "kind", "") or "",
            dest_composer=getattr(header, "dest_composer", None),
            composer_id=getattr(header, "composer_id", None),
            merge=getattr(header, "merge", "") or "",
            round_key=getattr(header, "round_key", "") or "",
        )

    def _contribute(self, frames, timeout=300.0):
        header, payload = _header_and_payload(frames)
        # Fence / empty contributions are header-only. Pushing a 0-byte
        # cid to the syncer hung the relay_c box (INV-2 fetch path) and
        # burned the 30s fence probe.
        ch, owner = self._route_header(header)
        if payload:
            cid = self.bus.put(payload)
            dest = self._syncer(ch)
            self._push_retry(dest, cid, payload, channel=ch, owner=owner)
        else:
            cid = ""
        body = json.dumps(
            {
                "header_hex": header.SerializeToString().hex(),
                "cid": cid,
            },
            separators=(",", ":"),
        ).encode()
        reply = self._rpc(
            Kind.CONTRIBUTE,
            body,
            plane=Plane.COLLECTIVE,
            timeout=timeout,
            contrib_digest=bytes(header.contrib_digest or b""),
            # MUST NOT share idem with FetchResult: both expect Kind.RESULT
            # on the same plane. Live aa13 parsed Fetch JSON as ContributeAck
            # ("Wire format was corrupt") and Fetch never saw READY.
            idem=contribute_idem(header.round_key),
            expect=Kind.RESULT,
            channel=ch,
        )
        return pb.ContributeAck.FromString(reply.payload)

    def FetchResult(self, request, timeout=300.0):
        ch, _ = route_block_push(round_key=getattr(request, "round_key", "") or "")
        reply = self._rpc(
            Kind.FETCH,
            request.SerializeToString(),
            plane=Plane.COLLECTIVE,
            timeout=timeout,
            idem=fetch_idem(request.round_key),
            expect=Kind.RESULT,
            channel=ch,
        )
        try:
            meta = json.loads(reply.payload.decode())
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise FabricRpcError(
                f"fetch result not json key={request.round_key}: {exc}"
            ) from exc
        status = int(meta.get("status", pb.ResultChunk.NOT_READY))
        if status != pb.ResultChunk.READY:
            yield pb.ResultChunk(status=status)
            return
        blob = self.bus.get(meta["cid"], peer=reply.src_peer, channel=ch)
        header = pb.Header()
        if meta.get("header_hex"):
            header = pb.Header.FromString(bytes.fromhex(meta["header_hex"]))
        included = bytes.fromhex(meta["included_digests"]) if meta.get("included_digests") else b""
        chunk = 4 * 1024 * 1024
        first = True
        if not blob:
            yield pb.ResultChunk(
                header=header,
                payload=b"",
                status=pb.ResultChunk.READY,
                included_digests=included,
            )
            return
        for offset in range(0, len(blob), chunk):
            piece = blob[offset : offset + chunk]
            if first:
                yield pb.ResultChunk(
                    header=header,
                    payload=piece,
                    status=pb.ResultChunk.READY,
                    included_digests=included,
                )
                first = False
            else:
                yield pb.ResultChunk(payload=piece)

    def _deliver(self, frames, timeout=120.0):
        header, payload = _header_and_payload(frames)
        cid = self.bus.put(payload)
        ch, owner = self._route_header(header)
        dest = self._syncer(ch)
        self._push_retry(dest, cid, payload, channel=ch, owner=owner)
        body = json.dumps(
            {
                "header_hex": header.SerializeToString().hex(),
                "cid": cid,
            },
            separators=(",", ":"),
        ).encode()
        reply = self._rpc(
            Kind.EVIDENCE if header.kind != "state" else Kind.STATE,
            body,
            plane=Plane.EXPERT if header.kind != "state" else Plane.CHECKPOINT,
            timeout=timeout,
            idem=header.idempotency_key or header.kind,
            expect=Kind.RESULT,
            channel=ch,
        )
        return pb.DeliverAck.FromString(reply.payload)

    def Poll(self, request, timeout=30.0):
        from mesh.runtime.fabric.channels import poll_channel

        channel = poll_channel(int(getattr(request, "composer_id", 0) or 0))
        reply = self._rpc(
            Kind.FETCH,
            request.SerializeToString(),
            plane=Plane.EXPERT,
            timeout=timeout,
            channel=channel,
            # Stable across retries so gossipsub can drop duplicates.
            # time.ns here (ae36-ae40) made every Poll a unique flood and
            # filled trainer send queues (n0 ``Send Queue full`` → Relora
            # Poll never reached relay_c, nodes=1/4). composer_id is unique
            # per rank; mux waiters are per-process so ranks cannot steal.
            idem=f"poll:{int(request.composer_id)}:{int(request.cursor or 0)}",
            expect=Kind.RESULT,
            resend=False,
        )
        # Adapter returns CAS refs (cid) or tiny inline hex. Legacy
        # replies were a list of hex-encoded PollItem protos.
        if not reply.payload:
            return iter(())
        meta = json.loads(reply.payload.decode())
        from mesh.runtime.fabric.channels import owner_index

        owner = owner_index(int(getattr(request, "composer_id", 0) or 0))
        fetch_channel = poll_channel(
            int(getattr(request, "composer_id", 0) or 0)
        )
        raw_items = list(meta.get("items") or ())
        cid_jobs: list[tuple[int, str]] = []
        parsed: list[tuple] = []
        for idx, raw in enumerate(raw_items):
            if isinstance(raw, str):
                parsed.append(("legacy", pb.PollItem.FromString(bytes.fromhex(raw))))
                continue
            header = pb.Header()
            if raw.get("header_hex"):
                header = pb.Header.FromString(bytes.fromhex(raw["header_hex"]))
            if raw.get("inline") is not None:
                parsed.append(
                    (
                        "ready",
                        header,
                        bytes.fromhex(raw["inline"]),
                        int(raw.get("seq") or 0),
                        bool(raw.get("last", True)),
                    )
                )
            elif raw.get("cid"):
                parsed.append(("cid", header, raw["cid"], int(raw.get("seq") or 0), bool(raw.get("last", True))))
                cid_jobs.append((idx, raw["cid"]))
            else:
                parsed.append(("ready", header, b"", int(raw.get("seq") or 0), bool(raw.get("last", True))))
        blobs: dict[int, bytes] = {}
        if cid_jobs:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            workers = min(
                int(os.environ.get("MESH_FABRIC_POLL_FETCH_WORKERS", "16") or 16),
                len(cid_jobs),
            )
            with _mesh_threads.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(
                        self.bus.get,
                        cid,
                        reply.src_peer,
                        channel=fetch_channel,
                        owner=owner if fetch_channel == "owner" else None,
                    ): i
                    for i, cid in cid_jobs
                }
                for fut in as_completed(futs):
                    idx = futs[fut]
                    try:
                        blobs[idx] = fut.result()
                    except Exception:
                        blobs[idx] = None
        items = []
        for idx, entry in enumerate(parsed):
            if entry[0] == "legacy":
                items.append(entry[1])
                continue
            if entry[0] == "cid":
                _, header, _cid, seq, last = entry
                payload = blobs.get(idx)
                if payload is None:
                    # CID 404 / timeout: do not ACK an empty item or the
                    # cursor jumps past the only copy (aa31 A FileNotFound).
                    break
            else:
                _, header, payload, seq, last = entry
            items.append(
                pb.PollItem(
                    header=header,
                    payload=payload,
                    sequence=seq,
                    last_chunk=last,
                )
            )
        return iter(items)

    def Health(self, request, timeout=30.0, channel=None):
        # Eight ranks used to share one idem="health" waiter and one
        # sidecar drain. After the mux fix they still must not fail the
        # launch if a single discover gossip is lost: Health is liveness
        # after Register, not a capability probe.
        # CSRDA digest handshake must dest the ckpt home (channel="ckpt");
        # default ctl is Relay_d membership/GDN2C.
        try:
            reply = self._rpc(
                Kind.DISCOVER,
                request.SerializeToString(),
                plane=Plane.DISCOVERY,
                timeout=max(8.0, float(timeout)),
                idem=f"health:{id(self)}:{int(time.time() * 1000)}",
                expect=Kind.VIEW,
                channel=channel or "ctl",
            )
            return pb.HealthResponse.FromString(reply.payload)
        except FabricRpcError:
            # Empty healthy=True hid a dead syncer and CSRDA latched
            # "no topology digest" as a fatal. Health is liveness: if the
            # syncer did not answer, say so.
            raise

    def Barrier(self, request, timeout=120.0):
        reply = self._rpc(
            Kind.VIEW,
            request.SerializeToString(),
            plane=Plane.MEMBERSHIP,
            timeout=timeout,
            idem=request.barrier_key,
            expect=Kind.VIEW,
            channel="ctl",
        )
        return pb.BarrierResponse.FromString(reply.payload)

    def ExchangePartial(self, frames, timeout=120.0):
        header, payload = _header_and_payload(frames)
        cid = self.bus.put(payload)
        ch, owner = self._route_header(header)
        dest = self._syncer(ch)
        self._push_retry(dest, cid, payload, channel=ch, owner=owner)
        body = json.dumps(
            {
                "header_hex": header.SerializeToString().hex(),
                "cid": cid,
            },
            separators=(",", ":"),
        ).encode()
        reply = self._rpc(
            Kind.PARTIAL,
            body,
            plane=Plane.COLLECTIVE,
            timeout=timeout,
            idem=partial_idem(header.round_key),
            expect=Kind.RESULT,
            channel=ch,
        )
        return pb.PartialAck.FromString(reply.payload)

    def RelayDeliver(self, frames, timeout=120.0):
        header, payload = _header_and_payload(frames)
        cid = self.bus.put(payload)
        ch, owner = self._route_header(header)
        dest = self._syncer(ch)
        self._push_retry(dest, cid, payload, channel=ch, owner=owner)
        body = json.dumps(
            {
                "header_hex": header.SerializeToString().hex(),
                "cid": cid,
            },
            separators=(",", ":"),
        ).encode()
        reply = self._rpc(
            Kind.RELAY,
            body,
            plane=Plane.EXPERT if header.kind != "state" else Plane.CHECKPOINT,
            timeout=timeout,
            idem=header.idempotency_key or f"relay:{header.kind}:{header.dest_composer}",
            expect=Kind.RESULT,
            channel=ch,
        )
        return pb.DeliverAck.FromString(reply.payload)
