"""Syncer-side: fabric envelopes in, existing BackboneServicer out.

The merge math, deadlines, csrda, mailbox and inclusion contract stay
in server.py. This adapter is the WAN boundary. It never asks a
trainer to accept a connection.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.fabric.bus import Bus
from mesh.runtime.fabric.membership import MembershipLog
from mesh.runtime.fabric.planes import Plane
from mesh.runtime.fabric.protocol import Envelope, Kind

logger = logging.getLogger("fabric.adapter")

_rpc_reply = threading.local()


class FakeContext:
    def __init__(self, peer: str = "fabric") -> None:
        self._peer = peer

    def peer(self) -> str:
        return self._peer

    def is_active(self) -> bool:
        return True

    def time_remaining(self) -> float:
        # Outward ladder: this is the servicer-side view of the caller's
        # remaining budget. 30s sat under 45-180s sidecar HTTP and under
        # 180s libp2p, so Contribute/Fetch kept working after the caller
        # had given up. Env is the single knob; default tracks the ctl
        # HTTP budget.
        return float(os.environ.get("MESH_FABRIC_CTX_DEADLINE_S", "120") or 120)

    def abort(self, _code, details) -> None:
        raise RuntimeError(details)

    def set_code(self, *_a) -> None:
        return None

    def set_details(self, *_a) -> None:
        return None


class ServicerAdapter:
    def __init__(
        self,
        bus: Bus,
        servicer,
        *,
        membership: MembershipLog | None = None,
    ) -> None:
        self.bus = bus
        self.servicer = servicer
        self.membership = membership
        # Fetch/Barrier/Deliver used to run inline on the only pump
        # thread and parked it for 2-15s (aa14: Contribute UNAVAILABLE
        # and Fetch 300s while Relay_d had already committed). Dispatch
        # so a parked Fetch cannot stall a Contribute. workers<=1 keeps
        # the old inline path for tight unit tests.
        workers = int(os.environ.get("MESH_FABRIC_PUMP_WORKERS", "8") or 8)
        self._workers = max(0, workers)
        self._pool = (
            _mesh_threads.ThreadPoolExecutor(
                max_workers=self._workers, thread_name_prefix="fabric-pump"
            )
            if self._workers > 1
            else None
        )
        # Result delivery is pull (F2): the relay stores the CID and
        # the trainer fetches it. Relay-initiated push to INV-2 boxes
        # is how Relay_m logged 15,380 "fetch result push failed" and
        # how the 12-fail/60s blacklist silenced live A/B. No blacklist,
        # no push of Fetch/Poll payloads.
        #
        # Clients retransmit RPC envelopes until their deadline
        # (F1-interim). Executing every duplicate would multiply pump
        # load exactly when the relay is slow, so an idem that is
        # ALREADY EXECUTING is dropped -- its eventual RESULT satisfies
        # the retransmitter. A duplicate arriving after completion
        # re-executes (idempotent semantics, unchanged).
        self._inflight_idems: set[tuple] = set()
        self._inflight_lock = threading.Lock()
        # Dedicated FetchResult waiters. Parked long-polls must not occupy
        # the Contribute pump (aa14). INV-2: the trainer dials; we hold
        # the RPC until READY or wait_ms. Never push to a trainer.
        fetch_waiters = int(os.environ.get("MESH_FABRIC_FETCH_WAITERS", "32") or 32)
        self._fetch_waiters = max(0, fetch_waiters)
        self._fetch_pool = (
            _mesh_threads.ThreadPoolExecutor(
                max_workers=self._fetch_waiters,
                thread_name_prefix="fabric-fetch",
            )
            if self._workers > 1 and self._fetch_waiters > 0
            else None
        )

    def shutdown(self, wait: bool = False) -> None:
        for pool in (self._pool, getattr(self, "_fetch_pool", None)):
            if pool is not None:
                pool.shutdown(wait=wait, cancel_futures=not wait)

    def pump(self, *, max_messages: int = 64) -> int:
        handled = 0
        self.bus.drain()
        while handled < max_messages:
            env = self.bus.recv()
            if env is None:
                break
            self._dispatch(env)
            handled += 1
        # rr lane OFF (the default): NEVER touch /rpc_inbox. The deployed
        # Aug-22 daemon half-implements the endpoint -- it accepts the GET
        # and can hold it for the FULL client timeout without answering.
        # With wait_ms=1000 on a quiet cycle this froze relay_c's ENTIRE
        # pump (MainThread is the only pump loop) inside a blocking
        # urlopen while 138k gossip envelopes backed up unprocessed: the
        # ae89 evidence-lane deadness, and retroactively the ae86-ae88
        # Health non-answers (relay_d/relay_m only dodged it because
        # their planes were never quiet). Poll the rr inbox ONLY when the
        # rr lane is actually enabled end-to-end.
        if os.environ.get("MESH_FABRIC_RPC_RR", "0") != "1":
            return handled
        wait_ms = 0
        if handled == 0:
            wait_ms = int(
                os.environ.get("MESH_FABRIC_RPC_INBOX_WAIT_MS", "1000") or 0
            )
        handled += self._pump_rpc(wait_ms=wait_ms)
        return handled

    def _pump_rpc(self, *, wait_ms: int = 0) -> int:
        sidecar = getattr(self.bus, "sidecar", None)
        if sidecar is None or not callable(getattr(sidecar, "rpc_inbox", None)):
            return 0
        try:
            items = sidecar.rpc_inbox(wait_ms=max(0, int(wait_ms or 0)))
        except Exception:  # noqa: BLE001
            return 0
        n = 0
        for item in items or ():
            raw = item.get("data") if isinstance(item, dict) else None
            rpc_id = int(item.get("id") or 0) if isinstance(item, dict) else 0
            if not raw or rpc_id <= 0:
                continue
            try:
                env = Envelope.decode(raw)
            except Exception:
                logger.exception("rpc_inbox decode failed id=%s", rpc_id)
                continue
            src = str(item.get("from") or "")
            if src and not env.src_peer:
                env = Envelope(
                    plane=env.plane,
                    kind=env.kind,
                    src_peer=src,
                    dst_peer=env.dst_peer,
                    roster_epoch=env.roster_epoch,
                    payload=env.payload,
                    contrib_digest=env.contrib_digest,
                    idempotency_key=env.idempotency_key,
                )
            self._dispatch_rpc(env, rpc_id)
            n += 1
        return n

    def _dispatch_rpc(self, envelope: Envelope, rpc_id: int) -> None:
        self._dispatch(envelope, rpc_id=rpc_id)

    def _dispatch(self, envelope: Envelope, rpc_id: int | None = None) -> None:
        key: tuple | None = None
        if envelope.idempotency_key:
            key = (
                envelope.kind,
                envelope.idempotency_key,
                envelope.src_peer,
            )
            with self._inflight_lock:
                if key in self._inflight_idems:
                    return
                self._inflight_idems.add(key)
        if self._pool is None:
            exc: BaseException | None = None
            if rpc_id is not None:
                _rpc_reply.id = rpc_id
            try:
                self.handle(envelope)
            except Exception as err:  # noqa: BLE001
                exc = err
            finally:
                try:
                    if exc is not None:
                        logger.exception(
                            "fabric handle failed kind=%s plane=%s",
                            getattr(envelope.kind, "value", envelope.kind),
                            getattr(envelope.plane, "value", envelope.plane),
                            exc_info=exc,
                        )
                        self._nack(envelope, exc)
                    if key is not None:
                        with self._inflight_lock:
                            self._inflight_idems.discard(key)
                finally:
                    if rpc_id is not None:
                        _rpc_reply.id = None
            return

        def _run(
            env: Envelope = envelope,
            k: tuple | None = key,
            rid: int | None = rpc_id,
        ) -> None:
            err: BaseException | None = None
            if rid is not None:
                _rpc_reply.id = rid
            try:
                self.handle(env)
            except Exception as exc:  # noqa: BLE001
                err = exc
            finally:
                try:
                    if err is not None:
                        logger.exception(
                            "fabric handle failed kind=%s plane=%s",
                            getattr(env.kind, "value", env.kind),
                            getattr(env.plane, "value", env.plane),
                            exc_info=err,
                        )
                        self._nack(env, err)
                    if k is not None:
                        with self._inflight_lock:
                            self._inflight_idems.discard(k)
                finally:
                    if rid is not None:
                        _rpc_reply.id = None

        pool = self._pool
        # FetchResult (collective) AND Poll (expert) are trainer-initiated
        # long-polls. Both park on the dedicated waiter pool so Contribute
        # stays free. Gossip flood of 50ms empty Polls filled send queues
        # (ae42 n0 Send Queue full → relay_c owner silent → Relora 1/4).
        if envelope.kind is Kind.FETCH and self._fetch_pool is not None:
            pool = self._fetch_pool
        pool.submit(_run)

    def handle(self, envelope: Envelope) -> None:
        ctx = FakeContext(envelope.src_peer)
        if envelope.kind is Kind.JOIN:
            logger.info(
                "join from %s idem=%s",
                envelope.src_peer,
                envelope.idempotency_key,
            )
            self._register(envelope, ctx)
            return
        if envelope.kind is Kind.CONTRIBUTE:
            self._contribute(envelope, ctx)
            return
        if envelope.kind is Kind.FETCH and envelope.plane is Plane.COLLECTIVE:
            self._fetch_result(envelope, ctx)
            return
        if envelope.kind is Kind.FETCH and envelope.plane is Plane.EXPERT:
            self._poll(envelope, ctx)
            return
        if envelope.kind in (Kind.EVIDENCE, Kind.STATE):
            self._deliver(envelope, ctx)
            return
        if envelope.kind is Kind.DISCOVER:
            self._health(envelope, ctx)
            return
        if envelope.kind is Kind.VIEW and envelope.plane is Plane.MEMBERSHIP:
            self._barrier(envelope, ctx)
            return
        if envelope.kind is Kind.PARTIAL:
            self._exchange_partial(envelope, ctx)
            return
        if envelope.kind is Kind.RELAY:
            self._relay_deliver(envelope, ctx)
            return
        if envelope.kind is Kind.LEAVE:
            self._leave(envelope)
            return
        if envelope.kind is Kind.HEARTBEAT:
            return

    def _nack(self, envelope: Envelope, exc: BaseException) -> None:
        """Always ACK a failed handle. Silence became Register DEADLINE
        (ae33/ae34) and Fetch StatusCode.UNKNOWN on the gRPC leftover
        (ae35): the client waited out the RPC budget with no RESULT."""
        msg = f"{type(exc).__name__}: {exc}"[:240]
        try:
            if envelope.kind is Kind.JOIN:
                self._reply(
                    envelope,
                    Kind.VIEW,
                    pb.MembershipResponse(accepted=False, error=msg).SerializeToString(),
                )
                return
            if envelope.kind is Kind.FETCH:
                self._reply(
                    envelope,
                    Kind.RESULT,
                    json.dumps(
                        {
                            "status": int(pb.ResultChunk.NOT_READY),
                            "error": msg,
                        }
                    ).encode(),
                )
                return
            if envelope.kind in (Kind.EVIDENCE, Kind.STATE):
                self._reply(
                    envelope,
                    Kind.RESULT,
                    pb.DeliverAck(accepted=False, error=msg).SerializeToString(),
                )
                return
            if envelope.kind in (
                Kind.CONTRIBUTE,
                Kind.PARTIAL,
                Kind.RELAY,
            ):
                self._reply(
                    envelope,
                    Kind.RESULT,
                    pb.ContributeAck(error=msg).SerializeToString(),
                )
        except Exception:
            logger.exception(
                "nack failed kind=%s",
                getattr(envelope.kind, "value", envelope.kind),
            )

    def _reply(
        self,
        envelope: Envelope,
        kind: Kind,
        payload: bytes,
        *,
        plane: Plane | None = None,
        idem: str = "",
    ) -> None:
        reply = Envelope(
            plane=plane or envelope.plane,
            kind=kind,
            src_peer=self.bus.peer_id,
            dst_peer=envelope.src_peer,
            roster_epoch=envelope.roster_epoch,
            payload=payload,
            idempotency_key=idem or envelope.idempotency_key,
        )
        rpc_id = getattr(_rpc_reply, "id", None)
        sidecar = getattr(self.bus, "sidecar", None)
        if rpc_id is not None and sidecar is not None:
            sidecar.rpc_reply(int(rpc_id), reply.encode())
            return
        self.bus.send(reply)

    def _register(self, envelope: Envelope, ctx: FakeContext) -> None:
        request = pb.MembershipRequest.FromString(envelope.payload)
        from mesh.runtime.fleet_generation import live_fleet_generation

        live_gen = live_fleet_generation()
        if live_gen and live_gen not in (request.run_id or ""):
            # ae36: zombie JOINs from dead gens (ab12/ad06/ae36) filled
            # relay_d's membership topic; live JOIN sat behind them and
            # the trainer 60s Register timed out (relay_d logged the
            # envelopes minutes later). NACK stale gens immediately.
            self._reply(
                envelope,
                Kind.VIEW,
                pb.MembershipResponse(
                    accepted=False, error="stale_generation"
                ).SerializeToString(),
            )
            return
        ack = self.servicer.Register(request, ctx)
        if self.membership is not None and ack.accepted:
            from mesh.runtime.fabric.identity import NodeIdentity, Role

            ident = NodeIdentity(
                node_id=int(request.node_id),
                peer_id=envelope.src_peer,
                role=Role.TRAINER,
                region=request.region or "",
                composers=(int(request.composer_id),),
                weight=float(request.weight or 1.0),
            )
            if not self.membership.visible(ident.peer_id):
                try:
                    self.membership.request_join(ident)
                except Exception:
                    pass
        self._reply(envelope, Kind.VIEW, ack.SerializeToString())

    def _contribute(self, envelope: Envelope, ctx: FakeContext) -> None:
        body = json.loads(envelope.payload.decode())
        header = pb.Header.FromString(bytes.fromhex(body["header_hex"]))
        # Fence carries no blob. Never fetch from the trainer (INV-2): a
        # missing cid used to hang pump() on sidecar.fetch for up to 600s
        # and the relay_c syncer went silent.
        if (header.merge or "") == "fence":
            payload = b""
        else:
            payload = self._local_blob_wait(body["cid"])
            if payload is None:
                ack = pb.ContributeAck(
                    error=f"blob not local: {body.get('cid', '')}"
                )
                self._reply(
                    envelope,
                    Kind.RESULT,
                    ack.SerializeToString(),
                )
                return
        frames = [pb.Frame(header=header, payload=payload)]
        ack = self.servicer.Contribute(iter(frames), ctx)
        # Echo the request idem (c:{round}). Overwriting with the raw
        # round_key made Contribute and Fetch replies indistinguishable.
        self._reply(
            envelope,
            Kind.RESULT,
            ack.SerializeToString(),
        )

    def _local_blob(self, cid: str) -> bytes:
        """Never pull a blob from a trainer (INV-2).

        SidecarBus.get() falls through to sidecar.fetch(peer=src), which
        hung the relay_c pump for minutes. In-process tests have no
        sidecar and keep the shared blob store.
        """
        sidecar = getattr(self.bus, "sidecar", None)
        if sidecar is not None:
            return sidecar.get_local(cid)
        return self.bus.get(cid)

    def _local_blob_wait(self, cid: str, *, attempts: int | None = None) -> bytes | None:
        """Contribute push and gossip race: wait briefly for the CID.

        A miss here is a dropped fold (Relay_d `blob not local` → 3/4).
        Never fall through to trainer fetch (INV-2).
        """
        if attempts is None:
            attempts = int(os.environ.get("MESH_FABRIC_BLOB_WAIT_ATTEMPTS", "12") or 12)
        last: BaseException | None = None
        for attempt in range(max(1, attempts)):
            try:
                return self._local_blob(cid)
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(0.05 * (attempt + 1))
        logger.warning("blob not local after %d waits cid=%s err=%s", attempts, cid, last)
        return None

    def _fetch_hold_ms(self, requested: int) -> int:
        """How long FetchResult may Event-park on the relay.

        Inline pump (workers<=1) and Contribute-shared pool must not
        park: aa14 serialized Contribute behind a 2s Fetch. Dedicated
        fetch waiters honor the trainer's wait_ms so a standing
        FetchResult is a long-poll, not a miss/retry. Trainers never
        listen (INV-2); this is the relay holding an outbound RPC.
        """
        if self._fetch_pool is None:
            return 0
        cap = int(os.environ.get("MESH_FABRIC_FETCH_WAIT_MS_MAX", "15000") or 15000)
        return max(0, min(int(requested or 0), max(0, cap)))

    def _fetch_result(self, envelope: Envelope, ctx: FakeContext) -> None:
        request = pb.ResultRequest.FromString(envelope.payload)
        request.wait_ms = self._fetch_hold_ms(int(request.wait_ms or 0))
        blob = b""
        header = None
        included = b""
        status = None
        for chunk in self.servicer.FetchResult(request, ctx):
            if chunk.HasField("header"):
                header = chunk.header
            if getattr(chunk, "included_digests", b""):
                included = bytes(chunk.included_digests)
            # READY is enum 0 -- do not use `if chunk.status`.
            status = chunk.status
            blob += chunk.payload
        if status != pb.ResultChunk.READY or header is None:
            meta = {"status": int(status or pb.ResultChunk.NOT_READY)}
            self._reply(envelope, Kind.RESULT, json.dumps(meta).encode())
            return
        cid = self.bus.put(blob)
        meta = {
            "status": int(pb.ResultChunk.READY),
            "cid": cid,
            "header_hex": header.SerializeToString().hex(),
            "included_digests": included.hex(),
        }
        # Pull, never push (F2). The CID is in the syncer's store;
        # the trainer FetchResult does bus.get(cid, peer=syncer).
        # Pushing to INV-2 trainers is the 15,380-failure class.
        self._reply(envelope, Kind.RESULT, json.dumps(meta).encode())

    def _deliver(self, envelope: Envelope, ctx: FakeContext) -> None:
        body = json.loads(envelope.payload.decode())
        header = pb.Header.FromString(bytes.fromhex(body["header_hex"]))
        # Same push/gossip race as Contribute. get_local-or-throw made
        # relay_c Relora evidence NACKless (handle failed) or blocked the
        # trainer future while sidecar HTTP sat 200s (ae39 HOL 950s).
        payload = self._local_blob_wait(body.get("cid") or "")
        if payload is None:
            ack = pb.DeliverAck(
                error=f"blob not local: {body.get('cid', '')}"
            )
            self._reply(envelope, Kind.RESULT, ack.SerializeToString())
            return
        ack = self.servicer.Deliver(
            iter([pb.Frame(header=header, payload=payload)]), ctx
        )
        self._reply(envelope, Kind.RESULT, ack.SerializeToString())

    def _poll_hold_ms(self, requested: int) -> int:
        """How long Poll may Event-park on the relay.

        Inline pump (workers<=1) stays at 50ms: aa14. Dedicated waiters
        honor the trainer wait_ms so Poll is a long-poll, not a 50ms
        empty-retry flood. Trainers never listen (INV-2).
        """
        if self._fetch_pool is None:
            return min(max(0, int(requested or 0)), 50)
        cap = int(os.environ.get("MESH_FABRIC_POLL_WAIT_MS_MAX", "5000") or 5000)
        return max(0, min(int(requested or 0), max(0, cap)))

    def _poll(self, envelope: Envelope, ctx: FakeContext) -> None:
        request = pb.PollRequest.FromString(envelope.payload)
        request.wait_ms = self._poll_hold_ms(int(request.wait_ms or 0))
        # Gossip cannot carry expert blobs (aa15 hex JSON Broken-pipe;
        # aa21 Relay_m 256 MiB evict: a 3 MiB state row is 6 MiB hex
        # and never fit the 48 KiB budget, so Poll returned nothing
        # forever). Put the bytes in the sidecar CAS; gossip only refs.
        max_refs = max(
            1, int(os.environ.get("MESH_FABRIC_POLL_MAX_ITEMS", "16") or 16)
        )
        inline_cap = max(
            0, int(os.environ.get("MESH_FABRIC_POLL_INLINE_BYTES", "4096") or 0)
        )
        assembled: list[tuple] = []
        current = None
        for item in self.servicer.Poll(request, ctx) or ():
            if item.HasField("header"):
                if current is not None:
                    assembled.append(current)
                    if len(assembled) >= max_refs:
                        current = None
                        break
                current = [
                    item.header,
                    bytearray(item.payload or b""),
                    int(item.sequence),
                ]
            elif current is not None and item.payload:
                current[1].extend(item.payload)
            if getattr(item, "last_chunk", True) and current is not None:
                assembled.append(current)
                current = None
                if len(assembled) >= max_refs:
                    break
        if current is not None and len(assembled) < max_refs:
            assembled.append(current)
        items = []
        for header, payload, sequence in assembled:
            rec = {
                "seq": int(sequence),
                "last": True,
                "header_hex": header.SerializeToString().hex() if header else "",
            }
            blob = bytes(payload)
            if inline_cap and len(blob) <= inline_cap:
                rec["inline"] = blob.hex()
            else:
                rec["cid"] = self.bus.put(blob)
            items.append(rec)
        self._reply(
            envelope, Kind.RESULT, json.dumps({"items": items}).encode()
        )

    def _health(self, envelope: Envelope, ctx: FakeContext) -> None:
        request = pb.HealthRequest.FromString(envelope.payload)
        ack = self.servicer.Health(request, ctx)
        self._reply(envelope, Kind.VIEW, ack.SerializeToString())

    def _barrier(self, envelope: Envelope, ctx: FakeContext) -> None:
        request = pb.BarrierRequest.FromString(envelope.payload)
        ack = self.servicer.Barrier(request, ctx)
        self._reply(envelope, Kind.VIEW, ack.SerializeToString())

    def _exchange_partial(self, envelope: Envelope, ctx: FakeContext) -> None:
        body = json.loads(envelope.payload.decode())
        header = pb.Header.FromString(bytes.fromhex(body["header_hex"]))
        payload = self._local_blob(body["cid"])
        ack = self.servicer.ExchangePartial(
            iter([pb.Frame(header=header, payload=payload)]), ctx
        )
        self._reply(
            envelope,
            Kind.RESULT,
            ack.SerializeToString(),
        )

    def _relay_deliver(self, envelope: Envelope, ctx: FakeContext) -> None:
        body = json.loads(envelope.payload.decode())
        header = pb.Header.FromString(bytes.fromhex(body["header_hex"]))
        payload = self._local_blob(body["cid"])
        ack = self.servicer.RelayDeliver(
            iter([pb.Frame(header=header, payload=payload)]), ctx
        )
        self._reply(envelope, Kind.RESULT, ack.SerializeToString())

    def _leave(self, envelope: Envelope) -> None:
        if self.membership is None:
            return
        try:
            self.membership.request_leave(envelope.src_peer)
        except Exception:
            return
