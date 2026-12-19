"""Asyncio trainers speaking the real dyn gRPC protocol.

One worker process multiplexes its trainers on one grpc.aio channel per relay.
RelaySelector calls its sampler synchronously. That RPC runs on a private
probe loop: hopping it back onto the trainer loop deadlocks when trainers are
waiting on the thread that called ``tick``. Sync and aio gRPC cannot share a
process, so probes stay on grpc.aio.
Join, Heartbeat, and PullView use the signed package-B identities. A higher
launch generation is a real superseding Join; PENDING is recorded and is not
counted as a rejoin.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import signal
import threading
import time
from pathlib import Path

import grpc
import grpc.aio

from mesh.control import members as M
from mesh.discovery.selection import ProbeBudget, ProbeSample, RelaySelector
from mesh.identity.credentials import JoinToken
from mesh.identity.join import build_join_request
from mesh.identity.keys import NodeIdentity
from mesh.identity.signing import RpcSigner
from mesh.participant.session import RETRYABLE as POOL_RETRYABLE
from mesh.runtime.backbone import dyn_pb2 as pb
from mesh.runtime.backbone import dyn_pb2_grpc as rpc
from mesh.runtime.backbone.dyn_relay.forward import grpc_target
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_sim.fleet import load_fixtures, loopback_host
from ops.qual.dyn_sim.probe_budget import trainer_budget
from ops.qual.dyn_sim.views import ViewVerifier, accept_view
from ops.qual.dyn_sim.worker import churn_delay_s, error_key, fd_count, parent_gone, rss_bytes

SUCCESS = {int(D.OK), int(D.IDEMPOTENT_REPLAY)}
FRESH_ENVELOPE_RETRY = {int(D.REPLAY), int(D.RETRY_UNAVAILABLE)}
# RELAY_BUSY and RATE_LIMITED are backpressure. The next interval retries.
RETRY = {
    int(D.RETRY_UNAVAILABLE), int(D.RETRY_NOT_LEADER), int(D.REFUSED_DEADLINE),
    int(D.UNKNOWN_COMMIT), int(D.RELAY_BUSY), int(D.RATE_LIMITED),
}
JOIN_TIMEOUT_S = 15
# Same client deadline as tests/dyn/r0/test_runtime.py and forward.py's
# ``min(remaining, 10)``. A shorter simulator timeout would fail Heartbeats
# the relay is still forwarding.
HEARTBEAT_TIMEOUT_S = 10
VIEW_TIMEOUT_S = 8
PROBE_TIMEOUT_S = 3
_CHANNEL_OPTIONS = (("grpc.enable_http_proxy", 0),)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload) + "\n")
    os.replace(temporary, path)


def _token_id(nonce: str, index: int) -> str:
    return hashlib.sha256(f"{nonce}:{index}".encode()).hexdigest()[:32]


def _status(reply) -> int:
    return int(reply.status)


def _record(stats: dict, op: str, code: int | str) -> None:
    bucket = stats["refusals"].setdefault(op, {})
    key = str(code)
    bucket[key] = bucket.get(key, 0) + 1


async def _retry_pause(deadline: float, attempt: int, minimum: float = 0.0) -> None:
    # [DECISION] C-RC2-25: 0.3/0.6/1.2/2s backoff, capped by the original
    # operation deadline. B5 retry_after_ms can require a longer minimum.
    delay = max(minimum, min(2.0, 0.3 * (2 ** min(attempt, 3))))
    remaining = deadline - time.monotonic()
    if remaining > 0:
        await asyncio.sleep(min(delay, remaining))


def _suggestion_peers(body: bytes, standbys) -> list:
    """Peer ids from a refusal body. StatusReply has no suggestions field.

    [DECISION] When the body is empty or not a list of peer ids, pass the
    current standbys. ``note_refusal`` still excludes the refused peer.
    """
    peers = []
    decoded = None
    if body:
        try:
            decoded = cbor.decode(bytes(body))
        except Exception:
            decoded = None
    raw = []
    if isinstance(decoded, dict):
        found = decoded.get("suggestions")
        if found is None:
            found = decoded.get("peers")
        raw = found or []
    elif isinstance(decoded, list):
        raw = decoded
    for item in raw:
        if isinstance(item, (bytes, bytearray)) and len(item) == 32:
            peers.append(bytes(item))
        elif isinstance(item, str):
            try:
                blob = bytes.fromhex(item)
            except ValueError:
                continue
            if len(blob) == 32:
                peers.append(blob)
    if peers:
        return peers
    return [bytes(item) for item in (standbys or []) if isinstance(item, (bytes, bytearray))]


class _Channels:
    def __init__(self):
        self.aio = {}
        self._retiring = set()
        self.bytes_to: dict[str, int] = {}
        self.bytes_from: dict[str, int] = {}
        self._byte_lock = threading.Lock()
        self._resets: set[tuple[str, int]] = set()

    def claim_reset(self, target: str, epoch: int) -> bool:
        """One reset per (target, fault epoch) for this worker's shared channels.

        Later trainers observing the same fault must not close a channel that
        has already been reopened.
        """
        key = (str(target), int(epoch))
        with self._byte_lock:
            if key in self._resets:
                return False
            self._resets.add(key)
            return True

    async def aio_channel(self, target: str):
        loopback_host(target)
        channel = self.aio.get(target)
        if channel is None:
            channel = grpc.aio.insecure_channel(target, options=_CHANNEL_OPTIONS)
            self.aio[target] = channel
        return channel

    def add_bytes(self, addr: str, sent: int, received: int) -> None:
        with self._byte_lock:
            self.bytes_to[addr] = self.bytes_to.get(addr, 0) + int(sent)
            self.bytes_from[addr] = self.bytes_from.get(addr, 0) + int(received)

    def byte_snapshot(self) -> tuple[dict, dict]:
        with self._byte_lock:
            return dict(self.bytes_to), dict(self.bytes_from)

    async def reset(self, target: str) -> None:
        """Drop a channel whose peer process was killed. The next RPC dials again.

        ``grace=0`` aborts in-flight RPCs. The default waits for them, and a
        shared channel close then stalls every trainer on this loop.
        """
        channel = self.aio.pop(target, None)
        if channel is not None:
            await channel.close(grace=0)

    def retire_for_restart(self, target: str) -> None:
        """Detach now; let the captured generation finish already-started calls.

        [DECISION] Shared channels are S's multiplexing detail. A restart must
        not close a healthy generation dialled by another simulated trainer.
        Retirement uses the unchanged heartbeat deadline and never blocks the
        selector callback or a trainer's next heartbeat.
        """
        channel = self.aio.pop(target, None)
        if channel is not None:
            task = asyncio.create_task(channel.close(grace=HEARTBEAT_TIMEOUT_S))
            self._retiring.add(task)
            task.add_done_callback(self._retiring.discard)

    async def close(self) -> None:
        if self._retiring:
            await asyncio.gather(*tuple(self._retiring), return_exceptions=True)
        for channel in self.aio.values():
            await channel.close(grace=0)
        self.aio.clear()


class _ProbeRuntime:
    """Probe RPCs on a loop that trainers do not wait on.

    [DECISION] Package Y's sampler is synchronous. Running it on the trainer
    loop, or on the default executor while every trainer blocks in ``tick``,
    stalls Heartbeat. A second grpc.aio loop keeps Probe off that path.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._channels: dict = {}
        self.thread = threading.Thread(target=self._run, name="dyn-sim-probe", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def rpc(self, target: str, request, timeout: float):
        future = asyncio.run_coroutine_threadsafe(self._rpc(target, request, timeout), self.loop)
        try:
            return future.result(timeout=timeout + 1)
        except Exception:
            future.cancel()
            raise

    async def _rpc(self, target: str, request, timeout: float):
        channel = self._channels.get(target)
        if channel is None:
            channel = grpc.aio.insecure_channel(target, options=_CHANNEL_OPTIONS)
            self._channels[target] = channel
        return await rpc.DynProbeStub(channel).Probe(request, timeout=timeout)

    def close(self) -> None:
        if self.loop.is_closed():
            return
        future = asyncio.run_coroutine_threadsafe(self._close(), self.loop)
        try:
            future.result(timeout=2)
        except Exception:
            future.cancel()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2)

    async def _close(self) -> None:
        for channel in self._channels.values():
            await channel.close(grace=0)
        self._channels.clear()


class _ProbeDriver:
    """Run due probe rounds off the heartbeat path.

    ``RelaySelector.tick`` probes inside the call. Heartbeats try-lock and skip
    a round that is already in progress, so a slow Probe cannot pin the worker.
    """

    def __init__(self) -> None:
        self.trainers: list = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="dyn-sim-probe-driver", daemon=True)

    def _run(self) -> None:
        while not self.stop.wait(0.05):
            for trainer in list(self.trainers):
                if self.stop.is_set():
                    return
                try:
                    trainer.probe_if_due()
                except Exception:
                    continue

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=0.2)


def _require_timing(timing) -> dict:
    """T_hb_max from the run object. A missing bound must not retry forever."""
    limit = timing.get("T_hb_max") if isinstance(timing, dict) else None
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise DynError(D.RECORD_REJECTED, "run object timing T_hb_max")
    return dict(timing)


def _load_run(run_dir: Path) -> dict:
    fixtures = load_fixtures()
    run_object_env = (run_dir / "run-object.cbor").read_bytes()
    relay_set_env = (run_dir / "initial-relay-set.cbor").read_bytes()
    cert_env = (run_dir / "control-service-cert.cbor").read_bytes()
    run_object = envelope.open_envelope(run_object_env)["_body"]
    relay_set = envelope.open_envelope(relay_set_env)["_body"]
    cert = envelope.open_envelope(cert_env)["_body"]
    issuer = envelope.pubkey_of_seed(fixtures.CONTROL_SEED)
    if cert.get("subject_pubkey") != issuer:
        raise RuntimeError("control certificate does not match the fixture issuer")
    return {
        "fixtures": fixtures,
        "control_seed": fixtures.CONTROL_SEED,
        "control_pub": issuer,
        "run_object_env": run_object_env,
        "relay_set_env": relay_set_env,
        "relay_set": relay_set,
        "package": run_object["packages"][0]["digest"],
        "rank_count": int(run_object["rank_count"]),
        "binding": {
            "run_genesis_id": run_object["run_genesis_id"],
            "run_id": run_object["run_id"],
            "lineage_id": run_object["lineage_id"],
        },
        "timing": _require_timing(run_object.get("timing")),
    }


def _target(selector: RelaySelector, peer: bytes) -> str:
    return loopback_host(grpc_target(selector.endpoint(peer, "bulk")))


def _ingest(selector: RelaySelector, health_dir: Path) -> int:
    accepted = 0
    if not health_dir.is_dir():
        return 0
    for path in sorted(health_dir.glob("*.cbor")):
        try:
            selector.ingest_health(path.read_bytes())
        except DynError:
            continue
        accepted += 1
    return accepted


def _clock() -> int:
    return time.time_ns() // 1_000_000


class Trainer:
    def __init__(self, item: dict, manifest: dict, run: dict, channels: _Channels, budget: ProbeBudget,
                 budget_lock: threading.Lock, stop: asyncio.Event, stats: dict, assignment: dict,
                 assign_lock: threading.Lock, probe_rt: _ProbeRuntime | None = None,
                 verifier: ViewVerifier | None = None):
        self.item = item
        self.manifest = manifest
        self.loaded = run
        self.channels = channels
        self.budget = budget
        # This trainer's ProbeBudget. It is not replaced when the selector is
        # rebuilt, and it is not shared with other trainers. The lock is not
        # held across a probe RPC.
        self.budget_lock = budget_lock
        self.selector_lock = threading.RLock()
        self.probe_rt = probe_rt
        self.verifier = verifier
        self._refusal_sleep_s = 0.0
        self.loop: asyncio.AbstractEventLoop | None = None
        self.stop = stop
        self.stats = stats
        self.assignment = assignment
        self.assign_lock = assign_lock
        self.index = int(item["index"])
        self.selector: RelaySelector | None = None
        self.identity: NodeIdentity | None = None
        self.token = b""
        self.signer: RpcSigner | None = None
        self._join_signer: RpcSigner | None = None
        self._join_auth_sequence = 0
        self.participant_id = ""
        self.incarnation = 0
        self.sequence = 0
        self.probe_sequence = 0
        self.view_sequence = 0
        self.primary: bytes | None = None
        self.failed_over_from: bytes | None = None
        self.rejoined = False
        self.fault_epoch = 0
        self._next_health_refresh = 0.0
        self.down_counted = False
        self.ok_beats = 0
        self.pending_heartbeat = None
        self.pending_sequence = None
        self.pending_born = None
        self.heartbeat_blocked = False
        self.recover_incarnation = False
        self.retired = False
        self._auth = {"signer": None}

    def _peer_addr(self, peer: bytes) -> str:
        return _target(self.selector, peer)

    def _remember(self, peer: bytes) -> None:
        self.primary = peer
        with self.assign_lock:
            self.assignment[str(self.index)] = self._peer_addr(peer)

    def _forget(self) -> None:
        with self.assign_lock:
            self.assignment.pop(str(self.index), None)

    def _make_selector(self) -> None:
        def probe(endpoint, byte_limit):
            return self._probe(endpoint, byte_limit)

        trainer_count = int(self.manifest.get("trainer_count") or 0)
        self.selector = RelaySelector(
            _clock, probe, seed=int(self.item.get("index") or 0) + 1,
            trainer_count=trainer_count, service="bulk", budget=self.budget,
        )

    def _probe_due(self) -> bool:
        selector = self.selector
        if selector is None or not selector._records:
            return False
        nxt = selector._next_probe
        return nxt is None or _clock() >= nxt

    def probe_if_due(self) -> None:
        """One selector tick when a probe round is due. Heartbeats do not call this.

        The assignment tick returns is published on the trainer loop. The
        selector lock covers this trainer's mutations only. This trainer's
        probe allowance locks inside reserve/settle, not across this RPC.
        """
        if self.selector is None or self._auth.get("signer") is None or not self._probe_due():
            return
        if not self.selector_lock.acquire(blocking=False):
            return
        peer = None
        addr = None
        try:
            if self.selector is None or not self._probe_due():
                return
            assignment = self.selector.tick()
            if assignment is None:
                return
            peer = assignment.primary
            addr = self._peer_addr(peer)
        finally:
            self.selector_lock.release()
        if peer is not None and addr is not None:
            self._publish(peer, addr)

    def _publish(self, peer: bytes, addr: str) -> None:
        loop = self.loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(self._remember_addr, peer, addr)
                return
            except RuntimeError:
                pass
        self._remember_addr(peer, addr)

    def _remember_addr(self, peer: bytes, addr: str) -> None:
        self.primary = peer
        with self.assign_lock:
            self.assignment[str(self.index)] = addr

    def _probe(self, endpoint, byte_limit: int):
        """Probe RPC. Body is empty (B4.7). Bytes are the real frame sizes.

        ``byte_limit`` is Y's reservation. It is not a clip: sent and received
        are both counted, including a request whose reply never arrives.
        """
        del byte_limit
        runtime = self.probe_rt
        signer = self._auth.get("signer")
        if runtime is None or signer is None:
            return None
        target = ""
        sent = 0
        signed = False
        sequence = 0
        try:
            target = loopback_host(grpc_target(endpoint))
            self.probe_sequence += 1
            sequence = self.probe_sequence
            auth = signer.sign("Probe", b"", sequence=sequence)
            # Each probe uses a fresh sequence. Success, refusal, and a lost
            # reply all abandon it, so the signer slot is released either way.
            signed = True
            request = pb.Rpc(signed_rpc_auth=auth, protocol_version=1, body=b"")
            sent = len(request.SerializeToString())
            self.channels.add_bytes(target, sent, 0)
            with self.channels._byte_lock:
                self.stats["probe_bytes"] = self.stats.get("probe_bytes", 0) + sent
            started = time.perf_counter()
            reply = runtime.rpc(target, request, PROBE_TIMEOUT_S)
            received = len(reply.SerializeToString())
            self.channels.add_bytes(target, 0, received)
            with self.channels._byte_lock:
                self.stats["probe_bytes"] = self.stats.get("probe_bytes", 0) + received
            ok = _status(reply) in SUCCESS
            rtt = int((time.perf_counter() - started) * 1_000_000)
            return ProbeSample(ok=ok, rtt_us=rtt, bytes_sent=sent)
        except (grpc.aio.AioRpcError, grpc.RpcError, DynError, OSError, asyncio.TimeoutError):
            return None
        finally:
            if signed:
                signer.forget_reply("Probe", sequence)

    def _select(self) -> int:
        assert self.selector is not None
        body = self.loaded["relay_set"]
        with self.selector_lock:
            self.selector.set_relays(body["entries"], body)
            accepted = _ingest(self.selector, Path(self.manifest["health_dir"]))
            self.selector._next_probe = _clock() + 3_600_000
            assignment = self.selector.tick()
        self._remember(assignment.primary)
        return accepted

    def _switch(self, peer: bytes, suggestions) -> None:
        assert self.selector is not None
        with self.selector_lock:
            try:
                assignment = self.selector.note_refusal(peer, 1000, list(suggestions))
            except DynError:
                return
        self._remember(assignment.primary)

    def _token(self) -> bytes:
        if self.token:
            return self.token
        assert self.identity is not None
        now = _clock()
        nonce = str(self.manifest.get("run_nonce") or "sim")
        self.token = JoinToken(
            self.loaded["binding"]["run_id"],
            _token_id(nonce, self.index),
            ids.sha256(self.identity.node_pubkey),
            now - 1000,
            now + 3_600_000,
            "sim",
        ).sign(self.loaded["control_seed"])
        return self.token

    def _join_message(self, identity: NodeIdentity, floor: int):
        binding = self.loaded["binding"]
        request = build_join_request(
            identity.seed,
            run_genesis_id=binding["run_genesis_id"],
            run_id=binding["run_id"],
            lineage_id=binding["lineage_id"],
            launch_generation=identity.launch_generation,
            launch_nonce=identity.launch_nonce,
            expected_participant_floor=floor,
            protocol_version=1,
            package_digest=self.loaded["package"],
        )
        signer = RpcSigner(
            identity.seed, **binding, incarnation=0, protocol_version=1,
            package_digest=self.loaded["package"], node_identity=identity,
        )
        preimage = cbor.encode({"join_request": request, "join_token": self._token()})
        signed = signer.sign("Join", preimage)
        self._join_signer = signer
        self._join_auth_sequence = envelope.open_envelope(signed)["_body"]["sequence"]
        return pb.JoinReq(
            signed_rpc_auth=signed, protocol_version=1, join_request=request, join_token=self.token,
        )

    def _resign_join(self, message):
        """C-RC2-25 / T-01.R: fresh auth, byte-identical request and token.

        [DECISION] RpcAuth has no nonce/time fields. Its fresh sequence is
        reserved durably by the shared RpcSigner; never rebuild the token or
        launch nonce to retry an ambiguous original Join decision.
        """
        assert self._join_signer is not None
        self._join_signer.forget_reply("Join", self._join_auth_sequence)
        signed = self._join_signer.sign("Join", cbor.encode({
            "join_request": message.join_request, "join_token": message.join_token,
        }))
        self._join_auth_sequence = envelope.open_envelope(signed)["_body"]["sequence"]
        return pb.JoinReq(
            signed_rpc_auth=signed, protocol_version=message.protocol_version,
            join_request=message.join_request, join_token=message.join_token,
        )

    async def _rpc_join(self, message, deadline: float):
        """Join through a relay; re-signed retries resolve the original decision."""
        assert self.selector is not None
        row = {
            "participant_id": self.identity.participant_id,
            "launch_generation": self.identity.launch_generation,
            "attempts": 0, "first": None, "last": None, "by_relay": {},
            "result": "cancelled", "started_unix": time.time(),
        }
        self.stats.setdefault("join_outcomes", {}).setdefault(str(self.index), []).append(row)

        def observed(status, peer, target):
            event = {"status": status, "relay": target, "peer_id_hex": peer.hex(),
                     "rpc_sequence": self._join_auth_sequence, "time_unix": time.time()}
            row["first"] = row["first"] or event
            row["last"] = event
            counts = row["by_relay"].setdefault(target, {})
            counts[str(status)] = counts.get(str(status), 0) + 1

        try:
            while time.monotonic() < deadline and not self.stop.is_set():
                peer = self.selector.assignment().primary
                target = self._peer_addr(peer)
                channel = await self.channels.aio_channel(target)
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.stop.is_set():
                    break
                row["attempts"] += 1
                self.channels.add_bytes(target, len(message.SerializeToString()), 0)
                minimum = 0.0
                try:
                    reply = await rpc.DynJoinStub(channel).Join(message, timeout=min(JOIN_TIMEOUT_S, remaining))
                except grpc.aio.AioRpcError as exc:
                    status = "deadline" if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED else exc.code().name
                    observed(status, peer, target)
                    _record(self.stats, "join", status)
                    if peer == self.selector.assignment().primary:
                        await asyncio.to_thread(self._switch, peer, list(self.selector.assignment().standbys))
                else:
                    code = _status(reply)
                    observed(code, peer, target)
                    self.channels.add_bytes(target, 0, len(reply.SerializeToString()))
                    if code in SUCCESS or code == int(D.PENDING):
                        row["result"] = code
                        return reply
                    _record(self.stats, "join", code)
                    if code not in RETRY | FRESH_ENVELOPE_RETRY:
                        row["result"] = code
                        return reply
                    if code in (int(D.RELAY_BUSY), int(D.RATE_LIMITED)):
                        await self._honor_refusal(peer, reply)
                        minimum = self._refusal_sleep_s or 1.0
                        self._refusal_sleep_s = 0.0
                await _retry_pause(deadline, row["attempts"] - 1, minimum)
                if time.monotonic() < deadline and not self.stop.is_set():
                    message = self._resign_join(message)
            row["result"] = "stopped" if self.stop.is_set() else "deadline"
            return None
        finally:
            row["finished_unix"] = time.time()
            if self._join_signer is not None:
                self._join_signer.forget_reply("Join", self._join_auth_sequence)

    def _adopt_session(self, reply) -> bool:
        """Install a join certificate and signer. Does not count an admission.

        Recovery and churn call this. Only ``_record_initial_admission`` moves
        ``join_ok``, the join timestamps, and ``joins_per_relay``.
        """
        assert self.identity is not None
        if reply is None or _status(reply) not in SUCCESS:
            return False
        joined = envelope.verify("join-reply", reply.body, self.loaded["control_pub"]).body
        cert = envelope.verify("join-cert", joined["join_cert"], self.loaded["control_pub"]).body
        if joined["participant_id"] != self.identity.participant_id:
            raise DynError(D.RECORD_REJECTED, "join participant")
        if cert["participant_id"] != self.identity.participant_id or cert["incarnation"] != joined["incarnation"]:
            raise DynError(D.RECORD_REJECTED, "join certificate")
        self.participant_id = joined["participant_id"]
        self.incarnation = int(joined["incarnation"])
        self.signer = RpcSigner(
            self.identity.seed, **self.loaded["binding"], incarnation=self.incarnation,
            protocol_version=1, package_digest=self.loaded["package"],
        )
        self._auth["signer"] = self.signer
        assert self.selector is not None
        self.selector._next_probe = 0
        return True

    def _record_initial_admission(self) -> None:
        """Count the first admission. Recovery and churn do not call this."""
        self.stats["join_ok"] += 1
        now = time.time()
        if self.stats.get("join_first_unix") is None:
            self.stats["join_first_unix"] = now
        self.stats["join_last_unix"] = now
        addr = self.assignment.get(str(self.index), "")
        joins = self.stats["joins_per_relay"]
        joins[addr] = joins.get(addr, 0) + 1

    def _accept_join(self, reply) -> bool:
        """First admission: adopt the certificate and record the join."""
        if not self._adopt_session(reply):
            return False
        self._record_initial_admission()
        return True

    def _heartbeat_message(self):
        assert self.signer is not None and self.identity is not None
        self.sequence += 1
        body = {
            "v": 1,
            **self.loaded["binding"],
            "participant_id": self.participant_id,
            "incarnation": self.incarnation,
            "sequence": self.sequence,
            "time_unix_ms": _clock(),
            "rank_progress": [self.sequence] * self.loaded["rank_count"],
        }
        data = envelope.sign("heartbeat", M.HEARTBEAT.encode(body), self.identity.seed)
        wrapper = self.signer.sign("Heartbeat", data, sequence=self.sequence)
        self.pending_sequence = self.sequence
        self.pending_born = time.monotonic()
        return pb.Rpc(signed_rpc_auth=wrapper, protocol_version=1, body=data)

    def _heartbeat_lifetime_s(self) -> float | None:
        # [DECISION] Retry the same signed bytes only until T_hb_max, matching
        # L1 HeartbeatSink.budget_s. Members accepts up to T_hb_max + max_skew.
        # Stopping at T_hb_max keeps a retry from ageing into REFUSED_DEADLINE.
        # A born report with no timing bound is expired: retries are not unbounded.
        loaded = self.loaded if isinstance(self.loaded, dict) else {}
        timing = loaded.get("timing")
        if not isinstance(timing, dict):
            return None
        raw = timing.get("T_hb_max")
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            return None
        return raw / 1000.0

    def _report_expired(self) -> bool:
        if self.pending_heartbeat is None or self.pending_born is None:
            return False
        lifetime = self._heartbeat_lifetime_s()
        if lifetime is None:
            return True
        return (time.monotonic() - float(self.pending_born)) >= lifetime

    def _release_pending(self) -> None:
        sequence = self.pending_sequence if self.pending_sequence is not None else self.sequence
        if self.signer is not None and isinstance(sequence, int) and sequence > 0:
            self.signer.forget_reply("Heartbeat", sequence)
        self.pending_heartbeat = None
        self.pending_sequence = None
        self.pending_born = None

    async def _reset_down_channel(self, target: str, expected=None) -> None:
        """Close a dead relay's shared channel once for this fault epoch.

        Every trainer whose heartbeat is in flight observes the same down file.
        A second close would cancel a channel another trainer already reopened.
        """
        fault = self._read_fault() or {}
        # Cancellation can yield across the back transition. Do not consume
        # that epoch's claim or close a newer shared channel generation.
        if fault.get("phase") != "down" or fault.get("addr") != target:
            return
        if expected is not None and self.channels.aio.get(target) is not expected:
            return
        epoch = int(fault.get("epoch") or 0)
        if self.channels.claim_reset(target, epoch):
            await self.channels.reset(target)

    def _down_addr(self) -> str | None:
        fault = self._read_fault()
        if not fault or str(fault.get("phase") or "") != "down":
            return None
        return str(fault.get("addr") or "")

    async def _heartbeat(self) -> bool:
        """Observe one unchanged client walk and its logical outcome."""
        self._logical_context = None
        outcome = 'exception'
        try:
            result = await self._heartbeat_walk()
            outcome = 'ok' if result else ('stop' if self.stop.is_set() else 'fail')
            return result
        finally:
            context = self._logical_context
            if context is not None:
                from ops.qual.dyn_sim.report import logical_heartbeats
                terminal = dict(trainer=self.index, incarnation=context['incarnation'], sequence=context['sequence'],
                    budget_s=context['budget_s'], elapsed_s=time.monotonic()-context['started'],
                    outcome=outcome, attempt_count=len(context['attempts']))
                row = logical_heartbeats(context['attempts'], [terminal])[0]
                seen = getattr(self, '_logical_seen', set())
                self._logical_seen = seen
                key = row['incarnation'], row['sequence']
                if key not in seen:
                    seen.add(key)
                    if not row['censored']:
                        key = 'logical_heartbeats_ok' if row['ok'] else 'logical_heartbeats_fail'
                        self.stats[key] = self.stats.get(key, 0) + 1
                    ordinal = self.stats.get('logical_heartbeats_ok', 0) + self.stats.get('logical_heartbeats_fail', 0)
                    print(json.dumps(dict(event='S-r13-logical', unix=time.time(),
                        ordinal=ordinal, **terminal, ok=row['ok'], reason=row['reason'],
                        censored=row['censored']), sort_keys=True), flush=True)

    async def _heartbeat_walk(self) -> bool:
        """Primary then standbys in one budget; every attempt keeps its outcome."""
        assert self.selector is not None
        if self.heartbeat_blocked:
            # The REFUSED_REPLAY RPC already counted one failure. A later
            # tick sends no RPC, so it is not another attempt.
            return False
        if self.pending_heartbeat is not None and self._report_expired():
            self._release_pending()
        if self.pending_heartbeat is None:
            self.pending_heartbeat = self._heartbeat_message()
        message = self.pending_heartbeat
        # C-RC2-30 / RelayPool._call: freeze primary/standbys for this call,
        # keep identical signed bytes and ONE original 10s S heartbeat budget.
        # Predial all candidates; no wait_for_ready and no lifecycle cancellation.
        deadline = time.monotonic() + HEARTBEAT_TIMEOUT_S
        # [DECISION] Observation only: retaining a signed sequence on a later
        # tick cannot refresh its original qualification budget.
        origins = getattr(self, '_heartbeat_origins', {})
        self._heartbeat_origins = origins
        sequence = self.pending_sequence if self.pending_sequence is not None else self.sequence
        started, started_unix, budget = origins.setdefault((self.incarnation, sequence),
            (deadline - HEARTBEAT_TIMEOUT_S, time.time(), HEARTBEAT_TIMEOUT_S))
        self._logical_context = dict(sequence=sequence, incarnation=self.incarnation, started=started,
            started_unix=started_unix, budget_s=budget, attempts=[])
        assignment = self.selector.assignment()
        candidates = (assignment.primary, *assignment.standbys)
        for peer in candidates:
            await self.channels.aio_channel(self._peer_addr(peer))
        outcome = 'fail'
        self._last_heartbeat_status = None
        for peer in candidates:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self.stop.is_set():
                break
            with self.selector_lock:
                eligible = self.selector.is_eligible(peer, _clock())
            if not eligible:
                continue  # no RPC, no attempt in the denominator
            target = self._peer_addr(peer)
            channel = await self.channels.aio_channel(target)
            outcome = await self._heartbeat_call(message, peer, target, channel,
                timeout_s=min(HEARTBEAT_TIMEOUT_S, remaining))
            if outcome != 'retry':
                break
        if outcome == "ok":
            # Logical delivery is not the attempt rate. heartbeats_ok already
            # counted this RPC; this counter is the subset that was accepted.
            self.stats["heartbeats_delivered"] = int(self.stats.get("heartbeats_delivered") or 0) + 1
            self.pending_heartbeat = None
            self.pending_sequence = None
            self.pending_born = None
            return True
        if outcome == "blocked":
            self.heartbeat_blocked = True
            return False
        if self._last_heartbeat_status == int(D.RETRY_UNAVAILABLE):
            # Same bytes within the call; a fresh envelope at the next paced
            # interval after every candidate refused (C-RC2-25).
            self._release_pending()
            self._refusal_sleep_s = max(self._refusal_sleep_s, .3)
        # "retry", "fail", "drop" already counted the completed RPC.
        # "stop" is shutdown cancellation and is not an attempt.
        return False

    async def _heartbeat_call(self, message, peer: bytes, target: str, channel,
                              *, timeout_s=HEARTBEAT_TIMEOUT_S) -> str:
        assert self.selector is not None
        self.channels.add_bytes(target, len(message.SerializeToString()), 0)
        started_unix = time.time()
        call = rpc.DynSessionStub(channel).Heartbeat(message, timeout=timeout_s)

        async def _drive():
            return await call

        # Real RelayPool does not cancel an admitted call on a discovery notice.
        task = asyncio.create_task(_drive())
        while not task.done():
            try:
                self._apply_fault()
            except Exception:  # noqa: BLE001 - failover must not drop the RPC
                pass
            if self.stop.is_set():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                return "stop"
            await asyncio.wait({task}, timeout=0.2)
        try:
            reply = task.result()
        except grpc.aio.AioRpcError as exc:
            self._heartbeat_event("transport", target, exc.code().name, started_unix=started_unix)
            self.stats['heartbeats_fail'] += 1
            await self._observe(peer, False)
            if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                _record(self.stats, "heartbeat", "deadline")
            return "retry"
        except asyncio.CancelledError:
            return "stop"
        # Record definite arrival before reply handling can release the sequence
        # or yield to selector work. Successes are needed for offline reduction.
        self._heartbeat_event("reply", target, int(reply.status), started_unix=started_unix)
        outcome = await self._finish_heartbeat_reply(reply, peer, target)
        return outcome

    def _heartbeat_event(self, kind: str, target: str, status=None, *, started_unix=None) -> None:
        """S observation only: every attempt, with original monotonic budget."""
        lifecycle = None
        try:
            path = (self.manifest.get('listener_paths', {}).get(target)
                    if kind != 'reply' or status not in SUCCESS else None)
            if path:
                lifecycle = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            pass
        context = getattr(self, '_logical_context', None)
        row = dict(event="S-r13-attempt", unix=time.time(), started_unix=started_unix,
            trainer=self.index, sequence=context['sequence'] if context else self.pending_sequence, target=target,
            incarnation=context['incarnation'] if context else self.incarnation,
            kind=kind, status=status, lifecycle=lifecycle,
            fault=self._read_fault() if self.manifest.get("fault_path") else None)
        if context is not None:
            row.update(budget_s=context['budget_s'],
                logical_started_unix=context['started_unix'],
                deadline_unix=context['started_unix']+context['budget_s'],
                elapsed_s=time.monotonic()-context['started'])
            context['attempts'].append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    async def _finish_heartbeat_reply(self, reply, peer: bytes, target: str) -> str:
        """Classify one completed Heartbeat. Request bytes were already counted."""
        assert self.selector is not None
        code = _status(reply)
        self._last_heartbeat_status = code
        self.channels.add_bytes(target, 0, len(reply.SerializeToString()))
        if code in SUCCESS:
            self.stats["heartbeats_ok"] += 1
            if self.signer is not None:
                self.signer.forget_reply("Heartbeat", self.sequence)
            await self._observe(peer, True)
            return "ok"
        _record(self.stats, "heartbeat", code)
        if code in {int(status) for status in POOL_RETRYABLE}:
            # A completed refusal is a failed attempt even if a standby succeeds.
            self.stats['heartbeats_fail'] += 1
            await self._observe(peer, True)
            if code == int(D.RELAY_BUSY):
                def refuse():
                    with self.selector_lock:
                        try:
                            self.selector.note_refusal(peer, int(reply.retry_after_ms), [])
                        except DynError:
                            pass
                await asyncio.to_thread(refuse)
            return 'retry'
        if code in FRESH_ENVELOPE_RETRY:
            # C-RC2-25: do not resend the cached envelope. RpcAuth has no
            # nonce/time, and R0 requires auth.sequence == heartbeat.sequence.
            # [DECISION] Release this report; the next paced interval signs a
            # fresh sequence/time (B3.5.4 permits gaps). Keep this RPC a failure.
            self.stats["heartbeats_fail"] += 1
            self._release_pending()
            self._refusal_sleep_s = max(self._refusal_sleep_s, 0.3)
            return "retry"
        # [DECISION] SEQ_REGRESSION is a refusal. Drop the pending heartbeat and
        # release its signer slot. The next interval signs a new sequence. The
        # outcome stays a failure: it does not increment heartbeats_ok.
        if code == int(D.SEQ_REGRESSION):
            self.stats["heartbeats_fail"] += 1
            # The next interval signs a new sequence. Release this one so the
            # 256-entry retry budget does not fill with abandoned heartbeats.
            self._release_pending()
            await self._observe(peer, False)
            await self._honor_refusal(peer, reply)
            return "drop"
        # [DECISION] INCARNATION_STALE means this session is no longer live.
        # Release the abandoned report and Join again with
        # expected_participant_floor equal to the generation this volume last
        # admitted. The dead report is not retried.
        if code == int(D.INCARNATION_STALE):
            self.stats["heartbeats_fail"] += 1
            self._release_pending()
            self.recover_incarnation = True
            await self._observe(peer, False)
            return "recover"
        if code in (int(D.RELAY_BUSY), int(D.RATE_LIMITED)):
            self.stats["heartbeats_fail"] += 1
            await self._observe(peer, False)
            await self._honor_refusal(peer, reply)
            return "fail"
        if code in RETRY:
            # RELAY_BUSY and RATE_LIMITED returned above. The rest of RETRY
            # (RETRY_NOT_LEADER, REFUSED_DEADLINE,
            # UNKNOWN_COMMIT) is one completed failed attempt.
            self.stats["heartbeats_fail"] += 1
            return "retry"
        self.stats["heartbeats_fail"] += 1
        await self._observe(peer, False)
        if code == int(D.REFUSED_REPLAY):
            return "blocked"
        return "fail"

    async def _observe(self, peer: bytes, ok: bool) -> None:
        assert self.selector is not None

        def _run() -> None:
            with self.selector_lock:
                self.selector.observe(peer, ok=ok, rtt_us=0)

        await asyncio.to_thread(_run)

    async def _honor_refusal(self, peer: bytes, reply) -> None:
        """B5.5.2: do not retry this relay before retry_after_ms."""
        assert self.selector is not None
        retry = int(getattr(reply, "retry_after_ms", 0) or 0)
        standbys = list(self.selector.assignment().standbys)
        suggestions = _suggestion_peers(bytes(getattr(reply, "body", b"") or b""), standbys)

        def _run():
            with self.selector_lock:
                cfg = self.selector.cfg
                wait = retry if retry else cfg.retry_after_min_ms
                if wait < cfg.retry_after_min_ms:
                    wait = cfg.retry_after_min_ms
                elif wait > cfg.retry_after_max_ms:
                    wait = cfg.retry_after_max_ms
                try:
                    assignment = self.selector.note_refusal(peer, retry if retry else 1000, suggestions)
                except DynError:
                    return None, wait / 1000.0
                return assignment, wait / 1000.0

        result = await asyncio.to_thread(_run)
        assignment, wait_s = result
        if assignment is not None:
            self._remember(assignment.primary)
        # The clamped retry_after still applies when note_refusal refuses the
        # suggestion. Dropping it would retry inside the backoff.
        self._refusal_sleep_s = max(self._refusal_sleep_s, wait_s)

    def _heartbeat_deadline(self, began: float, interval: float, *, now: float | None = None) -> float:
        """Next heartbeat time. Recovery and refusal use the same clock.

        ``failed_over_from`` does not shorten the wait. The interval is measured
        from the start of the attempt. ``retry_after`` is measured from ``now``
        (the refusal), so a slow reply cannot consume the backoff.
        """
        interval_end = float(began) + float(interval)
        refusal = float(self._refusal_sleep_s or 0.0)
        if refusal <= 0:
            return interval_end
        current = float(began if now is None else now)
        return max(interval_end, current + refusal)

    async def _after_attempt(self, began: float, interval: float) -> None:
        """Wait out the heartbeat interval and any refusal backoff.

        The next attempt cannot start before this returns. The refusal sleep
        is applied to the deadline, then cleared, so a slow reply does not
        drop retry_after and a later attempt does not inherit it.
        """
        deadline = self._heartbeat_deadline(began, interval, now=time.monotonic())
        self._refusal_sleep_s = 0.0
        while not self.stop.is_set() and time.monotonic() < deadline:
            try:
                self._apply_fault()
            except Exception:  # noqa: BLE001 - failover must not drop the wait
                pass
            try:
                await asyncio.wait_for(self.stop.wait(), min(0.2, max(0.0, deadline - time.monotonic())))
            except asyncio.TimeoutError:
                pass

    def _rpc_lost(self, peer: bytes) -> None:
        """A lost heartbeat moves selection only when that relay is still the primary."""
        assert self.selector is not None
        if peer == self.selector.assignment().primary:
            self._fail_transport(peer)
            return
        self.stats["heartbeats_fail"] += 1

    def _fail_transport(self, peer: bytes) -> None:
        """Move off a lost primary. A later loss does not replace the original target.

        ``failed_over_from`` stays the relay the fault took down until a heartbeat
        to that relay succeeds. A standby error must not erase that target, or
        the trainer can never count the rejoin.
        """
        assert self.selector is not None
        if self.down_counted and self.failed_over_from is not None and not self.rejoined:
            self.stats["heartbeats_fail"] += 1
            if peer == self.selector.assignment().primary and peer != self.failed_over_from:
                standbys = [
                    item for item in self.selector.assignment().standbys
                    if item != self.failed_over_from
                ]
                self._switch(peer, standbys)
            return
        self.stats["heartbeats_fail"] += 1
        self.down_counted = True
        self.failed_over_from = peer
        self.stats["failovers"] += 1
        self._switch(peer, list(self.selector.assignment().standbys))

    async def _pull_view(self) -> None:
        assert self.selector is not None and self.signer is not None
        data = cbor.encode({"v": 1, "participant_id": self.participant_id})
        deadline = time.monotonic() + VIEW_TIMEOUT_S
        attempt = 0
        while time.monotonic() < deadline and not self.stop.is_set():
            peer = self.selector.assignment().primary
            target = self._peer_addr(peer)
            self.view_sequence += 1
            wrapper = self.signer.sign("PullView", data, sequence=self.view_sequence)
            try:
                message = pb.Rpc(signed_rpc_auth=wrapper, protocol_version=1, body=data)
                channel = await self.channels.aio_channel(target)
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.stop.is_set():
                    break
                self.channels.add_bytes(target, len(message.SerializeToString()), 0)
                try:
                    reply = await rpc.DynSessionStub(channel).PullView(message, timeout=remaining)
                except grpc.aio.AioRpcError:
                    self.stats["views_rejected"] += 1
                    return
                self.channels.add_bytes(target, 0, len(reply.SerializeToString()))
                code = _status(reply)
                if code in SUCCESS:
                    try:
                        await asyncio.to_thread(
                            accept_view,
                            reply.body, ids.pubkey_from_peer_id(peer), self.loaded["relay_set_env"],
                            incarnation=self.incarnation,
                            verifier=self.verifier,
                            participant_id=self.participant_id,
                            relay_peer_id=peer,
                        )
                    except DynError as exc:
                        self.stats["views_rejected"] += 1
                        _record(self.stats, "view", int(exc.status))
                        return
                    self.stats["views_ok"] += 1
                    return
                _record(self.stats, "view", code)
                if code not in FRESH_ENVELOPE_RETRY:
                    if code not in RETRY:
                        self.stats["views_rejected"] += 1
                    return
            finally:
                # C-RC2-25: release before signing a fresh envelope, including
                # when the original operation's deadline ends the retry loop.
                self.signer.forget_reply("PullView", self.view_sequence)
            await _retry_pause(deadline, attempt)
            attempt += 1
        if not self.stop.is_set():
            self.stats["views_rejected"] += 1

    def _read_fault(self) -> dict | None:
        path = Path(self.manifest["fault_path"])
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _apply_fault(self) -> None:
        # [DECISION] RelayPool.ingest_health / ViewPoller.refresh consume signed
        # health, never S's fault oracle. Y alone owns primary selection/dwell.
        # Local listener notices are translated into health by RealFleet.
        if self.selector is None or self.primary is None:
            return
        now = time.monotonic()
        if now < self._next_health_refresh:
            return
        if not self.selector_lock.acquire(blocking=False):
            return
        try:
            # ViewPoller.refresh is periodic. Use S's existing 5s heartbeat
            # cadence; polling the fault oracle every 200ms was not discovery.
            self._next_health_refresh = now + float(self.manifest.get('heartbeat_s') or 5)
            self.stats['health_accepted'] = self.stats.get('health_accepted', 0) + _ingest(
                self.selector, Path(self.manifest['health_dir']))
            current = self.selector.assignment().primary
            if current != self.primary:
                if not self.down_counted:
                    self.down_counted = True
                    self.failed_over_from = self.primary
                    self.stats['failovers'] = self.stats.get('failovers', 0) + 1
                self._remember(current)
        finally:
            self.selector_lock.release()
    async def _churn(self) -> None:
        assert self.identity is not None
        volume = self.identity.volume
        identity = await asyncio.to_thread(NodeIdentity.start, volume)
        message = self._join_message(identity, identity.launch_generation - 1)
        reply = await self._rpc_join(message, time.monotonic() + 30)
        if reply is not None and _status(reply) == int(D.PENDING):
            self.stats["churn_incomplete"] += 1
            self.retired = True
            return
        if reply is not None and _status(reply) in SUCCESS:
            # A completed supersession replaces the signer. It is not a second
            # initial admission, so join_ok and the join span stay put.
            # Release the open report through the signer that signed it before
            # that signer is replaced. An unexpired pending heartbeat must not
            # go out under the new incarnation.
            self._release_pending()
            self.identity = identity
            self.signer = None
            self._auth["signer"] = None
            if self._adopt_session(reply):
                self.stats["churn_ok"] = int(self.stats.get("churn_ok") or 0) + 1
                self.sequence = 0
                self.heartbeat_blocked = False
                self.recover_incarnation = False
                return
        # [DECISION] A SUCCESS reply that does not install a session is
        # incomplete. The previous signer was already cleared, and any open
        # heartbeat was released through that signer first.
        self.stats["churn_incomplete"] += 1

    async def _recover_if_needed(self) -> None:
        if not self.recover_incarnation:
            return
        self.recover_incarnation = False
        await self._recover_incarnation()

    async def _recover_incarnation(self) -> None:
        """Join the generation that replaced a stale incarnation.

        [DECISION] The floor is the launch generation this volume had already
        admitted. NodeIdentity.start advances the volume by one, so the floor
        matches the generation members stored. A PENDING supersession retires
        the trainer. A completed one adopts the new certificate and does not
        count another initial admission.
        """
        assert self.identity is not None
        previous = int(self.identity.launch_generation)
        volume = self.identity.volume
        self._release_pending()
        identity = await asyncio.to_thread(NodeIdentity.start, volume)
        message = self._join_message(identity, previous)
        reply = await self._rpc_join(message, time.monotonic() + 30)
        self.identity = identity
        self.signer = None
        self._auth["signer"] = None
        self.sequence = 0
        self.heartbeat_blocked = False
        self.pending_heartbeat = None
        self.pending_sequence = None
        self.pending_born = None
        if reply is not None and _status(reply) == int(D.PENDING):
            self.stats["churn_incomplete"] += 1
            self.retired = True
            return
        if reply is not None and _status(reply) in SUCCESS:
            if self._adopt_session(reply):
                self.stats["recovery_ok"] = int(self.stats.get("recovery_ok") or 0) + 1
                return
        # [DECISION] A recovery that does not install a session retires the
        # trainer. join_ok and the join span stay at the initial admission.
        self.stats["churn_incomplete"] += 1
        self.retired = True

    async def _tick(self) -> None:
        assert self.selector is not None

        def _run():
            # Do not wait for a probe round. ``tick`` probes synchronously, and
            # the driver owns due rounds. A blocking acquire pinned every
            # trainer in this process behind those RPCs.
            if not self.selector_lock.acquire(blocking=False):
                return 0, None
            try:
                accepted = _ingest(self.selector, Path(self.manifest["health_dir"]))
                if self._probe_due():
                    return accepted, None
                picked = self.selector.tick()
                return accepted, picked
            finally:
                self.selector_lock.release()

        accepted, picked = await asyncio.to_thread(_run)
        self.stats["health_accepted"] += accepted
        if picked is not None:
            self._remember(picked.primary)

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        delay = float(self.item.get("start_delay") or 0)
        if delay > 0:
            try:
                await asyncio.wait_for(self.stop.wait(), delay)
                return
            except asyncio.TimeoutError:
                pass
        if self.stop.is_set():
            return
        started = time.monotonic()
        try:
            self.identity = await asyncio.to_thread(NodeIdentity.start, Path(self.item["volume"]))
            self._make_selector()
            accepted = await asyncio.to_thread(self._select)
            self.stats["health_accepted"] += accepted
            message = self._join_message(self.identity, 0)
            # Queue behind the in-flight cap for the rest of this worker's run.
            # A fixed 50s deadline expires while later trainers are still waiting.
            remain = max(50.0, float(self.manifest.get("duration") or 50) - delay)
            reply = await self._rpc_join(message, time.monotonic() + remain)
            if not self._accept_join(reply):
                self._forget()
                return
            self.stats["join_latencies"].append(time.monotonic() - started)
        except Exception as exc:  # noqa: BLE001 - one trainer must not kill the worker
            self.stats["errors"][error_key(exc)] = self.stats["errors"].get(error_key(exc), 0) + 1
            self._forget()
            return
        fraction = float(self.manifest.get("churn_per_hour") or 0)
        churn_in = churn_delay_s(fraction, random.Random(self.index + int(self.manifest.get("seed") or 1)))
        churn_at = None if churn_in is None else time.monotonic() + churn_in
        interval = float(self.manifest.get("heartbeat_s") or 5)
        while not self.stop.is_set() and not self.retired:
            try:
                self._apply_fault()
            except Exception as exc:  # noqa: BLE001 - one trainer must not kill the worker
                self.stats["errors"][error_key(exc)] = self.stats["errors"].get(error_key(exc), 0) + 1
            if churn_at is not None and time.monotonic() >= churn_at:
                churn_at = None
                try:
                    await self._churn()
                except Exception as exc:  # noqa: BLE001
                    self.stats["errors"][error_key(exc)] = self.stats["errors"].get(error_key(exc), 0) + 1
                    self.stats["churn_incomplete"] += 1
                if self.retired:
                    break
            began = time.monotonic()
            try:
                ok = await self._heartbeat()
            except Exception as exc:  # noqa: BLE001
                self.stats["errors"][error_key(exc)] = self.stats["errors"].get(error_key(exc), 0) + 1
                ok = False
                self.stats["heartbeats_fail"] += 1
            try:
                await self._recover_if_needed()
            except Exception as exc:  # noqa: BLE001
                self.stats["errors"][error_key(exc)] = self.stats["errors"].get(error_key(exc), 0) + 1
                self.stats["churn_incomplete"] += 1
                self.retired = True
            if self.retired:
                break
            if ok and self.failed_over_from is not None and self.selector is not None:
                if self.selector.assignment().primary == self.failed_over_from:
                    self.stats["rejoins"] += 1
                    self.rejoined = True
                    self.failed_over_from = None
            if ok:
                self.ok_beats += 1
            if ok and (self.ok_beats == 1 or self.ok_beats % 3 == 0):
                try:
                    await self._pull_view()
                except Exception as exc:  # noqa: BLE001
                    self.stats["errors"][error_key(exc)] = self.stats["errors"].get(error_key(exc), 0) + 1
            try:
                await self._tick()
            except Exception as exc:  # noqa: BLE001
                self.stats["errors"][error_key(exc)] = self.stats["errors"].get(error_key(exc), 0) + 1
            # Recovery keeps the heartbeat interval. A refusal waits out
            # retry_after_ms as well. Neither path skips the sleep.
            await self._after_attempt(began, interval)


def _empty(trainers: int, payload: int) -> dict:
    return {
        "join_ok": 0,
        "join_latencies": [],
        "heartbeats_ok": 0,
        "heartbeats_fail": 0,
        "heartbeats_delivered": 0,
        "refusals": {"join": {}, "heartbeat": {}},
        "join_outcomes": {},
        "joins_per_relay": {},
        "failovers": 0,
        "rejoins": 0,
        "leaves": 0,
        "vanishes": 0,
        "errors": {},
        "probe_connects": 0,
        "session_connects": 0,
        "not_member_stall_s": [],
        "not_member_join": 0,
        "not_member_heartbeat": 0,
        "views_ok": 0,
        "views_rejected": 0,
        "health_accepted": 0,
        "churn_incomplete": 0,
        "churn_ok": 0,
        "recovery_ok": 0,
        "probe_bytes": 0,
        "join_first_unix": None,
        "join_last_unix": None,
        "trainers": trainers,
        "synthetic_payload_bytes": payload,
        "synthetic_payload_sent": False,
    }


async def _progress(path: Path, stats: dict, assignment: dict, assign_lock: threading.Lock,
                    channels: _Channels, stop: asyncio.Event, *, run_nonce: str, pid: int) -> None:
    last_resource = 0.0
    resource_unix = None
    while not stop.is_set():
        now = time.time()
        if now - last_resource >= 10.0:
            stats["fd"] = fd_count()
            stats["rss_bytes"] = await asyncio.to_thread(rss_bytes)
            resource_unix = now
            last_resource = now
        sent, received = channels.byte_snapshot()
        with assign_lock:
            assigned = {key: value for key, value in assignment.items()}
        _atomic_json(path, {
            "run_nonce": str(run_nonce),
            "pid": int(pid),
            "progress_unix": now,
            "resource_unix": resource_unix,
            "join_ok": stats["join_ok"],
            "assignment": assigned,
            "heartbeats_ok": stats["heartbeats_ok"],
            "heartbeats_fail": stats["heartbeats_fail"],
            "heartbeats_delivered": stats.get("heartbeats_delivered", 0),
            "logical_heartbeats_ok": stats.get("logical_heartbeats_ok", 0),
            "logical_heartbeats_fail": stats.get("logical_heartbeats_fail", 0),
            "failovers": stats["failovers"],
            "rejoins": stats["rejoins"],
            "views_ok": stats["views_ok"],
            "health_accepted": stats["health_accepted"],
            "churn_incomplete": stats["churn_incomplete"],
            "bytes_to_relay": sent,
            "bytes_from_relay": received,
            "probe_bytes": stats.get("probe_bytes", 0),
            "fd": stats.get("fd"),
            "rss_bytes": stats.get("rss_bytes"),
            "trainers": stats.get("trainers"),
        })
        try:
            await asyncio.wait_for(stop.wait(), 0.03)
        except asyncio.TimeoutError:
            pass


async def _watch_parent(parent: int | None, stop: asyncio.Event, sample) -> None:
    if not parent:
        return
    while not stop.is_set():
        if parent_gone(parent):
            sample()
            stop.set()
            return
        try:
            await asyncio.wait_for(stop.wait(), 0.2)
        except asyncio.TimeoutError:
            pass


async def run_real_worker(manifest: dict) -> dict:
    trainers = list(manifest.get("trainers") or [])
    payload = int(manifest.get("synthetic_payload_bytes") or 0)
    stats = _empty(len(trainers), payload)
    assignment: dict = {}
    assign_lock = threading.Lock()
    sample: dict = {}
    channels = _Channels()
    stop = asyncio.Event()
    run = _load_run(Path(manifest["run_dir"]))
    budget_lock = threading.Lock()
    verifier = None
    if manifest.get("run_dir") and manifest.get("blob_dir"):
        verifier = ViewVerifier(manifest["run_dir"], manifest["blob_dir"])
    probe_rt = _ProbeRuntime()
    driver = _ProbeDriver()

    def take_sample() -> None:
        if sample.get("taken"):
            return
        sample["taken"] = True
        sample["fd"] = fd_count()
        sample["rss_bytes"] = rss_bytes()
        with assign_lock:
            sample["assignment"] = {key: value for key, value in assignment.items()}

    def dump_now(payload_bytes: int = payload) -> None:
        """Persist stats before in-flight RPCs unwind. A later write replaces this."""
        take_sample()
        sent, received = channels.byte_snapshot()
        body = {
            "pid": os.getpid(),
            "fd": sample.get("fd"),
            "rss_bytes": sample.get("rss_bytes"),
            "join_ok": stats["join_ok"],
            "join_latencies": list(stats["join_latencies"]),
            "heartbeats_ok": stats["heartbeats_ok"],
            "heartbeats_fail": stats["heartbeats_fail"],
            "heartbeats_delivered": stats.get("heartbeats_delivered", 0),
            "logical_heartbeats_ok": stats.get("logical_heartbeats_ok", 0),
            "logical_heartbeats_fail": stats.get("logical_heartbeats_fail", 0),
            "refusals": stats["refusals"],
            "join_outcomes": stats["join_outcomes"],
            "joins_per_relay": dict(stats["joins_per_relay"]),
            "failovers": stats["failovers"],
            "rejoins": stats["rejoins"],
            "assignment": sample.get("assignment") or {},
            "leaves": stats["leaves"],
            "vanishes": stats["vanishes"],
            "errors": dict(stats["errors"]),
            "probe_connects": len(channels.aio),
            "session_connects": len(channels.aio),
            "not_member_stall_s": [],
            "not_member_join": 0,
            "not_member_heartbeat": 0,
            "views_ok": stats["views_ok"],
            "views_rejected": stats["views_rejected"],
            "health_accepted": stats["health_accepted"],
            "churn_incomplete": stats["churn_incomplete"],
            "churn_ok": int(stats.get("churn_ok") or 0),
            "recovery_ok": int(stats.get("recovery_ok") or 0),
            "probe_bytes": int(stats.get("probe_bytes") or 0),
            "bytes_to_relay": sent,
            "bytes_from_relay": received,
            "join_first_unix": stats.get("join_first_unix"),
            "join_last_unix": stats.get("join_last_unix"),
            "trainers": len(trainers),
            "synthetic_payload_bytes": payload_bytes,
            "synthetic_payload_sent": False,
        }
        try:
            _atomic_json(Path(manifest["out"]), body)
        except OSError:
            return

    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        dump_now()
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda *_signum, _frame: _request_stop())
    trainers_live = [
        Trainer(
            item, manifest, run, channels, trainer_budget(), budget_lock, stop, stats, assignment,
            assign_lock, probe_rt, verifier,
        )
        for item in trainers
    ]
    driver.trainers = trainers_live
    driver.thread.start()
    tasks = [asyncio.create_task(trainer.run()) for trainer in trainers_live]
    parent = manifest.get("parent_pid")
    watcher = asyncio.create_task(_watch_parent(int(parent) if parent else None, stop, take_sample))
    progress = asyncio.create_task(_progress(
        Path(manifest["progress_path"]), stats, assignment, assign_lock, channels, stop,
        run_nonce=str(manifest.get("run_nonce") or ""),
        pid=os.getpid(),
    ))

    async def _duration() -> None:
        try:
            await asyncio.wait_for(stop.wait(), max(0.0, float(manifest.get("duration") or 0)))
        except asyncio.TimeoutError:
            take_sample()
            stop.set()

    duration = asyncio.create_task(_duration())
    try:
        await asyncio.gather(watcher, duration, progress, *tasks)
    except Exception as exc:  # noqa: BLE001
        stats["errors"][error_key(exc)] = stats["errors"].get(error_key(exc), 0) + 1
    finally:
        dump_now()
        stop.set()
        driver.close()
        probe_rt.close()
        driver.thread.join(timeout=2)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for task in (watcher, duration, progress):
            if not task.done():
                task.cancel()
        await asyncio.gather(watcher, duration, progress, return_exceptions=True)
        probe_n = len(channels.aio)
        session_n = len(channels.aio)
        await channels.close()
    sent, received = channels.byte_snapshot()
    return {
        "pid": os.getpid(),
        "fd": sample.get("fd", fd_count()),
        "rss_bytes": sample.get("rss_bytes", rss_bytes()),
        "join_ok": stats["join_ok"],
        "join_latencies": stats["join_latencies"],
        "heartbeats_ok": stats["heartbeats_ok"],
        "heartbeats_fail": stats["heartbeats_fail"],
        "heartbeats_delivered": stats.get("heartbeats_delivered", 0),
        "logical_heartbeats_ok": stats.get("logical_heartbeats_ok", 0),
        "logical_heartbeats_fail": stats.get("logical_heartbeats_fail", 0),
        "refusals": stats["refusals"],
        "join_outcomes": stats["join_outcomes"],
        "joins_per_relay": stats["joins_per_relay"],
        "failovers": stats["failovers"],
        "rejoins": stats["rejoins"],
        "assignment": sample.get("assignment") or {key: value for key, value in assignment.items()},
        "leaves": stats["leaves"],
        "vanishes": stats["vanishes"],
        "errors": stats["errors"],
        "probe_connects": probe_n,
        "session_connects": session_n,
        "not_member_stall_s": [],
        "not_member_join": 0,
        "not_member_heartbeat": 0,
        "views_ok": stats["views_ok"],
        "views_rejected": stats["views_rejected"],
        "health_accepted": stats["health_accepted"],
        "churn_incomplete": stats["churn_incomplete"],
        "churn_ok": int(stats.get("churn_ok") or 0),
        "recovery_ok": int(stats.get("recovery_ok") or 0),
        "probe_bytes": int(stats.get("probe_bytes") or 0),
        "bytes_to_relay": sent,
        "bytes_from_relay": received,
        "join_first_unix": stats.get("join_first_unix"),
        "join_last_unix": stats.get("join_last_unix"),
        "trainers": len(trainers),
        "synthetic_payload_bytes": payload,
        "synthetic_payload_sent": False,
    }
