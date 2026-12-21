"""Front worker processes of one relay (design: RELAY_WORKERS.md, part 1).

Selected only by the sealed ``relay_tier_policy["worker_processes"]`` (an integer from 2 to 16).
Absent, or 1: nothing in this module runs and the relay is the one process it was.

With N >= 2 the relay process (the WRITER) keeps every piece of relay state and listens only on a
local socket; N worker processes share the relay's public port (SO_REUSEPORT) with the relay's own
transport keys, and

  * serve ``TrunkFetchVersion`` of a mirrored fragment themselves, from the relay's trunk database
    and blob directory opened read only, after one small call to the writer that runs the mirror's
    rate-limited sync, answers the guarded head and hands out the record proofs;
  * pass every other call to the writer unchanged (request bytes, metadata, deadline, cancellation,
    status, trailing metadata), with the caller's transport address and client certificate in two
    metadata keys that the writer accepts from its local socket only.

Workers hold no relay state, decide nothing about grants, sessions, heads or membership, and are
supervised: one that exits is started again; the writer does not depend on any of them.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

import grpc

logger = logging.getLogger(__name__)

SEALED_KEY = "worker_processes"
MAX_WORKERS = 16
FW_PEER = "x-mesh-fw-peer"
FW_CERT = "x-mesh-fw-cert-bin"
FW_PREFIX = "x-mesh-fw-"
WORKER_TRAILER = "x-mesh-relay-worker"
LOCAL_SERVICE = "mesh.relayworker.v1.Local"
PREPARE_METHOD = f"/{LOCAL_SERVICE}/TrunkFetchPrepare"
PROOFS_METHOD = f"/{LOCAL_SERVICE}/TrunkRecordProofs"
FETCH_METHOD = "/mesh.backbone.Backbone/TrunkFetchVersion"
# A worker may reuse the writer's answer for the same (fragment, since, limit) for at most this
# long, and never longer than the mirror's own pull interval (the staleness a mirror already has).
PREPARE_TTL_CAP_S = 0.2
UPSTREAM_CONNECTIONS = 4
_MAX_MESSAGE = 512 * 1024 * 1024
_SKIP_MD = ("user-agent", "content-type", "te", "grpc-", ":")


def sealed_worker_count(run_object: Mapping[str, Any] | None) -> int:
    """Worker processes the run object seals: 0 when absent or 1 (the relay is one process)."""
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    if not isinstance(pol, Mapping) or SEALED_KEY not in pol:
        return 0
    n = pol[SEALED_KEY]
    if type(n) is not int or not 1 <= n <= MAX_WORKERS:
        raise ValueError(f"relay_tier_policy.{SEALED_KEY} must be an integer 1..{MAX_WORKERS}, got {n!r}")
    return 0 if n == 1 else n


def fetch_page_limit(max_records: int) -> int:
    """The effective record limit of one TrunkFetchVersion page (same rule as the relay's handler)."""
    raw_cap = os.environ.get("MESH_TRUNK_FETCH_MAX_RECORDS_PER_PAGE", "24").strip()
    try:
        page_cap = int(raw_cap)
    except ValueError:
        page_cap = 24
    req_limit = int(max_records)
    if page_cap > 0:
        return min(req_limit, page_cap) if req_limit > 0 else page_cap
    return req_limit


def _is_local_peer(context) -> bool:
    try:
        # a client of a local socket has no address of its own: "unix:" or "unix-abstract:" by platform
        return str(context.peer() or "").startswith(("unix:", "unix-abstract:"))
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------------------------
# Writer side
# --------------------------------------------------------------------------------------------
class ForwardedContext:
    """A servicer context whose transport peer and client certificate are the ones a worker saw."""

    def __init__(self, inner, peer: str, cert_pem: bytes | None, metadata: tuple):
        self._inner = inner
        self._fw_peer = peer
        self._fw_cert = cert_pem
        self._fw_md = metadata

    def peer(self):
        return self._fw_peer

    def auth_context(self):
        return {"x509_pem_cert": [self._fw_cert]} if self._fw_cert else {}

    def peer_identities(self):
        return None

    def invocation_metadata(self):
        return self._fw_md

    def __getattr__(self, name):
        return getattr(self._inner, name)


def make_forward_interceptor(local_handler=None):
    """Writer side: calls from the local socket carry the caller's address and certificate in
    metadata; the same keys from any other transport are refused. The writer's local methods
    (``local_handler``) are answered here, before any other interceptor, to local callers only."""

    def _wrap(context):
        md = tuple(context.invocation_metadata() or ())
        has_fw = any(str(k).lower().startswith(FW_PREFIX) for k, _ in md)
        if not _is_local_peer(context):
            if has_fw:
                context.abort(grpc.StatusCode.PERMISSION_DENIED, "forwarded-caller metadata is accepted from the relay's own workers only")
            return context
        if not has_fw:
            return context  # the writer's own probe or a local tool: a plain local caller
        peer, cert = "", None
        rest = []
        for k, v in md:
            lk = str(k).lower()
            if lk == FW_PEER:
                peer = str(v)
            elif lk == FW_CERT:
                cert = bytes(v)
            elif not lk.startswith(FW_PREFIX):
                rest.append((k, v))
        return ForwardedContext(context, peer, cert, tuple(rest))

    class _Forward(grpc.ServerInterceptor):
        def intercept_service(self, continuation, handler_call_details):
            if local_handler is not None and handler_call_details.method.startswith(f"/{LOCAL_SERVICE}/"):
                return local_handler.service(handler_call_details)
            handler = continuation(handler_call_details)
            if handler is None:
                return None
            kind = ("stream" if handler.request_streaming else "unary") + "_" + ("stream" if handler.response_streaming else "unary")
            inner = getattr(handler, kind)

            def behavior(request_or_iterator, context):
                return inner(request_or_iterator, _wrap(context))

            return getattr(grpc, kind + "_rpc_method_handler")(
                behavior, request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

    return _Forward()


class _LocalHandler(grpc.GenericRpcHandler):
    """Writer side of a worker's trunk fetch: the stateful part of ``TrunkFetchVersion``."""

    def __init__(self, servicer):
        self.servicer = servicer

    def service(self, handler_call_details):
        if handler_call_details.method == PREPARE_METHOD:
            return grpc.unary_unary_rpc_method_handler(self._prepare)
        if handler_call_details.method == PROOFS_METHOD:
            return grpc.unary_unary_rpc_method_handler(self._proofs)
        return None

    def _guard(self, context):
        md = context.invocation_metadata() or ()
        if not _is_local_peer(context) or any(str(k).lower().startswith(FW_PREFIX) for k, _ in md):
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "local worker calls only")

    def _prepare(self, raw, context):
        from mesh.runtime.backbone import trunk_home as th
        from mesh.runtime.backbone.server import ForeignRunError, StaleGenerationError

        self._guard(context)
        req = json.loads(raw)
        run_id, f = str(req["run_id"]), int(req["fragment_id"])
        since, limit = int(req["since_version"]), int(req["limit"]) or th.DEFAULT_FETCH_MAX_RECORDS
        svc = self.servicer
        try:
            svc._run(run_id)
        except ForeignRunError:
            # as the writer answers it itself: nothing of the caller's text comes back
            return json.dumps({"abort": ["PERMISSION_DENIED", "not_this_relays_run"]}).encode()
        except StaleGenerationError as exc:
            svc._note_stale_reject(exc, "TrunkFetchVersion")
            return json.dumps({"abort": ["FAILED_PRECONDITION", f"stale_generation:{exc.run_id}:live={exc.live}"]}).encode()
        if svc._unknown_fragments([f]):
            return json.dumps({"abort": ["INVALID_ARGUMENT", "unknown_fragment: not a fragment of this run"]}).encode()
        home = svc.trunk_home()
        if home is None or home.is_home(f) or not getattr(home, "single_head_check", False):
            return b'{"proxy":true}'
        if bool(req.get("include_blobs")) and svc._trunk_egress_meter(run_id) is not None:
            return b'{"proxy":true}'  # sealed per-caller egress budget: counted in the writer
        try:
            home._mirror_sync(run_id, f)
            head = home._guarded_head(run_id, f)
        except th.MirrorRegressed as exc:
            return json.dumps({"abort": ["FAILED_PRECONDITION", f"mirror_regressed:{exc}"]}).encode()
        top = min(int(head["version"]), since + limit)
        proofs = svc._trunk_auth().proofs_for_records(
            run_id, [{"fragment_id": f, "version": v} for v in range(since + 1, top + 1)])
        return json.dumps({
            "head": head, "proofs": proofs, "proofs_through": top,
            "ttl_s": min(PREPARE_TTL_CAP_S, max(0.0, float(home.mirror_pull_min_s))),
        }).encode()

    def _proofs(self, raw, context):
        self._guard(context)
        req = json.loads(raw)
        f = int(req["fragment_id"])
        proofs = self.servicer._trunk_auth().proofs_for_records(
            str(req["run_id"]), [{"fragment_id": f, "version": int(v)} for v in req["versions"]][:4096])
        return json.dumps({"proofs": proofs}).encode()


def _socket_path(store_path: str, port: int) -> str:
    """A socket path short enough for every platform (104 bytes on some), private to this user."""
    base = Path(store_path).resolve().parent / "relay_workers"
    cand = base / f"w{int(port)}.sock"
    if len(str(cand).encode()) < 96:
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(base, 0o700)
        return str(cand)
    short = tempfile.mkdtemp(prefix="mrw-", dir=(None if len(tempfile.gettempdir().encode()) <= 64 else "/tmp"))
    os.chmod(short, 0o700)
    return str(Path(short) / f"w{int(port)}.sock")


class WorkerSupervisor:
    """Starts the N workers of one relay, starts a worker again when it exits, stops them all."""

    def __init__(self, n: int, spec: dict, *, python: str | None = None):
        self.n = int(n)
        self.spec = dict(spec)
        self.python = python or sys.executable
        self.procs: dict[int, subprocess.Popen] = {}
        self.restarts = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._watch, name="relay-worker-supervisor", daemon=True)
        self._spec_path = Path(self.spec["socket"]).with_suffix(".spec.json")
        # Sealed relay_capacity.worker_health_probe_ms only (spec["health_probe_s"]; absent: no probe, as before):
        # a worker that is alive and does not answer on its own local socket is ended, and so started again.
        self.stuck_kills = 0
        self._spawned_at: dict[int, float] = {}
        self._probe_fails: dict[int, int] = {}
        self._health_thread = threading.Thread(target=self._health, name="relay-worker-health", daemon=True)

    def _spawn(self, idx: int) -> None:
        argv = [self.python, "-u", "-m", "mesh.runtime.backbone.relay_workers", "--spec", str(self._spec_path), "--index", str(idx)]
        self._ready_path(idx).unlink(missing_ok=True)
        # the worker writes to the relay's own log (inherited), with the relay's environment and keys
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, env=dict(os.environ), cwd=os.getcwd())
        self.procs[idx] = proc
        self._spawned_at[idx] = time.monotonic()
        self._probe_fails.pop(idx, None)
        logger.info("RELAY_WORKER_STARTED index=%d pid=%d port=%s", idx, proc.pid, self.spec["port"])

    def start(self) -> None:
        self._spec_path.write_text(json.dumps({**self.spec, "parent_pid": os.getpid()}), encoding="utf-8")
        os.chmod(self._spec_path, 0o600)
        with self._lock:
            for idx in range(self.n):
                self._spawn(idx)
        self._thread.start()
        if self.spec.get("health_probe_s"):
            self._health_thread.start()

    def _health(self) -> None:
        """Every probe period: one call to each worker's own local socket. A worker that gives no answer at
        all three times in a row (a stopped or hung process still holds its share of the public port, and
        the kernel keeps handing it connections) is ended by its pid; the watch loop starts it again."""
        import grpc
        period = float(self.spec["health_probe_s"])
        timeout = min(2.0, max(0.3, period))
        while not self._stop.wait(period):
            with self._lock:
                live = {i: p for i, p in self.procs.items() if p.poll() is None}
                ages = dict(self._spawned_at)
            for idx, proc in live.items():
                path = worker_probe_socket(self.spec, idx)
                if not self._ready_path(idx).exists() or not os.path.exists(path) or time.monotonic() - ages.get(idx, 0.0) < 5.0:
                    continue
                answered = True
                channel = grpc.insecure_channel(f"unix:{path}")
                try:
                    channel.unary_unary("/mesh.backbone.Backbone/Ping")(b"", timeout=timeout)
                except grpc.RpcError as exc:
                    code = exc.code() if callable(getattr(exc, "code", None)) else None
                    # any answer of the worker, a refusal included, is an answer
                    answered = code not in (grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE)
                finally:
                    channel.close()
                if answered:
                    self._probe_fails.pop(idx, None)
                    continue
                self._probe_fails[idx] = self._probe_fails.get(idx, 0) + 1
                if self._probe_fails[idx] >= 3 and proc.poll() is None and not self._stop.is_set():
                    logger.error("RELAY_WORKER_STUCK index=%d pid=%d: no answer to %d probes; ending it", idx, proc.pid, self._probe_fails[idx])
                    self.stuck_kills += 1
                    self._probe_fails.pop(idx, None)
                    try:
                        proc.kill()
                    except OSError:
                        pass

    def _ready_path(self, idx: int) -> Path:
        return Path(f"{self.spec['socket']}.ready.{int(idx)}")

    def wait_ready(self, timeout_s: float = 60.0) -> bool:
        """True when every worker has bound the public port and started serving."""
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline and not self._stop.is_set():
            if all(self._ready_path(i).exists() for i in range(self.n)):
                return True
            time.sleep(0.05)
        return False

    def pids(self) -> dict[int, int]:
        with self._lock:
            return {i: p.pid for i, p in self.procs.items() if p.poll() is None}

    def _watch(self) -> None:
        backoff: dict[int, float] = {}
        while not self._stop.wait(0.2):
            with self._lock:
                for idx, proc in list(self.procs.items()):
                    rc = proc.poll()
                    if rc is None:
                        backoff.pop(idx, None)
                        continue
                    due = backoff.get(idx)
                    now = time.monotonic()
                    if due is None:
                        logger.warning("RELAY_WORKER_EXITED index=%d pid=%d code=%s; starting it again", idx, proc.pid, rc)
                        backoff[idx] = now + (0.0 if self.restarts < self.n else 1.0)
                        continue
                    if now >= due and not self._stop.is_set():
                        self.restarts += 1
                        backoff.pop(idx, None)
                        self._spawn(idx)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            procs = list(self.procs.values())
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except OSError:
                    pass
        deadline = time.monotonic() + 5.0
        for proc in procs:
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        for path in (self._spec_path, Path(self.spec["socket"]), *(self._ready_path(i) for i in range(self.n))):
            try:
                path.unlink()
            except OSError:
                pass
        parent = Path(self.spec["socket"]).parent
        if parent.name.startswith("mrw-"):  # the private temporary directory of a long store path
            try:
                parent.rmdir()
            except OSError:
                pass


def attach_writer(server, servicer, config, n: int, *, listen_host: str, tls_binding: dict | None):
    """Bind the writer to its local socket and return (socket target, supervisor not yet started)."""
    if not int(config.port):
        raise RuntimeError("relay worker processes need a fixed public port")
    store = getattr(servicer, "store", None)
    if store is None or not getattr(store, "path", None):
        raise RuntimeError("relay worker processes need the relay's durable store")
    sock = _socket_path(str(store.path), int(config.port))
    try:
        os.unlink(sock)
    except OSError:
        pass
    if not server.add_insecure_port(f"unix:{sock}"):
        raise RuntimeError(f"relay writer could not bind its local socket {sock}")
    spec = {
        "socket": sock, "listen_host": listen_host, "port": int(config.port),
        "store_path": str(store.path), "blob_root": str(store.blobs.root),
        "tls_binding": tls_binding, "threads": max(64, int(getattr(config, "workers", 64) or 64)),
    }
    return f"unix:{sock}", WorkerSupervisor(n, spec)


def local_handler(servicer):
    return _LocalHandler(servicer)


# --------------------------------------------------------------------------------------------
# Worker process
# --------------------------------------------------------------------------------------------
def _method_table() -> dict[str, tuple[bool, bool]]:
    """Full method name -> (request is a stream, response is a stream) for the services we know."""
    table: dict[str, tuple[bool, bool]] = {}
    mods = []
    try:
        from mesh.runtime.backbone import backbone_pb2
        mods.append(backbone_pb2)
    except Exception:  # noqa: BLE001
        pass
    try:
        from mesh.runtime.backbone import dyn_pb2
        mods.append(dyn_pb2)
    except Exception:  # noqa: BLE001
        pass
    for mod in mods:
        for svc in mod.DESCRIPTOR.services_by_name.values():
            for m in svc.methods:
                table[f"/{svc.full_name}/{m.name}"] = (bool(m.client_streaming), bool(m.server_streaming))
    # The services a relay mounts beside these that have no descriptor here.  Passed on as byte
    # streams both ways, as every method outside the table was before.
    for name in OTHER_WRITER_METHODS:
        table.setdefault(name, (True, True))
    return table


# Every method the writer process can serve is in the table above: its two descriptor files, and
# these.  A worker answers UNIMPLEMENTED itself for any other name (WorkerFront.service): a method
# name is the caller's own text, the worker used to keep a call object per name, and the gRPC
# library's channel to the writer keeps every distinct method path it is asked to call.  A service
# newly mounted on the relay's server must be added here or it is not reachable through a worker
# (tests/runtime/test_worker_front_method_cache.py checks the constants against their modules).
OTHER_WRITER_METHODS = (
    "/mesh.dyn.v1.DynRelayMembership/AdmitRelay",
    "/mesh.dyn.v1.DynRelayMembership/RemoveRelay",
    "/mesh.dyn.v1.DynRelayMembership/GetAdmissionAudit",
    "/mesh.dyn.v1.DynBootstrap/GetRecord",
    "/mesh.IndexerFAA/Exchange",
)


def _code(name: str):
    return getattr(grpc.StatusCode, str(name), grpc.StatusCode.UNKNOWN)


class _Abort(Exception):
    def __init__(self, code, details: str, trailing=()):
        self.code, self.details, self.trailing = code, details, tuple(trailing)


class WorkerFront(grpc.GenericRpcHandler):
    """Everything a worker serves: the local trunk fetch, and the pass-through of every other call."""

    def __init__(self, spec: Mapping[str, Any], index: int):
        self.spec = dict(spec)
        self.index = int(index)
        self.tag = f"{os.getpid()}"
        # Several connections to the writer, used in turn: one connection makes every call of this
        # worker share one flow-control window, and a large offer then delays the small calls behind it.
        self.channels = [grpc.insecure_channel(
            f"unix:{self.spec['socket']}",
            options=[("grpc.max_send_message_length", _MAX_MESSAGE), ("grpc.max_receive_message_length", _MAX_MESSAGE),
                     ("grpc.use_local_subchannel_pool", 1), ("mesh.worker_lane", i)],
        ) for i in range(max(1, int(self.spec.get("writer_connections", UPSTREAM_CONNECTIONS))))]
        self.channel = self.channels[0]
        self._turn = 0
        self.table = _method_table()
        self._calls: dict[tuple, Any] = {}
        self._proof_cache: dict[tuple, Any] = {}    # (run, fragment, version) -> proof; a stored proof never changes
        self._prepare_call = self.channel.unary_unary(PREPARE_METHOD)
        self._proofs_call = self.channel.unary_unary(PROOFS_METHOD)
        self._prep_lock = threading.Lock()
        self._prep: dict[tuple, dict] = {}        # key -> {"lock", "at", "value"}
        self._local = threading.local()
        self.counters = {"fetch_local": 0, "fetch_proxied": 0, "proxied": 0, "prepare_calls": 0, "prepare_reused": 0}

    # ---- pass-through -------------------------------------------------------------------
    def _upstream(self, method: str, kind: str):
        self._turn = lane = (self._turn + 1) % len(self.channels)
        hit = self._calls.get((method, kind, lane))
        if hit is None:
            hit = getattr(self.channels[lane], kind)(method)
            self._calls[(method, kind, lane)] = hit
        return hit

    def _metadata(self, context) -> list:
        out = []
        for k, v in context.invocation_metadata() or ():
            lk = str(k).lower()
            if lk.startswith(FW_PREFIX) or lk.startswith(_SKIP_MD):
                continue
            out.append((k, v))
        out.append((FW_PEER, str(context.peer() or "")))
        try:
            certs = (context.auth_context() or {}).get("x509_pem_cert")
        except Exception:  # noqa: BLE001
            certs = None
        if certs:
            out.append((FW_CERT, bytes(certs[0])))
        return out

    @staticmethod
    def _timeout(context):
        left = context.time_remaining()
        return None if left is None else max(0.001, float(left))

    def _trailer(self, context, upstream=None, served: str = "writer") -> None:
        md = []
        if upstream is not None:
            try:
                md = [(k, v) for k, v in (upstream.trailing_metadata() or ()) if not str(k).lower().startswith("grpc-")]
            except Exception:  # noqa: BLE001
                md = []
        md.append((WORKER_TRAILER, f"{self.tag}:{served}"))
        context.set_trailing_metadata(md)

    @staticmethod
    def _initial(context, upstream) -> None:
        """The writer's initial metadata (a relay's Ping answers its peer id there) goes out unchanged."""
        try:
            md = [(k, v) for k, v in (upstream.initial_metadata() or ()) if not str(k).lower().startswith(_SKIP_MD)]
        except Exception:  # noqa: BLE001
            return
        if md:
            context.send_initial_metadata(md)

    def _fail(self, context, exc) -> None:
        self._trailer(context, exc if hasattr(exc, "trailing_metadata") else None)
        code = exc.code() if callable(getattr(exc, "code", None)) else grpc.StatusCode.UNAVAILABLE
        details = exc.details() if callable(getattr(exc, "details", None)) else "relay writer unreachable"
        context.abort(code or grpc.StatusCode.UNAVAILABLE, details or "")

    def _caller_stream(self, request_iterator, upstream_calls: list, ended: threading.Event):
        """The caller's request stream as the request stream of the call to the writer. When the CALLER's
        stream ends in an error (the caller is gone or cancelled its call) the call to the writer is
        cancelled and the stream simply ends: without this the network library's own request thread logs
        "Exception iterating requests!" at error level with a traceback and no word of who was gone (the two
        unexplained lines of rung 8e0359b05_t02_s202, 78 ms after the calling relay was killed)."""
        try:
            for item in request_iterator:
                yield item
        except grpc.RpcError:
            ended.set()
            self.counters["caller_stream_ended"] = self.counters.get("caller_stream_ended", 0) + 1
            for call in list(upstream_calls):
                call.cancel()

    def _pass_unary_out(self, method: str, kind: str):
        def behavior(request_or_iterator, context):
            self.counters["proxied"] += 1
            calls, ended = [], threading.Event()
            if kind.startswith("stream_"):
                request_or_iterator = self._caller_stream(request_or_iterator, calls, ended)
            fut = self._upstream(method, kind).future(request_or_iterator, timeout=self._timeout(context), metadata=self._metadata(context))
            calls.append(fut)
            if ended.is_set():
                fut.cancel()
            context.add_callback(fut.cancel)
            try:
                response = fut.result()
            except grpc.RpcError as exc:
                self._fail(context, exc)
                return None
            except grpc.FutureCancelledError:
                context.abort(grpc.StatusCode.CANCELLED, "cancelled")
                return None
            self._initial(context, fut)
            self._trailer(context, fut)
            return response

        return behavior

    def _pass_stream_out(self, method: str, kind: str):
        def behavior(request_or_iterator, context):
            self.counters["proxied"] += 1
            calls, ended = [], threading.Event()
            if kind.startswith("stream_"):
                request_or_iterator = self._caller_stream(request_or_iterator, calls, ended)
            stream = self._upstream(method, kind)(request_or_iterator, timeout=self._timeout(context), metadata=self._metadata(context))
            calls.append(stream)
            if ended.is_set():
                stream.cancel()
            context.add_callback(stream.cancel)
            try:
                first = True
                for item in stream:
                    if first:
                        self._initial(context, stream)
                        first = False
                    yield item
            except grpc.RpcError as exc:
                self._fail(context, exc)
                return
            self._trailer(context, stream)

        return behavior

    def service(self, handler_call_details):
        method = handler_call_details.method
        if method.startswith(f"/{LOCAL_SERVICE}/"):
            return None  # the writer's local methods are not reachable from outside
        if method == FETCH_METHOD:
            return grpc.unary_stream_rpc_method_handler(self._fetch)
        if method not in self.table:
            return None  # no method of the writer has this name: UNIMPLEMENTED, and the writer is not asked
        req_stream, resp_stream = self.table.get(method, (True, True))
        kind = ("stream" if req_stream else "unary") + "_" + ("stream" if resp_stream else "unary")
        behavior = self._pass_stream_out(method, kind) if resp_stream else self._pass_unary_out(method, kind)
        return getattr(grpc, kind + "_rpc_method_handler")(behavior)

    # ---- the local trunk fetch ----------------------------------------------------------
    def _db(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            uri = "file:%s?mode=ro" % os.path.abspath(self.spec["store_path"])
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=5.0)
            conn.execute("PRAGMA query_only=1")
            self._local.conn = conn
        return conn

    def _drop_db(self) -> None:
        conn = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def _prepare(self, run_id: str, f: int, since: int, limit: int, include_blobs: bool, timeout) -> dict:
        # The writer's answer (sync done, guarded head) holds for every fetch of the fragment, whatever
        # its since and limit; the proofs it carries are kept per version (_proof_cache).
        key = (run_id, f, include_blobs)
        with self._prep_lock:
            slot = self._prep.get(key)
            if slot is None:
                slot = self._prep[key] = {"lock": threading.Lock(), "at": 0.0, "value": None}
                if len(self._prep) > 4096:
                    cutoff = time.monotonic() - 2.0
                    for k in [k for k, s in self._prep.items() if s["at"] < cutoff and k != key]:
                        self._prep.pop(k, None)
        with slot["lock"]:  # one call to the writer for concurrent identical fetches
            value = slot["value"]
            if value is not None and time.monotonic() - slot["at"] < float(value.get("ttl_s", 0.0)):
                self.counters["prepare_reused"] += 1
                return value
            self.counters["prepare_calls"] += 1
            raw = self._prepare_call(json.dumps({
                "run_id": run_id, "fragment_id": f, "since_version": since, "limit": limit, "include_blobs": include_blobs,
            }).encode(), timeout=timeout)
            value = json.loads(raw)
            for pkey, proof in (value.pop("proofs", None) or {}).items():
                self._proof_cache[(run_id, pkey)] = proof
            if len(self._proof_cache) > 65536:
                self._proof_cache.clear()
            slot["value"], slot["at"] = (value if "head" in value else None), time.monotonic()
            return value

    def _blob(self, cid: str):
        from mesh.runtime.backbone.store import BlobStore

        path = os.path.join(self.spec["blob_root"], BlobStore.blob_relpath(cid))
        try:
            with open(path, "rb") as handle:
                payload = handle.read()
        except OSError:
            return None
        return payload if BlobStore.cid_of(payload) == cid else None

    def _fetch_local(self, request, context):
        """The items of one fetch, or None when the writer must serve it. Raises _Abort."""
        from mesh.runtime.backbone import trunk_home as th
        from mesh.runtime.backbone.store import BackboneStore

        md = {str(k).lower(): v for k, v in (context.invocation_metadata() or ())}
        if str(md.get("x-mesh-trunk-peer-sync", "")).strip() == "1":
            return None  # relay-to-relay mode: authenticated and served by the writer
        run_id, f, since = str(request.run_id), int(request.fragment_id), int(request.since_version)
        include_blobs = bool(request.include_blobs)
        limit = fetch_page_limit(int(request.max_records)) or th.DEFAULT_FETCH_MAX_RECORDS
        prep = self._prepare(run_id, f, since, limit, include_blobs, self._timeout(context))
        if prep.get("abort"):
            raise _Abort(_code(prep["abort"][0]), str(prep["abort"][1]))
        if "head" not in prep:
            return None
        head = prep["head"]
        try:
            rows = self._db().execute(
                f"SELECT {BackboneStore._TRUNK_VER_COLS} FROM trunk_versions "
                "WHERE run_id=? AND fragment_id=? AND version>? AND version<=? AND committed=1 "
                "ORDER BY version ASC LIMIT ?",
                (run_id, f, since, int(head["version"]), limit),
            ).fetchall()
        except sqlite3.Error:
            self._drop_db()
            return None
        records = []
        for raw_row in rows:
            row = BackboneStore._trunk_ver_row(raw_row)
            blob = None
            available = bool(row["blob_cid"]) and row["blob_retained"]
            if available and include_blobs:
                blob = self._blob(row["blob_cid"])
                if blob is None:
                    return None  # not on this relay's disk: the writer pulls it from the home
            records.append({
                "record": json.loads(row["record_json"]), "record_hash": row["record_hash"],
                "version": row["version"], "kind": row["kind"], "blob_cid": row["blob_cid"],
                "blob_available": bool(available), "blob_bytes": int(row["blob_bytes"]), "blob": blob,
            })
        wanted = [f"{f}:{int(r['version'])}" for r in records]
        missing = [int(k.split(":")[1]) for k in wanted if (run_id, k) not in self._proof_cache]
        if missing:  # asked once per version: a version without a stored proof is asked again (it may arrive)
            more = json.loads(self._proofs_call(json.dumps({"run_id": run_id, "fragment_id": f, "versions": missing}).encode(), timeout=self._timeout(context)))
            for pkey, proof in (more.get("proofs") or {}).items():
                self._proof_cache[(run_id, pkey)] = proof
        proofs = {k: self._proof_cache[(run_id, k)] for k in wanted if (run_id, k) in self._proof_cache}
        return records, head, proofs

    def _fetch(self, raw, context):
        from mesh.runtime.backbone import backbone_pb2 as pb
        from mesh.runtime.backbone import trunk_home as th
        from mesh.runtime.backbone.trunk_auth import RECORD_PROOFS_TRAILER

        try:
            request = pb.TrunkVersionRequest.FromString(raw)
            local = self._fetch_local(request, context)
        except _Abort as exc:
            context.set_trailing_metadata([(WORKER_TRAILER, f"{self.tag}:local")])
            context.abort(exc.code, exc.details)
            return
        except grpc.RpcError as exc:
            self._fail(context, exc)
            return
        except Exception:  # noqa: BLE001 - anything unexpected: the writer answers, as it always did
            logger.exception("relay worker: local trunk fetch failed; passing the call to the writer")
            local = None
        if local is None:
            self.counters["fetch_proxied"] += 1
            yield from self._pass_stream_out(FETCH_METHOD, "unary_stream")(raw, context)
            return
        self.counters["fetch_local"] += 1
        records, head, proofs = local
        trailing = [(WORKER_TRAILER, f"{self.tag}:local")]
        if proofs:
            trailing.insert(0, (RECORD_PROOFS_TRAILER, json.dumps(proofs, sort_keys=True, separators=(",", ":"))))
        context.set_trailing_metadata(trailing)
        for item in th.version_items(records, head):
            yield item.SerializeToString()


def _parent_watch(parent_pid: int, server, spec: Mapping[str, Any], index: int) -> None:
    while True:
        time.sleep(0.5)
        if os.getppid() != parent_pid:
            logger.warning("relay worker: the relay process is gone; stopping")
            server.stop(grace=0)
            # a killed relay cannot remove its local socket files: its workers do, each its own and what is shared
            sock = Path(str(spec["socket"]))
            for path in (Path(f"{sock}.ready.{int(index)}"), sock.with_suffix(".spec.json"), sock):
                try:
                    path.unlink()
                except OSError:
                    pass
            if sock.parent.name.startswith("mrw-"):
                try:
                    sock.parent.rmdir()
                except OSError:
                    pass
            os._exit(0)


def worker_probe_socket(spec, index: int) -> str:
    """The local socket of one worker that only the relay's supervisor calls (sealed health probe)."""
    return f"{spec['socket']}.w{int(index)}"


def worker_switch_interval_s(spec) -> float:
    """A worker's interpreter switch interval: 0.5 ms, or what the relay put into the spec because its run
    seals relay_tier_policy.relay_capacity.switch_interval_us (mesh/control/relay_capacity.py)."""
    value = spec.get("switch_interval_s") if isinstance(spec, Mapping) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0005 <= value <= 0.005 else 0.0005


def worker_main(argv=None) -> int:
    import argparse
    from concurrent import futures

    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    parent = int(spec["parent_pid"])
    if os.getppid() != parent:
        return 0
    sys.setswitchinterval(worker_switch_interval_s(spec))
    front = WorkerFront(spec, args.index)
    interceptors = []
    binding = spec.get("tls_binding")
    if isinstance(binding, dict):
        from .tls import make_tls_run_binding_interceptor
        if binding.get("pq_kex") in ("preferred", "required"):
            # the worker speaks TLS under the same sealed key exchange mode as the relay that started it
            from . import pq_kex as _pq_kex_mode
            _pq_kex_mode.adopt_sealed_mode({"transport_security": {"pq_kex": binding["pq_kex"]}})
        interceptors.append(make_tls_run_binding_interceptor(
            bytes.fromhex(binding["run_genesis_hex"]), Path(binding["ca_path"]).read_bytes(),
            require_client_cert=bool(binding["require_client_cert"]),
        ))
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=int(spec.get("threads", 128)), thread_name_prefix="relay-worker"),
        interceptors=interceptors,
        options=[
            ("grpc.max_send_message_length", _MAX_MESSAGE),
            ("grpc.max_receive_message_length", _MAX_MESSAGE),
            ("grpc.keepalive_time_ms", 20000),
            ("grpc.keepalive_permit_without_calls", 1),
            ("grpc.http2.min_ping_interval_without_data_ms", 10000),
            ("grpc.http2.max_ping_strikes", 0),
            ("grpc.http2.min_recv_ping_interval_without_data_ms", 10000),
            ("grpc.so_reuseport", 1),
        ],
    )
    server.add_generic_rpc_handlers((front,))
    from .tls import add_grpc_server_port
    host = str(spec["listen_host"])
    address = f"[{host.strip('[]')}]" if ":" in host else host
    if not add_grpc_server_port(server, f"{address}:{int(spec['port'])}"):
        logger.error("relay worker could not bind %s:%s", address, spec["port"])
        return 2
    if spec.get("health_probe_s"):
        probe = worker_probe_socket(spec, args.index)
        try:
            os.unlink(probe)
        except OSError:
            pass
        if not server.add_insecure_port(f"unix:{probe}"):
            logger.warning("relay worker %d could not bind its probe socket; it is not probed", args.index)
    server.start()
    Path(f"{spec['socket']}.ready.{int(args.index)}").write_text(str(os.getpid()), encoding="utf-8")
    threading.Thread(target=_parent_watch, args=(parent, server, spec, args.index), name="relay-worker-parent-watch", daemon=True).start()
    logger.info("RELAY_WORKER_UP index=%d pid=%d port=%s", args.index, os.getpid(), spec["port"])
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    ticks = 0
    while not stop.wait(1.0):
        ticks += 1
        if ticks % 60 == 0:  # once a minute, in the relay's log: what this worker served itself
            logger.info("RELAY_WORKER_COUNTERS index=%d pid=%d %s", args.index, os.getpid(), json.dumps(front.counters, sort_keys=True))
    server.stop(grace=1.0).wait(3.0)
    logger.info("RELAY_WORKER_STOPPED index=%d counters=%s", args.index, json.dumps(front.counters, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(worker_main())
