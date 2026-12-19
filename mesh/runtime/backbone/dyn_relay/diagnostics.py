"""AT-31 relay-side application byte counters on a loopback diagnostic API.

Counts every backbone RPC on the relay port, including non-dyn methods,
rejected requests and emitted responses. HTTP/2, TLS and TCP overhead are
excluded. POST reset atomically returns the interval it clears, with that
interval's reset_generation; the next GET is in the following generation.
Consumers must compare process/reset generations before taking GET deltas.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import grpc
import logging

log = logging.getLogger(__name__)


class ByteCounters:
    def __init__(self, peer_id):
        self.peer_id = peer_id.hex()
        self.lock = threading.Lock()
        self.process_generation = uuid.uuid4().hex
        self.reset_generation = 0
        self.ingress = self.egress = 0
        self.started_unix_ms = time.time_ns() // 1_000_000
        self.rpc_statuses = Counter()
        self.rpc_inflight = 0
        self.refusal_reasons = Counter()
        self.refusal_events = deque(maxlen=128)

    def refusal(self, stage, status, detail, **fields):
        # [DECISION] Bounded, local diagnostics remain available with tracing
        # disabled. No request bodies or credentials enter this observation.
        reason = f"{stage}:{int(status)}:{detail}"
        with self.lock:
            if reason not in self.refusal_reasons and len(self.refusal_reasons) >= 256:
                reason = "other"
            self.refusal_reasons[reason] += 1
            self.refusal_events.append(dict(unix_ms=time.time_ns() // 1_000_000,
                                            stage=stage, status=int(status),
                                            detail=detail, **fields))
        if stage == "Heartbeat" or stage == "dispatch.Heartbeat":
            log.warning("dyn refusal stage=%s status=%s detail=%s fields=%s",
                        stage, int(status), detail, fields)

    def add(self, direction, size):
        with self.lock:
            if direction == "ingress":
                self.ingress += size
            elif direction == "egress":
                self.egress += size
            else:
                raise ValueError("unknown byte direction")

    def sample(self, *, reset=False):
        with self.lock:
            sample = dict(
                peer_id=self.peer_id,
                pid=os.getpid(),
                process_generation=self.process_generation,
                reset_generation=self.reset_generation,
                started_unix_ms=self.started_unix_ms,
                sample_unix_ms=time.time_ns() // 1_000_000,
                sample_monotonic_ns=time.monotonic_ns(),
                ingress_bytes=self.ingress,
                egress_bytes=self.egress,
                source="relay_grpc_serialized_messages",
                rpc_statuses=dict(self.rpc_statuses),
                rpc_inflight=self.rpc_inflight,
                refusal_reasons=dict(self.refusal_reasons),
                refusal_events=list(self.refusal_events),
            )
            if hasattr(self, "admission_slots"):
                sample["admission_slots"] = self.admission_slots
                sample["thread_switch_seconds"] = sys.getswitchinterval()
            # Atomic read-and-clear: the returned interval owns every byte
            # preceding this reset; the next generation starts at zero.
            if reset:
                self.reset_generation += 1
                self.ingress = self.egress = 0
                self.rpc_statuses.clear()
                self.refusal_reasons.clear()
                self.refusal_events.clear()
        snapshot = getattr(self, "runtime_snapshot", None)
        if snapshot is not None:
            sample["runtime"] = snapshot()
        return sample


class TrafficInterceptor(grpc.ServerInterceptor):
    def __init__(self, counters):
        self.counters = counters

    def intercept_service(self, continuation, details):
        handler = continuation(details)
        if handler is None:
            return None

        def decode(raw):
            self.counters.add("ingress", len(raw))
            return (
                handler.request_deserializer(raw)
                if handler.request_deserializer
                else raw
            )

        def encode(value):
            raw = (
                handler.response_serializer(value)
                if handler.response_serializer
                else value
            )
            self.counters.add("egress", len(raw))
            return raw

        kind = (
            ("stream" if handler.request_streaming else "unary")
            + "_"
            + ("stream" if handler.response_streaming else "unary")
        )
        factory = getattr(grpc, kind + "_rpc_method_handler")
        behavior = getattr(handler, kind)
        if kind == "unary_unary":
            original_behavior = behavior

            def behavior(request, context):
                began = time.monotonic()
                with self.counters.lock:
                    self.counters.rpc_inflight += 1
                try:
                    result = original_behavior(request, context)
                    try:
                        if hasattr(result, "status"):
                            status = int(result.status)
                            with self.counters.lock:
                                self.counters.rpc_statuses[f"{details.method}:{status}"] += 1
                            if details.method.endswith("/Heartbeat") and status not in (0, 33):
                                fields = dict(elapsed_s=time.monotonic() - began)
                                try:
                                    from .. import dyn_pb2
                                    from mesh.wire import envelope
                                    msg = dyn_pb2.Rpc.FromString(request) if isinstance(request, bytes) else request
                                    auth = envelope.open_envelope(msg.signed_rpc_auth)["_body"]
                                    fields.update(participant=auth["participant_id"], sequence=auth["sequence"])
                                except Exception:
                                    pass
                                dispatcher = getattr(self.counters, "dispatcher", None)
                                fields["dispatcher_running"] = getattr(dispatcher, "_running", None)
                                fields["caller_active"] = context.is_active() if context is not None else None
                                fields["caller_remaining_s"] = context.time_remaining() if context is not None else None
                                self.counters.refusal("dispatch.Heartbeat", status,
                                                      "returned status", **fields)
                    except Exception:
                        pass  # Observation, including status conversion, cannot change a reply.
                    return result
                finally:
                    with self.counters.lock:
                        self.counters.rpc_inflight -= 1

        trace = getattr(self.counters, "trace", None)
        if kind == "unary_unary" and trace is not None and trace.fd is not None:
            original = behavior

            def behavior(request, context):
                fields = dict(method=details.method)
                try:
                    from .. import dyn_pb2
                    from mesh.wire import envelope
                    msg = (dyn_pb2.JoinReq if details.method.endswith("/Join") else dyn_pb2.Rpc)
                    msg = msg.FromString(request) if isinstance(request, bytes) else request
                    auth = envelope.open_envelope(msg.signed_rpc_auth)["_body"]
                    fields.update(participant=auth["participant_id"], sequence=auth["sequence"])
                except Exception:
                    pass  # Diagnostic parsing never authorizes or rejects a call.
                with trace.stage("dispatch", **fields) as row:
                    result = original(request, context)
                    try:
                        if hasattr(result, "status"):
                            row["status"] = int(result.status)
                    except Exception:
                        pass
                    return result

        return factory(
            behavior,
            request_deserializer=decode,
            response_serializer=encode,
        )


class Diagnostics:
    def __init__(self, counters, state_dir, port=0):
        self.counters, self.state_dir = counters, state_dir
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.respond(False)

            def do_POST(self):
                self.respond(True)

            def respond(self, reset):
                if self.path != ("/v1/counters/reset" if reset else "/v1/counters"):
                    self.send_error(404)
                    return
                raw = json.dumps(owner.counters.sample(reset=reset)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.address = f"127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )

    def start(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.state_dir / "diagnostics.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(api=self.address, **self.counters.sample())))
        temp.replace(path)
        self.thread.start()

    def stop(self):
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join()
        self.server.server_close()
        # Preserve the stopped generation even when the next S scrape sees
        # only its replacement. This file is diagnostic, never authority.
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.state_dir / "diagnostics-final.json"
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.counters.sample(), sort_keys=True) + "\n")
        temp.replace(path)
