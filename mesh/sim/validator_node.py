"""Separate-process validator signers and TLS admission gateway.

Replaces the in-driver admission thread that held every validator key in one
process:
  - ``signer`` mode: one OS process per validator (``validator-0``,
    ``validator-1``, ``validator-2``). Each process loads ONLY its own single
    32-byte Ed25519 seed, validates requests against the sealed ``RunObject``,
    and returns a single partial signature over pinned HTTPS TLS.
  - ``gateway`` mode: separate OS process holding ZERO validator seeds.
    Enforces fleet capacity / class limits / allow & deny lists, fans out over
    pinned HTTPS TLS to the separate validator OS processes to collect a
    2-of-3 quorum of canonical ``mesh.control.open_admission`` signatures,
    verifies the assembled record with ``OA.verify_admission_record``, and
    commits it to etcd ``members/0/open-admit/<pid>``.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import http.server
import json
import logging
import os
import secrets
import signal
import socketserver
import ssl
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.client import EtcdControlStore
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

logger = logging.getLogger("sim_validator")


_PINNED_CLIENT_CONTEXT: ssl.SSLContext | None = None
_PINNED_CLIENT_CONTEXT_LOCK = threading.Lock()


def _pinned_client_context() -> ssl.SSLContext:
    """The ONE TLS client context of this process for pinned calls. As every call built it before: no
    hostname check and no authority check by the TLS layer (the caller compares the peer certificate with
    its pin before it sends anything). Building it per call loaded the host's certificate authorities each
    time (17 ms on the proving host, under the interpreter lock): three per admission in the gateway."""
    global _PINNED_CLIENT_CONTEXT
    ctx = _PINNED_CLIENT_CONTEXT
    if ctx is None:
        with _PINNED_CLIENT_CONTEXT_LOCK:
            ctx = _PINNED_CLIENT_CONTEXT
            if ctx is None:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                _PINNED_CLIENT_CONTEXT = ctx
    return ctx


def pinned_https_json(
    url: str,
    payload: Mapping[str, Any] | None,
    *,
    tls_sha256: bytes,
    method: str = "POST",
    timeout_s: float = 15.0,
    timing: dict[str, float] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Perform an HTTPS JSON request verifying the server certificate DER SHA-256 pin
    BEFORE sending request headers/body (matching ``CanonHttpClient``).

    ``timing`` (measurement only): a dict that receives the seconds spent making the TLS context, connecting
    with the handshake, and from the request to the whole answer."""
    _t0 = time.monotonic()
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"validator/admission URL must use https, got {url!r}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 443
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    ctx = _pinned_client_context()
    conn = http.client.HTTPSConnection(host, port, timeout=timeout_s, context=ctx)
    _t1 = time.monotonic()
    try:
        conn.connect()
        _t2 = time.monotonic()
        if timing is not None:
            timing["tls_context_s"] = _t1 - _t0
            timing["connect_and_handshake_s"] = _t2 - _t1
        if conn.sock is None:
            raise ConnectionError(f"failed TLS connect to {url}")
        der = conn.sock.getpeercert(binary_form=True)
        if not der or hashlib.sha256(der).digest() != bytes(tls_sha256):
            raise ssl.SSLError(f"TLS certificate pin mismatch for {url}")
        body = b""
        headers = {"Connection": "close"}
        if payload is not None:
            body = json.dumps(payload, sort_keys=True).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body if payload is not None else None, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            doc = json.loads(raw) if raw else {}
        except Exception:
            doc = {"error": raw}
        if timing is not None:
            timing["request_to_answer_s"] = time.monotonic() - _t2
        return int(resp.status), doc
    finally:
        try:
            conn.close()
        except Exception:
            pass


class _TLSThreadingHTTPServer(http.server.HTTPServer):
    allow_reuse_address = True
    request_queue_size = 1024

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[http.server.BaseHTTPRequestHandler],
        *,
        tls_cert: Path,
        tls_key: Path,
        app: Any,
        max_workers: int = 24,
    ) -> None:
        self.app = app
        self._tls_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._tls_ctx.load_cert_chain(certfile=str(tls_cert), keyfile=str(tls_key))
        self._req_pool = ThreadPoolExecutor(max_workers=max(8, int(max_workers)))
        super().__init__(server_address, handler_cls)

    def process_request(self, request: Any, client_address: Any) -> None:
        self._req_pool.submit(self.process_request_thread, request, client_address)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        tls_sock = None
        try:
            request.settimeout(15.0)
            tls_sock = self._tls_ctx.wrap_socket(request, server_side=True)
            tls_sock.settimeout(30.0)
            self.finish_request(tls_sock, client_address)
        except (ssl.SSLError, TimeoutError, BrokenPipeError, ConnectionResetError, OSError):
            pass
        except Exception:
            self.handle_error(tls_sock or request, client_address)
        finally:
            self.shutdown_request(tls_sock or request)

    def server_close(self) -> None:
        try:
            self._req_pool.shutdown(wait=False, cancel_futures=True)
        finally:
            super().server_close()


def _attest_service():
    from mesh.control import attestation_service
    return attestation_service


def _attest_http(handler: Any, call: Any) -> None:
    """One attestation request (challenge or evidence) of a run that seals attestation; the body may hold
    a compressed envelope, so its bound is that of the envelope and not the 64 KiB of the other paths."""
    try:
        length = int(handler.headers.get("Content-Length", "0") or "0")
    except ValueError:
        length = -1
    if length <= 0 or length > 320 * 1024:
        handler._send_json(400, {"error": "invalid_content_length"})
        return
    try:
        req = json.loads(handler.rfile.read(length).decode("utf-8"))
        handler._send_json(200, call(req))
    except DynError as exc:
        handler._send_json(403, {"ok": False, "status": exc.status.name, "error": str(exc)})
    except Exception as exc:  # noqa: BLE001
        handler._send_json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _load_run_object(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return S.RUN_OBJECTS.decode(envelope.open_envelope(raw)["body"])


# ---------------------------------------------------------------------------
# Single-key Validator Signer Process
# ---------------------------------------------------------------------------

class ValidatorSignerApp:
    """Holds ONLY ONE validator's Ed25519 seed and signs validated requests."""

    def __init__(self, *, validator_id: str, seed: bytes, run_object: dict[str, Any],
                 link_state_path: Path | None = None, attestation_release_dir: Path | None = None) -> None:
        self.validator_id = str(validator_id)
        self._seed = bytes(seed)
        if len(self._seed) != 32:
            raise ValueError("validator seed must be 32 bytes")
        self.ro = dict(run_object)
        vmap, _thresh, policy = OA.validator_map(self.ro)
        pub = OA.public_from_seed(self._seed)
        if self.validator_id not in vmap or vmap[self.validator_id] != pub:
            raise ValueError(f"validator {self.validator_id!r} seed does not match sealed RunObject validator_quorum")
        # sealed validator rotation only: this process signs the next validator set link with its one key
        from mesh.control import validator_set as _VS
        # (it refuses to be made without a durable record of what it signed: a run that seals rotation
        # needs --link-state-file; a run that does not seal it has no link signer and no such endpoint)
        self.link_signer = (_VS.LinkSigner(self.ro, self.validator_id, self._seed, state_path=link_state_path)
                            if _VS.enabled(self.ro) else None)
        self.policy = dict(policy)
        self.binding = S.binding_of(self.ro)
        self._lock = threading.Lock()
        self._signed_admit = 0
        self._signed_revoke = 0
        self._refused = 0
        # sealed attestation only (mesh.control.attestation_service reads these of a signer): this kit
        # signer has no control store, so it reads signed releases from a directory
        self.clock = lambda: int(time.time_ns() // 1_000_000)
        self.store = None
        self.partition = None
        self.attestation_release_dir = attestation_release_dir

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "validator_id": self.validator_id,
                "signed_admit": self._signed_admit,
                "signed_revoke": self._signed_revoke,
                "refused": self._refused,
            }

    def sign_admission_payload(self, payload_cbor: bytes) -> dict[str, Any]:
        try:
            payload = cbor.decode(payload_cbor)
            if not isinstance(payload, dict):
                raise DynError(D.REFUSED_BINDING, "payload must be map")
            if payload.get("binding") != self.binding:
                raise DynError(D.WRONG_RUN, "binding mismatch")
            pub = payload.get("node_pubkey")
            pid = str(payload.get("participant_id", ""))
            if not isinstance(pub, (bytes, bytearray)) or len(pub) != 32:
                raise DynError(D.REFUSED_BINDING, "node_pubkey must be 32 bytes")
            if ids.participant_id(bytes(pub)) != pid:
                raise DynError(D.REFUSED_BINDING, "participant_id mismatch")
            cap = str(payload.get("capacity_class", ""))
            if cap not in self.ro.get("allowed_capacity_classes", ()):
                raise DynError(D.REFUSED_ROLE, f"capacity_class {cap!r} not allowed")
            inc_min = int(payload.get("incarnation_min", 0))
            inc_max = int(payload.get("incarnation_max", 0))
            if not (1 <= inc_min <= inc_max):
                raise DynError(D.REFUSED_CAPACITY, "invalid incarnation range")
            admitted_ms = int(payload.get("admitted_at_ms", 0))
            expires_ms = int(payload.get("expires_at_ms", 0))
            max_ttl = int(self.policy.get("max_record_ttl_ms", OA.MAX_RECORD_TTL_MS))
            if not (0 < admitted_ms < expires_ms and (expires_ms - admitted_ms) <= max_ttl):
                raise DynError(D.REFUSED_BINDING, "invalid admission ttl")
            from mesh.control import validator_set as _VS
            _VS.check_fresh(self.ro, admitted_ms)        # a rule only when the run seals validator rotation
            # sealed attestation only: this validator signs the record only with its OWN verdict as the class
            _attest_service().signer_gate(self, {"participant_id": pid, "attestation_digest": payload.get("attestation_digest")},
                                          payload, self.clock())
            canonical_bytes = cbor.encode(payload)
            sig = OA.sign_bytes(self._seed, OA.DOMAIN_ADMISSION_RECORD + canonical_bytes)
            with self._lock:
                self._signed_admit += 1
            return {"ok": True, "validator_id": self.validator_id, "sig_hex": sig.hex()}
        except DynError as exc:
            with self._lock:
                self._refused += 1
            raise exc

    def sign_revocation_payload(self, payload_cbor: bytes) -> dict[str, Any]:
        payload = cbor.decode(payload_cbor)
        if not isinstance(payload, dict) or payload.get("binding") != self.binding:
            with self._lock:
                self._refused += 1
            raise DynError(D.WRONG_RUN, "revocation binding mismatch")
        canonical_bytes = cbor.encode(payload)
        sig = OA.sign_bytes(self._seed, OA.DOMAIN_REVOCATION_RECORD + canonical_bytes)
        with self._lock:
            self._signed_revoke += 1
        return {"ok": True, "validator_id": self.validator_id, "sig_hex": sig.hex()}


class _SignerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
        raw = json.dumps(obj, sort_keys=True).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/healthz":
            self._send_json(200, {"ok": True, **self.server.app.stats()})  # type: ignore[attr-defined]
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        app: ValidatorSignerApp = self.server.app  # type: ignore[attr-defined]
        if self.path in ("/attest-challenge", "/attest-evidence"):     # sealed attestation only
            return _attest_http(self, lambda req: _attest_service().signer_http(app, self.path, req))
        if self.path not in ("/sign-admission", "/sign-revocation") and not (
                self.path == "/sign-validator-set" and getattr(app, "link_signer", None) is not None):
            # A path this process does not serve (the validator set endpoint exists only in a run
            # that seals validator rotation): answered from the request line, no body is read.
            self.close_connection = True
            self._send_json(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = -1
        if length <= 0 or length > 65536:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            payload_cbor = base64.b64decode(req["payload_cbor_b64"])
        except Exception as exc:
            self._send_json(400, {"error": f"bad_request: {exc}"})
            return
        try:
            if self.path == "/sign-validator-set" and getattr(app, "link_signer", None) is not None:
                self._send_json(200, app.link_signer.handle_http(req))
                return
            if self.path == "/sign-admission":
                self._send_json(200, app.sign_admission_payload(payload_cbor))
                return
            if self.path == "/sign-revocation":
                self._send_json(200, app.sign_revocation_payload(payload_cbor))
                return
        except DynError as exc:
            self._send_json(403, {"ok": False, "status": exc.status.name, "error": str(exc)})
            return
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        self._send_json(404, {"error": "not_found"})


# ---------------------------------------------------------------------------
# Zero-Validator-Key Admission Gateway Process
# ---------------------------------------------------------------------------

class AdmissionGatewayApp:
    """Collects 2-of-3 partial signatures from separate validator OS processes over
    pinned HTTPS TLS, verifies quorum, and commits to etcd. Holds ZERO validator keys."""

    def __init__(
        self,
        *,
        run_object: dict[str, Any],
        control_seed: bytes,
        validator_urls: Sequence[str],
        validator_tls_sha256: bytes,
        store: Any,
    ) -> None:
        self.ro = dict(run_object)
        self.vmap, self.threshold, self.policy = OA.validator_map(self.ro)
        self.binding = S.binding_of(self.ro)
        self._control_seed = bytes(control_seed)
        self.validator_urls = list(validator_urls)
        self.validator_tls_sha256 = bytes(validator_tls_sha256)
        self.store = store
        self.members_partition = S.Partition(self.ro["run_id"], "members")
        self.reader = OA.OpenAdmissionStoreReader(store, self.ro, partition=self.members_partition)
        # sealed attestation only (mesh.control.attestation_service reads these of a coordinator)
        self.partition = self.members_partition
        self.clock = lambda: int(time.time_ns() // 1_000_000)
        self._lock = threading.Lock()
        self._active: dict[str, tuple[str, str, int]] = {}
        self._revoked_pids: set[str] = set()
        self._admitted_total = 0
        self._refused_total = 0
        self._pool = ThreadPoolExecutor(max_workers=max(16, len(self.validator_urls) * 8))
        self._attestation_digest_of_call = threading.local()
        # Measurement only: where an admission spends its time in this process, summed in milliseconds
        # (reported by /healthz with the counters, so the simulator's final report carries it).
        self._phase_ms: dict[str, float] = {"calls": 0.0, "lock_and_limits": 0.0, "collect_signatures": 0.0,
                                            "verify_record": 0.0, "store_put": 0.0, "join_token": 0.0,
                                            "in_flight_max": 0.0}
        self._in_flight = 0

    def _phase(self, name: str, t_start: float) -> float:
        now = time.monotonic()
        with self._lock:
            self._phase_ms[name] = self._phase_ms.get(name, 0.0) + (now - t_start) * 1000.0
        return now

    def _max_nodes(self) -> int:
        return int(self.policy.get("max_nodes", self.ro.get("max_nodes", 65536)))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            by_class: dict[str, int] = {}
            for cls_name, _, _ in self._active.values():
                by_class[cls_name] = by_class.get(cls_name, 0) + 1
            return {
                "active_nodes": len(self._active),
                "by_class": by_class,
                "max_nodes": self._max_nodes(),
                "admitted_total": self._admitted_total,
                "refused_total": self._refused_total,
                "revoked_nodes": len(self._revoked_pids),
                "validator_processes": len(self.validator_urls),
                "quorum_threshold": self.threshold,
                "admit_phase_ms_sums": {k: round(v, 1) for k, v in self._phase_ms.items()},
            }

    def _fanout(self, path: str, payload: Mapping[str, Any], *, force_all: bool = True,
                **_kw: Any) -> list[tuple[str, dict[str, Any] | None, str | None]]:
        """Sealed attestation only: the same request to every validator signer over pinned TLS; every
        answer is returned (the attestation exchange needs each validator's own challenge and verdict)."""
        def _call(base_url: str) -> tuple[str, dict[str, Any] | None, str | None]:
            try:
                _code, doc = pinned_https_json(base_url.rstrip("/") + path, dict(payload),
                                               tls_sha256=self.validator_tls_sha256, method="POST", timeout_s=20.0)
                return base_url, doc, None
            except Exception as exc:  # noqa: BLE001
                return base_url, None, f"{type(exc).__name__}: {exc}"
        return [f.result() for f in [self._pool.submit(_call, u) for u in self.validator_urls]]

    def _collect_quorum_sigs(self, endpoint_path: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        payload_b64 = base64.b64encode(cbor.encode(payload)).decode("ascii")
        req_body = {"payload_cbor_b64": payload_b64}
        call_deadline = time.monotonic() + 12.0

        _submitted = time.monotonic()

        def _call(base_url: str, pin: bytes) -> dict[str, Any] | None:
            _started = time.monotonic()
            rem = call_deadline - _started
            if rem <= 0.2:
                return None
            _tm: dict[str, float] = {}
            try:
                try:
                    code, doc = pinned_https_json(
                        base_url.rstrip("/") + endpoint_path,
                        req_body,
                        tls_sha256=pin,
                        method="POST",
                        timeout_s=min(10.0, rem),
                        timing=_tm,
                    )
                finally:
                    with self._lock:      # measurement only: one signer call by part
                        ph = self._phase_ms
                        ph["signer_calls"] = ph.get("signer_calls", 0.0) + 1.0
                        ph["signer_call_wait_for_a_thread"] = ph.get("signer_call_wait_for_a_thread", 0.0) + (_started - _submitted) * 1000.0
                        for _k, _v in _tm.items():
                            ph["signer_call_" + _k[:-2]] = ph.get("signer_call_" + _k[:-2], 0.0) + _v * 1000.0
                if code == 200 and doc.get("ok"):
                    return {"validator_id": str(doc["validator_id"]), "sig": bytes.fromhex(str(doc["sig_hex"]))}
            except Exception as exc:
                logger.warning("validator signer %s failed: %s", base_url, exc)
            return None

        targets = [(u, self.validator_tls_sha256) for u in self.validator_urls]
        from mesh.control import validator_set as _VS
        if _VS.enabled(self.ro):
            # the signed validator set this process follows, and where its members said they are
            self.vmap, self.threshold, _pol = OA.validator_map(self.ro)
            targets = self._rotation_targets(targets)
        futs = [self._pool.submit(_call, u, pin) for u, pin in targets]
        sigs: list[dict[str, Any]] = []
        try:
            for f in futs:
                rem = max(0.05, call_deadline - time.monotonic())
                try:
                    res = f.result(timeout=rem)
                except Exception:
                    f.cancel()
                    continue
                if res is not None and res["validator_id"] in self.vmap:
                    sigs.append(res)
                    if len(sigs) >= self.threshold:
                        break
        finally:
            for f in futs:
                f.cancel()
        sigs.sort(key=lambda item: item["validator_id"])
        # Deduplicate by validator_id
        dedup: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in sigs:
            if item["validator_id"] not in seen:
                seen.add(item["validator_id"])
                dedup.append(item)
        if len(dedup) < self.threshold:
            raise DynError(
                D.REFUSED_SIGNATURE,
                f"validator quorum not met: collected {len(dedup)} < {self.threshold}",
            )
        return dedup

    def _rotation_links(self) -> dict[str, Any]:
        from mesh.control import validator_set as _VS
        chain = _VS.chain_for(self.ro)
        if chain is None:
            return {}
        return {"validator_set_links_b64": [base64.b64encode(x).decode("ascii") for x in chain.links()]}

    def _rotation_targets(self, static: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
        """Sealed validator rotation only: the start-up URLs plus the endpoint records of the
        members of the current set (read from the control store at most every 2 s)."""
        from mesh.control import validator_set as _VS
        now = time.monotonic()
        cached = getattr(self, "_rot_targets", None)
        if cached is not None and now - cached[0] < 2.0:
            return cached[1]
        out = {u: pin for u, pin in static}
        try:
            chain = _VS.chain_for(self.ro)
            for body in _VS.read_endpoints(self.store, self.ro, chain.current).values():
                url = str(body["urls"].get("admission", ""))
                if url:
                    out[url] = bytes(body["tls_sha256"]) or self.validator_tls_sha256
        except Exception as exc:
            logger.warning("validator endpoint records unreadable: %s", exc)
        targets = list(out.items())
        self._rot_targets = (now, targets)
        return targets

    def _mint_join_token(self, node_pubkey: bytes, capacity_class: str, now_ms: int, ttl_ms: int) -> bytes:
        from mesh.identity.credentials import JoinToken

        token = JoinToken(
            self.binding["run_id"],
            secrets.token_hex(16),
            ids.sha256(bytes(node_pubkey)),
            max(0, int(now_ms) - 60_000),
            int(now_ms) + int(ttl_ms),
            str(capacity_class),
        )
        return token.sign(self._control_seed)

    def admit(
        self,
        *,
        node_pubkey: bytes,
        capacity_class: str,
        incarnation_min: int = 1,
        incarnation_max: int = 1000,
        attestation_ref: bytes | None = None,
        attestation_digest: bytes | None = None,
    ) -> dict[str, Any]:
        self._attestation_digest_of_call.value = attestation_digest
        pub = bytes(node_pubkey)
        if len(pub) != 32:
            raise DynError(D.RECORD_REJECTED, "node_pubkey must be 32 bytes")
        pid = ids.participant_id(pub)
        now_ms = int(time.time_ns() // 1_000_000)
        max_ttl = int(self.policy.get("max_record_ttl_ms", OA.MAX_RECORD_TTL_MS))
        default_ttl = int(self.policy.get("default_record_ttl_ms", OA.DEFAULT_RECORD_TTL_MS))
        eff_ttl = min(max_ttl, default_ttl)
        exp_ms = now_ms + eff_ttl
        _t = time.monotonic()
        with self._lock:
            self._in_flight += 1
            self._phase_ms["calls"] += 1.0
            self._phase_ms["in_flight_max"] = max(self._phase_ms["in_flight_max"], float(self._in_flight))
        try:
            return self._admit_counted(pub, pid, capacity_class, incarnation_min, incarnation_max, attestation_ref,
                                       now_ms, eff_ttl, exp_ms, _t)
        finally:
            with self._lock:
                self._in_flight -= 1

    def _admit_counted(self, pub, pid, capacity_class, incarnation_min, incarnation_max, attestation_ref,
                       now_ms, eff_ttl, exp_ms, _t) -> dict[str, Any]:
        with self._lock:
            expired = [p for p, (_, _, exp) in self._active.items() if exp <= now_ms]
            for p in expired:
                del self._active[p]
            if capacity_class not in self.ro.get("allowed_capacity_classes", ()):
                self._refused_total += 1
                raise DynError(D.REFUSED_ROLE, f"capacity_class {capacity_class!r} not allowed")
            if pid in self._revoked_pids:
                self._refused_total += 1
                raise DynError(D.REVOKED, "participant revoked")
            if pid not in self._active:
                if len(self._active) >= self._max_nodes():
                    self._refused_total += 1
                    raise DynError(D.REFUSED_CAPACITY, "fleet max_nodes capacity reached")
                cl = self.policy.get("class_limits")
                if isinstance(cl, Mapping):
                    cap = int(cl.get(capacity_class, 0))
                    cnt = sum(1 for c, _, _ in self._active.values() if c == capacity_class)
                    if cnt >= cap:
                        self._refused_total += 1
                        raise DynError(D.REFUSED_CAPACITY, f"class limit reached for {capacity_class!r}")

        id_salt = bytes(attestation_ref) if attestation_ref else b""
        rid = OA._default_record_id(self.binding, pid, incarnation_min, incarnation_max, now_ms, id_salt)
        payload: dict[str, Any] = {
            "v": 1,
            "binding": self.binding,
            "record_id": str(rid),
            "participant_id": str(pid),
            "node_pubkey": pub,
            "capacity_class": str(capacity_class),
            "incarnation_min": int(incarnation_min),
            "incarnation_max": int(incarnation_max),
            "admitted_at_ms": int(now_ms),
            "expires_at_ms": int(exp_ms),
        }
        if attestation_ref:
            payload["attestation_ref"] = bytes(attestation_ref)
        from mesh.control import attestation as _ATT
        if _ATT.is_enabled(self.ro):
            # Sealed attestation: the class in the record is the validators' verdict for the evidence this
            # request names, never a field of the request.
            digest = getattr(self._attestation_digest_of_call, "value", None)
            payload.pop("attestation_ref", None)
            if isinstance(digest, (bytes, bytearray)) and len(digest) == 32:
                payload["attestation_digest"] = bytes(digest)
            payload["attestation_ref"] = _attest_service().record_ref(
                self, {"participant_id": pid, "attestation_digest": payload.get("attestation_digest")})

        _t = self._phase("lock_and_limits", _t)
        sigs = self._collect_quorum_sigs("/sign-admission", payload)
        _t = self._phase("collect_signatures", _t)
        raw = cbor.encode({"payload": payload, "signatures": sigs})
        # Verify assembled quorum record before committing to etcd
        OA.verify_admission_record(
            raw,
            run_object=self.ro,
            participant_id=pid,
            capacity_class=capacity_class,
            node_pubkey=pub,
            now_ms=now_ms,
        )
        _t = self._phase("verify_record", _t)
        self.reader.put_admission_record(raw, pid, now_ms=now_ms)
        _t = self._phase("store_put", _t)
        tok_bytes = self._mint_join_token(pub, capacity_class, now_ms, eff_ttl)
        self._phase("join_token", _t)
        with self._lock:
            self._active[pid] = (capacity_class, str(rid), int(exp_ms))
            self._admitted_total += 1
        return {
            "ok": True,
            "participant_id": pid,
            "record_id": str(rid),
            "capacity_class": capacity_class,
            "record_b64": base64.b64encode(raw).decode("ascii"),
            # sealed validator rotation only: the signed links from the sealed set to the set that signed this record
            **self._rotation_links(),
            "join_token_b64": base64.b64encode(tok_bytes).decode("ascii"),
            "expiry_unix_ms": int(exp_ms),
            "signers": [s["validator_id"] for s in sigs],
        }

    def release(self, participant_id: str) -> None:
        with self._lock:
            self._active.pop(str(participant_id), None)

    def revoke(self, participant_id: str, *, reason: str = "revoked", min_incarnation: int = 1) -> dict[str, Any]:
        pid = str(participant_id)
        now_ms = int(time.time_ns() // 1_000_000)
        rid = f"revoke-{hashlib.sha256(f'{pid}:{now_ms}:{min_incarnation}'.encode()).hexdigest()[:32]}"
        payload = {
            "v": 1,
            "binding": self.binding,
            "revoke_id": rid,
            "participant_id": pid,
            "min_incarnation": int(min_incarnation),
            "revoked_at_ms": int(now_ms),
            "reason": str(reason),
        }
        sigs = self._collect_quorum_sigs("/sign-revocation", payload)
        rev_raw = cbor.encode({"payload": payload, "signatures": sigs})
        OA.verify_revocation_record(rev_raw, run_object=self.ro, participant_id=pid)
        with self._lock:
            self._revoked_pids.add(pid)
            self._active.pop(pid, None)
        self.reader.put_revocation_record(rev_raw, pid)
        return {"ok": True, "revoke_id": rid, "signers": [s["validator_id"] for s in sigs]}


class _GatewayHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
        raw = json.dumps(obj, sort_keys=True).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/healthz":
            self._send_json(200, {"ok": True, **self.server.app.stats()})  # type: ignore[attr-defined]
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path in ("/attest-challenge", "/attest-evidence"):     # sealed attestation only
            _app = self.server.app  # type: ignore[attr-defined]
            return _attest_http(self, lambda req: _attest_service().coordinator_http(_app, self.path, req))
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > 65536:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "invalid_json"})
            return
        app: AdmissionGatewayApp = self.server.app  # type: ignore[attr-defined]
        if self.path == "/admit":
            try:
                pub = bytes.fromhex(str(req["node_pubkey_hex"]))
                cap = str(req["capacity_class"])
                inc_min = int(req.get("incarnation_min", 1))
                inc_max = int(req.get("incarnation_max", 1000))
                att = base64.b64decode(req["attestation_ref_b64"]) if req.get("attestation_ref_b64") else None
                res = app.admit(
                    node_pubkey=pub,
                    capacity_class=cap,
                    incarnation_min=inc_min,
                    incarnation_max=inc_max,
                    attestation_ref=att,
                    attestation_digest=(base64.b64decode(req["attestation_digest_b64"])
                                        if req.get("attestation_digest_b64") else None),
                )
                self._send_json(200, res)
            except DynError as exc:
                self._send_json(403, {"ok": False, "status": exc.status.name, "error": str(exc)})
            except Exception as exc:
                logger.warning("admission gateway /admit failed: %s: %s", type(exc).__name__, exc)
                self._send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return
        if self.path == "/release":
            app.release(str(req.get("participant_id", "")))
            self._send_json(200, {"ok": True})
            return
        if self.path == "/revoke":
            try:
                res = app.revoke(
                    str(req.get("participant_id", "")),
                    reason=str(req.get("reason", "revoked")),
                    min_incarnation=int(req.get("min_incarnation", 1)),
                )
                self._send_json(200, res)
            except DynError as exc:
                self._send_json(403, {"ok": False, "status": exc.status.name, "error": str(exc)})
            except Exception as exc:
                logger.warning("admission gateway /admit failed: %s: %s", type(exc).__name__, exc)
                self._send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return
        self._send_json(404, {"error": "not_found"})


def start_source_reissue(*, validator_id: str, seed_file: Path, run_dir: Path,
                         interval_s: float | None = None, lifetime_ms: int | None = None):
    """Start this validator's bootstrap source re-issue loop (the production loop, unchanged).

    Returns the daemon thread, or None when the run did not seal a relay tier policy with a
    validator quorum (nothing is re-issued then) or the run has no bootstrap source document.
    """
    from mesh.discovery import source_reissue as SR

    run_dir = Path(run_dir)
    if not (run_dir / "bootstrap-source.cbor").is_file():
        return None
    _root, run_object, _run_id = SR.load_run(run_dir)
    if not SR.gate(run_object):
        return None
    kwargs: dict[str, Any] = dict(validator_id=str(validator_id), seed_file=Path(seed_file), run_dir=run_dir)
    if lifetime_ms is not None:
        kwargs["lifetime_ms"] = int(lifetime_ms)
    thread = threading.Thread(
        target=SR.issue_loop,
        args=(threading.Event(),),
        kwargs=dict(kwargs, interval_s=SR.REISSUE_INTERVAL_S if interval_s is None else float(interval_s)),
        name=f"source-reissue-{validator_id}",
        daemon=True,
    )
    thread.start()
    return thread


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_sig = sub.add_parser("signer", help="Run one single-key validator signer process over TLS")
    p_sig.add_argument("--validator-id", required=True)
    p_sig.add_argument("--seed-file", type=Path, required=True)
    p_sig.add_argument("--run-object", type=Path, required=True)
    p_sig.add_argument("--host", default="127.0.0.1")
    p_sig.add_argument("--port", type=int, required=True)
    p_sig.add_argument("--tls-cert", type=Path, required=True)
    p_sig.add_argument("--tls-key", type=Path, required=True)
    p_sig.add_argument("--etcd-endpoints", default="",
                       help="sealed validator rotation only: follow the signed validator set in the control "
                            "store and publish this validator's endpoint record (a validator that joins later)")
    p_sig.add_argument("--public-url", default="", help="the URL to publish in the endpoint record")
    p_sig.add_argument("--link-state-file", type=Path, default=None,
                       help="where this validator records the validator set links it signed (required in a run "
                            "that seals validator_quorum.rotation; unused otherwise)")
    p_sig.add_argument("--witness-state-dir", type=Path, default=None,
                       help="with --etcd-endpoints: this validator's own record of the control store (the production "
                            "signer's blackout witness; nothing unless the run seals the automatic re-entry)")
    p_sig.add_argument("--attestation-release-dir", type=Path, default=None,
                       help="sealed attestation only: directory of signed releases this validator verifies against")
    p_sig.add_argument("--source-reissue-run-dir", type=Path, default=None,
                       help="Run directory whose bootstrap source this validator re-issues with its own key")

    p_gw = sub.add_parser("gateway", help="Run zero-validator-key TLS admission gateway")
    p_gw.add_argument("--run-object", type=Path, required=True)
    p_gw.add_argument("--control-seed-file", type=Path, required=True)
    p_gw.add_argument("--validator-urls", required=True, help="Comma-separated HTTPS URLs of validator signers")
    p_gw.add_argument("--validator-tls-sha256", required=True)
    p_gw.add_argument("--etcd-endpoints", required=True)
    p_gw.add_argument("--etcd-cluster-id", required=True)
    p_gw.add_argument("--host", default="127.0.0.1")
    p_gw.add_argument("--port", type=int, required=True)
    p_gw.add_argument("--tls-cert", type=Path, required=True)
    p_gw.add_argument("--tls-key", type=Path, required=True)

    args = parser.parse_args(argv)
    ro = _load_run_object(args.run_object)

    if args.mode == "signer":
        if args.etcd_endpoints:
            from mesh.control import validator_set as _VS
            _vs_store = EtcdControlStore([e for e in str(args.etcd_endpoints).split(",") if e], timeout=5.0)
            _fol = _VS.follow_if_sealed(_vs_store, ro)
            _deadline = time.monotonic() + 120.0
            while _fol is not None and args.validator_id not in OA.validator_map(ro)[0] and time.monotonic() < _deadline:
                time.sleep(0.5)                       # wait to be signed into the set (bounded)
                _fol.refresh()
        app = ValidatorSignerApp(
            validator_id=args.validator_id,
            seed=args.seed_file.read_bytes(),
            run_object=ro,
            link_state_path=args.link_state_file,
            attestation_release_dir=args.attestation_release_dir,
        )
        srv = _TLSThreadingHTTPServer(
            (args.host, int(args.port)),
            _SignerHandler,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            app=app,
        )
        if args.source_reissue_run_dir is not None:
            reissue = start_source_reissue(
                validator_id=args.validator_id, seed_file=args.seed_file, run_dir=args.source_reissue_run_dir)
            logger.info("validator signer %s bootstrap source re-issue %s", args.validator_id,
                        "running" if reissue is not None else "not selected by the sealed run")
        if args.etcd_endpoints and args.public_url:
            from mesh.control import validator_set as _VS
            import ssl as _ssl
            _der = _ssl.PEM_cert_to_DER_cert(Path(args.tls_cert).read_text(encoding="utf-8"))
            _VS.publish_endpoint(_vs_store, ro, _VS.build_endpoint_record(
                ro, validator_id=args.validator_id, seed=args.seed_file.read_bytes(),
                urls={"admission": str(args.public_url)}, tls_sha256=hashlib.sha256(_der).digest()))
        if args.etcd_endpoints and args.witness_state_dir is not None:
            # the same one call the production signer makes (validator_admission_service): its own store
            # connection, its one key, its own record file
            from mesh.control import blackout_quorum as _BQ
            _w_store = EtcdControlStore([e for e in str(args.etcd_endpoints).split(",") if e], timeout=5.0)
            _w_store.revision()
            _BQ.start_witness_for_signer(ro, _w_store, validator_id=args.validator_id, seed=args.seed_file.read_bytes(),
                                         state_dir=args.witness_state_dir,
                                         work_dir=(args.source_reissue_run_dir.parent if args.source_reissue_run_dir else None))
        logger.info("validator signer %s READY on https://%s:%d", args.validator_id, args.host, args.port)
    else:
        eps = [e.strip() for e in str(args.etcd_endpoints).split(",") if e.strip()]
        store = EtcdControlStore(eps, expected_cluster_id=int(args.etcd_cluster_id, 16), timeout=5.0)
        from mesh.control.client import follow_members_if_sealed
        follow_members_if_sealed(store, ro)
        vurls = [u.strip() for u in str(args.validator_urls).split(",") if u.strip()]
        app = AdmissionGatewayApp(
            run_object=ro,
            control_seed=args.control_seed_file.read_bytes(),
            validator_urls=vurls,
            validator_tls_sha256=bytes.fromhex(str(args.validator_tls_sha256)),
            store=store,
        )
        srv = _TLSThreadingHTTPServer(
            (args.host, int(args.port)),
            _GatewayHandler,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            app=app,
        )
        logger.info(
            "admission gateway READY on https://%s:%d (validators=%d, threshold=%d)",
            args.host, args.port, len(vurls), app.threshold,
        )

    def _on_sig(_s, _f):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    try:
        srv.serve_forever(poll_interval=0.25)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
