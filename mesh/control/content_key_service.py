"""Validator share-release service and its clients for epoch content keys.

One process per validator. It holds that validator's signing seed, its hybrid
decryption key and its ONE share of each epoch key, and answers two requests over
TLS (the run's certificate, the sealed key exchange policy):

  POST /deal     an epoch record signed by a sealed dealer key and this validator's
                 sealed share. Checked against the record's commitment, kept in memory.
  POST /release  a release request signed by the requester. The validator checks the
                 requester (below), wraps its own share to the requester's hybrid key,
                 signs the release and appends the signed entry to its release log.

Who is released to, from the sealed run object only:
  learner    evidence = its admission record: verified against the validator quorum,
             bound to the key that signed the request, not expired, and not revoked
             (a validator-signed revocation row in the control store refuses it).
  publisher  the request key is in transport_security.content_key_publishers.
  auditor    the request key is in transport_security.content_key_auditors. The
             independent checker reads plaintext records with keys obtained this way,
             and each of its releases is in the log like any other.

A release never contains the epoch key and a validator never sees another
validator's share: the recipient rebuilds the key from k releases.
"""
from __future__ import annotations

import argparse
import http.client
import json
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

from mesh.control import content_keys as CK
from mesh.wire import cbor
from mesh.wire.status import DynError

__all__ = ["make_authorizer", "ValidatorService", "send_deal", "fetch_epoch_key", "main", "SignerContentKeys", "Gateway",
           "fetch_epoch_record_via_gateway", "fetch_epoch_key_via_gateway", "deal_via_gateway", "gateway_ssl_context",
           "EpochKeyRing"]

_MAX_BODY = 1 << 20


def make_authorizer(
    run_object: Mapping[str, Any],
    *,
    revocation_lookup: Callable[[str], Any] | None,
    attestation_verifier: Any = None,
    attestation_module: Any = None,
    attestation_revocation_lookup: Callable[[], bytes | None] | None = None,
    key_kind: str = "update",
) -> CK.Authorizer:
    """Build the check a validator applies before it releases its share."""
    from mesh.control import open_admission as OA

    policy = CK.policy_from_run_object(run_object)
    if policy["mode"] != "required":
        raise CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys is not sealed for this run")
    publishers = set(policy["publishers"])
    auditors = set(policy["auditors"])
    # Attestation (sealed by run_object["attestation"] with enabled=True). When the run seals it, a
    # learner is released to only if its admission record's attested class may receive the key, the
    # hybrid key in the request is the one its verified attestation bound, and neither its release
    # nor its device is revoked. A build without the attestation module, or without a revocation
    # source, refuses every learner of such a run: fail closed, never "not checked".
    att_block = run_object.get("attestation") if isinstance(run_object, Mapping) else None
    att_on = type(att_block) is dict and att_block.get("enabled") is True
    AT = attestation_module
    if att_on and AT is None:
        try:
            from mesh.control import attestation as AT  # provided by the attestation lane
        except ImportError:
            AT = None
    att_view = AT.RevocationView(dict(run_object)) if (att_on and AT is not None) else None

    def authorize(payload: dict[str, Any], requester_pub: bytes) -> None:
        role = payload["role"]
        pid = str(payload["participant_id"])
        kind = str(payload.get("kind", "content"))
        if kind == "library_secret" and (role != "learner" or not att_on):
            # the protection library's per-release secret goes to attested learner sessions only
            raise CK.ContentKeyError("REFUSED_CONTENT_KEY_ATTESTATION: key_release_class_not_allowed: a library secret is released only to a learner of a run that seals attestation")
        if role == "publisher":
            if requester_pub not in publishers:
                raise CK.ContentKeyError("REFUSED_CONTENT_KEY_NOT_ADMITTED: request key is not a sealed publisher")
            return
        if role == "auditor":
            if requester_pub not in auditors:
                raise CK.ContentKeyError("REFUSED_CONTENT_KEY_NOT_ADMITTED: request key is not a sealed auditor")
            return
        try:
            record = OA.verify_admission_record(
                bytes(payload.get("evidence") or b""),
                run_object=dict(run_object),
                participant_id=pid,
                node_pubkey=bytes(requester_pub),
                attestation_verifier=attestation_verifier,
            )
        except DynError as exc:
            raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_NOT_ADMITTED: {pid}: {exc}") from None
        except Exception as exc:
            raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_NOT_ADMITTED: {pid}: {type(exc).__name__}") from None
        if revocation_lookup is None:
            raise CK.ContentKeyError("REFUSED_CONTENT_KEY_NOT_ADMITTED: no revocation source configured (fail closed)")
        try:
            OA.check_revocation_row(revocation_lookup(pid), run_object=dict(run_object), participant_id=pid)
        except DynError as exc:
            raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_REVOKED: {pid}: {exc}") from None
        except Exception as exc:
            raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_REVOKED: {pid}: revocation source unavailable ({type(exc).__name__}); fail closed") from None
        if not att_on:
            return
        if AT is None or att_view is None:
            raise CK.ContentKeyError("REFUSED_CONTENT_KEY_ATTESTATION: the run seals attestation and this build cannot check it; fail closed")
        try:
            ref = AT.decode_ref(record.get("attestation_ref"))
            cls = str(ref["class"])
            # One epoch key opens updates AND any copy at rest, so the class must be allowed every kind
            # of key the sealed policy knows; a class allowed only one of them gets no epoch key.
            kinds = tuple(getattr(AT, "KEY_KINDS", ())) or (key_kind,)
            denied = [k for k in kinds if not AT.class_may_receive(dict(run_object), cls, k)]
            if denied:
                raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_ATTESTATION: key_release_class_not_allowed: {pid}: class {cls!r} may not receive the {'/'.join(denied)} key")
            if not AT.kem_bound_in_record(record, bytes(payload["kem_pub"])):
                raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_ATTESTATION: key_release_kem_unbound: {pid}: the request's hybrid key is not the one bound in the attested admission")
            if kind == "library_secret":
                # only to a session attested as RUNNING the release the secret was dealt for, in an attested class
                if cls not in getattr(AT, "ATTESTED_CLASSES", ()) or bytes(ref["release"]) != bytes(payload.get("dealt_release") or b""):
                    raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_ATTESTATION: key_release_class_not_allowed: {pid}: a library secret goes only to an attested session of its own release")
            if attestation_revocation_lookup is None:
                raise CK.ContentKeyError("REFUSED_CONTENT_KEY_ATTESTATION: key_release_revoked: no source for release and device revocations; fail closed")
            try:
                att_view.offer(attestation_revocation_lookup())
            except Exception as exc:
                raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_ATTESTATION: key_release_revoked: {pid}: revocation source unavailable ({type(exc).__name__}); fail closed") from None
            try:
                att_view.check(ref)
            except DynError as exc:
                raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_ATTESTATION: key_release_revoked: {pid}: {exc}") from None
        except CK.ContentKeyError:
            raise
        except DynError as exc:
            raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_ATTESTATION: {pid}: {exc}") from None
        except Exception as exc:
            raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_ATTESTATION: {pid}: {type(exc).__name__}") from None

    return authorize


class ValidatorService:
    """HTTP(S) front of one :class:`content_keys.ShareHolder`."""

    def __init__(self, holder: CK.ShareHolder, authorize: CK.Authorizer, *, release_log: Path | None = None,
                 deal_needs_client_cert: bool = False):
        self.holder = holder
        self.authorize = authorize
        self.release_log = release_log
        self.deal_needs_client_cert = bool(deal_needs_client_cert)
        self._lock = threading.Lock()
        self.stats = {"releases": 0, "refusals": 0, "release_cpu_s": 0.0}

    def handle(self, path: str, body: bytes, peer_cert: Any = None) -> tuple[int, bytes]:
        try:
            if path == "/deal":
                if self.deal_needs_client_cert and not peer_cert:
                    raise CK.ContentKeyError("REFUSED_CONTENT_KEY_DEAL: sealed mtls_control: a deal needs a client certificate of the run")
                doc = cbor.decode(body, max_size=_MAX_BODY)
                with self._lock:
                    epoch = self.holder.accept_deal(bytes(doc["record"]), bytes(doc["sealed"]))
                return 200, json.dumps({"epoch": epoch}).encode()
            if path == "/release":
                t0 = time.process_time()
                with self._lock:
                    release, entry = self.holder.release(body, authorize=self.authorize)
                    self.stats["releases"] += 1
                    self.stats["release_cpu_s"] += time.process_time() - t0
                    if self.release_log is not None and not entry.get("repeat"):
                        signed_entry = cbor.encode({k: v for k, v in cbor.decode(release, max_size=_MAX_BODY).items() if k != "wrapped"})
                        with open(self.release_log, "ab") as fh:
                            fh.write(signed_entry.hex().encode() + b"\n")
                return 200, release
            if path == "/stats":
                return 200, json.dumps({**self.stats, "epochs": self.holder.epochs()}).encode()
            return 404, b"unknown path"
        except CK.ContentKeyError as exc:
            self.stats["refusals"] += 1
            return 403, str(exc).encode()
        except Exception as exc:
            self.stats["refusals"] += 1
            return 400, f"REFUSED_CONTENT_KEY_FORMAT: {type(exc).__name__}".encode()

    def serve(self, bind: str, port: int, *, ssl_context: ssl.SSLContext | None) -> ThreadingHTTPServer:
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _answer(self, body: bytes) -> None:
                getter = getattr(self.connection, "getpeercert", None)
                status, out = service.handle(self.path, body, getter() if getter else None)
                self.send_response(status)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                if length > _MAX_BODY:
                    self.send_error(413)
                    return
                self._answer(self.rfile.read(length))

            def do_GET(self) -> None:  # noqa: N802
                self._answer(b"")

            def log_message(self, *args: Any) -> None:
                return

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def get_request(self):
                sock, addr = super().get_request()
                if ssl_context is None:
                    return sock, addr
                sock.settimeout(10.0)
                return ssl_context.wrap_socket(sock, server_side=True), addr

            def handle_error(self, request, client_address):
                return  # a refused handshake is the peer's problem; it is counted by the caller's refusal

        server = Server((bind, int(port)), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


def _post(url: str, path: str, body: bytes, *, ssl_context: ssl.SSLContext | None, timeout: float = 10.0) -> tuple[int, bytes]:
    from mesh.runtime.backbone import tls as _tls

    parts = urlsplit(url)
    if parts.scheme != "https" and _tls.is_sealed_tls_required():
        raise CK.ContentKeyError(f"REFUSED_TLS_REQUIRED: the sealed run forbids a plaintext content-key endpoint {url!r}")
    if parts.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout, context=ssl_context)
    else:
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/cbor"})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def send_deal(url: str, record: bytes, sealed_share: bytes, *, ssl_context: ssl.SSLContext | None) -> None:
    status, body = _post(url, "/deal", cbor.encode({"record": record, "sealed": sealed_share}), ssl_context=ssl_context)
    if status != 200:
        raise CK.ContentKeyError(body.decode("utf-8", "replace") or f"REFUSED_CONTENT_KEY_DEAL: HTTP {status}")


def fetch_epoch_key(
    urls: Sequence[str],
    *,
    epoch_record: bytes,
    run_object: Mapping[str, Any],
    role: str,
    participant_id: str,
    signer_seed: bytes,
    recipient_key: CK.RecipientKey,
    evidence: bytes = b"",
    ssl_context: ssl.SSLContext | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Ask the validators for their shares of one epoch and rebuild the key from k of them.

    Returns the epoch key and a report (which validators released, which refused and why,
    bytes received). Raises by name when fewer than k release.
    """
    from mesh.control import schema as S

    from mesh.runtime.backbone import tls as _tls

    policy = CK.policy_from_run_object(run_object)
    if policy["mode"] != "required":
        raise CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys is not sealed for this run")
    if _tls.is_sealed_tls_required(run_object):
        for url in urls:
            if not str(url).lower().startswith("https://"):
                raise CK.ContentKeyError(f"REFUSED_TLS_REQUIRED: the sealed run forbids a plaintext content-key endpoint {url!r}")
    binding = S.binding_of(dict(run_object))
    epoch = CK.verify_epoch_record(epoch_record, binding=binding, dealer_pubkeys=policy["dealers"])
    if int(epoch["k"]) != policy["threshold"]:
        raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_POLICY: epoch record k={epoch['k']} but the sealed threshold is {policy['threshold']}")
    request = CK.build_release_request(
        binding=binding, epoch=int(epoch["epoch"]), role=role, participant_id=participant_id,
        recipient_public=recipient_key.public_bytes(), signer_seed=signer_seed, evidence=evidence,
    )
    shares: dict[int, bytes] = {}
    report: dict[str, Any] = {"released": [], "refused": {}, "request_bytes": len(request), "release_bytes": 0}
    for url in urls:
        if len(shares) >= int(epoch["k"]):
            break
        try:
            status, body = _post(url, "/release", request, ssl_context=ssl_context)
        except OSError as exc:
            report["refused"][url] = f"unreachable: {str(exc)[:200]}"
            continue
        if status != 200:
            report["refused"][url] = body.decode("utf-8", "replace")[:300]
            continue
        try:
            index, share = CK.open_release(body, epoch=epoch, request=request, recipient_key=recipient_key)
        except CK.ContentKeyError as exc:
            report["refused"][url] = str(exc)[:300]
            continue
        shares[index] = share
        report["released"].append(url)
        report["release_bytes"] += len(body)
    if len(shares) < int(epoch["k"]):
        first = next(iter(report["refused"].values()), "no validator answered")
        name = first.split(":", 1)[0] if first.startswith("REFUSED_") else "REFUSED_CONTENT_KEY_THRESHOLD"
        raise CK.ContentKeyError(
            f"{name}: epoch {epoch['epoch']}: {len(shares)} of the {epoch['k']} needed validators released; {json.dumps(report['refused'], sort_keys=True)}"
        )
    return CK.combine_shares(epoch, shares), report


# ---------------------------------------------------------------------------
# In the fleet: the share holder lives in each admission signer, the learner-facing admission
# coordinator is the gateway. A learner, a relay (publisher) and an auditor reach the validators
# only through the gateway; it forwards signed requests and signed, wrapped answers and can read
# neither a share nor a key.
# ---------------------------------------------------------------------------

import base64 as _b64

P_HOLDER = "/v1/content-key/holder"
P_HOLDERS = "/v1/content-key/holders"
P_DEAL = "/v1/content-key/deal"
P_RELEASE = "/v1/content-key/release"
P_EPOCH = "/v1/content-key/epoch"
_MAX_GATEWAY_BODY = 96 * 1024


def _b64e(raw: bytes) -> str:
    return _b64.b64encode(bytes(raw)).decode("ascii")


def _b64d(text: Any, limit: int = _MAX_GATEWAY_BODY) -> bytes:
    if not isinstance(text, str) or len(text) > 2 * limit:
        raise CK.ContentKeyError("REFUSED_CONTENT_KEY_FORMAT: a base64 field is missing or too large")
    try:
        return _b64.b64decode(text.encode("ascii"), validate=True)
    except Exception:
        raise CK.ContentKeyError("REFUSED_CONTENT_KEY_FORMAT: a field is not base64") from None


def _refusal(exc: BaseException) -> tuple[int, dict[str, Any]]:
    text = str(exc) if isinstance(exc, CK.ContentKeyError) else f"REFUSED_CONTENT_KEY_FORMAT: {type(exc).__name__}"
    return (403 if isinstance(exc, CK.ContentKeyError) else 400), {"ok": False, "error": text[:600]}


class SignerContentKeys:
    """The share holder inside one admission signer process (one validator key).

    Its hybrid key is made on first start next to the validator's signing seed (0600) and its public
    part is published as a statement signed by that validator; dealt shares are kept under the same
    directory exactly as dealt (sealed to the hybrid key). Requests arrive from the coordinator over
    the signer's existing authenticated link; every answer that matters is signed by the validator
    or wrapped to the requester."""

    PATHS = frozenset((P_HOLDER, P_DEAL, P_RELEASE, P_EPOCH))

    def __init__(self, run_object: Mapping[str, Any], *, validator_id: str, validator_seed: bytes, key_dir: Path,
                 revocation_lookup: Callable[[str], Any] | None,
                 attestation_revocation_lookup: Callable[[], bytes | None] | None = None):
        from mesh.control import schema as S

        policy = CK.policy_from_run_object(run_object)
        if policy["mode"] != "required":
            raise CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys is not sealed for this run")
        key_dir = Path(key_dir)
        key_path = key_dir / f"{validator_id}.content-key.kem"
        if key_path.is_file():
            key = CK.RecipientKey.from_private_bytes(key_path.read_bytes())
        else:
            import os as _os

            key = CK.RecipientKey.generate()
            tmp = key_path.with_suffix(".kem.tmp")
            fd = _os.open(tmp, _os.O_WRONLY | _os.O_CREAT | _os.O_TRUNC, 0o600)
            with _os.fdopen(fd, "wb") as fh:
                fh.write(key.private_bytes())
                fh.flush()
                _os.fsync(fh.fileno())
            _os.replace(tmp, key_path)
        binding = S.binding_of(dict(run_object))
        self.validator_id = str(validator_id)
        self.statement = CK.holder_statement(binding=binding, validator_id=self.validator_id,
                                             validator_seed=bytes(validator_seed)[:32], recipient_public=key.public_bytes())
        (key_dir / f"{validator_id}.content-key.pub.cbor").write_bytes(self.statement)
        self.holder = CK.ShareHolder(
            validator_id=self.validator_id, validator_seed=bytes(validator_seed)[:32], recipient_key=key, binding=binding,
            dealer_pubkeys=policy["dealers"], state_dir=key_dir / "content_key_shares",
        )
        self.service = ValidatorService(
            self.holder,
            make_authorizer(run_object, revocation_lookup=revocation_lookup,
                            attestation_revocation_lookup=attestation_revocation_lookup),
            release_log=key_dir / f"{validator_id}.content-key-releases.log",
        )

    def stats(self) -> dict[str, Any]:
        return {**self.service.stats, "epochs": self.holder.epochs()}

    def handle_json(self, path: str, req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            if path == P_HOLDER:
                return 200, {"ok": True, "validator_id": self.validator_id, "statement_b64": _b64e(self.statement)}
            if path == P_EPOCH:
                want = req.get("epoch")
                raw = self.holder.record_bytes(None if want is None else int(want))
                if raw is None:
                    raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_MISSING: this validator holds no share of epoch {want if want is not None else '(any)'}")
                return 200, {"ok": True, "validator_id": self.validator_id, "record_b64": _b64e(raw)}
            if path == P_DEAL:
                sealed = req.get("sealed")
                mine = sealed.get(self.validator_id) if isinstance(sealed, Mapping) else None
                if mine is None:
                    raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_DEAL: no sealed share for {self.validator_id!r} in the deal")
                status, out = self.service.handle("/deal", cbor.encode({"record": _b64d(req.get("record_b64")), "sealed": _b64d(mine)}))
            elif path == P_RELEASE:
                status, out = self.service.handle("/release", _b64d(req.get("request_b64")))
                if status == 200:
                    return 200, {"ok": True, "validator_id": self.validator_id, "release_b64": _b64e(out)}
            else:
                return 404, {"ok": False, "error": "not_found"}
            if status != 200:
                return status, {"ok": False, "validator_id": self.validator_id, "error": out.decode("utf-8", "replace")[:600]}
            return 200, {"ok": True, "validator_id": self.validator_id, **json.loads(out)}
        except Exception as exc:  # noqa: BLE001 - the refusal text is the answer
            return _refusal(exc)


class Gateway:
    """The coordinator's side: forward to every signer, hand back what they signed.

    ``call_validator(url, path, payload)`` is the coordinator's own authenticated call to a signer
    and returns ``(url, answer or None, error or None)``. The gateway checks only what it can
    (sizes, that a request or a deal is signed by whoever it names as signer, the run binding);
    who may have a key is each validator's decision."""

    def __init__(self, run_object: Mapping[str, Any], *, validator_urls: Sequence[str],
                 call_validator: Callable[[str, str, Mapping[str, Any]], tuple[str, Any, Any]]):
        from mesh.control import schema as S

        self.policy = CK.policy_from_run_object(run_object)
        if self.policy["mode"] != "required":
            raise CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys is not sealed for this run")
        self.binding = S.binding_of(dict(run_object))
        self.urls = [str(u) for u in validator_urls]
        self._call = call_validator
        self._lock = threading.Lock()
        self._records: dict[int, bytes] = {}
        self._newest_checked = 0.0
        self.stats = {"release_requests": 0, "releases_forwarded": 0, "release_refusals": 0, "deals": 0,
                      "epoch_reads": 0, "malformed": 0}

    @staticmethod
    def route(method: str, path: str) -> bool:
        """Whether this is one of the gateway's requests (exact paths; the one query form is ?epoch=N)."""
        if method == "POST":
            return path in (P_RELEASE, P_DEAL)
        if method != "GET":
            return False
        if path in (P_EPOCH, P_HOLDERS):
            return True
        head, _, tail = path.partition("?epoch=")
        return head == P_EPOCH and tail.isdigit() and len(tail) <= 9

    def _fanout(self, path: str, payload: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(self.urls))) as pool:
            return list(pool.map(lambda u: self._call(u, path, payload), self.urls))

    def _record(self, epoch: int | None) -> bytes:
        now = time.monotonic()
        with self._lock:
            if epoch is not None and epoch in self._records:
                return self._records[epoch]
            if epoch is None and self._records and now - self._newest_checked < 2.0:
                return self._records[max(self._records)]
        best: tuple[int, bytes] | None = None
        errors: list[str] = []
        for _url, body, err in self._fanout(P_EPOCH, {"epoch": epoch}):
            if err or not isinstance(body, Mapping) or not body.get("ok"):
                errors.append(str(err or "no answer")[:200])
                continue
            try:
                raw = _b64d(body.get("record_b64"))
                doc = CK.verify_epoch_record(raw, binding=self.binding, dealer_pubkeys=self.policy["dealers"])
            except CK.ContentKeyError as exc:
                errors.append(str(exc)[:200])
                continue
            if doc["kind"] == "content" and (best is None or int(doc["epoch"]) > best[0]):
                best = (int(doc["epoch"]), raw)
        if best is None:
            name = next((e for e in errors if e.startswith("REFUSED_")), "REFUSED_CONTENT_KEY_MISSING: no validator answered")
            raise CK.ContentKeyError(name if name.startswith("REFUSED_CONTENT_KEY_MISSING") else f"REFUSED_CONTENT_KEY_MISSING: no epoch record ({name})")
        with self._lock:
            self._records[best[0]] = best[1]
            if epoch is None:
                self._newest_checked = now
            while len(self._records) > 64:
                self._records.pop(min(self._records))
        return best[1]

    def handle(self, method: str, path: str, req: Mapping[str, Any] | None) -> tuple[int, dict[str, Any]]:
        try:
            if method == "GET" and path == P_HOLDERS:
                out = [body["statement_b64"] for _u, body, err in self._fanout(P_HOLDER, {})
                       if not err and isinstance(body, Mapping) and body.get("ok")]
                return 200, {"ok": True, "holders": out}
            if method == "GET":
                _head, _, tail = path.partition("?epoch=")
                self.stats["epoch_reads"] += 1
                raw = self._record(int(tail) if tail else None)
                return 200, {"ok": True, "record_b64": _b64e(raw)}
            if not isinstance(req, Mapping):
                raise CK.ContentKeyError("REFUSED_CONTENT_KEY_FORMAT: a JSON object is required")
            if path == P_DEAL:
                record = _b64d(req.get("record_b64"))
                CK.verify_epoch_record(record, binding=self.binding, dealer_pubkeys=self.policy["dealers"])
                sealed = req.get("sealed")
                if not isinstance(sealed, Mapping) or len(sealed) > 255 or any(not isinstance(v, str) or len(v) > 4096 for v in sealed.values()):
                    raise CK.ContentKeyError("REFUSED_CONTENT_KEY_FORMAT: sealed shares are missing or too large")
                accepted, refused = [], {}
                for url, body, err in self._fanout(P_DEAL, {"record_b64": _b64e(record), "sealed": dict(sealed)}):
                    if not err and isinstance(body, Mapping) and body.get("ok"):
                        accepted.append(str(body.get("validator_id")))
                    else:
                        refused[url] = str(err or "no answer")[:300]
                self.stats["deals"] += 1
                return 200, {"ok": True, "accepted": sorted(accepted), "refused": refused}
            if path == P_RELEASE:
                request = _b64d(req.get("request_b64"))
                payload, _pub, _outer = CK._verify_signed(CK._D_REQUEST, request, what="release request")
                if payload.get("binding") != self.binding:
                    raise CK.ContentKeyError("REFUSED_CONTENT_KEY_BINDING: request belongs to another run")
                self.stats["release_requests"] += 1
                releases, refused = [], {}
                for url, body, err in self._fanout(P_RELEASE, {"request_b64": _b64e(request)}):
                    if not err and isinstance(body, Mapping) and body.get("ok"):
                        releases.append(str(body["release_b64"]))
                    else:
                        refused[url] = str(err or "no answer")[:300]
                self.stats["releases_forwarded"] += len(releases)
                if not releases:
                    self.stats["release_refusals"] += 1
                    first = next((v for v in refused.values() if v.startswith("REFUSED_")), "REFUSED_CONTENT_KEY_THRESHOLD: no validator released")
                    return 403, {"ok": False, "error": first, "refused": refused}
                return 200, {"ok": True, "releases": releases, "refused": refused}
            return 404, {"ok": False, "error": "not_found"}
        except Exception as exc:  # noqa: BLE001 - the refusal text is the answer
            self.stats["malformed"] += 1
            return _refusal(exc)


def gateway_ssl_context(run_object: Mapping[str, Any], url: str, *, ca_file: Any = None) -> ssl.SSLContext | None:
    """The TLS context for a gateway URL: the run CA pinned by the sealed digest (the admission client's
    own rule), or None for a run that does not seal TLS. ``ca_file`` defaults to the run CA file this
    process was already given for its gRPC links."""
    import os

    from mesh.control.open_admission_cli import admission_tls_context
    from mesh.runtime.backbone import tls as _tls

    if ca_file is None:
        ca_file = os.environ.get(_tls.ENV_GRPC_TLS_CA, "").strip() or None
    try:
        return admission_tls_context(url, run_object, ca_file=ca_file)
    except RuntimeError as exc:
        raise CK.ContentKeyError(f"REFUSED_TLS_REQUIRED: content-key gateway: {exc}") from None


def _gateway_http(url: str, method: str, path: str, payload: Mapping[str, Any] | None, *, ssl_context: ssl.SSLContext | None,
                  timeout: float = 15.0) -> tuple[int, dict[str, Any], int]:
    parts = urlsplit(url)
    if parts.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout, context=ssl_context)
    else:
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
        resp = conn.getresponse()
        raw = resp.read(4 * _MAX_BODY)
        try:
            doc = json.loads(raw)
        except Exception:
            doc = {"ok": False, "error": f"HTTP {resp.status}"}
        return resp.status, (doc if isinstance(doc, dict) else {"ok": False, "error": "malformed answer"}), len(raw)
    finally:
        conn.close()


def _check_gateway_url(url: str, run_object: Mapping[str, Any]) -> None:
    from mesh.runtime.backbone import tls as _tls

    if _tls.is_sealed_tls_required(run_object) and not str(url).lower().startswith("https://"):
        raise CK.ContentKeyError(f"REFUSED_TLS_REQUIRED: the sealed run forbids a plaintext content-key endpoint {url!r}")


def fetch_epoch_record_via_gateway(admission_url: str, ssl_context: ssl.SSLContext | None, run_object: Mapping[str, Any],
                                   epoch: int | None = None) -> tuple[dict[str, Any], bytes]:
    """The signed record of an epoch (the newest when ``epoch`` is None), verified against the sealed
    dealer keys, the run binding and the sealed threshold."""
    from mesh.control import schema as S

    policy = CK.policy_from_run_object(run_object)
    if policy["mode"] != "required":
        raise CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys is not sealed for this run")
    _check_gateway_url(admission_url, run_object)
    path = P_EPOCH if epoch is None else f"{P_EPOCH}?epoch={int(epoch)}"
    try:
        status, doc, _n = _gateway_http(admission_url, "GET", path, None, ssl_context=ssl_context)
    except OSError as exc:
        raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_UNREACHABLE: gateway {admission_url!r}: {str(exc)[:200]}") from None
    if status != 200 or not doc.get("ok"):
        text = str(doc.get("error") or f"HTTP {status}")
        raise CK.ContentKeyError(text if text.startswith("REFUSED_") else f"REFUSED_CONTENT_KEY_MISSING: gateway: {text[:200]}")
    raw = _b64d(doc.get("record_b64"), _MAX_BODY)
    rec = CK.verify_epoch_record(raw, binding=S.binding_of(dict(run_object)), dealer_pubkeys=policy["dealers"])
    if int(rec["k"]) != policy["threshold"]:
        raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_POLICY: epoch record k={rec['k']} but the sealed threshold is {policy['threshold']}")
    if rec["kind"] != "content" or (epoch is not None and int(rec["epoch"]) != int(epoch)):
        raise CK.ContentKeyError("REFUSED_CONTENT_KEY_FORMAT: the gateway answered with another epoch record")
    return rec, raw


def fetch_epoch_key_via_gateway(
    admission_url: str,
    ssl_context: ssl.SSLContext | None,
    run_object: Mapping[str, Any],
    role: str,
    participant_id: str,
    signer_seed: bytes,
    recipient_key: CK.RecipientKey,
    evidence: bytes = b"",
    epoch: int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """One epoch's key through the gateway, verified exactly as :func:`fetch_epoch_key` verifies it:
    the epoch record is signed by a sealed dealer and has the sealed threshold, every release is
    signed by the validator that holds the share and answers THIS request and THIS hybrid key, every
    share matches its commitment, and the key rebuilt from k of them matches the record."""
    from mesh.control import schema as S

    rec, raw_record = fetch_epoch_record_via_gateway(admission_url, ssl_context, run_object, epoch)
    request = CK.build_release_request(
        binding=S.binding_of(dict(run_object)), epoch=int(rec["epoch"]), role=role, participant_id=participant_id,
        recipient_public=recipient_key.public_bytes(), signer_seed=signer_seed, evidence=evidence,
    )
    report: dict[str, Any] = {"epoch": int(rec["epoch"]), "released": [], "refused": {}, "request_bytes": len(request),
                              "release_bytes": 0, "epoch_record_bytes": len(raw_record)}
    try:
        status, doc, nbytes = _gateway_http(admission_url, "POST", P_RELEASE, {"request_b64": _b64e(request)}, ssl_context=ssl_context)
    except OSError as exc:
        raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_UNREACHABLE: gateway {admission_url!r}: {str(exc)[:200]}") from None
    report["answer_bytes"] = nbytes
    refused = doc.get("refused") if isinstance(doc.get("refused"), dict) else {}
    report["refused"] = {str(k): str(v)[:300] for k, v in refused.items()}
    shares: dict[int, bytes] = {}
    for item in (doc.get("releases") or ()) if status == 200 else ():
        try:
            release = _b64d(item, _MAX_BODY)
            index, share = CK.open_release(release, epoch=rec, request=request, recipient_key=recipient_key)
        except CK.ContentKeyError as exc:
            report["refused"][f"release-{len(report['refused'])}"] = str(exc)[:300]
            continue
        shares[index] = share
        report["released"].append(index)
        report["release_bytes"] += len(release)
    if len(shares) < int(rec["k"]):
        texts = [str(doc.get("error") or "")] + list(report["refused"].values())
        named = [t for t in texts if t.startswith("REFUSED_")]
        # a validator's own verdict on the requester names the refusal; a missing answer does not
        pick = next((t for t in named if t.startswith(("REFUSED_CONTENT_KEY_REVOKED", "REFUSED_CONTENT_KEY_NOT_ADMITTED",
                                                        "REFUSED_CONTENT_KEY_ATTESTATION"))), None)
        name = (pick or (named[0] if named and not shares else "REFUSED_CONTENT_KEY_THRESHOLD")).split(":", 1)[0]
        raise CK.ContentKeyError(
            f"{name}: epoch {rec['epoch']}: {len(shares)} of the {rec['k']} needed validators released; "
            f"{json.dumps(report['refused'], sort_keys=True)[:900]}")
    return CK.combine_shares(rec, shares), report


def deal_via_gateway(admission_url: str, ssl_context: ssl.SSLContext | None, run_object: Mapping[str, Any], *, epoch: int,
                     dealer_seed: bytes) -> dict[str, Any]:
    """The dealer: read each validator's signed hybrid key statement through the gateway, check it
    against the sealed validator keys, deal one epoch, post it, and keep nothing."""
    from mesh.control import open_admission as OA
    from mesh.control import schema as S

    policy = CK.policy_from_run_object(run_object)
    if policy["mode"] != "required":
        raise CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys is not sealed for this run")
    _check_gateway_url(admission_url, run_object)
    binding = S.binding_of(dict(run_object))
    vmap, _threshold, _policy = OA.validator_map(dict(run_object))
    status, doc, _n = _gateway_http(admission_url, "GET", P_HOLDERS, None, ssl_context=ssl_context)
    if status != 200:
        raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_DEAL: gateway holders: HTTP {status} {str(doc.get('error', ''))[:200]}")
    holders: dict[str, tuple[str, bytes, bytes]] = {}
    for item in doc.get("holders") or ():
        vid, sign_pub, kem_pub = CK.verify_holder_statement(_b64d(item), binding=binding, validators=vmap)
        holders[vid] = (vid, sign_pub, kem_pub)
    missing = sorted(set(vmap) - set(holders))
    if missing:
        raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_DEAL: no hybrid key statement from validators {missing}; every sealed validator holds a share")
    record, sealed, epoch_key = CK.deal_epoch(binding=binding, epoch=int(epoch), threshold=policy["threshold"],
                                              holders=[holders[v] for v in sorted(holders)], dealer_seed=bytes(dealer_seed)[:32])
    del epoch_key  # the dealer keeps nothing: publishers obtain the key by release like everyone else
    status, doc, _n = _gateway_http(admission_url, "POST", P_DEAL,
                                    {"record_b64": _b64e(record), "sealed": {v: _b64e(s) for v, s in sealed.items()}},
                                    ssl_context=ssl_context, timeout=30.0)
    if status != 200 or not doc.get("ok"):
        raise CK.ContentKeyError(str(doc.get("error") or f"REFUSED_CONTENT_KEY_DEAL: HTTP {status}"))
    accepted = list(doc.get("accepted") or ())
    if len(accepted) < policy["threshold"]:
        raise CK.ContentKeyError(f"REFUSED_CONTENT_KEY_DEAL: only {accepted} accepted the deal; refused: {json.dumps(doc.get('refused'), sort_keys=True)[:600]}")
    return {"epoch": int(epoch), "record_bytes": len(record), "accepted": sorted(accepted), "refused": doc.get("refused") or {},
            "holders": sorted(holders), "k": policy["threshold"]}


class EpochKeyRing:
    """One party's epoch keys, in memory only: a relay (role ``publisher``), a learner, an auditor.

    The hybrid session key is made here and never leaves the process. A key is asked for through
    the sealed gateways when an envelope names an epoch this party does not hold; a publisher also
    asks for the newest epoch at most every ``refresh_s`` seconds. A refusal is remembered and
    answered from memory until its back-off has passed (no retry storm): a validator's verdict on
    the requester (revoked, not admitted) waits 60 s doubling to 15 minutes, anything else 2 s
    doubling to 60 s."""

    def __init__(self, run_object: Mapping[str, Any], *, role: str, participant_id: str, signer_seed: bytes,
                 evidence: Callable[[], bytes] | None = None, ca_file: Any = None, refresh_s: float = 30.0,
                 gateways: Sequence[str] | None = None):
        self.policy = CK.policy_from_run_object(run_object)
        if self.policy["mode"] != "required":
            raise CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys is not sealed for this run")
        self._ro = dict(run_object)
        self.role, self.participant_id = str(role), str(participant_id)
        self._seed = bytes(signer_seed)[:32]
        self._evidence = evidence
        self._ca_file = ca_file
        self._gateways = [str(g) for g in (gateways if gateways is not None else self.policy["gateways"])]
        self._session = CK.RecipientKey.generate()
        self._keys: dict[int, bytes] = {}
        self._refused: dict[Any, tuple[float, float, str]] = {}  # epoch or "newest" -> (retry at, wait, refusal text)
        self._lock = threading.Lock()
        self._refresh_s = float(refresh_s)
        self._refreshed_at = 0.0
        self.stats: dict[str, Any] = {"releases_obtained": 0, "release_refusals": 0, "refusals_from_memory": 0,
                                      "request_bytes": 0, "answer_bytes": 0, "obtain_cpu_s": 0.0, "last_refusal": ""}

    def epochs(self) -> list[int]:
        with self._lock:
            return sorted(self._keys)

    def _obtain(self, epoch: int | None) -> int:
        slot: Any = "newest" if epoch is None else int(epoch)
        now = time.monotonic()
        held = self._refused.get(slot)
        if held is not None and now < held[0]:
            self.stats["refusals_from_memory"] += 1
            raise CK.ContentKeyError(held[2])
        if not self._gateways:
            raise CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: the run seals no transport_security.content_key_gateways")
        last: CK.ContentKeyError | None = None
        t0 = time.process_time()
        for url in self._gateways:
            try:
                ctx = gateway_ssl_context(self._ro, url, ca_file=self._ca_file)
                key, report = fetch_epoch_key_via_gateway(
                    url, ctx, self._ro, self.role, self.participant_id, self._seed, self._session,
                    evidence=(self._evidence() if self._evidence is not None else b""), epoch=epoch)
            except CK.ContentKeyError as exc:
                last = exc
                if str(exc).startswith(("REFUSED_CONTENT_KEY_REVOKED", "REFUSED_CONTENT_KEY_NOT_ADMITTED", "REFUSED_CONTENT_KEY_ATTESTATION")):
                    break  # the validators' verdict on this requester: another gateway asks the same validators
                continue
            except Exception as exc:  # noqa: BLE001 - evidence or transport trouble is a refusal by name, not a crash
                last = CK.ContentKeyError(f"REFUSED_CONTENT_KEY_UNREACHABLE: {type(exc).__name__}: {str(exc)[:200]}")
                continue
            self._keys[int(report["epoch"])] = key
            self._refused.pop(slot, None)
            self._refused.pop(int(report["epoch"]), None)
            self.stats["releases_obtained"] += len(report["released"])
            self.stats["request_bytes"] += int(report["request_bytes"])
            self.stats["answer_bytes"] += int(report.get("answer_bytes", 0)) + int(report.get("epoch_record_bytes", 0))
            self.stats["obtain_cpu_s"] += time.process_time() - t0
            return int(report["epoch"])
        text = str(last)
        verdict = text.startswith(("REFUSED_CONTENT_KEY_REVOKED", "REFUSED_CONTENT_KEY_NOT_ADMITTED", "REFUSED_CONTENT_KEY_ATTESTATION"))
        first, cap = (60.0, 900.0) if verdict else (2.0, 60.0)
        wait = min(cap, held[1] * 2.0) if held is not None else first
        self._refused[slot] = (now + wait, wait, text)
        self.stats["release_refusals"] += 1
        self.stats["last_refusal"] = text[:300]
        raise CK.ContentKeyError(text)

    def standing_refusal(self) -> str:
        """The validators' refusal of THIS requester (revoked, not admitted, attestation) while its
        back-off runs, else "". A caller uses it to stop asking a relay for envelopes it cannot open."""
        now = time.monotonic()
        for retry_at, _wait, text in list(self._refused.values()):
            if now < retry_at and text.startswith(("REFUSED_CONTENT_KEY_REVOKED", "REFUSED_CONTENT_KEY_NOT_ADMITTED",
                                                   "REFUSED_CONTENT_KEY_ATTESTATION")):
                return text
        return ""

    def _newest_epoch(self) -> int:
        """The number of the newest dealt epoch (its verified record), from the first gateway that answers."""
        last: CK.ContentKeyError | None = None
        for url in self._gateways:
            try:
                rec, _raw = fetch_epoch_record_via_gateway(url, gateway_ssl_context(self._ro, url, ca_file=self._ca_file), self._ro)
                return int(rec["epoch"])
            except CK.ContentKeyError as exc:
                last = exc
        raise last or CK.ContentKeyError("REFUSED_CONTENT_KEY_POLICY: the run seals no transport_security.content_key_gateways")

    def key_for(self, epoch: int) -> bytes:
        with self._lock:
            key = self._keys.get(int(epoch))
            if key is None:
                self._obtain(int(epoch))
                key = self._keys[int(epoch)]
            return key

    def newest(self, *, force: bool = False) -> tuple[int, bytes]:
        """(epoch, key) of the newest epoch this party holds, asking the gateway for a newer one at
        most every ``refresh_s`` seconds (``force``: at most every 2 s). Refused by name when it holds none."""
        with self._lock:
            now = time.monotonic()
            if not self._keys or now - self._refreshed_at >= (2.0 if force else self._refresh_s):
                self._refreshed_at = now
                try:
                    newest = self._newest_epoch()
                    if newest not in self._keys:
                        self._obtain(newest)
                except CK.ContentKeyError:
                    if not self._keys:
                        raise
            epoch = max(self._keys)
            return epoch, self._keys[epoch]

    def open(self, kind: str, blob: bytes) -> bytes:
        epoch = CK.blob_epoch(blob)
        return CK.open_blob({epoch: self.key_for(epoch)}, kind, blob)


def open_served_blob(ring: "EpochKeyRing", kind: str, envelope: bytes, record_blob_cid: str) -> bytes:
    """The auditor's read (and any reader's): open an envelope a relay served and hand the plaintext
    on only if its content id is the one the SIGNED record names. Refused by name otherwise."""
    from mesh.runtime.backbone.store import BlobStore

    plain = ring.open(kind, envelope)
    if BlobStore.cid_of(plain) != str(record_blob_cid):
        raise CK.ContentKeyError("REFUSED_CONTENT_BLOB_RECORD: the opened blob is not the one the signed record names")
    return plain


def dealer_main(*, work_dir: str, epoch: int, dealer_seed_file: str, admission_url: str, root_pub: str = "",
                run_object: str = "", ca_file: str = "") -> int:
    """`launch_common.py content-key-deal`: deal one epoch through the gateway. Rotation is dealing N+1.

    The run object is the kit's signed one, verified against the pinned root key like every trusted
    role; the dealer's seed is read from its file and nothing about the epoch key is kept or printed."""
    import os

    from mesh.control import production_policy as PP
    from mesh.runtime.backbone import tls as _tls

    work = Path(work_dir).resolve()
    ro_path = Path(run_object).resolve() if run_object else work / "run" / "run-object.cbor"
    try:
        ro = PP.verify_and_enforce_run_object_file(
            ro_path, root_pub_path=(root_pub or None), work_dir=work, env=os.environ, where="content-key-deal", as_system_exit=True)
        _tls.set_sealed_transport_security(ro)
        ca = ca_file
        if not ca:
            try:
                ca = str((json.loads((work / "cluster_info.json").read_text(encoding="utf-8")).get("tls_pki") or {}).get("ca_cert_path") or "")
            except (OSError, ValueError):
                ca = ""
        seed = Path(dealer_seed_file).read_bytes()
        if len(seed) < 32:
            raise CK.ContentKeyError("REFUSED_CONTENT_KEY_FORMAT: the dealer seed file holds fewer than 32 bytes")
        out = deal_via_gateway(admission_url, gateway_ssl_context(ro, admission_url, ca_file=(ca or None)), ro,
                               epoch=int(epoch), dealer_seed=seed[:32])
    except CK.ContentKeyError as exc:
        sys.stdout.write(f"[content-key-deal] REFUSED {exc}\n")
        return 2
    sys.stdout.write(f"[content-key-deal] DEALT epoch={out['epoch']} k={out['k']} holders={len(out['holders'])} "
                     f"accepted={','.join(out['accepted'])} refused={json.dumps(out['refused'], sort_keys=True)}\n")
    return 0


def _load_run_object(path: str) -> dict[str, Any]:
    from mesh.control import production_policy as PP

    return PP.verify_and_enforce_run_object_file(path)


def _client_context(args: argparse.Namespace) -> ssl.SSLContext | None:
    from mesh.runtime.backbone import tls

    if not args.tls_ca:
        return None
    return tls.make_etcd_ssl_context(ca_path=args.tls_ca, cert_path=args.tls_cert or None, key_path=args.tls_key or None)


def store_lookups(store: Any, run_object: Mapping[str, Any]) -> tuple[Callable[[str], Any], Callable[[], bytes | None]]:
    """The two rows a share-release service reads before it releases: a participant's revocation record and
    the signed statement of revoked releases and devices. Both live under the run's members partition (where
    the admission services and the operator's tools write them)."""
    from mesh.control import open_admission as OA
    from mesh.control import schema as S
    part = S.Partition(str(run_object["run_id"]), "members")

    def revocation_lookup(pid: str):
        row, _rev = store.get(part.key(OA.revoked_participant_key(pid)))
        return row

    def attestation_revocation_lookup():
        from mesh.control.attestation_service import KEY_REVOCATION as _KEY_REVOCATION
        row, _rev = store.get(part.key(_KEY_REVOCATION))
        return None if row is None else bytes(row.value)

    return revocation_lookup, attestation_revocation_lookup


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="validator share-release service for epoch content keys")
    ap.add_argument("--run-object", required=True, help="the sealed run object file")
    ap.add_argument("--validator-id", required=True)
    ap.add_argument("--validator-seed-file", required=True, help="this validator's Ed25519 seed (32 bytes)")
    ap.add_argument("--kem-key-file", required=True, help="this validator's hybrid decryption key (96 bytes)")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--tls-cert", default="")
    ap.add_argument("--tls-key", default="")
    ap.add_argument("--tls-ca", default="")
    ap.add_argument("--store-endpoint", action="append", default=[], help="control store endpoints (revocation rows)")
    ap.add_argument("--release-log", default="")
    ap.add_argument("--state-dir", required=True, help="where dealt shares are kept, sealed to this validator's hybrid key")
    args = ap.parse_args(argv)

    from mesh.control import open_admission as OA
    from mesh.control import schema as S
    from mesh.runtime.backbone import pq_kex, tls

    run_object = _load_run_object(args.run_object)
    tls.set_sealed_transport_security(run_object)
    policy = CK.policy_from_run_object(run_object)
    if policy["mode"] != "required":
        raise SystemExit("REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys is not sealed for this run")
    if tls.is_sealed_tls_required() and not (args.tls_cert and args.tls_key):
        raise SystemExit("REFUSED_TLS_REQUIRED: the sealed run requires TLS on the share-release service")

    revocation_lookup = None
    attestation_revocation_lookup = None
    if args.store_endpoint:
        from mesh.control.client import EtcdControlStore

        tls.enforce_etcd_tls_endpoints(args.store_endpoint)
        store = EtcdControlStore(args.store_endpoint, ssl_context=_client_context(args)) if args.tls_ca else EtcdControlStore(args.store_endpoint)

        revocation_lookup, attestation_revocation_lookup = store_lookups(store, run_object)

    holder = CK.ShareHolder(
        validator_id=args.validator_id,
        validator_seed=Path(args.validator_seed_file).read_bytes()[:32],
        recipient_key=CK.RecipientKey.from_private_bytes(Path(args.kem_key_file).read_bytes()),
        binding=S.binding_of(run_object),
        dealer_pubkeys=policy["dealers"],
        state_dir=args.state_dir,
    )
    mtls = tls.is_sealed_mtls_control(run_object) and tls.is_sealed_tls_required(run_object)
    if mtls and not args.tls_ca:
        raise SystemExit("REFUSED_TLS_CONFIG: sealed mtls_control needs --tls-ca to verify the dealer's client certificate")
    service = ValidatorService(
        holder, make_authorizer(run_object, revocation_lookup=revocation_lookup,
                                attestation_revocation_lookup=attestation_revocation_lookup),
        release_log=Path(args.release_log) if args.release_log else None,
        deal_needs_client_cert=mtls,
    )
    ctx = None
    if args.tls_cert and args.tls_key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(certfile=args.tls_cert, keyfile=args.tls_key)
        if args.tls_ca:
            # Learners have no certificate, so one is optional at the handshake; /deal requires it.
            tls.verify_ca_pin(Path(args.tls_ca).read_bytes())
            ctx.load_verify_locations(cafile=args.tls_ca)
            ctx.verify_mode = ssl.CERT_OPTIONAL
        pq_kex.apply_to_context(ctx, what="share-release service")
    server = service.serve(args.bind, args.port, ssl_context=ctx)
    sys.stdout.write(json.dumps({"ready": True, "port": server.server_address[1], "validator_id": args.validator_id,
                                 "pq_kex": pq_kex.sealed_mode(), "tls": ctx is not None}) + "\n")
    sys.stdout.flush()
    try:
        sys.stdin.readline()
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
