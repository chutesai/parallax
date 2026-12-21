"""Relay TLS public-parameter distribution server and fail-closed pinned fetcher.

Serves ONLY strictly public, cryptographically verifiable run bootstrap data
(``run-object.cbor``, ``root.pub``, ``tls_ca.crt``, ``cluster_public.json``).
Learners pin ``trust_root_sha256`` (and optionally ``tls_ca_sha256``), verify the
relay TLS leaf certificate against the pinned Run CA, and verify ``run-object.cbor``
under ``root.pub`` before accepting any relay endpoints or corpus URLs.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import http.server
import json
import os
import signal
import socketserver
import ssl
import urllib.parse
from pathlib import Path
from typing import Any, Mapping, Sequence

from cryptography import x509

from mesh.runtime.backbone.tls import cert_der_sha256
from mesh.wire import envelope


class PublicParamsError(RuntimeError):
    """Fail-closed error fetching or verifying run public parameters."""


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _verify_run_object_chain(
    ro_bytes: bytes,
    root_pub: bytes | None,
    cs_cert_bytes: bytes | None = None,
    cg_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Verify ``run-object.cbor`` via real ``root -> control-service-cert -> run-object`` chain and genesis mode binding."""
    from mesh.control import production_policy as _PP, schema as _S
    from mesh.wire import ids as _ids

    if not isinstance(root_pub, (bytes, bytearray)) or len(root_pub) != 32:
        raise PublicParamsError(
            "REFUSED_MISSING_PINNED_ROOT_KEY: pinned 32-byte root public key is required "
            "to verify the cluster-genesis / control-service-cert / run-object chain"
        )
    root_pub = bytes(root_pub)

    cg: dict[str, Any] | None = None
    if cg_bytes:
        try:
            cg_ver = envelope.verify("cluster-genesis", cg_bytes, root_pub)
            cg = _S.CLUSTER_GENESIS.decode(cg_ver.body_bytes)
        except Exception as exc:
            raise PublicParamsError(f"REFUSED_UNTRUSTED_GENESIS: cluster-genesis verification failed: {exc}") from None

    if cs_cert_bytes:
        cs = envelope.verify("control-service-cert", cs_cert_bytes, root_pub)
        if cg is not None and _ids.cid(cs_cert_bytes) != cg["control_service_cert_cid"]:
            raise PublicParamsError("REFUSED_UNTRUSTED_GENESIS: control-service-cert CID disagrees with ClusterGenesis")
        signer_pub = bytes(cs.body["subject_pubkey"])
        ro_body = envelope.verify("run-object", ro_bytes, signer_pub).body
    else:
        ro_body = envelope.verify("run-object", ro_bytes, root_pub).body

    if cg is not None:
        try:
            _PP.enforce_genesis_run_mode_binding(cg, ro_body, where="public_params")
        except _PP.ProductionPolicyError as exc:
            raise PublicParamsError(str(exc)) from None
    elif ro_body.get("production_launch") is True or _PP.has_signed_proof_run_marker(ro_body):
        raise PublicParamsError(
            "REFUSED_MISSING_GENESIS: cluster-genesis.cbor is required to authenticate run_mode binding "
            "for a production/proof-marked RunObject"
        )
    return ro_body


class PublicParamsServer(_ThreadedHTTPServer):
    """Read-only HTTPS server mounted on relay hosts for untrusted learner bootstrap."""

    def __init__(
        self,
        *,
        bind_host: str,
        port: int,
        run_object_path: Path | str,
        root_pub_path: Path | str,
        tls_ca_path: Path | str,
        tls_cert_path: Path | str,
        tls_key_path: Path | str,
        cluster_public_path: Path | str,
        control_service_cert_path: Path | str | None = None,
        relay_index: int = 0,
        release_stamp: str = "",
        git_sha: str = "",
        bootstrap_record_path: Path | str | None = None,
        admission_url: str | None = None,
    ) -> None:
        # the file the operator's `python -m mesh.control.bootstrap_record publish --out` keeps current (None: path not served)
        self.bootstrap_record_path = Path(bootstrap_record_path) if bootstrap_record_path else None
        ro_bytes = Path(run_object_path).read_bytes()
        root_pub = Path(root_pub_path).read_bytes()
        if len(root_pub) != 32:
            raise PublicParamsError("root.pub must be 32 bytes")
        cs_cert_bytes: bytes | None = None
        if control_service_cert_path and Path(control_service_cert_path).is_file():
            cs_cert_bytes = Path(control_service_cert_path).read_bytes()
        else:
            sibling = Path(run_object_path).parent / "control-service-cert.cbor"
            if sibling.is_file():
                cs_cert_bytes = sibling.read_bytes()
        cg_bytes: bytes | None = None
        cg_sibling = Path(run_object_path).parent / "cluster-genesis.cbor"
        if cg_sibling.is_file():
            cg_bytes = cg_sibling.read_bytes()
        # Fail closed on startup if run-object.cbor does not verify under root trust chain and genesis mode binding
        ro_body = _verify_run_object_chain(ro_bytes, root_pub, cs_cert_bytes, cg_bytes)
        tls_ca_pem = Path(tls_ca_path).read_bytes()
        cluster_pub = json.loads(Path(cluster_public_path).read_text(encoding="utf-8"))
        if admission_url and str(admission_url).strip():
            cluster_pub["admission_url"] = str(admission_url).strip()
        if str(cluster_pub.get("run_id")) != str(ro_body.get("run_id")):
            raise PublicParamsError("cluster_public.json run_id disagrees with signed run-object.cbor")
        if str(cluster_pub.get("run_genesis_id")) != str(ro_body.get("run_genesis_id")):
            raise PublicParamsError("cluster_public.json run_genesis_id disagrees with signed run-object.cbor")

        self.relay_index = int(relay_index)
        self.release_stamp = str(release_stamp or os.environ.get("MESH_RELEASE_STAMP", ""))
        self.git_sha = str(git_sha or os.environ.get("MESH_GIT_SHA", ""))
        bundle = {
            "schema": "fine3-public-params-bundle:1",
            "cluster_public": cluster_pub,
            "root_pub_hex": root_pub.hex(),
            "tls_ca_pem": tls_ca_pem.decode("utf-8"),
            "run_object_cbor_hex": ro_bytes.hex(),
            "relay_index": self.relay_index,
            "release_stamp": self.release_stamp,
        }
        if cs_cert_bytes is not None:
            bundle["control_service_cert_cbor_hex"] = cs_cert_bytes.hex()
        if cg_bytes is not None:
            bundle["cluster_genesis_cbor_hex"] = cg_bytes.hex()
        self._bundle_bytes = json.dumps(bundle, sort_keys=True).encode("utf-8")

        super().__init__((str(bind_host), int(port)), _PublicParamsHandler)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(certfile=str(tls_cert_path), keyfile=str(tls_key_path))
        from mesh.runtime.backbone import pq_kex as _pq_kex
        # The mode comes from the run object this server just verified and serves.
        _pq_kex.apply_to_context(ctx, mode=_pq_kex.mode_from_run_object(ro_body), what="public-params server")
        self.socket = ctx.wrap_socket(self.socket, server_side=True)


class _PublicParamsHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        srv: PublicParamsServer = self.server  # type: ignore[assignment]
        if self.path == "/v1/public-params":
            self._send(200, srv._bundle_bytes)
            return
        if self.path == "/v1/bootstrap-record" and srv.bootstrap_record_path is not None:
            # the validator-signed relay list: it authenticates itself, so it is served to anyone, as stored
            try:
                self._send(200, srv.bootstrap_record_path.read_bytes()[: 512 * 1024])
            except OSError:
                self._send(404, b'{"error":"no record"}')
            return
        if self.path == "/v1/health":
            payload = json.dumps({
                "ok": True,
                "role": "public_params",
                "relay_index": srv.relay_index,
                "release_stamp": srv.release_stamp,
                "git_sha": srv.git_sha,
            }, sort_keys=True).encode("utf-8")
            self._send(200, payload)
            return
        self._send(404, b'{"error":"not found"}')


def _fetch_one_url(url: str, *, timeout_s: float, observed: dict[str, Any] | None = None) -> tuple[bytes, bytes]:
    """Fetch ``/v1/public-params`` over TLS, returning ``(peer_cert_der, body_bytes)``.

    This is a FIRST CONTACT: the caller has pins and no run object yet, so it cannot know the
    sealed ``transport_security.pq_kex``. The connection is made with the library's own offer
    and its key exchange group is written to ``observed["group"]`` (None when this runtime
    cannot tell); the caller judges it once the fetched run object is verified. The only bytes
    this function sends are the TLS handshake and ``GET /v1/public-params`` with a Host header.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https":
        raise PublicParamsError(f"public-params URL must use https://, got {url!r}")
    host = parsed.hostname
    port = parsed.port or 443
    if not host:
        raise PublicParamsError(f"invalid URL {url!r}")
    # First-contact bootstrap: verify peer cert against pinned Run CA immediately after handshake
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    from mesh.runtime.backbone import pq_kex as _pq_kex
    # the process-wide mode when one is installed (a trusted process that re-fetches), and in
    # every case a context whose connections report their group
    _pq_kex.observing_context(_pq_kex.apply_to_context(ctx, what=f"public-params fetch from {url}"))
    conn = http.client.HTTPSConnection(host, port, timeout=float(timeout_s), context=ctx)
    try:
        conn.connect()
        if observed is not None:
            observed["group"] = _pq_kex.negotiated_group(conn.sock) if conn.sock is not None else None
        peer_der = conn.sock.getpeercert(binary_form=True) if conn.sock is not None else b""
        if not peer_der:
            raise PublicParamsError(f"no TLS peer certificate presented by {url}")
        conn.request("GET", "/v1/public-params")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise PublicParamsError(f"{url} returned HTTP {resp.status}")
        return peer_der, body
    finally:
        conn.close()


def fetch_and_verify_public_params(
    relay_urls: Sequence[str],
    *,
    trust_root_sha256: str,
    tls_ca_sha256: str | None = None,
    out_trust_dir: Path | str | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Fetch run public parameters from the first reachable relay and verify all cryptographic pins.

    Fail-closed checks:
      1. ``sha256(root_pub) == trust_root_sha256``.
      2. If ``tls_ca_sha256`` is supplied, ``sha256(DER(tls_ca_pem)) == tls_ca_sha256``.
      3. The TLS peer certificate presented on the wire was directly issued by ``tls_ca_pem``.
      4. ``run-object.cbor`` Ed25519 signature verifies under ``root_pub``.
      5. ``cluster_public.run_id`` and ``cluster_public.run_genesis_id`` match signed ``run-object.cbor``.
      6. If the verified run object seals ``transport_security.pq_kex=required``: the connection it
         was fetched on used the hybrid group, else ``REFUSED_PQ_KEX_REQUIRED`` (or
         ``REFUSED_PQ_KEX_RUNTIME`` when this runtime cannot tell). Nothing fetched is written or
         returned, and no other relay is tried: a relay of such a run is never classical-only.
    """
    expected_root_pin = str(trust_root_sha256 or "").strip().lower()
    if len(expected_root_pin) != 64:
        raise PublicParamsError("trust_root_sha256 must be 64 hex chars")
    expected_ca_pin = str(tls_ca_sha256 or "").strip().lower()
    if expected_ca_pin and len(expected_ca_pin) != 64:
        raise PublicParamsError("tls_ca_sha256 must be 64 hex chars when specified")

    errors: list[str] = []
    for raw_url in relay_urls:
        url = str(raw_url or "").strip().rstrip("/")
        if not url:
            continue
        seen: dict[str, Any] = {}
        try:
            peer_der, body = _fetch_one_url(url, timeout_s=timeout_s, observed=seen)
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            continue

        try:
            doc = json.loads(body.decode("utf-8"))
            root_pub = bytes.fromhex(str(doc["root_pub_hex"]))
            if len(root_pub) != 32 or hashlib.sha256(root_pub).hexdigest() != expected_root_pin:
                raise PublicParamsError("trust_root_sha256 mismatch")

            tls_ca_pem = str(doc["tls_ca_pem"]).encode("utf-8")
            ca_sha = cert_der_sha256(tls_ca_pem).hex()
            if expected_ca_pin and ca_sha != expected_ca_pin:
                raise PublicParamsError(f"tls_ca_sha256 mismatch: got {ca_sha}, expected {expected_ca_pin}")

            # Verify the TLS peer cert presented on the wire is genuinely issued by the pinned Run CA
            peer_cert = x509.load_der_x509_certificate(peer_der)
            ca_cert = x509.load_pem_x509_certificate(tls_ca_pem)
            try:
                peer_cert.verify_directly_issued_by(ca_cert)
            except Exception as exc:
                raise PublicParamsError(f"relay TLS peer cert not issued by Run CA: {exc}") from None

            ro_bytes = bytes.fromhex(str(doc["run_object_cbor_hex"]))
            cs_hex = doc.get("control_service_cert_cbor_hex")
            cs_bytes = bytes.fromhex(str(cs_hex)) if cs_hex else None
            cg_hex = doc.get("cluster_genesis_cbor_hex")
            cg_bytes = bytes.fromhex(str(cg_hex)) if cg_hex else None
            ro_body = _verify_run_object_chain(ro_bytes, root_pub, cs_bytes, cg_bytes)
            cluster_public = dict(doc["cluster_public"])
            if str(cluster_public.get("run_id")) != str(ro_body.get("run_id")):
                raise PublicParamsError("cluster_public.run_id does not match signed run-object")
            if str(cluster_public.get("run_genesis_id")) != str(ro_body.get("run_genesis_id")):
                raise PublicParamsError("cluster_public.run_genesis_id does not match signed run-object")
            if expected_ca_pin and str(cluster_public.get("tls_ca_sha256", "")).lower() not in ("", expected_ca_pin):
                raise PublicParamsError("cluster_public.tls_ca_sha256 disagrees with pinned CA")
        except PublicParamsError:
            raise
        except Exception as exc:
            raise PublicParamsError(f"verification failed for {url}: {exc}") from None

        # First-contact rule: the run object is verified now, so its sealed key exchange mode
        # is known; the connection that carried it is judged before anything is kept.
        from mesh.runtime.backbone import pq_kex as _pq_kex
        try:
            _pq_kex.first_contact_check(seen.get("group"), ro_body, f"the public-params fetch from {url}")
        except _pq_kex.PqKexRefused as exc:
            raise PublicParamsError(str(exc)) from None

        if out_trust_dir is not None:
            tdir = Path(out_trust_dir)
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "root.pub").write_bytes(root_pub)
            (tdir / "tls_ca.crt").write_bytes(tls_ca_pem)
            (tdir / "run-object.cbor").write_bytes(ro_bytes)
            if cs_bytes is not None:
                (tdir / "control-service-cert.cbor").write_bytes(cs_bytes)
            if cg_bytes is not None:
                (tdir / "cluster-genesis.cbor").write_bytes(cg_bytes)
            (tdir / "cluster_public.json").write_text(
                json.dumps(cluster_public, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        return {
            "source_url": url,
            "cluster_public": cluster_public,
            "root_pub": root_pub,
            "tls_ca_pem": tls_ca_pem,
            "tls_ca_sha256": ca_sha,
            "run_object_bytes": ro_bytes,
            "run_object_body": ro_body,
            "kex_group": seen.get("group"),
        }

    raise PublicParamsError(f"all public-params relays failed: {'; '.join(errors)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relay public-parameters TLS server")
    parser.add_argument("--bind-host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--run-object", required=True)
    parser.add_argument("--control-service-cert", default=None)
    parser.add_argument("--root-pub", required=True)
    parser.add_argument("--tls-ca", required=True)
    parser.add_argument("--tls-cert", required=True)
    parser.add_argument("--tls-key", required=True)
    parser.add_argument("--cluster-public", required=True)
    parser.add_argument("--relay-index", type=int, default=0)
    parser.add_argument("--release-stamp", default="")
    parser.add_argument("--git-sha", default="")
    parser.add_argument("--bootstrap-record-file", default=None,
                        help="serve this file at /v1/bootstrap-record (kept current by the operator's bootstrap publish command)")
    parser.add_argument("--admission-url", default="",
                        help="optional admission coordinator URL merged into served cluster_public without modifying the file on disk")
    args = parser.parse_args(argv)

    srv = PublicParamsServer(
        bind_host=args.bind_host,
        port=args.port,
        run_object_path=args.run_object,
        control_service_cert_path=args.control_service_cert,
        root_pub_path=args.root_pub,
        tls_ca_path=args.tls_ca,
        tls_cert_path=args.tls_cert,
        tls_key_path=args.tls_key,
        cluster_public_path=args.cluster_public,
        relay_index=args.relay_index,
        release_stamp=args.release_stamp,
        git_sha=args.git_sha,
        bootstrap_record_path=args.bootstrap_record_file,
        admission_url=args.admission_url or None,
    )

    def _on_sig(_s, _f):
        srv._BaseServer__shutdown_request = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    print(
        f"[public-params:relay-{args.relay_index}] PUBLIC_PARAMS_READY "
        f"bind={args.bind_host}:{srv.server_port} release_stamp={srv.release_stamp}",
        flush=True,
    )
    try:
        srv.serve_forever(poll_interval=0.25)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
