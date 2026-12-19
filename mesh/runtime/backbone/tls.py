"""Run-bound TLS/mTLS PKI and transport helpers for multi-host WAN deployments.

Provides:
  - Internal Run CA generation (`generate_run_ca`) and per-host/role leaf
    certificates (`issue_run_cert`) cryptographically bound to `run_genesis_id`.
  - Centralized gRPC channel and server-port helpers (`make_grpc_channel`,
    `add_grpc_server_port`) controlled by kill switch `MESH_GRPC_TLS`
    (default `"0"` for backward compatibility with existing local/LAN runs).
  - etcd mTLS SSLContext builder (`make_etcd_ssl_context`) controlled by
    `MESH_ETCD_TLS_CA` / `MESH_ETCD_TLS_CERT` / `MESH_ETCD_TLS_KEY`.
  - Transparent dial-map resolution (`MESH_BACKBONE_DIAL_MAP`) preserving TLS
    peer SAN verification (`grpc.ssl_target_name_override`) across L4 proxies.
"""
from __future__ import annotations

import datetime
import hashlib
import ipaddress
import logging
import os
import ssl
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


ENV_GRPC_TLS = "MESH_GRPC_TLS"
ENV_GRPC_TLS_CA = "MESH_GRPC_TLS_CA"
ENV_GRPC_TLS_CERT = "MESH_GRPC_TLS_CERT"
ENV_GRPC_TLS_KEY = "MESH_GRPC_TLS_KEY"
ENV_GRPC_TLS_REQUIRE_CLIENT_AUTH = "MESH_GRPC_TLS_REQUIRE_CLIENT_AUTH"
ENV_GRPC_TLS_SERVER_NAME = "MESH_GRPC_TLS_SERVER_NAME"
ENV_GRPC_TLS_RUN_GENESIS_ID = "MESH_GRPC_TLS_RUN_GENESIS_ID"

ENV_ETCD_TLS_CA = "MESH_ETCD_TLS_CA"
ENV_ETCD_TLS_CERT = "MESH_ETCD_TLS_CERT"
ENV_ETCD_TLS_KEY = "MESH_ETCD_TLS_KEY"

ENV_DIAL_MAP = "MESH_BACKBONE_DIAL_MAP"


_SEALED_TLS_LOCK = threading.Lock()
_SEALED_TLS_REQUIRED: bool = False
_SEALED_RUN_CA_SHA256: bytes | None = None
_SEALED_MTLS_CONTROL: bool = True
_SEALED_RUN_GENESIS_ID: bytes | None = None


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _falsy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("0", "false", "no", "off")


def transport_security_from_run_object(run_object: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(run_object, Mapping):
        return None
    ts = run_object.get("transport_security")
    return dict(ts) if isinstance(ts, Mapping) else None


def is_sealed_tls_required(run_object: Mapping[str, Any] | None = None) -> bool:
    ts = transport_security_from_run_object(run_object)
    if ts is not None:
        return bool(ts.get("tls_required", False))
    with _SEALED_TLS_LOCK:
        return _SEALED_TLS_REQUIRED


def get_sealed_run_ca_sha256(run_object: Mapping[str, Any] | None = None) -> bytes | None:
    ts = transport_security_from_run_object(run_object)
    if ts is not None:
        raw = ts.get("run_ca_sha256")
        if isinstance(raw, (bytes, bytearray)) and len(raw) == 32:
            return bytes(raw)
        if isinstance(raw, str) and len(raw) == 64:
            return bytes.fromhex(raw)
        return None
    with _SEALED_TLS_LOCK:
        return _SEALED_RUN_CA_SHA256


def get_sealed_run_genesis_id(run_object: Mapping[str, Any] | None = None) -> bytes | None:
    if isinstance(run_object, Mapping) and run_object.get("run_genesis_id") is not None:
        return _normalize_run_genesis_bytes(run_object.get("run_genesis_id"))
    with _SEALED_TLS_LOCK:
        return _SEALED_RUN_GENESIS_ID


def is_sealed_mtls_control(run_object: Mapping[str, Any] | None = None) -> bool:
    ts = transport_security_from_run_object(run_object)
    if ts is not None:
        return bool(ts.get("mtls_control", True))
    with _SEALED_TLS_LOCK:
        return _SEALED_MTLS_CONTROL


def set_sealed_transport_security(run_object: Mapping[str, Any] | None) -> bool:
    """Install process-wide sealed TLS enforcement from a validated RunObject.

    When ``run_object['transport_security']['tls_required']`` is True, TLS is
    mandatory across gRPC, etcd, and canon endpoints with NO silent plaintext
    fallback. When absent/False, 589306942 defaults remain unchanged.
    """
    global _SEALED_TLS_REQUIRED, _SEALED_RUN_CA_SHA256, _SEALED_MTLS_CONTROL, _SEALED_RUN_GENESIS_ID
    ts = transport_security_from_run_object(run_object)
    req = bool(ts.get("tls_required", False)) if ts is not None else False
    pin: bytes | None = None
    if ts is not None and ts.get("run_ca_sha256") is not None:
        raw = ts["run_ca_sha256"]
        pin = bytes.fromhex(raw) if isinstance(raw, str) else bytes(raw)
    mtls = bool(ts.get("mtls_control", True)) if ts is not None else True
    rg_bytes: bytes | None = None
    if req and isinstance(run_object, Mapping) and run_object.get("run_genesis_id") is not None:
        try:
            rg_bytes = _normalize_run_genesis_bytes(run_object.get("run_genesis_id"))
        except Exception:
            rg_bytes = None
    with _SEALED_TLS_LOCK:
        _SEALED_TLS_REQUIRED = req
        _SEALED_RUN_CA_SHA256 = pin
        _SEALED_MTLS_CONTROL = mtls
        _SEALED_RUN_GENESIS_ID = rg_bytes
    return req


def reset_sealed_transport_security() -> None:
    """Reset process-wide sealed TLS policy (for test teardown only)."""
    global _SEALED_TLS_REQUIRED, _SEALED_RUN_CA_SHA256, _SEALED_MTLS_CONTROL, _SEALED_RUN_GENESIS_ID
    with _SEALED_TLS_LOCK:
        _SEALED_TLS_REQUIRED = False
        _SEALED_RUN_CA_SHA256 = None
        _SEALED_MTLS_CONTROL = True
        _SEALED_RUN_GENESIS_ID = None


def verify_ca_pin(ca_pem: bytes, expected_sha256: bytes | None = None) -> None:
    pin = expected_sha256 if expected_sha256 is not None else get_sealed_run_ca_sha256()
    if pin is None:
        return
    actual = cert_der_sha256(ca_pem)
    if actual != bytes(pin):
        raise RuntimeError(
            f"REFUSED_TLS_CA_PIN: CA cert SHA-256 {actual.hex()} != sealed {bytes(pin).hex()}"
        )


def enforce_etcd_tls_endpoints(endpoints: Sequence[str], *, run_object: Mapping[str, Any] | None = None) -> None:
    if not is_sealed_tls_required(run_object):
        return
    for ep in endpoints:
        if not str(ep).strip().lower().startswith("https://"):
            raise RuntimeError(
                f"REFUSED_TLS_REQUIRED: sealed RunObject forbids plaintext etcd endpoint {ep!r}"
            )


def enforce_canon_tls_urls(urls: Sequence[str], *, run_object: Mapping[str, Any] | None = None) -> None:
    if not is_sealed_tls_required(run_object):
        return
    for u in urls:
        if not str(u).strip().lower().startswith("https://"):
            raise RuntimeError(
                f"REFUSED_TLS_REQUIRED: sealed RunObject forbids plaintext canon URL {u!r}"
            )


def grpc_tls_enabled(override: bool | None = None, *, run_object: Mapping[str, Any] | None = None) -> bool:
    sealed_req = is_sealed_tls_required(run_object)
    if sealed_req:
        if override is False:
            raise RuntimeError(
                "REFUSED_TLS_REQUIRED: sealed RunObject requires TLS; plaintext override forbidden"
            )
        raw_env = os.environ.get(ENV_GRPC_TLS)
        if raw_env is not None and raw_env.strip() != "" and _falsy(raw_env):
            raise RuntimeError(
                f"REFUSED_TLS_REQUIRED: sealed RunObject requires TLS; {ENV_GRPC_TLS}={raw_env!r} forbidden"
            )
        return True
    if override is not None:
        return bool(override)
    return _truthy(os.environ.get(ENV_GRPC_TLS, "0"))


def _run_org_value(run_genesis_id: bytes) -> str:
    if not isinstance(run_genesis_id, (bytes, bytearray)) or len(run_genesis_id) not in (16, 32):
        raise ValueError("run_genesis_id must be 16 or 32 bytes")
    return f"mesh-run:{bytes(run_genesis_id).hex()}"


def _chmod_0600(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def cert_der_sha256(cert_pem: bytes) -> bytes:
    cert = x509.load_pem_x509_certificate(cert_pem)
    return hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).digest()


def generate_run_ca(
    out_dir: Path | str,
    *,
    run_genesis_id: bytes,
    validity_days: int = 365,
) -> dict[str, str]:
    """Generate a run-bound ECDSA P-256 CA certificate and private key."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_org = _run_org_value(run_genesis_id)
    now = datetime.datetime.now(datetime.timezone.utc)
    key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, run_org),
        x509.NameAttribute(NameOID.COMMON_NAME, f"mesh-run-ca:{bytes(run_genesis_id).hex()[:16]}"),
    ])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=int(validity_days)))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    ca_cert_path = out / "tls_ca.crt"
    ca_key_path = out / "tls_ca.key"
    ca_pem = cert.public_bytes(serialization.Encoding.PEM)
    ca_key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    ca_cert_path.write_bytes(ca_pem)
    ca_key_path.write_bytes(ca_key_pem)
    _chmod_0600(ca_key_path)
    ca_sha256 = hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()
    return {
        "ca_cert_path": str(ca_cert_path),
        "ca_key_path": str(ca_key_path),
        "ca_sha256_hex": ca_sha256,
        "run_genesis_id_hex": bytes(run_genesis_id).hex(),
    }


def _normalize_run_genesis_bytes(val: bytes | str | None) -> bytes | None:
    if val is None:
        return None
    if isinstance(val, (bytes, bytearray)):
        return bytes(val) if val else None
    text = str(val).strip()
    if not text:
        return None
    return bytes.fromhex(text)


def _node_uri_value(node_peer_id: str | bytes) -> str:
    hex_id = bytes(node_peer_id).hex() if isinstance(node_peer_id, (bytes, bytearray)) else str(node_peer_id).strip().lower()
    if not hex_id:
        raise ValueError("node_peer_id must be non-empty")
    return f"urn:parallax:node:{hex_id}"


def issue_run_cert(
    out_dir: Path | str,
    *,
    name: str,
    role: str,
    run_genesis_id: bytes,
    ca_cert_path: Path | str,
    ca_key_path: Path | str,
    san_ips: Sequence[str] = (),
    san_dns: Sequence[str] = (),
    node_peer_id: str | bytes | None = None,
    is_server: bool = True,
    is_client: bool = True,
    validity_days: int = 365,
) -> dict[str, str]:
    """Issue a run-bound leaf certificate signed by the Run CA."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_org = _run_org_value(run_genesis_id)
    ca_cert_bytes = Path(ca_cert_path).read_bytes()
    ca_cert = x509.load_pem_x509_certificate(ca_cert_bytes)
    ca_key = serialization.load_pem_private_key(Path(ca_key_path).read_bytes(), password=None)

    now = datetime.datetime.now(datetime.timezone.utc)
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, run_org),
        x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, str(role)),
        x509.NameAttribute(NameOID.COMMON_NAME, str(name)),
    ])
    san_entries: list[x509.GeneralName] = []
    seen_ips: set[str] = set()
    for raw_ip in san_ips:
        text = str(raw_ip or "").strip().strip("[]")
        if not text:
            continue
        parsed = ipaddress.ip_address(text)
        norm = str(parsed)
        if norm not in seen_ips:
            seen_ips.add(norm)
            san_entries.append(x509.IPAddress(parsed))
    seen_dns: set[str] = set()
    for raw_dns in san_dns:
        d = str(raw_dns or "").strip().lower()
        if d and d not in seen_dns:
            seen_dns.add(d)
            san_entries.append(x509.DNSName(d))
    if "127.0.0.1" in seen_ips and "localhost" not in seen_dns:
        san_entries.append(x509.DNSName("localhost"))
    if node_peer_id is not None:
        san_entries.append(x509.UniformResourceIdentifier(_node_uri_value(node_peer_id)))

    eku_list: list[x509.ObjectIdentifier] = []
    if is_server:
        eku_list.append(ExtendedKeyUsageOID.SERVER_AUTH)
    if is_client:
        eku_list.append(ExtendedKeyUsageOID.CLIENT_AUTH)
    if not eku_list:
        raise ValueError("certificate must enable is_server and/or is_client")

    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=int(validity_days)))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=True,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage(eku_list), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_cert.public_key()),
            critical=False,
        )
    )
    if san_entries:
        builder = builder.add_extension(x509.SubjectAlternativeName(san_entries), critical=False)

    cert = builder.sign(ca_key, hashes.SHA256())
    safe_name = str(name).replace("/", "_")
    cert_path = out / f"{safe_name}.crt"
    key_path = out / f"{safe_name}.key"
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    cert_path.write_bytes(cert_pem)
    key_path.write_bytes(key_pem)
    _chmod_0600(key_path)
    return {
        "cert_path": str(cert_path),
        "key_path": str(key_path),
        "cert_sha256_hex": hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest(),
        "ca_sha256_hex": hashlib.sha256(ca_cert.public_bytes(serialization.Encoding.DER)).hexdigest(),
        "name": str(name),
        "role": str(role),
    }


def verify_cert_run_binding(
    cert_pem: bytes,
    *,
    expected_run_genesis_id: bytes,
    ca_cert_pem: bytes,
    expected_node_peer_id: str | bytes | None = None,
) -> dict[str, str]:
    """Fail-closed check that ``cert_pem`` is signed by ``ca_cert_pem``, valid in time,
    bound to the run, and (when specified) bound to ``expected_node_peer_id`` (F14)."""
    cert = x509.load_pem_x509_certificate(cert_pem)
    ca_cert = x509.load_pem_x509_certificate(ca_cert_pem)
    now = datetime.datetime.now(datetime.timezone.utc)
    nvb = cert.not_valid_before_utc
    nva = cert.not_valid_after_utc
    if now < nvb or now > nva:
        raise ValueError("certificate is outside validity window")
    if cert.issuer != ca_cert.subject:
        raise ValueError("certificate issuer does not match run CA subject")
    try:
        cert.verify_directly_issued_by(ca_cert)
    except Exception as exc:
        raise ValueError(f"certificate signature verification failed: {exc}") from None

    expected_org = _run_org_value(expected_run_genesis_id)
    orgs = [attr.value for attr in cert.subject.get_attributes_for_oid(NameOID.ORGANIZATION_NAME)]
    if orgs != [expected_org]:
        raise ValueError(f"certificate run binding mismatch: got {orgs!r}, expected {[expected_org]!r}")
    node_peer_hex = ""
    try:
        san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        uris = san_ext.value.get_values_for_type(x509.UniformResourceIdentifier)
        prefix = "urn:parallax:node:"
        node_uris = [u[len(prefix):] for u in uris if u.startswith(prefix)]
        if node_uris:
            node_peer_hex = node_uris[0]
    except x509.ExtensionNotFound:
        pass
    if expected_node_peer_id is not None:
        want_hex = (
            bytes(expected_node_peer_id).hex()
            if isinstance(expected_node_peer_id, (bytes, bytearray))
            else str(expected_node_peer_id).strip().lower()
        )
        if node_peer_hex != want_hex:
            raise ValueError(
                f"certificate node identity mismatch: got {node_peer_hex!r}, expected {want_hex!r}"
            )
    cns = [attr.value for attr in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)]
    ous = [attr.value for attr in cert.subject.get_attributes_for_oid(NameOID.ORGANIZATIONAL_UNIT_NAME)]
    return {
        "cn": str(cns[0]) if cns else "",
        "ou": str(ous[0]) if ous else "",
        "org": expected_org,
        "node_peer_id": node_peer_hex,
    }


def _split_host_port(target: str) -> tuple[str, int]:
    text = str(target or "").strip()
    if text.startswith("ipv4:"):
        text = text[5:]
    elif text.startswith("ipv6:"):
        text = text[5:]
    if text.startswith("["):
        host, rest = text[1:].split("]", 1)
        return host, int(rest.lstrip(":"))
    host, port_s = text.rsplit(":", 1)
    return host, int(port_s)


def verify_peer_cert_run_binding(
    target: str,
    *,
    ca_pem: bytes,
    expected_run_genesis_id: bytes,
    cert_path: str | None = None,
    key_path: str | None = None,
    server_name: str | None = None,
    timeout_s: float = 3.0,
) -> dict[str, str]:
    """Perform a TLS handshake to ``target`` and enforce ``verify_cert_run_binding`` on its leaf cert (F14)."""
    import socket as _socket

    host, port = _split_host_port(target)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.load_verify_locations(cadata=ca_pem.decode("utf-8"))
    if cert_path and key_path:
        ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    sni = server_name or host
    with _socket.create_connection((host, port), timeout=timeout_s) as raw_sock:
        with ctx.wrap_socket(raw_sock, server_hostname=sni) as tls_sock:
            der = tls_sock.getpeercert(binary_form=True)
            if not der:
                raise ValueError("peer presented no TLS certificate")
            cert_pem = ssl.DER_cert_to_PEM_cert(der).encode("ascii")
            return verify_cert_run_binding(
                cert_pem,
                expected_run_genesis_id=expected_run_genesis_id,
                ca_cert_pem=ca_pem,
            )


def make_tls_run_binding_interceptor(
    expected_run_genesis_id: bytes,
    ca_cert_pem: bytes,
    *,
    require_client_cert: bool = True,
):
    """gRPC ServerInterceptor enforcing ``verify_cert_run_binding`` on every mTLS client cert (F14)."""
    import grpc

    def _check_peer(context) -> None:
        auth_ctx = context.auth_context() or {}
        certs = auth_ctx.get("x509_pem_cert")
        if not certs:
            if require_client_cert:
                context.abort(grpc.StatusCode.PERMISSION_DENIED, "TLS client certificate required for run binding")
            return
        try:
            verify_cert_run_binding(
                bytes(certs[0]),
                expected_run_genesis_id=expected_run_genesis_id,
                ca_cert_pem=ca_cert_pem,
            )
        except ValueError as exc:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, f"TLS certificate run binding refused: {exc}")

    class _RunBindingInterceptor(grpc.ServerInterceptor):
        def intercept_service(self, continuation, handler_call_details):
            handler = continuation(handler_call_details)
            if handler is None:
                return None

            if handler.unary_unary is not None:
                inner = handler.unary_unary
                def _uu(req, ctx):
                    _check_peer(ctx)
                    return inner(req, ctx)
                return grpc.unary_unary_rpc_method_handler(
                    _uu,
                    request_deserializer=handler.request_deserializer,
                    response_serializer=handler.response_serializer,
                )
            if handler.unary_stream is not None:
                inner = handler.unary_stream
                def _us(req, ctx):
                    _check_peer(ctx)
                    return inner(req, ctx)
                return grpc.unary_stream_rpc_method_handler(
                    _us,
                    request_deserializer=handler.request_deserializer,
                    response_serializer=handler.response_serializer,
                )
            if handler.stream_unary is not None:
                inner = handler.stream_unary
                def _su(req_iter, ctx):
                    _check_peer(ctx)
                    return inner(req_iter, ctx)
                return grpc.stream_unary_rpc_method_handler(
                    _su,
                    request_deserializer=handler.request_deserializer,
                    response_serializer=handler.response_serializer,
                )
            if handler.stream_stream is not None:
                inner = handler.stream_stream
                def _ss(req_iter, ctx):
                    _check_peer(ctx)
                    return inner(req_iter, ctx)
                return grpc.stream_stream_rpc_method_handler(
                    _ss,
                    request_deserializer=handler.request_deserializer,
                    response_serializer=handler.response_serializer,
                )
            return handler

    return _RunBindingInterceptor()


def _parse_dial_map(raw: str | None = None) -> dict[str, str]:
    text = os.environ.get(ENV_DIAL_MAP, "") if raw is None else raw
    out: dict[str, str] = {}
    for entry in text.split(","):
        item = entry.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip()
        if k and v:
            out[k] = v
    return out


def _extract_host(endpoint: str) -> str:
    ep = endpoint.strip()
    if ep.startswith("["):
        end = ep.find("]")
        if end != -1:
            return ep[1:end]
    if ":" in ep:
        return ep.rsplit(":", 1)[0]
    return ep


def resolve_dial_target(endpoint: str) -> tuple[str, str | None]:
    """Resolve ``endpoint`` via ``MESH_BACKBONE_DIAL_MAP``, returning ``(wire_target, logical_host_override)``."""
    dmap = _parse_dial_map()
    mapped = dmap.get(endpoint)
    if not mapped:
        return endpoint, None
    logical_host = _extract_host(endpoint)
    wire_host = _extract_host(mapped)
    override = logical_host if logical_host and logical_host != wire_host else None
    return mapped, override


def _merge_options(options: Sequence[tuple[str, Any]] | None, extra: Sequence[tuple[str, Any]]) -> list[tuple[str, Any]]:
    merged = list(options or ())
    present = {k for k, _ in merged}
    for k, v in extra:
        if k not in present:
            merged.append((k, v))
            present.add(k)
    return merged


def make_grpc_channel(
    target: str,
    *,
    options: Sequence[tuple[str, Any]] | None = None,
    tls_override: bool | None = None,
    ca_path: str | None = None,
    cert_path: str | None = None,
    key_path: str | None = None,
    server_name_override: str | None = None,
    apply_dial_map: bool | None = None,
    expected_run_genesis_id: bytes | str | None = None,
    verify_run_binding: bool = True,
):
    """Create a gRPC channel, using TLS/mTLS when ``MESH_GRPC_TLS=1`` (or ``tls_override=True``).

    When ``expected_run_genesis_id`` (or ``MESH_GRPC_TLS_RUN_GENESIS_ID``) is provided
    and ``verify_run_binding`` is True, verifies the remote server's TLS certificate
    run binding on connect before returning the channel (F14).
    """
    import grpc

    tls_on = grpc_tls_enabled(tls_override)
    use_dial_map = tls_on if apply_dial_map is None else bool(apply_dial_map)
    if use_dial_map:
        wire_target, mapped_sni = resolve_dial_target(target)
    else:
        wire_target, mapped_sni = target, None

    if not tls_on:
        return grpc.insecure_channel(wire_target, options=list(options) if options else None)

    eff_ca = ca_path if ca_path is not None else os.environ.get(ENV_GRPC_TLS_CA, "").strip()
    if not eff_ca or not Path(eff_ca).is_file():
        raise RuntimeError(
            f"REFUSED_TLS_CONFIG: {ENV_GRPC_TLS}=1 requires readable CA file via {ENV_GRPC_TLS_CA} (got {eff_ca!r})"
        )
    ca_pem = Path(eff_ca).read_bytes()
    verify_ca_pin(ca_pem)

    eff_cert = cert_path if cert_path is not None else os.environ.get(ENV_GRPC_TLS_CERT, "").strip()
    eff_key = key_path if key_path is not None else os.environ.get(ENV_GRPC_TLS_KEY, "").strip()
    cert_pem: bytes | None = None
    key_pem: bytes | None = None
    if eff_cert or eff_key:
        if not eff_cert or not eff_key or not Path(eff_cert).is_file() or not Path(eff_key).is_file():
            raise RuntimeError(
                f"REFUSED_TLS_CONFIG: partial mTLS client credentials ({eff_cert!r}, {eff_key!r})"
            )
        cert_pem = Path(eff_cert).read_bytes()
        key_pem = Path(eff_key).read_bytes()

    eff_sni = (
        server_name_override
        or mapped_sni
        or os.environ.get(ENV_GRPC_TLS_SERVER_NAME, "").strip()
        or None
    )
    eff_run_id = _normalize_run_genesis_bytes(
        expected_run_genesis_id
        if expected_run_genesis_id is not None
        else (os.environ.get(ENV_GRPC_TLS_RUN_GENESIS_ID) or get_sealed_run_genesis_id())
    )
    if verify_run_binding and eff_run_id is not None:
        try:
            verify_peer_cert_run_binding(
                wire_target,
                ca_pem=ca_pem,
                expected_run_genesis_id=eff_run_id,
                cert_path=eff_cert or None,
                key_path=eff_key or None,
                server_name=eff_sni,
            )
        except (ValueError, ssl.SSLCertVerificationError) as exc:
            raise RuntimeError(f"REFUSED_TLS_RUN_BINDING: {exc}") from None
        except OSError as exc:
            # Unreachable/restarting/closing peer (ConnectionRefusedError, TimeoutError,
            # SSLEOFError, SSLZeroReturnError, or non-cert handshake failure): keep
            # channel creation lazy so retry and relay-rotation loops receive ordinary
            # retryable grpc.RpcError instead of a fatal RuntimeError.
            # Note: after a deferred probe the run binding is not checked again for this
            # channel (the pinned run CA is still verified by gRPC on every handshake).
            logger.debug("TLS run-binding check deferred for unreachable peer %s: %s", wire_target, exc)

    creds = grpc.ssl_channel_credentials(
        root_certificates=ca_pem,
        private_key=key_pem,
        certificate_chain=cert_pem,
    )
    extra_opts: list[tuple[str, Any]] = []
    if eff_sni:
        extra_opts.append(("grpc.ssl_target_name_override", eff_sni))
    merged = _merge_options(options, extra_opts)
    return grpc.secure_channel(wire_target, creds, options=merged if merged else None)


def make_grpc_aio_channel(
    target: str,
    *,
    options: Sequence[tuple[str, Any]] | None = None,
    interceptors=None,
    tls_override: bool | None = None,
    ca_path: str | None = None,
    cert_path: str | None = None,
    key_path: str | None = None,
    server_name_override: str | None = None,
    apply_dial_map: bool | None = None,
    expected_run_genesis_id: bytes | str | None = None,
    verify_run_binding: bool = True,
):
    """Async gRPC channel counterpart to ``make_grpc_channel`` (F14)."""
    import grpc

    tls_on = grpc_tls_enabled(tls_override)
    use_dial_map = tls_on if apply_dial_map is None else bool(apply_dial_map)
    wire_target, mapped_sni = resolve_dial_target(target) if use_dial_map else (target, None)
    if not tls_on:
        return grpc.aio.insecure_channel(
            wire_target,
            options=list(options) if options else None,
            interceptors=interceptors,
        )
    eff_ca = ca_path if ca_path is not None else os.environ.get(ENV_GRPC_TLS_CA, "").strip()
    if not eff_ca or not Path(eff_ca).is_file():
        raise RuntimeError(f"REFUSED_TLS_CONFIG: {ENV_GRPC_TLS}=1 requires {ENV_GRPC_TLS_CA}")
    ca_pem = Path(eff_ca).read_bytes()
    verify_ca_pin(ca_pem)
    eff_cert = cert_path if cert_path is not None else os.environ.get(ENV_GRPC_TLS_CERT, "").strip()
    eff_key = key_path if key_path is not None else os.environ.get(ENV_GRPC_TLS_KEY, "").strip()
    cert_pem: bytes | None = None
    key_pem: bytes | None = None
    if eff_cert or eff_key:
        if not eff_cert or not eff_key or not Path(eff_cert).is_file() or not Path(eff_key).is_file():
            raise RuntimeError(
                f"REFUSED_TLS_CONFIG: partial mTLS client credentials ({eff_cert!r}, {eff_key!r})"
            )
        cert_pem = Path(eff_cert).read_bytes()
        key_pem = Path(eff_key).read_bytes()
    eff_sni = server_name_override or mapped_sni or os.environ.get(ENV_GRPC_TLS_SERVER_NAME, "").strip() or None
    eff_run_id = _normalize_run_genesis_bytes(
        expected_run_genesis_id
        if expected_run_genesis_id is not None
        else (os.environ.get(ENV_GRPC_TLS_RUN_GENESIS_ID) or get_sealed_run_genesis_id())
    )
    if verify_run_binding and eff_run_id is not None:
        try:
            verify_peer_cert_run_binding(
                wire_target,
                ca_pem=ca_pem,
                expected_run_genesis_id=eff_run_id,
                cert_path=eff_cert or None,
                key_path=eff_key or None,
                server_name=eff_sni,
            )
        except (ValueError, ssl.SSLCertVerificationError) as exc:
            raise RuntimeError(f"REFUSED_TLS_RUN_BINDING: {exc}") from None
        except OSError as exc:
            # Note: after a deferred probe the run binding is not checked again for this
            # channel (the pinned run CA is still verified by gRPC on every handshake).
            logger.debug("TLS run-binding check deferred for unreachable peer %s: %s", wire_target, exc)
    creds = grpc.ssl_channel_credentials(
        root_certificates=ca_pem,
        private_key=key_pem,
        certificate_chain=cert_pem,
    )
    extra_opts = [("grpc.ssl_target_name_override", eff_sni)] if eff_sni else []
    merged = _merge_options(options, extra_opts)
    return grpc.aio.secure_channel(
        wire_target,
        creds,
        options=merged if merged else None,
        interceptors=interceptors,
    )


def add_grpc_server_port(
    server,
    bind_addr: str,
    *,
    tls_override: bool | None = None,
    cert_path: str | None = None,
    key_path: str | None = None,
    ca_path: str | None = None,
    require_client_auth: bool | None = None,
) -> int:
    """Bind a gRPC server port with TLS/mTLS when ``MESH_GRPC_TLS=1`` (or ``tls_override=True``)."""
    import grpc

    if not grpc_tls_enabled(tls_override):
        return int(server.add_insecure_port(bind_addr))

    eff_cert = cert_path if cert_path is not None else os.environ.get(ENV_GRPC_TLS_CERT, "").strip()
    eff_key = key_path if key_path is not None else os.environ.get(ENV_GRPC_TLS_KEY, "").strip()
    if not eff_cert or not eff_key or not Path(eff_cert).is_file() or not Path(eff_key).is_file():
        raise RuntimeError(
            f"REFUSED_TLS_CONFIG: {ENV_GRPC_TLS}=1 requires readable server cert/key "
            f"via {ENV_GRPC_TLS_CERT}/{ENV_GRPC_TLS_KEY}"
        )
    cert_pem = Path(eff_cert).read_bytes()
    key_pem = Path(eff_key).read_bytes()

    eff_req_cli = (
        bool(require_client_auth)
        if require_client_auth is not None
        else _truthy(os.environ.get(ENV_GRPC_TLS_REQUIRE_CLIENT_AUTH, "0"))
    )
    eff_ca = ca_path if ca_path is not None else os.environ.get(ENV_GRPC_TLS_CA, "").strip()
    ca_pem: bytes | None = None
    if eff_ca:
        if not Path(eff_ca).is_file():
            raise RuntimeError(f"REFUSED_TLS_CONFIG: unreadable CA file {eff_ca!r}")
        ca_pem = Path(eff_ca).read_bytes()
        verify_ca_pin(ca_pem)
    elif eff_req_cli:
        raise RuntimeError(
            f"REFUSED_TLS_CONFIG: {ENV_GRPC_TLS_REQUIRE_CLIENT_AUTH}=1 requires {ENV_GRPC_TLS_CA}"
        )

    creds = grpc.ssl_server_credentials(
        [(key_pem, cert_pem)],
        root_certificates=ca_pem,
        require_client_auth=eff_req_cli,
    )
    return int(server.add_secure_port(bind_addr, creds))


def make_etcd_ssl_context(
    *,
    ca_path: str | None = None,
    cert_path: str | None = None,
    key_path: str | None = None,
) -> ssl.SSLContext | None:
    """Build an mTLS-capable ``ssl.SSLContext`` for etcd HTTPS endpoints, or ``None`` when unconfigured."""
    eff_ca = ca_path if ca_path is not None else os.environ.get(ENV_ETCD_TLS_CA, "").strip()
    eff_cert = cert_path if cert_path is not None else os.environ.get(ENV_ETCD_TLS_CERT, "").strip()
    eff_key = key_path if key_path is not None else os.environ.get(ENV_ETCD_TLS_KEY, "").strip()
    if not eff_ca and not eff_cert and not eff_key:
        if is_sealed_tls_required():
            raise RuntimeError(
                f"REFUSED_TLS_CONFIG: sealed RunObject requires etcd TLS via {ENV_ETCD_TLS_CA}"
            )
        return None
    if not eff_ca or not Path(eff_ca).is_file():
        raise RuntimeError(f"REFUSED_ETCD_TLS: unreadable {ENV_ETCD_TLS_CA}={eff_ca!r}")
    verify_ca_pin(Path(eff_ca).read_bytes())
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=eff_ca)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    if eff_cert or eff_key:
        if not eff_cert or not eff_key or not Path(eff_cert).is_file() or not Path(eff_key).is_file():
            raise RuntimeError(
                f"REFUSED_ETCD_TLS: partial client credentials ({eff_cert!r}, {eff_key!r})"
            )
        ctx.load_cert_chain(certfile=eff_cert, keyfile=eff_key)
    return ctx
