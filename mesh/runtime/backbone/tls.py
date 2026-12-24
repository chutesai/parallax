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
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

from mesh.runtime.backbone import pq_kex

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
_SEALED_CONTROL_PORT_OFFSET: int = 0

# Sealed ``transport_security.mtls_control``: what it covers is written in TRUST_PQ.md
# ("mtls_control: what it covers"). Certificate roles (the OU of a run CA leaf) of trusted
# nodes that may call the trusted-only relay methods below.
# ("control" is the role of a trusted host's leaf in the offline ceremony's per-host bundles.)
MTLS_CONTROL_GRPC_ROLES = frozenset({"relay", "trunk_home", "control_client", "control"})
# Relay methods whose handler always demands a home's or a relay's signed statement: no
# learner calls them. Under sealed mtls_control with a sealed control_port_offset they also
# need a run CA client certificate of one of the roles above (checked before the statement).
MTLS_CONTROL_GRPC_METHODS = frozenset(
    "/mesh.backbone.Backbone/" + name
    for name in (
        "TrunkPublishVersion", "TrunkPutAbsolute", "TrunkPutCheckpoint", "TrunkRetainUntil",
        "TrunkLease", "TrunkLeaseRelease", "TrunkPullEnvelopes", "TrunkVersionState",
        "TrunkCheckpointState", "TrunkHomeFetchBlob", "ExchangePartial", "RelayDeliver",
    )
)
# The property under which gRPC core reports the negotiated TLS key exchange group of a
# connection in a call's auth context (measured on gRPCio 1.86.1; absent on 1.80.0).
GRPC_KEX_GROUP_PROPERTY = "ssl_negotiated_key_exchange_group"
# Certificate roles of the admission links (validator_admission_service.py).
ROLE_ADMISSION_SIGNER = "admission_signer"
ROLE_ADMISSION_COORDINATOR = "admission_coordinator"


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


def is_mtls_control_enforced(run_object: Mapping[str, Any] | None = None) -> bool:
    """True when the run seals TLS and does not seal ``mtls_control=False``."""
    return bool(is_sealed_tls_required(run_object) and is_sealed_mtls_control(run_object))


def _control_port_offset_of(ts: Mapping[str, Any] | None) -> int:
    if ts is None or not bool(ts.get("tls_required", False)) or not bool(ts.get("mtls_control", True)):
        return 0
    raw = ts.get("control_port_offset")
    return int(raw) if type(raw) is int and 0 < raw < 65536 else 0


def sealed_control_port_offset(run_object: Mapping[str, Any] | None = None) -> int:
    """The sealed distance from a gRPC server's public port to its control port (0: none).

    gRPC cannot ask for a client certificate without requiring one, so a port learners use
    never sees a certificate. With this key sealed every TLS gRPC server of the run opens a
    second port that REQUIRES a run CA client certificate, and every dialer that holds a
    certificate dials that port."""
    ts = transport_security_from_run_object(run_object)
    if ts is not None:
        return _control_port_offset_of(ts)
    with _SEALED_TLS_LOCK:
        return _SEALED_CONTROL_PORT_OFFSET


def control_port_target(target: str, offset: int | None = None) -> str:
    """``host:port`` of the control port that belongs to the public ``target``."""
    off = sealed_control_port_offset() if offset is None else int(offset)
    if off <= 0:
        return target
    text = str(target)
    prefix = ""
    for scheme in ("ipv4:", "ipv6:"):
        if text.startswith(scheme):
            prefix, text = scheme, text[len(scheme):]
    head, sep, port_s = text.rpartition(":")
    if not sep or not port_s.isdigit() or int(port_s) == 0:
        return target
    port = int(port_s) + off
    if port > 65535:
        raise RuntimeError(f"REFUSED_MTLS_CONTROL: control port of {target!r} is out of range (offset {off})")
    return f"{prefix}{head}:{port}"


def cert_role(cert_pem: bytes) -> str:
    """The role (OU) a run CA leaf was issued for ('' when it has none)."""
    cert = x509.load_pem_x509_certificate(bytes(cert_pem))
    ous = [attr.value for attr in cert.subject.get_attributes_for_oid(NameOID.ORGANIZATIONAL_UNIT_NAME)]
    return str(ous[0]) if len(ous) == 1 else ""


def check_control_peer_cert(
    cert_pem: bytes | None,
    *,
    allowed_roles: Sequence[str],
    ca_cert_pem: bytes,
    expected_run_genesis_id: bytes | None,
    what: str,
) -> dict[str, str]:
    """Fail closed unless ``cert_pem`` is a run CA leaf of this run with an allowed role."""
    if not cert_pem:
        raise PermissionError(
            f"REFUSED_MTLS_CONTROL: {what}: sealed mtls_control requires a run CA client certificate "
            f"(role in {sorted(allowed_roles)}); the caller presented none"
        )
    cert = x509.load_pem_x509_certificate(bytes(cert_pem))
    ca_cert = x509.load_pem_x509_certificate(bytes(ca_cert_pem))
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        if cert.issuer != ca_cert.subject:
            raise ValueError("issuer is not the run CA")
        cert.verify_directly_issued_by(ca_cert)
        not_before, not_after = _validity_window_utc(cert)   # cryptography 41 (the GB10 machines) has no *_utc attributes
        if now < not_before or now > not_after:
            raise ValueError("outside validity window")
        if expected_run_genesis_id is not None:
            orgs = [a.value for a in cert.subject.get_attributes_for_oid(NameOID.ORGANIZATION_NAME)]
            if orgs != [_run_org_value(expected_run_genesis_id)]:
                raise ValueError("certificate is bound to another run")
    except Exception as exc:
        raise PermissionError(f"REFUSED_MTLS_CONTROL: {what}: client certificate refused: {exc}") from None
    role = cert_role(cert_pem)
    if role not in set(allowed_roles):
        raise PermissionError(
            f"REFUSED_MTLS_CONTROL: {what}: client certificate role {role!r} is not one of {sorted(allowed_roles)}"
        )
    cns = [a.value for a in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)]
    return {"role": role, "cn": str(cns[0]) if cns else ""}


def enforce_admission_tls_urls(
    urls: Sequence[str], *, what: str = "admission", run_object: Mapping[str, Any] | None = None
) -> None:
    """Sealed ``tls_required``: an admission coordinator or validator signer URL must be https."""
    if not is_sealed_tls_required(run_object):
        return
    for u in urls:
        if not str(u).strip().lower().startswith("https://"):
            raise RuntimeError(
                f"REFUSED_TLS_REQUIRED: sealed RunObject forbids plaintext {what} URL {u!r}"
            )


def enforce_control_store_client_auth(argv: Sequence[str], *, run_object: Mapping[str, Any] | None = None) -> None:
    """Sealed ``mtls_control``: a control store voter must start with client certificate
    authentication on its client port and on its peer port."""
    if not is_mtls_control_enforced(run_object):
        return
    flags: dict[str, str] = {}
    args = [str(a) for a in argv]
    for i, a in enumerate(args):
        if not a.startswith("--"):
            continue
        name, eq, val = a.partition("=")
        if not eq:
            nxt = args[i + 1] if i + 1 < len(args) else ""
            val = "true" if (not nxt or nxt.startswith("--")) else nxt
        flags[name] = val
    missing = [
        f for f in ("--client-cert-auth", "--peer-client-cert-auth")
        if flags.get(f, "").strip().lower() not in ("true", "1")
    ] + [f for f in ("--trusted-ca-file", "--peer-trusted-ca-file", "--cert-file", "--peer-cert-file") if not flags.get(f)]
    if missing:
        raise RuntimeError(
            "REFUSED_MTLS_CONTROL: sealed mtls_control requires the control store to verify client "
            f"certificates on both ports; missing or off: {missing}"
        )
    for f in ("--listen-client-urls", "--listen-peer-urls", "--advertise-client-urls", "--initial-advertise-peer-urls"):
        for u in (flags.get(f) or "").split(","):
            if u.strip() and not u.strip().lower().startswith("https://"):
                raise RuntimeError(f"REFUSED_TLS_REQUIRED: sealed RunObject forbids plaintext control store URL {f}={u!r}")


def require_client_auth_on_server(*, trusted_peers_only: bool, run_object: Mapping[str, Any] | None = None) -> bool:
    """Whether a gRPC server port asks its clients for a certificate of the run's CA.

    A port that only trusted nodes dial (the relay validator service) in a process whose sealed run
    object requires TLS: the sealed ``transport_security.mtls_control`` decides, and the variable
    MESH_GRPC_TLS_REQUIRE_CLIENT_AUTH can only add the requirement, never remove it (design ruling; the
    sealed key was read by nothing and the variable alone decided). A port learners dial is not what
    ``mtls_control`` seals (a learner holds no certificate of the run's CA; it signs with its node key):
    there, and in a process without sealed TLS, the variable decides as before."""
    from_env = _truthy(os.environ.get(ENV_GRPC_TLS_REQUIRE_CLIENT_AUTH, "0"))
    if trusted_peers_only and is_sealed_tls_required(run_object):
        return bool(is_sealed_mtls_control(run_object)) or from_env
    return from_env


def _run_genesis_id_for_channels():
    """Which run's certificates an outgoing channel accepts when its caller names none: the run genesis
    id of the sealed run object when this process holds one; the process environment only when it holds
    none (as before the sealed value existed). An environment variable never replaces a sealed value."""
    sealed = get_sealed_run_genesis_id()
    return sealed if sealed is not None else os.environ.get(ENV_GRPC_TLS_RUN_GENESIS_ID)


def set_sealed_transport_security(run_object: Mapping[str, Any] | None) -> bool:
    """Install process-wide sealed TLS enforcement from a validated RunObject.

    When ``run_object['transport_security']['tls_required']`` is True, TLS is
    mandatory across gRPC, etcd, and canon endpoints with NO silent plaintext
    fallback. When absent/False, 589306942 defaults remain unchanged.
    """
    global _SEALED_TLS_REQUIRED, _SEALED_RUN_CA_SHA256, _SEALED_MTLS_CONTROL, _SEALED_RUN_GENESIS_ID
    global _SEALED_CONTROL_PORT_OFFSET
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
        _SEALED_CONTROL_PORT_OFFSET = _control_port_offset_of(ts)
    pq_kex.set_sealed_mode(run_object)
    return req


def adopt_sealed_pq_kex(run_object: Mapping[str, Any] | None) -> str:
    """Put this process under the ``transport_security.pq_kex`` of ``run_object`` and nothing else.

    For processes that hold the run object but do not install the whole sealed transport
    policy (launcher sub-commands, operator probes, a join client after its first contact):
    their TLS clients then refuse a classical-only peer like every other process of the run.
    The mode only goes up; a run object without the key (or with ``off``) changes nothing.
    """
    return pq_kex.adopt_sealed_mode(run_object)


def adopt_sealed_pq_kex_from_work_dir(work_dir: str | os.PathLike[str] | None) -> str:
    """``adopt_sealed_pq_kex`` for the finalized run object of a kit work directory, if there is one.

    Before ``finalize`` there is no run object and so no sealed mode: nothing changes. The
    document is decoded without verifying its signature: it is the operator's own work
    directory, and the commands that act on the run object verify it themselves; a reader
    that only learns the mode from it can at worst refuse a link it would have made.
    """
    if not work_dir:
        return pq_kex.sealed_mode()
    from mesh.wire import cbor as _cbor
    from mesh.wire import envelope as _env

    work = Path(work_dir)
    for cand in (work / "run" / "run-object.cbor", work / "trust" / "run-object.cbor", work / "run-object.cbor"):
        if not cand.is_file():
            continue
        try:
            body = _env.open_envelope(cand.read_bytes())["body"]
            doc = _cbor.decode(body) if isinstance(body, (bytes, bytearray)) else body
        except Exception:
            # as the launcher's own reader of this file: a file that is not a run object is not
            # one (the commands that need the run object refuse it themselves)
            continue
        if isinstance(doc, Mapping):
            return adopt_sealed_pq_kex(doc)
    return pq_kex.sealed_mode()


def reset_sealed_transport_security() -> None:
    """Reset process-wide sealed TLS policy (for test teardown only)."""
    global _SEALED_TLS_REQUIRED, _SEALED_RUN_CA_SHA256, _SEALED_MTLS_CONTROL, _SEALED_RUN_GENESIS_ID
    global _SEALED_CONTROL_PORT_OFFSET
    with _SEALED_TLS_LOCK:
        _SEALED_CONTROL_PORT_OFFSET = 0
        _SEALED_TLS_REQUIRED = False
        _SEALED_RUN_CA_SHA256 = None
        _SEALED_MTLS_CONTROL = True
        _SEALED_RUN_GENESIS_ID = None
    pq_kex.reset_sealed_mode()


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
    validity_seconds: int | None = None,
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
        .not_valid_after(
            now + datetime.timedelta(seconds=int(validity_seconds))
            if validity_seconds is not None
            else now + datetime.timedelta(days=int(validity_days))
        )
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


def _validity_window_utc(cert: Any) -> tuple[datetime.datetime, datetime.datetime]:
    """The certificate's validity window as timezone-aware UTC datetimes. The certificate library gives them
    directly from version 42 on; an older one (41 on the GB10 machines) has only ``not_valid_before`` and
    ``not_valid_after``, naive datetimes that are UTC by its definition."""
    try:
        return cert.not_valid_before_utc, cert.not_valid_after_utc
    except AttributeError:
        utc = datetime.timezone.utc
        return cert.not_valid_before.replace(tzinfo=utc), cert.not_valid_after.replace(tzinfo=utc)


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
    nvb, nva = _validity_window_utc(cert)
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
    pq_kex.apply_to_context(ctx, what=f"run-binding probe of {target}")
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

    def _check_peer(context, method: str = "") -> None:
        auth_ctx = context.auth_context() or {}
        if pq_kex.sealed_mode() == "required":
            # gRPC cannot be told to offer only the hybrid group, but a server is told which
            # group each connection negotiated. A call that arrived on any other group is
            # refused here, before its handler and before anything is answered. (The refusal
            # is after the handshake: what the caller already sent on that connection it
            # sent over a classical key exchange, by its own choice.)
            raw = auth_ctx.get(GRPC_KEX_GROUP_PROPERTY)
            group = bytes(raw[0]).decode("ascii", "replace") if raw else None
            if group != pq_kex.GROUP_NAME:
                context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    "REFUSED_PQ_KEX_RUNTIME: this gRPC does not report the key exchange group of a connection, "
                    "so transport_security.pq_kex=required cannot be enforced on it" if group is None else
                    f"REFUSED_PQ_KEX_REQUIRED: this connection negotiated key exchange group {group!r}, the sealed "
                    f"transport_security.pq_kex=required needs {pq_kex.GROUP_NAME}; the caller is classical-only or too old",
                )
        certs = auth_ctx.get("x509_pem_cert")
        if method in MTLS_CONTROL_GRPC_METHODS and sealed_control_port_offset() > 0:
            # sealed mtls_control: a trusted-only method needs a trusted node's certificate, so
            # it is reachable through the control port only; checked before the signed statement
            try:
                check_control_peer_cert(
                    bytes(certs[0]) if certs else None,
                    allowed_roles=MTLS_CONTROL_GRPC_ROLES,
                    ca_cert_pem=ca_cert_pem,
                    expected_run_genesis_id=expected_run_genesis_id,
                    what=method.rsplit("/", 1)[-1],
                )
            except PermissionError as exc:
                context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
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
            _method = str(getattr(handler_call_details, "method", "") or "")

            if handler.unary_unary is not None:
                inner = handler.unary_unary
                def _uu(req, ctx):
                    _check_peer(ctx, _method)
                    return inner(req, ctx)
                return grpc.unary_unary_rpc_method_handler(
                    _uu,
                    request_deserializer=handler.request_deserializer,
                    response_serializer=handler.response_serializer,
                )
            if handler.unary_stream is not None:
                inner = handler.unary_stream
                def _us(req, ctx):
                    _check_peer(ctx, _method)
                    return inner(req, ctx)
                return grpc.unary_stream_rpc_method_handler(
                    _us,
                    request_deserializer=handler.request_deserializer,
                    response_serializer=handler.response_serializer,
                )
            if handler.stream_unary is not None:
                inner = handler.stream_unary
                def _su(req_iter, ctx):
                    _check_peer(ctx, _method)
                    return inner(req_iter, ctx)
                return grpc.stream_unary_rpc_method_handler(
                    _su,
                    request_deserializer=handler.request_deserializer,
                    response_serializer=handler.response_serializer,
                )
            if handler.stream_stream is not None:
                inner = handler.stream_stream
                def _ss(req_iter, ctx):
                    _check_peer(ctx, _method)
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


class _RunBindingGate:
    """The run-binding check of a channel whose first probe could not reach the peer: made again before a
    request may leave, until it has passed once. A peer that cannot be reached keeps failing requests as
    unavailable (retryable, as an unreachable peer always did); a certificate that fails the check refuses
    every request on the channel for good."""

    RETRY_S = 0.25

    def __init__(self, target: str, **probe) -> None:
        self.target, self._probe = target, probe
        self._lock = threading.Lock()
        self.verified = False
        self.refused: str | None = None
        self._next = 0.0
        self.probes = 0

    def check(self, timeout_s: float | None = None) -> None:
        """Returns when the binding is verified; raises ``_RunBindingError`` otherwise."""
        import grpc

        if self.verified:
            return
        with self._lock:
            if self.verified:
                return
            if self.refused is not None:
                raise _run_binding_error(grpc.StatusCode.UNAUTHENTICATED, f"REFUSED_TLS_RUN_BINDING: {self.refused}")
            now = time.monotonic()
            if now < self._next:
                raise _run_binding_error(grpc.StatusCode.UNAVAILABLE, f"{self.target}: TLS run binding not verified yet")
            self.probes += 1
            try:
                verify_peer_cert_run_binding(
                    self.target, timeout_s=max(0.05, min(10.0, float(timeout_s))) if timeout_s else 3.0, **self._probe)
            except (ValueError, ssl.SSLCertVerificationError) as exc:
                self.refused = str(exc)
                raise _run_binding_error(grpc.StatusCode.UNAUTHENTICATED, f"REFUSED_TLS_RUN_BINDING: {exc}") from None
            except OSError as exc:
                self._next = time.monotonic() + self.RETRY_S
                raise _run_binding_error(
                    grpc.StatusCode.UNAVAILABLE, f"{self.target}: TLS run binding not verified yet ({type(exc).__name__})") from None
            self.verified = True

    def wait(self, bound_s: float) -> int:
        """The check, made again with a back-off until it has passed or ``bound_s`` is over: for a caller at
        its own start, whose peer may come up seconds later. Returns the number of probes this channel made.
        A certificate that fails the check raises at once (it is never tried again); at the bound the last
        "not verified yet" error is raised. Nothing is sent to the peer but the probe's handshake."""
        import grpc

        deadline = time.monotonic() + max(0.0, float(bound_s))
        delay = self.RETRY_S
        while True:
            left = deadline - time.monotonic()
            try:
                self.check(max(0.05, min(3.0, left)))
                return self.probes
            except grpc.RpcError as exc:
                if exc.code() != grpc.StatusCode.UNAVAILABLE:
                    raise
                left = deadline - time.monotonic()
                if left <= 0.0:
                    raise
            time.sleep(min(delay, max(0.0, left)))
            delay = min(2.0, delay * 2)


def wait_run_binding(channel, bound_s: float) -> int:
    """Wait (at most ``bound_s``) until the peer of ``channel`` has passed the run-binding check that could
    not be made when the channel was created. 0 at once for a channel that was checked at creation (or has
    no such check); else the number of probes made. Raises ``grpc.RpcError``: UNAUTHENTICATED at once when
    the peer answered with a certificate that fails the check, UNAVAILABLE when the bound ended first."""
    gate = getattr(channel, "_mesh_run_binding_gate", None)
    if gate is None or gate.verified:
        return 0
    return gate.wait(bound_s)


def _run_binding_error(code, details: str):
    import grpc

    class _RunBindingError(grpc.RpcError):
        def code(self):
            return code

        def details(self):
            return details

        def __str__(self) -> str:
            return f"{code.name}: {details}"

    return _RunBindingError()


def _run_binding_interceptor(gate: _RunBindingGate):
    import grpc

    class _Interceptor(grpc.UnaryUnaryClientInterceptor, grpc.UnaryStreamClientInterceptor,
                       grpc.StreamUnaryClientInterceptor, grpc.StreamStreamClientInterceptor):
        def intercept_unary_unary(self, continuation, details, request):
            gate.check(details.timeout)
            return continuation(details, request)

        def intercept_unary_stream(self, continuation, details, request):
            gate.check(details.timeout)
            return continuation(details, request)

        def intercept_stream_unary(self, continuation, details, request_iterator):
            gate.check(details.timeout)
            return continuation(details, request_iterator)

        def intercept_stream_stream(self, continuation, details, request_iterator):
            gate.check(details.timeout)
            return continuation(details, request_iterator)

    return _Interceptor()


def _aio_run_binding_interceptors(gate: _RunBindingGate):
    import asyncio

    import grpc

    async def _check(details) -> None:
        try:
            await asyncio.get_running_loop().run_in_executor(None, gate.check, details.timeout)
        except grpc.RpcError as exc:      # the error type callers of an asynchronous channel catch
            raise grpc.aio.AioRpcError(exc.code(), grpc.aio.Metadata(), grpc.aio.Metadata(), details=exc.details()) from None

    class _UU(grpc.aio.UnaryUnaryClientInterceptor):
        async def intercept_unary_unary(self, continuation, details, request):
            await _check(details)
            return await continuation(details, request)

    class _US(grpc.aio.UnaryStreamClientInterceptor):
        async def intercept_unary_stream(self, continuation, details, request):
            await _check(details)
            return await continuation(details, request)

    class _SU(grpc.aio.StreamUnaryClientInterceptor):
        async def intercept_stream_unary(self, continuation, details, request_iterator):
            await _check(details)
            return await continuation(details, request_iterator)

    class _SS(grpc.aio.StreamStreamClientInterceptor):
        async def intercept_stream_stream(self, continuation, details, request_iterator):
            await _check(details)
            return await continuation(details, request_iterator)

    return [_UU(), _US(), _SU(), _SS()]


def _pq_kex_probe_unavailable(wire_target: str, exc: BaseException) -> None:
    """Under ``required`` an unfinished probe is a retryable gRPC error, never an unchecked channel."""
    if pq_kex.sealed_mode() != "required":
        return
    import grpc

    text = f"PQ_KEX_PROBE_UNAVAILABLE: {wire_target}: {exc}"

    class _ProbeUnavailable(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

        def details(self):
            return text

        def __str__(self):
            return text

    raise _ProbeUnavailable() from None


def _pq_kex_gate(
    wire_target: str,
    *,
    ca_pem: bytes,
    cert_path: str | None,
    key_path: str | None,
    server_name: str | None,
    already_probed: bool,
) -> None:
    """Sealed ``transport_security.pq_kex`` around a gRPC dial (gRPC cannot restrict groups itself).

    ``off``: nothing. ``preferred``: the linked gRPC is measured once. ``required``: the
    linked gRPC must negotiate the hybrid group, and the peer must complete a handshake
    on the hybrid group before the channel exists: the run-binding probe does that when
    it ran (it carries the same policy), otherwise one probe is made here. A
    classical-only peer is refused by name; an unreachable peer raises a retryable
    ``grpc.RpcError`` (UNAVAILABLE) so no channel is handed out unchecked.
    """
    mode = pq_kex.sealed_mode()
    if mode == "off":
        return
    pq_kex.grpc_runtime_check(mode=mode)
    if mode != "required" or already_probed:
        return
    host, port = _split_host_port(wire_target)
    try:
        pq_kex.probe_peer_requires_hybrid(
            host, port, ca_pem=ca_pem, cert_path=cert_path, key_path=key_path, server_name=server_name, alpn=("h2",)
        )
    except ssl.SSLCertVerificationError as exc:
        raise RuntimeError(f"REFUSED_TLS_RUN_BINDING: {exc}") from None
    except OSError as exc:
        _pq_kex_probe_unavailable(wire_target, exc)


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
        # sealed mtls_control with a control port: a node that holds a certificate dials the
        # port that asks for it (the public port never requests one)
        wire_target = control_port_target(wire_target)

    eff_sni = (
        server_name_override
        or mapped_sni
        or os.environ.get(ENV_GRPC_TLS_SERVER_NAME, "").strip()
        or None
    )
    eff_run_id = _normalize_run_genesis_bytes(
        expected_run_genesis_id
        if expected_run_genesis_id is not None
        else _run_genesis_id_for_channels()
    )
    run_binding_gate = None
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
        except pq_kex.PqKexHandshakeRefused as exc:
            raise pq_kex.PqKexRefused(str(exc).replace(" peer ", f" {wire_target} ", 1)) from None
        except OSError as exc:
            _pq_kex_probe_unavailable(wire_target, exc)
            # Unreachable/restarting/closing peer (ConnectionRefusedError, TimeoutError,
            # SSLEOFError, SSLZeroReturnError, or non-cert handshake failure): keep
            # channel creation lazy so retry and relay-rotation loops receive ordinary
            # retryable grpc.RpcError instead of a fatal RuntimeError.
            # The check is NOT given up: no request leaves on this channel until the peer's
            # certificate has passed it (a slow link, where the 3 s probe times out, got an
            # unchecked channel for life before).
            logger.debug("TLS run-binding check deferred for unreachable peer %s: %s", wire_target, exc)
            run_binding_gate = _RunBindingGate(
                wire_target, ca_pem=ca_pem, expected_run_genesis_id=eff_run_id,
                cert_path=eff_cert or None, key_path=eff_key or None, server_name=eff_sni)

    _pq_kex_gate(
        wire_target, ca_pem=ca_pem, cert_path=eff_cert or None, key_path=eff_key or None, server_name=eff_sni,
        already_probed=bool(verify_run_binding and eff_run_id is not None),
    )
    creds = grpc.ssl_channel_credentials(
        root_certificates=ca_pem,
        private_key=key_pem,
        certificate_chain=cert_pem,
    )
    extra_opts: list[tuple[str, Any]] = []
    if eff_sni:
        extra_opts.append(("grpc.ssl_target_name_override", eff_sni))
    merged = _merge_options(options, extra_opts)
    channel = grpc.secure_channel(wire_target, creds, options=merged if merged else None)
    if run_binding_gate is not None:
        gated = grpc.intercept_channel(channel, _run_binding_interceptor(run_binding_gate))
        gated._mesh_run_binding_gate = run_binding_gate      # for wait_run_binding (a caller at its start)
        return gated
    return channel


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
        wire_target = control_port_target(wire_target)
    eff_sni = server_name_override or mapped_sni or os.environ.get(ENV_GRPC_TLS_SERVER_NAME, "").strip() or None
    eff_run_id = _normalize_run_genesis_bytes(
        expected_run_genesis_id
        if expected_run_genesis_id is not None
        else _run_genesis_id_for_channels()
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
        except pq_kex.PqKexHandshakeRefused as exc:
            raise pq_kex.PqKexRefused(str(exc).replace(" peer ", f" {wire_target} ", 1)) from None
        except OSError as exc:
            _pq_kex_probe_unavailable(wire_target, exc)
            # As in make_grpc_channel: the check is deferred, not given up. No request leaves on
            # this channel until the peer's certificate has passed it.
            logger.debug("TLS run-binding check deferred for unreachable peer %s: %s", wire_target, exc)
            interceptors = [*_aio_run_binding_interceptors(_RunBindingGate(
                wire_target, ca_pem=ca_pem, expected_run_genesis_id=eff_run_id,
                cert_path=eff_cert or None, key_path=eff_key or None, server_name=eff_sni)),
                *(interceptors or ())]
    _pq_kex_gate(
        wire_target, ca_pem=ca_pem, cert_path=eff_cert or None, key_path=eff_key or None, server_name=eff_sni,
        already_probed=bool(verify_run_binding and eff_run_id is not None),
    )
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
    trusted_peers_only: bool = False,
) -> int:
    """Bind a gRPC server port with TLS/mTLS when ``MESH_GRPC_TLS=1`` (or ``tls_override=True``).
    ``trusted_peers_only``: no learner dials this port (see ``require_client_auth_on_server``)."""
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
        else require_client_auth_on_server(trusted_peers_only=trusted_peers_only)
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

    pq_kex.grpc_runtime_check()
    creds = grpc.ssl_server_credentials(
        [(key_pem, cert_pem)],
        root_certificates=ca_pem,
        require_client_auth=eff_req_cli,
    )
    bound = int(server.add_secure_port(bind_addr, creds))
    ctl_offset = sealed_control_port_offset()
    if bound and ctl_offset > 0 and not eff_req_cli:
        # sealed mtls_control with a control port: the same server also listens where a run CA
        # client certificate is REQUIRED by the handshake; trusted nodes dial this port
        if ca_pem is None:
            raise RuntimeError(
                f"REFUSED_MTLS_CONTROL: sealed control_port_offset requires the run CA via {ENV_GRPC_TLS_CA}"
            )
        host_part = bind_addr.rsplit(":", 1)[0]
        ctl_addr = control_port_target(f"{host_part}:{bound}", ctl_offset)
        ctl_creds = grpc.ssl_server_credentials(
            [(key_pem, cert_pem)], root_certificates=ca_pem, require_client_auth=True,
        )
        if not int(server.add_secure_port(ctl_addr, ctl_creds)):
            raise RuntimeError(f"REFUSED_MTLS_CONTROL: control port {ctl_addr} could not be bound")
        logger.info("MTLS_CONTROL_PORT bound=%s public=%s", ctl_addr, bound)
    return bound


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
    elif is_mtls_control_enforced():
        raise RuntimeError(
            "REFUSED_MTLS_CONTROL: sealed mtls_control requires a run CA client certificate for the "
            f"control store via {ENV_ETCD_TLS_CERT}/{ENV_ETCD_TLS_KEY}"
        )
    ctx = pq_kex.apply_to_context(ctx, what="control store client")
    try:
        ctx._mesh_tls_paths = (eff_ca, eff_cert, eff_key)  # type: ignore[attr-defined]
    except Exception:
        pass
    return ctx
