"""Sealed hybrid post-quantum key exchange policy for every TLS link.

The sealed run object may carry ``transport_security.pq_kex`` with one of:

* ``"off"`` (or the key absent): nothing here changes any TLS context. Behaviour
  is the base behaviour.
* ``"preferred"``: this process offers and prefers the TLS 1.3 hybrid group
  ``X25519MLKEM768`` (IANA 0x11EC: X25519 plus ML-KEM-768) and still accepts a
  classical peer.
* ``"required"``: this process negotiates ``X25519MLKEM768`` or refuses the
  connection by name (``REFUSED_PQ_KEX_REQUIRED``). A runtime that cannot
  enforce that refuses to start the link (``REFUSED_PQ_KEX_RUNTIME``).

Nothing here implements cryptography. The group is negotiated by the TLS
library the process already links (OpenSSL through the standard ``ssl`` module,
the TLS library bundled in gRPC); this module only selects groups through the
library's public interface and reads the negotiated group back.

What each library can do (measured; see TRUST_PQ.md for the evidence files):

* ``ssl`` on OpenSSL >= 3.5 negotiates the hybrid group by default, so
  ``preferred`` works on any interpreter linked to OpenSSL >= 3.5.
* ``required`` has two tiers. NATIVE (CPython >= 3.15): ``SSLContext.set_groups``
  restricts the offer to the hybrid group and ``SSLSocket.group`` reads it back.
  OBSERVED (CPython 3.12 to 3.14 on OpenSSL >= 3.5, which have neither call): the
  process reads the selected group from the ServerHello of its own handshake
  through the interpreter's handshake message hook and closes the connection
  before any application byte if the group is not the hybrid one. In the
  observed tier the ClientHello still lists classical groups; the refusal is
  after the handshake, not inside it. The hook is ``SSLContext._msg_callback``,
  an interpreter-private debugging interface: the tier is used only after a
  loopback self-test of the running interpreter has shown that it reports the
  group, and it exists because the tree's pinned torch has no CPython 3.15
  wheel. The native tier is the one to ship when the pins allow it.
* gRPC has no interface to restrict groups or to read the negotiated group. A
  gRPC build whose TLS library knows the group negotiates it by default on both
  sides. ``required`` is therefore enforced around gRPC: a start-up self-check
  of the linked gRPC, and a hybrid-only TLS handshake to the peer before the
  channel is used. A gRPC SERVER cannot refuse a classical-only client at the
  handshake; that limit is stated, not hidden.

Why key exchange and not certificates: a recorded session can be decrypted
later by whoever breaks its key exchange (harvest now, decrypt later), so key
exchange must be hybrid today. A certificate signature only has to resist an
attacker who is active during the handshake, so certificates stay classical
until every linked library verifies post-quantum signatures.
"""
from __future__ import annotations

import socket
import ssl
import struct
import threading
from typing import Any, Mapping

__all__ = [
    "GROUP_NAME",
    "GROUP_ID",
    "MODES",
    "PqKexRefused",
    "PqKexHandshakeRefused",
    "mode_from_run_object",
    "set_sealed_mode",
    "adopt_sealed_mode",
    "sealed_mode",
    "reset_sealed_mode",
    "ssl_runtime",
    "apply_to_context",
    "observing_context",
    "first_contact_check",
    "negotiated_group",
    "check_negotiated",
    "probe_peer_requires_hybrid",
    "grpc_runtime_check",
    "server_hello_group",
    "client_hello_groups",
]

GROUP_NAME = "X25519MLKEM768"
GROUP_ID = 0x11EC
MODES = ("off", "preferred", "required")

_LOCK = threading.Lock()
_SEALED_MODE = "off"
_GRPC_CHECK: dict[str, Any] | None = None
# The interpreter's factory for the context of an HTTPS request made WITHOUT a context
# (``urllib.request.urlopen(url)``, ``http.client.HTTPSConnection(host)``), as it was before
# a sealed mode other than ``off`` was installed in this process. None: never replaced.
_DEFAULT_HTTPS_FACTORY: Any = None


class PqKexRefused(RuntimeError):
    """A link was refused because of the sealed ``transport_security.pq_kex``."""


class PqKexHandshakeRefused(ssl.SSLError):
    """A handshake failed because the peer could not do the required hybrid group.

    It stays an ``ssl.SSLError`` (an ``OSError``) so existing retry and logging paths
    treat it as the failed connection it is; its text starts with the refusal name.
    """

    def __str__(self) -> str:
        return str(self.args[-1]) if self.args else "REFUSED_PQ_KEX_REQUIRED"


def _refusal_text(peer: str, detail: object) -> str:
    return (
        f"REFUSED_PQ_KEX_REQUIRED: {peer} did not complete a TLS 1.3 handshake on {GROUP_NAME} "
        f"({detail}); the peer is classical-only or too old for the sealed transport_security.pq_kex=required"
    )


def _named_handshake(obj: Any, handshake) -> None:
    try:
        handshake()
    except ssl.SSLCertVerificationError:
        raise
    except PqKexHandshakeRefused:
        raise
    except ssl.SSLError as exc:
        if _is_handshake_refusal(exc):
            raise PqKexHandshakeRefused(_refusal_text("peer", getattr(exc, "reason", None) or exc)) from None
        raise
    group = negotiated_group(obj)
    if group != GROUP_NAME:
        raise PqKexHandshakeRefused(_refusal_text("peer", f"negotiated {group!r}"))


class _RequiredSSLSocket(ssl.SSLSocket):
    def do_handshake(self, *args: Any, **kwargs: Any) -> None:
        _named_handshake(self, lambda: ssl.SSLSocket.do_handshake(self, *args, **kwargs))


class _RequiredSSLObject(ssl.SSLObject):
    def do_handshake(self) -> None:
        _named_handshake(self, lambda: ssl.SSLObject.do_handshake(self))


def mode_from_run_object(run_object: Mapping[str, Any] | None) -> str:
    """Return the sealed mode; an absent key is ``"off"``; an unknown value is refused."""
    if not isinstance(run_object, Mapping):
        return "off"
    ts = run_object.get("transport_security")
    if not isinstance(ts, Mapping) or ts.get("pq_kex") is None:
        return "off"
    mode = ts.get("pq_kex")
    if mode not in MODES:
        raise PqKexRefused(f"REFUSED_PQ_KEX_CONFIG: transport_security.pq_kex={mode!r} not in {MODES}")
    return str(mode)


def _governed_default_https_context(*args: Any, **kwargs: Any) -> ssl.SSLContext:
    return apply_to_context(_DEFAULT_HTTPS_FACTORY(*args, **kwargs), what="an https request without its own TLS context")


def _govern_default_https(mode: str) -> None:
    """Put HTTPS requests that name no TLS context under the sealed mode too.

    The standard library builds the context of such a request with
    ``ssl._create_default_https_context`` (the replaceable factory PEP 476 names). With a
    sealed mode other than ``off`` that factory is wrapped ONCE so the context it returns
    passes through ``apply_to_context``; with ``off`` (or no key) nothing is touched. This
    is a net under call sites that forgot a context, not a replacement for giving one.
    """
    global _DEFAULT_HTTPS_FACTORY
    if mode == "off":
        return
    with _LOCK:
        if _DEFAULT_HTTPS_FACTORY is None:
            _DEFAULT_HTTPS_FACTORY = ssl._create_default_https_context
            ssl._create_default_https_context = _governed_default_https_context


def set_sealed_mode(run_object: Mapping[str, Any] | None) -> str:
    """Install the process-wide mode from a validated run object (called with the TLS policy)."""
    global _SEALED_MODE
    mode = mode_from_run_object(run_object)
    with _LOCK:
        _SEALED_MODE = mode
    _govern_default_https(mode)
    return mode


def adopt_sealed_mode(run_object: Mapping[str, Any] | None) -> str:
    """Install the mode of a run object unless this process already holds a stricter one.

    For processes that load the run object of a kit to learn the mode and nothing else
    (launcher sub-commands, probes, a learner after its first contact): the mode only ever
    goes up (``off`` < ``preferred`` < ``required``), so reading a second or an older
    document cannot take a refusal away. A run object without the key changes nothing.
    """
    global _SEALED_MODE
    mode = mode_from_run_object(run_object)
    with _LOCK:
        if MODES.index(mode) > MODES.index(_SEALED_MODE):
            _SEALED_MODE = mode
        eff = _SEALED_MODE
    _govern_default_https(eff)
    return eff


def sealed_mode(run_object: Mapping[str, Any] | None = None) -> str:
    if isinstance(run_object, Mapping) and isinstance(run_object.get("transport_security"), Mapping):
        return mode_from_run_object(run_object)
    with _LOCK:
        return _SEALED_MODE


def reset_sealed_mode() -> None:
    """Test teardown only."""
    global _SEALED_MODE, _GRPC_CHECK, _DEFAULT_HTTPS_FACTORY
    with _LOCK:
        _SEALED_MODE = "off"
        _GRPC_CHECK = None
        if _DEFAULT_HTTPS_FACTORY is not None:
            ssl._create_default_https_context = _DEFAULT_HTTPS_FACTORY
            _DEFAULT_HTTPS_FACTORY = None


_RUNTIME: dict[str, Any] | None = None


def ssl_runtime() -> dict[str, Any]:
    """What the linked ``ssl`` module can do for the hybrid group (measured once)."""
    global _RUNTIME
    with _LOCK:
        cached = _RUNTIME
    if cached is None:
        cached = _measure_ssl_runtime()
        with _LOCK:
            _RUNTIME = cached
    return dict(cached)


def _observe_hello(conn: Any, direction: str, version: Any, content_type: Any, msg_type: Any, data: bytes) -> None:
    """Handshake message hook: remember the group in the ServerHello of this connection."""
    try:
        if getattr(msg_type, "name", "") != "SERVER_HELLO":
            return
        raw = bytes(data)
        group = server_hello_group(b"\x16\x03\x03" + struct.pack(">H", len(raw)) + raw)
        if group is not None:
            conn._pq_kex_group_id = group
    except Exception:  # the hook must never break a handshake; an unread group is refused later
        return


def _observed_self_test() -> bool:
    """Loopback handshake in this interpreter: does the message hook report the hybrid group?"""
    if not hasattr(ssl.SSLContext, "_msg_callback"):
        return False
    try:
        cert_pem, key_pem = _throwaway_cert()
        import os
        import tempfile

        sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        with tempfile.TemporaryDirectory() as tmp:
            cpath, kpath = os.path.join(tmp, "c.pem"), os.path.join(tmp, "k.pem")
            with open(cpath, "wb") as fh:
                fh.write(cert_pem)
            fd = os.open(kpath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(key_pem)
            sctx.load_cert_chain(cpath, kpath)
        cctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        cctx.load_verify_locations(cadata=cert_pem.decode("ascii"))
        for ctx in (sctx, cctx):
            ctx.minimum_version = ssl.TLSVersion.TLSv1_3
            ctx._msg_callback = _observe_hello
        cin, cout, sin, sout = ssl.MemoryBIO(), ssl.MemoryBIO(), ssl.MemoryBIO(), ssl.MemoryBIO()
        client = cctx.wrap_bio(cin, cout, server_hostname="localhost")
        server = sctx.wrap_bio(sin, sout, server_side=True)
        done = [False, False]
        for _ in range(12):
            for idx, (obj, outgoing, peer_in) in enumerate(((client, cout, sin), (server, sout, cin))):
                if not done[idx]:
                    try:
                        obj.do_handshake()
                        done[idx] = True
                    except ssl.SSLWantReadError:
                        pass
                peer_in.write(outgoing.read())
            if all(done):
                break
        return (
            all(done)
            and getattr(client, "_pq_kex_group_id", None) == GROUP_ID
            and getattr(server, "_pq_kex_group_id", None) == GROUP_ID
        )
    except Exception:
        return False


def _measure_ssl_runtime() -> dict[str, Any]:
    can_restrict = hasattr(ssl.SSLContext, "set_groups")
    can_read = hasattr(ssl.SSLSocket, "group")
    hybrid = False
    if can_restrict:
        try:
            ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).set_groups(GROUP_NAME)
            hybrid = True
        except (ssl.SSLError, ValueError):
            hybrid = False
    else:
        # Without set_groups the only evidence is the library version: OpenSSL 3.5 is the
        # first release with ML-KEM and it puts the hybrid group first by default.
        hybrid = ssl.OPENSSL_VERSION_INFO[:2] >= (3, 5) and "OpenSSL" in ssl.OPENSSL_VERSION
    native = bool(can_restrict and can_read and hybrid)
    observed = bool(not native and hybrid and _observed_self_test())
    return {
        "openssl": ssl.OPENSSL_VERSION,
        "can_restrict_groups": can_restrict,
        "can_read_group": can_read,
        "hybrid_group": bool(hybrid and (native or observed or not can_restrict)),
        "require_tier": "native" if native else ("observed" if observed else None),
        "can_require": bool(native or observed),
    }


def apply_to_context(ctx: ssl.SSLContext, *, mode: str | None = None, what: str = "tls") -> ssl.SSLContext:
    """Apply the sealed mode to a client or server ``ssl.SSLContext``; ``off`` is a no-op."""
    eff = sealed_mode() if mode is None else mode
    if eff not in MODES:
        raise PqKexRefused(f"REFUSED_PQ_KEX_CONFIG: transport_security.pq_kex={eff!r} not in {MODES}")
    if eff == "off":
        return ctx
    rt = ssl_runtime()
    if eff == "preferred":
        # OpenSSL >= 3.5 already offers the hybrid group first. Nothing is narrowed, so a
        # classical peer still connects. An older library simply stays classical.
        return ctx
    if not rt["can_require"]:
        raise PqKexRefused(
            f"REFUSED_PQ_KEX_RUNTIME: transport_security.pq_kex=required on {what} needs an ssl module linked to "
            f"OpenSSL >= 3.5 that can restrict or report the key exchange group ({GROUP_NAME}); this process has "
            f"{rt['openssl']}, set_groups={rt['can_restrict_groups']}"
        )
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    if rt["require_tier"] == "native":
        ctx.set_groups(GROUP_NAME)
    else:
        ctx._msg_callback = _observe_hello
    # Documented hooks: the context builds its sockets and memory-BIO objects from these
    # classes, so a refused handshake carries the refusal name on every code path.
    ctx.sslsocket_class = _RequiredSSLSocket
    ctx.sslobject_class = _RequiredSSLObject
    return ctx


def observing_context(ctx: ssl.SSLContext) -> ssl.SSLContext:
    """Make the connections of ``ctx`` REPORT their key exchange group; refuse nothing.

    For a first contact: the connection on which a process fetches the run object, before
    it can know the sealed mode. The offer is the library's own (on OpenSSL >= 3.5 it puts
    the hybrid group first), no version or group is narrowed and no handshake is refused
    here, so a run without the key behaves as before. What changes is only that
    ``negotiated_group`` can answer afterwards: natively on CPython >= 3.15, through the
    handshake message hook on the observed tier, and not at all (None) on a runtime that
    cannot do the hybrid group. ``first_contact_check`` then judges that answer against the
    verified run object.
    """
    rt = ssl_runtime()
    if rt["require_tier"] == "observed":
        ctx._msg_callback = _observe_hello
    return ctx


def first_contact_check(
    tls_obj_or_group: Any, run_object: Mapping[str, Any] | None, what: str = "first contact"
) -> str | None:
    """Judge the connection a run object was fetched on against that (verified) run object.

    Call it AFTER the fetched run object has been verified against the pins the caller
    holds and BEFORE anything fetched is kept or acted on. ``tls_obj_or_group`` is the
    connection (still open) or the group name read from it with ``negotiated_group``.
    With ``pq_kex`` absent, ``off`` or ``preferred`` nothing is refused. With ``required``:

    * the group was the hybrid one: returns it;
    * the group could not be observed (this runtime cannot report it, or the connection
      was not made through ``observing_context``): ``REFUSED_PQ_KEX_RUNTIME``;
    * any other group: ``REFUSED_PQ_KEX_REQUIRED``. The caller discards what it fetched.

    What a first contact may have sent before this check is the caller's to keep public:
    the check cannot take bytes back, it stops the caller from going on.
    """
    mode = mode_from_run_object(run_object)
    if tls_obj_or_group is None or isinstance(tls_obj_or_group, str):
        group = tls_obj_or_group
    else:
        group = negotiated_group(tls_obj_or_group)
    if mode != "required":
        return group
    if group is None:
        rt = ssl_runtime()
        raise PqKexRefused(
            f"REFUSED_PQ_KEX_RUNTIME: the run object fetched by {what} seals transport_security.pq_kex=required, "
            f"and this process could not observe the key exchange group of that connection ({rt['openssl']}, "
            f"tier={rt['require_tier']}); nothing fetched is kept"
        )
    if group != GROUP_NAME:
        raise PqKexRefused(
            f"REFUSED_PQ_KEX_REQUIRED: {what} negotiated key exchange group {group!r}, and the run object it "
            f"fetched seals transport_security.pq_kex=required ({GROUP_NAME}); the peer is classical-only or too "
            "old; nothing fetched is kept"
        )
    return group


def negotiated_group(tls_sock: Any) -> str | None:
    """The key exchange group of an established connection, or None if the runtime cannot tell."""
    getter = getattr(tls_sock, "group", None)
    if getter is None:
        observed = getattr(tls_sock, "_pq_kex_group_id", None)
        if observed is None:
            return None
        return GROUP_NAME if observed == GROUP_ID else f"group-0x{observed:04x}"
    try:
        return getter()
    except (ValueError, ssl.SSLError):
        return None


def check_negotiated(tls_sock: Any, *, mode: str | None = None, peer: str = "peer") -> str | None:
    """After a handshake: under ``required`` the group must be the hybrid group."""
    eff = sealed_mode() if mode is None else mode
    group = negotiated_group(tls_sock)
    if eff == "required" and group != GROUP_NAME:
        raise PqKexRefused(
            f"REFUSED_PQ_KEX_REQUIRED: {peer} negotiated key exchange group {group!r}, sealed policy requires {GROUP_NAME}"
        )
    return group


def _is_handshake_refusal(exc: BaseException) -> bool:
    if not isinstance(exc, ssl.SSLError) or isinstance(exc, ssl.SSLCertVerificationError):
        return False
    text = f"{getattr(exc, 'reason', '')} {exc}".upper()
    return any(
        marker in text
        for marker in (
            "HANDSHAKE_FAILURE",
            "NO_SUITABLE_KEY_SHARE",
            "NO_SHARED_GROUP",
            "ILLEGAL_PARAMETER",
            "PROTOCOL_VERSION",
            "UNSUPPORTED_PROTOCOL",
            "UNEXPECTED_EOF",
            "EOF OCCURRED",
            "MISSING_EXTENSION",
        )
    )


def probe_peer_requires_hybrid(
    host: str,
    port: int,
    *,
    ca_pem: bytes | None = None,
    cert_path: str | None = None,
    key_path: str | None = None,
    server_name: str | None = None,
    alpn: tuple[str, ...] = (),
    timeout_s: float = 3.0,
) -> str:
    """Handshake to a peer offering ONLY the hybrid group; refuse a classical-only peer by name.

    Used before a gRPC channel is used under ``required`` (gRPC itself cannot restrict
    groups). Network errors are raised unchanged (``OSError``) so callers can retry;
    a completed handshake returns the negotiated group name.
    """
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if ca_pem is not None:
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.check_hostname = True
        ctx.load_verify_locations(cadata=ca_pem.decode("utf-8"))
    else:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    if cert_path and key_path:
        ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    if alpn:
        ctx.set_alpn_protocols(list(alpn))
    apply_to_context(ctx, mode="required", what=f"probe of {host}:{port}")
    target = f"{host}:{port}"
    with socket.create_connection((host, port), timeout=timeout_s) as raw:
        try:
            with ctx.wrap_socket(raw, server_hostname=(server_name or host)) as tls_sock:
                return str(check_negotiated(tls_sock, mode="required", peer=target))
        except PqKexHandshakeRefused as exc:
            raise PqKexRefused(str(exc).replace(" peer ", f" {target} ", 1)) from None


def _throwaway_cert() -> tuple[bytes, bytes]:
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    return (
        cert.public_bytes(serialization.Encoding.PEM),
        key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        ),
    )


def grpc_runtime_check(*, mode: str | None = None, force: bool = False) -> dict[str, Any]:
    """Measure, once per process, whether the linked gRPC negotiates the hybrid group.

    A loopback gRPC server with a throwaway certificate is dialled with a hybrid-only
    ``ssl`` client, and a hybrid-only ``ssl`` listener is dialled with a gRPC client.
    Under ``required`` a gRPC that fails either side is refused by name.
    """
    global _GRPC_CHECK
    eff = sealed_mode() if mode is None else mode
    if eff == "off":
        return {"checked": False}
    with _LOCK:
        cached = _GRPC_CHECK
    if cached is None or force:
        cached = _measure_grpc()
        with _LOCK:
            _GRPC_CHECK = cached
    if eff == "required" and not (cached.get("server_hybrid") and cached.get("client_hybrid")):
        raise PqKexRefused(
            f"REFUSED_PQ_KEX_RUNTIME: transport_security.pq_kex=required but the linked gRPC {cached.get('grpc')} "
            f"does not negotiate {GROUP_NAME} (as server: {cached.get('server_hybrid')}, as client: "
            f"{cached.get('client_hybrid')}; {cached.get('detail', '')})"
        )
    return cached


def _measure_grpc() -> dict[str, Any]:
    out: dict[str, Any] = {"checked": True, "server_hybrid": False, "client_hybrid": False}
    rt = ssl_runtime()
    out["ssl"] = rt["openssl"]
    try:
        import grpc
    except Exception as exc:  # pragma: no cover - gRPC is a hard dependency of the tree
        out["detail"] = f"gRPC import failed: {exc}"
        return out
    out["grpc"] = getattr(grpc, "__version__", "?")
    if not rt["can_require"]:
        out["detail"] = "the ssl module cannot build a hybrid-only endpoint to measure against"
        return out
    from concurrent import futures

    cert_pem, key_pem = _throwaway_cert()
    # gRPC as server, hybrid-only ssl client.
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    try:
        port = server.add_secure_port("127.0.0.1:0", grpc.ssl_server_credentials([(key_pem, cert_pem)]))
        server.start()
        try:
            out["server_group"] = probe_peer_requires_hybrid(
                "127.0.0.1", port, ca_pem=cert_pem, server_name="localhost", alpn=("h2",)
            )
            out["server_hybrid"] = out["server_group"] == GROUP_NAME
        except (PqKexRefused, OSError) as exc:
            out["detail"] = f"as server: {exc}"
    finally:
        server.stop(0)
    # gRPC as client, hybrid-only ssl listener.
    import os
    import tempfile

    sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    with tempfile.TemporaryDirectory() as tmp:
        cpath, kpath = os.path.join(tmp, "c.pem"), os.path.join(tmp, "k.pem")
        with open(cpath, "wb") as fh:
            fh.write(cert_pem)
        fd = os.open(kpath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(key_pem)
        sctx.load_cert_chain(cpath, kpath)
    sctx.set_alpn_protocols(["h2"])
    apply_to_context(sctx, mode="required", what="gRPC self-check listener")
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5.0)
    seen: dict[str, Any] = {}

    def _accept() -> None:
        try:
            conn, _ = listener.accept()
            conn.settimeout(5.0)
            with sctx.wrap_socket(conn, server_side=True) as tls_sock:
                seen["group"] = negotiated_group(tls_sock)
        except Exception as exc:
            seen["error"] = repr(exc)

    thread = threading.Thread(target=_accept, daemon=True)
    thread.start()
    channel = grpc.secure_channel(
        f"localhost:{listener.getsockname()[1]}", grpc.ssl_channel_credentials(root_certificates=cert_pem)
    )
    try:
        # The listener speaks TLS only, not HTTP/2: the channel never becomes ready. What is
        # measured is the handshake the listener saw, so wait for the listener, not the channel.
        channel.subscribe(lambda _state: None, try_to_connect=True)
        thread.join(6.0)
    finally:
        channel.close()
        listener.close()
    out["client_group"] = seen.get("group")
    out["client_hybrid"] = seen.get("group") == GROUP_NAME
    if not out["client_hybrid"] and "detail" not in out:
        out["detail"] = f"as client: {seen.get('error')}"
    return out


# ---------------------------------------------------------------------------
# Wire readers. The group a TLS 1.3 server selected is in the clear in its
# ServerHello (RFC 8446 section 4.2.8), so a test or an operator can read it
# from a capture without any key. These parse; they decide nothing.
# ---------------------------------------------------------------------------

def _handshake_messages(stream: bytes):
    """Yield (type, body) for handshake messages in the leading plaintext records of a TLS stream."""
    pos = 0
    pending = b""
    while pos + 5 <= len(stream):
        ctype = stream[pos]
        length = struct.unpack(">H", stream[pos + 3 : pos + 5])[0]
        body = stream[pos + 5 : pos + 5 + length]
        pos += 5 + length
        if ctype != 22:
            if ctype == 20:
                continue
            break
        pending += body
        while len(pending) >= 4:
            mlen = int.from_bytes(pending[1:4], "big")
            if len(pending) < 4 + mlen:
                break
            yield pending[0], pending[4 : 4 + mlen]
            pending = pending[4 + mlen :]


def _extensions(body: bytes, pos: int):
    if pos + 2 > len(body):
        return
    end = pos + 2 + struct.unpack(">H", body[pos : pos + 2])[0]
    pos += 2
    while pos + 4 <= min(end, len(body)):
        etype, elen = struct.unpack(">HH", body[pos : pos + 4])
        yield etype, body[pos + 4 : pos + 4 + elen]
        pos += 4 + elen


def server_hello_group(server_to_client: bytes) -> int | None:
    """Group id from the key_share of the last ServerHello in a server-to-client byte stream."""
    found = None
    for mtype, body in _handshake_messages(server_to_client):
        if mtype != 2 or len(body) < 35:
            continue
        pos = 2 + 32
        pos += 1 + body[pos]  # legacy_session_id_echo
        pos += 2 + 1  # cipher suite, compression
        for etype, data in _extensions(body, pos):
            if etype == 0x0033 and len(data) >= 2:
                found = struct.unpack(">H", data[:2])[0]
    return found


def client_hello_groups(client_to_server: bytes) -> dict[str, list[int]] | None:
    """supported_groups and key_share groups of the first ClientHello in a client-to-server stream."""
    for mtype, body in _handshake_messages(client_to_server):
        if mtype != 1 or len(body) < 35:
            continue
        pos = 2 + 32
        pos += 1 + body[pos]
        pos += 2 + struct.unpack(">H", body[pos : pos + 2])[0]
        pos += 1 + body[pos]
        out: dict[str, list[int]] = {"supported_groups": [], "key_shares": []}
        for etype, data in _extensions(body, pos):
            if etype == 0x000A and len(data) >= 2:
                n = struct.unpack(">H", data[:2])[0]
                out["supported_groups"] = [
                    struct.unpack(">H", data[i : i + 2])[0] for i in range(2, min(2 + n, len(data)) - 1, 2)
                ]
            elif etype == 0x0033 and len(data) >= 2:
                p, end = 2, 2 + struct.unpack(">H", data[:2])[0]
                while p + 4 <= min(end, len(data)):
                    gid, klen = struct.unpack(">HH", data[p : p + 4])
                    out["key_shares"].append(gid)
                    p += 4 + klen
        return out
    return None
