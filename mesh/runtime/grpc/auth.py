"""Replay-resistant HMAC-SHA256 authentication for gRPC requests."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import secrets
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlsplit

import grpc
import grpc.aio

logger = logging.getLogger(__name__)

_AUTH_DOMAIN = b"mesh.grpc.request-auth.v2\0"
_AUTH_TIMESTAMP_HEADER = "x-composer-timestamp"
_AUTH_NONCE_HEADER = "x-composer-nonce"
_AUTH_MAC_HEADER = "x-composer-hmac"
_AUTH_COMPOSER_HEADER = "x-composer-id"
_DEFAULT_MAX_SKEW_SECONDS = 300.0
_DEFAULT_MAX_NONCES = 100_000


def is_loopback_endpoint(endpoint: str) -> bool:
    """Return whether a configured endpoint or gRPC peer is local-only."""

    value = str(endpoint).strip()
    if not value:
        return False
    lowered = value.lower()
    if lowered.startswith(("unix:", "unix-abstract:")):
        return True
    for prefix in ("ipv4:", "ipv6:", "dns:///"):
        if lowered.startswith(prefix):
            value = value[len(prefix) :]
            break
    if "://" not in value:
        value = f"//{value}"
    parsed = urlsplit(value)
    host = parsed.hostname
    if host is None and parsed.path:
        parsed = urlsplit(f"//{parsed.path}")
        host = parsed.hostname
    if host is None:
        return False
    normalized = host.rstrip(".").lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _method_bytes(method: str | bytes) -> bytes:
    return method if isinstance(method, bytes) else method.encode("utf-8")


def _serialized_request(request: Any) -> bytes:
    if isinstance(request, bytes):
        return request
    serializer = getattr(request, "SerializeToString", None)
    if serializer is None:
        raise TypeError("authenticated gRPC request must be protobuf-serializable")
    try:
        return serializer(deterministic=True)
    except TypeError:
        return serializer()


def _auth_payload(
    composer_id: int,
    method: str | bytes,
    request: Any,
    timestamp_ms: int,
    nonce_hex: str,
) -> bytes:
    if not 0 <= composer_id <= 0xFFFFFFFF:
        raise ValueError("composer_id is outside uint32 range")
    if (
        not isinstance(timestamp_ms, int)
        or timestamp_ms < 0
        or timestamp_ms > 0xFFFFFFFFFFFFFFFF
    ):
        raise ValueError("authentication timestamp must fit an unsigned 64-bit integer")
    if (
        not isinstance(nonce_hex, str)
        or len(nonce_hex) != 32
        or nonce_hex != nonce_hex.lower()
    ):
        raise ValueError("authentication nonce must be 128-bit lowercase hex")
    try:
        nonce = bytes.fromhex(nonce_hex)
    except ValueError as exc:
        raise ValueError("authentication nonce must be 128-bit lowercase hex") from exc
    method_value = _method_bytes(method)
    body = _serialized_request(request)
    return b"".join(
        (
            _AUTH_DOMAIN,
            struct.pack("!IQ", composer_id, timestamp_ms),
            struct.pack("!H", len(nonce)),
            nonce,
            struct.pack("!I", len(method_value)),
            method_value,
            struct.pack("!Q", len(body)),
            body,
        )
    )


def build_auth_metadata(
    composer_id: int,
    secret: str | bytes,
    method: str | bytes,
    request: Any,
    *,
    timestamp_ms: int | None = None,
    nonce: str | None = None,
) -> list[tuple[str, str]]:
    """Build metadata authenticating one RPC method and request body."""

    secret_bytes = secret.encode("utf-8") if isinstance(secret, str) else secret
    if not secret_bytes:
        return [(_AUTH_COMPOSER_HEADER, str(composer_id))]
    timestamp_value = (
        int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
    )
    nonce_value = secrets.token_hex(16) if nonce is None else nonce
    payload = _auth_payload(
        composer_id,
        method,
        request,
        timestamp_value,
        nonce_value,
    )
    mac = hmac.new(secret_bytes, payload, hashlib.sha256).hexdigest()
    return [
        (_AUTH_COMPOSER_HEADER, str(composer_id)),
        (_AUTH_TIMESTAMP_HEADER, str(timestamp_value)),
        (_AUTH_NONCE_HEADER, nonce_value),
        (_AUTH_MAC_HEADER, mac),
    ]


class HmacRequestVerifier:
    """Verify request-bound HMAC metadata and retain a bounded nonce cache."""

    def __init__(
        self,
        secret: str | bytes,
        n_composers: int,
        *,
        max_skew_seconds: float = _DEFAULT_MAX_SKEW_SECONDS,
        max_nonces: int = _DEFAULT_MAX_NONCES,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._secret = secret.encode("utf-8") if isinstance(secret, str) else secret
        if not self._secret:
            raise ValueError("HMAC verifier requires a non-empty secret")
        self._n_composers = int(n_composers)
        self._max_skew_ms = max(1, int(float(max_skew_seconds) * 1000))
        self._max_nonces = max(1, int(max_nonces))
        self._clock = clock
        self._seen_nonces: OrderedDict[tuple[int, str], int] = OrderedDict()
        self._nonce_lock = threading.Lock()

    @staticmethod
    def _metadata_dict(metadata: Iterable[tuple[str, str]]) -> dict[str, str]:
        result: dict[str, str] = {}
        auth_headers = {
            _AUTH_COMPOSER_HEADER,
            _AUTH_TIMESTAMP_HEADER,
            _AUTH_NONCE_HEADER,
            _AUTH_MAC_HEADER,
        }
        for key, value in metadata:
            normalized_key = str(key).lower()
            if normalized_key in auth_headers and normalized_key in result:
                raise ValueError(f"duplicate authentication metadata: {normalized_key}")
            result[normalized_key] = str(value)
        return result

    def verify(
        self,
        method: str | bytes,
        request: Any,
        metadata: Iterable[tuple[str, str]],
        *,
        now_ms: int | None = None,
    ) -> tuple[int | None, str | None]:
        """Return ``(composer_id, None)`` or ``(None, rejection_reason)``."""

        try:
            values = self._metadata_dict(metadata)
        except ValueError as exc:
            return None, str(exc)
        missing = [
            key
            for key in (
                _AUTH_COMPOSER_HEADER,
                _AUTH_TIMESTAMP_HEADER,
                _AUTH_NONCE_HEADER,
                _AUTH_MAC_HEADER,
            )
            if key not in values
        ]
        if missing:
            return None, f"missing authentication metadata: {', '.join(missing)}"

        try:
            composer_id = int(values[_AUTH_COMPOSER_HEADER])
        except ValueError:
            return None, "invalid x-composer-id metadata"
        if not 0 <= composer_id < self._n_composers:
            return None, (
                f"invalid composer_id={composer_id} "
                f"(expected 0-{self._n_composers - 1})"
            )
        timestamp_text = values[_AUTH_TIMESTAMP_HEADER]
        if not timestamp_text.isascii() or not timestamp_text.isdecimal():
            return None, "invalid authentication timestamp"
        timestamp_ms = int(timestamp_text)
        now_value = int(self._clock() * 1000) if now_ms is None else int(now_ms)
        if abs(now_value - timestamp_ms) > self._max_skew_ms:
            return None, "stale authentication timestamp"

        nonce = values[_AUTH_NONCE_HEADER]
        mac = values[_AUTH_MAC_HEADER]
        try:
            payload = _auth_payload(
                composer_id,
                method,
                request,
                timestamp_ms,
                nonce,
            )
        except (TypeError, ValueError) as exc:
            return None, str(exc)
        if len(mac) != 64 or mac != mac.lower():
            return None, "invalid HMAC encoding"
        expected = hmac.new(self._secret, payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(mac, expected):
            return None, "HMAC verification failed"

        nonce_key = (composer_id, nonce)
        with self._nonce_lock:
            cutoff = now_value - self._max_skew_ms
            while self._seen_nonces:
                oldest_key, seen_at = next(iter(self._seen_nonces.items()))
                if seen_at >= cutoff:
                    break
                self._seen_nonces.pop(oldest_key)
            if nonce_key in self._seen_nonces:
                return None, "replayed authentication nonce"
            self._seen_nonces[nonce_key] = now_value
            while len(self._seen_nonces) > self._max_nonces:
                self._seen_nonces.popitem(last=False)
        return composer_id, None


class HmacClientInterceptor(
    grpc.aio.UnaryUnaryClientInterceptor,
    grpc.aio.UnaryStreamClientInterceptor,
):
    """Attach request-bound HMAC authentication metadata to every call."""

    def __init__(self, composer_id: int, secret: str):
        self._composer_id = composer_id
        self._secret = secret

    def _auth_metadata(
        self,
        method: str | bytes = b"",
        request: Any = b"",
        *,
        timestamp_ms: int | None = None,
        nonce: str | None = None,
    ) -> list[tuple[str, str]]:
        return build_auth_metadata(
            self._composer_id,
            self._secret,
            method,
            request,
            timestamp_ms=timestamp_ms,
            nonce=nonce,
        )

    async def intercept_unary_unary(self, continuation, client_call_details, request):
        metadata = list(client_call_details.metadata or [])
        metadata.extend(self._auth_metadata(client_call_details.method, request))
        new_details = grpc.aio.ClientCallDetails(
            method=client_call_details.method,
            timeout=client_call_details.timeout,
            metadata=metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
        )
        return await continuation(new_details, request)

    async def intercept_unary_stream(self, continuation, client_call_details, request):
        metadata = list(client_call_details.metadata or [])
        metadata.extend(self._auth_metadata(client_call_details.method, request))
        new_details = grpc.aio.ClientCallDetails(
            method=client_call_details.method,
            timeout=client_call_details.timeout,
            metadata=metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
        )
        return await continuation(new_details, request)


class HmacServerInterceptor(grpc.aio.ServerInterceptor):
    """Validate request-bound HMAC metadata inside deserialized RPC handlers."""

    def __init__(
        self,
        secret: str,
        n_composers: int,
        *,
        max_skew_seconds: float = _DEFAULT_MAX_SKEW_SECONDS,
    ) -> None:
        self._verifier = HmacRequestVerifier(
            secret,
            n_composers,
            max_skew_seconds=max_skew_seconds,
        )

    async def intercept_service(
        self,
        continuation: Callable,
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        handler = await continuation(handler_call_details)
        if handler is None:
            return None
        method = handler_call_details.method
        metadata = tuple(handler_call_details.invocation_metadata or ())

        async def authenticate(request, context) -> None:
            composer_id, error = self._verifier.verify(method, request, metadata)
            if error is not None:
                logger.warning("Rejected call to %s: %s", method, error)
                await context.abort(grpc.StatusCode.UNAUTHENTICATED, error)
            request_composer_id = getattr(request, "composer_id", composer_id)
            if int(request_composer_id) != composer_id:
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    "composer_id does not match authenticated identity",
                )

        if handler.unary_stream:

            async def authenticated_unary_stream(request, context):
                await authenticate(request, context)
                async for response in handler.unary_stream(request, context):
                    yield response

            return grpc.unary_stream_rpc_method_handler(
                authenticated_unary_stream,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        if handler.unary_unary:

            async def authenticated_unary_unary(request, context):
                await authenticate(request, context)
                return await handler.unary_unary(request, context)

            return grpc.unary_unary_rpc_method_handler(
                authenticated_unary_unary,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        return handler
