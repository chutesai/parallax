"""Relay-to-relay caller authentication for the backbone RPC lane.

A relay proves its identity on every relay-to-relay call by signing a small
per-call statement with its own node key (the Ed25519 key whose peer id is
listed in the run's signed relay set). The receiving relay accepts the call
only when

  * the caller's peer id is in the CURRENT signed relay set it follows
    (so a relay removed from the set, or fenced, is refused),
  * the signature verifies under that relay's key,
  * the statement names this run, this RPC method, THIS relay as audience,
    and the digest of the request it arrived with (the request message of a
    unary call; the first frame of a client stream, which carries the
    stream's header),
  * its timestamp is inside the skew window, and
  * its nonce has not been used at this relay before (single use).

So a statement observed on the wire cannot be used for another request,
another method, another relay, or a second time. A caller-set flag or header
alone is never trusted. No new cryptography: Ed25519 over a canonical CBOR
body, the same primitives the relay vouch and the admission records use.

The mechanism is selected only by a sealed run parameter: it is enforced
when the run object seals a ``relay_tier_policy``. Without one nothing is
signed, nothing is checked, and behaviour is unchanged.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict, namedtuple
from typing import Any, Callable, Iterable, Iterator, Mapping

import grpc
from nacl.signing import SigningKey

from mesh.wire import cbor, ed25519, ids

DOMAIN = b"mesh.relay_caller_auth.v1\x00"
METADATA_KEY = "x-mesh-relay-caller-auth-bin"
PEER_ID_METADATA_KEY = "x-mesh-relay-peer-id-bin"
DEFAULT_MAX_SKEW_MS = 60_000
MAX_STATEMENT_BYTES = 1024
MAX_NONCES = 262_144
_FIELDS = ("v", "run_id", "method", "caller", "audience", "ts_ms", "nonce", "request_digest", "sig")


class RelayCallerAuthError(PermissionError):
    """The caller did not prove it is a relay in the current signed relay set."""


def enforced(run_object: Mapping[str, Any] | None) -> bool:
    """Relay caller authentication is selected by the sealed relay policy only."""
    return isinstance(run_object, Mapping) and isinstance(run_object.get("relay_tier_policy"), Mapping)


def method_name(method: Any) -> str:
    """``/mesh.backbone.Backbone/RelayDeliver`` (str or bytes) -> ``RelayDeliver``."""
    if isinstance(method, (bytes, bytearray)):
        method = bytes(method).decode("utf-8", "replace")
    return str(method).rsplit("/", 1)[-1]


def request_digest(message: Any) -> bytes:
    """Digest of one protobuf request message (deterministic serialization)."""
    if message is None:
        return hashlib.sha256(b"").digest()
    if isinstance(message, (bytes, bytearray)):
        return hashlib.sha256(bytes(message)).digest()
    return hashlib.sha256(message.SerializeToString(deterministic=True)).digest()


def _body(*, run_id: str, method: str, caller: bytes, audience: bytes, ts_ms: int, nonce: bytes, digest: bytes) -> dict:
    return {
        "v": 1,
        "run_id": str(run_id),
        "method": str(method),
        "caller": bytes(caller),
        "audience": bytes(audience),
        "ts_ms": int(ts_ms),
        "nonce": bytes(nonce),
        "request_digest": bytes(digest),
    }


def sign_call(
    seed: bytes,
    *,
    run_id: str,
    method: str,
    audience: bytes,
    digest: bytes,
    now_ms: int | None = None,
    nonce: bytes | None = None,
) -> bytes:
    """One signed per-call statement (CBOR bytes) for the metadata header."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise RelayCallerAuthError("relay key seed must be 32 bytes")
    key = SigningKey(bytes(seed))
    caller = ids.peer_id(bytes(key.verify_key.encode()))
    body = _body(
        run_id=run_id,
        method=method_name(method),
        caller=caller,
        audience=audience,
        ts_ms=int(time.time() * 1000) if now_ms is None else int(now_ms),
        nonce=os.urandom(16) if nonce is None else bytes(nonce),
        digest=digest,
    )
    sig = bytes(key.sign(DOMAIN + cbor.encode(body)).signature)
    return cbor.encode({**body, "sig": sig})


def metadata_value(context: Any, key: str) -> bytes | None:
    getter = getattr(context, "invocation_metadata", None)
    if not callable(getter):
        return None
    try:
        items = getter() or ()
    except Exception:  # noqa: BLE001
        return None
    for k, v in items:
        if str(k).lower() == key:
            return bytes(v) if isinstance(v, (bytes, bytearray)) else str(v).encode("latin-1", "replace")
    return None


class RelayCallerVerifier:
    """Server side: checks a per-call statement against the live relay set.

    ``relay_keys`` returns ``{peer_id: ed25519_pubkey}`` for the relays in the
    current signed relay set (the relay runtime's accepted-head view).
    """

    def __init__(
        self,
        *,
        run_id: str,
        self_peer_id: bytes,
        relay_keys: Callable[[], Mapping[bytes, bytes]],
        max_skew_ms: int = DEFAULT_MAX_SKEW_MS,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self.run_id = str(run_id)
        self.self_peer_id = bytes(self_peer_id)
        self._relay_keys = relay_keys
        self.max_skew_ms = int(max_skew_ms)
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._nonces: OrderedDict[bytes, int] = OrderedDict()
        self._lock = threading.Lock()

    def _note_nonce(self, caller: bytes, nonce: bytes, ts_ms: int, now_ms: int) -> None:
        key = bytes(caller) + bytes(nonce)
        horizon = now_ms - 2 * self.max_skew_ms
        with self._lock:
            while self._nonces:
                k, seen_ts = next(iter(self._nonces.items()))
                if seen_ts >= horizon:
                    break
                self._nonces.popitem(last=False)
            if key in self._nonces:
                raise RelayCallerAuthError("statement already used (replay)")
            if len(self._nonces) >= MAX_NONCES:
                raise RelayCallerAuthError("replay cache full")
            self._nonces[key] = now_ms

    def verify(self, raw: bytes | None, *, method: str, digest: bytes) -> bytes:
        """Return the verified caller relay peer id or raise."""
        if not raw:
            raise RelayCallerAuthError("missing relay caller statement")
        if len(raw) > MAX_STATEMENT_BYTES:
            raise RelayCallerAuthError("relay caller statement too large")
        try:
            doc = cbor.decode(bytes(raw), max_size=MAX_STATEMENT_BYTES)
        except Exception:  # noqa: BLE001
            raise RelayCallerAuthError("malformed relay caller statement") from None
        if not isinstance(doc, dict) or set(doc) != set(_FIELDS):
            raise RelayCallerAuthError("malformed relay caller statement")
        try:
            caller = bytes(doc["caller"])
            audience = bytes(doc["audience"])
            nonce = bytes(doc["nonce"])
            got_digest = bytes(doc["request_digest"])
            sig = bytes(doc["sig"])
            ts_ms = int(doc["ts_ms"])
            body = _body(
                run_id=str(doc["run_id"]), method=str(doc["method"]), caller=caller, audience=audience,
                ts_ms=ts_ms, nonce=nonce, digest=got_digest,
            )
        except Exception:  # noqa: BLE001
            raise RelayCallerAuthError("malformed relay caller statement") from None
        if doc["v"] != 1 or len(nonce) != 16 or len(got_digest) != 32 or len(sig) != 64:
            raise RelayCallerAuthError("malformed relay caller statement")
        if body["run_id"] != self.run_id:
            raise RelayCallerAuthError("statement is for another run")
        if body["method"] != method_name(method):
            raise RelayCallerAuthError("statement is for another method")
        if audience != self.self_peer_id:
            raise RelayCallerAuthError("statement is for another relay (audience)")
        if got_digest != bytes(digest):
            raise RelayCallerAuthError("statement does not match this request")
        now_ms = int(self._clock_ms())
        if abs(now_ms - ts_ms) > self.max_skew_ms:
            raise RelayCallerAuthError("statement timestamp outside the skew window")
        try:
            keys = self._relay_keys() or {}
        except Exception:  # noqa: BLE001
            raise RelayCallerAuthError("current relay set unavailable") from None
        pub = keys.get(caller)
        if not isinstance(pub, (bytes, bytearray)) or len(pub) != 32 or ids.peer_id(bytes(pub)) != caller:
            raise RelayCallerAuthError("caller is not in the current signed relay set")
        try:
            ed25519.verify(bytes(pub), DOMAIN + cbor.encode(body), sig)
        except Exception:  # noqa: BLE001
            raise RelayCallerAuthError("invalid relay caller signature") from None
        self._note_nonce(caller, nonce, ts_ms, now_ms)
        return caller


def verifier_for_runtime(runtime: Any) -> RelayCallerVerifier | None:
    """Build the verifier from a relay runtime, or None when not enforced.

    This is the one function another lane needs: give it the relay runtime
    (``dyn_dispatcher.context.relay_runtime``); call ``verify(...)`` on the
    result with the header bytes, the RPC method name and the request digest.
    """
    ro = getattr(runtime, "ro", None)
    if runtime is None or not enforced(ro):
        return None
    node = getattr(runtime, "node", None)
    peer = getattr(node, "peer_id", None)
    keys = getattr(runtime, "_active_learner_tier_relays", None)
    if not isinstance(peer, (bytes, bytearray)) or not callable(keys):
        return None
    return RelayCallerVerifier(run_id=str(ro.get("run_id", "")), self_peer_id=bytes(peer), relay_keys=keys)


def peek_first(request_iterator: Iterable[Any]) -> tuple[Any, Iterator[Any]]:
    """First message of a request stream plus an iterator that still yields it."""
    it = iter(request_iterator)
    try:
        first = next(it)
    except StopIteration:
        return None, iter(())

    def chain() -> Iterator[Any]:
        yield first
        yield from it

    return first, chain()


_CallDetails = namedtuple("_CallDetails", ("method", "timeout", "metadata", "credentials", "wait_for_ready", "compression"))


class _ClientCallDetails(_CallDetails, grpc.ClientCallDetails):
    pass


class RelayCallerClientInterceptor(
    grpc.UnaryUnaryClientInterceptor,
    grpc.UnaryStreamClientInterceptor,
    grpc.StreamUnaryClientInterceptor,
    grpc.StreamStreamClientInterceptor,
):
    """Client side: signs every call made on a relay-to-relay channel.

    ``signer`` returns ``(seed, run_id)`` or None (then the call passes through
    unsigned). ``audience`` returns the peer relay's peer id for this channel
    or None when it is not known (then the call passes through unsigned and
    the peer refuses it).
    """

    def __init__(
        self,
        *,
        signer: Callable[[], tuple[bytes, str] | None],
        audience: Callable[[], bytes | None],
    ) -> None:
        self._signer = signer
        self._audience = audience

    def _details(self, details: Any, message: Any) -> Any:
        try:
            signer = self._signer()
            audience = self._audience() if signer is not None else None
        except Exception:  # noqa: BLE001
            signer, audience = None, None
        if signer is None or audience is None:
            return details
        seed, run_id = signer
        statement = sign_call(
            seed, run_id=run_id, method=details.method, audience=audience, digest=request_digest(message),
        )
        md = [(k, v) for k, v in (details.metadata or ()) if str(k).lower() != METADATA_KEY]
        md.append((METADATA_KEY, statement))
        return _ClientCallDetails(
            details.method, details.timeout, md, details.credentials,
            getattr(details, "wait_for_ready", None), getattr(details, "compression", None),
        )

    def intercept_unary_unary(self, continuation, client_call_details, request):
        return continuation(self._details(client_call_details, request), request)

    def intercept_unary_stream(self, continuation, client_call_details, request):
        return continuation(self._details(client_call_details, request), request)

    def intercept_stream_unary(self, continuation, client_call_details, request_iterator):
        first, chained = peek_first(request_iterator)
        return continuation(self._details(client_call_details, first), chained)

    def intercept_stream_stream(self, continuation, client_call_details, request_iterator):
        first, chained = peek_first(request_iterator)
        return continuation(self._details(client_call_details, first), chained)
