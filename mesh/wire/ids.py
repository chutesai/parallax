"""Content ids and key-derived identifiers (CONTRACTS.md B1.5, B1.7)."""

from __future__ import annotations

import base64
import hashlib
import re
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

CID_PREFIX = b"\x01\x55\x12\x20"  # CIDv1, raw (0x55), sha2-256 multihash, 32-byte digest
KID_PREFIX = b"\x12\x20"
PEER_ID_PREFIX = b"\x00\x24\x08\x01\x12\x20"  # identity multihash of protobuf Ed25519 pubkey

_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


_digest_request = ContextVar('immutable_page_digests', default=None)
_SMALL_DIGEST_BYTES = 512 << 10
_CONTROL_DIGEST_RESERVE = 4 << 20


@contextmanager
def digesting_scope():
    """Bound pure immutable-byte calculations to one original request/thread.

    This stores no expected digest, check result, signature or authority. Each
    caller still compares the actual digest with its own original input. Small
    scalars and oversized blobs are calculated directly; at most 256 pages and
    32 MiB are retained. Within those SAME bounds, up to 4 MiB of small control
    documents survive a stream of larger state pages. A copied context on another
    thread never shares the mutable bookkeeping or cached data.
    """
    if _digest_request.get() is not None:
        yield
        return
    token = _digest_request.set([OrderedDict(), 0, threading.get_ident(), 0])
    try:
        yield
    finally:
        _digest_request.reset(token)


_component_digests = ContextVar('component_digests', default=None)


@contextmanager
def component_digest_scope():
    """Share SHA-256 arithmetic on the physical components of one operation."""
    current = _component_digests.get()
    thread = threading.get_ident()
    if current is not None and current[0] == thread:
        yield
        return

    # Four exact byte strings of at most 16 MiB. Keep them independent of
    # the page/control cache so a single component cannot evict its sources.
    @lru_cache(maxsize=4)
    def digest(component):
        return hashlib.sha256(component).digest()

    last_state = []
    token = _component_digests.set((thread, digest, last_state))
    try:
        with digesting_scope():
            yield
    finally:
        _component_digests.reset(token)
        digest.cache_clear()
        last_state.clear()


def sha256(data: bytes) -> bytes:
    data = bytes(data)  # Mutable buffers bind their current bytes on EACH call.
    if 16 << 20 < len(data) <= 32 << 20:
        components = _component_digests.get()
        if components is not None and components[0] == threading.get_ident():
            # Page assembly and canonical block decoding consume the same
            # immutable buffer. Keep just this one complete state per call.
            last = components[2]
            if last and last[0] is data:
                return last[1]
            digest = hashlib.sha256(data).digest()
            last[:] = [data, digest]
            return digest
    if 1 << 20 < len(data) <= 16 << 20:
        components = _component_digests.get()
        if components is not None and components[0] == threading.get_ident():
            return components[1](data)
    scope = _digest_request.get() if 4096 <= len(data) <= 1 << 20 else None
    if scope is None or scope[2] != threading.get_ident():
        return hashlib.sha256(data).digest()
    pages = scope[0]
    previous = pages.get(data)
    if previous is not None:
        pages.move_to_end(data)
        return previous
    digest = hashlib.sha256(data).digest()
    while pages and (len(pages) >= 256 or scope[1] + len(data) > 32 << 20):
        page = next(iter(pages))
        if (len(data) > _SMALL_DIGEST_BYTES and len(page) <= _SMALL_DIGEST_BYTES
                and scope[3] <= _CONTROL_DIGEST_RESERVE):
            # Prefer an older large page over the bounded small control cut.
            # A full all-small cache still evicts normally: the original item
            # and byte limits are never exceeded, even by a one-off stream.
            page = next((raw for raw in pages if len(raw) > _SMALL_DIGEST_BYTES), page)
        del pages[page]
        scope[1] -= len(page)
        if len(page) <= _SMALL_DIGEST_BYTES: scope[3] -= len(page)
    pages[data] = digest
    scope[1] += len(data)
    if len(data) <= _SMALL_DIGEST_BYTES: scope[3] += len(data)
    return digest


def cid(data: bytes) -> bytes:
    """CIDv1 binary of ``data`` (36 bytes)."""
    return CID_PREFIX + sha256(data)


def cid_text(c: bytes) -> str:
    """Multibase base32 lower, no padding, prefix ``b`` (logs/debug only)."""
    if len(c) != 36 or not c.startswith(CID_PREFIX):
        raise ValueError("not a B1.5 CID")
    return "b" + base64.b32encode(c).decode("ascii").lower().rstrip("=")


def is_cid(c: object) -> bool:
    return isinstance(c, (bytes, bytearray)) and len(c) == 36 and bytes(c).startswith(CID_PREFIX)


def kid(pubkey: bytes) -> bytes:
    """Key id: ``0x12 0x20 || SHA-256(raw 32-byte Ed25519 public key)`` (34 bytes)."""
    if len(pubkey) != 32:
        raise ValueError("Ed25519 public key must be 32 bytes")
    return KID_PREFIX + sha256(pubkey)


def is_kid(k: object) -> bool:
    return isinstance(k, (bytes, bytearray)) and len(k) == 34 and bytes(k).startswith(KID_PREFIX)


def peer_id(pubkey: bytes) -> bytes:
    """Binary libp2p PeerId for an Ed25519 key (identity multihash of the protobuf key)."""
    if len(pubkey) != 32:
        raise ValueError("Ed25519 public key must be 32 bytes")
    return PEER_ID_PREFIX + bytes(pubkey)


def pubkey_from_peer_id(pid: bytes) -> bytes:
    pid = bytes(pid)
    if len(pid) != 38 or not pid.startswith(PEER_ID_PREFIX):
        raise ValueError("not an Ed25519 identity-multihash PeerId")
    return pid[len(PEER_ID_PREFIX):]


def participant_id(pubkey: bytes) -> str:
    """``hex(SHA-256(raw node public key))``, 64 lowercase hex chars."""
    if len(pubkey) != 32:
        raise ValueError("Ed25519 public key must be 32 bytes")
    return sha256(pubkey).hex()


def is_hex32(s: object) -> bool:
    return isinstance(s, str) and _HEX32.fullmatch(s) is not None


def is_hex64(s: object) -> bool:
    return isinstance(s, str) and _HEX64.fullmatch(s) is not None
