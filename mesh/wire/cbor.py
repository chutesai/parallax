"""Canonical CBOR profile of CONTRACTS.md B1.2 (RFC 8949 §4.2.1 core deterministic).

One encoding for every signed-document and quorum-value. The decoder is the
schema-free generic checker of B1.2.11: it accepts any document whose bytes obey
B1.2.1-B1.2.7 and rejects everything else with a classified error.

Python value model:
    int (uint / nint), bytes (bstr), str (tstr), bool, list (array), dict (map, str keys).
There is no float, no None, no tag. ``f64be`` values travel as 8-byte bstr (B1.6).
"""

from __future__ import annotations

import hashlib
import math
import struct
from threading import get_ident
from contextlib import contextmanager
from contextvars import ContextVar
from collections import OrderedDict
from functools import lru_cache
from typing import Any, BinaryIO

try:
    from cbor2 import dumps as _native_dumps
    from cbor2 import loads as _native_loads
except ImportError:
    _native_dumps = None
    _native_loads = None

MAX_DEPTH = 8
UINT64_MAX = (1 << 64) - 1
from ._cbor_native import container_encoder
_native_container_encode = container_encoder(MAX_DEPTH)
_ONE_BYTE = tuple(bytes([n]) for n in range(256))
_decode_request = ContextVar('canonical_cbor_request', default=None)
_bulk_decode_request = ContextVar('canonical_cbor_bulk_request', default=None)
_SMALL_CONTROL_BYTES=256<<10
_CONTROL_TREE_RESERVE=1<<20


@contextmanager
def decoding_scope():
    """Reuse pure decoding of identical bytes only within one original request.

    Canonical failures never enter the cache. Each use has its own detached
    value, original size check and re-encoding equality. This caches no schema,
    signature or live authority result; callers still run all such checks.
    Bounds affect only reuse, never acceptance of an otherwise valid document.
    """
    if _decode_request.get() is not None:
        yield
        return
    from mesh.wire import ids
    token = _decode_request.set([OrderedDict(), 0, 0])
    try:
        with ids.digesting_scope():
            yield
    finally:
        _decode_request.reset(token)


@contextmanager
def bulk_decoding_scope():
    """Share bulk component parsing within one physical CPU operation.

    Large canonical inputs have a separate 32 MiB allowance. Every use
    detaches its own value and compares the full canonical encoding again.
    """
    scope = _bulk_decode_request.get()
    if scope is not None and scope[0] == get_ident():
        yield
        return
    token = _bulk_decode_request.set((get_ident(), [OrderedDict(), 0, 0]))
    try:
        with decoding_scope():
            yield
    finally:
        _bulk_decode_request.reset(token)


def _detached_profile_value(value):
    if type(value) in (list, dict):
        clone = getattr(_native_container_encode, 'copy_profile', None)
        if clone is not None:
            copied = clone(value)
            if copied is not None:
                return copied
    return _copy_profile_python(value)


def _copy_profile_python(value):
    # Only the decoder's private canonical tree enters here: exact built-in
    # lists/maps and immutable bytes/text/integers/bools. General deepcopy's
    # object protocols and cycle memo are unnecessary for this bounded tree.
    # Every caller still gets distinct mutable containers; decode keeps its
    # original size/profile checks and re-encoding equality on EVERY use.
    kind=type(value)
    if kind is dict:return {key:_copy_profile_python(item) for key,item in value.items()}
    if kind is list:return [_copy_profile_python(item) for item in value]
    return value


class CanonicalError(ValueError):
    """Bytes or a value violate the B1.2 profile.

    ``status`` is the DynStatus name the violation maps to (B6.3.1 precedence is the
    caller's job): ``BAD_CANONICAL`` for byte-level violations, ``SIZE_LIMIT`` for
    size caps, ``RECORD_REJECTED`` for set-order/duplicate-element violations.
    """

    def __init__(self, message: str, status: str = "BAD_CANONICAL"):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

def _head(major: int, arg: int) -> bytes:
    if arg < 0:
        raise CanonicalError("negative length/argument")
    if arg < 24:
        return _ONE_BYTE[(major << 5) | arg]
    if arg <= 0xFF:
        return bytes([(major << 5) | 24, arg])
    if arg <= 0xFFFF:
        return bytes([(major << 5) | 25]) + arg.to_bytes(2, "big")
    if arg <= 0xFFFFFFFF:
        return bytes([(major << 5) | 26]) + arg.to_bytes(4, "big")
    if arg <= UINT64_MAX:
        return bytes([(major << 5) | 27]) + arg.to_bytes(8, "big")
    raise CanonicalError("integer exceeds uint64")


def _text(value: str) -> bytes:
    try:
        b = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise CanonicalError(f"text is not valid UTF-8: {exc}") from None
    return _head(3, len(b)) + b


@lru_cache(maxsize=4096)
def _short_key(value: str) -> bytes:
    # Only exact immutable str keys of at most 128 code points enter this
    # bounded scalar encoding cache. It contains no documents or validation,
    # signature, freshness, lease, fence or authorization results.
    return _text(value)


class _StreamOutput:
    """The two bytearray operations used by the strict encoder."""

    def __init__(self, stream: BinaryIO):
        self.stream = stream

    def __iadd__(self, data: bytes):
        if self.stream.write(data) != len(data):
            raise OSError("incomplete canonical CBOR write")
        return self

    def append(self, byte: int) -> None:
        self += _ONE_BYTE[byte]


def dump(value: Any, stream: BinaryIO) -> None:
    """Write deterministic CBOR directly to a buffered binary stream."""
    _enc(value, 0, _StreamOutput(stream))


class _DigestWriter:
    def __init__(self):
        self.hash = hashlib.sha256()

    def write(self, chunk: bytes) -> int:
        self.hash.update(chunk)
        return len(chunk)


def encoded_sha256(value: Any) -> bytes:
    """Hash the complete canonical encoding as the encoder emits it."""
    writer = _DigestWriter()
    _enc(value, 0, _StreamOutput(writer))
    return writer.hash.digest()


def _enc(value: Any, depth: int, out: bytearray | _StreamOutput) -> None:
    # bool before int: bool is an int subclass.
    if value is True:
        out.append(0xF5)
        return
    if value is False:
        out.append(0xF4)
        return
    if value is None:
        raise CanonicalError("null is not in the profile (B1.2.3); omit the key")
    if isinstance(value, int):
        if value >= 0:
            out += _head(0, value)
        else:
            out += _head(1, -1 - value)
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        b = bytes(value)
        out += _head(2, len(b))
        out += b
        return
    if isinstance(value, str):
        try:
            b = value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:  # lone surrogate
            raise CanonicalError(f"text is not valid UTF-8: {exc}") from None
        out += _head(3, len(b))
        out += b
        return
    if isinstance(value, float):
        raise CanonicalError("floating point is not in the profile; use f64be (B1.6)")
    if isinstance(value, (list, tuple)):
        if depth + 1 > MAX_DEPTH:
            raise CanonicalError("nesting depth exceeds 8")
        out += _head(4, len(value))
        for item in value:
            _enc(item, depth + 1, out)
        return
    if isinstance(value, dict):
        if depth + 1 > MAX_DEPTH:
            raise CanonicalError("nesting depth exceeds 8")
        items = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise CanonicalError("map keys must be text strings (B1.2.4)")
            # A key is already known to be a scalar text string; avoid a
            # recursive generic encoder and temporary bytearray for every
            # repeated field in a fully revalidated source snapshot.
            kb = _short_key(k) if type(k) is str and len(k) <= 128 else _text(k)
            items.append((kb, v))
        items.sort(key=lambda kv: kv[0])
        for i in range(1, len(items)):
            if items[i][0] == items[i - 1][0]:
                raise CanonicalError("duplicate map key")
        out += _head(5, len(items))
        for kb, v in items:
            out += kb
            _enc(v, depth + 1, out)
        return
    raise CanonicalError(f"type {type(value).__name__} is not encodable under the profile")


def encode(value: Any, *, max_size: int | None = None) -> bytes:
    """Deterministic encoding of ``value``. Maps are key-sorted by encoded key bytes."""
    # The optional encoder walks exact builtins and performs every profile
    # check afresh. Unsupported domains/errors use the original implementation;
    # no caller object, encoded value or successful validation is cached.
    if _native_container_encode is not None and type(value) in (dict,list):
        try:raw=_native_container_encode(value)
        except Exception:raw=None
        if type(raw) is bytes:
            if max_size is not None and len(raw)>max_size:
                raise CanonicalError(f"encoded size {len(raw)} exceeds {max_size}", "SIZE_LIMIT")
            return raw
    out = bytearray()
    _enc(value, 0, out)
    if max_size is not None and len(out) > max_size:
        raise CanonicalError(f"encoded size {len(out)} exceeds {max_size}", "SIZE_LIMIT")
    return bytes(out)


def check_encoded_size(value: Any, max_size: int) -> None:
    """Check the entire canonical encoding against a sealed record's byte cap."""
    measure = getattr(_native_container_encode, 'encoded_size', None)
    if measure is not None and type(value) in (dict, list):
        try:
            size = measure(value)
        except Exception:
            size = None
        if type(size) is int and size >= 0:
            if size > max_size:
                raise CanonicalError(f"encoded size {size} exceeds {max_size}", "SIZE_LIMIT")
            return
    encode(value, max_size=max_size)


def _encode_profile(value):
    """Reconstruct private trees already built within the canonical profile.

    The strict decoder and typed codec construct exact built-in values and
    retain their original input checks. This replaces encoding math only;
    public encode still checks arbitrary caller values with _enc. The decoder
    still compares these reconstructed bytes on every use, including reuse.
    """
    # Use the same manifest-covered exact-builtin arithmetic as public
    # encoding. Reconstruct on EVERY invocation; the caller still compares
    # the complete result with its original bytes, including cache hits.
    if _native_container_encode is not None and type(value) in (dict,list):
        try:raw=_native_container_encode(value)
        except Exception:raw=None
        if type(raw) is bytes:return raw
    if _native_dumps is None:
        return encode(value)
    return _native_dumps(value,canonical=True,value_sharing=False,
        string_referencing=False,indefinite_containers=False)


_original_profile_encoder = _encode_profile


def _matches_encoded_item(value, buf, pos, depth):
    """Exact canonical CBOR comparison against bytes without copying.

    Uses ``bytes.startswith(..., pos)`` (C ``memcmp``) instead of
    ``memoryview`` slice equality, which in CPython iterates byte-by-byte.
    """
    if depth > MAX_DEPTH:
        return -1
    t = type(value)
    n = len(buf)
    if t is bool:
        b = 0xF5 if value else 0xF4
        return pos + 1 if pos < n and buf[pos] == b else -1
    if t is int:
        if value >= 0:
            if value > UINT64_MAX:
                return -1
            hdr = _head(0, value)
        else:
            mag = -1 - value
            if mag > UINT64_MAX:
                return -1
            hdr = _head(1, mag)
        end = pos + len(hdr)
        return end if end <= n and buf.startswith(hdr, pos) else -1
    if t is bytes:
        hdr = _head(2, len(value))
        end = pos + len(hdr)
        if end + len(value) > n or not buf.startswith(hdr, pos):
            return -1
        pos = end
        if not buf.startswith(value, pos):
            return -1
        return pos + len(value)
    if t is str:
        raw = value.encode("utf-8")
        hdr = _head(3, len(raw))
        end = pos + len(hdr)
        if end + len(raw) > n or not buf.startswith(hdr, pos):
            return -1
        pos = end
        if not buf.startswith(raw, pos):
            return -1
        return pos + len(raw)
    if t is list:
        if depth + 1 > MAX_DEPTH:
            return -1
        hdr = _head(4, len(value))
        end = pos + len(hdr)
        if end > n or not buf.startswith(hdr, pos):
            return -1
        pos = end
        for item in value:
            pos = _matches_encoded_item(item, buf, pos, depth + 1)
            if pos < 0:
                return -1
        return pos
    if t is dict:
        if depth + 1 > MAX_DEPTH:
            return -1
        hdr = _head(5, len(value))
        end = pos + len(hdr)
        if end > n or not buf.startswith(hdr, pos):
            return -1
        pos = end
        keyed = []
        for k, v in value.items():
            if type(k) is not str:
                return -1
            kb = k.encode("utf-8")
            keyed.append((_head(3, len(kb)) + kb, v))
        keyed.sort(key=lambda pair: pair[0])
        for kenc, v in keyed:
            kend = pos + len(kenc)
            if kend > n or not buf.startswith(kenc, pos):
                return -1
            pos = _matches_encoded_item(v, buf, kend, depth + 1)
            if pos < 0:
                return -1
        return pos
    return -1


def _profile_equal(value,data,*,strict=False):
    # The package helper performs the SAME complete encoding/equality walk,
    # without returning an unused Python copy. No comparison is cached.
    # Preserve the original inverse seam when callers install a local wrapper.
    if (strict or _encode_profile is _original_profile_encoder) and _native_container_encode is not None:
        compare=getattr(_native_container_encode,'matches',None)
        if callable(compare):
            try:result=compare(value,data)
            except Exception:result=None
            if type(result) is bool:return result
    if strict:return _native_container_encode(value)==data
    if _encode_profile is _original_profile_encoder and len(data) > 1048576:
        buf = data if type(data) is bytes else bytes(data)
        return _matches_encoded_item(value, buf, 0, 0) == len(buf)
    return _encode_profile(value)==data


# ---------------------------------------------------------------------------
# Strict decoder (generic checker)
# ---------------------------------------------------------------------------

class _Reader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.buf):
            raise CanonicalError("truncated CBOR item")
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def head(self) -> tuple[int, int, int]:
        start = self.pos
        if start >= len(self.buf):
            raise CanonicalError("truncated CBOR item")
        ib = self.buf[start]
        self.pos = start + 1
        major, info = ib >> 5, ib & 0x1F
        if major == 7:
            return major, info, start
        if info < 24:
            return major, info, start
        if info == 31:
            raise CanonicalError("indefinite length is not in the profile (B1.2.1)")
        if info > 27:
            raise CanonicalError("reserved additional-information value")
        n = 1 << (info - 24)
        arg = int.from_bytes(self.take(n), "big")
        floor = (24, 0x100, 0x10000, 0x100000000)[info - 24]
        if arg < floor:
            raise CanonicalError("non-shortest integer/length encoding (B1.2.2)")
        return major, arg, start


def _dec(r: _Reader, depth: int) -> Any:
    major, arg, start = r.head()
    if major == 0:
        return arg
    if major == 1:
        return -1 - arg
    if major == 2:
        return r.take(arg)
    if major == 3:
        raw = r.take(arg)
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise CanonicalError(f"invalid UTF-8 text: {exc}") from None
    if major == 4:
        if depth + 1 > MAX_DEPTH:
            raise CanonicalError("nesting depth exceeds 8")
        return [_dec(r, depth + 1) for _ in range(arg)]
    if major == 5:
        if depth + 1 > MAX_DEPTH:
            raise CanonicalError("nesting depth exceeds 8")
        out: dict[str, Any] = {}
        prev_key: bytes | None = None
        for _ in range(arg):
            kstart = r.pos
            kmajor = r.buf[kstart] >> 5 if kstart < len(r.buf) else None
            if kmajor != 3:
                raise CanonicalError("map key is not a text string (B1.2.4)")
            key = _dec(r, depth + 1)
            kbytes = r.buf[kstart:r.pos]
            if prev_key is not None:
                if kbytes == prev_key:
                    raise CanonicalError("duplicate map key (B1.2.4)")
                if kbytes < prev_key:
                    raise CanonicalError("map keys out of deterministic order (B1.2.4)")
            prev_key = kbytes
            out[key] = _dec(r, depth + 1)
        return out
    if major == 6:
        raise CanonicalError("CBOR tags are not in the profile (B1.2.3)")
    # major 7
    if arg == 20:
        return False
    if arg == 21:
        return True
    if arg in (25, 26, 27):
        raise CanonicalError("floating point is not in the profile (B1.2.3)")
    if arg == 22:
        raise CanonicalError("null is not in the profile (B1.2.3)")
    raise CanonicalError("simple value not in the profile (B1.2.3)")


def _compiled_profile(data):
    """Parse containers with compiled math, guarded by the EXACT wire profile.

    The package-covered encoder accepts only exact profile builtins, text
    map keys, uint64 arguments and depth <= 8. Its reconstructed bytes must
    equal the ENTIRE original input. Thus tags, duplicate/unsorted keys,
    non-shortest forms, trailing bytes and every other profile extension
    cannot enter the successful domain. Failure falls back to the original
    parser, preserving its error classification and precedence.
    """
    if (_native_loads is None or _native_container_encode is None
            or not data or data[0] >> 5 not in (4,5)):
        return None
    try:
        value=_native_loads(data,max_depth=MAX_DEPTH,allow_indefinite=False,
            allow_duplicate_keys=False,strict_hashable_types=True,str_errors='strict')
        if _profile_equal(value,data,strict=True):
            return (value,)
    except Exception:
        pass  # Optional math cannot replace the original refusal boundary.
    return None


def decode(data: bytes, *, max_size: int | None = None) -> Any:
    """Decode one complete canonical item. Trailing bytes, any profile violation -> error."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise CanonicalError("input must be bytes")
    data = bytes(data)
    if max_size is not None and len(data) > max_size:
        raise CanonicalError(f"document size {len(data)} exceeds {max_size}", "SIZE_LIMIT")
    cache_limit = 2 << 20
    scope = _decode_request.get() if len(data) <= cache_limit else None
    if cache_limit < len(data) <= 16 << 20:
        bulk = _bulk_decode_request.get()
        scope = bulk[1] if bulk is not None and bulk[0] == get_ident() else None
        cache_limit = 32 << 20
    if scope is not None and data in scope[0]:
        scope[0].move_to_end(data)
        value = _detached_profile_value(scope[0][data])
        if not _profile_equal(value,data):
            raise CanonicalError("re-encode inequality")
        return value
    compiled=_compiled_profile(data)
    if compiled is None:
        r = _Reader(data)
        value = _dec(r, 0)
        if r.pos != len(data):
            raise CanonicalError("trailing bytes after the CBOR item")
    else:
        value=compiled[0]
    # Belt and braces: the generic check is decode + re-encode equality (B1.2.11).
    if not _profile_equal(value,data):
        raise CanonicalError("re-encode inequality")
    if scope is not None and len(data) <= cache_limit:
        # Each cache retains only canonical trees within its own byte bound. A combined source
        # has more rows than the old 256-entry capacity; allow 2048 small trees
        # and replace older entries rather than pinning only its early rows.
        # Only canonical private trees are replaced; no validation or authority
        # verdict is retained, and every use still re-encodes its detached copy.
        while scope[0] and (len(scope[0]) >= 2048 or scope[1] + len(data) > cache_limit):
            old=next(iter(scope[0]))
            if (len(data)>_SMALL_CONTROL_BYTES and len(old)<=_SMALL_CONTROL_BYTES
                    and scope[2]<=_CONTROL_TREE_RESERVE):
                # A full-state page stream must not sweep away the bounded
                # small control documents used by every full source check.
                # This changes only eviction within the SAME original caps;
                # canonical re-encoding/schema/signature/live checks repeat.
                old=next((raw for raw in scope[0] if len(raw)>_SMALL_CONTROL_BYTES),old)
            del scope[0][old]
            scope[1]-=len(old)
            if len(old)<=_SMALL_CONTROL_BYTES:scope[2]-=len(old)
        scope[0][data] = _detached_profile_value(value)
        scope[1] += len(data)
        if len(data)<=_SMALL_CONTROL_BYTES:scope[2]+=len(data)
    return value


def check(data: bytes, *, max_size: int | None = None) -> None:
    """Schema-free generic checker (B1.2.11)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise CanonicalError("input must be bytes")
    data=bytes(data)
    if max_size is not None and len(data)>max_size:
        raise CanonicalError(f"document size {len(data)} exceeds {max_size}", "SIZE_LIMIT")
    from mesh.native import native_kernels_enabled
    if native_kernels_enabled(kernel="wire_auth"):
        from mesh.native.wire_auth import cbor_check_code
        if cbor_check_code(data, max_depth=MAX_DEPTH) == 0:
            return
    scope=_decode_request.get() if len(data) <= 2 << 20 else None
    if scope is not None and data in scope[0]:
        scope[0].move_to_end(data)
        # The canonical tree is private to this original bounded request.
        # A checker returns no caller value, so it needs no detached copy.
        # Repeat the complete original re-encode comparison on EVERY use.
        if not _profile_equal(scope[0][data],data):
            raise CanonicalError("re-encode inequality")
        return
    decode(data, max_size=max_size)


# ---------------------------------------------------------------------------
# Ordered-array helpers (B1.2.8 / B1.2.12). The encoder never sorts arrays.
# ---------------------------------------------------------------------------

def check_set(elements: list) -> None:
    """``set``: sorted by each element's full encoding, equal encodings rejected."""
    encs = [encode(e) for e in elements]
    for i in range(1, len(encs)):
        if encs[i] == encs[i - 1]:
            raise CanonicalError("duplicate set element (B1.2.8)", "RECORD_REJECTED")
        if encs[i] < encs[i - 1]:
            raise CanonicalError("set not in encoded-element order (B1.2.8)", "RECORD_REJECTED")


def iarray_key(element: dict, fields: tuple[str, ...]) -> bytes:
    def encoded(value):
        # Reuse only the existing bounded exact-text encoding math. Mutable
        # and subclass values still traverse their original public encoder.
        return _short_key(value) if type(value) is str and len(value)<=128 else encode(value)
    return b"".join(encoded(element[f]) for f in fields)


_original_iarray_key = iarray_key


def check_iarray(elements: list, fields: tuple[str, ...], *, effect: bool = False) -> None:
    """``iarray(<fields>)``: sorted by concatenated projection encodings, equal projections rejected."""
    status = "PAYLOAD_FORK" if effect else "RECORD_REJECTED"
    # Perform ALL projection encodings/comparisons inside the package math
    # helper on EVERY call; retain no key, order verdict or mutable input.
    # Unsupported values and older ABI libraries keep the original path.
    projection=getattr(_native_container_encode,'iarray',None)
    if iarray_key is _original_iarray_key and callable(projection):
        try:result=projection(elements,fields)
        except Exception:result=None
        if type(result) is int:
            if result==0:return
            if result==1:raise CanonicalError("iarray element lacks a projection field", "RECORD_REJECTED")
            if result==2:raise CanonicalError("duplicate iarray projection (B1.2.12)", status)
            if result==3:raise CanonicalError("iarray not in projection order (B1.2.12)", "RECORD_REJECTED")
    keys = []
    for e in elements:
        if not isinstance(e, dict) or any(f not in e for f in fields):
            raise CanonicalError("iarray element lacks a projection field", "RECORD_REJECTED")
        keys.append(iarray_key(e, fields))
    for i in range(1, len(keys)):
        if keys[i] == keys[i - 1]:
            raise CanonicalError("duplicate iarray projection (B1.2.12)", status)
        if keys[i] < keys[i - 1]:
            raise CanonicalError("iarray not in projection order (B1.2.12)", "RECORD_REJECTED")


def sorted_set(elements: list) -> list:
    """Caller-side helper to build a valid ``set`` (sorts and rejects duplicates)."""
    out = sorted(elements, key=encode)
    check_set(out)
    return out


def sorted_iarray(elements: list, fields: tuple[str, ...]) -> list:
    out = sorted(elements, key=lambda e: iarray_key(e, fields))
    check_iarray(out, fields)
    return out


# ---------------------------------------------------------------------------
# f64be (B1.6)
# ---------------------------------------------------------------------------

def f64be(x: float) -> bytes:
    x = float(x)
    if not math.isfinite(x):
        raise CanonicalError("non-finite f64be", "RECORD_REJECTED")
    b = struct.pack(">d", x)
    if b == b"\x80" + b"\x00" * 7:
        raise CanonicalError("negative zero f64be", "RECORD_REJECTED")
    return b


def from_f64be(b: bytes) -> float:
    if not isinstance(b, (bytes, bytearray)) or len(b) != 8:
        raise CanonicalError("f64be must be 8 bytes", "RECORD_REJECTED")
    if bytes(b) == b"\x80" + b"\x00" * 7:
        raise CanonicalError("negative zero f64be", "RECORD_REJECTED")
    x = struct.unpack(">d", bytes(b))[0]
    if not math.isfinite(x):
        raise CanonicalError("non-finite f64be", "RECORD_REJECTED")
    return x
