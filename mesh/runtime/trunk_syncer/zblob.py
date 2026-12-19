"""Compressed publication container (sealed ``legacy_trunk_home.publication_zstd_level``).

A published trunk blob (the standard 4-bit blob or the exact delta of
``exact_delta.py``) passed through zstd, when that is smaller:

    "MTZB" | u8 version = 1 | u8 codec = 1 (zstd) | 2 zero bytes |
    u64 raw_len            length of the blob inside (little endian)
    one zstd frame whose header declares a content size equal to raw_len

The container IS the published blob: its content id is the ``blob_cid`` of
the home-signed record, relays store and serve it unchanged, and
``install.install`` unwraps it. What is inside is checked the way it always
was: the learner recomputes the digest of the state it gets from the install
and compares it with the digest in the signed record, so wrong bytes are
never installed whatever the container says.

The decompressor runs on bytes from the network. It is bounded before
anything is allocated: ``raw_len`` must not exceed ``max_raw_bytes(numel)``
of the fragment the caller is installing into, the zstd frame header must
declare exactly ``raw_len``, and the output buffer is ``raw_len`` bytes (a
frame that expands further is an error of the decompressor, not memory).

zstd output differs between library versions and bindings, so a replay does
NOT rebuild the container. A record published this way carries the content
id of the blob inside (``pub.zin0`` .. ``pub.zin7``, eight 32-bit words) and
a replay compares the blob it rebuilds with that (``syncer.py``).

Pinned library (sealed ``legacy_trunk_home.publication_zstd_library``,
``"<binding>:<libzstd version>"``, for example ``"zstandard:1.6.0"``). Without
it the bytes of a container depend on what the publishing host has: one
binding writes a frame checksum and another none, and two library versions
compress the same blob to different lengths, so two homes of one run give the
same delta two content ids. With the key sealed a home publishes only through
that binding at that library version (``check_library`` refuses any other,
at the home's start and at every ``wrap``), and the frame is written one way:
content size declared, no checksum, no dictionary id.
"""

from __future__ import annotations

import hashlib
import re
import struct

__all__ = [
    "LIBRARY_KEY", "MAGIC", "ZBlobError", "ZBlobLibraryError", "check_library", "inner_cid_of_stats",
    "inner_cid_words", "is_zblob", "library_identity", "max_raw_bytes", "raw_len", "unwrap",
    "validate_library", "wrap",
]

LIBRARY_KEY = "publication_zstd_library"
BINDINGS = ("zstandard", "compression.zstd", "ctypes-libzstd")
_LIBRARY_RE = re.compile(r"^(zstandard|compression\.zstd|ctypes-libzstd):(\d{1,3}\.\d{1,3}\.\d{1,3})$")

MAGIC = b"MTZB"
_VERSION = 1
_CODEC_ZSTD = 1
_HEAD = struct.Struct("<4sBB2xQ")
_ZSTD_MAGIC = 0xFD2FB528
MIN_LEVEL, MAX_LEVEL = 1, 19
INNER_CID_STATS = tuple(f"zin{i}" for i in range(8))


class ZBlobError(ValueError):
    """The blob is not a well-formed compressed publication for this fragment."""


def is_zblob(blob: bytes) -> bool:
    return bytes(blob[:4]) == MAGIC


def max_raw_bytes(numel: int) -> int:
    """The largest blob a fragment of ``numel`` parameters can be published as: 8 bytes per parameter
    (a router snapshot with its quantile lane is the largest form, 8; the standard blob is 0.5 and
    an exact delta at most 8) plus room for headers and contributor lists."""
    return 8 * int(numel) + 65536


def _frame_content_size(frame: bytes) -> int:
    """The content size a zstd frame header declares; ZBlobError when it declares none (RFC 8878
    section 3.1.1). Read here so the bound holds whatever zstd binding is installed."""
    if len(frame) < 6:
        raise ZBlobError("truncated zstd frame")
    if int.from_bytes(frame[:4], "little") != _ZSTD_MAGIC:
        raise ZBlobError("not a zstd frame")
    fhd = frame[4]
    fcs_flag, single_segment, dict_flag = fhd >> 6, (fhd >> 5) & 1, fhd & 3
    if fhd & 0x08:
        raise ZBlobError("reserved zstd frame header bit set")
    off = 5 + (0 if single_segment else 1) + (0, 1, 2, 4)[dict_flag]
    size = (1 if single_segment else 0, 2, 4, 8)[fcs_flag]
    if size == 0:
        raise ZBlobError("the zstd frame declares no content size")
    if len(frame) < off + size:
        raise ZBlobError("truncated zstd frame header")
    value = int.from_bytes(frame[off:off + size], "little")
    return value + 256 if size == 2 else value


def raw_len(blob: bytes) -> int:
    """The declared length of the blob inside (header read only)."""
    if len(blob) < _HEAD.size:
        raise ZBlobError("truncated header")
    magic, version, codec, n = _HEAD.unpack_from(bytes(blob[:_HEAD.size]), 0)
    if magic != MAGIC or version != _VERSION or codec != _CODEC_ZSTD or bytes(blob[6:8]) != b"\x00\x00":
        raise ZBlobError("not a compressed publication of a known version")
    return int(n)


class ZBlobLibraryError(RuntimeError):
    """This host cannot publish compressed for the run: its zstd is not the sealed one."""


def validate_library(value) -> str:
    """The sealed ``publication_zstd_library`` value, checked: ``"<binding>:<X.Y.Z>"``."""
    if not isinstance(value, str) or not _LIBRARY_RE.match(value):
        raise ValueError(
            f"{LIBRARY_KEY} must be '<binding>:<libzstd version X.Y.Z>' with a binding of {BINDINGS}, got {value!r}")
    return value


def library_identity() -> str:
    """``"<binding>:<libzstd version>"`` of the zstd this process compresses with."""
    from mesh.data import canon_zstd

    binding = canon_zstd.backend_name()
    if binding == "zstandard":
        import zstandard
        version = ".".join(str(int(x)) for x in zstandard.ZSTD_VERSION)
    elif binding == "compression.zstd":
        from compression import zstd as _py_zstd  # type: ignore[import-not-found]
        version = str(_py_zstd.zstd_version)
    else:
        import ctypes
        lib = canon_zstd._LIBZSTD
        fn = lib.ZSTD_versionString
        fn.restype = ctypes.c_char_p
        fn.argtypes = []
        version = fn().decode("ascii", "replace")
    return f"{binding}:{version}"


def check_library(sealed: str) -> None:
    """Refuse unless this process compresses with exactly the sealed binding and library version."""
    sealed = validate_library(sealed)
    have = library_identity()
    if have != sealed:
        raise ZBlobLibraryError(
            f"REFUSED_ZSTD_LIBRARY: the run seals {LIBRARY_KEY}={sealed!r} and this host compresses with {have!r}; "
            "a container published here would not have the bytes, and so not the content id, that another "
            "home of the run gives the same blob")


def _compress_pinned(inner: bytes, level: int) -> bytes:
    """One frame, written one way whatever the binding: content size declared, no checksum, no dictionary id."""
    from mesh.data import canon_zstd

    binding = canon_zstd.backend_name()
    if binding == "zstandard":
        import zstandard
        frame = zstandard.ZstdCompressor(
            level=level, write_content_size=True, write_checksum=False, write_dict_id=False).compress(inner)
    else:
        frame = canon_zstd.compress(inner, level=level)   # the one-shot call of the library: no checksum
    fhd = frame[4] if len(frame) > 4 else 0xFF
    if fhd & 0x04 or fhd & 0x03:
        raise ZBlobLibraryError(
            f"REFUSED_ZSTD_LIBRARY: the {binding} binding wrote a frame with a checksum or a dictionary id "
            f"(frame header descriptor 0x{fhd:02x}); the pinned form has neither")
    return frame


def wrap(inner: bytes, level: int, library: str = "") -> bytes:
    """The container around ``inner`` at zstd ``level``. With ``library`` (the sealed
    ``publication_zstd_library``) the host's zstd must be that one and the frame is the pinned form;
    without it the frame is whatever the host's binding writes, as before."""
    from mesh.data import canon_zstd

    level = int(level)
    if not MIN_LEVEL <= level <= MAX_LEVEL:
        raise ValueError(f"zstd level {level} outside {MIN_LEVEL}..{MAX_LEVEL}")
    inner = bytes(inner)
    if library:
        check_library(library)
        frame = _compress_pinned(inner, level)
    else:
        frame = canon_zstd.compress(inner, level=level)
    if _frame_content_size(frame) != len(inner):
        raise RuntimeError("the zstd binding wrote a frame without the content size")
    return _HEAD.pack(MAGIC, _VERSION, _CODEC_ZSTD, len(inner)) + frame


def _decompress_bounded(frame: bytes, n: int) -> bytes:
    from mesh.data import canon_zstd

    # Exactly ONE zstd frame and not a byte more, decided from the frame's own headers before any
    # binding sees it: the C library's one-shot call reads on through further frames and skips
    # skippable ones, one binding ignores whatever follows the first frame, and the third refuses.
    # Two containers that differ only after the frame would otherwise be two content ids for one blob
    # on some hosts and a refusal on others.
    if canon_zstd.frame_layout(frame)[0] != len(frame):
        raise ValueError("bytes after the one zstd frame")
    if canon_zstd.backend_name() == "compression.zstd":
        from compression import zstd as _py_zstd  # type: ignore[import-not-found]
        dec = _py_zstd.ZstdDecompressor()
        out = dec.decompress(frame, max_length=n + 1)
        if len(out) != n or not dec.eof or dec.unused_data:
            raise ValueError("zstd output does not match the declared length")
        return out
    return canon_zstd.decompress(frame, expected_size=n)       # output buffer of exactly n bytes


def unwrap(blob: bytes, *, numel: int) -> bytes:
    """The blob inside a container published for a fragment of ``numel`` parameters. Nothing larger
    than ``max_raw_bytes(numel)`` is ever allocated; every malformed input is a ZBlobError."""
    blob = bytes(blob)
    n = raw_len(blob)
    cap = max_raw_bytes(numel)
    if n > cap:
        raise ZBlobError(f"declared length {n} exceeds what a fragment of {int(numel)} parameters can publish ({cap})")
    if len(blob) - _HEAD.size > cap + 1024:
        raise ZBlobError("compressed payload larger than anything it could hold")
    frame = blob[_HEAD.size:]
    if _frame_content_size(frame) != n:
        raise ZBlobError("the zstd frame does not declare the length the header names")
    try:
        out = _decompress_bounded(frame, n)
    except ZBlobError:
        raise
    except Exception as exc:  # noqa: BLE001 - every binding's own error type
        raise ZBlobError(f"zstd: {exc}") from exc
    if len(out) != n:
        raise ZBlobError("zstd output does not match the declared length")
    if is_zblob(out):
        raise ZBlobError("a compressed publication inside a compressed publication")
    return out


def inner_cid_words(inner: bytes) -> dict[str, float]:
    """BLAKE2b-256 of the blob inside as eight 32-bit words (record statistics are numbers)."""
    digest = hashlib.blake2b(bytes(inner), digest_size=32).digest()
    return {name: float(int.from_bytes(digest[4 * i:4 * i + 4], "big")) for i, name in enumerate(INNER_CID_STATS)}


def inner_cid_of_stats(stats, prefix: str = "pub.") -> str | None:
    """The content id of the blob inside, from a record's statistics; None when the record was not
    published compressed or a word is missing or not a 32-bit integer."""
    words = []
    for name in INNER_CID_STATS:
        raw = stats.get(prefix + name)
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None                                 # a statistic is a number; nothing else is parsed
        value = float(raw)
        if value != value or value in (float("inf"), float("-inf")):
            return None
        if value != int(value) or not 0 <= int(value) < 2 ** 32:
            return None
        words.append(int(value).to_bytes(4, "big"))
    return "b2:" + b"".join(words).hex()
