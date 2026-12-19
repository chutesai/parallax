"""Exact publication delta (sealed ``legacy_trunk_home.exact_publication``;
TRUNK_DOWNLINK.md).

The standard published blob is the outer update quantised to 4 bits for EVERY
parameter of the fragment (``publish.py``): 0.5 byte per parameter whether or
not the parameter's bf16 value changes when the update is installed. Most do
not: an update smaller than half a bf16 step of the weight it lands on rounds
away (and, with the numerical carry, is kept in the publication residual for
later). This module encodes what an install actually changes:

    diff[i] = bits(Pub_new[i]) - bits(Pub_old[i])      (16-bit, wrapping)

for the positions where it is not zero. Applying it is one wrapping 16-bit add
per changed position, so ``apply(Pub_old, encode(Pub_old, Pub_new))`` is
``Pub_new`` bit for bit for every bf16 value (zeros of either sign, infinities
and NaN payloads included): the digest of the installed state is the one the
standard blob gives. The encoding is a pure function of the two states (no
compression library), so a replay reproduces the same bytes.

Two layouts (little endian); the encoder builds the smallest of the three
forms below (ties: the first in this order), which is a pure function of the
two states too.

Layout 1, positions as gaps: about 2 bytes per CHANGED parameter. Smallest
when few parameters change (under about 1 in 12).

    "MTXD" | u8 version = 1 | 3 zero bytes | u64 numel | u64 n_changed |
    u64 n_gap_escapes | u64 n_value_escapes |
    u8  gap[n_changed]          position minus previous position (first: position + 1);
                                255 = the real gap is the next entry of the gap side list
    u32 gap_side[n_gap_escapes]
    i8  value[n_changed]        the 16-bit difference when it is in -127..127;
                                -128 = the real difference is the next entry of the value side list
    i16 value_side[n_value_escapes]

Layout 2, positions as a bitmap: 1 bit per parameter of the fragment plus 4 or
8 bits per CHANGED parameter. With 4-bit values a fifth of the parameters
changing costs 1.8 bits per parameter against the standard blob's 4.

    "MTXD" | u8 version = 2 | u8 value_bits (4 or 8) | 2 zero bytes | u64 numel |
    u64 n_changed | u64 0 | u64 n_value_escapes |
    u8  bitmap[ceil(numel / 8)]   bit (i mod 8) of byte (i div 8), least significant first:
                                  parameter i changes; unused bits of the last byte are zero
    value_bits 8:  i8 value[n_changed], -128 = escape (as in layout 1)
    value_bits 4:  u8 nibbles[ceil(n_changed / 2)], the low nibble first: the difference as a
                   4-bit two's complement number when it is in -7..7; -8 = escape; an unused
                   last nibble is zero
    i16 value_side[n_value_escapes]

``publish`` uses an exact delta for a version only when it is smaller than the
standard blob, so a published version is never larger than before.
"""

from __future__ import annotations

import struct

import numpy as np
import torch

__all__ = ["MAGIC", "ExactDeltaError", "apply", "changed_count", "encode", "encode_diff", "is_exact_delta", "parse"]

MAGIC = b"MTXD"
_VERSION = 1
_VERSION_BITMAP = 2
_HEAD = struct.Struct("<4sBB2xQQQQ")
_GAP_ESCAPE = 255
_VALUE_ESCAPE = -128
_NIBBLE_ESCAPE = -8


class ExactDeltaError(ValueError):
    """The blob is not a well-formed exact delta for this fragment."""


def is_exact_delta(blob: bytes) -> bool:
    return bytes(blob[:4]) == MAGIC


def _bits(pub: torch.Tensor) -> np.ndarray:
    if pub.dtype != torch.bfloat16:
        raise TypeError(f"Pub must be bf16, got {pub.dtype}")
    return pub.detach().reshape(-1).cpu().contiguous().view(torch.int16).numpy()


def _pack_nibbles(vals: np.ndarray) -> bytes:
    """Differences in -8..7 as 4-bit two's complement, two per byte, the low nibble first."""
    nib = (vals.astype(np.int16) & 0x0F).astype(np.uint8)
    if nib.size % 2:
        nib = np.concatenate([nib, np.zeros(1, dtype=np.uint8)])
    return (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tobytes()


def encode(pub_old: torch.Tensor, pub_new: torch.Tensor, *, max_bytes: int | None = None) -> bytes | None:
    """The exact delta from ``pub_old`` to ``pub_new`` (both bf16, same
    numel), in the smallest of its forms. None when ``max_bytes`` is given
    and the encoding would not be smaller than it (decided before the
    encoding is built)."""
    old, new = _bits(pub_old), _bits(pub_new)
    if old.size != new.size:
        raise ValueError(f"numel mismatch: {old.size} != {new.size}")
    return encode_diff(new - old, max_bytes=max_bytes)   # int16, wraps


def encode_diff(diff: np.ndarray, *, max_bytes: int | None = None) -> bytes | None:
    """The exact delta that carries ``diff`` (one wrapping 16-bit difference per parameter of the
    fragment, zero where nothing changes), in the smallest of its forms: what ``encode`` builds from
    two states, and what a chain of deltas summed per position gives (``compact.py``)."""
    diff = np.ascontiguousarray(diff, dtype=np.int16).reshape(-1)
    numel = int(diff.size)
    if numel >= 2 ** 32:
        raise ValueError("fragment too large for the exact delta layout")
    changed = diff != 0
    idx = np.flatnonzero(changed)
    n = int(idx.size)
    vals = diff[idx]
    gaps = np.diff(idx, prepend=-1)                     # every gap >= 1
    gap_esc = gaps >= _GAP_ESCAPE
    esc8 = (vals < -127) | (vals > 127)
    esc4 = (vals < -7) | (vals > 7)
    n_gap_esc, n_esc8, n_esc4 = int(gap_esc.sum()), int(esc8.sum()), int(esc4.sum())
    bitmap_bytes = (numel + 7) // 8
    sizes = (
        _HEAD.size + 2 * n + 4 * n_gap_esc + 2 * n_esc8,                # layout 1
        _HEAD.size + bitmap_bytes + (n + 1) // 2 + 2 * n_esc4,          # layout 2, 4-bit values
        _HEAD.size + bitmap_bytes + n + 2 * n_esc8,                     # layout 2, 8-bit values
    )
    form = min(range(3), key=lambda i: (sizes[i], i))
    if max_bytes is not None and sizes[form] >= int(max_bytes):
        return None
    if form == 0:
        gap_u8 = np.where(gap_esc, _GAP_ESCAPE, gaps).astype(np.uint8)
        val_i8 = np.where(esc8, _VALUE_ESCAPE, vals).astype(np.int8)
        out = b"".join((
            _HEAD.pack(MAGIC, _VERSION, 0, numel, n, n_gap_esc, n_esc8),
            gap_u8.tobytes(), gaps[gap_esc].astype("<u4").tobytes(), val_i8.tobytes(), vals[esc8].astype("<i2").tobytes(),
        ))
    else:
        bitmap = np.packbits(changed, bitorder="little").tobytes()
        if form == 1:
            body = _pack_nibbles(np.where(esc4, _NIBBLE_ESCAPE, vals))
            side = vals[esc4].astype("<i2").tobytes()
            head = _HEAD.pack(MAGIC, _VERSION_BITMAP, 4, numel, n, 0, n_esc4)
        else:
            body = np.where(esc8, _VALUE_ESCAPE, vals).astype(np.int8).tobytes()
            side = vals[esc8].astype("<i2").tobytes()
            head = _HEAD.pack(MAGIC, _VERSION_BITMAP, 8, numel, n, 0, n_esc8)
        out = b"".join((head, bitmap, body, side))
    assert len(out) == sizes[form]
    return out


def _parse_bitmap(blob: bytes, value_bits: int, numel: int, n: int, n_zero: int, n_val_side: int
                  ) -> tuple[int, np.ndarray, np.ndarray]:
    if value_bits not in (4, 8) or n_zero != 0:
        raise ExactDeltaError("not a well-formed bitmap layout header")
    if n > numel or n_val_side > n:
        raise ExactDeltaError("counts exceed the fragment")
    bitmap_bytes = (numel + 7) // 8
    body_bytes = (n + 1) // 2 if value_bits == 4 else n
    expect = _HEAD.size + bitmap_bytes + body_bytes + 2 * n_val_side
    if len(blob) != expect:
        raise ExactDeltaError(f"length {len(blob)} does not match the header ({expect})")
    off = _HEAD.size
    packed = np.frombuffer(blob, dtype=np.uint8, count=bitmap_bytes, offset=off)
    off += bitmap_bytes
    bits = np.unpackbits(packed, bitorder="little")
    if bool(bits[numel:].any()):
        raise ExactDeltaError("unused bitmap bits are set")
    idx = np.flatnonzero(bits[:numel]).astype(np.int64)
    if int(idx.size) != n:
        raise ExactDeltaError("the bitmap does not carry the number of positions the header names")
    if value_bits == 8:
        vals = np.frombuffer(blob, dtype=np.int8, count=n, offset=off).astype(np.int16)
        escape, low, high = _VALUE_ESCAPE, -127, 127
    else:
        raw = np.frombuffer(blob, dtype=np.uint8, count=body_bytes, offset=off)
        nib = np.empty(2 * body_bytes, dtype=np.uint8)
        nib[0::2] = raw & 0x0F
        nib[1::2] = raw >> 4
        if n % 2 and int(nib[-1]) != 0:
            raise ExactDeltaError("the unused last nibble is not zero")
        vals = nib[:n].astype(np.int16)
        vals[vals >= 8] -= 16
        escape, low, high = _NIBBLE_ESCAPE, -7, 7
    off += body_bytes
    val_side = np.frombuffer(blob, dtype="<i2", count=n_val_side, offset=off).astype(np.int16)
    val_esc = vals == escape
    if int(val_esc.sum()) != n_val_side:
        raise ExactDeltaError("value side list does not match its markers")
    if n_val_side:
        if bool(((val_side >= low) & (val_side <= high)).any()):
            raise ExactDeltaError("an escaped value is not canonical")
        vals[val_esc] = val_side
    if n and not bool(vals.all()):
        raise ExactDeltaError("a carried position has a zero difference")
    return int(numel), idx, vals


def _parse(blob: bytes) -> tuple[int, np.ndarray, np.ndarray]:
    """(numel, positions int64 strictly increasing, differences int16)."""
    blob = bytes(blob)
    if len(blob) < _HEAD.size:
        raise ExactDeltaError("truncated header")
    magic, version, value_bits, numel, n, n_gap_side, n_val_side = _HEAD.unpack_from(blob, 0)
    if blob[6:8] != b"\x00\x00":
        # one delta, one blob, one content id: the two reserved bytes are part of the canonical form
        raise ExactDeltaError("reserved header bytes are not zero")
    if magic == MAGIC and version == _VERSION_BITMAP:
        return _parse_bitmap(blob, int(value_bits), int(numel), int(n), int(n_gap_side), int(n_val_side))
    if magic != MAGIC or version != _VERSION or value_bits != 0:
        raise ExactDeltaError("not an exact delta blob of a known version")
    if n > numel or n_gap_side > n or n_val_side > n:
        raise ExactDeltaError("counts exceed the fragment")
    expect = _HEAD.size + n + 4 * n_gap_side + n + 2 * n_val_side
    if len(blob) != expect:
        raise ExactDeltaError(f"length {len(blob)} does not match the header ({expect})")
    off = _HEAD.size
    gaps = np.frombuffer(blob, dtype=np.uint8, count=n, offset=off).astype(np.int64)
    off += n
    gap_side = np.frombuffer(blob, dtype="<u4", count=n_gap_side, offset=off).astype(np.int64)
    off += 4 * n_gap_side
    vals = np.frombuffer(blob, dtype=np.int8, count=n, offset=off).astype(np.int16)
    off += n
    val_side = np.frombuffer(blob, dtype="<i2", count=n_val_side, offset=off)
    gap_esc = gaps == _GAP_ESCAPE
    if int(gap_esc.sum()) != n_gap_side:
        raise ExactDeltaError("gap side list does not match its markers")
    if n_gap_side:
        if int(gap_side.min()) < _GAP_ESCAPE:
            raise ExactDeltaError("an escaped gap is not canonical")
        gaps[gap_esc] = gap_side
    if n and int(gaps.min()) < 1:
        raise ExactDeltaError("positions are not strictly increasing")
    idx = np.cumsum(gaps) - 1
    if n and int(idx[-1]) >= numel:
        raise ExactDeltaError("a position is outside the fragment")
    val_esc = vals == _VALUE_ESCAPE
    if int(val_esc.sum()) != n_val_side:
        raise ExactDeltaError("value side list does not match its markers")
    if n_val_side:
        side = val_side.astype(np.int16)
        if bool(((side >= -127) & (side <= 127)).any()):
            raise ExactDeltaError("an escaped value is not canonical")
        vals[val_esc] = side
    if n and not bool(vals.all()):
        raise ExactDeltaError("a carried position has a zero difference")
    return int(numel), idx, vals


def parse(blob: bytes) -> tuple[int, np.ndarray, np.ndarray]:
    """(numel, positions int64 strictly increasing, differences int16) of a well-formed exact delta;
    ExactDeltaError otherwise."""
    return _parse(blob)


def changed_count(blob: bytes) -> int:
    """How many parameters the blob changes (header read only)."""
    if len(blob) < _HEAD.size:
        raise ExactDeltaError("truncated header")
    return int(_HEAD.unpack_from(bytes(blob[: _HEAD.size]), 0)[4])


def apply(pub_old: torch.Tensor, blob: bytes) -> torch.Tensor:
    """``Pub_new`` from ``Pub_old`` and an exact delta. Returns a NEW tensor
    on the device and with the shape of ``pub_old``."""
    old = _bits(pub_old)
    numel, idx, vals = _parse(blob)
    if numel != int(old.size):
        raise ExactDeltaError(f"blob addresses {numel} parameters, Pub has {old.size}")
    new = old.copy()
    if idx.size:
        new[idx] = new[idx] + vals                      # int16, wraps
    out = torch.from_numpy(new).view(torch.bfloat16)
    return out.to(pub_old.device).reshape(pub_old.shape)
