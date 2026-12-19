"""A project-defined seeded normal draw: the same bytes on every processor type.

Why: the tensor and array libraries' seeded NORMAL draws are not the same
bytes on arm64 and x86_64 at the same library version (their transform calls
the platform's log/cos/sqrt in vector form; measured in
results/determinism/seeded_draws/compare.txt). Two parties that each derive values
from a shared seed therefore disagree on a mixed fleet. This module defines
the values by rule instead.

Definition (rule 1, `RULE = 1`). A stream is named by (seed, label): `seed`
an integer in [-2**127, 2**127), `label` a text. Value number i (i >= 0) of
the stream is defined on its own, without the values before it:

  block  j = i // 4096, position p = i % 4096
  bytes    = SHAKE-256( b"mesh det_normal rule 1\\x00"
                        || seed as 16 bytes, little endian, two's complement
                        || len(label utf-8) as 4 bytes, little endian
                        || label utf-8
                        || j as 8 bytes, little endian ), 65536 bytes of output
  w0, w1   = the two unsigned 64-bit little-endian integers at byte 16*p
  t        = (popcount(w0) - 32) * 2**32 + (w1 mod 2**32) - (w1 div 2**32)
  value    = float64(t) * SCALE            SCALE = 0x1.fd5a9eebfd77ap-35
  float32  = the float64 value rounded to single precision (nearest, ties to even)

Every step is defined exactly:
  * SHAKE-256 is a byte-exact standard (FIPS 202); the words are read as
    little-endian whatever the host's byte order.
  * popcount, shift, mask, subtract and multiply by 2**32 are integer
    operations; |t| <= 32*2**32 + 2**32 - 1 < 2**38, so nothing overflows a
    signed 64-bit integer.
  * |t| < 2**53, so the conversion to float64 is exact (no rounding).
  * One float64 multiplication by a constant: IEEE-754 requires the correctly
    rounded result, and a single multiplication cannot be fused or reordered.
  * float64 to float32 is one correctly rounded IEEE-754 conversion.
No exp, log, sin, cos, sqrt or any library reduction is used, and there is no
sum of floats (whose order a library may choose).

Distribution, stated honestly: t is a Binomial(64, 1/2) count (centred) plus
the difference of two independent 32-bit uniforms. It is NOT an exact normal.
Mean 0 by symmetry. SCALE is the double nearest to 2**-32 * sqrt(6/97), so the
variance is 1 up to 1e-16. The density is continuous and piecewise linear
(the binomial weights joined by straight lines, knots every 0.2487 standard
deviations). Excess kurtosis is -0.03067 (a normal has 0; the sum of four
16-bit uniforms used by the earlier stand-in has -0.300). No value lies
beyond 33 / sqrt(97/6) = 8.2074 standard deviations, and the tails are
lighter than a normal's (see an unpublished measurement for the exact
tail table). That is adequate for initial weights and for random projections
(which need independent, zero-mean, unit-variance, bounded-tail entries); it
is not a substitute where an exact normal law is itself the requirement
(for example differential-privacy noise).

Only the standard library and numpy are imported here; the tensor wrapper
imports its library when called.
"""
import hashlib

import numpy as np

RULE = 1
BLOCK_VALUES = 4096
_BLOCK_BYTES = 16 * BLOCK_VALUES
_DOMAIN = b"mesh det_normal rule 1\x00"
# The double nearest to 2**-32 * sqrt(6/97); checked with integer arithmetic in
# tests/runtime/test_h5_det_normal.py.
SCALE = float.fromhex("0x1.fd5a9eebfd77ap-35")
_CHUNK_BLOCKS = 128

_M1 = np.uint64(0x5555555555555555)
_M2 = np.uint64(0x3333333333333333)
_M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
_H01 = np.uint64(0x0101010101010101)
_LOW32 = np.uint64(0xFFFFFFFF)


def _popcount(words):
    """Number of set bits of each unsigned 64-bit integer (an integer rule; the
    library's own bit count, where it exists, returns the same integers)."""
    count = getattr(np, "bitwise_count", None)
    if count is not None:
        return count(words).astype(np.int64)
    x = words - ((words >> np.uint64(1)) & _M1)
    x = (x & _M2) + ((x >> np.uint64(2)) & _M2)
    x = (x + (x >> np.uint64(4))) & _M4
    return ((x * _H01) >> np.uint64(56)).astype(np.int64)


def _prefix(seed, label):
    if type(seed) is not int or not -(1 << 127) <= seed < (1 << 127):
        raise ValueError("det_normal seed must be an integer in [-2**127, 2**127)")
    if type(label) is not str:
        raise ValueError("det_normal label must be text")
    raw = label.encode("utf-8")
    return _DOMAIN + seed.to_bytes(16, "little", signed=True) + len(raw).to_bytes(4, "little") + raw


def _block_bytes(prefix, block):
    return hashlib.shake_256(prefix + int(block).to_bytes(8, "little")).digest(_BLOCK_BYTES)


def det_normal_integers(seed, label, count, *, start=0):
    """The integers t of values start .. start+count-1 of stream (seed, label), as int64."""
    if type(count) is not int or count < 0 or type(start) is not int or start < 0:
        raise ValueError("det_normal count and start must be non-negative integers")
    out = np.empty(count, dtype=np.int64)
    if count == 0:
        return out
    prefix = _prefix(seed, label)
    first_block, last_block = start // BLOCK_VALUES, (start + count - 1) // BLOCK_VALUES
    skip = start - first_block * BLOCK_VALUES
    written = 0
    for chunk in range(first_block, last_block + 1, _CHUNK_BLOCKS):
        stop = min(chunk + _CHUNK_BLOCKS, last_block + 1)
        raw = b"".join(_block_bytes(prefix, block) for block in range(chunk, stop))
        words = np.frombuffer(raw, dtype="<u8").astype(np.uint64, copy=False).reshape(-1, 2)
        lo = skip if chunk == first_block else 0
        take = min(words.shape[0] - lo, count - written)
        w0 = words[lo:lo + take, 0]
        w1 = words[lo:lo + take, 1]
        t = (_popcount(w0) - 32) << 32
        t += (w1 & _LOW32).astype(np.int64)
        t -= (w1 >> np.uint64(32)).astype(np.int64)
        out[written:written + take] = t
        written += take
    return out


def det_normal(seed, label, count, *, start=0, dtype=np.float32):
    """`count` values of stream (seed, label) from value `start`: a 1-D array of
    float32 or float64, identical bytes on every host."""
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("det_normal dtype must be float32 or float64")
    values = det_normal_integers(seed, label, count, start=start).astype(np.float64)
    values *= SCALE
    return values if dtype == np.dtype(np.float64) else values.astype(np.float32)


def det_normal_array(seed, label, shape, *, dtype=np.float32):
    """Values 0 .. prod(shape)-1 of stream (seed, label) in row-major order."""
    shape = tuple(int(x) for x in shape)
    if any(x < 0 for x in shape):
        raise ValueError("det_normal shape must be non-negative")
    count = 1
    for x in shape:
        count *= x
    return det_normal(seed, label, count, dtype=dtype).reshape(shape)


def det_randn(shape, *, seed, label, dtype=None):
    """The tensor form of `det_normal_array`: a new CPU tensor (float32 unless
    `dtype` is the library's float64)."""
    import torch

    dtype = torch.float32 if dtype is None else dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("det_randn dtype must be float32 or float64")
    array = det_normal_array(seed, label, shape, dtype=np.float32 if dtype == torch.float32 else np.float64)
    return torch.from_numpy(np.ascontiguousarray(array)).clone()


def require_rule(normal_rule):
    """0 = the library's seeded draw (behaviour before this rule existed),
    1 = this module. Anything else is refused: a party that does not know a
    rule must not guess."""
    if type(normal_rule) is not int or normal_rule not in (0, RULE):
        raise ValueError(f"unknown normal draw rule {normal_rule!r} (known: 0, {RULE})")
    return normal_rule
