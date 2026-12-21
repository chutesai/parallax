"""Sparse additive publication (sealed ``legacy_trunk_home.publication_additive``).

Without the key a version publishes, for every value the outer update moves across a bf16 rounding
boundary, the difference of the two bf16 bit patterns (``exact_delta.py``). The home's outer momentum
is dense, so values far outside the merged offers' support move too, and the difference of bit
patterns of one additive step depends on the exponent of the weight it lands on: a version costs more
than the offer that caused it.

With the key the home keeps its exact state (``fp32(Pub) + R``, the published bf16 master plus the fp32
publication residual) and its dense momentum to itself. Per version it forms the full intended change
``V = D + R`` (outer step plus the remainder carried from earlier versions, as ``publish.py`` always
does), and publishes for at most ``per_block`` values of every block of 4,096 a LOW-BIT ADDITIVE value
with one scale per block. What is not published stays in ``R``: ``publish.py`` computes ``R' = V -
(fp32(Pub') - fp32(Pub))`` exactly as for every other mode, so nothing is dropped and nothing drifts.

THE PUBLISHED STATE IS A PURE FUNCTION OF THE PREVIOUS PUBLISHED STATE AND THE UPDATE BYTES (``apply``):

    for every carried position i of block b, with q_i a small integer and s_b the block's scale:
        v   = fp32(q_i) * fp32(s_b)        exact: |q_i| <= 7 and s_b has 8 significant bits (a bf16 value)
        x   = fp32(Pub[i]) + v             ONE IEEE-754 binary32 addition, round to nearest even
        Pub'[i] = bf16(x)                  round to nearest even on the bit pattern (``bf16_rne``, integers)
    for every entry (i, d) of the side list:   bits(Pub'[i]) = bits(Pub[i]) + d   (16-bit, wrapping)
    every other value is unchanged.

There is no sum over values, no fused operation and no library rounding mode on that path: arm64 and
x86_64 give the same bits. The signed version digest covers the resulting state as for every blob, so a
wrong update cannot be installed.

WHAT THE HOME PUBLISHES IS A PURE FUNCTION OF (Pub, V) AND THE SEALED RULE (``build``), so a replay, a
successor home and the independent checker rebuild the same bytes:

  1. eligible: the values direct rounding would move, ``bf16(fp32(Pub[i]) + V[i]) != Pub[i]`` (a
     remainder smaller than half a bf16 step of the weight cannot be published in bf16 at all).
  2. selected: per block of 4,096 positions of the fragment-flat vector (the last block is shorter), the
     ``per_block`` eligible values of largest magnitude ``|V[i]|`` (compared as fp32 bit patterns: exact);
     among equal magnitudes the lowest position first.
  3. the block's scale and each value's code, by the sealed form:
       form 4 (4-bit):   s = bf16_up(max |V| / 7)   (one fp32 division; rounded UP to a bf16 value)
                         q = round_half_even(V / s) clipped to -7..7 (one fp32 division); q = 0 is not carried
       form 1 (sign):    s = bf16(mean |V| of the selected)   q = sign(V)
       form 2 (ternary): s0 = mean |V| of the selected; carried are the selected with 2|V| >= s0;
                         s = bf16(mean |V| of the carried); q = sign(V). (A ternary code {-1, 0, +1} whose
                         zeros are simply not carried: the selected values too small for the scale wait.)
     The means are fixed-order double precision sums (``merge.f64_sum``, CONTRACTS B3.8.3) divided by the
     count, converted to fp32 and then to bf16, each round to nearest even.
  4. the side list: a carried value whose low-bit step does not change its published bits (the scale of
     its block is too small for the bf16 step of a much larger weight) is published by direct rounding
     instead, as the 16-bit difference of the bit patterns. So EVERY carried value changes its published
     value, and a value of large remainder cannot starve behind a block of small ones.

Blob (little endian; published through the sealed zstd container like every blob):

    "MTAU" | u8 version = 1 | u8 form (1, 2 or 4) | u16 block (4096) | u64 numel | u64 n_carried |
    u64 n_gap_escapes | u64 n_side |
    u16 count[n_blocks]          carried values per block
    u16 scale[n_blocks]          bf16 bit pattern of s_b (positive, finite); 0 for a block that carries nothing
    u8  gap[n_carried]           position minus the previous carried position of the block (the first:
                                 position + 1); 255 = the real gap is the next entry of the escape list
    u16 gap_escape[n_gap_escapes]
    forms 1, 2:  u8 signs[ceil(n_carried / 8)]   bit (j mod 8) of byte (j div 8): value j is negative
    form 4:      u8 nibbles[ceil(n_carried / 2)] low nibble first: q as 4-bit two's complement, never 0 or -8
    u32 side_position[n_side]    fragment-flat, strictly ascending, each a carried position
    i16 side_difference[n_side]  never 0

``parse`` refuses every other byte string (counts, lengths, padding, ranges), before anything of the
size of the fragment is allocated beyond the caller's bound.

THE BOUND (three optional sealed parameters; all absent: every byte above is what it was).

  ``outlier_x8`` = m (an integer over 8): after step 2, per block, the LOWER MEDIAN of the selected
     magnitudes is taken (the value of rank (count - 1) div 2 in ascending order: one value whatever the
     sorting algorithm). A selected value with 8 * |V| > m * median (both products exact in double
     precision) is an OUTLIER: it is left out of step 3 (the scale, the ternary and 4-bit decisions are
     those of the other selected values), it is carried with the code of its sign, and it is published by
     direct rounding on the side list of step 4, in the version in which it appears. A block whose carried
     values are all outliers gets the smallest positive bf16 scale. The blob format and ``apply`` are
     unchanged: a learner needs nothing new.
  ``outlier_floor`` = 1 (optional, sealed with ``outlier_x8``; absent: the rule above): the bound is measured
     from the block's SMALLEST selected magnitude (rank 0 in the same ascending order) instead of the lower
     median: an outlier is a selected value with 8 * |V| > m * (the smallest selected magnitude). Why: the
     lower median is the value of the 103rd of 205 selected places, so an update that puts 103 equal spikes
     into one block (an L2 norm of 0.51 at 0.05 a spike, in a fragment of 16 million values) IS the median:
     nothing is an outlier, the spikes set the block's scale and the 102 honest selected values are
     published at the spikes' magnitude (form 1) or not at all (forms 2 and 4). The smallest selected
     magnitude is the block's selection threshold: adding s large values to a block raises it only to the
     (per_block - s)-th largest of the values that were there, so as long as ONE value that is not a spike
     is selected (s <= per_block - 1) every spike over the multiple is an outlier and the others keep their
     own scale; with every selected place a spike, no other value is published in that version at all (it
     waits in the remainder, as under any selection by magnitude) and none is published at a wrong scale.
     m is then a multiple of the threshold, not of the median: seal it accordingly.
  ``remainder_cap_x8`` = c8 and ``remainder_keep_x256`` = g256 (sealed together; 1 <= g256 <= 255): after
     the version, with D the outer step of the version (before the carried remainder is added), R_prev the
     remainder carried in and R' = V - (fp32(Pub') - fp32(Pub)) the remainder of step 4,

         T  = max((g256 / 256) * |R_prev|, (c8 / 8) * |D|)        norms: fixed-order double precision sums
         R  = R'                      when |R'| <= T              (nothing is dropped)
         R  = fp32(s) * R'            otherwise, s = T / |R'| in double precision, converted to fp32 and
                                      lowered by one fp32 step when the conversion rounded it up; one fp32
                                      product per value.

     The part (1 - s) R' is DROPPED from the home's exact state: accepted work that will not be published.
     Every version's record says so (``pub.xadd_cap_scale``, ``pub.xadd_cap_dropped_norm``).

  THEOREM (the remainder is bounded). Let cap = c8 / 8, keep = g256 / 256 < 1, e = 2^-20. For every version
  t published with the cap sealed, whatever the steps, the published state and the selection:

      (1)  |R_t| <= (1 + e) * max(keep * |R_(t-1)|, cap * |D_t|)
      (2)  |R_t| <= (1 + e)^t * cap * max over s <= t of |D_s|          (R_0 = 0)
      (3)  if |D_s| <= d for all s > t0:  |R_(t0+n)| <= (1 + e)^n * max(keep^n * |R_t0|, cap * d)

  Proof. If the cap does not bind, |R_t| = |R'| <= T. If it binds, every value of R_t is fl(fp32(s) * R'_i)
  with fp32(s) <= T / |R'|; one fp32 product is within a factor (1 + 2^-24) of the exact product (and a
  result that underflows only becomes smaller), so |R_t| <= (1 + 2^-24) * fp32(s) * |R'| <= (1 + 2^-24) T;
  the norms themselves are sums of about 2^26 double precision terms, each within 2^-52 relative: far
  inside e. That is (1). (2) and (3) follow by induction on t, because keep * (1 + e) < 1 for every
  sealed keep. ASSUMPTIONS: the three norms are finite (publish refuses a non-finite update before this
  point) and the version is an UPDATE (a halted version changes neither Pub nor R). Nothing is assumed
  about the distribution of the steps, the contributors, the momentum or the selection: the bound is
  enforced, not observed. WHAT IT DOES NOT SAY: it does not bound the largest single value of R below
  |R_t| (the outlier rule does that per block: a carried value is either an outlier, published exactly, or
  at most (m / 8) * the block's median of the selected magnitudes); it does not bound the time a small
  value waits; and it does not say the cap is free: when it binds, work is dropped.

  HOT BLOCKS (two more optional sealed parameters, sealed together; absent: nothing above changes).
  ``hot_x8`` = h (an integer over 8) and ``hot_per_block`` = K2 (per_block < K2 <= 2048): in step 2, per
     block, t_b is the per_block-th largest publishable magnitude (0 for a block with fewer publishable
     values); M is the LOWER MEDIAN of t_b over all blocks of the fragment (the value of rank
     (blocks - 1) div 2 in ascending order). A block with M > 0 and 8 * t_b > h * M (exact in double
     precision) is HOT: it selects its K2 largest publishable values instead of per_block (the same tie
     rule). Every other block selects exactly what it selects without the parameters, and steps 3 and 4 are
     per block: a block that is not hot publishes the same positions, codes, scale and side entries. Why:
     on real update values a few dozen blocks of 13,422 (whole rows of one matrix: every value large) held
     38 to 52 percent of the remainder, because 205 places empty a block of 4,096 large values in 20
     versions. Who can move it: a contributor that makes MORE than half of the blocks of a fragment large
     moves M and then nothing is hot (the rule falls back to the plain one); one that makes fewer large
     gets those blocks published faster and takes no place from any other block. What it costs: K2 -
     per_block more values per hot block and version. THE BOUND above is untouched (the cap acts on the
     remainder after the version, whatever was selected).

  REMARK (the published step, and the halt a reviewer showed). For the sign and ternary forms the block's
  scale is the mean of the carried magnitudes, so the sum of the squares of what a block publishes is at
  most that of the values it carries: |fp32(Pub') - fp32(Pub)| <= |V| up to the bf16 rounding of the
  carried values (each at most half a bf16 step of its weight), and |V| <= |D| + |R_prev|. With the cap,
  |V_t| <= (1 + (1 + e)^t * cap) * max |D_s|: the remainder cannot by itself push the root mean square of a
  version over a sealed publication bound that the steps respect with that factor, which is how an
  uncapped remainder holds a fragment in a halt for ever (a halted version changes neither Pub nor R, so
  the next one meets the same remainder). The bound on one value (max_aggregate_abs) is not covered: an
  outlier is published at its whole size. That bound is the publish path's to respect (publish.py).

  WHY keep AND NOT ONLY cap: one version with an unusually small step (the real run has them: a short
  window) would otherwise cut the remainder to cap * that small step at once. With keep the remainder
  falls by at most the factor keep per version however small the step, and after a lasting drop of the
  step (a learning-rate drop at the learners, which the home cannot see) it is under cap * the new step
  after at most log(|R| / (cap * d)) / log(1 / keep) versions.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

__all__ = ["MAGIC", "MODE_PREFIX", "AdditiveError", "PublicationAdditive", "apply", "apply_bits", "bf16_rne",
           "build", "cap_remainder", "carried_count", "from_sealed", "is_additive", "is_mode", "mode_of_record_stats", "parse",
           "parse_mode", "validate_sealed"]

# The sealed rule (shape, mode string, record fields) has no arithmetic and lives where a run object is
# validated without a numerical library: mesh/control/publication_additive_rule.py.
from mesh.control.publication_additive_rule import (  # noqa: E402,F401
    MODE_PREFIX, _FORMS, AdditiveError, PublicationAdditive, from_sealed, is_mode, mode_of_record_stats,
    parse_mode, validate_sealed,
)

MAGIC = b"MTAU"
BLOCK = 4096
_VERSION = 1
_HEAD = struct.Struct("<4sBBHQQQQ")
_GAP_ESCAPE = 255


def is_additive(blob: bytes) -> bool:
    return bytes(blob[:4]) == MAGIC


# --------------------------------------------------------------------------
# the arithmetic
# --------------------------------------------------------------------------

def bf16_rne(x_f32: np.ndarray) -> np.ndarray:
    """bf16 bit patterns (uint16) of finite fp32 values, round to nearest even, by integer arithmetic on
    the bit pattern: the upper 16 bits, plus one when the lower 16 are more than half, or exactly half and
    the kept pattern is odd. (A carry into the exponent is the next binade, as it must be.)"""
    u = np.ascontiguousarray(x_f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def _bf16_up(x_f32: np.ndarray) -> np.ndarray:
    """bf16 bit patterns of positive finite fp32 values, rounded UP (away from zero)."""
    u = np.ascontiguousarray(x_f32, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0xFFFF)) >> np.uint32(16)).astype(np.uint16)


def _f32_of_bits(bits_u16: np.ndarray) -> np.ndarray:
    return (bits_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _as_u16(old_bits: np.ndarray) -> np.ndarray:
    old = np.ascontiguousarray(old_bits).reshape(-1)
    if old.dtype not in (np.int16, np.uint16):
        raise AdditiveError("the published state must be given as bf16 bit patterns")
    return old.view(np.uint16)


def _step(old_u16: np.ndarray, idx: np.ndarray, q: np.ndarray, scale_bits_of_idx: np.ndarray) -> np.ndarray:
    """The published bits of the carried positions after the low-bit step (the three statements of ``apply``)."""
    v = q.astype(np.float32) * _f32_of_bits(scale_bits_of_idx)      # exact product
    x = _f32_of_bits(old_u16[idx]) + v                              # one IEEE addition
    return bf16_rne(x)


def _topk(mag: np.ndarray, numel: int, per_block: int) -> np.ndarray:
    """Positions (ascending) of the ``per_block`` largest nonzero magnitudes of every block; ties: lowest first."""
    nb = -(-numel // BLOCK)
    pad = nb * BLOCK - numel
    m2 = (np.concatenate([mag, np.zeros(pad, dtype=np.uint32)]) if pad else mag).reshape(nb, BLOCK)
    k = int(per_block)
    thr = np.partition(m2, BLOCK - k, axis=1)[:, BLOCK - k]           # the k-th largest value: unique whatever the algorithm
    gt = m2 > thr[:, None]
    eq = (m2 == thr[:, None]) & (thr[:, None] > 0)
    need = (k - gt.sum(axis=1)).astype(np.int32)
    first = np.cumsum(eq, axis=1, dtype=np.int32) <= need[:, None]
    sel = gt | (eq & first)
    return np.flatnonzero(sel.reshape(-1)[:numel])


def _topk_hot(mag: np.ndarray, numel: int, per_block: int, hot_per_block: int, hot_x8: int) -> tuple[np.ndarray, int]:
    """HOT BLOCKS: (positions ascending, number of hot blocks). As ``_topk`` with ``per_block`` for every
    block, except that a block whose per_block-th largest magnitude is over hot_x8 / 8 times the lower median
    of that statistic over all blocks takes its ``hot_per_block`` largest."""
    nb = -(-numel // BLOCK)
    pad = nb * BLOCK - numel
    m2 = (np.concatenate([mag, np.zeros(pad, dtype=np.uint32)]) if pad else mag).reshape(nb, BLOCK)
    thr = np.partition(m2, BLOCK - int(per_block), axis=1)[:, BLOCK - int(per_block)]
    med = np.sort(thr)[(nb - 1) // 2]                                   # bit patterns order like the magnitudes
    med_v = float(np.asarray([med], dtype=np.uint32).view(np.float32)[0])
    # 8 t_b > h * M: both products exact in double precision (24 bits times at most 17)
    hot = (thr.view(np.float32).astype(np.float64) * 8.0 > med_v * float(hot_x8)) if med_v > 0.0 else np.zeros(nb, dtype=bool)
    kv = np.full(nb, int(per_block), dtype=np.int32)
    rows = np.flatnonzero(hot)
    if rows.size:
        thr = thr.copy()
        thr[rows] = np.partition(m2[rows], BLOCK - int(hot_per_block), axis=1)[:, BLOCK - int(hot_per_block)]
        kv[rows] = int(hot_per_block)
    gt = m2 > thr[:, None]
    eq = (m2 == thr[:, None]) & (thr[:, None] > 0)
    need = kv - gt.sum(axis=1).astype(np.int32)
    first = np.cumsum(eq, axis=1, dtype=np.int32) <= need[:, None]
    sel = gt | (eq & first)
    return np.flatnonzero(sel.reshape(-1)[:numel]), int(rows.size)


def _block_means(mags_f32: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mean magnitude per block (fp32; 0 where the block has none): a fixed-order double precision sum
    divided by the count, then one conversion to fp32."""
    from mesh.runtime.trunk_syncer.merge import f64_sum
    out = np.zeros(counts.size, dtype=np.float32)
    a = mags_f32.astype(np.float64)
    ends = np.cumsum(counts)
    start = 0
    for b in np.flatnonzero(counts):
        end = int(ends[b])
        start = end - int(counts[b])
        out[b] = np.float32(f64_sum(a[start:end]) / float(end - start))
    return out


def build(old_bits: np.ndarray, values_f32: np.ndarray, rule: PublicationAdditive) -> tuple[bytes, np.ndarray, dict]:
    """(blob, published bits (int16), counts) for the published state ``old_bits`` and the intended change
    ``values_f32`` (finite fp32, one per value of the fragment). ``apply_bits(old_bits, blob)`` gives the
    same bits; it is called here and compared before the blob is returned."""
    old = _as_u16(old_bits)
    vals = np.ascontiguousarray(values_f32, dtype=np.float32).reshape(-1)
    numel = int(old.size)
    if vals.size != numel:
        raise AdditiveError("one intended change per published value")
    if numel >= 2 ** 32:
        raise AdditiveError("fragment too large for the additive layout")
    nb = -(-numel // BLOCK)
    direct = bf16_rne(_f32_of_bits(old) + vals)                       # step 1
    eligible = direct != old
    mag = vals.view(np.uint32) & np.uint32(0x7FFFFFFF)
    mag = np.where(eligible, mag, np.uint32(0))
    n_hot = 0
    if rule.hot_x8:                                                    # step 2 with HOT BLOCKS
        idx, n_hot = _topk_hot(mag, numel, rule.per_block, rule.hot_per_block, rule.hot_x8)
    else:
        idx = _topk(mag, numel, rule.per_block)                        # step 2
    del mag
    block = (idx >> 12).astype(np.int64)
    sel_v = vals[idx]
    sel_m = np.abs(sel_v)
    counts = np.bincount(block, minlength=nb).astype(np.int64)
    out_idx = np.zeros(0, dtype=idx.dtype)
    if rule.outlier_x8 and idx.size:                                   # THE BOUND: outliers leave step 3
        # the lower median of each block's selected magnitudes: the value of rank (count - 1) div 2 in
        # ascending order of the fp32 bit patterns (they order like the magnitudes)
        order = np.lexsort((sel_m.view(np.uint32), block))
        has = counts > 0
        first = np.cumsum(counts) - counts
        med = np.zeros(nb, dtype=np.float32)
        # sealed outlier_floor: the smallest selected magnitude (rank 0) instead of the lower median
        rank = np.zeros_like(counts[has]) if rule.outlier_floor else (counts[has] - 1) // 2
        med[has] = sel_m[order[first[has] + rank]]
        # 8 |V| > m * median: both products are exact in double precision (24 bits times at most 17)
        is_out = (sel_m.astype(np.float64) * 8.0) > (med[block].astype(np.float64) * float(rule.outlier_x8))
        out_idx = idx[is_out]
        idx, block, sel_v, sel_m = idx[~is_out], block[~is_out], sel_v[~is_out], sel_m[~is_out]
        counts = np.bincount(block, minlength=nb).astype(np.int64)
    if rule.form == 4:                                                 # step 3
        absmax = np.zeros(nb, dtype=np.float32)
        np.maximum.at(absmax, block, sel_m)
        scale_bits = np.where(counts > 0, _bf16_up(absmax / np.float32(7.0)), np.uint16(0)).astype(np.uint16)
        s = _f32_of_bits(scale_bits)[block]
        q = np.clip(np.rint(sel_v / s), -7, 7).astype(np.int8)
        keep = q != 0
    else:
        mean = _block_means(sel_m, counts)
        if rule.form == 2:
            keep = (sel_m + sel_m) >= mean[block]
            idx, block, sel_v, sel_m = idx[keep], block[keep], sel_v[keep], sel_m[keep]
            counts = np.bincount(block, minlength=nb).astype(np.int64)
            mean = _block_means(sel_m, counts)
        # (a mean so small that it rounds to a bf16 zero is carried as the smallest positive bf16 value)
        scale_bits = np.where(counts > 0, np.maximum(bf16_rne(mean), np.uint16(1)), np.uint16(0)).astype(np.uint16)
        q = np.where(sel_v < 0, -1, 1).astype(np.int8)
        keep = np.ones(idx.size, dtype=bool)
    if not bool(keep.all()):
        idx, block, q = idx[keep], block[keep], q[keep]
        counts = np.bincount(block, minlength=nb).astype(np.int64)
        scale_bits = np.where(counts > 0, scale_bits, np.uint16(0)).astype(np.uint16)
    forced = np.zeros(idx.size, dtype=bool)
    if out_idx.size:
        # outliers are carried (the code of their sign) and published exactly through the side list; a
        # block that carries only outliers still needs a positive scale: the smallest bf16 value
        ocounts = np.bincount((out_idx >> 12).astype(np.int64), minlength=nb)
        scale_bits = np.where((counts == 0) & (ocounts > 0), np.uint16(1), scale_bits).astype(np.uint16)
        both = np.concatenate([idx, out_idx])
        order = np.argsort(both, kind="stable")                        # positions are distinct: one order
        q = np.concatenate([q, np.where(vals[out_idx] < 0, -1, 1).astype(np.int8)])[order]
        forced = np.concatenate([forced, np.ones(out_idx.size, dtype=bool)])[order]
        idx = both[order]
        block = (idx >> 12).astype(np.int64)
        counts = np.bincount(block, minlength=nb).astype(np.int64)
    n = int(idx.size)
    new = old.copy()
    stepped = _step(old, idx, q, scale_bits[block])
    new[idx] = stepped
    stuck = (stepped == old[idx]) | forced                             # step 4
    side_pos = idx[stuck]
    side_diff = (direct[side_pos] - old[side_pos]).astype(np.uint16).view(np.int16)
    new[side_pos] = direct[side_pos]
    # positions as gaps inside each block
    inblock = (idx & (BLOCK - 1)).astype(np.int64)
    gaps = np.diff(inblock, prepend=-1)
    if n:
        first = np.ones(n, dtype=bool)
        first[1:] = block[1:] != block[:-1]
        gaps[first] = inblock[first] + 1
    esc = gaps >= _GAP_ESCAPE
    if rule.form == 4:
        nib = (q.astype(np.int16) & 0x0F).astype(np.uint8)
        if nib.size % 2:
            nib = np.concatenate([nib, np.zeros(1, dtype=np.uint8)])
        body = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tobytes()
    else:
        body = np.packbits(q < 0, bitorder="little").tobytes()
    blob = b"".join((
        _HEAD.pack(MAGIC, _VERSION, rule.form, BLOCK, numel, n, int(esc.sum()), int(side_pos.size)),
        counts.astype("<u2").tobytes(), scale_bits.astype("<u2").tobytes(),
        np.where(esc, _GAP_ESCAPE, gaps).astype(np.uint8).tobytes(), gaps[esc].astype("<u2").tobytes(),
        body, side_pos.astype("<u4").tobytes(), side_diff.astype("<i2").tobytes(),
    ))
    if not np.array_equal(apply_bits(old, blob), new):
        raise RuntimeError("the additive update does not install to the state it was built for")
    info = {"carried": n, "side": int(side_pos.size), "eligible": int(eligible.sum()),
            "changed": int((new != old).sum())}
    if rule.outlier_x8:
        info["outliers"] = int(out_idx.size)
    if rule.hot_x8:
        info["hot_blocks"] = int(n_hot)
    return blob, new.view(np.int16), info


def cap_remainder(remainder_f32: np.ndarray, norm_prev: float, norm_step: float, rule: PublicationAdditive
                  ) -> tuple[np.ndarray, dict]:
    """THE BOUND, the cap: (the remainder to carry, statistics). ``remainder_f32`` is R' = V - (fp32(Pub') -
    fp32(Pub)); ``norm_prev`` and ``norm_step`` the fixed-order double precision norms of the remainder
    carried into the version and of the version's outer step. The input array is not modified."""
    from mesh.runtime.trunk_syncer.merge import f64_norm
    if not rule.remainder_cap_x8:
        return remainder_f32, {}
    r = np.ascontiguousarray(remainder_f32, dtype=np.float32)
    n_new = f64_norm(r)
    target = max(float(norm_prev) * (rule.remainder_keep_x256 / 256.0), float(norm_step) * (rule.remainder_cap_x8 / 8.0))
    stats = {"xadd_cap_target": target, "xadd_cap_scale": 1.0, "xadd_cap_dropped_norm": 0.0}
    if not (n_new > target):
        return remainder_f32, stats
    ratio = target / n_new                                              # double precision, in [0, 1)
    s = np.float32(ratio)
    if float(s) > ratio:
        s = np.nextafter(s, np.float32(0.0), dtype=np.float32)          # never above the exact ratio
    out = r * s                                                         # one fp32 product per value
    stats["xadd_cap_scale"] = float(s)
    stats["xadd_cap_dropped_norm"] = n_new - f64_norm(out)
    return out, stats


def parse(blob: bytes, *, max_numel: int = 1 << 26):
    """(form, numel, positions int64 ascending, q int8, scale bits uint16 per carried value,
    side positions int64, side differences int16) of a well-formed additive update."""
    blob = bytes(blob)
    if len(blob) < _HEAD.size:
        raise AdditiveError("truncated header")
    magic, version, form, block_size, numel, n, n_esc, n_side = _HEAD.unpack_from(blob, 0)
    if magic != MAGIC or version != _VERSION or form not in _FORMS or block_size != BLOCK:
        raise AdditiveError("not an additive update of a known version")
    if numel < 1 or numel > int(max_numel):
        raise AdditiveError(f"declared size {numel} outside the bound {int(max_numel)}")
    if n > numel or n_esc > n or n_side > n:
        raise AdditiveError("counts exceed the fragment")
    nb = -(-numel // BLOCK)
    body_bytes = (n + 1) // 2 if form == 4 else (n + 7) // 8
    expect = _HEAD.size + 4 * nb + n + 2 * n_esc + body_bytes + 6 * n_side
    if len(blob) != expect:
        raise AdditiveError(f"length {len(blob)} does not match the header ({expect})")
    off = _HEAD.size
    counts = np.frombuffer(blob, dtype="<u2", count=nb, offset=off).astype(np.int64)
    off += 2 * nb
    scale_bits = np.frombuffer(blob, dtype="<u2", count=nb, offset=off).astype(np.uint16)
    off += 2 * nb
    gaps = np.frombuffer(blob, dtype=np.uint8, count=n, offset=off).astype(np.int64)
    off += n
    gap_side = np.frombuffer(blob, dtype="<u2", count=n_esc, offset=off).astype(np.int64)
    off += 2 * n_esc
    raw = np.frombuffer(blob, dtype=np.uint8, count=body_bytes, offset=off)
    off += body_bytes
    side_pos = np.frombuffer(blob, dtype="<u4", count=n_side, offset=off).astype(np.int64)
    off += 4 * n_side
    side_diff = np.frombuffer(blob, dtype="<i2", count=n_side, offset=off).astype(np.int16)
    if int(counts.sum()) != n or (n and int(counts.max()) > BLOCK):
        raise AdditiveError("the block counts do not add up to the carried values")
    has = counts > 0
    exp = (scale_bits >> np.uint16(7)) & np.uint16(0xFF)
    if bool((scale_bits[~has] != 0).any()) or bool(((scale_bits[has] >> np.uint16(15)) != 0).any()) \
            or bool((exp[has] == 0xFF).any()) or bool((scale_bits[has] == 0).any()):
        raise AdditiveError("a block scale is not a positive finite bf16 value (or an empty block has one)")
    gesc = gaps == _GAP_ESCAPE
    if int(gesc.sum()) != n_esc:
        raise AdditiveError("gap escape list does not match its markers")
    if n_esc:
        if int(gap_side.min()) < _GAP_ESCAPE:
            raise AdditiveError("an escaped gap is not canonical")
        gaps[gesc] = gap_side
    if n and int(gaps.min()) < 1:
        raise AdditiveError("positions are not strictly ascending inside a block")
    block = np.repeat(np.arange(nb, dtype=np.int64), counts)
    c = np.cumsum(gaps)
    starts = np.cumsum(counts) - counts                       # index of each block's first carried value
    base = np.zeros(nb, dtype=np.int64)
    nz = has & (starts > 0)
    base[nz] = c[starts[nz] - 1]
    inblock = c - base[block] - 1
    idx = block * BLOCK + inblock
    if n and (int(inblock.max()) >= BLOCK or int(idx.max()) >= numel):
        raise AdditiveError("a position is outside its block or the fragment")
    if form == 4:
        nib = np.empty(2 * body_bytes, dtype=np.uint8)
        nib[0::2] = raw & 0x0F
        nib[1::2] = raw >> 4
        if n % 2 and int(nib[-1]) != 0:
            raise AdditiveError("the unused last nibble is not zero")
        q = nib[:n].astype(np.int8)
        q[q >= 8] -= 16
        if n and bool(((q == 0) | (q == -8)).any()):
            raise AdditiveError("a carried value has the code 0 or -8")
    else:
        bits = np.unpackbits(raw, bitorder="little")
        if bool(bits[n:].any()):
            raise AdditiveError("unused sign bits are set")
        q = np.where(bits[:n] == 1, -1, 1).astype(np.int8)
    if n_side:
        if bool((np.diff(side_pos) <= 0).any()) or bool((side_diff == 0).any()):
            raise AdditiveError("the side list is not strictly ascending or carries a zero difference")
        where = np.searchsorted(idx, side_pos)
        if int(where.max()) >= n or bool((idx[where] != side_pos).any()):
            raise AdditiveError("a side entry is not a carried position")
    return int(form), int(numel), idx, q, scale_bits[block], side_pos, side_diff


def carried_count(blob: bytes) -> int:
    """How many values the blob carries (header read only)."""
    if len(blob) < _HEAD.size:
        raise AdditiveError("truncated header")
    return int(_HEAD.unpack_from(bytes(blob[: _HEAD.size]), 0)[5])


def apply_bits(old_bits: np.ndarray, blob: bytes) -> np.ndarray:
    """The published bits (uint16, a new array) after installing ``blob`` on ``old_bits``."""
    old = _as_u16(old_bits)
    _form, numel, idx, q, scale_of_idx, side_pos, side_diff = parse(blob, max_numel=int(old.size))
    if numel != int(old.size):
        raise AdditiveError(f"blob addresses {numel} values, Pub has {old.size}")
    new = old.copy()
    if idx.size:
        new[idx] = _step(old, idx, q, scale_of_idx)
    if side_pos.size:
        new[side_pos] = old[side_pos] + side_diff.view(np.uint16)      # 16-bit, wraps
    return new


def apply(pub_old, blob: bytes):
    """``Pub_new`` (a NEW bf16 tensor on the device and with the shape of ``pub_old``)."""
    import torch
    if pub_old.dtype != torch.bfloat16:
        raise TypeError(f"Pub must be bf16, got {pub_old.dtype}")
    old = pub_old.detach().reshape(-1).cpu().contiguous().view(torch.int16).numpy()
    new = apply_bits(old, blob)
    return torch.from_numpy(new.view(np.int16)).view(torch.bfloat16).to(pub_old.device).reshape(pub_old.shape)
