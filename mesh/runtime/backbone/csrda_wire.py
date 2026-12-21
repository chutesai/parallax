"""Wire codecs for the relay-merged coupled Sparse-RDA lane (WSC_CSRDA_MERGE.md §3).

**numpy only, deliberately** — same rule as `aggregate.py`: the relay is a CPU
box with numpy and grpcio, and this module is shared verbatim by the relay
(fold/commit) and the trainer client (encode/decode), so it must not import
torch. The torch side converts at the boundary.

Three frames, all versioned, all little-endian:

  CSRC — one box's consolidated fragment contribution (box -> relay)
  CSRR — the committed merged result (relay -> every box)
  CSRP — a regional partial (relay -> committer relay)

Validation discipline: `decode_*` parses and bounds-checks the ENTIRE blob
before returning; callers never fold a half-validated frame. Anything
malformed raises `CsrdaWireError` naming the field — a rejected contribution
must never mutate an accumulator, and a truncated result must never be
half-applied.

The 4-bit value packing here is the honest wire form of the codec the
collective already accounts for: `_encode_block_packet` stores int4-range
values in int8 tensors and int32 block-local indices, and its `payload_bits`
metric always assumed nibble packing — this module is where that assumption
becomes bytes. Dequantization is bit-identical to the torch codec's
`reconstruction` (pinned by test): the relay folds exactly the values a
gather peer would have reconstructed.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

import numpy as np

CSRC_MAGIC = 0x43535243  # "CSRC"
CSRR_MAGIC = 0x43535252  # "CSRR"
CSRP_MAGIC = 0x43535250  # "CSRP"
# v2 (composition-tagged contributions, the §5.5 fork-to-benign design):
# CSRC carries the sender's per-fragment APPLIED-SEQUENCE watermark and
# CSRR echoes it per contributor, so ref-hash pluralities group by
# composition. Strict version checks on all three frames make the flip
# fleet-uniform and mismatches loud.
WIRE_VERSION = 2

# result_dtype codes (CSRR)
RESULT_F32 = 0
RESULT_F16 = 1
RESULT_INT8 = 2
# hq4: the SAME 4-bit block-absmax quantizer the validated uplink codec uses
# (`_encode_block_packet` at value_bits=4: scale = absmax/7 clamped, values
# round-clamped to [-7, 7], int4-packed two per byte). The relay merges in
# fp32 and re-encodes the merged tensors with this rule, so both directions
# of the lane speak the recipe-validated codec. Added 2026-08-10 by user
# direction (supersedes the §11 deferral); additive dtype code — an
# older decoder NACKs the unknown code loudly, never misparses.
RESULT_HQ4 = 3
_HQ4_QMAX = 7.0
_HQ4_SCALE_FLOOR = 1e-12  # mirrors the torch codec's clamp(min=1e-12)

# layout codes (CSRR, per tensor)
LAYOUT_DENSE = 0
LAYOUT_SPARSE = 1

LANE_NORMAL = 0
LANE_SENSITIVE = 1

# f16 payloads are stored as value/scale with scale = absmax / _F16_TARGET,
# keeping the largest magnitude well inside f16 range while using the mantissa.
_F16_TARGET = 32768.0

_F32_MAX = float(np.finfo(np.float32).max)
_MAX_BLOCK_SIZE = 65535  # u16 block-local indices AND u16 per-block counts
_MAX_KEYS = 4096
_SUMMARY_LEN = 8
_COS_STATS = 6

_CSRC_HEAD = struct.Struct("<IHHIQIQQQQQIBH")
# magic, version, flags, fragment_id, boundary_index, box_id,
# geometry_hash, semantic_hash, topology_digest, ref_hash, applied_seq,
# block_size, value_bits, n_keys
_CSRC_KEY = struct.Struct("<QIB")          # numel, n_blocks, lane
_CSRC_PKT = struct.Struct("<BH")           # sparse, k

_CSRR_HEAD = struct.Struct("<IHHIQQQQIIIBH")
# magic, version, flags, fragment_id, boundary_index, semantic_hash,
# geometry_hash, topology_digest, n_contrib, n_nz, block_size,
# result_dtype, n_keys
_CSRR_KEY = struct.Struct("<QB")           # numel, lane

_CSRP_HEAD = struct.Struct("<IHHIQQQIQI")
# magic, version, flags, fragment_id, boundary_index, semantic_hash,
# geometry_hash, block_size, topology_digest, n_contrib


class CsrdaWireError(RuntimeError):
    """A frame failed structural validation. Nothing was folded/applied."""


# --------------------------------------------------------------------------
# int4 nibble packing (two's complement, low nibble first)
# --------------------------------------------------------------------------

def pack_int4(values: np.ndarray) -> bytes:
    """int8 array with values in [-8, 7] -> nibble-packed bytes."""
    flat = np.ascontiguousarray(values, dtype=np.int8).reshape(-1)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
    low = (flat[0::2] & 0x0F).astype(np.uint8)
    high = ((flat[1::2] & 0x0F).astype(np.uint8) << 4).astype(np.uint8)
    return (low | high).tobytes()


def unpack_int4(payload: np.ndarray, count: int) -> np.ndarray:
    """Nibble-packed bytes -> int8 array of `count` values in [-8, 7]."""
    raw = np.frombuffer(payload, dtype=np.uint8)
    if raw.size * 2 < count:
        raise CsrdaWireError(
            f"int4 payload holds {raw.size * 2} values, need {count}"
        )
    low = (raw & 0x0F).astype(np.int8)
    high = ((raw >> 4) & 0x0F).astype(np.int8)
    low = np.where(low > 7, low - 16, low).astype(np.int8)
    high = np.where(high > 7, high - 16, high).astype(np.int8)
    out = np.empty(raw.size * 2, dtype=np.int8)
    out[0::2] = low
    out[1::2] = high
    return out[:count]


# --------------------------------------------------------------------------
# hashes
# --------------------------------------------------------------------------

def _blake8(payload: bytes) -> int:
    return int.from_bytes(
        hashlib.blake2b(payload, digest_size=8).digest(), "little"
    )


def geometry_hash(
    keys: list,
    *,
    block_size: int,
    value_bits: int,
) -> int:
    """Structural identity of a fragment: ordered (name, numel, lane) tuples.

    Deliberately EXCLUDES per-key k/density: the merge math tolerates
    heterogeneous density across boxes (each contribution is self-describing),
    and hashing k would shatter rounds during a rolling density change. What
    must never differ silently — which tensors, their sizes, their lane
    assignment, the block geometry — is exactly what is hashed.
    """
    parts = [b"csrda-geom-v1", struct.pack("<IB", int(block_size), int(value_bits))]
    for name, numel, lane in keys:
        parts.append(
            struct.pack("<H", len(name.encode()))
            + name.encode()
            + struct.pack("<QB", int(numel), int(lane))
        )
    return _blake8(b"".join(parts))


def semantic_hash(fields: dict) -> int:
    """Apply-semantics digest (WSC_CSRDA_MERGE.md §2.4).

    Canonical serialization: sorted keys, `repr` for values (stable for the
    ints/floats/bools/strings/tuples that appear in a
    `CoupledSparseRDAConfig`). Any config field that steers the shared
    ref/momentum recursion belongs in `fields`; boundary-derived values do
    not (they derive from the round identity).
    """
    text = ";".join(f"{key}={fields[key]!r}" for key in sorted(fields))
    return _blake8(b"csrda-sem-v1|" + text.encode())


def topology_digest(backbones: list) -> int:
    """Digest of a relay's sorted backbone endpoint list."""
    return _blake8(b"csrda-topo-v1|" + "|".join(sorted(backbones)).encode())


# --------------------------------------------------------------------------
# CSRC — contribution
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Packet:
    """One tensor's codec output, exactly as `_encode_block_packet` shapes it.

    values: int8 [n_blocks, k] for value_bits 4/8, f16/f32 for 16/32
    scales: f32 [n_blocks] (value_bits < 16 only, else None)
    indices: u16-compatible [n_blocks, k] block-local (sparse only, else None)
    """

    sparse: bool
    k: int
    values: np.ndarray
    scales: np.ndarray | None
    indices: np.ndarray | None


@dataclass(frozen=True)
class ContributionKey:
    numel: int
    n_blocks: int
    lane: int
    fresh: Packet
    debt: Packet | None


@dataclass(frozen=True)
class Contribution:
    fragment_id: int
    boundary_index: int
    box_id: int
    geometry_hash: int
    semantic_hash: int
    topology_digest: int
    ref_hash: int
    summary: np.ndarray  # f32[8]
    block_size: int
    value_bits: int
    keys: list
    # per-fragment applied-sequence watermark at encode (wire v2): which
    # composition of prior merges this contribution's reference reflects
    applied_seq: int = 0


def sorted_packet(pkt: Packet) -> Packet:
    """The same sparse packet with every block's entries in ascending position order (values moved
    with their positions). Dequantisation scatters by position, so the content is unchanged; a frame
    written from sorted packets is what ``csrc_compact`` can code. A dense packet is returned as is;
    a duplicated position is refused."""
    if not pkt.sparse or pkt.indices is None:
        return pkt
    indices = np.ascontiguousarray(pkt.indices)
    if indices.ndim != 2:
        raise CsrdaWireError("sorted_packet: indices must be [n_blocks, k]")
    values = np.ascontiguousarray(pkt.values).reshape(indices.shape)
    order = np.argsort(indices, axis=1, kind="stable")
    idx_sorted = np.take_along_axis(indices, order, axis=1)
    if indices.shape[1] > 1 and np.any(idx_sorted[:, 1:] == idx_sorted[:, :-1]):
        raise CsrdaWireError("sorted_packet: duplicate index within a block")
    return Packet(sparse=True, k=pkt.k, values=np.take_along_axis(values, order, axis=1), scales=pkt.scales,
                  indices=idx_sorted)


def _value_dtype(value_bits: int) -> np.dtype:
    if value_bits in (4, 8):
        return np.dtype(np.int8)
    if value_bits == 16:
        return np.dtype(np.float16)
    if value_bits == 32:
        return np.dtype(np.float32)
    raise CsrdaWireError(f"unsupported value_bits={value_bits}")


def _encode_packet(pkt: Packet, *, n_blocks: int, value_bits: int) -> bytes:
    count = n_blocks * pkt.k
    values = np.ascontiguousarray(pkt.values).reshape(-1)
    if values.size != count:
        raise CsrdaWireError(
            f"packet values hold {values.size} entries, expected {count}"
        )
    parts = [_CSRC_PKT.pack(1 if pkt.sparse else 0, pkt.k)]
    if value_bits == 4:
        parts.append(pack_int4(values))
    else:
        parts.append(values.astype(_value_dtype(value_bits)).tobytes())
    if value_bits < 16:
        scales = np.ascontiguousarray(pkt.scales, dtype=np.float32).reshape(-1)
        if scales.size != n_blocks:
            raise CsrdaWireError(
                f"packet scales hold {scales.size} entries, expected {n_blocks}"
            )
        parts.append(scales.tobytes())
    if pkt.sparse:
        indices = np.ascontiguousarray(pkt.indices).reshape(-1)
        if indices.size != count:
            raise CsrdaWireError(
                f"packet indices hold {indices.size} entries, expected {count}"
            )
        parts.append(indices.astype(np.uint16).tobytes())
    return b"".join(parts)


def _encode_packet_auto(
    pkt: Packet, *, n_blocks: int, block_size: int, value_bits: int
) -> bytes:
    """Pick the smaller lossless index form for a sparse packet."""
    import os as _os

    if (
        pkt.sparse
        # Default OFF (Review review 2026-08-23, P0 #6): WIRE_VERSION is
        # unchanged, so an old relay decoder NACKs sparse=2 and the client
        # treats a malformed-contribution NACK as fatal. Enable per generation
        # only after every relay PROCESS (not just its files) runs the new
        # decoder. ae57+ relays were restarted with it; the wrapper opts in.
        and _os.environ.get("MESH_PX_CSRDA_BITMAP_INDEX", "0") == "1"
        and _bitmap_cheaper(pkt.k, block_size)
    ):
        return _encode_packet_bitmap(
            pkt, n_blocks=n_blocks, block_size=block_size, value_bits=value_bits
        )
    return _encode_packet(pkt, n_blocks=n_blocks, value_bits=value_bits)


def _bitmap_cheaper(k: int, block_size: int) -> bool:
    """u16 index list costs 16*k bits/block; a bitmap costs block_size bits.

    Crossover is k/block_size = 1/16 = 6.25%. Production csrda runs
    density 0.125 on 4096-wide blocks (k=512): 1024 B of u16 vs 512 B of
    bitmap, exactly 2x on the index half of every sparse packet.
    """
    return 16 * int(k) > int(block_size)


def _encode_packet_bitmap(
    pkt: Packet, *, n_blocks: int, block_size: int, value_bits: int
) -> bytes:
    """Sparse packet with a per-block occupancy BITMAP instead of u16 indices.

    Lossless wire-format change (2026-08-23, Review rank 4): decoded indices
    and values are bit-identical to the u16 form. Values are re-ordered to
    ascending index within each block so the bitmap's natural scan order
    recovers them; that permutation is invisible to every consumer because
    `dequantize_packet` scatters by index. Header `sparse` byte = 2 marks
    the format, so an old decoder rejects it loudly (frame-versioned) rather
    than misreading it.
    """
    count = n_blocks * pkt.k
    values = np.ascontiguousarray(pkt.values).reshape(n_blocks, pkt.k)
    indices = np.ascontiguousarray(pkt.indices).reshape(n_blocks, pkt.k)
    if values.size != count or indices.size != count:
        raise CsrdaWireError("bitmap packet: values/indices size mismatch")
    if int(indices.max(initial=0)) >= block_size:
        raise CsrdaWireError("bitmap packet: index >= block_size")
    order = np.argsort(indices, axis=1, kind="stable")
    idx_sorted = np.take_along_axis(indices, order, axis=1)
    val_sorted = np.take_along_axis(values, order, axis=1)
    if pkt.k > 1 and np.any(idx_sorted[:, 1:] == idx_sorted[:, :-1]):
        raise CsrdaWireError("bitmap packet: duplicate index within a block")
    bits = np.zeros((n_blocks, block_size), dtype=np.uint8)
    np.put_along_axis(bits, idx_sorted.astype(np.int64), 1, axis=1)
    bitmap = np.packbits(bits, axis=1, bitorder="little")  # [n_blocks, block_size/8]
    parts = [_CSRC_PKT.pack(2, pkt.k)]
    flat = val_sorted.reshape(-1)
    if value_bits == 4:
        parts.append(pack_int4(flat))
    else:
        parts.append(flat.astype(_value_dtype(value_bits)).tobytes())
    if value_bits < 16:
        scales = np.ascontiguousarray(pkt.scales, dtype=np.float32).reshape(-1)
        if scales.size != n_blocks:
            raise CsrdaWireError(
                f"packet scales hold {scales.size} entries, expected {n_blocks}"
            )
        parts.append(scales.tobytes())
    parts.append(np.ascontiguousarray(bitmap).tobytes())
    return b"".join(parts)


class _Reader:
    """Bounds-checked cursor over a blob. Every read names its field."""

    def __init__(self, blob: bytes) -> None:
        self.blob = blob
        self.offset = 0

    def struct(self, fmt: struct.Struct, field: str):
        if self.offset + fmt.size > len(self.blob):
            raise CsrdaWireError(f"truncated at {field}")
        out = fmt.unpack_from(self.blob, self.offset)
        self.offset += fmt.size
        return out

    def array(self, dtype, count: int, field: str) -> np.ndarray:
        nbytes = int(np.dtype(dtype).itemsize) * int(count)
        if count < 0 or self.offset + nbytes > len(self.blob):
            raise CsrdaWireError(f"truncated at {field}")
        out = np.frombuffer(self.blob, dtype=dtype, count=int(count),
                            offset=self.offset)
        self.offset += nbytes
        return out

    def raw(self, nbytes: int, field: str) -> np.ndarray:
        if nbytes < 0 or self.offset + nbytes > len(self.blob):
            raise CsrdaWireError(f"truncated at {field}")
        out = np.frombuffer(self.blob, dtype=np.uint8, count=nbytes,
                            offset=self.offset)
        self.offset += nbytes
        return out

    def done(self, frame: str) -> None:
        if self.offset != len(self.blob):
            raise CsrdaWireError(
                f"{frame} carries {len(self.blob) - self.offset} trailing bytes"
            )


def _decode_packet(
    reader: _Reader, *, numel: int, n_blocks: int, block_size: int,
    value_bits: int, field: str,
) -> Packet:
    sparse_flag, k = reader.struct(_CSRC_PKT, f"{field}.head")
    if sparse_flag not in (0, 1, 2):
        raise CsrdaWireError(f"{field}: bad sparse flag {sparse_flag}")
    sparse = sparse_flag != 0
    bitmap_form = sparse_flag == 2
    if k < 1 or k > block_size:
        raise CsrdaWireError(f"{field}: k={k} outside [1, {block_size}]")
    if not sparse and k != block_size:
        raise CsrdaWireError(f"{field}: dense packet with k={k} != block_size")
    count = n_blocks * k
    if value_bits == 4:
        packed = reader.raw((count + 1) // 2, f"{field}.values")
        values = unpack_int4(packed, count).reshape(n_blocks, k)
    else:
        values = reader.array(
            _value_dtype(value_bits), count, f"{field}.values"
        ).reshape(n_blocks, k)
        if value_bits >= 16 and not np.all(np.isfinite(values.astype(np.float32))):
            raise CsrdaWireError(f"{field}: non-finite values")
    scales = None
    if value_bits < 16:
        scales = reader.array(np.float32, n_blocks, f"{field}.scales")
        if not np.all(np.isfinite(scales)) or np.any(scales < 0):
            raise CsrdaWireError(f"{field}: scales must be finite and >= 0")
        # Overflow gate: values and scales can each be finite while their
        # PRODUCT overflows f32 to inf during dequantization -- which would
        # poison the accumulator sums and make the round's result encode
        # deterministically unencodable at commit. One box must never be
        # able to do that (its delta belongs in local EF); refuse at the
        # wire, before anything folds.
        absmax = np.abs(values.astype(np.int32)).max(axis=1).astype(np.float64)
        if np.any(absmax * scales.astype(np.float64) > _F32_MAX):
            raise CsrdaWireError(
                f"{field}: dequantized magnitude overflows f32"
            )
    indices = None
    # The two invariants q_i recomputation stands on (`packet_norm_sq` ==
    # ||reconstruction||^2): indices unique per block (a duplicate is
    # OVERWRITTEN by the scatter but still counted by the norm) and padding
    # positions carrying exact zeros (they are CUT from the reconstruction
    # but counted by the norm). The in-tree codec satisfies both by
    # construction; a hostile packet violating either would silently fold a
    # mis-scaled direction, so both are wire-invalid.
    valid_tail = numel - (n_blocks - 1) * block_size
    if sparse and bitmap_form:
        # Bitmap index form (2026-08-23): block_size bits per block, little
        # bit order, expanded back to the SAME [n_blocks, k] index array the
        # u16 form carries. Values were written in ascending-index order.
        nbytes_per_block = (block_size + 7) // 8
        packed = reader.raw(n_blocks * nbytes_per_block, f"{field}.bitmap")
        bits = np.unpackbits(
            np.frombuffer(packed, dtype=np.uint8).reshape(n_blocks, nbytes_per_block),
            axis=1, bitorder="little",
        )[:, :block_size]
        popcount = bits.sum(axis=1)
        if np.any(popcount != k):
            raise CsrdaWireError(
                f"{field}: bitmap popcount != k "
                f"(min {int(popcount.min())}, max {int(popcount.max())}, k {k})"
            )
        indices = np.nonzero(bits)[1].reshape(n_blocks, k).astype(np.uint16)
    elif sparse:
        indices = reader.array(np.uint16, count, f"{field}.indices").reshape(
            n_blocks, k
        )
        if int(indices.max(initial=0)) >= block_size:
            raise CsrdaWireError(f"{field}: index >= block_size")
        # A block whose indices rise strictly cannot hold one twice (the in-tree codec writes them
        # so): one comparison pass settles it.  Any other order is sorted and judged as before.
        if k > 1 and not bool(np.all(indices[:, 1:] > indices[:, :-1])):
            ordered = np.sort(indices, axis=1)
            if np.any(ordered[:, 1:] == ordered[:, :-1]):
                raise CsrdaWireError(
                    f"{field}: duplicate index within a block"
                )
    if sparse:
        # Applies to BOTH sparse forms (u16 and bitmap). Review review
        # 2026-08-23: the bitmap branch skipped this, so a hostile or buggy
        # packet could carry a nonzero value at a padding position that the
        # reconstruction cuts but `packet_norm_sq` still counts.
        if valid_tail < block_size:
            padding = indices[-1] >= valid_tail
            if np.any(values[-1][padding] != 0):
                raise CsrdaWireError(
                    f"{field}: nonzero value at padding position"
                )
    elif valid_tail < block_size and np.any(values[-1, valid_tail:] != 0):
        raise CsrdaWireError(f"{field}: nonzero value at padding position")
    return Packet(sparse=sparse, k=k, values=values, scales=scales,
                  indices=indices)


def encode_contribution(contrib: Contribution) -> bytes:
    summary = np.ascontiguousarray(contrib.summary, dtype=np.float32).reshape(-1)
    if summary.size != _SUMMARY_LEN:
        raise CsrdaWireError(
            f"summary holds {summary.size} values, expected {_SUMMARY_LEN}"
        )
    if not np.all(np.isfinite(summary)):
        raise CsrdaWireError("summary must be finite")
    if not contrib.keys or len(contrib.keys) > _MAX_KEYS:
        raise CsrdaWireError(f"contribution carries {len(contrib.keys)} keys")
    parts = [
        _CSRC_HEAD.pack(
            CSRC_MAGIC, WIRE_VERSION, 0,
            contrib.fragment_id, contrib.boundary_index, contrib.box_id,
            contrib.geometry_hash, contrib.semantic_hash,
            contrib.topology_digest, contrib.ref_hash,
            int(contrib.applied_seq),
            contrib.block_size, contrib.value_bits, len(contrib.keys),
        ),
        summary.tobytes(),
    ]
    for key in contrib.keys:
        expected_blocks = -(-key.numel // contrib.block_size)
        if key.n_blocks != expected_blocks:
            raise CsrdaWireError(
                f"key n_blocks={key.n_blocks} != ceil({key.numel}/"
                f"{contrib.block_size})"
            )
        parts.append(_CSRC_KEY.pack(key.numel, key.n_blocks, key.lane))
        parts.append(
            _encode_packet_auto(key.fresh, n_blocks=key.n_blocks,
                                block_size=contrib.block_size,
                                value_bits=contrib.value_bits)
        )
        if key.debt is None:
            parts.append(struct.pack("<B", 0))
        else:
            parts.append(struct.pack("<B", 1))
            parts.append(
                _encode_packet_auto(key.debt, n_blocks=key.n_blocks,
                                    block_size=contrib.block_size,
                                    value_bits=contrib.value_bits)
            )
    return b"".join(parts)


def encode_contribution_buffered(contrib: Contribution) -> bytes:
    """BYTE-IDENTICAL to `encode_contribution`, assembled into ONE
    preallocated buffer (175k package, MESH_PX_CSRDA_ENCODE_OFFGIL).

    The default encoder builds ~6 python bytes objects per key (x ~20+
    keys) and joins them — every `.tobytes()` and the final join is a
    GIL-held memcpy. This path computes the total size once, allocates a
    single numpy buffer, and lands each section with large-block
    `np.copyto`/buffer writes — numpy releases the GIL for the big copies,
    so the async encode worker stops stalling the training thread at the
    QB/step boundary. Golden-parity pinned by test (identical bytes,
    identical blake2b) — flip is a pure perf decision.
    """
    parts = _contribution_parts(contrib)
    total = sum(len(part) for part in parts)
    out = np.empty(total, dtype=np.uint8)
    offset = 0
    for part in parts:
        n = len(part)
        np.copyto(
            out[offset:offset + n],
            np.frombuffer(part, dtype=np.uint8),
        )
        offset += n
    return out.tobytes()


def _contribution_parts(contrib: Contribution) -> list:
    """The exact byte sections `encode_contribution` emits, unjoined."""
    summary = np.ascontiguousarray(contrib.summary, dtype=np.float32).reshape(-1)
    if summary.size != _SUMMARY_LEN:
        raise CsrdaWireError(
            f"summary holds {summary.size} values, expected {_SUMMARY_LEN}"
        )
    if not np.all(np.isfinite(summary)):
        raise CsrdaWireError("summary must be finite")
    if not contrib.keys or len(contrib.keys) > _MAX_KEYS:
        raise CsrdaWireError(f"contribution carries {len(contrib.keys)} keys")
    parts = [
        _CSRC_HEAD.pack(
            CSRC_MAGIC, WIRE_VERSION, 0,
            contrib.fragment_id, contrib.boundary_index, contrib.box_id,
            contrib.geometry_hash, contrib.semantic_hash,
            contrib.topology_digest, contrib.ref_hash,
            int(contrib.applied_seq),
            contrib.block_size, contrib.value_bits, len(contrib.keys),
        ),
        summary.tobytes(),
    ]
    for key in contrib.keys:
        expected_blocks = -(-key.numel // contrib.block_size)
        if key.n_blocks != expected_blocks:
            raise CsrdaWireError(
                f"key n_blocks={key.n_blocks} != ceil({key.numel}/"
                f"{contrib.block_size})"
            )
        parts.append(_CSRC_KEY.pack(key.numel, key.n_blocks, key.lane))
        parts.append(
            _encode_packet_auto(key.fresh, n_blocks=key.n_blocks,
                                block_size=contrib.block_size,
                                value_bits=contrib.value_bits)
        )
        if key.debt is None:
            parts.append(struct.pack("<B", 0))
        else:
            parts.append(struct.pack("<B", 1))
            parts.append(
                _encode_packet_auto(key.debt, n_blocks=key.n_blocks,
                                    block_size=contrib.block_size,
                                    value_bits=contrib.value_bits)
            )
    return parts


def peek_contribution(blob: bytes) -> dict:
    """Header-only peek for server admission/round bookkeeping. Cheap."""
    if len(blob) < _CSRC_HEAD.size:
        raise CsrdaWireError("truncated CSRC header")
    (magic, version, _flags, fragment_id, boundary_index, box_id,
     geom, sem, topo, ref_hash, applied_seq, block_size, value_bits,
     n_keys) = _CSRC_HEAD.unpack_from(blob, 0)
    if magic != CSRC_MAGIC:
        raise CsrdaWireError("not a CSRC frame")
    if version != WIRE_VERSION:
        raise CsrdaWireError(f"unsupported CSRC version {version}")
    return {
        "fragment_id": int(fragment_id),
        "boundary_index": int(boundary_index),
        "box_id": int(box_id),
        "geometry_hash": int(geom),
        "semantic_hash": int(sem),
        "topology_digest": int(topo),
        "ref_hash": int(ref_hash),
        "applied_seq": int(applied_seq),
        "block_size": int(block_size),
        "value_bits": int(value_bits),
        "n_keys": int(n_keys),
    }


def decode_contribution(blob: bytes) -> Contribution:
    reader = _Reader(blob)
    (magic, version, _flags, fragment_id, boundary_index, box_id,
     geom, sem, topo, ref_hash, applied_seq, block_size, value_bits,
     n_keys) = reader.struct(_CSRC_HEAD, "CSRC.header")
    if magic != CSRC_MAGIC:
        raise CsrdaWireError("not a CSRC frame")
    if version != WIRE_VERSION:
        raise CsrdaWireError(f"unsupported CSRC version {version}")
    if not 1 <= block_size <= _MAX_BLOCK_SIZE:
        raise CsrdaWireError(f"block_size {block_size} outside [1, 65535]")
    _value_dtype(value_bits)
    if not 1 <= n_keys <= _MAX_KEYS:
        raise CsrdaWireError(f"n_keys {n_keys} outside [1, {_MAX_KEYS}]")
    summary = reader.array(np.float32, _SUMMARY_LEN, "CSRC.summary").copy()
    if not np.all(np.isfinite(summary)):
        raise CsrdaWireError("CSRC.summary must be finite")
    keys = []
    for key_index in range(n_keys):
        numel, n_blocks, lane = reader.struct(
            _CSRC_KEY, f"CSRC.key[{key_index}]"
        )
        if numel < 1:
            raise CsrdaWireError(f"CSRC.key[{key_index}]: numel {numel}")
        if n_blocks != -(-numel // block_size):
            raise CsrdaWireError(
                f"CSRC.key[{key_index}]: n_blocks {n_blocks} inconsistent"
            )
        if lane not in (LANE_NORMAL, LANE_SENSITIVE):
            raise CsrdaWireError(f"CSRC.key[{key_index}]: lane {lane}")
        fresh = _decode_packet(
            reader, numel=numel, n_blocks=n_blocks, block_size=block_size,
            value_bits=value_bits, field=f"CSRC.key[{key_index}].fresh",
        )
        (has_debt,) = reader.struct(
            struct.Struct("<B"), f"CSRC.key[{key_index}].has_debt"
        )
        if has_debt not in (0, 1):
            raise CsrdaWireError(f"CSRC.key[{key_index}]: has_debt {has_debt}")
        debt = None
        if has_debt:
            debt = _decode_packet(
                reader, numel=numel, n_blocks=n_blocks, block_size=block_size,
                value_bits=value_bits, field=f"CSRC.key[{key_index}].debt",
            )
        keys.append(
            ContributionKey(numel=int(numel), n_blocks=int(n_blocks),
                            lane=int(lane), fresh=fresh, debt=debt)
        )
    reader.done("CSRC")
    return Contribution(
        fragment_id=int(fragment_id), boundary_index=int(boundary_index),
        box_id=int(box_id), geometry_hash=int(geom), semantic_hash=int(sem),
        topology_digest=int(topo), ref_hash=int(ref_hash), summary=summary,
        block_size=int(block_size), value_bits=int(value_bits), keys=keys,
        applied_seq=int(applied_seq),
    )


def dequantize_packet(
    pkt: Packet, *, numel: int, n_blocks: int, block_size: int,
) -> tuple:
    """Packet -> (flat f32[numel] reconstruction, bool[numel] touched mask).

    Bit-identical to the torch codec's `reconstruction` (pinned by test):
    int values * per-block f32 scales, scattered into zero blocks, flattened
    and cut at numel. Padding positions in the final block are dropped.
    """
    if pkt.values.dtype == np.int8:
        selected = pkt.values.astype(np.float32) * pkt.scales[:, None]
    else:
        selected = pkt.values.astype(np.float32)
    blocks = np.zeros((n_blocks, block_size), dtype=np.float32)
    mask_blocks = np.zeros((n_blocks, block_size), dtype=bool)
    if pkt.sparse:
        np.put_along_axis(blocks, pkt.indices.astype(np.int64), selected, axis=1)
        np.put_along_axis(mask_blocks, pkt.indices.astype(np.int64), True, axis=1)
    else:
        blocks[:] = selected
        mask_blocks[:] = True
    return blocks.reshape(-1)[:numel], mask_blocks.reshape(-1)[:numel]


def packet_norm_sq(pkt: Packet) -> float:
    """Sum of squares of the dequantized values, WITHOUT materializing the
    dense reconstruction. Equals ||reconstruction||^2 because top-k indices
    are unique per block and padding dequantizes to exact zeros -- both
    ENFORCED by `_decode_packet`, so the equality holds for every packet
    that passed the wire, not just well-behaved ones."""
    if pkt.values.dtype == np.int8:
        selected = pkt.values.astype(np.float32) * pkt.scales[:, None]
    else:
        selected = pkt.values.astype(np.float32)
    return float(np.sum(np.square(selected, dtype=np.float32), dtype=np.float64))


# --------------------------------------------------------------------------
# CSRR — committed result
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ResultTensor:
    """A merged SUM tensor (fresh or debt) plus its union mask."""

    values: np.ndarray   # f32 [numel]
    touched: np.ndarray  # bool [numel]


@dataclass(frozen=True)
class ResultKey:
    numel: int
    lane: int
    fresh: ResultTensor
    debt: ResultTensor | None


@dataclass(frozen=True)
class MergedResult:
    fragment_id: int
    boundary_index: int
    semantic_hash: int
    geometry_hash: int
    topology_digest: int
    n_contrib: int
    n_nz: int
    box_ids: np.ndarray       # u32 [n_contrib], sorted
    raw_norms: np.ndarray     # f32 [n_contrib], box-id order
    ref_hashes: np.ndarray    # u64 [n_contrib], box-id order
    sum_raw_norms: float
    cos_stats: np.ndarray     # f32/f64 [6, 3]: (sum, min, max) per cosine
    block_size: int
    result_dtype: int
    keys: list
    applied_seqs: np.ndarray | None = None  # u64 [n_contrib] (wire v2)


def _dense_bytes(numel: int, n_blocks: int, dtype_code: int) -> int:
    if dtype_code == RESULT_F32:
        return 4 * numel
    if dtype_code == RESULT_F16:
        return 4 + 2 * numel
    if dtype_code == RESULT_HQ4:
        return 4 * n_blocks + (numel + 1) // 2  # scales + nibble-packed
    return 4 * n_blocks + numel  # int8: per-block scales + values


def _sparse_bytes(numel: int, n_blocks: int, nnz: int, dtype_code: int) -> int:
    base = 2 * n_blocks + 2 * nnz  # per-block counts + indices
    if dtype_code == RESULT_F32:
        return base + 4 * nnz
    if dtype_code == RESULT_F16:
        return base + 4 + 2 * nnz
    if dtype_code == RESULT_HQ4:
        return base + 4 * n_blocks + (nnz + 1) // 2
    return base + 4 * n_blocks + nnz


def encode_result(result: MergedResult) -> bytes:
    n_contrib = int(result.n_contrib)
    box_ids = np.ascontiguousarray(result.box_ids, dtype=np.uint32)
    if box_ids.size != n_contrib or (
        n_contrib > 1 and np.any(np.diff(box_ids.astype(np.int64)) <= 0)
    ):
        raise CsrdaWireError("box_ids must be sorted unique, one per contributor")
    raw_norms = np.ascontiguousarray(result.raw_norms, dtype=np.float32)
    ref_hashes = np.ascontiguousarray(result.ref_hashes, dtype=np.uint64)
    applied_seqs = np.ascontiguousarray(
        result.applied_seqs
        if result.applied_seqs is not None
        else np.zeros(n_contrib, dtype=np.uint64),
        dtype=np.uint64,
    )
    if (
        raw_norms.size != n_contrib
        or ref_hashes.size != n_contrib
        or applied_seqs.size != n_contrib
    ):
        raise CsrdaWireError("per-contributor scalar lists must match n_contrib")
    cos = np.ascontiguousarray(result.cos_stats, dtype=np.float64)
    if cos.shape != (_COS_STATS, 3):
        raise CsrdaWireError("cos_stats must be [6, 3]")
    parts = [
        _CSRR_HEAD.pack(
            CSRR_MAGIC, WIRE_VERSION, 0,
            result.fragment_id, result.boundary_index,
            result.semantic_hash, result.geometry_hash,
            result.topology_digest,
            n_contrib, result.n_nz, result.block_size,
            result.result_dtype, len(result.keys),
        ),
        box_ids.tobytes(),
        raw_norms.tobytes(),
        ref_hashes.tobytes(),
        applied_seqs.tobytes(),
        struct.pack("<d", float(result.sum_raw_norms)),
    ]
    for row in range(_COS_STATS):
        parts.append(
            struct.pack("<dff", float(cos[row, 0]), float(cos[row, 1]),
                        float(cos[row, 2]))
        )
    for key in result.keys:
        parts.append(_CSRR_KEY.pack(key.numel, key.lane))
        parts.append(
            _encode_result_tensor(
                key.fresh, numel=key.numel, block_size=result.block_size,
                dtype_code=result.result_dtype,
            )
        )
        if key.debt is None:
            parts.append(struct.pack("<B", 0))
        else:
            parts.append(struct.pack("<B", 1))
            parts.append(
                _encode_result_tensor(
                    key.debt, numel=key.numel, block_size=result.block_size,
                    dtype_code=result.result_dtype,
                )
            )
    return b"".join(parts)


def _encode_result_tensor(
    tensor: ResultTensor, *, numel: int, block_size: int, dtype_code: int,
) -> bytes:
    flat = np.ascontiguousarray(tensor.values, dtype=np.float32).reshape(-1)
    touched = np.ascontiguousarray(tensor.touched, dtype=bool).reshape(-1)
    if flat.size != numel or touched.size != numel:
        raise CsrdaWireError("result tensor size mismatch")
    if dtype_code == RESULT_HQ4:
        from mesh.native import native_kernels_enabled
        if native_kernels_enabled(kernel="trunk_merge"):
            from mesh.native.trunk_merge import encode_hq4_result_tensor_native
            try:
                return encode_hq4_result_tensor_native(flat, touched, block_size=block_size)
            except ValueError as exc:
                raise CsrdaWireError(str(exc)) from None
    if not np.all(np.isfinite(flat)):
        raise CsrdaWireError("result tensor must be finite")
    n_blocks = -(-numel // block_size)
    nnz = int(np.count_nonzero(touched))
    layout = (
        LAYOUT_SPARSE
        if _sparse_bytes(numel, n_blocks, nnz, dtype_code)
        < _dense_bytes(numel, n_blocks, dtype_code)
        else LAYOUT_DENSE
    )
    padded = np.zeros(n_blocks * block_size, dtype=np.float32)
    padded[:numel] = flat
    blocks = padded.reshape(n_blocks, block_size)
    # Per-block absmax over the whole block equals absmax over the union
    # entries: untouched positions are exact zeros in a sum of scatters.
    absmax = np.abs(blocks).max(axis=1)

    parts = [struct.pack("<B", layout)]
    if layout == LAYOUT_DENSE:
        if dtype_code == RESULT_F32:
            parts.append(flat.tobytes())
        elif dtype_code == RESULT_F16:
            scale = float(absmax.max() / _F16_TARGET) or 1.0
            parts.append(struct.pack("<f", scale))
            parts.append((flat / np.float32(scale)).astype(np.float16).tobytes())
        elif dtype_code == RESULT_HQ4:
            # The validated uplink quantizer, applied to the merged sums:
            # scale = absmax/7 (floored like the torch codec), values
            # round-clamped to [-7, 7], nibble-packed. All-zero blocks keep
            # exact zeros (0 / floor scale rounds to 0).
            scales = np.maximum(absmax / _HQ4_QMAX, _HQ4_SCALE_FLOOR)
            parts.append(scales.astype(np.float32).tobytes())
            quantized = np.clip(
                np.round(blocks / scales[:, None]), -_HQ4_QMAX, _HQ4_QMAX
            ).astype(np.int8)
            parts.append(pack_int4(quantized.reshape(-1)[:numel]))
        else:
            scales = np.maximum(absmax / 127.0, np.finfo(np.float32).tiny)
            parts.append(scales.astype(np.float32).tobytes())
            quantized = np.clip(
                np.round(blocks / scales[:, None]), -127, 127
            ).astype(np.int8)
            parts.append(quantized.reshape(-1)[:numel].tobytes())
    else:
        padded_mask = np.zeros(n_blocks * block_size, dtype=bool)
        padded_mask[:numel] = touched
        mask_blocks = padded_mask.reshape(n_blocks, block_size)
        counts = mask_blocks.sum(axis=1).astype(np.uint16)
        flat_selected = padded[padded_mask]
        block_local = (
            np.flatnonzero(padded_mask) % block_size
        ).astype(np.uint16)
        parts.append(counts.tobytes())
        parts.append(block_local.tobytes())
        if dtype_code == RESULT_F32:
            parts.append(flat_selected.astype(np.float32).tobytes())
        elif dtype_code == RESULT_F16:
            top = float(np.abs(flat_selected).max()) if nnz else 0.0
            scale = (top / _F16_TARGET) or 1.0
            parts.append(struct.pack("<f", scale))
            parts.append(
                (flat_selected / np.float32(scale)).astype(np.float16).tobytes()
            )
        elif dtype_code == RESULT_HQ4:
            scales = np.maximum(absmax / _HQ4_QMAX, _HQ4_SCALE_FLOOR)
            parts.append(scales.astype(np.float32).tobytes())
            block_of = np.repeat(np.arange(n_blocks), counts.astype(np.int64))
            quantized = np.clip(
                np.round(flat_selected / scales[block_of]),
                -_HQ4_QMAX, _HQ4_QMAX,
            ).astype(np.int8)
            parts.append(pack_int4(quantized))
        else:
            scales = np.maximum(absmax / 127.0, np.finfo(np.float32).tiny)
            parts.append(scales.astype(np.float32).tobytes())
            block_of = np.repeat(np.arange(n_blocks), counts.astype(np.int64))
            quantized = np.clip(
                np.round(flat_selected / scales[block_of]), -127, 127
            ).astype(np.int8)
            parts.append(quantized.tobytes())
    return b"".join(parts)


def _check_hq4_scales(scales: np.ndarray, field: str) -> None:
    """hq4 scales are NORMATIVE: finite and strictly positive (the encoder
    floors at 1e-12). A zero scale would be a silent misencode; a NEGATIVE
    scale would sign-flip every value in its block; a non-finite scale on
    an EMPTY sparse block would evade the final finite-values check because
    it never multiplies anything (Review r2 #4). All wire-invalid."""
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise CsrdaWireError(f"{field}: hq4 scales must be finite and > 0")


def _unpack_hq4_values(packed: np.ndarray, count: int, field: str) -> np.ndarray:
    """Nibble-unpack with the codec's domain enforced: values live in
    [-7, 7] (nibble 0x8 = -8 is OUTSIDE the validated quantizer's range —
    accepting it would silently apply a magnitude the encoder can never
    produce), and an odd count's unused pad nibble must be zero bits (a
    nonzero pad is a forged frame; the encoder always pads with zero)."""
    if count % 2 and packed.size and (int(packed[-1]) >> 4):
        raise CsrdaWireError(f"{field}: nonzero hq4 pad nibble")
    raw = unpack_int4(packed, count)
    if raw.size and int(raw.min()) < -int(_HQ4_QMAX):
        raise CsrdaWireError(f"{field}: hq4 value below -{int(_HQ4_QMAX)}")
    return raw


def _decode_result_tensor(
    reader: _Reader, *, numel: int, block_size: int, dtype_code: int,
    field: str,
) -> ResultTensor:
    (layout,) = reader.struct(struct.Struct("<B"), f"{field}.layout")
    n_blocks = -(-numel // block_size)
    if layout == LAYOUT_DENSE:
        touched = np.ones(numel, dtype=bool)
        if dtype_code == RESULT_F32:
            values = reader.array(np.float32, numel, f"{field}.values").copy()
        elif dtype_code == RESULT_F16:
            (scale,) = reader.struct(struct.Struct("<f"), f"{field}.scale")
            raw = reader.array(np.float16, numel, f"{field}.values")
            values = raw.astype(np.float32) * np.float32(scale)
        elif dtype_code == RESULT_INT8:
            scales = reader.array(np.float32, n_blocks, f"{field}.scales")
            raw = reader.array(np.int8, numel, f"{field}.values")
            padded = np.zeros(n_blocks * block_size, dtype=np.int8)
            padded[:numel] = raw
            values = (
                padded.reshape(n_blocks, block_size).astype(np.float32)
                * scales[:, None]
            ).reshape(-1)[:numel]
        elif dtype_code == RESULT_HQ4:
            scales = reader.array(np.float32, n_blocks, f"{field}.scales")
            _check_hq4_scales(scales, field)
            packed = reader.raw((numel + 1) // 2, f"{field}.values")
            raw = _unpack_hq4_values(packed, numel, field)
            padded = np.zeros(n_blocks * block_size, dtype=np.int8)
            padded[:numel] = raw
            values = (
                padded.reshape(n_blocks, block_size).astype(np.float32)
                * scales[:, None]
            ).reshape(-1)[:numel]
        else:
            raise CsrdaWireError(f"{field}: unknown result dtype {dtype_code}")
    elif layout == LAYOUT_SPARSE:
        counts = reader.array(np.uint16, n_blocks, f"{field}.counts")
        if int(counts.max(initial=0)) > block_size:
            raise CsrdaWireError(f"{field}: block count > block_size")
        nnz = int(counts.astype(np.int64).sum())
        block_local = reader.array(np.uint16, nnz, f"{field}.indices")
        if nnz and int(block_local.max()) >= block_size:
            raise CsrdaWireError(f"{field}: index >= block_size")
        block_of = np.repeat(
            np.arange(n_blocks, dtype=np.int64), counts.astype(np.int64)
        )
        positions = block_of * block_size + block_local.astype(np.int64)
        if nnz and int(positions.max()) >= numel:
            raise CsrdaWireError(f"{field}: position >= numel")
        if dtype_code == RESULT_F32:
            selected = reader.array(np.float32, nnz, f"{field}.values").copy()
        elif dtype_code == RESULT_F16:
            (scale,) = reader.struct(struct.Struct("<f"), f"{field}.scale")
            raw = reader.array(np.float16, nnz, f"{field}.values")
            selected = raw.astype(np.float32) * np.float32(scale)
        elif dtype_code == RESULT_INT8:
            scales = reader.array(np.float32, n_blocks, f"{field}.scales")
            raw = reader.array(np.int8, nnz, f"{field}.values")
            selected = raw.astype(np.float32) * scales[block_of]
        elif dtype_code == RESULT_HQ4:
            scales = reader.array(np.float32, n_blocks, f"{field}.scales")
            _check_hq4_scales(scales, field)
            packed = reader.raw((nnz + 1) // 2, f"{field}.values")
            raw = _unpack_hq4_values(packed, nnz, field)
            selected = raw.astype(np.float32) * scales[block_of]
        else:
            raise CsrdaWireError(f"{field}: unknown result dtype {dtype_code}")
        values = np.zeros(numel, dtype=np.float32)
        values[positions] = selected
        touched = np.zeros(numel, dtype=bool)
        touched[positions] = True
    else:
        raise CsrdaWireError(f"{field}: unknown layout {layout}")
    if not np.all(np.isfinite(values)):
        raise CsrdaWireError(f"{field}: non-finite values")
    return ResultTensor(values=values, touched=touched)


def peek_result_boxes(blob: bytes) -> tuple:
    """(fragment_id, boundary_index, box_ids tuple) from a CSRR header —
    the contributor set sits at a fixed offset right after the head, so
    progress bookkeeping (store min-anchor retention) never pays for a
    full tensor decode. Raises CsrdaWireError on a non-CSRR frame."""
    if len(blob) < _CSRR_HEAD.size:
        raise CsrdaWireError("truncated CSRR header")
    (magic, version, _flags, fragment_id, boundary_index, _sem, _geom,
     _topo, n_contrib, _n_nz, _block, _dtype, _n_keys) = (
        _CSRR_HEAD.unpack_from(blob, 0)
    )
    if magic != CSRR_MAGIC:
        raise CsrdaWireError("not a CSRR frame")
    if version != WIRE_VERSION:
        raise CsrdaWireError(f"unsupported CSRR version {version}")
    if n_contrib < 1 or n_contrib > 1_000_000:
        raise CsrdaWireError(f"CSRR n_contrib {n_contrib}")
    end = _CSRR_HEAD.size + 4 * n_contrib
    if len(blob) < end:
        raise CsrdaWireError("truncated at CSRR.box_ids")
    boxes = np.frombuffer(
        blob, dtype=np.uint32, count=n_contrib, offset=_CSRR_HEAD.size
    )
    return int(fragment_id), int(boundary_index), tuple(int(b) for b in boxes)


def decode_result(blob: bytes) -> MergedResult:
    reader = _Reader(blob)
    (magic, version, _flags, fragment_id, boundary_index, sem, geom, topo,
     n_contrib, n_nz, block_size, result_dtype, n_keys) = reader.struct(
        _CSRR_HEAD, "CSRR.header"
    )
    if magic != CSRR_MAGIC:
        raise CsrdaWireError("not a CSRR frame")
    if version != WIRE_VERSION:
        raise CsrdaWireError(f"unsupported CSRR version {version}")
    if not 1 <= block_size <= _MAX_BLOCK_SIZE:
        raise CsrdaWireError(f"CSRR block_size {block_size}")
    if result_dtype not in (RESULT_F32, RESULT_F16, RESULT_INT8, RESULT_HQ4):
        raise CsrdaWireError(f"CSRR result_dtype {result_dtype}")
    if n_contrib < 1 or n_nz > n_contrib:
        raise CsrdaWireError(
            f"CSRR contributor counts n_contrib={n_contrib} n_nz={n_nz}"
        )
    if not 1 <= n_keys <= _MAX_KEYS:
        raise CsrdaWireError(f"CSRR n_keys {n_keys}")
    box_ids = reader.array(np.uint32, n_contrib, "CSRR.box_ids").copy()
    if n_contrib > 1 and np.any(np.diff(box_ids.astype(np.int64)) <= 0):
        raise CsrdaWireError("CSRR.box_ids must be sorted unique")
    raw_norms = reader.array(np.float32, n_contrib, "CSRR.raw_norms").copy()
    ref_hashes = reader.array(np.uint64, n_contrib, "CSRR.ref_hashes").copy()
    applied_seqs = reader.array(
        np.uint64, n_contrib, "CSRR.applied_seqs"
    ).copy()
    (sum_raw,) = reader.struct(struct.Struct("<d"), "CSRR.sum_raw_norms")
    if not np.isfinite(sum_raw) or not np.all(np.isfinite(raw_norms)):
        raise CsrdaWireError("CSRR raw norms must be finite")
    cos = np.zeros((_COS_STATS, 3), dtype=np.float64)
    for row in range(_COS_STATS):
        cos[row] = reader.struct(struct.Struct("<dff"), f"CSRR.cos[{row}]")
    keys = []
    for key_index in range(n_keys):
        numel, lane = reader.struct(_CSRR_KEY, f"CSRR.key[{key_index}]")
        if numel < 1 or lane not in (LANE_NORMAL, LANE_SENSITIVE):
            raise CsrdaWireError(f"CSRR.key[{key_index}] header invalid")
        fresh = _decode_result_tensor(
            reader, numel=numel, block_size=block_size,
            dtype_code=result_dtype, field=f"CSRR.key[{key_index}].fresh",
        )
        (has_debt,) = reader.struct(
            struct.Struct("<B"), f"CSRR.key[{key_index}].has_debt"
        )
        if has_debt not in (0, 1):
            raise CsrdaWireError(f"CSRR.key[{key_index}].has_debt {has_debt}")
        debt = None
        if has_debt:
            debt = _decode_result_tensor(
                reader, numel=numel, block_size=block_size,
                dtype_code=result_dtype, field=f"CSRR.key[{key_index}].debt",
            )
        keys.append(ResultKey(numel=int(numel), lane=int(lane), fresh=fresh,
                              debt=debt))
    reader.done("CSRR")
    return MergedResult(
        fragment_id=int(fragment_id), boundary_index=int(boundary_index),
        semantic_hash=int(sem), geometry_hash=int(geom),
        topology_digest=int(topo),
        n_contrib=int(n_contrib), n_nz=int(n_nz), box_ids=box_ids,
        raw_norms=raw_norms, ref_hashes=ref_hashes,
        applied_seqs=applied_seqs,
        sum_raw_norms=float(sum_raw), cos_stats=cos,
        block_size=int(block_size), result_dtype=int(result_dtype), keys=keys,
    )


# --------------------------------------------------------------------------
# CSRP — regional partial (relay <-> relay; raw fp32 sums, no quantization)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PartialKey:
    numel: int
    lane: int
    fresh_sum: np.ndarray    # f32 [numel]
    fresh_mask: np.ndarray   # bool [numel]
    debt_sum: np.ndarray | None
    debt_mask: np.ndarray | None


@dataclass(frozen=True)
class Partial:
    fragment_id: int
    boundary_index: int
    semantic_hash: int
    geometry_hash: int
    block_size: int
    source_relay: str
    topology_digest: int
    content_hash: int        # blake2b-8 of the body after the identity block
    composer_ids: np.ndarray  # u32 [n_contrib]
    box_ids: np.ndarray       # u32 [n_contrib] (same order as composer_ids)
    raw_norms: np.ndarray     # f32 [n_contrib]
    ref_hashes: np.ndarray    # u64 [n_contrib]
    n_nz: int
    sum_raw_norms: float
    cos_stats: np.ndarray     # f64 [6, 3]
    keys: list
    applied_seqs: np.ndarray | None = None  # u64 [n_contrib] (wire v2)


def encode_partial(partial: Partial) -> bytes:
    relay = partial.source_relay.encode()
    if not relay or len(relay) > 65535:
        raise CsrdaWireError("source_relay must be 1..65535 bytes")
    n_contrib = int(partial.composer_ids.size)
    if n_contrib < 1 or partial.box_ids.size != n_contrib:
        raise CsrdaWireError("partial contributor lists inconsistent")
    body_parts = [
        struct.pack("<II", n_contrib, partial.n_nz),
        np.ascontiguousarray(partial.composer_ids, dtype=np.uint32).tobytes(),
        np.ascontiguousarray(partial.box_ids, dtype=np.uint32).tobytes(),
        np.ascontiguousarray(partial.raw_norms, dtype=np.float32).tobytes(),
        np.ascontiguousarray(partial.ref_hashes, dtype=np.uint64).tobytes(),
        np.ascontiguousarray(
            partial.applied_seqs
            if partial.applied_seqs is not None
            else np.zeros(int(partial.composer_ids.size), dtype=np.uint64),
            dtype=np.uint64,
        ).tobytes(),
        struct.pack("<d", float(partial.sum_raw_norms)),
    ]
    cos = np.ascontiguousarray(partial.cos_stats, dtype=np.float64)
    if cos.shape != (_COS_STATS, 3):
        raise CsrdaWireError("partial cos_stats must be [6, 3]")
    for row in range(_COS_STATS):
        body_parts.append(
            struct.pack("<dff", float(cos[row, 0]), float(cos[row, 1]),
                        float(cos[row, 2]))
        )
    body_parts.append(struct.pack("<I", len(partial.keys)))
    for key in partial.keys:
        fresh = np.ascontiguousarray(key.fresh_sum, dtype=np.float32).reshape(-1)
        if fresh.size != key.numel:
            raise CsrdaWireError("partial fresh_sum size mismatch")
        body_parts.append(
            struct.pack("<QBB", key.numel, key.lane,
                        0 if key.debt_sum is None else 1)
        )
        body_parts.append(fresh.tobytes())
        body_parts.append(
            np.packbits(
                np.ascontiguousarray(key.fresh_mask, dtype=bool)
            ).tobytes()
        )
        if key.debt_sum is not None:
            debt = np.ascontiguousarray(
                key.debt_sum, dtype=np.float32
            ).reshape(-1)
            if debt.size != key.numel:
                raise CsrdaWireError("partial debt_sum size mismatch")
            body_parts.append(debt.tobytes())
            body_parts.append(
                np.packbits(
                    np.ascontiguousarray(key.debt_mask, dtype=bool)
                ).tobytes()
            )
    body = b"".join(body_parts)
    head = _CSRP_HEAD.pack(
        CSRP_MAGIC, WIRE_VERSION, 0,
        partial.fragment_id, partial.boundary_index,
        partial.semantic_hash, partial.geometry_hash,
        partial.block_size, partial.topology_digest, len(relay),
    )
    return head + relay + struct.pack("<Q", _blake8(body)) + body


def decode_partial(blob: bytes) -> Partial:
    reader = _Reader(blob)
    (magic, version, _flags, fragment_id, boundary_index, sem, geom,
     block_size, topo, relay_len) = reader.struct(_CSRP_HEAD, "CSRP.header")
    if magic != CSRP_MAGIC:
        raise CsrdaWireError("not a CSRP frame")
    if version != WIRE_VERSION:
        raise CsrdaWireError(f"unsupported CSRP version {version}")
    if not 1 <= block_size <= _MAX_BLOCK_SIZE:
        raise CsrdaWireError(f"CSRP block_size {block_size} outside [1, 65535]")
    try:
        relay = bytes(reader.raw(relay_len, "CSRP.source_relay")).decode(
            "utf-8", "strict"
        )
    except UnicodeDecodeError as exc:
        # Must surface as a structured wire error: a bare UnicodeDecodeError
        # would escape the server's (MergeError, CsrdaWireError) NACK path
        # and kill the RPC generically instead.
        raise CsrdaWireError(f"CSRP.source_relay not valid UTF-8: {exc}") from exc
    if not relay:
        # The relay id keys the committer's partial map and the retry dedup
        # cache; an empty id would collapse distinct senders into one slot.
        raise CsrdaWireError("CSRP.source_relay must be non-empty")
    (content_hash,) = reader.struct(struct.Struct("<Q"), "CSRP.content_hash")
    body = bytes(reader.blob[reader.offset:])
    if _blake8(body) != content_hash:
        raise CsrdaWireError("CSRP content hash mismatch")
    n_contrib, n_nz = reader.struct(struct.Struct("<II"), "CSRP.counts")
    if n_contrib < 1 or n_nz > n_contrib:
        raise CsrdaWireError("CSRP contributor counts invalid")
    composer_ids = reader.array(np.uint32, n_contrib, "CSRP.composers").copy()
    if np.unique(composer_ids).size != composer_ids.size:
        # A repeated composer id would silently collapse in the committer's
        # identity SET while the summed arrays still carry the repeat --
        # weight/overlap checks would then undercount what was folded.
        raise CsrdaWireError("CSRP.composers repeats a composer id")
    box_ids = reader.array(np.uint32, n_contrib, "CSRP.boxes").copy()
    raw_norms = reader.array(np.float32, n_contrib, "CSRP.raw_norms").copy()
    ref_hashes = reader.array(np.uint64, n_contrib, "CSRP.ref_hashes").copy()
    applied_seqs = reader.array(
        np.uint64, n_contrib, "CSRP.applied_seqs"
    ).copy()
    (sum_raw,) = reader.struct(struct.Struct("<d"), "CSRP.sum_raw_norms")
    if not np.isfinite(sum_raw) or not np.all(np.isfinite(raw_norms)):
        raise CsrdaWireError("CSRP raw norms must be finite")
    cos = np.zeros((_COS_STATS, 3), dtype=np.float64)
    for row in range(_COS_STATS):
        cos[row] = reader.struct(struct.Struct("<dff"), f"CSRP.cos[{row}]")
    if not np.all(np.isfinite(cos)):
        # A shipped partial always carries >= 1 folded contribution, so its
        # min/max columns are real cosines, never the empty-accumulator
        # +/-inf sentinels.
        raise CsrdaWireError("CSRP cos stats must be finite")
    (n_keys,) = reader.struct(struct.Struct("<I"), "CSRP.n_keys")
    if not 1 <= n_keys <= _MAX_KEYS:
        raise CsrdaWireError(f"CSRP n_keys {n_keys}")
    keys = []
    for key_index in range(n_keys):
        numel, lane, has_debt = reader.struct(
            struct.Struct("<QBB"), f"CSRP.key[{key_index}]"
        )
        if numel < 1 or lane not in (LANE_NORMAL, LANE_SENSITIVE):
            raise CsrdaWireError(f"CSRP.key[{key_index}] invalid")
        if has_debt not in (0, 1):
            raise CsrdaWireError(
                f"CSRP.key[{key_index}]: has_debt {has_debt}"
            )
        mask_bytes = -(-numel // 8)
        fresh = reader.array(np.float32, numel, f"CSRP.key[{key_index}].fresh")
        fresh_mask = np.unpackbits(
            reader.raw(mask_bytes, f"CSRP.key[{key_index}].fresh_mask"),
            count=numel,
        ).astype(bool)
        debt = None
        debt_mask = None
        if has_debt:
            debt = reader.array(
                np.float32, numel, f"CSRP.key[{key_index}].debt"
            ).copy()
            debt_mask = np.unpackbits(
                reader.raw(mask_bytes, f"CSRP.key[{key_index}].debt_mask"),
                count=numel,
            ).astype(bool)
        if not np.all(np.isfinite(fresh)) or (
            debt is not None and not np.all(np.isfinite(debt))
        ):
            raise CsrdaWireError(f"CSRP.key[{key_index}] non-finite sums")
        keys.append(
            PartialKey(numel=int(numel), lane=int(lane),
                       fresh_sum=fresh.copy(), fresh_mask=fresh_mask,
                       debt_sum=debt, debt_mask=debt_mask)
        )
    reader.done("CSRP")
    return Partial(
        fragment_id=int(fragment_id), boundary_index=int(boundary_index),
        semantic_hash=int(sem), geometry_hash=int(geom),
        block_size=int(block_size), source_relay=relay,
        topology_digest=int(topo), content_hash=int(content_hash),
        composer_ids=composer_ids, box_ids=box_ids, raw_norms=raw_norms,
        ref_hashes=ref_hashes, applied_seqs=applied_seqs,
        n_nz=int(n_nz), sum_raw_norms=float(sum_raw),
        cos_stats=cos, keys=keys,
    )


def parse_round_key_fb(round_key: str) -> tuple[int, int] | None:
    """(fragment, boundary) from 'csrda-<gen>-f<F>b<B>'; None if unparseable.

    Used by the FetchResult lookahead guard (ae90): ordering pulls by
    (fragment, boundary) needs only the trailing markers, never the
    generation segment (which may itself contain dashes).
    """
    try:
        tail = round_key.rsplit("-", 1)[1]
        if not tail.startswith("f") or "b" not in tail:
            return None
        frag_s, boundary_s = tail[1:].split("b", 1)
        return (int(frag_s), int(boundary_s))
    except (IndexError, ValueError):
        return None
