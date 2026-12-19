"""Compact transport coding of an offer lane frame (sealed ``legacy_trunk_home.offer_coding``).

80% of a sparse CSRC frame (``csrda_wire.encode_contribution``) is 16-bit
block-local positions. This module codes a frame for the UPLOAD only:

    learner:  frame F (standard CSRC, positions ascending inside every block)
              -> compact(F) on the wire
    relay:    expand(bytes) -> F, byte for byte, BEFORE anything else looks at it

The envelope the learner signs names the content id of F, exactly as without
the key, and the relay checks the expanded bytes against it the way it checks
every upload. So what the relay stores, copies and serves, what a home merges
and what a replay reads is the standard frame; nothing downstream knows this
coding exists, and a wrong expansion can only be refused (content id), never
merged.

A frame is coded only when it is *canonical*: every sparse packet in the u16
index form with strictly ascending positions inside each block. Sorting is
what makes the coding a bijection (an arbitrary order of 512 positions would
cost as many bits as the positions); a learner under the sealed key writes
its frames that way (``csrda_wire.sorted_packet``). ``compact`` returns None
for any other frame and the frame is then sent as it is.

Layout (little endian):

    "CSRZ" | u8 version = 1 | 3 zero bytes |
    u64 expanded_len      length of the standard frame
    u64 meta_len          bytes of the frame that are neither values nor positions
    u64 values_len        bytes of every packet's value section, concatenated
    u64 n_positions       positions of all sparse packets
    u64 n_escapes         positions whose gap is 255 or more
    u64 z_meta | u64 z_values | u64 z_gaps     compressed lengths
    zstd(meta) | zstd(values) | zstd(gaps) | u16 escapes[n_escapes]

    gaps: one byte per position: position minus the previous position of the
    block (the first: position + 1), so every gap is >= 1; 255 = the real gap
    is the next entry of the escape list (which is then >= 255).

``expand`` runs on a trusted relay on bytes from the public. Before anything
is allocated: expanded_len must not exceed the caller's bound, the three
lengths must add up to it exactly (``meta + values + 2 * positions``), and
each zstd frame must declare exactly its section's length. While rebuilding:
the structure is read with the standard frame's own field rules (magic,
version, key count, block size, value width, block counts, k), every gap is
>= 1 and every block's last position is below the block size (so positions
are unique, ascending and in range), every section is consumed exactly, and
the result has the declared length. The value and scale rules of the standard
decoder (zero padding, finite scales, overflow) are applied by that decoder,
unchanged, to the expanded frame.
"""

from __future__ import annotations

import struct

import numpy as np

from mesh.runtime.backbone import csrda_wire as wire

__all__ = ["MAGIC", "CompactError", "compact", "expand", "expand_offer_packets", "is_compact"]

MAGIC = b"CSRZ"
_VERSION = 1
_HEAD = struct.Struct("<4sB3xQQQQQQQQ")
_ESCAPE = 255
# positions rebuilt per step of ``expand`` (a bound on its temporary arrays: 4 bytes a position)
_EXPAND_CHUNK_POSITIONS = 1 << 18
_WRITTEN = object()   # ``expand``: a position section already written into the output buffer
_SUMMARY_BYTES = 4 * wire._SUMMARY_LEN
MIN_LEVEL, MAX_LEVEL = 1, 19


class CompactError(ValueError):
    """The bytes are not a well-formed compact frame within the caller's bound."""


def is_compact(blob: bytes) -> bool:
    return bytes(blob[:4]) == MAGIC


def _value_bytes(count: int, value_bits: int) -> int:
    if value_bits == 4:
        return (count + 1) // 2
    return count * (value_bits // 8)


def _walk(meta_take, value_take, index_take, emit) -> None:
    """The one description of a standard frame's structure, used in both directions. ``meta_take(n)``
    yields the next n structural bytes, ``value_take(n)`` a value section, ``index_take(n_blocks, k,
    block_size)`` a sparse packet's position section; ``emit`` receives the sections in frame order."""
    head = meta_take(wire._CSRC_HEAD.size)
    (magic, version, _flags, _frag, _boundary, _box, _geom, _sem, _topo, _ref, _seq, block_size, value_bits,
     n_keys) = wire._CSRC_HEAD.unpack(head)
    if magic != wire.CSRC_MAGIC or version != wire.WIRE_VERSION:
        raise CompactError("not a CSRC frame of the current version")
    if not 1 <= n_keys <= wire._MAX_KEYS:
        raise CompactError(f"{n_keys} keys")
    if not 1 <= block_size <= wire._MAX_BLOCK_SIZE:
        raise CompactError(f"block size {block_size}")
    if value_bits not in (4, 8, 16, 32):
        raise CompactError(f"value bits {value_bits}")
    emit(head)
    emit(meta_take(_SUMMARY_BYTES))
    for _ in range(n_keys):
        key = meta_take(wire._CSRC_KEY.size)
        numel, n_blocks, _lane = wire._CSRC_KEY.unpack(key)
        if numel < 1 or n_blocks != -(-numel // block_size):
            raise CompactError("key block count does not match its size")
        emit(key)
        for which in ("fresh", "debt"):
            if which == "debt":
                flag = meta_take(1)
                if flag not in (b"\x00", b"\x01"):
                    raise CompactError("bad debt flag")
                emit(flag)
                if flag == b"\x00":
                    break
            pkt = meta_take(wire._CSRC_PKT.size)
            sparse, k = wire._CSRC_PKT.unpack(pkt)
            if sparse not in (0, 1):
                raise CompactError("packet is not in the u16 index form")
            if not 1 <= k <= block_size or (sparse == 0 and k != block_size):
                raise CompactError("bad k")
            emit(pkt)
            count = n_blocks * k
            emit(value_take(_value_bytes(count, value_bits)))
            if value_bits < 16:
                emit(meta_take(4 * n_blocks))
            if sparse:
                emit(index_take(n_blocks, k, block_size))


class _Cursor:
    def __init__(self, data: bytes, what: str) -> None:
        self.data, self.off, self.what = data, 0, what

    def take(self, n: int) -> bytes:
        if n < 0 or self.off + n > len(self.data):
            raise CompactError(f"{self.what} section is shorter than the structure needs")
        out = self.data[self.off:self.off + n]
        self.off += n
        return out

    def done(self) -> None:
        if self.off != len(self.data):
            raise CompactError(f"{self.what} section carries bytes the structure does not use")


def compact(frame: bytes, *, level: int = 3, verify: bool = True) -> bytes | None:
    """The compact coding of a canonical standard frame, or None when the frame is not canonical,
    is not a CSRC frame this module can describe, or would not get smaller. With ``verify`` the
    result is expanded here and compared with ``frame`` before it is returned."""
    from mesh.data import canon_zstd

    frame = bytes(frame)
    level = int(level)
    if not MIN_LEVEL <= level <= MAX_LEVEL:
        raise ValueError(f"zstd level {level} outside {MIN_LEVEL}..{MAX_LEVEL}")
    src = _Cursor(frame, "frame")
    meta: list[bytes] = []
    values: list[bytes] = []
    gaps: list[np.ndarray] = []
    escapes: list[np.ndarray] = []

    def meta_take(n: int) -> bytes:
        out = src.take(n)
        meta.append(out)
        return out

    def value_take(n: int) -> bytes:
        out = src.take(n)
        values.append(out)
        return out

    def index_take(n_blocks: int, k: int, block_size: int) -> bytes:
        raw = src.take(2 * n_blocks * k)
        idx = np.frombuffer(raw, dtype="<u2").reshape(n_blocks, k).astype(np.int64)
        gap = np.diff(idx, axis=1, prepend=-1)
        if int(gap.min()) < 1 or int(idx[:, -1].max()) >= block_size:
            raise CompactError("positions are not strictly ascending inside a block")
        flat = gap.reshape(-1)
        esc = flat >= _ESCAPE
        gaps.append(np.where(esc, _ESCAPE, flat).astype(np.uint8))
        escapes.append(flat[esc].astype("<u2"))
        return raw

    try:
        _walk(meta_take, value_take, index_take, lambda _b: None)
        src.done()
    except CompactError:
        return None
    meta_b, values_b = b"".join(meta), b"".join(values)
    gaps_b = np.concatenate(gaps).tobytes() if gaps else b""
    esc_b = np.concatenate(escapes).tobytes() if escapes else b""
    z = [canon_zstd.compress(part, level=level) for part in (meta_b, values_b, gaps_b)]
    out = b"".join((
        _HEAD.pack(MAGIC, _VERSION, len(frame), len(meta_b), len(values_b), len(gaps_b), len(esc_b) // 2,
                   len(z[0]), len(z[1]), len(z[2])),
        z[0], z[1], z[2], esc_b,
    ))
    if len(out) >= len(frame):
        return None
    if verify and expand(out, max_bytes=len(frame)) != frame:
        raise RuntimeError("compact coding does not expand to the frame it was built from")
    return out


def expand(blob: bytes, *, max_bytes: int) -> bytes:
    """The standard frame a compact frame stands for. Never allocates more than a small multiple of
    ``max_bytes``; every malformed input raises CompactError."""
    from mesh.runtime.trunk_syncer import zblob

    blob = bytes(blob)
    if len(blob) < _HEAD.size:
        raise CompactError("truncated header")
    (magic, version, expanded_len, meta_len, values_len, n_pos, n_esc, z_meta, z_values, z_gaps) = _HEAD.unpack_from(blob, 0)
    if magic != MAGIC or version != _VERSION or blob[5:8] != b"\x00\x00\x00":
        raise CompactError("not a compact frame of a known version")
    if expanded_len > int(max_bytes):
        raise CompactError(f"declared length {expanded_len} exceeds the bound {int(max_bytes)}")
    if meta_len + values_len + 2 * n_pos != expanded_len:
        raise CompactError("section lengths do not add up to the declared length")
    if n_esc > n_pos:
        raise CompactError("more escapes than positions")
    if _HEAD.size + z_meta + z_values + z_gaps + 2 * n_esc != len(blob):
        raise CompactError("compressed section lengths do not add up to the blob")
    off = _HEAD.size
    sections = []
    for z_len, raw_len, what in ((z_meta, meta_len, "meta"), (z_values, values_len, "values"), (z_gaps, n_pos, "gaps")):
        frame = blob[off:off + z_len]
        off += z_len
        try:
            if zblob._frame_content_size(frame) != raw_len:
                raise CompactError(f"the {what} zstd frame does not declare its section's length")
            raw = zblob._decompress_bounded(frame, int(raw_len))
        except CompactError:
            raise
        except Exception as exc:  # noqa: BLE001 - every zstd binding's own error type
            raise CompactError(f"{what}: {exc}") from exc
        if len(raw) != raw_len:
            raise CompactError(f"the {what} section does not have its declared length")
        sections.append(raw)
    meta, values = _Cursor(sections[0], "meta"), _Cursor(sections[1], "values")
    gap_all = np.frombuffer(sections[2], dtype=np.uint8)
    esc_all = np.frombuffer(blob, dtype="<u2", count=int(n_esc), offset=off)
    pos = [0, 0]
    # The frame is rebuilt in place in ONE buffer of the declared (and already
    # bounded) length, and positions are rebuilt a bounded number of blocks at
    # a time in 32-bit arithmetic: nothing here is proportional to the number
    # of positions except the output itself.
    out = bytearray(int(expanded_len))
    written = [0]

    def emit(part) -> None:
        n = len(part)
        if written[0] + n > len(out):
            raise CompactError("the expanded frame is longer than the declared length")
        out[written[0]:written[0] + n] = part
        written[0] += n

    def index_take(n_blocks: int, k: int, block_size: int):
        count = n_blocks * k
        if pos[0] + count > gap_all.size:
            raise CompactError("gaps section is shorter than the structure needs")
        start = written[0]
        if start + 2 * count > len(out):
            raise CompactError("the expanded frame is longer than the declared length")
        dest = np.frombuffer(memoryview(out)[start:start + 2 * count], dtype="<u2").reshape(n_blocks, k)
        rows = max(1, _EXPAND_CHUNK_POSITIONS // max(1, k))
        for row in range(0, n_blocks, rows):
            hi = min(n_blocks, row + rows)
            lo_pos, hi_pos = pos[0] + row * k, pos[0] + hi * k
            gap = gap_all[lo_pos:hi_pos].astype(np.int32)
            esc = gap == _ESCAPE
            n = int(esc.sum())
            if n:
                if pos[1] + n > esc_all.size:
                    raise CompactError("escape list is shorter than its markers")
                side = esc_all[pos[1]:pos[1] + n].astype(np.int32)
                pos[1] += n
                if int(side.min()) < _ESCAPE:
                    raise CompactError("an escaped gap is not canonical")
                gap[esc] = side
            if int(gap.min()) < 1:
                raise CompactError("a gap of zero: positions must be strictly ascending")
            idx = gap.reshape(hi - row, k)
            np.cumsum(idx, axis=1, out=idx)
            idx -= 1
            if int(idx[:, -1].max()) >= block_size:
                raise CompactError("a position is outside its block")
            dest[row:hi] = idx
        pos[0] += count
        written[0] += 2 * count
        return _WRITTEN

    def emit_or_skip(part) -> None:
        if part is not _WRITTEN:
            emit(part)

    _walk(meta.take, values.take, index_take, emit_or_skip)
    meta.done()
    values.done()
    if pos[0] != gap_all.size or pos[1] != esc_all.size:
        raise CompactError("position sections carry entries the structure does not use")
    if written[0] != expanded_len:
        raise CompactError("the expanded frame does not have the declared length")
    del sections, meta, values, gap_all
    return bytes(out)


def expand_offer_packets(packets, *, max_total: int):
    """The relay's step on an uploaded offer under the sealed key: ``[(cls, kind, bytes)]`` with every
    compact frame expanded, ``(packets, frames expanded, bytes as uploaded)``. The expansion of ALL
    frames together is bounded by ``max_total`` (the relay's envelope limit) before any of it is
    allocated: each frame may declare at most what the frames before it left. CompactError when a
    frame does not expand or the offer exceeds the limit."""
    budget = int(max_total)
    out = []
    expanded = 0
    wire_bytes = 0
    for cls_name, kind, data in packets:
        wire_bytes += len(data)
        if is_compact(data):
            data = expand(data, max_bytes=budget)
            expanded += 1
        budget -= len(data)
        if budget < 0:
            raise CompactError("the offer exceeds the envelope limit")
        out.append((cls_name, kind, data))
    return out, expanded, wire_bytes
