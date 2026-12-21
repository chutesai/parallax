"""Lossless mixed coding of ternary code chunks for the join export.

A group is 8 consecutive codes in storage order, read as 4 pairs.  The pair rule: at most 2 of
the 4 pairs are nonzero.  A group that obeys it has one of 486 states and is stored as a 9-bit
symbol (the enumeration of mesh/runtime/compression/ternary24_wire.py: the two kept pair
indices choose one of 6 combinations, their four codes are four base-3 digits).  Nothing here
assumes the rule.  The chunk is cut into blocks of 4096 groups and every block is stored in the
shortest of three forms, named by one flag byte per block:

    0  pair form: one 9-bit symbol per group; a group that breaks the rule is the symbol 486
       and its 16 source bits follow in the raw stream                    (9 n + 16 e bits)
    1  base-3 form: five codes per byte, for a block of valid codes        (12.8 n bits)
    2  raw: the 16 source bits of every group                              (16 n bits)

Decoding is exact for every input, including bytes that are not valid codes at all.

Two source kinds:
- kind 0: bytes of 2-bit codes, four codes per byte, lowest bits first, field values 0, 1, 2
  for the codes 0, +1, -1 (the bank object's packed coding); a group is two source bytes;
- kind 1: int8 codes in {-1, 0, +1}, one per byte (the bank object's coding on a CPU build);
  a group is eight source bytes.  A chunk with any other value, or whose length is not a
  multiple of 8, is not encoded.

Layout of an encoded chunk (integers little endian):
    magic 'TMX1' | kind u8 | source bytes u32 | groups u32 | raw groups u32
    | one flag byte per block
    | pair stream: the 9-bit symbols of the groups of form-0 blocks, bit k of symbol j at
      stream bit 9j+k, padded with zero bits to a multiple of 9 bytes
    | base-3 stream: the codes of form-1 blocks, five per byte (first code lowest digit, field
      values as digits), padded with zero digits to a whole byte
    | raw stream: 16 source bits (2-bit coding) of every group of a form-2 block and of every
      group with the symbol 486, in group order
    | kind 0 only: the last source byte when the source length is odd

The decoder accepts exactly one coding per source and refuses everything else (lengths, padding,
a symbol above 486 or a non-canonical one, an escaped group that obeys the rule, a block not in
its shortest form).  It does not ask whether the coding is shorter than the source, which the
encoder does (it returns None otherwise).  The caller still compares the sha256 of the rebuilt
chunk with the digest the authenticated manifest lists.
"""
from __future__ import annotations

import struct
from functools import lru_cache

NAME = 'ternary-mixed-v1'
MAGIC = b'TMX1'
ESCAPE = 486
BLOCK_GROUPS = 4096
_HEADER = struct.Struct('<4sBIII')
_COMBOS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


class TernaryChunkError(ValueError):
    """An encoded chunk that the encoder could not have written."""


@lru_cache(maxsize=1)
def _tables():
    """Per 16-bit group: its symbol or ESCAPE, and whether all fields are codes.
    Per symbol: its group, and whether the encoder ever writes it."""
    import numpy as np
    values = np.arange(65536, dtype=np.uint32)
    # Signed from the start: a negative Python integer beside an unsigned array is an error in newer numpy.
    fields = np.stack([(values >> (2 * i)) & 3 for i in range(8)], axis=1).astype(np.int64)
    valid = (fields < 3).all(axis=1)
    trits = np.where(fields == 2, np.int64(-1), fields)                            # 0, +1, -1
    pairs = trits.reshape(-1, 4, 2)
    nonzero = (pairs != 0).any(axis=2)
    obeys = valid & (nonzero.sum(axis=1) <= 2)
    # The (up to) two nonzero pairs, padded with the lowest unused indices, in index order.
    order = np.argsort(nonzero.astype(np.int64) * -4 + np.arange(4), axis=1, kind='stable')
    chosen = np.sort(order[:, :2], axis=1)
    combo_of = np.full((4, 4), -1, dtype=np.int64)
    for index, (first, second) in enumerate(_COMBOS):
        combo_of[first, second] = index
    combo = combo_of[chosen[:, 0], chosen[:, 1]]
    kept = np.take_along_axis(pairs, chosen[:, :, None], axis=1).reshape(-1, 4)
    digits = ((kept + 1) * np.array([1, 3, 9, 27])).sum(axis=1)
    symbol = np.where(obeys, combo * 81 + digits, ESCAPE).astype(np.uint16)
    group = np.zeros(ESCAPE + 1, dtype=np.uint16)
    written = np.zeros(ESCAPE + 1, dtype=bool)
    group[symbol[obeys]] = values[obeys].astype(np.uint16)
    written[symbol[obeys]] = True
    written[ESCAPE] = True
    return symbol, valid, group, written


def _fields(groups):
    """(n, 8) uint8 field values of uint16 groups."""
    import numpy as np
    out = np.empty((groups.size, 8), dtype=np.uint8)
    for i in range(8):
        out[:, i] = (groups >> np.uint16(2 * i)) & np.uint16(3)
    return out


def _groups_of_fields(fields):
    import numpy as np
    groups = np.zeros(fields.shape[0], dtype=np.uint16)
    for i in range(8):
        groups |= fields[:, i].astype(np.uint16) << np.uint16(2 * i)
    return groups


def _to_groups(data, kind):
    """uint16 group values of the source, plus the odd trailing byte (kind 0), or None."""
    import numpy as np
    source = np.frombuffer(data, dtype=np.uint8)
    if kind == 0:
        even = source.size & ~1
        return source[:even].view('<u2'), bytes(source[even:])
    if kind == 1:
        if source.size % 8:
            return None
        codes = source.view(np.int8)
        if codes.size and (codes.min() < -1 or codes.max() > 1):
            return None
        return _groups_of_fields(np.where(codes < 0, np.int8(2), codes).astype(np.uint8).reshape(-1, 8)), b''
    return None


def _from_groups(groups, tail, kind):
    import numpy as np
    if kind == 0:
        return groups.astype('<u2').tobytes() + tail
    fields = _fields(groups).astype(np.int8)
    return np.where(fields == 2, np.int8(-1), fields).astype(np.int8).tobytes()


def _per_block(flags_per_group):
    import numpy as np
    count = flags_per_group.size
    blocks = -(-count // BLOCK_GROUPS)
    padded = np.zeros(blocks * BLOCK_GROUPS, dtype=np.int64)
    padded[:count] = flags_per_group
    return padded.reshape(blocks, BLOCK_GROUPS).sum(axis=1)


def block_forms(breaks, invalid):
    """The form (0, 1, 2) of each block from per-group flags: breaks the pair rule, has a non-code field."""
    import numpy as np
    count = breaks.size
    blocks = -(-count // BLOCK_GROUPS)
    sizes = np.full(blocks, BLOCK_GROUPS, dtype=np.int64)
    if blocks:
        sizes[-1] = count - (blocks - 1) * BLOCK_GROUPS
    escapes, bad = _per_block(breaks), _per_block(invalid)
    cost = np.stack([45 * sizes + 80 * escapes,                    # 5 x (9 n + 16 e)
                     np.where(bad == 0, 64 * sizes, 1 << 62),      # 5 x 12.8 n
                     80 * sizes], axis=1)                          # 5 x 16 n
    return np.argmin(cost, axis=1).astype(np.uint8)                # first minimum: lowest form wins a tie


def _pack9(symbols):
    import numpy as np
    padded = np.zeros(-(-symbols.size // 8) * 8, dtype=np.uint64)
    padded[:symbols.size] = symbols
    rows = padded.reshape(-1, 8)
    word = np.zeros(rows.shape[0], dtype=np.uint64)
    for i in range(7):
        word |= rows[:, i] << np.uint64(9 * i)
    word |= (rows[:, 7] & np.uint64(1)) << np.uint64(63)
    out = np.empty((rows.shape[0], 9), dtype=np.uint8)
    out[:, :8] = word.astype('<u8').view(np.uint8).reshape(-1, 8)
    out[:, 8] = (rows[:, 7] >> np.uint64(1)).astype(np.uint8)
    return out.tobytes()


def _unpack9(raw, count):
    import numpy as np
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 9)
    word = np.ascontiguousarray(rows[:, :8]).view('<u8').reshape(-1).astype(np.uint64)
    symbols = np.empty((rows.shape[0], 8), dtype=np.uint16)
    for i in range(7):
        symbols[:, i] = ((word >> np.uint64(9 * i)) & np.uint64(511)).astype(np.uint16)
    symbols[:, 7] = ((word >> np.uint64(63)).astype(np.uint16) | (rows[:, 8].astype(np.uint16) << np.uint16(1)))
    flat = symbols.reshape(-1)
    if flat[count:].any():
        raise TernaryChunkError('nonzero padding in the pair stream')
    return flat[:count]


def _pack_base3(fields):
    import numpy as np
    flat = fields.reshape(-1)
    padded = np.zeros(-(-flat.size // 5) * 5, dtype=np.uint8)
    padded[:flat.size] = flat
    rows = padded.reshape(-1, 5)
    return (rows[:, 0] + 3 * rows[:, 1] + 9 * rows[:, 2] + 27 * rows[:, 3] + 81 * rows[:, 4]).astype(np.uint8).tobytes()


def _unpack_base3(raw, count):
    import numpy as np
    values = np.frombuffer(raw, dtype=np.uint8)
    if values.size and int(values.max()) > 242:
        raise TernaryChunkError('invalid base-3 byte')
    out = np.empty((values.size, 5), dtype=np.uint8)
    rest = values.copy()
    for i in range(5):
        out[:, i] = rest % 3
        rest //= 3
    flat = out.reshape(-1)
    if flat[count:].any():
        raise TernaryChunkError('nonzero padding in the base-3 stream')
    return flat[:count]


def census(data, kind=0):
    """Counts for a source chunk, or None when the kind does not apply to it."""
    import numpy as np
    made = _to_groups(data, kind)
    if made is None:
        return None
    groups, _tail = made
    symbol, valid = _tables()[:2]
    breaks, invalid = symbol[groups] == ESCAPE, ~valid[groups]
    forms = block_forms(breaks, invalid)
    return dict(groups=int(groups.size), breaking=int(breaks.sum()), invalid=int(invalid.sum()),
                blocks=[int((forms == f).sum()) for f in (0, 1, 2)])


def encode(data, kind=0):
    """The encoded form of a source chunk, or None when it would not be shorter than the source."""
    import numpy as np
    if kind not in (0, 1) or len(data) >= 1 << 32:
        return None
    made = _to_groups(data, kind)
    if made is None:
        return None
    groups, tail = made
    symbol, valid = _tables()[:2]
    symbols = symbol[groups]
    breaks = symbols == ESCAPE
    forms = block_forms(breaks, ~valid[groups])
    form = np.repeat(forms, BLOCK_GROUPS)[:groups.size]
    raw_groups = groups[(form == 2) | ((form == 0) & breaks)]
    out = b''.join((
        _HEADER.pack(MAGIC, kind, len(data), groups.size, raw_groups.size),
        forms.tobytes(),
        _pack9(symbols[form == 0]),
        _pack_base3(_fields(groups[form == 1])),
        raw_groups.astype('<u2').tobytes(),
        tail,
    ))
    return out if len(out) < len(data) else None


def decode(raw):
    """(source bytes, kind) of an encoded chunk; TernaryChunkError on anything the encoder cannot write."""
    import numpy as np
    raw = bytes(raw)
    if len(raw) < _HEADER.size:
        raise TernaryChunkError('encoded chunk is shorter than its header')
    magic, kind, source_bytes, count, raw_count = _HEADER.unpack_from(raw)
    if magic != MAGIC or kind not in (0, 1):
        raise TernaryChunkError('unknown encoded chunk kind')
    tail_bytes = source_bytes - 2 * count if kind == 0 else 0
    if (kind == 0 and tail_bytes not in (0, 1)) or (kind == 1 and source_bytes != 8 * count):
        raise TernaryChunkError('encoded chunk lengths differ')
    blocks = -(-count // BLOCK_GROUPS)
    offset = _HEADER.size
    # No form stores a group in fewer than 9 bits: a header that claims more than the payload can hold
    # is refused before anything is allocated from it.
    if len(raw) < offset + blocks + (9 * count) // 8 + tail_bytes:
        raise TernaryChunkError('encoded chunk is truncated')
    forms = np.frombuffer(raw, dtype=np.uint8, count=blocks, offset=offset)
    if forms.size and int(forms.max()) > 2:
        raise TernaryChunkError('unknown block form')
    offset += blocks
    form = np.repeat(forms, BLOCK_GROUPS)[:count]
    pair_count, base3_count = int((form == 0).sum()), int((form == 1).sum())
    pair_bytes, base3_bytes = -(-pair_count // 8) * 9, -(-base3_count * 8 // 5)
    if len(raw) != offset + pair_bytes + base3_bytes + 2 * raw_count + tail_bytes:
        raise TernaryChunkError('encoded chunk length differs')
    symbols = _unpack9(raw[offset:offset + pair_bytes], pair_count)
    offset += pair_bytes
    symbol, valid, group, written = _tables()
    if symbols.size and (int(symbols.max()) > ESCAPE or not written[symbols].all()):
        raise TernaryChunkError('invalid symbol')
    base3 = _unpack_base3(raw[offset:offset + base3_bytes], base3_count * 8)
    offset += base3_bytes
    second = np.frombuffer(raw, dtype='<u2', count=raw_count, offset=offset)
    offset += 2 * raw_count
    groups = np.empty(count, dtype=np.uint16)
    escaped = np.zeros(count, dtype=bool)
    escaped[form == 0] = symbols == ESCAPE
    groups[form == 0] = group[symbols]
    groups[form == 1] = _groups_of_fields(base3.reshape(-1, 8))
    takes = (form == 2) | escaped
    if int(takes.sum()) != raw_count:
        raise TernaryChunkError('raw group count differs')
    groups[takes] = second
    # One source, one encoding: an escaped group breaks the rule, every block is in its shortest form.
    breaks, invalid = symbol[groups] == ESCAPE, ~valid[groups]
    if (escaped & ~breaks).any() or not np.array_equal(block_forms(breaks, invalid), forms):
        raise TernaryChunkError('non-canonical encoded chunk')
    if kind == 1 and invalid.any():
        raise TernaryChunkError('int8 source with an invalid code')
    out = _from_groups(groups, raw[offset:offset + tail_bytes], kind)
    if len(out) != source_bytes:
        raise TernaryChunkError('decoded length differs')
    return out, kind


def pair_stream_to_int8(stream, codes: int) -> bytes:
    """int8 codes of a plain pair stream (9 bits per 8 codes, no escapes): the coding of
    mesh/runtime/compression/ternary24_wire.py.  Refuses a stream the packer cannot write."""
    import numpy as np
    if type(codes) is not int or type(stream) not in (bytes, bytearray, memoryview):
        raise TernaryChunkError('pair stream arguments differ')
    stream = bytes(stream)
    if codes < 0 or codes % 8 or len(stream) != (codes // 8 * 9 + 7) // 8:
        raise TernaryChunkError('pair stream length differs')
    groups_count = codes // 8
    padded = stream + bytes(-len(stream) % 9)
    symbols = _unpack9(padded, groups_count) if groups_count else np.zeros(0, dtype=np.uint16)
    _symbol, _valid, group, written = _tables()
    if symbols.size and (int(symbols.max()) >= ESCAPE or not written[symbols].all()):
        raise TernaryChunkError('invalid symbol')
    if groups_count and (np.frombuffer(stream, dtype=np.uint8)[-1] >> ((groups_count * 9 - 1) % 8 + 1)):
        raise TernaryChunkError('nonzero padding in the pair stream')
    return _from_groups(group[symbols], b'', 1)


def int8_to_pair_stream(data):
    """The plain pair stream of int8 codes, or None when a group breaks the pair rule or a value is not a code."""
    import numpy as np
    made = _to_groups(data, 1)
    if made is None:
        return None
    symbols = _tables()[0][made[0]]
    if symbols.size and int(symbols.max()) >= ESCAPE:
        return None
    return _pack9(symbols)[:(symbols.size * 9 + 7) // 8]
