"""Signed v3 native WORK assignments: exact bounded MSB-first binary masks.

V1/v2 assignment bytes stay unchanged. Only the signed numerical v3 policy
selects this closed wire form; every original semantic check sees the exact
expanded mask. No compression library, alternate CBOR or larger frame exists.
"""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D


POLICY = dict(v=3, mode='certified-native-checkpoint-recompute-bitmask-v3')
# Original native input reconstruction bounds all three planes to one bulk
# frame: 4-byte input, 4-byte target and 1-byte mask at each position.
MAX_POSITIONS = S.BULK_BYTES // (9 * 4096) * 4096


def enabled(run):
    from mesh.runtime.fleet_native_opening_numerical import POLICY as OPENING
    value = run.get('native_numerical_work')
    return type(value) is dict and type(value.get('v')) is int and value in (POLICY, OPENING)


def _count(count):
    require(type(count) is int and 0 < count <= MAX_POSITIONS and count % 4096 == 0, D.REFUSED_LIMIT)


def encode(value, run):
    if not enabled(run):
        return cbor.encode(value)
    require(type(value) is dict and value.get('v') == 2 and type(value.get('mask')) is bytes,
        D.REFUSED_BINDING)
    mask = value['mask']
    _count(len(mask))
    require(set(mask) <= {0, 1}, D.REFUSED_BINDING)
    bits = bytearray(len(mask) // 8)
    for i, bit in enumerate(mask):
        bits[i // 8] |= bit << (7 - i % 8)
    compact = dict(value, v=3, mask_positions=len(mask), mask_bits=bytes(bits))
    del compact['mask']
    raw = cbor.encode(compact)
    require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    return raw


def decode(raw, run):
    if enabled(run):
        require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    value = cbor.decode(raw)
    if not enabled(run):
        require(type(value) is dict and type(value.get('v')) is int and value['v'] in (1, 2),
            D.REFUSED_POLICY)
        return value
    require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES and type(value) is dict and
        type(value.get('v')) is int and value['v'] == 3 and 'mask' not in value and
        'mask_positions' in value and 'mask_bits' in value, D.REFUSED_BINDING)
    count, bits = value['mask_positions'], value['mask_bits']
    _count(count)
    require(type(bits) is bytes and len(bits) == count // 8, D.REFUSED_BINDING)
    expanded = dict(value, v=2, mask=bytes((bits[i // 8] >> (7 - i % 8)) & 1 for i in range(count)))
    del expanded['mask_bits'], expanded['mask_positions']
    # The original assignment validator rejects any extra field. Re-encoding
    # also forbids alternate wire representations of the same semantic mask.
    require(encode(expanded, run) == raw, D.REFUSED_BINDING)
    return expanded
