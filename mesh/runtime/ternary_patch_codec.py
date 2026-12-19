"""Versioned high-density patches for authoritative ternary expert codes.

Sparse patches encode sorted change positions with an adaptive Golomb-Rice
code and encode the replacement trit with one bit: once the old trit is known,
exactly two alternatives remain. Dense keyframes pack five base-3 digits per
byte (1.6 bits/trit). The encoder chooses the smaller representation.

This is the fail-closed reference format used by tests and background
transport workers. The production GPU/native encoder must emit identical
bytes; Python iteration is intentionally not placed on the learner step path.
"""

from __future__ import annotations

# FRS3 uses this geometry ahead of the patch payload. Counts and offsets are
# explicit, rather than assuming up and down have equal output widths.
ROW_SCALE_VERSION = 1
ROW_SCALE_PRODUCTION_ROWS = (2304, 384)


def row_scale_offsets(rows):
    if len(rows) != 2 or any(type(n) is not int or n <= 0 for n in rows):
        raise ValueError("row scales require positive up/down row counts, no gate")
    return (0, rows[0], rows[0] + rows[1])

import hashlib
import math
import os
import struct
from dataclasses import dataclass

import torch


_MAGIC = b"TRP1"
_VERSION = 1
_MODE_RICE = 0
_MODE_BASE243 = 1
_HEADER = struct.Struct("<4sBBBBQQQQQQ16s16s")
_TENSOR_REDUCTION_CHUNK_NUMEL = 32 * 1024 * 1024


class TernaryPatchError(ValueError):
    pass


@dataclass(frozen=True)
class TernaryPatchInfo:
    mode: str
    numel: int
    flip_count: int
    rice_parameter: int
    base_version: int
    new_version: int
    position_bytes: int
    value_bytes: int
    total_bytes: int

    @property
    def bits_per_parameter(self) -> float:
        return self.total_bytes * 8.0 / max(1, self.numel)


@dataclass(frozen=True)
class DecodedTernaryPatch:
    codes: torch.Tensor
    info: TernaryPatchInfo


@dataclass(frozen=True)
class TensorTernaryPatch:
    """Device-resident patch payload used by collective/background transport.

    ``positions`` contains either gap-varint bytes, a changed-position bitmap,
    or a dense base-243 keyframe. ``values`` contains one packed alternative
    bit per changed trit for the sparse modes. The compact metadata header is
    intentionally separate so transports can announce exact receive sizes
    before moving payload tensors.
    """

    mode: str
    numel: int
    flip_count: int
    base_version: int
    new_version: int
    positions: torch.Tensor
    values: torch.Tensor
    old_sum: int
    old_abs_sum: int
    new_sum: int
    new_abs_sum: int

    @property
    def payload_bytes(self) -> int:
        return int(self.positions.numel() + self.values.numel())

    @property
    def wire_bytes(self) -> int:
        return self.payload_bytes + 12 * 8

    @property
    def bits_per_parameter(self) -> float:
        return self.wire_bytes * 8.0 / max(1, self.numel)

    def header_tensor(self, *, device: torch.device | str | None = None) -> torch.Tensor:
        target = self.positions.device if device is None else torch.device(device)
        return torch.tensor(
            [
                1,
                _TENSOR_MODE_TO_ID[self.mode],
                self.numel,
                self.flip_count,
                self.base_version,
                self.new_version,
                self.positions.numel(),
                self.values.numel(),
                self.old_sum,
                self.old_abs_sum,
                self.new_sum,
                self.new_abs_sum,
            ],
            dtype=torch.int64,
            device=target,
        )


_TENSOR_MODE_VARINT = 0
_TENSOR_MODE_BITMAP = 1
_TENSOR_MODE_BASE243 = 2
_TENSOR_MODE_T24PAIR = 3
_TENSOR_MODE_TO_ID = {
    "varint": _TENSOR_MODE_VARINT,
    "bitmap": _TENSOR_MODE_BITMAP,
    "base243": _TENSOR_MODE_BASE243,
    "t24pair": _TENSOR_MODE_T24PAIR,
}
_TENSOR_ID_TO_MODE = {value: key for key, value in _TENSOR_MODE_TO_ID.items()}
_TENSOR_HEADER_WORDS = 12
_MAX_VARINT_BYTES = 9
_TENSOR_FRAME_MAGIC = b"TTP1"
_TENSOR_FRAME_HEADER = struct.Struct("<4s12q")


class _BitWriter:
    def __init__(self) -> None:
        self.data = bytearray()
        self.current = 0
        self.used = 0

    def write_bit(self, value: int) -> None:
        if value & 1:
            self.current |= 1 << self.used
        self.used += 1
        if self.used == 8:
            self.data.append(self.current)
            self.current = 0
            self.used = 0

    def write_bits(self, value: int, count: int) -> None:
        for shift in range(count):
            self.write_bit(value >> shift)

    def finish(self) -> bytes:
        if self.used:
            self.data.append(self.current)
            self.current = 0
            self.used = 0
        return bytes(self.data)


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def read_bit(self) -> int:
        if self.offset >= len(self.data) * 8:
            raise TernaryPatchError("truncated ternary patch bitstream")
        value = (self.data[self.offset // 8] >> (self.offset % 8)) & 1
        self.offset += 1
        return value

    def read_bits(self, count: int) -> int:
        value = 0
        for shift in range(count):
            value |= self.read_bit() << shift
        return value


def _canonical_codes(codes: torch.Tensor) -> torch.Tensor:
    result = codes.detach().to(device="cpu", dtype=torch.int8).contiguous().reshape(-1)
    if result.numel() and not bool(((result >= -1) & (result <= 1)).all()):
        raise TernaryPatchError("ternary codes must contain only -1, 0, or 1")
    return result


def _digest(codes: torch.Tensor) -> bytes:
    return hashlib.blake2b(codes.numpy().tobytes(), digest_size=16).digest()


def _pack_base243(codes: torch.Tensor) -> bytes:
    digits = (codes.to(torch.int16) + 1).tolist()
    output = bytearray(math.ceil(len(digits) / 5))
    powers = (1, 3, 9, 27, 81)
    for group_start in range(0, len(digits), 5):
        value = 0
        for offset, digit in enumerate(digits[group_start : group_start + 5]):
            value += int(digit) * powers[offset]
        output[group_start // 5] = value
    return bytes(output)


def _unpack_base243(payload: bytes, numel: int) -> torch.Tensor:
    expected = math.ceil(numel / 5)
    if len(payload) != expected:
        raise TernaryPatchError(
            f"base-243 payload has {len(payload)} bytes; expected {expected}"
        )
    output = torch.empty(numel, dtype=torch.int8)
    position = 0
    for packed in payload:
        value = int(packed)
        if value >= 243:
            raise TernaryPatchError("invalid base-243 keyframe byte")
        for _ in range(5):
            if position == numel:
                break
            output[position] = value % 3 - 1
            value //= 3
            position += 1
    return output


def _choose_rice_parameter(gaps: list[int]) -> int:
    if not gaps:
        return 0
    max_gap = max(gaps)
    max_k = min(31, max(0, max_gap.bit_length()))
    return min(
        range(max_k + 1),
        key=lambda k: sum((gap >> k) + 1 + k for gap in gaps),
    )


def _encode_sparse(
    old_codes: torch.Tensor, new_codes: torch.Tensor
) -> tuple[int, int, bytes, bytes]:
    changed = torch.nonzero(old_codes != new_codes, as_tuple=True)[0].tolist()
    gaps: list[int] = []
    previous = -1
    for position in changed:
        gaps.append(int(position) - previous - 1)
        previous = int(position)
    rice_k = _choose_rice_parameter(gaps)
    position_writer = _BitWriter()
    for gap in gaps:
        quotient = gap >> rice_k
        for _ in range(quotient):
            position_writer.write_bit(0)
        position_writer.write_bit(1)
        if rice_k:
            position_writer.write_bits(gap & ((1 << rice_k) - 1), rice_k)

    value_writer = _BitWriter()
    alternatives = {
        -1: (0, 1),
        0: (-1, 1),
        1: (-1, 0),
    }
    for position in changed:
        old_value = int(old_codes[position])
        new_value = int(new_codes[position])
        choices = alternatives[old_value]
        if new_value not in choices:
            raise TernaryPatchError("changed trit did not select a valid alternative")
        value_writer.write_bit(int(new_value == choices[1]))
    return len(changed), rice_k, position_writer.finish(), value_writer.finish()


def _decode_sparse(
    old_codes: torch.Tensor,
    *,
    flip_count: int,
    rice_k: int,
    positions_payload: bytes,
    values_payload: bytes,
) -> torch.Tensor:
    position_reader = _BitReader(positions_payload)
    value_reader = _BitReader(values_payload)
    result = old_codes.clone()
    previous = -1
    alternatives = {
        -1: (0, 1),
        0: (-1, 1),
        1: (-1, 0),
    }
    for _ in range(flip_count):
        quotient = 0
        while position_reader.read_bit() == 0:
            quotient += 1
        remainder = position_reader.read_bits(rice_k) if rice_k else 0
        position = previous + 1 + (quotient << rice_k) + remainder
        if position <= previous or position >= result.numel():
            raise TernaryPatchError("ternary patch positions are invalid or unsorted")
        old_value = int(result[position])
        result[position] = alternatives[old_value][value_reader.read_bit()]
        previous = position
    return result


def encode_ternary_patch(
    old_codes: torch.Tensor,
    new_codes: torch.Tensor,
    *,
    base_version: int,
    new_version: int,
    mode: str = "auto",
) -> bytes:
    """Encode a versioned patch, choosing sparse Rice or dense base-243."""
    if base_version < 0 or new_version <= base_version:
        raise TernaryPatchError("new_version must be greater than base_version >= 0")
    old = _canonical_codes(old_codes)
    new = _canonical_codes(new_codes)
    if old.shape != new.shape:
        raise TernaryPatchError("old and new ternary code shapes must match")
    if mode not in {"auto", "rice", "base243"}:
        raise TernaryPatchError("mode must be auto, rice, or base243")

    flip_count, rice_k, positions, values = _encode_sparse(old, new)
    dense = _pack_base243(new)
    sparse_size = len(positions) + len(values)
    use_dense = mode == "base243" or (mode == "auto" and len(dense) < sparse_size)
    if mode == "rice":
        use_dense = False
    if use_dense:
        wire_mode = _MODE_BASE243
        rice_k = 0
        positions = dense
        values = b""
    else:
        wire_mode = _MODE_RICE

    header = _HEADER.pack(
        _MAGIC,
        _VERSION,
        wire_mode,
        rice_k,
        0,
        int(old.numel()),
        int(flip_count),
        int(base_version),
        int(new_version),
        len(positions),
        len(values),
        _digest(old),
        _digest(new),
    )
    return header + positions + values


def inspect_ternary_patch(payload: bytes) -> TernaryPatchInfo:
    if len(payload) < _HEADER.size:
        raise TernaryPatchError("truncated ternary patch header")
    (
        magic,
        version,
        mode,
        rice_k,
        _flags,
        numel,
        flip_count,
        base_version,
        new_version,
        position_bytes,
        value_bytes,
        _old_digest,
        _new_digest,
    ) = _HEADER.unpack_from(payload)
    if magic != _MAGIC or version != _VERSION:
        raise TernaryPatchError("unsupported ternary patch magic or version")
    if mode not in {_MODE_RICE, _MODE_BASE243}:
        raise TernaryPatchError("unsupported ternary patch mode")
    if _HEADER.size + position_bytes + value_bytes != len(payload):
        raise TernaryPatchError("ternary patch payload length mismatch")
    return TernaryPatchInfo(
        mode="rice" if mode == _MODE_RICE else "base243",
        numel=int(numel),
        flip_count=int(flip_count),
        rice_parameter=int(rice_k),
        base_version=int(base_version),
        new_version=int(new_version),
        position_bytes=int(position_bytes),
        value_bytes=int(value_bytes),
        total_bytes=len(payload),
    )


def decode_ternary_patch(
    old_codes: torch.Tensor,
    payload: bytes,
    *,
    expected_base_version: int,
) -> DecodedTernaryPatch:
    old = _canonical_codes(old_codes)
    info = inspect_ternary_patch(payload)
    if info.base_version != expected_base_version:
        raise TernaryPatchError(
            f"base version mismatch: expected {expected_base_version}, "
            f"received {info.base_version}"
        )
    unpacked = _HEADER.unpack_from(payload)
    old_digest, new_digest = unpacked[-2], unpacked[-1]
    if info.numel != old.numel() or _digest(old) != old_digest:
        raise TernaryPatchError("ternary patch base shape or checksum mismatch")
    offset = _HEADER.size
    positions = payload[offset : offset + info.position_bytes]
    values = payload[
        offset + info.position_bytes : offset + info.position_bytes + info.value_bytes
    ]
    if info.mode == "rice":
        result = _decode_sparse(
            old,
            flip_count=info.flip_count,
            rice_k=info.rice_parameter,
            positions_payload=positions,
            values_payload=values,
        )
    else:
        if values:
            raise TernaryPatchError("base-243 keyframe cannot contain a value stream")
        result = _unpack_base243(positions, info.numel)
    observed_flips = int((result != old).sum().item())
    if observed_flips != info.flip_count or _digest(result) != new_digest:
        raise TernaryPatchError("ternary patch result count or checksum mismatch")
    return DecodedTernaryPatch(codes=result, info=info)


def _validate_device_codes(codes: torch.Tensor, *, name: str) -> torch.Tensor:
    result = codes.detach().contiguous().reshape(-1)
    if result.dtype != torch.int8:
        raise TernaryPatchError(f"{name} ternary codes must use int8 storage")
    for start in range(0, result.numel(), _TENSOR_REDUCTION_CHUNK_NUMEL):
        chunk = result[start : start + _TENSOR_REDUCTION_CHUNK_NUMEL]
        if not bool(((chunk >= -1) & (chunk <= 1)).all()):
            raise TernaryPatchError(
                f"{name} ternary codes must contain only -1, 0, or 1"
            )
    return result


def _tensor_integrity_words(codes: torch.Tensor) -> tuple[int, int]:
    code_sum = 0
    code_abs_sum = 0
    for start in range(0, codes.numel(), _TENSOR_REDUCTION_CHUNK_NUMEL):
        chunk = codes[start : start + _TENSOR_REDUCTION_CHUNK_NUMEL]
        code_sum += int(chunk.sum(dtype=torch.int64).item())
        code_abs_sum += int(chunk.abs().sum(dtype=torch.int64).item())
    return code_sum, code_abs_sum


def _tensor_difference_count(left: torch.Tensor, right: torch.Tensor) -> int:
    if left.shape != right.shape or left.device != right.device:
        raise TernaryPatchError("tensor difference inputs must match shape and device")
    differences = 0
    for start in range(0, left.numel(), _TENSOR_REDUCTION_CHUNK_NUMEL):
        stop = start + _TENSOR_REDUCTION_CHUNK_NUMEL
        differences += int((left[start:stop] != right[start:stop]).sum().item())
    return differences


def _pack_bits_tensor(bits: torch.Tensor) -> torch.Tensor:
    bits = bits.reshape(-1).to(dtype=torch.int16)
    if not bits.numel():
        return torch.empty(0, dtype=torch.uint8, device=bits.device)
    padded = (8 - bits.numel() % 8) % 8
    if padded:
        bits = torch.nn.functional.pad(bits, (0, padded))
    powers = torch.tensor(
        [1, 2, 4, 8, 16, 32, 64, 128],
        dtype=torch.int16,
        device=bits.device,
    )
    return (bits.reshape(-1, 8) * powers).sum(dim=1).to(torch.uint8)


def _unpack_bits_tensor(payload: torch.Tensor, count: int) -> torch.Tensor:
    if count < 0 or payload.dtype != torch.uint8:
        raise TernaryPatchError("invalid packed-bit payload")
    expected = (count + 7) // 8
    if payload.numel() != expected:
        raise TernaryPatchError(
            f"packed-bit payload has {payload.numel()} bytes; expected {expected}"
        )
    if not count:
        return torch.empty(0, dtype=torch.bool, device=payload.device)
    if payload.device.type == "cpu":
        # Relay replay expands millions of bits at a time. Avoid the int64
        # position/index tensors and their native-thread fanout on this path.
        # unpackbits owns its output; the tensor safely retains that array.
        import numpy as np

        return torch.from_numpy(
            np.unpackbits(payload.numpy(), count=count, bitorder="little").view(np.bool_)
        )
    positions = torch.arange(count, dtype=torch.long, device=payload.device)
    selected = payload.index_select(0, torch.div(positions, 8, rounding_mode="floor"))
    return ((selected.to(torch.int16) >> (positions % 8)) & 1).bool()


def _pack_base243_tensor(codes: torch.Tensor) -> torch.Tensor:
    digits = codes.to(torch.int16) + 1
    padded = (5 - digits.numel() % 5) % 5
    if padded:
        digits = torch.nn.functional.pad(digits, (0, padded))
    if not digits.numel():
        return torch.empty(0, dtype=torch.uint8, device=codes.device)
    powers = torch.tensor(
        [1, 3, 9, 27, 81],
        dtype=torch.int16,
        device=codes.device,
    )
    return (digits.reshape(-1, 5) * powers).sum(dim=1).to(torch.uint8)


def _unpack_base243_tensor(payload: torch.Tensor, numel: int) -> torch.Tensor:
    expected = (numel + 4) // 5
    if payload.dtype != torch.uint8 or payload.numel() != expected:
        raise TernaryPatchError(
            f"base-243 tensor payload has {payload.numel()} bytes; expected {expected}"
        )
    if payload.numel() and not bool((payload < 243).all()):
        raise TernaryPatchError("invalid base-243 tensor payload byte")
    if not numel:
        return torch.empty(0, dtype=torch.int8, device=payload.device)
    packed = payload.to(torch.int16).unsqueeze(1)
    powers = torch.tensor(
        [1, 3, 9, 27, 81],
        dtype=torch.int16,
        device=payload.device,
    )
    return ((packed // powers) % 3).reshape(-1)[:numel].sub(1).to(torch.int8)


def _gap_varint_lengths(gaps: torch.Tensor) -> torch.Tensor:
    lengths = torch.ones_like(gaps, dtype=torch.long)
    for byte_index in range(1, _MAX_VARINT_BYTES):
        lengths.add_(gaps >= (1 << (7 * byte_index)))
    return lengths


def _encode_gap_varints(changed: torch.Tensor) -> torch.Tensor:
    if not changed.numel():
        return torch.empty(0, dtype=torch.uint8, device=changed.device)
    previous = torch.cat(
        (
            torch.full((1,), -1, dtype=torch.long, device=changed.device),
            changed[:-1],
        )
    )
    gaps = changed - previous - 1
    lengths = _gap_varint_lengths(gaps)
    offsets = lengths.cumsum(0) - lengths
    byte_count = int(lengths.sum().item())
    payload = torch.empty(byte_count, dtype=torch.uint8, device=changed.device)
    for byte_index in range(_MAX_VARINT_BYTES):
        present = lengths > byte_index
        if not bool(present.any()):
            break
        destination = offsets[present] + byte_index
        values = ((gaps[present] >> (7 * byte_index)) & 0x7F).to(torch.uint8)
        values = values | ((lengths[present] > byte_index + 1).to(torch.uint8) << 7)
        payload.index_copy_(0, destination, values)
    return payload


def _decode_gap_varints(
    payload: torch.Tensor,
    *,
    flip_count: int,
    numel: int,
) -> torch.Tensor:
    if payload.dtype != torch.uint8:
        raise TernaryPatchError("gap-varint payload must use uint8 storage")
    if flip_count == 0:
        if payload.numel():
            raise TernaryPatchError("zero-flip patch contains position bytes")
        return torch.empty(0, dtype=torch.long, device=payload.device)
    terminal = torch.nonzero((payload & 0x80) == 0, as_tuple=True)[0]
    if terminal.numel() != flip_count:
        raise TernaryPatchError(
            "gap-varint terminator count does not match the declared flip count"
        )
    starts = torch.cat(
        (
            torch.zeros(1, dtype=torch.long, device=payload.device),
            terminal[:-1] + 1,
        )
    )
    lengths = terminal - starts + 1
    if bool((lengths > _MAX_VARINT_BYTES).any()):
        raise TernaryPatchError("gap-varint exceeds the supported integer width")
    gaps = torch.zeros(flip_count, dtype=torch.long, device=payload.device)
    for byte_index in range(_MAX_VARINT_BYTES):
        present = lengths > byte_index
        if not bool(present.any()):
            break
        source = starts[present] + byte_index
        values = payload.index_select(0, source).to(torch.long) & 0x7F
        gaps[present] |= values << (7 * byte_index)
    changed = (gaps + 1).cumsum(0) - 1
    if (
        bool((changed < 0).any())
        or bool((changed >= numel).any())
        or (changed.numel() > 1 and bool((changed[1:] <= changed[:-1]).any()))
    ):
        raise TernaryPatchError("gap-varint positions are invalid or unsorted")
    return changed


def _replacement_bits(
    old_codes: torch.Tensor,
    new_codes: torch.Tensor,
    changed: torch.Tensor,
) -> torch.Tensor:
    old_values = old_codes.index_select(0, changed)
    new_values = new_codes.index_select(0, changed)
    valid = (new_values != old_values) & (new_values >= -1) & (new_values <= 1)
    if valid.numel() and not bool(valid.all()):
        raise TernaryPatchError("changed trit did not select a valid alternative")
    return torch.where(
        old_values == 1,
        new_values == 0,
        new_values == 1,
    )


def _apply_replacement_bits(
    old_codes: torch.Tensor,
    changed: torch.Tensor,
    packed_values: torch.Tensor,
) -> torch.Tensor:
    bits = _unpack_bits_tensor(packed_values, changed.numel())
    old_values = old_codes.index_select(0, changed)
    new_values = torch.where(
        old_values == -1,
        bits.to(torch.int8),
        torch.where(
            old_values == 0,
            bits.to(torch.int8) * 2 - 1,
            bits.to(torch.int8) - 1,
        ),
    )
    result = old_codes.clone()
    result.index_copy_(0, changed, new_values)
    return result


def _t24_group_patch_enabled() -> bool:
    return os.environ.get("MESH_TERNARY_24_WIRE", "0").strip() == "1"


def _pack_u32(value: int, *, device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [
            value & 255,
            (value >> 8) & 255,
            (value >> 16) & 255,
            (value >> 24) & 255,
        ],
        dtype=torch.uint8,
        device=device,
    )


def _unpack_u32(payload: torch.Tensor) -> int:
    if payload.numel() < 4:
        raise TernaryPatchError("truncated t24pair group count")
    b = payload[:4].to(dtype=torch.int64)
    return int(b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24))


def _encode_t24_group_patch(
    old_codes: torch.Tensor, new_codes: torch.Tensor
) -> tuple[int, torch.Tensor, torch.Tensor] | None:
    """Sparse patch of changed 8-wide 2:4 groups.

    Positions are gap-varints of group indices. Values are uint32 n_groups
    plus the 9-bit pair-codec state of each new group. Returns None when
    the layout cannot use the codec (numel % 8 != 0).
    """
    if old_codes.numel() % 8:
        return None
    n_groups = old_codes.numel() // 8
    changed_groups = torch.nonzero(
        (old_codes.view(n_groups, 8) != new_codes.view(n_groups, 8)).any(dim=1),
        as_tuple=True,
    )[0].to(torch.long)
    n_changed = int(changed_groups.numel())
    if n_changed == 0:
        values = _pack_u32(0, device=old_codes.device)
        positions = torch.empty(0, dtype=torch.uint8, device=old_codes.device)
        return 0, positions, values
    from mesh.runtime.compression.ternary24_wire import pack_ternary24_pairs

    new_groups = new_codes.view(n_groups, 8).index_select(0, changed_groups)
    packed_states = pack_ternary24_pairs(new_groups.reshape(-1))
    values = torch.cat(
        [_pack_u32(n_changed, device=old_codes.device), packed_states]
    )
    positions = _encode_gap_varints(changed_groups)
    return n_changed, positions, values


def _decode_t24_group_patch(
    old_codes: torch.Tensor,
    *,
    positions: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    if old_codes.numel() % 8:
        raise TernaryPatchError("t24pair patch requires numel % 8 == 0")
    n_groups = old_codes.numel() // 8
    n_changed = _unpack_u32(values)
    group_ids = _decode_gap_varints(
        positions, flip_count=n_changed, numel=n_groups
    )
    from mesh.runtime.compression.ternary24_wire import unpack_ternary24_pairs

    if n_changed == 0:
        return old_codes.clone()
    new_groups = unpack_ternary24_pairs(values[4:], n_changed * 8).view(
        n_changed, 8
    )
    result = old_codes.clone().view(n_groups, 8)
    result.index_copy_(0, group_ids, new_groups.to(dtype=result.dtype))
    return result.reshape(-1)


@torch.no_grad()
def encode_ternary_patch_tensors(
    old_codes: torch.Tensor,
    new_codes: torch.Tensor,
    *,
    base_version: int,
    new_version: int,
    mode: str = "auto",
) -> TensorTernaryPatch:
    """Encode an exact patch with device-side tensor operations.

    Sparse positions use unsigned LEB128 gaps. This is slightly less dense
    than Golomb-Rice on a perfectly geometric flip process, but it is easy to
    encode and decode in parallel on CUDA and remains close to the entropy
    limit at the measured one-to-five-percent flip densities.
    """

    if base_version < 0 or new_version <= base_version:
        raise TernaryPatchError("new_version must be greater than base_version >= 0")
    old = _validate_device_codes(old_codes, name="old")
    new = _validate_device_codes(new_codes, name="new")
    if old.shape != new.shape or old.device != new.device:
        raise TernaryPatchError("old and new tensor codes must match shape and device")
    if mode not in {"auto", "varint", "bitmap", "base243", "t24pair"}:
        raise TernaryPatchError(
            "tensor mode must be auto, varint, bitmap, base243, or t24pair"
        )

    changed = torch.nonzero(old != new, as_tuple=True)[0].to(torch.long)
    flip_count = int(changed.numel())
    value_bytes = (flip_count + 7) // 8
    if flip_count:
        previous = torch.cat(
            (
                torch.full((1,), -1, dtype=torch.long, device=changed.device),
                changed[:-1],
            )
        )
        varint_bytes = int(_gap_varint_lengths(changed - previous - 1).sum().item())
    else:
        varint_bytes = 0
    candidate_sizes = {
        "varint": varint_bytes + value_bytes,
        "bitmap": (old.numel() + 7) // 8 + value_bytes,
        "base243": (old.numel() + 4) // 5,
    }
    t24_payload = None
    if mode in {"auto", "t24pair"} and (
        mode == "t24pair" or _t24_group_patch_enabled()
    ):
        try:
            t24_payload = _encode_t24_group_patch(old, new)
        except ValueError:
            t24_payload = None
        if t24_payload is not None:
            candidate_sizes["t24pair"] = int(
                t24_payload[1].numel() + t24_payload[2].numel()
            )
    selected_mode = (
        min(candidate_sizes, key=candidate_sizes.__getitem__) if mode == "auto" else mode
    )
    if selected_mode == "t24pair" and t24_payload is None:
        raise TernaryPatchError("t24pair requires numel % 8 == 0")

    values = torch.empty(0, dtype=torch.uint8, device=old.device)
    if selected_mode == "base243":
        positions = _pack_base243_tensor(new)
    elif selected_mode == "t24pair":
        assert t24_payload is not None
        positions = t24_payload[1]
        values = t24_payload[2]
    else:
        bits = _replacement_bits(old, new, changed)
        values = _pack_bits_tensor(bits)
        positions = (
            _encode_gap_varints(changed)
            if selected_mode == "varint"
            else _pack_bits_tensor(old != new)
        )
    old_sum, old_abs_sum = _tensor_integrity_words(old)
    new_sum, new_abs_sum = _tensor_integrity_words(new)
    return TensorTernaryPatch(
        mode=selected_mode,
        numel=old.numel(),
        flip_count=flip_count,
        base_version=int(base_version),
        new_version=int(new_version),
        positions=positions,
        values=values,
        old_sum=old_sum,
        old_abs_sum=old_abs_sum,
        new_sum=new_sum,
        new_abs_sum=new_abs_sum,
    )


def tensor_ternary_patch_from_header(
    header: torch.Tensor,
    positions: torch.Tensor,
    values: torch.Tensor,
) -> TensorTernaryPatch:
    if header.dtype != torch.int64 or header.numel() != _TENSOR_HEADER_WORDS:
        raise TernaryPatchError("invalid tensor ternary patch header")
    words = [int(value) for value in header.tolist()]
    (
        version,
        mode_id,
        numel,
        flip_count,
        base_version,
        new_version,
        position_bytes,
        value_bytes,
        old_sum,
        old_abs_sum,
        new_sum,
        new_abs_sum,
    ) = words
    if version != 1 or mode_id not in _TENSOR_ID_TO_MODE:
        raise TernaryPatchError("unsupported tensor ternary patch version or mode")
    if position_bytes != positions.numel() or value_bytes != values.numel():
        raise TernaryPatchError("tensor ternary patch payload length mismatch")
    return TensorTernaryPatch(
        mode=_TENSOR_ID_TO_MODE[mode_id],
        numel=numel,
        flip_count=flip_count,
        base_version=base_version,
        new_version=new_version,
        positions=positions,
        values=values,
        old_sum=old_sum,
        old_abs_sum=old_abs_sum,
        new_sum=new_sum,
        new_abs_sum=new_abs_sum,
    )


def serialize_ternary_patch_tensors(patch: TensorTernaryPatch) -> bytes:
    """Serialize a device patch for durable WAN/object-store transport."""

    header = tuple(int(value) for value in patch.header_tensor(device="cpu").tolist())
    positions = patch.positions.detach().to(device="cpu", dtype=torch.uint8).numpy()
    values = patch.values.detach().to(device="cpu", dtype=torch.uint8).numpy()
    return (
        _TENSOR_FRAME_HEADER.pack(_TENSOR_FRAME_MAGIC, *header)
        + positions.tobytes()
        + values.tobytes()
    )


def deserialize_ternary_patch_tensors(
    payload: bytes,
    *,
    device: torch.device | str = "cpu",
) -> TensorTernaryPatch:
    """Restore a durable device patch and validate its exact byte lengths."""

    raw = bytes(payload)
    if len(raw) < _TENSOR_FRAME_HEADER.size:
        raise TernaryPatchError("truncated tensor ternary patch frame")
    unpacked = _TENSOR_FRAME_HEADER.unpack_from(raw)
    if unpacked[0] != _TENSOR_FRAME_MAGIC:
        raise TernaryPatchError("unsupported tensor ternary patch frame")
    header = torch.tensor(unpacked[1:], dtype=torch.int64)
    position_bytes = int(header[6])
    value_bytes = int(header[7])
    if (
        position_bytes < 0
        or value_bytes < 0
        or _TENSOR_FRAME_HEADER.size + position_bytes + value_bytes != len(raw)
    ):
        raise TernaryPatchError("tensor ternary patch frame length mismatch")
    offset = _TENSOR_FRAME_HEADER.size
    positions = (
        torch.frombuffer(
            bytearray(raw[offset : offset + position_bytes]),
            dtype=torch.uint8,
        ).clone()
        if position_bytes
        else torch.empty(0, dtype=torch.uint8)
    )
    values = (
        torch.frombuffer(
            bytearray(raw[offset + position_bytes :]),
            dtype=torch.uint8,
        ).clone()
        if value_bytes
        else torch.empty(0, dtype=torch.uint8)
    )
    target = torch.device(device)
    return tensor_ternary_patch_from_header(
        header.to(target),
        positions.to(target),
        values.to(target),
    )


@torch.no_grad()
def decode_ternary_patch_tensors(
    old_codes: torch.Tensor,
    patch: TensorTernaryPatch,
    *,
    expected_base_version: int,
) -> torch.Tensor:
    old = _validate_device_codes(old_codes, name="old")
    if patch.base_version != expected_base_version:
        raise TernaryPatchError(
            f"base version mismatch: expected {expected_base_version}, "
            f"received {patch.base_version}"
        )
    if patch.new_version <= patch.base_version:
        raise TernaryPatchError("tensor patch version did not advance")
    if patch.numel != old.numel():
        raise TernaryPatchError("tensor patch base shape mismatch")
    if _tensor_integrity_words(old) != (patch.old_sum, patch.old_abs_sum):
        raise TernaryPatchError("tensor patch base checksum mismatch")
    if patch.mode == "base243":
        if patch.values.numel():
            raise TernaryPatchError("base-243 tensor keyframe has a value stream")
        result = _unpack_base243_tensor(patch.positions, patch.numel)
    elif patch.mode == "t24pair":
        result = _decode_t24_group_patch(
            old, positions=patch.positions, values=patch.values
        )
    else:
        changed = (
            _decode_gap_varints(
                patch.positions,
                flip_count=patch.flip_count,
                numel=patch.numel,
            )
            if patch.mode == "varint"
            else torch.nonzero(
                _unpack_bits_tensor(patch.positions, patch.numel),
                as_tuple=True,
            )[0]
        )
        if changed.numel() != patch.flip_count:
            raise TernaryPatchError("tensor patch bitmap flip count mismatch")
        result = _apply_replacement_bits(old, changed, patch.values)
    observed_flips = (
        _tensor_difference_count(result, old)
        if patch.mode in {"base243", "t24pair"}
        else int(changed.numel())
    )
    if observed_flips != patch.flip_count:
        raise TernaryPatchError("tensor patch result flip count mismatch")
    if _tensor_integrity_words(result) != (patch.new_sum, patch.new_abs_sum):
        raise TernaryPatchError("tensor patch result checksum mismatch")
    return result
