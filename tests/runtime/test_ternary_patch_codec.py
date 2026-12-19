from __future__ import annotations

import math

import pytest
import torch

from mesh.runtime.ternary_patch_codec import (
    TernaryPatchError,
    _unpack_bits_tensor,
    decode_ternary_patch,
    decode_ternary_patch_tensors,
    deserialize_ternary_patch_tensors,
    encode_ternary_patch,
    encode_ternary_patch_tensors,
    inspect_ternary_patch,
    serialize_ternary_patch_tensors,
    tensor_ternary_patch_from_header,
)


@pytest.mark.parametrize("count", [0, 1, 7, 8, 9, 31, 32, 33, 1025])
def test_cpu_unpack_bits_exact_little_endian_boundaries(count: int) -> None:
    size = (count + 7) // 8
    # Exercise strided input and arbitrary nonzero padding bits as well.
    storage = torch.arange(size * 2, dtype=torch.int64).mul(73).add(255).to(torch.uint8)
    payload = storage[::2]
    expected = torch.tensor(
        [(int(payload[i // 8]) >> (i % 8)) & 1 for i in range(count)],
        dtype=torch.bool,
    )
    actual = _unpack_bits_tensor(payload, count)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The result must own its decoded bits, independent of source lifetime.
    payload.zero_()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("payload,count", [
    (torch.tensor([1], dtype=torch.uint8), -1),
    (torch.tensor([1], dtype=torch.int8), 1),
    (torch.tensor([], dtype=torch.uint8), 1),
    (torch.tensor([1, 2], dtype=torch.uint8), 8),
])
def test_cpu_unpack_bits_retains_validation(payload: torch.Tensor, count: int) -> None:
    with pytest.raises(TernaryPatchError):
        _unpack_bits_tensor(payload, count)


def _codes(size: int, seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, (size,), generator=generator, dtype=torch.int8)


def test_sparse_rice_patch_roundtrip_and_density() -> None:
    old = _codes(100_000)
    new = old.clone()
    changed = torch.arange(17, old.numel(), 100)
    new[changed] = torch.where(old[changed] == 1, -1, old[changed] + 1)

    payload = encode_ternary_patch(old, new, base_version=11, new_version=12)
    info = inspect_ternary_patch(payload)
    decoded = decode_ternary_patch(old, payload, expected_base_version=11)

    assert info.mode == "rice"
    assert info.flip_count == changed.numel()
    assert info.bits_per_parameter < 0.11
    torch.testing.assert_close(decoded.codes, new)


def test_dense_base243_keyframe_is_five_trits_per_byte() -> None:
    old = _codes(10_003, seed=1)
    new = _codes(10_003, seed=2)

    payload = encode_ternary_patch(old, new, base_version=2, new_version=3)
    info = inspect_ternary_patch(payload)
    decoded = decode_ternary_patch(old, payload, expected_base_version=2)

    assert info.mode == "base243"
    assert info.position_bytes == math.ceil(old.numel() / 5)
    torch.testing.assert_close(decoded.codes, new)


def test_zero_flip_patch_roundtrip() -> None:
    old = _codes(257)
    payload = encode_ternary_patch(old, old, base_version=4, new_version=5)

    decoded = decode_ternary_patch(old, payload, expected_base_version=4)

    assert decoded.info.mode == "rice"
    assert decoded.info.flip_count == 0
    torch.testing.assert_close(decoded.codes, old)


def test_wrong_base_version_or_codes_fail_closed() -> None:
    old = _codes(128)
    new = old.roll(1)
    payload = encode_ternary_patch(old, new, base_version=8, new_version=9)

    with pytest.raises(TernaryPatchError, match="base version mismatch"):
        decode_ternary_patch(old, payload, expected_base_version=7)
    corrupted_base = old.clone()
    corrupted_base[0] = -1 if int(old[0]) != -1 else 1
    with pytest.raises(TernaryPatchError, match="checksum mismatch"):
        decode_ternary_patch(corrupted_base, payload, expected_base_version=8)


def test_corrupt_payload_fails_closed() -> None:
    old = _codes(128)
    payload = bytearray(
        encode_ternary_patch(old, old.roll(1), base_version=1, new_version=2)
    )
    payload[-1] ^= 0x40

    with pytest.raises(TernaryPatchError, match="checksum mismatch"):
        decode_ternary_patch(old, bytes(payload), expected_base_version=1)


@pytest.mark.parametrize("mode", ["varint", "bitmap", "base243", "auto"])
def test_tensor_patch_roundtrip(mode: str) -> None:
    old = _codes(20_003)
    new = old.clone()
    changed = torch.tensor([0, 3, 127, 128, 4097, 19_999, 20_002])
    new[changed] = torch.where(old[changed] == 1, -1, old[changed] + 1)

    patch = encode_ternary_patch_tensors(
        old,
        new,
        base_version=17,
        new_version=18,
        mode=mode,
    )
    rebuilt = tensor_ternary_patch_from_header(
        patch.header_tensor(),
        patch.positions,
        patch.values,
    )
    decoded = decode_ternary_patch_tensors(
        old,
        rebuilt,
        expected_base_version=17,
    )

    assert rebuilt.flip_count == changed.numel()
    torch.testing.assert_close(decoded, new)


def test_tensor_patch_durable_frame_roundtrip() -> None:
    old = _codes(4096, seed=81)
    new = old.clone()
    new[::37] = torch.where(old[::37] == 1, -1, old[::37] + 1)
    patch = encode_ternary_patch_tensors(
        old,
        new,
        base_version=11,
        new_version=12,
    )

    restored = deserialize_ternary_patch_tensors(
        serialize_ternary_patch_tensors(patch)
    )

    assert restored.mode == patch.mode
    assert restored.base_version == 11
    assert restored.new_version == 12
    torch.testing.assert_close(
        decode_ternary_patch_tensors(
            old,
            restored,
            expected_base_version=11,
        ),
        new,
    )


def test_tensor_zero_flip_patch_durable_frame_roundtrip() -> None:
    old = torch.zeros(37, dtype=torch.int8)
    patch = encode_ternary_patch_tensors(
        old,
        old,
        base_version=3,
        new_version=4,
    )

    restored = deserialize_ternary_patch_tensors(
        serialize_ternary_patch_tensors(patch)
    )
    decoded = decode_ternary_patch_tensors(
        old,
        restored,
        expected_base_version=3,
    )

    assert restored.flip_count == 0
    torch.testing.assert_close(decoded, old)


def test_tensor_auto_codec_is_compact_at_measured_flip_rates() -> None:
    old = _codes(1_000_000)
    for stride, maximum_bits in ((100, 0.14), (20, 0.55)):
        new = old.clone()
        changed = torch.arange(0, old.numel(), stride)
        new[changed] = torch.where(old[changed] == 1, -1, old[changed] + 1)

        patch = encode_ternary_patch_tensors(
            old,
            new,
            base_version=3,
            new_version=4,
        )

        assert patch.mode == "varint"
        assert patch.bits_per_parameter < maximum_bits
        assert patch.payload_bytes < changed.numel() * 5


def test_tensor_patch_fails_closed_on_wrong_base_or_payload() -> None:
    old = _codes(1024)
    new = old.clone()
    new[::31] = torch.where(old[::31] == 1, -1, old[::31] + 1)
    patch = encode_ternary_patch_tensors(
        old,
        new,
        base_version=8,
        new_version=9,
        mode="varint",
    )

    with pytest.raises(TernaryPatchError, match="base version mismatch"):
        decode_ternary_patch_tensors(old, patch, expected_base_version=7)

    broken_header = patch.header_tensor()
    broken_header[-1] += 1
    broken = tensor_ternary_patch_from_header(
        broken_header,
        patch.positions,
        patch.values,
    )
    with pytest.raises(TernaryPatchError, match="result checksum mismatch"):
        decode_ternary_patch_tensors(old, broken, expected_base_version=8)


def _t24_legal_codes(n_groups: int, seed: int = 0) -> torch.Tensor:
    """Pair-sparse codes: at most 2 nonzero pairs per aligned 8."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros(n_groups, 4, 2, dtype=torch.int8)
    for i in range(n_groups):
        kept = torch.randperm(4, generator=g)[:2]
        vals = torch.randint(-1, 2, (2, 2), generator=g, dtype=torch.int8)
        out[i, kept] = vals
    return out.reshape(-1)


def test_t24pair_tensor_patch_roundtrip() -> None:
    old = _t24_legal_codes(512, seed=3)
    new = old.clone()
    # Clustered combo change: rewrite 40 whole groups (up to 8 trits each).
    new.view(-1, 8)[torch.arange(0, 400, 10)] = _t24_legal_codes(
        40, seed=9
    ).view(40, 8)
    patch = encode_ternary_patch_tensors(
        old, new, base_version=4, new_version=5, mode="t24pair"
    )
    decoded = decode_ternary_patch_tensors(
        old, patch, expected_base_version=4
    )
    assert patch.mode == "t24pair"
    torch.testing.assert_close(decoded, new)


def test_t24pair_auto_wins_on_clustered_2of4_flips(monkeypatch) -> None:
    monkeypatch.setenv("MESH_TERNARY_24_WIRE", "1")
    old = _t24_legal_codes(2048, seed=1)
    new = old.clone()
    new.view(-1, 8)[:64] = _t24_legal_codes(64, seed=2).view(64, 8)
    patch = encode_ternary_patch_tensors(
        old, new, base_version=1, new_version=2, mode="auto"
    )
    decoded = decode_ternary_patch_tensors(
        old, patch, expected_base_version=1
    )
    torch.testing.assert_close(decoded, new)
    varint = encode_ternary_patch_tensors(
        old, new, base_version=1, new_version=2, mode="varint"
    )
    assert patch.payload_bytes <= varint.payload_bytes
