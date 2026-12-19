import pytest
import torch

from mesh.model.triton_ternary_native import (
    pack_ternary_2bit,
    pack_ternary_e2m1,
    unpack_ternary_2bit,
    unpack_ternary_2bit_rows,
    unpack_ternary_e2m1_rows,
)


@pytest.mark.parametrize("numel", [0, 1, 3, 4, 5, 31, 32, 1025])
def test_ternary_wire_codec_roundtrip(numel: int) -> None:
    torch.manual_seed(numel)
    source = torch.randint(-1, 2, (numel,), dtype=torch.int8)
    packed = pack_ternary_2bit(source)
    restored = unpack_ternary_2bit(packed, numel)
    assert packed.numel() == (numel + 3) // 4
    assert torch.equal(restored, source)


def test_ternary_wire_codec_rejects_short_payload() -> None:
    with pytest.raises(ValueError, match="too small"):
        unpack_ternary_2bit(torch.zeros(2, dtype=torch.uint8), 9)


def test_ternary_wire_codec_selected_rows() -> None:
    source = torch.randint(-1, 2, (7, 4, 8), dtype=torch.int8)
    row_ids = torch.tensor([6, 1, 4, 1], dtype=torch.long)
    packed = pack_ternary_2bit(source)
    restored = unpack_ternary_2bit_rows(packed, row_ids, (4, 8))
    assert torch.equal(restored, source[row_ids])


def test_e2m1_execution_cache_selected_rows() -> None:
    source = torch.randint(-1, 2, (7, 6, 8), dtype=torch.int8)
    row_ids = torch.tensor([6, 1, 4, 1], dtype=torch.long)
    packed_kmajor = pack_ternary_e2m1(source).transpose(1, 2).contiguous()
    restored = unpack_ternary_e2m1_rows(packed_kmajor, row_ids, (6, 8))
    assert torch.equal(restored, source[row_ids])
