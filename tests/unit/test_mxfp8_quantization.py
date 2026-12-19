from __future__ import annotations

import torch

from mesh.model.triton_ternary_native import quantize_rows_mxfp8


def _decode_mxfp8(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows, k = values.shape
    decoded = values.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
    exponent = scales.to(torch.int16) - 127
    return (decoded * torch.exp2(exponent.float()).unsqueeze(-1)).reshape(rows, k)


def test_mxfp8_quantization_shapes_and_error() -> None:
    generator = torch.Generator().manual_seed(1234)
    source = torch.randn(7, 96, generator=generator, dtype=torch.float32) * 3.0

    values, scales = quantize_rows_mxfp8(source)
    reconstructed = _decode_mxfp8(values, scales)

    assert values.dtype == torch.uint8
    assert scales.dtype == torch.uint8
    assert values.shape == source.shape
    assert scales.shape == (7, 3)
    relative_l2 = (reconstructed - source).norm() / source.norm()
    assert float(relative_l2) < 0.04


def test_mxfp8_indexed_quantization_matches_gather() -> None:
    generator = torch.Generator().manual_seed(5678)
    source = torch.randn(9, 64, generator=generator, dtype=torch.float32)
    row_ids = torch.tensor([8, 2, 5, 2, 0], dtype=torch.long)

    indexed_values, indexed_scales = quantize_rows_mxfp8(source, row_ids)
    gathered_values, gathered_scales = quantize_rows_mxfp8(source[row_ids])

    torch.testing.assert_close(indexed_values, gathered_values, rtol=0, atol=0)
    torch.testing.assert_close(indexed_scales, gathered_scales, rtol=0, atol=0)
