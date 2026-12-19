from __future__ import annotations

import torch

from mesh.optim.lora_muon import (
    lora_muon_factor_update,
    matrix_inverse_sqrt_ns,
    polar_express_orthogonalize,
)


def test_matrix_inverse_sqrt_ns_whitens_positive_definite_batch() -> None:
    generator = torch.Generator().manual_seed(31)
    source = torch.randn(4, 8, 8, generator=generator)
    matrices = source.transpose(-2, -1) @ source + 0.25 * torch.eye(8).unsqueeze(0)

    inverse_root = matrix_inverse_sqrt_ns(matrices)
    identity = torch.eye(8).expand(4, -1, -1)

    torch.testing.assert_close(
        inverse_root @ matrices @ inverse_root,
        identity,
        rtol=8e-3,
        atol=8e-3,
    )


def test_polar_express_orthogonalizes_tall_matrix_batch() -> None:
    generator = torch.Generator().manual_seed(37)
    matrices = torch.randn(4, 32, 8, generator=generator)

    polar = polar_express_orthogonalize(matrices)
    identity = torch.eye(8).expand(4, -1, -1)

    torch.testing.assert_close(
        polar.transpose(-2, -1) @ polar,
        identity,
        rtol=4e-3,
        atol=4e-3,
    )


def test_lora_muon_update_is_invariant_to_scalar_factor_gauge() -> None:
    generator = torch.Generator().manual_seed(41)
    factor_a = torch.randn(2, 4, 9, generator=generator)
    factor_b = torch.randn(2, 7, 4, generator=generator)
    gradient = torch.randn(2, 7, 9, generator=generator)
    grad_a = factor_b.transpose(-2, -1) @ gradient
    grad_b = gradient @ factor_a.transpose(-2, -1)
    gauge = 3.0

    reference = lora_muon_factor_update(
        factor_a,
        factor_b,
        grad_a,
        grad_b,
        learning_rate=0.01,
        orthogonalizer="polar_express",
        sign_steps=8,
    )
    transformed = lora_muon_factor_update(
        factor_a / gauge,
        factor_b * gauge,
        grad_a * gauge,
        grad_b / gauge,
        learning_rate=0.01,
        orthogonalizer="polar_express",
        sign_steps=8,
    )

    reference_delta = reference.next_b @ reference.next_a - factor_b @ factor_a
    transformed_delta = transformed.next_b @ transformed.next_a - factor_b @ factor_a
    torch.testing.assert_close(
        transformed_delta,
        reference_delta,
        rtol=2e-2,
        atol=2e-3,
    )


def test_lora_muon_product_step_is_independent_of_external_scale() -> None:
    generator = torch.Generator().manual_seed(43)
    factor_a = torch.randn(3, 4, 9, generator=generator)
    factor_b = torch.randn(3, 7, 4, generator=generator)
    gradient = torch.randn(3, 7, 9, generator=generator)
    grad_a = factor_b.transpose(-2, -1) @ gradient
    grad_b = gradient @ factor_a.transpose(-2, -1)
    product_scale = 4.0

    scaled = lora_muon_factor_update(
        factor_a,
        factor_b,
        product_scale * grad_a,
        product_scale * grad_b,
        learning_rate=0.01,
        scale=product_scale,
    )
    effective_a = factor_a * product_scale**0.5
    effective_b = factor_b * product_scale**0.5
    direct = lora_muon_factor_update(
        effective_a,
        effective_b,
        grad_a * product_scale**0.5,
        grad_b * product_scale**0.5,
        learning_rate=0.01,
    )

    torch.testing.assert_close(
        product_scale * (scaled.next_b @ scaled.next_a),
        direct.next_b @ direct.next_a,
        rtol=2e-3,
        atol=2e-3,
    )


def test_lora_muon_can_skip_diagnostics_without_changing_update() -> None:
    generator = torch.Generator().manual_seed(47)
    factor_a = torch.randn(3, 4, 9, generator=generator)
    factor_b = torch.randn(3, 7, 4, generator=generator)
    direction_a = torch.randn(factor_a.shape, generator=generator)
    direction_b = torch.randn(factor_b.shape, generator=generator)

    measured = lora_muon_factor_update(
        factor_a,
        factor_b,
        direction_a,
        direction_b,
        learning_rate=0.01,
    )
    unmeasured = lora_muon_factor_update(
        factor_a,
        factor_b,
        direction_a,
        direction_b,
        learning_rate=0.01,
        collect_diagnostics=False,
    )

    torch.testing.assert_close(unmeasured.next_a, measured.next_a)
    torch.testing.assert_close(unmeasured.next_b, measured.next_b)
    assert torch.count_nonzero(unmeasured.tangent_norm) == 0
    assert torch.count_nonzero(unmeasured.gram_condition) == 0
