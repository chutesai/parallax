from __future__ import annotations

import pytest
import torch

from mesh.model.moe import MoELayer
from mesh.model.parallax_evolution import (
    PublicationDecision,
    SurrogateManifest,
    SemanticStepContext,
    align_relu2_factors,
    batched_surrogate_health_components,
    benjamini_hochberg_mask,
    credit_manifest_id,
    estimate_svd_delta_payload_bytes,
    evaluate_publication_candidate,
    fit_batched_affine_calibration,
    install_indexed_rows_,
    input_vjp_coefficients,
    owner_routing_geometry,
    owned_input_vjp_scale,
    owner_residual_router_correction,
    published_surrogate_router_credit,
    selected_sigmoid_jacobian_transpose,
    selected_sigmoid_single_slot_jacobian_norm_sq,
    sequential_fdr_budget,
    semantic_transaction_id,
    surrogate_health_components,
    surrogate_health_error,
    summarize_owner_routing_geometry,
    tensor_checksum,
    validate_manifest_transition,
)


def test_owner_routing_geometry_distinguishes_count_from_gate_mass() -> None:
    selected = torch.arange(8).reshape(1, 8)
    weights = torch.tensor([[0.90, *([0.10 / 7.0] * 7)]])
    owned = torch.tensor([True, False, False, False, False, False, False, False])

    geometry = owner_routing_geometry(selected, weights, owned)
    summary = summarize_owner_routing_geometry(geometry, logical_composers=8)

    assert summary["owner_selected_count_mean"] == pytest.approx(1.0)
    assert summary["owner_selected_count_share_mean"] == pytest.approx(0.125)
    assert summary["owner_gate_mass_mean"] == pytest.approx(0.90)
    assert summary["owner_gate_mass_below_0p75_target"] == pytest.approx(0.0)


def _selected_weights(logits: torch.Tensor) -> torch.Tensor:
    affinity = torch.sigmoid(logits)
    return affinity / affinity.sum(dim=-1, keepdim=True)


def test_router_credit_rho_one_over_g_matches_mixed_objective() -> None:
    torch.manual_seed(1)
    g = 4
    logits = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    weights = _selected_weights(logits)
    published = torch.randn(3, 4, 5, dtype=torch.float64)
    residual = torch.randn_like(published)
    owner = torch.tensor(
        [[True, False, False, False], [False, True, False, False], [False, False, True, False]]
    )
    upstream = torch.randn(3, 5, dtype=torch.float64)

    value = (weights.detach().unsqueeze(-1) * published).sum(dim=1)
    value = value + published_surrogate_router_credit(
        weights,
        published,
        residual,
        owner,
        rho_s=1.0 / g,
        inverse_owner_scale=float(g),
    )
    (value * upstream).sum().backward()
    actual = logits.grad.detach().clone()

    logits_ref = logits.detach().clone().requires_grad_(True)
    mixed = published + residual * owner.unsqueeze(-1)
    reference = (_selected_weights(logits_ref).unsqueeze(-1) * mixed).sum(dim=1)
    (reference * upstream).sum().backward()
    torch.testing.assert_close(actual, logits_ref.grad, rtol=1e-10, atol=1e-10)


def test_router_credit_c1_rho_one_matches_exact_router_gradient() -> None:
    torch.manual_seed(2)
    logits = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    weights = _selected_weights(logits)
    published = torch.randn(2, 3, 4, dtype=torch.float64)
    exact = torch.randn_like(published)
    owner = torch.ones(2, 3, dtype=torch.bool)
    upstream = torch.randn(2, 4, dtype=torch.float64)
    output = (weights.detach().unsqueeze(-1) * exact).sum(1)
    output = output + published_surrogate_router_credit(
        weights,
        published,
        exact - published,
        owner,
        rho_s=1.0,
        inverse_owner_scale=1.0,
    )
    (output * upstream).sum().backward()

    reference_logits = logits.detach().clone().requires_grad_(True)
    reference = (_selected_weights(reference_logits).unsqueeze(-1) * exact).sum(1)
    (reference * upstream).sum().backward()
    torch.testing.assert_close(logits.grad, reference_logits.grad, rtol=1e-10, atol=1e-10)


def test_sparse_owner_correction_matches_dense_router_credit() -> None:
    torch.manual_seed(11)
    g = 4
    rho = 0.7
    logits = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    weights = _selected_weights(logits)
    published = torch.randn(3, 4, 5, dtype=torch.float64)
    residual = torch.randn_like(published)
    owner = torch.tensor(
        [[True, False, False, False], [False, True, False, False], [False, False, True, False]]
    )
    owner_positions = owner.reshape(-1).nonzero(as_tuple=True)[0]
    upstream = torch.randn(3, 5, dtype=torch.float64)
    mixed = published + residual * owner.unsqueeze(-1)
    output = (weights.unsqueeze(-1) * mixed).sum(dim=1)
    output = output + owner_residual_router_correction(
        weights,
        residual.reshape(-1, 5).index_select(0, owner_positions),
        owner_positions,
        rho_s=rho,
        inverse_owner_scale=float(g),
    )
    (output * upstream).sum().backward()

    reference_logits = logits.detach().clone().requires_grad_(True)
    target_utility = published + rho * g * residual * owner.unsqueeze(-1)
    reference = (_selected_weights(reference_logits).unsqueeze(-1) * target_utility).sum(1)
    (reference * upstream).sum().backward()
    torch.testing.assert_close(logits.grad, reference_logits.grad, rtol=1e-10, atol=1e-10)


def test_selected_sigmoid_jacobian_matches_autograd() -> None:
    torch.manual_seed(3)
    logits = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    utility = torch.randn_like(logits)
    (_selected_weights(logits) * utility).sum().backward()
    explicit = selected_sigmoid_jacobian_transpose(logits.detach(), utility)
    torch.testing.assert_close(explicit, logits.grad, rtol=1e-10, atol=1e-10)


def test_single_slot_selected_sigmoid_jacobian_norm_matches_dense_form() -> None:
    torch.manual_seed(301)
    logits = torch.randn(3, 5, 11, dtype=torch.float64)
    slots = torch.randint(0, 11, (3, 5))
    utility = torch.randn(3, 5, dtype=torch.float64)
    utility_vector = torch.zeros_like(logits)
    utility_vector.scatter_(-1, slots.unsqueeze(-1), utility.unsqueeze(-1))
    dense = selected_sigmoid_jacobian_transpose(
        logits,
        utility_vector,
        scaling_factor=1.7,
    ).square().sum(dim=-1)
    compact = selected_sigmoid_single_slot_jacobian_norm_sq(
        logits,
        slots,
        utility,
        scaling_factor=1.7,
    )
    torch.testing.assert_close(compact, dense, rtol=1e-10, atol=1e-10)


def test_factorized_prelatent_router_wires_through_latent_moe() -> None:
    layer = MoELayer(
        d_model=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        n_shared_experts=0,
        latent_dim=4,
        router_type="factorized_linear",
        router_input_source="prelatent",
        router_routing_dim=3,
    )
    assert layer.router.query_proj.in_features == 8
    assert layer.router.query_proj.out_features == 3
    output = layer(torch.randn(2, 5, 8))
    assert output.shape == (2, 5, 8)


@pytest.mark.parametrize(
    ("mode", "expected_real", "expected_surrogate"),
    [
        ("detached", [1.0, 0.0], [0.0, 0.0]),
        ("scaled_owned", [4.0, 0.0], [0.0, 0.0]),
        ("mixed_vjp", [1.0, 0.0], [0.0, 1.0]),
        ("full_control_variate", [1.0, 0.0], [0.0, 1.0]),
    ],
)
def test_input_vjp_coefficients_at_rho_one_over_g(
    mode: str,
    expected_real: list[float],
    expected_surrogate: list[float],
) -> None:
    owner = torch.tensor([True, False])
    real, surrogate = input_vjp_coefficients(
        owner,
        mode=mode,
        rho_x=0.25,
        inverse_owner_scale=4.0,
    )
    torch.testing.assert_close(real, torch.tensor(expected_real))
    torch.testing.assert_close(surrogate, torch.tensor(expected_surrogate))


def test_scaled_owned_vjp_is_independent_of_control_variate_rho() -> None:
    owner = torch.tensor([True, False])
    real, surrogate = input_vjp_coefficients(
        owner,
        mode="scaled_owned",
        rho_x=0.0,
        inverse_owner_scale=8.0,
    )
    torch.testing.assert_close(real, torch.tensor([8.0, 0.0]))
    torch.testing.assert_close(surrogate, torch.zeros(2))


def test_shrinkage_owned_vjp_uses_audit_scale() -> None:
    owner = torch.tensor([True, False])
    real, surrogate = input_vjp_coefficients(
        owner,
        mode="shrinkage_owned",
        rho_x=0.0,
        inverse_owner_scale=8.0,
        owned_scale=2.75,
    )
    torch.testing.assert_close(real, torch.tensor([2.75, 0.0]))
    torch.testing.assert_close(surrogate, torch.zeros(2))


@pytest.mark.parametrize(
    ("mode", "rho_x", "owned_scale", "expected"),
    (
        ("detached", 0.0, 1.0, 1.0),
        ("mixed_vjp", 0.0, 1.0, 1.0),
        ("scaled_owned", 0.0, 1.0, 8.0),
        ("shrinkage_owned", 0.0, 2.5, 2.5),
        ("full_control_variate", 0.25, 1.0, 2.0),
    ),
)
def test_owned_input_vjp_scale_matches_assignment_coefficients(
    mode: str,
    rho_x: float,
    owned_scale: float,
    expected: float,
) -> None:
    scale = owned_input_vjp_scale(
        mode=mode,
        rho_x=rho_x,
        inverse_owner_scale=8.0,
        owned_scale=owned_scale,
    )
    assert scale == pytest.approx(expected)


def test_publication_candidate_uses_heldout_lcb_and_initial_force() -> None:
    published = torch.ones(256)
    better = torch.full((256,), 0.5)
    decision = evaluate_publication_candidate(
        published,
        better,
        bytes_estimate=1024,
        min_effective_samples=16,
    )
    assert decision.accepted
    assert decision.lower_confidence_bound > 0.0

    forced = evaluate_publication_candidate(
        torch.ones(1),
        torch.ones(1),
        bytes_estimate=1024,
        min_effective_samples=16,
        force_initial=True,
    )
    assert forced.accepted
    assert forced.reason == "forced_initial_publication"


def test_max_age_service_does_not_publish_a_harmful_candidate() -> None:
    decision = evaluate_publication_candidate(
        torch.full((256,), 0.5),
        torch.ones(256),
        bytes_estimate=1024,
        min_effective_samples=16,
        max_age_service=True,
    )
    assert not decision.accepted
    assert not decision.forced
    assert decision.reason == "max_age_candidate_regression"


def test_max_age_service_bypasses_wave_fdr_only_after_heldout_acceptance() -> None:
    decision = evaluate_publication_candidate(
        torch.ones(256),
        torch.zeros(256),
        bytes_estimate=1024,
        min_effective_samples=16,
        max_age_service=True,
    )
    assert decision.accepted
    assert decision.forced
    assert decision.max_age_service


def test_max_age_service_accepts_nonregression_without_significance() -> None:
    decision = evaluate_publication_candidate(
        torch.ones(32),
        torch.ones(32),
        bytes_estimate=1024,
        min_effective_samples=16,
        block_size=32,
        max_age_service=True,
    )
    assert decision.accepted
    assert decision.forced
    assert decision.reason == "accepted_max_age_nonregression"
    assert decision.lower_confidence_bound == 0.0
    assert decision.benefit_per_byte == 0.0


def test_max_age_service_accepts_bounded_absolute_health_regression() -> None:
    decision = evaluate_publication_candidate(
        torch.full((32,), 0.001),
        torch.full((32,), 0.002),
        bytes_estimate=1024,
        min_effective_samples=16,
        block_size=32,
        max_age_service=True,
        max_age_error_ceiling=0.005,
    )
    assert decision.accepted
    assert decision.forced
    assert decision.reason == "accepted_max_age_health_ceiling"


def test_max_age_service_rejects_regression_above_health_ceiling() -> None:
    decision = evaluate_publication_candidate(
        torch.full((32,), 0.001),
        torch.full((32,), 0.006),
        bytes_estimate=1024,
        min_effective_samples=16,
        max_age_service=True,
        max_age_error_ceiling=0.005,
    )
    assert not decision.accepted
    assert decision.reason == "max_age_candidate_regression"


def test_max_age_service_accepts_tiny_relative_regression_above_global_ceiling() -> None:
    decision = evaluate_publication_candidate(
        torch.full((256,), 0.005294),
        torch.full((256,), 0.005300),
        bytes_estimate=1024,
        min_effective_samples=16,
        max_age_service=True,
        max_age_error_ceiling=0.005,
        max_age_relative_regression=0.01,
    )
    assert decision.accepted
    assert decision.forced
    assert decision.reason == "accepted_max_age_relative_health"


def test_max_age_relative_guard_still_rejects_material_regression() -> None:
    decision = evaluate_publication_candidate(
        torch.full((256,), 0.005),
        torch.full((256,), 0.006),
        bytes_estimate=1024,
        min_effective_samples=16,
        max_age_service=True,
        max_age_error_ceiling=0.005,
        max_age_relative_regression=0.01,
    )
    assert not decision.accepted
    assert decision.reason == "max_age_candidate_regression"


def test_max_age_service_requires_enough_finite_samples() -> None:
    decision = evaluate_publication_candidate(
        torch.ones(8),
        torch.ones(8),
        bytes_estimate=1024,
        min_effective_samples=16,
        max_age_service=True,
    )
    assert not decision.accepted
    assert not decision.forced
    assert decision.reason == "max_age_insufficient_finite_samples"


def test_max_age_service_can_use_a_separate_finite_sample_floor() -> None:
    decision = evaluate_publication_candidate(
        torch.ones(16),
        torch.full((16,), 0.5),
        bytes_estimate=1024,
        min_effective_samples=32,
        max_age_service=True,
        max_age_min_finite_samples=16,
    )
    assert decision.accepted
    assert decision.reason == "accepted_max_age_nonregression"


def test_svd_payload_byte_estimate_matches_wire_layout() -> None:
    shapes = {
        "moe0.expert1.down_proj.weight": (96, 32),
        "moe0.expert1.up_proj.weight": (32, 96),
        "moe0.expert1.gain": (96,),
    }
    expected = 8
    for name, shape in shapes.items():
        expected += 4 + len(name.encode()) + 1
        if len(shape) == 2:
            rows, columns = shape
            expected += 12 + rows * 8 * 2 + 8 * 4 + 8 * columns * 2
        else:
            expected += 4 + 4 * len(shape) + 4 + shape[0] * 2
    assert estimate_svd_delta_payload_bytes(shapes, svd_rank=8) == expected


def test_publication_candidate_accounts_for_correlated_blocks() -> None:
    # Four contiguous blocks contain only two effective regimes. Treating all
    # 64 tokens as IID would materially overstate the evidence.
    improvement = torch.cat(
        (
            torch.full((16,), 0.8),
            torch.full((16,), 0.8),
            torch.full((16,), 0.1),
            torch.full((16,), 0.1),
        )
    )
    decision = evaluate_publication_candidate(
        torch.ones_like(improvement),
        torch.ones_like(improvement) - improvement,
        bytes_estimate=1024,
        min_effective_samples=1,
        block_size=16,
    )
    assert decision.effective_samples < 4.0


def test_benjamini_hochberg_controls_one_wave() -> None:
    accepted = benjamini_hochberg_mask(torch.tensor([0.001, 0.01, 0.2, 0.8]), 0.05)
    assert accepted.tolist() == [True, True, False, False]


def test_sequential_fdr_budget_is_summable() -> None:
    budgets = [sequential_fdr_budget(0.05, wave) for wave in range(10000)]
    assert 0.049 < sum(budgets) < 0.05
    assert budgets[1] < budgets[0]


def test_publication_requires_absolute_raw_health() -> None:
    decision = evaluate_publication_candidate(
        torch.full((512,), 1e-5),
        torch.zeros(512),
        bytes_estimate=1024,
        min_effective_samples=1,
        min_raw_health=1e-3,
    )
    assert not decision.accepted
    assert decision.reason == "raw_health_below_threshold"
    assert decision.published_mean_error == pytest.approx(1e-5)


def test_surrogate_health_uses_full_selected_router_jacobian() -> None:
    real = torch.tensor([[1.0, -0.5], [0.5, 1.0]])
    exact = real.clone()
    biased = real + torch.tensor([[0.2, 0.0], [0.0, -0.3]])
    route_weight = torch.tensor([0.6, 0.4])
    downstream = torch.tensor([[1.0, 0.5], [-0.25, 1.0]])
    logits = torch.tensor([[1.0, 0.0, -1.0], [0.5, -0.5, 0.25]])
    slots = torch.tensor([0, 2])
    exact_error = surrogate_health_error(
        real,
        exact,
        route_weight,
        downstream,
        selected_logits=logits,
        selected_slot=slots,
    )
    biased_error = surrogate_health_error(
        real,
        biased,
        route_weight,
        downstream,
        selected_logits=logits,
        selected_slot=slots,
    )
    torch.testing.assert_close(exact_error, torch.zeros_like(exact_error))
    assert torch.all(biased_error > exact_error)

    components = surrogate_health_components(
        real,
        biased,
        route_weight,
        downstream,
        selected_logits=logits,
        selected_slot=slots,
    )
    assert set(components) == {
        "forward",
        "router_utility",
        "coherent_bias",
        "tail_multiplier",
        "total",
    }
    torch.testing.assert_close(components["total"], biased_error)

    scaled = surrogate_health_components(
        real,
        biased,
        route_weight,
        downstream,
        selected_logits=logits,
        selected_slot=slots,
        router_scaling_factor=2.0,
    )
    torch.testing.assert_close(
        scaled["router_utility"],
        components["router_utility"] * 4.0,
    )


def test_batched_surrogate_health_matches_independent_valid_slices() -> None:
    torch.manual_seed(17)
    real = torch.randn(3, 7, 5)
    surrogate = real + 0.1 * torch.randn_like(real)
    route_weight = torch.rand(3, 7)
    downstream = torch.randn_like(real)
    logits = torch.randn(3, 7, 4)
    slots = torch.randint(0, 4, (3, 7))
    counts = torch.tensor([7, 5, 3])
    valid = torch.arange(7).unsqueeze(0) < counts.unsqueeze(1)

    batched = batched_surrogate_health_components(
        real,
        surrogate,
        route_weight,
        downstream,
        selected_logits=logits,
        selected_slot=slots,
        valid_mask=valid,
    )
    for row, count in enumerate(counts.tolist()):
        expected = surrogate_health_components(
            real[row, :count],
            surrogate[row, :count],
            route_weight[row, :count],
            downstream[row, :count],
            selected_logits=logits[row, :count],
            selected_slot=slots[row, :count],
        )
        for component, expected_value in expected.items():
            torch.testing.assert_close(
                batched[component][row, :count],
                expected_value,
            )
            torch.testing.assert_close(
                batched[component][row, count:],
                torch.zeros_like(batched[component][row, count:]),
            )


def test_batched_affine_calibration_recovers_weighted_channel_map() -> None:
    torch.manual_seed(2401)
    prediction = torch.randn(3, 64, 5)
    expected_gain = torch.tensor(
        [
            [0.5, 1.5, -0.75, 2.0, 0.25],
            [1.0, 0.8, 1.2, -0.5, 2.5],
            [0.2, -1.0, 0.7, 1.8, 1.1],
        ]
    )
    expected_offset = torch.randn(3, 5)
    target = (
        prediction * expected_gain.unsqueeze(1)
        + expected_offset.unsqueeze(1)
    )
    weights = torch.rand(3, 64).square()

    gain, offset = fit_batched_affine_calibration(
        prediction,
        target,
        weights=weights,
        ridge_ratio=0.0,
    )

    torch.testing.assert_close(gain, expected_gain, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(offset, expected_offset, rtol=1e-5, atol=1e-5)


def test_batched_affine_calibration_does_not_fit_masked_holdout() -> None:
    torch.manual_seed(2402)
    prediction = torch.randn(2, 32, 4)
    expected_gain = torch.full((2, 4), 1.25)
    expected_offset = torch.full((2, 4), -0.5)
    target = (
        prediction * expected_gain.unsqueeze(1)
        + expected_offset.unsqueeze(1)
    )
    target[:, 16:].add_(100.0)
    valid = torch.arange(32).unsqueeze(0).expand(2, -1) < 16

    gain, offset = fit_batched_affine_calibration(
        prediction,
        target,
        valid_mask=valid,
        ridge_ratio=0.0,
    )

    torch.testing.assert_close(gain, expected_gain, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(offset, expected_offset, rtol=1e-5, atol=1e-5)


def test_transport_install_updates_backing_rows() -> None:
    destination = torch.zeros(4, 3)
    source = torch.tensor([[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]])
    install_indexed_rows_(destination, [1, 3], source)
    torch.testing.assert_close(destination[1], source[0])
    torch.testing.assert_close(destination[3], source[1])
    torch.testing.assert_close(destination[0], torch.zeros(3))


def test_credit_manifest_covers_versions_and_estimator_semantics() -> None:
    versions = [torch.tensor([0, 1, 2]), torch.tensor([3, 4])]
    baseline = credit_manifest_id(
        versions,
        rho_s=[0.125, 0.125],
        rho_x=[0.0, 1.0],
        inverse_owner_scale=[8.0, 8.0],
        router_version=7,
        latent_version=3,
    )
    changed_versions = credit_manifest_id(
        [torch.tensor([0, 1, 3]), versions[1]],
        rho_s=[0.125, 0.125],
        rho_x=[0.0, 1.0],
        inverse_owner_scale=[8.0, 8.0],
        router_version=7,
        latent_version=3,
    )
    changed_rho = credit_manifest_id(
        versions,
        rho_s=[0.25, 0.125],
        rho_x=[0.0, 1.0],
        inverse_owner_scale=[8.0, 8.0],
        router_version=7,
        latent_version=3,
    )
    assert baseline != changed_versions
    assert baseline != changed_rho
    assert len(baseline) == 64


def test_semantic_step_context_is_canonical_and_recovery_scoped() -> None:
    tx_id = semantic_transaction_id(
        run_id="run",
        session_id="session-a",
        composer_id=3,
        step=19,
    )
    context = SemanticStepContext(
        tx_id=tx_id,
        manifest_epoch=7,
        manifest_digest="manifest",
        credit_manifest_digest="credit",
        router_version=5,
        latent_version=2,
        ownership_epoch=1,
        token_count=4096,
        router_contribution_digest="router",
        expert_event_digest="expert",
    )
    assert context.digest == context.digest
    assert semantic_transaction_id(
        run_id="run",
        composer_id=3,
        step=19,
        recovery_generation=1,
    ) != tx_id
    assert semantic_transaction_id(
        run_id="run",
        session_id="a-restarted-syncer-session",
        composer_id=3,
        step=19,
    ) == tx_id
    changed = SemanticStepContext(
        **{**context.__dict__, "token_count": 8192}
    )
    assert changed.digest != context.digest


def test_event_publication_only_advances_accepted_versions() -> None:
    torch.manual_seed(0)
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0},
    )
    layer.install_surrogates(
        owned_experts={0},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        surrogate_affine=True,
        surrogate_event_trigger=True,
        surrogate_event_min_samples=8,
        surrogate_event_fdr=0.05,
    )
    inputs = torch.randn(128, 4)
    indices = torch.zeros(128, 2, dtype=torch.long)
    indices[:, 1] = 1
    weights = torch.full((128, 2), 0.5)
    logits = torch.zeros(128, 2)
    routed_output = torch.zeros_like(inputs, requires_grad=True)
    layer.append_calibration_sample(
        inputs,
        indices,
        weights,
        logits,
        routed_output,
    )
    routed_output.sum().backward()

    assert layer.refit_batch_vectorized(
        [0], n_steps=20, defer_event_publication=True
    ) == set()
    assert int(layer._surr_version_buf[0]) == 0
    assert layer.pending_surrogate_publication_tests() == []  # first publish is forced
    assert layer.commit_pending_surrogate_publications(set()) == {0}
    assert int(layer._surr_version_buf[0]) == 1
    layer.advance_surrogate_publication_age(7)
    assert int(layer._surr_age_buf[0]) == 7
    assert int(layer._surr_age_buf[1]) == 0
    assert layer.refit_batch_vectorized([0], n_steps=0) == set()
    assert int(layer._surr_version_buf[0]) == 1
    assert int(layer._surr_age_buf[0]) == 7


def test_event_publication_uses_observed_error_for_max_age_acceptance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(11)
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0},
    )
    layer.install_surrogates(
        owned_experts={0},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        surrogate_event_trigger=True,
        surrogate_event_min_samples=1,
        surrogate_event_max_age=1,
    )
    layer._surr_version_buf[0] = 1
    layer._surr_age_buf[0] = 1
    inputs = torch.randn(64, 4)
    indices = torch.zeros(64, 2, dtype=torch.long)
    indices[:, 1] = 1
    weights = torch.full((64, 2), 0.5)
    logits = torch.zeros(64, 2)
    routed_output = torch.randn_like(inputs, requires_grad=True)
    layer.append_calibration_sample(
        inputs,
        indices,
        weights,
        logits,
        routed_output,
    )
    routed_output.square().mean().backward()

    observed: dict[str, float] = {}
    original = evaluate_publication_candidate

    def capture_candidate(
        published_error: torch.Tensor,
        candidate_error: torch.Tensor,
        **kwargs,
    ) -> PublicationDecision:
        observed["candidate"] = float(candidate_error.mean())
        return original(published_error, candidate_error, **kwargs)

    monkeypatch.setattr(
        "mesh.model.parallax_evolution.evaluate_publication_candidate",
        capture_candidate,
    )
    layer.refit_batch_vectorized(
        [0],
        n_steps=1,
        defer_event_publication=True,
    )

    health = layer._last_surrogate_health_stats[0]
    assert observed["candidate"] == pytest.approx(health["candidate_total"])
    assert health["candidate_acceptance_total"] == pytest.approx(
        health["candidate_total"]
    )
    assert health["candidate_discounted_total"] > health["candidate_total"]


def test_event_publication_retains_risk_adjustment_before_max_age(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(13)
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0},
    )
    layer.install_surrogates(
        owned_experts={0},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        surrogate_event_trigger=True,
        surrogate_event_min_samples=1,
        surrogate_event_max_age=100,
    )
    layer._surr_version_buf[0] = 1
    layer._surr_age_buf[0] = 1
    inputs = torch.randn(64, 4)
    indices = torch.zeros(64, 2, dtype=torch.long)
    indices[:, 1] = 1
    weights = torch.full((64, 2), 0.5)
    logits = torch.zeros(64, 2)
    routed_output = torch.randn_like(inputs, requires_grad=True)
    layer.append_calibration_sample(
        inputs,
        indices,
        weights,
        logits,
        routed_output,
    )
    routed_output.square().mean().backward()

    observed: dict[str, float] = {}
    original = evaluate_publication_candidate

    def capture_candidate(
        published_error: torch.Tensor,
        candidate_error: torch.Tensor,
        **kwargs,
    ) -> PublicationDecision:
        observed["candidate"] = float(candidate_error.mean())
        return original(published_error, candidate_error, **kwargs)

    monkeypatch.setattr(
        "mesh.model.parallax_evolution.evaluate_publication_candidate",
        capture_candidate,
    )
    layer.refit_batch_vectorized(
        [0],
        n_steps=1,
        defer_event_publication=True,
    )

    health = layer._last_surrogate_health_stats[0]
    assert observed["candidate"] == pytest.approx(
        health["candidate_discounted_total"]
    )
    assert health["candidate_acceptance_total"] == pytest.approx(
        health["candidate_discounted_total"]
    )


def test_calibration_health_records_partition_multiple_experts_once() -> None:
    layer = MoELayer(
        d_model=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0, 1, 2, 3},
    )
    layer.install_surrogates(
        owned_experts={0, 1, 2, 3},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        surrogate_event_trigger=True,
        surrogate_event_min_samples=1,
    )
    first_x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    first_indices = torch.tensor([[0, 1], [2, 3], [0, 2]])
    first_weights = torch.tensor([[0.7, 0.3], [0.4, 0.6], [0.2, 0.8]])
    first_logits = torch.randn(3, 2)
    first_output = torch.zeros_like(first_x, requires_grad=True)
    layer.append_calibration_sample(
        first_x,
        first_indices,
        first_weights,
        first_logits,
        first_output,
    )
    first_output.sum().backward()

    second_x = 100.0 + torch.arange(8, dtype=torch.float32).reshape(2, 4)
    second_indices = torch.tensor([[2, 1], [3, 0]])
    second_weights = torch.tensor([[0.6, 0.4], [0.1, 0.9]])
    second_logits = torch.randn(2, 2)
    second_output = torch.zeros_like(second_x, requires_grad=True)
    layer.append_calibration_sample(
        second_x,
        second_indices,
        second_weights,
        second_logits,
        second_output,
    )
    (2.0 * second_output).sum().backward()

    records = layer.get_calibration_health_records_for_experts(
        [0, 2],
        max_tokens_per_expert=32,
        min_tokens_per_expert=1,
        temporal_order=True,
    )

    torch.testing.assert_close(
        records[0]["x"],
        torch.stack((first_x[0], first_x[2], second_x[1])),
    )
    torch.testing.assert_close(
        records[0]["weight"],
        torch.tensor([0.7, 0.2, 0.9]),
    )
    torch.testing.assert_close(
        records[2]["x"],
        torch.stack((first_x[1], first_x[2], second_x[0])),
    )
    torch.testing.assert_close(
        records[2]["weight"],
        torch.tensor([0.4, 0.8, 0.6]),
    )
    torch.testing.assert_close(records[0]["output_grad"][:2], torch.ones(2, 4))
    torch.testing.assert_close(records[0]["output_grad"][2:], torch.full((1, 4), 2.0))


def test_event_publication_hard_byte_cap_prioritizes_benefit_per_byte() -> None:
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0, 1},
    )
    layer.install_surrogates(
        owned_experts={0, 1},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        surrogate_event_trigger=True,
        surrogate_event_byte_cap=100,
    )

    def candidate(expert_id: int, benefit: float) -> tuple:
        return (
            expert_id,
            expert_id,
            layer._surr_W_down_buf[expert_id].detach().clone(),
            layer._surr_W_up_buf[expert_id].detach().clone(),
            None,
            None,
            0,
            PublicationDecision(
                accepted=True,
                mean_improvement=benefit,
                lower_confidence_bound=benefit,
                effective_samples=32.0,
                bytes_estimate=100,
                benefit_per_byte=benefit / 100.0,
                reason="accepted",
                p_value=0.001,
                published_mean_error=1.0,
                candidate_mean_error=1.0 - benefit,
            ),
        )

    layer._surrogate_governor_counters["accepted_bytes"] = 1000.0
    layer._pending_surrogate_publications = [candidate(0, 0.1), candidate(1, 0.5)]
    assert layer.commit_pending_surrogate_publications({0, 1}) == {1}
    assert layer._last_surrogate_publication_stats[0].reason == "byte_cap"
    assert layer._last_surrogate_publication_wave_stats["accepted_bytes"] == 100.0
    assert (
        layer._last_surrogate_publication_wave_stats["governor_accepted_bytes"]
        == 1100.0
    )
    assert layer._surrogate_publication_wave_index == 1


def _post_apply_audit_layer() -> MoELayer:
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0, 1},
    )
    layer.install_surrogates(
        owned_experts={0, 1},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        surrogate_affine=True,
        surrogate_event_trigger=True,
    )
    layer._surr_W_down_buf[0].zero_()
    layer._surr_W_up_buf[0].zero_()
    layer._surr_gain_buf[0].fill_(1.0)
    layer._surr_offset_buf[0].zero_()
    return layer


def _consume_synthetic_post_apply_audit(
    layer: MoELayer,
    *,
    current_offset: float,
    target_value: float,
    admission_baseline: float,
) -> dict[str, float]:
    previous = layer.snapshot_surrogate_parameters(0)
    layer._surr_offset_buf[0].fill_(current_offset)
    inputs = torch.zeros(4, 4)
    targets = torch.full_like(inputs, target_value)
    route_weights = torch.full((4,), 0.5)
    covectors = torch.ones_like(inputs)
    logits = torch.zeros(4, 2)
    slots = torch.zeros(4, dtype=torch.long)
    current_components = surrogate_health_components(
        targets,
        layer._surrogates[0](inputs),
        route_weights,
        covectors,
        selected_logits=logits,
        selected_slot=slots,
        router_scaling_factor=float(layer.router.scaling_factor),
    )
    layer._record_accepted_publication_governor(
        0,
        baseline_error=admission_baseline,
        expected_error=max(0.0, admission_baseline - 0.01),
        payload_bytes=17,
        previous_surrogate_state=previous,
    )
    return layer._consume_surrogate_post_apply_audit(
        0,
        published_mean_error=float(current_components["total"].mean()),
        inputs=inputs,
        targets=targets,
        route_weights=route_weights,
        downstream_covectors=covectors,
        selected_logits=logits,
        selected_slots=slots,
    )


def test_post_apply_audit_uses_same_future_target_under_target_drift() -> None:
    layer = _post_apply_audit_layer()
    result = _consume_synthetic_post_apply_audit(
        layer,
        current_offset=1.0,
        target_value=2.0,
        admission_baseline=0.01,
    )

    assert result["retrospective_comparable"] == 1.0
    assert result["retrospective_improvement"] > 0.0
    assert result["retrospective_target_drift_ratio"] > 1.0
    assert result["retrospective_false_publication"] == 0.0
    assert layer._surrogate_governor_counters["audited"] == 1.0
    assert layer._surrogate_governor_counters["false_publications"] == 0.0


def test_post_apply_audit_detects_same_window_regression() -> None:
    layer = _post_apply_audit_layer()
    result = _consume_synthetic_post_apply_audit(
        layer,
        current_offset=3.0,
        target_value=1.0,
        admission_baseline=100.0,
    )

    assert result["retrospective_improvement"] < 0.0
    assert result["retrospective_false_publication"] == 1.0
    assert layer._surrogate_governor_counters["false_publications"] == 1.0
    assert layer._surrogate_governor_counters["wasted_bytes"] == 17.0


def test_direct_publication_retains_displaced_surrogate_function() -> None:
    layer = _post_apply_audit_layer()
    before = layer.snapshot_surrogate_parameters(0)
    decision = PublicationDecision(
        accepted=True,
        forced=True,
        mean_improvement=0.5,
        lower_confidence_bound=0.5,
        effective_samples=32.0,
        bytes_estimate=100,
        benefit_per_byte=0.005,
        reason="test",
        published_mean_error=1.0,
        candidate_mean_error=0.5,
    )
    layer._pending_surrogate_publications = [
        (
            0,
            0,
            layer._surr_W_down_buf[0].detach().clone().add_(0.25),
            layer._surr_W_up_buf[0].detach().clone().add_(0.5),
            layer._surr_gain_buf[0].detach().clone(),
            layer._surr_offset_buf[0].detach().clone().add_(1.0),
            0,
            decision,
        )
    ]

    assert layer.commit_pending_surrogate_publications({0}) == {0}
    reference = layer._surrogate_post_apply_reference_factors[0]
    assert all(value.device.type == "cpu" for value in reference.values())
    for name, value in before.items():
        torch.testing.assert_close(reference[name], value)


def test_periodic_transactional_candidates_are_charged_to_byte_cap() -> None:
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0, 1},
        moe_idx=0,
    )
    layer.install_surrogates(
        owned_experts={0, 1},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        transactional_publication=True,
        surrogate_event_svd_rank=1,
    )

    def candidate(expert_id: int) -> tuple:
        return (
            expert_id,
            expert_id,
            layer._surr_W_down_buf[expert_id].detach().clone(),
            layer._surr_W_up_buf[expert_id].detach().clone(),
            None,
            None,
            0,
            None,
        )

    per_expert = estimate_svd_delta_payload_bytes(
        {
            "moe0.expert0.down_proj.weight": (2, 4),
            "moe0.expert0.up_proj.weight": (4, 2),
        },
        svd_rank=1,
    )
    layer._pending_surrogate_publications = [candidate(0), candidate(1)]
    accepted = layer.commit_pending_surrogate_publications(
        stage_only=True,
        byte_cap=per_expert,
    )
    assert len(accepted) == 1
    assert layer._last_surrogate_publication_wave_stats["accepted_bytes"] <= per_expert
    assert layer._last_surrogate_publication_wave_stats["attempted_bytes"] > per_expert
    assert layer._surrogate_governor_counters["byte_cap_rejections"] == 1.0


def test_expert_parallel_path_uses_evolved_credit_and_vjp_semantics(
    monkeypatch,
) -> None:
    from mesh.model import moe as moe_module

    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0},
    )
    layer.install_surrogates(
        owned_experts={0},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        router_score_cv_rho=0.75,
        expert_input_vjp_mode="full_control_variate",
        expert_input_vjp_rho=0.25,
        inverse_owner_scale=2.0,
    )
    layer.expert_parallel_group = object()
    layer._ep_real_expert_ids = [0]
    layer._ep_local_expert_ids = [0]
    layer._ep_expert_to_rank_list = [0, -1]
    layer._ep_global_to_dense_list = [0, -1]
    layer._ep_dense_to_global_list = [0]
    layer._ep_transport = "deepep"
    monkeypatch.setattr(moe_module.dist, "get_world_size", lambda group: 1)

    observed: dict[str, float] = {}

    def exact_ep(
        expert_input,
        real_expert_ids,
        real_token_ids,
        real_weights,
        ep_group,
        *,
        input_grad_scale=1.0,
    ):
        del ep_group
        observed["input_grad_scale"] = float(input_grad_scale)
        assignment = torch.empty_like(expert_input.index_select(0, real_token_ids))
        for expert_id in real_expert_ids.unique().tolist():
            positions = (real_expert_ids == expert_id).nonzero(as_tuple=True)[0]
            assignment[positions] = layer._run_expert(
                expert_id,
                expert_input.index_select(
                    0,
                    real_token_ids.index_select(0, positions),
                ),
            )
        routed = torch.zeros_like(expert_input)
        routed.index_add_(
            0,
            real_token_ids,
            assignment * real_weights.unsqueeze(-1),
        )
        return routed, assignment

    monkeypatch.setattr(layer, "_forward_ep_nccl_real", exact_ep)
    inputs = torch.randn(2, 3, 4, requires_grad=True)
    output = layer(inputs)
    output.square().mean().backward()

    assert observed["input_grad_scale"] == pytest.approx(0.5)
    assert layer._last_evolved_surrogate_stats["router_rho_s"].item() == pytest.approx(
        0.75
    )
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


def test_staged_event_candidate_is_not_refit_before_transport() -> None:
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0},
    )
    layer.install_surrogates(
        owned_experts={0},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        surrogate_event_trigger=True,
    )
    layer._pending_surrogate_transaction_payloads[0] = {
        name: parameter.detach().clone()
        for name, parameter in layer._surrogates[0].named_parameters()
    }
    assert layer.refit_batch_vectorized([0], n_steps=1) == set()


def test_event_refit_supports_directional_vjp_objective() -> None:
    torch.manual_seed(7)
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0},
    )
    layer.install_surrogates(
        owned_experts={0},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        expert_input_vjp_mode="mixed_vjp",
        expert_input_vjp_rho=1.0,
        surrogate_event_trigger=True,
        surrogate_event_min_samples=1,
    )
    inputs = torch.randn(32, 4)
    indices = torch.zeros(32, 2, dtype=torch.long)
    indices[:, 1] = 1
    weights = torch.full((32, 2), 0.5)
    logits = torch.zeros(32, 2)
    routed_output = torch.randn_like(inputs, requires_grad=True)
    layer.append_calibration_sample(inputs, indices, weights, logits, routed_output)
    routed_output.square().mean().backward()

    assert layer.refit_batch_vectorized(
        [0],
        n_steps=1,
        defer_event_publication=True,
    ) == set()
    assert layer._pending_surrogate_publications
    assert 0 in layer._last_surrogate_health_stats
    assert "candidate_vjp" in layer._last_surrogate_health_stats[0]


def test_relu2_factor_alignment_preserves_candidate_function() -> None:
    torch.manual_seed(4)
    x = torch.randn(11, 5)
    down = torch.randn(5, 3)
    up = torch.randn(3, 5)
    perm = torch.tensor([2, 0, 1])
    scale = torch.tensor([2.0, 0.5, 3.0])
    candidate_down = down[:, perm] * scale
    candidate_up = up[perm] / scale.square().unsqueeze(1)
    aligned_down, aligned_up = align_relu2_factors(candidate_down, candidate_up, down)
    expected = torch.relu(x @ candidate_down).square() @ candidate_up
    actual = torch.relu(x @ aligned_down).square() @ aligned_up
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_relu2_factor_alignment_uses_global_not_greedy_assignment() -> None:
    reference_down = torch.eye(2)
    candidate_down = torch.tensor(
        [
            [0.8, 0.7],
            [0.6, -(0.51**0.5)],
        ]
    )
    candidate_up = torch.eye(2)

    aligned_down, _ = align_relu2_factors(
        candidate_down,
        candidate_up,
        reference_down,
    )

    # Greedy takes candidate 0 for reference 0 and leaves a strongly negative
    # match for reference 1. The global assignment chooses [1, 0].
    torch.testing.assert_close(aligned_down[:, 0], candidate_down[:, 1])
    torch.testing.assert_close(aligned_down[:, 1], candidate_down[:, 0])


def test_manifest_rejects_stale_or_estimator_mismatch() -> None:
    checksum = tensor_checksum(torch.arange(4))
    current = SurrogateManifest(2, 3, checksum, 0.125, 0.125, 8.0)
    valid = SurrogateManifest(2, 4, checksum, 0.125, 0.125, 8.0)
    validate_manifest_transition(
        current,
        valid,
        expected_rho_s=0.125,
        expected_rho_x=0.125,
        expected_inverse_owner_scale=8.0,
    )
    with pytest.raises(ValueError, match="version"):
        validate_manifest_transition(
            current,
            SurrogateManifest(2, 5, checksum, 0.125, 0.125, 8.0),
            expected_rho_s=0.125,
            expected_rho_x=0.125,
            expected_inverse_owner_scale=8.0,
        )


def _tiny_evolved_layer(mode: str, rho_x: float) -> MoELayer:
    torch.manual_seed(8)
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        n_shared_experts=0,
        owned_experts={0},
    )
    layer.install_surrogates(
        owned_experts={0},
        owned_shared=None,
        surrogate_rank=2,
        shared_surrogate_rank=2,
        surrogate_affine=True,
        router_score_cv_rho=0.5,
        expert_input_vjp_mode=mode,
        expert_input_vjp_rho=rho_x,
        inverse_owner_scale=2.0,
    )
    return layer


def _surrogate(layer: MoELayer, expert_id: int, x: torch.Tensor) -> torch.Tensor:
    output = torch.relu(x @ layer._surr_W_down_buf[expert_id]).square()
    output = output @ layer._surr_W_up_buf[expert_id]
    return output * layer._surr_gain_buf[expert_id] + layer._surr_offset_buf[expert_id]


def test_transactional_surrogates_have_composer_independent_initial_state() -> None:
    layers = []
    for seed, owned in ((17, {0}), (91, {1})):
        torch.manual_seed(seed)
        layer = MoELayer(
            d_model=4,
            n_routed_experts=2,
            num_experts_per_tok=2,
            moe_intermediate_size=3,
            n_shared_experts=0,
            owned_experts=owned,
        )
        torch.manual_seed(seed + 1000)
        layer.install_surrogates(
            owned_experts=owned,
            owned_shared=None,
            surrogate_rank=2,
            shared_surrogate_rank=2,
            expert_input_vjp_mode="mixed_vjp",
            inverse_owner_scale=2.0,
        )
        layers.append(layer)

    torch.testing.assert_close(
        layers[0]._surr_W_down_buf,
        layers[1]._surr_W_down_buf,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        layers[0]._surr_W_up_buf,
        layers[1]._surr_W_up_buf,
        rtol=0,
        atol=0,
    )


def test_evolved_moe_mixed_vjp_matches_explicit_mixed_input_gradient() -> None:
    layer = _tiny_evolved_layer("mixed_vjp", rho_x=0.0)
    x = torch.randn(5, 4, requires_grad=True)
    indices = torch.tensor([[0, 1]]).expand(5, -1)
    weights = torch.full((5, 2), 0.5, requires_grad=True)
    upstream = torch.randn(5, 4)
    output = layer._forward_with_evolved_surrogates(x, indices, weights)
    (output * upstream).sum().backward()
    assert not layer._surr_W_down_buf.requires_grad
    assert not layer._surr_W_up_buf.requires_grad
    assert layer._surr_W_down_buf.grad is None
    assert layer._surr_W_up_buf.grad is None
    actual_x_grad = x.grad.detach().clone()
    actual_weight_grad = weights.grad.detach().clone()

    x_ref = x.detach().clone().requires_grad_(True)
    weights_ref = weights.detach().clone().requires_grad_(True)
    real = layer.experts[0](x_ref)
    remote = _surrogate(layer, 1, x_ref)
    mixed = weights_ref[:, :1] * real + weights_ref[:, 1:] * remote
    (mixed * upstream).sum().backward()
    torch.testing.assert_close(actual_x_grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual_weight_grad, weights_ref.grad, rtol=1e-5, atol=1e-5)


def test_rho_identity_path_skips_owned_surrogate_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = _tiny_evolved_layer("detached", rho_x=0.0)

    def unexpected(*args, **kwargs):
        raise AssertionError("owned surrogate dispatch is unnecessary at rho_s=1/G")

    monkeypatch.setattr(layer, "_surrogate_assignment_outputs", unexpected)
    monkeypatch.setenv("MESH_EVOLVED_OWNER_AUDIT_ASSIGNMENTS", "0")
    x = torch.randn(5, 4, requires_grad=True)
    indices = torch.tensor([[0, 1]]).expand(5, -1)
    weights = torch.full((5, 2), 0.5, requires_grad=True)
    output = layer._forward_with_evolved_surrogates(x, indices, weights)
    output.square().mean().backward()

    assert layer._last_evolved_surrogate_stats["owner_audit_assignments"].item() == 0
    assert weights.grad is not None and torch.isfinite(weights.grad).all()


@pytest.mark.parametrize(
    "mode",
    [
        "detached",
        "scaled_owned",
        "shrinkage_owned",
        "mixed_vjp",
        "full_control_variate",
    ],
)
def test_evolved_moe_preserves_activation_dtype_with_fp32_router_weights(
    mode: str,
) -> None:
    layer = _tiny_evolved_layer(mode, rho_x=0.5).to(torch.bfloat16)
    x = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([[0, 1]]).expand(5, -1)
    weights = torch.full((5, 2), 0.5, dtype=torch.float32, requires_grad=True)

    output = layer._forward_with_evolved_surrogates(x, indices, weights)
    assert output.dtype == x.dtype
    output.float().square().mean().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert weights.grad is not None and torch.isfinite(weights.grad).all()


def test_evolved_moe_detached_mode_blocks_remote_input_vjp() -> None:
    layer = _tiny_evolved_layer("detached", rho_x=0.0)
    x = torch.randn(5, 4, requires_grad=True)
    indices = torch.tensor([[0, 1]]).expand(5, -1)
    weights = torch.full((5, 2), 0.5, requires_grad=True)
    upstream = torch.randn(5, 4)
    output = layer._forward_with_evolved_surrogates(x, indices, weights)
    (output * upstream).sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    real_only = 0.5 * layer.experts[0](x_ref)
    (real_only * upstream).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-5)


def test_evolved_moe_scaled_owned_matches_ht_input_gradient() -> None:
    layer = _tiny_evolved_layer("scaled_owned", rho_x=0.0)
    x = torch.randn(5, 4, requires_grad=True)
    indices = torch.tensor([[0, 1]]).expand(5, -1)
    weights = torch.full((5, 2), 0.5, requires_grad=True)
    upstream = torch.randn(5, 4)
    output = layer._forward_with_evolved_surrogates(x, indices, weights)
    (output * upstream).sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    ht_real_only = layer.experts[0](x_ref)
    (ht_real_only * upstream).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-5)


def test_evolved_moe_full_cv_rho_one_over_g_matches_mixed_vjp() -> None:
    mixed = _tiny_evolved_layer("mixed_vjp", rho_x=0.0)
    full = _tiny_evolved_layer("full_control_variate", rho_x=0.5)
    full.load_state_dict(mixed.state_dict(), strict=False)
    x_mixed = torch.randn(5, 4, requires_grad=True)
    x_full = x_mixed.detach().clone().requires_grad_(True)
    indices = torch.tensor([[0, 1]]).expand(5, -1)
    weights_mixed = torch.full((5, 2), 0.5, requires_grad=True)
    weights_full = weights_mixed.detach().clone().requires_grad_(True)
    upstream = torch.randn(5, 4)
    (mixed._forward_with_evolved_surrogates(x_mixed, indices, weights_mixed) * upstream).sum().backward()
    (full._forward_with_evolved_surrogates(x_full, indices, weights_full) * upstream).sum().backward()
    torch.testing.assert_close(x_full.grad, x_mixed.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(weights_full.grad, weights_mixed.grad, rtol=1e-5, atol=1e-5)
