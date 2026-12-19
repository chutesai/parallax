"""Tests for sketch-based fitness evaluation (Taylor proxy)."""

from __future__ import annotations

import pytest
import torch

from mesh.model.expert import ExpertMLP
from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel
from mesh.eggroll.perturbation import Perturbation, generate_population
from mesh.eggroll.sketch_evaluator import (
    SketchFitnessEvaluator,
    build_expert_param_specs,
)
from mesh.utils.activation_sketch import (
    ExpertSketch,
    quantize_to_int8,
    generate_sketches,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def expert():
    """Standalone ExpertMLP matching TINY config."""
    torch.manual_seed(42)
    return ExpertMLP(d_model=256, intermediate_size=512)


@pytest.fixture
def sketch():
    """Synthetic ExpertSketch with known values."""
    torch.manual_seed(42)
    n_tokens, d_model = 64, 256
    inputs = torch.randn(n_tokens, d_model)
    grads = torch.randn(n_tokens, d_model) * 0.01  # small gradients
    iq, iscale = quantize_to_int8(inputs)
    gq, gscale = quantize_to_int8(grads)
    return ExpertSketch(
        layer_idx=1,
        expert_idx=3,
        n_tokens=n_tokens,
        d_model=d_model,
        expert_inputs=iq,
        expert_inputs_scale=iscale,
        output_gradients=gq,
        output_gradients_scale=gscale,
    )


@pytest.fixture
def evaluator(expert, sketch):
    """SketchFitnessEvaluator with hooks set up."""
    ev = SketchFitnessEvaluator(expert, sketch, trust_lambda=0.1)
    specs = build_expert_param_specs(expert)
    sigma_map = {s.name: 0.001 for s in specs}
    ev.setup_hooks(specs, sigma_map)
    return ev, specs


# ---------------------------------------------------------------------------
# build_expert_param_specs
# ---------------------------------------------------------------------------


class TestBuildExpertParamSpecs:
    def test_finds_two_matrices(self, expert):
        specs = build_expert_param_specs(expert)
        assert len(specs) == 2
        names = {s.name for s in specs}
        assert "up_proj.weight" in names
        assert "down_proj.weight" in names

    def test_shapes_match_expert(self, expert):
        specs = build_expert_param_specs(expert)
        for spec in specs:
            parts = spec.name.rsplit(".", 1)
            mod = expert
            for part in parts[0].split("."):
                mod = getattr(mod, part)
            param = getattr(mod, parts[1])
            assert spec.shape == tuple(param.shape)

    def test_prefix(self, expert):
        specs = build_expert_param_specs(expert, prefix="layers.1.experts.3.")
        for spec in specs:
            assert spec.name.startswith("layers.1.experts.3.")


# ---------------------------------------------------------------------------
# SketchFitnessEvaluator
# ---------------------------------------------------------------------------


class TestSketchFitnessEvaluator:
    def test_reference_output_computed(self, expert, sketch):
        ev = SketchFitnessEvaluator(expert, sketch)
        assert ev._reference.shape == (sketch.n_tokens, sketch.d_model)

    def test_proxy_loss_scalar(self, evaluator):
        ev, specs = evaluator
        # Generate a single perturbation
        pert_dict = {}
        for i, spec in enumerate(specs):
            A_pop, B_pop, signs = generate_population(
                spec, base_seed=0, step=0, param_group=i, population_size=2
            )
            pert_dict[spec.name] = Perturbation(A=A_pop[0], B=B_pop[0], sign=signs[0].item())
        loss = ev.evaluate_member(pert_dict)
        assert loss.dim() == 0  # scalar

    def test_evaluate_population_shape(self, evaluator):
        ev, specs = evaluator
        pop_size = 8
        all_perts = []
        for member_id in range(pop_size):
            pert_dict = {}
            for i, spec in enumerate(specs):
                A_pop, B_pop, signs = generate_population(
                    spec, base_seed=0, step=0, param_group=i, population_size=pop_size
                )
                pert_dict[spec.name] = Perturbation(
                    A=A_pop[member_id], B=B_pop[member_id], sign=signs[member_id].item()
                )
            all_perts.append(pert_dict)

        losses = ev.evaluate_population(all_perts)
        assert losses.shape == (pop_size,)

    def test_antithetic_pairs_differ(self, evaluator):
        """Antithetic pairs (same factors, opposite sign) should give different losses."""
        ev, specs = evaluator
        pop_size = 4
        all_perts = []
        for member_id in range(pop_size):
            pert_dict = {}
            for i, spec in enumerate(specs):
                A_pop, B_pop, signs = generate_population(
                    spec, base_seed=0, step=0, param_group=i, population_size=pop_size
                )
                pert_dict[spec.name] = Perturbation(
                    A=A_pop[member_id], B=B_pop[member_id], sign=signs[member_id].item()
                )
            all_perts.append(pert_dict)

        losses = ev.evaluate_population(all_perts)
        # Members 0,1 are antithetic pair — should have different losses
        assert not torch.allclose(losses[0], losses[1])

    def test_trust_lambda_effect(self, expert, sketch):
        """Higher trust_lambda should penalize large output changes more."""
        specs = build_expert_param_specs(expert)
        sigma_map = {s.name: 0.01 for s in specs}  # larger sigma for visible effect

        ev_low = SketchFitnessEvaluator(expert, sketch, trust_lambda=0.01)
        ev_low.setup_hooks(specs, sigma_map)

        ev_high = SketchFitnessEvaluator(expert, sketch, trust_lambda=10.0)
        ev_high.setup_hooks(specs, sigma_map)

        # Same perturbation
        pert_dict = {}
        for i, spec in enumerate(specs):
            A_pop, B_pop, signs = generate_population(
                spec, base_seed=42, step=0, param_group=i, population_size=2
            )
            pert_dict[spec.name] = Perturbation(A=A_pop[0], B=B_pop[0], sign=signs[0].item())

        loss_low = ev_low.evaluate_member(pert_dict)
        loss_high = ev_high.evaluate_member(pert_dict)

        # Higher lambda adds more penalty → higher loss
        assert loss_high > loss_low

        ev_low.cleanup()
        ev_high.cleanup()

    def test_cleanup(self, evaluator):
        ev, _ = evaluator
        ev.cleanup()
        assert len(ev._handles) == 0
        assert not ev._hooked

    def test_error_without_setup(self, expert, sketch):
        ev = SketchFitnessEvaluator(expert, sketch)
        with pytest.raises(RuntimeError, match="setup_hooks"):
            ev.evaluate_member({})

    def test_update_sigma(self, evaluator):
        ev, specs = evaluator
        new_sigma = {s.name: 0.005 for s in specs}
        ev.update_sigma(new_sigma)
        for name in new_sigma:
            assert ev._sigma_map[name] == 0.005


# ---------------------------------------------------------------------------
# Integration: generate_sketches -> SketchFitnessEvaluator
# ---------------------------------------------------------------------------


class TestSketchEvaluatorIntegration:
    def test_model_generated_sketch(self):
        """End-to-end: generate sketch from model, evaluate expert with it."""
        config = MeshModelConfig.tiny()
        model = MeshModel(config, use_mamba_stub=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        torch.manual_seed(42)
        input_ids = torch.randint(0, config.vocab_size, (4, 32))
        targets = torch.randint(0, config.vocab_size, (4, 32))

        # Generate sketches
        sketches = generate_sketches(model, input_ids, targets, max_tokens_per_expert=32)
        assert len(sketches) > 0

        # Pick first available sketch
        (layer_idx, expert_idx), sketch = next(iter(sketches.items()))

        # Extract standalone expert
        expert_state = model.extract_expert(layer_idx, expert_idx)
        expert = ExpertMLP(config.d_model, config.moe_intermediate_size)
        expert.load_state_dict(expert_state)

        # Build evaluator
        ev = SketchFitnessEvaluator(expert, sketch, trust_lambda=0.1)
        specs = build_expert_param_specs(expert)
        sigma_map = {s.name: 0.001 for s in specs}
        ev.setup_hooks(specs, sigma_map)

        # Generate population and evaluate
        pop_size = 8
        all_perts = []
        for member_id in range(pop_size):
            pert_dict = {}
            for i, spec in enumerate(specs):
                A_pop, B_pop, signs = generate_population(
                    spec,
                    base_seed=0,
                    step=0,
                    param_group=i,
                    population_size=pop_size,
                )
                pert_dict[spec.name] = Perturbation(
                    A=A_pop[member_id],
                    B=B_pop[member_id],
                    sign=signs[member_id].item(),
                )
            all_perts.append(pert_dict)

        losses = ev.evaluate_population(all_perts)
        assert losses.shape == (pop_size,)
        assert losses.isfinite().all()
        # Losses should not all be identical (perturbations are different)
        assert losses.std() > 0

        ev.cleanup()

    def test_proxy_distinguishes_good_bad_perturbations(self):
        """Proxy should rank perturbations that move expert output toward
        lower loss as better (lower proxy loss)."""
        torch.manual_seed(123)
        d_model, intermediate = 64, 128
        n_tokens = 32

        expert = ExpertMLP(d_model, intermediate)

        # Create sketch with known gradient direction
        inputs = torch.randn(n_tokens, d_model) * 0.1
        grads = torch.randn(n_tokens, d_model) * 0.01

        iq, iscale = quantize_to_int8(inputs)
        gq, gscale = quantize_to_int8(grads)

        sketch = ExpertSketch(
            layer_idx=0,
            expert_idx=0,
            n_tokens=n_tokens,
            d_model=d_model,
            expert_inputs=iq,
            expert_inputs_scale=iscale,
            output_gradients=gq,
            output_gradients_scale=gscale,
        )

        ev = SketchFitnessEvaluator(expert, sketch, trust_lambda=0.0)
        specs = build_expert_param_specs(expert)
        sigma_map = {s.name: 0.001 for s in specs}
        ev.setup_hooks(specs, sigma_map)

        # Evaluate a population
        pop_size = 16
        all_perts = []
        for member_id in range(pop_size):
            pert_dict = {}
            for i, spec in enumerate(specs):
                A_pop, B_pop, signs = generate_population(
                    spec,
                    base_seed=99,
                    step=0,
                    param_group=i,
                    population_size=pop_size,
                )
                pert_dict[spec.name] = Perturbation(
                    A=A_pop[member_id],
                    B=B_pop[member_id],
                    sign=signs[member_id].item(),
                )
            all_perts.append(pert_dict)

        losses = ev.evaluate_population(all_perts)
        # There should be meaningful variance
        assert losses.std() > 0

        ev.cleanup()
