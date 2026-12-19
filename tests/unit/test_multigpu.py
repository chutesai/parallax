"""Tests for mesh.eggroll.multigpu — distributed ES training.

Tests validate structural correctness: pair sharding, perturbation subset
generation, partial gradient math, and API surface. All tests run on CPU.
"""

import torch
import pytest

from mesh.eggroll.multigpu import assign_pairs, launch_distributed_es
from mesh.eggroll.perturbation import (
    ESParamSpec,
    generate_population,
    generate_population_pairs,
)
from mesh.eggroll.update import (
    compute_pseudo_gradient,
    compute_partial_pseudo_gradient,
)
from mesh.eggroll.fitness import antithetic_fitness, rank_based_shaping


class TestAssignPairs:
    """Tests for deterministic pair assignment."""

    def test_covers_all_pairs(self):
        """All pairs assigned exactly once across all ranks."""
        n_pairs = 32
        world_size = 8
        all_pairs = []
        for rank in range(world_size):
            all_pairs.extend(assign_pairs(rank, world_size, n_pairs))
        assert sorted(all_pairs) == list(range(n_pairs))

    def test_uneven_split(self):
        """Remainder pairs distributed to lower-ranked workers."""
        n_pairs = 5
        world_size = 3
        assignments = [assign_pairs(r, world_size, n_pairs) for r in range(world_size)]
        assert len(assignments[0]) == 2
        assert len(assignments[1]) == 2
        assert len(assignments[2]) == 1
        all_pairs = [p for a in assignments for p in a]
        assert sorted(all_pairs) == list(range(n_pairs))

    def test_single_gpu(self):
        """Single GPU gets all pairs."""
        n_pairs = 16
        pairs = assign_pairs(0, 1, n_pairs)
        assert pairs == list(range(n_pairs))

    def test_more_gpus_than_pairs(self):
        """Extra GPUs get empty assignments."""
        n_pairs = 3
        world_size = 8
        assignments = [assign_pairs(r, world_size, n_pairs) for r in range(world_size)]
        non_empty = [a for a in assignments if a]
        assert len(non_empty) == 3
        all_pairs = [p for a in assignments for p in a]
        assert sorted(all_pairs) == list(range(n_pairs))


class TestGeneratePopulationPairs:
    """Tests for subset perturbation generation."""

    def test_matches_full_population(self):
        """Subset generation produces identical factors to full generation."""
        spec = ESParamSpec(name="test.weight", shape=(16, 8), rank=1)
        base_seed, step, pg_idx = 42, 5, 0
        pop_size = 10

        # Full population
        A_full, B_full, signs_full = generate_population(
            spec,
            base_seed,
            step,
            pg_idx,
            pop_size,
        )

        # Subset: pairs [0, 2, 4]
        pair_ids = [0, 2, 4]
        A_sub, B_sub, signs_sub = generate_population_pairs(
            spec,
            base_seed,
            step,
            pg_idx,
            pair_ids,
        )

        # Each pair generates 2 members (pos + neg).
        assert A_sub.shape[0] == 6  # 3 pairs * 2
        assert B_sub.shape[0] == 6

        # Verify factors match.
        for local_idx, pair_id in enumerate(pair_ids):
            pos_full = pair_id * 2
            pos_local = local_idx * 2
            torch.testing.assert_close(A_sub[pos_local], A_full[pos_full])
            torch.testing.assert_close(B_sub[pos_local], B_full[pos_full])
            torch.testing.assert_close(A_sub[pos_local + 1], A_full[pos_full + 1])
            torch.testing.assert_close(B_sub[pos_local + 1], B_full[pos_full + 1])

    def test_signs_alternate(self):
        """Signs alternate +1, -1 for each pair."""
        spec = ESParamSpec(name="test.weight", shape=(4, 4), rank=1)
        _, _, signs = generate_population_pairs(spec, 0, 0, 0, [3, 7, 11])
        expected = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        torch.testing.assert_close(signs, expected)

    def test_empty_pair_ids(self):
        """Empty pair_ids returns empty tensors."""
        spec = ESParamSpec(name="test.weight", shape=(4, 4), rank=1)
        A, B, signs = generate_population_pairs(spec, 0, 0, 0, [])
        assert A.shape[0] == 0
        assert B.shape[0] == 0
        assert signs.shape[0] == 0


class TestPartialPseudoGradient:
    """Tests for partial gradient computation and aggregation."""

    def test_partials_sum_to_full(self):
        """Sum of partial gradients equals unnormalized full gradient."""
        spec = ESParamSpec(name="test.weight", shape=(8, 4), rank=1)
        base_seed, step, pg_idx = 42, 0, 0
        pop_size = 16
        n_pairs = pop_size // 2

        # Full population
        A_full, B_full, _ = generate_population(
            spec,
            base_seed,
            step,
            pg_idx,
            pop_size,
        )

        # Fake fitness
        torch.manual_seed(99)
        losses = torch.randn(pop_size)
        fitness = rank_based_shaping(-losses)
        anti_fit = antithetic_fitness(fitness)

        # Full gradient (unnormalized for comparison).
        A_pos = A_full[0::2]
        B_pos = B_full[0::2]
        full_partial = compute_partial_pseudo_gradient(A_pos, B_pos, anti_fit)

        # Split into 3 workers.
        world_size = 3
        accumulated = torch.zeros_like(full_partial)
        for rank in range(world_size):
            my_pairs = assign_pairs(rank, world_size, n_pairs)
            A_sub, B_sub, _ = generate_population_pairs(
                spec,
                base_seed,
                step,
                pg_idx,
                my_pairs,
            )
            my_anti = anti_fit[my_pairs]
            partial = compute_partial_pseudo_gradient(
                A_sub[0::2],
                B_sub[0::2],
                my_anti,
            )
            accumulated += partial

        torch.testing.assert_close(accumulated, full_partial, atol=1e-5, rtol=1e-5)

    def test_normalized_matches_compute_pseudo_gradient(self):
        """Partial sum + normalization matches compute_pseudo_gradient."""
        spec = ESParamSpec(name="test.weight", shape=(8, 4), rank=1)
        base_seed, step, pg_idx = 42, 0, 0
        pop_size = 8
        n_pairs = pop_size // 2
        sigma = 0.01

        A_full, B_full, _ = generate_population(
            spec,
            base_seed,
            step,
            pg_idx,
            pop_size,
        )

        torch.manual_seed(7)
        losses = torch.randn(pop_size)
        fitness = rank_based_shaping(-losses)
        anti_fit = antithetic_fitness(fitness)

        # Reference: full gradient via compute_pseudo_gradient.
        reference = compute_pseudo_gradient(
            A_full[0::2],
            B_full[0::2],
            anti_fit,
            sigma,
        )

        # Distributed: sum partials then normalize.
        total_partial = compute_partial_pseudo_gradient(
            A_full[0::2],
            B_full[0::2],
            anti_fit,
        )
        distributed = total_partial / (2 * n_pairs * sigma)

        torch.testing.assert_close(distributed, reference, atol=1e-5, rtol=1e-5)


class TestImports:
    """Verify module imports and API surface."""

    def test_import_assign_pairs(self):
        from mesh.eggroll.multigpu import assign_pairs

        assert callable(assign_pairs)

    def test_import_launch_distributed_es(self):

        assert callable(launch_distributed_es)

    def test_import_generate_population_pairs(self):
        from mesh.eggroll.perturbation import generate_population_pairs

        assert callable(generate_population_pairs)

    def test_import_compute_partial_pseudo_gradient(self):
        from mesh.eggroll.update import compute_partial_pseudo_gradient

        assert callable(compute_partial_pseudo_gradient)

    def test_legacy_multigpu_evaluator_raises(self):
        """Legacy MultiGPUEvaluator raises NotImplementedError."""
        from mesh.eggroll.multigpu import MultiGPUEvaluator

        with pytest.raises(NotImplementedError):
            MultiGPUEvaluator()
