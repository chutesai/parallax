"""Tests for MoELayer."""

from types import SimpleNamespace

import torch
from mesh.model.moe import MoELayer


class TestMoELayer:
    def test_output_shape(self):
        layer = MoELayer(
            d_model=64,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            n_shared_experts=1,
        )
        x = torch.randn(2, 10, 64)
        out = layer(x)
        assert out.shape == (2, 10, 64)

    def test_residual_connection(self):
        layer = MoELayer(
            d_model=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
        )
        x = torch.randn(1, 5, 32)
        out = layer(x)
        # Output should not be identical to input (experts do something).
        assert not torch.allclose(out, x)

    def test_forward_expert(self):
        layer = MoELayer(
            d_model=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
        )
        activations = torch.randn(8, 32)
        out = layer.forward_expert(0, activations)
        assert out.shape == (8, 32)

    def test_extract_inject_expert(self):
        layer = MoELayer(
            d_model=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
        )
        # Extract expert 0's weights.
        state = layer.extract_expert(0)
        assert "up_proj.weight" in state
        assert "down_proj.weight" in state

        # Modify and inject into expert 1.
        for key in state:
            state[key] = torch.zeros_like(state[key])
        layer.inject_expert(1, state)

        # Verify expert 1 is now zeroed.
        for p in layer.experts[1].parameters():
            assert (p == 0).all()

    def test_extract_is_deepcopy(self):
        layer = MoELayer(
            d_model=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
        )
        state = layer.extract_expert(0)
        # Modify extracted state — should not affect the model.
        state["up_proj.weight"].zero_()
        assert not (layer.experts[0].up_proj.weight == 0).all()

    def test_shared_expert_contributes(self):
        layer = MoELayer(
            d_model=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            n_shared_experts=1,
        )
        assert len(layer.shared_experts) == 1

    def test_no_shared_experts(self):
        layer = MoELayer(
            d_model=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            n_shared_experts=0,
        )
        x = torch.randn(1, 5, 32)
        out = layer(x)
        assert out.shape == (1, 5, 32)

    def test_filtered_calibration_sampling_matches_full_concat(self):
        layer = MoELayer(
            d_model=8,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
        )
        for entry in range(3):
            x = torch.arange(12 * 8, dtype=torch.bfloat16).view(12, 8) + entry * 1000
            idx = torch.tensor(
                [[(row + entry) % 4, (row + entry + 1) % 4] for row in range(12)],
                dtype=torch.int16,
            )
            layer._cal_ring_x.append(x)
            layer._cal_ring_indices.append(idx)

        x_all, idx_all = layer.get_calibration_data(device=None)
        expected = {}
        torch.manual_seed(123)
        for eid in (1, 3):
            rows = (idx_all == eid).any(dim=-1).nonzero(as_tuple=True)[0]
            selected = torch.randperm(rows.numel())[:7]
            expected[eid] = x_all[rows][selected]

        torch.manual_seed(123)
        actual = layer.get_calibration_samples_for_experts(
            [1, 3], max_tokens_per_expert=7, min_tokens_per_expert=1
        )
        assert actual.keys() == expected.keys()
        for eid in expected:
            assert torch.equal(actual[eid], expected[eid])

    def test_detached_surrogate_preserves_route_weight_gradient(self, monkeypatch):
        monkeypatch.setenv("MESH_SURROGATE_FORWARD_MODE", "assignment")
        layer = MoELayer(
            d_model=4,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            n_shared_experts=0,
        )
        layer.install_surrogates(
            owned_experts={0},
            owned_shared=set(),
            surrogate_rank=2,
            shared_surrogate_rank=2,
            detach_routed=True,
        )
        with torch.no_grad():
            layer._surr_W_down_buf[1].copy_(
                torch.tensor(
                    [[0.5, -0.2], [0.3, 0.4], [-0.1, 0.6], [0.7, 0.2]]
                )
            )
            layer._surr_W_up_buf[1].copy_(
                torch.tensor([[0.2, 0.1, -0.3, 0.5], [0.4, -0.2, 0.6, 0.3]])
            )

        x = torch.tensor(
            [[0.2, -0.4, 0.6, 0.8], [0.5, 0.3, -0.2, 0.7]],
            requires_grad=True,
        )
        indices = torch.ones((2, 1), dtype=torch.long)
        route_weights = torch.tensor([[0.25], [0.75]], requires_grad=True)
        probe = torch.tensor([[0.3, -0.5, 0.2, 0.7], [-0.4, 0.6, 0.1, 0.2]])

        out = layer._forward_with_surrogates(x, indices, route_weights)
        out.backward(probe)

        with torch.no_grad():
            hidden = torch.relu(x @ layer._surr_W_down_buf[1]) ** 2
            surrogate_out = hidden @ layer._surr_W_up_buf[1]
            expected_route_grad = (surrogate_out * probe).sum(dim=-1, keepdim=True)
        assert torch.allclose(route_weights.grad, expected_route_grad, atol=1e-6, rtol=1e-6)
        assert x.grad is None

    def test_attached_surrogate_preserves_input_and_route_gradients(self, monkeypatch):
        monkeypatch.setenv("MESH_SURROGATE_FORWARD_MODE", "assignment")
        layer = MoELayer(
            d_model=4,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            n_shared_experts=0,
        )
        layer.install_surrogates(
            owned_experts={0},
            owned_shared=set(),
            surrogate_rank=2,
            shared_surrogate_rank=2,
            detach_routed=False,
        )
        with torch.no_grad():
            layer._surr_W_down_buf[1].fill_(0.25)
            layer._surr_W_up_buf[1].fill_(0.5)

        x = torch.ones((2, 4), requires_grad=True)
        indices = torch.ones((2, 1), dtype=torch.long)
        route_weights = torch.tensor([[0.25], [0.75]], requires_grad=True)
        out = layer._forward_with_surrogates(x, indices, route_weights)
        out.sum().backward()

        assert route_weights.grad is not None
        assert torch.count_nonzero(route_weights.grad) == route_weights.numel()
        assert x.grad is not None
        assert torch.count_nonzero(x.grad) == x.numel()

    def test_mixed_exact_execution_attaches_only_exact_input_vjps(
        self, monkeypatch
    ):
        monkeypatch.setenv("MESH_SURROGATE_FORWARD_MODE", "assignment")
        layer = MoELayer(
            d_model=4,
            n_routed_experts=4,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            n_shared_experts=0,
        )
        layer.install_surrogates(
            owned_experts={0},
            owned_shared=set(),
            surrogate_rank=2,
            shared_surrogate_rank=2,
            detach_routed=True,
        )
        layer._offload_state = SimpleNamespace(federated_relora=object())
        layer.install_mixed_exact_surrogate_execution(
            exact_experts={0, 1},
            attach_input_vjp=True,
        )
        with torch.no_grad():
            layer._surr_W_down_buf[2:].fill_(0.25)
            layer._surr_W_up_buf[2:].fill_(0.5)

        observed_eids = []

        def fake_exact_forward(
            _state,
            expert_input,
            assignment_expert_ids,
            assignment_token_ids,
            assignment_weights,
            *,
            assume_all_local=False,
        ):
            assert assume_all_local
            observed_eids.extend(assignment_expert_ids.tolist())
            output = torch.zeros_like(expert_input)
            values = expert_input.index_select(0, assignment_token_ids)
            values = values * assignment_weights.unsqueeze(1)
            return output.index_add(0, assignment_token_ids, values)

        monkeypatch.setattr(
            "mesh.model.moe_offload.offloaded_assignments_forward",
            fake_exact_forward,
        )
        x = torch.ones((4, 4), requires_grad=True)
        indices = torch.arange(4).reshape(4, 1)
        route_weights = torch.full((4, 1), 0.5, requires_grad=True)
        out = layer._forward_with_mixed_exact_surrogates(
            x,
            indices,
            route_weights,
        )
        out.sum().backward()

        assert observed_eids == [0, 1]
        assert x.grad is not None
        assert torch.count_nonzero(x.grad[:2]) == x[:2].numel()
        assert torch.count_nonzero(x.grad[2:]) == 0
        assert route_weights.grad is not None
        assert torch.count_nonzero(route_weights.grad) == route_weights.numel()
        assert float(
            layer._last_evolved_surrogate_stats[
                "mixed_exact_assignment_fraction"
            ]
        ) == 0.5

    def test_mixed_exact_execution_requires_owned_experts(self):
        layer = MoELayer(
            d_model=4,
            n_routed_experts=4,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            n_shared_experts=0,
        )
        layer.install_surrogates(
            owned_experts={0},
            owned_shared=set(),
            surrogate_rank=2,
            shared_surrogate_rank=2,
        )
        try:
            layer.install_mixed_exact_surrogate_execution(exact_experts={1, 2})
        except ValueError as exc:
            assert "every owned expert" in str(exc)
        else:
            raise AssertionError("missing owned expert was accepted")
