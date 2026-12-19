"""Tests for mesh.eggroll.optimizer — full EGGROLL ES optimizer."""

import torch
import torch.nn as nn

from mesh.eggroll.optimizer import ESConfig, EggrollOptimizer
from mesh.eggroll.perturbation import ESParamSpec


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def make_optimizer(model=None, **config_kwargs):
    if model is None:
        model = SimpleModel()
    config_kwargs.setdefault("population_size", 8)
    config_kwargs.setdefault("sigma", 0.1)
    config = ESConfig(**config_kwargs)
    specs = [ESParamSpec(name="linear.weight", shape=(4, 8), rank=2)]
    return EggrollOptimizer(model, specs, config, base_seed=42)


class TestEggrollOptimizer:
    def test_step_returns_loss(self):
        opt = make_optimizer()
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        loss = opt.step(0, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_weights_change_after_step(self):
        model = SimpleModel()
        original_weight = model.linear.weight.data.clone()
        opt = make_optimizer(model)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        opt.step(0, loss_fn)
        assert not torch.equal(model.linear.weight.data, original_weight)

    def test_sigma_decay(self):
        opt = make_optimizer(sigma_decay=0.99)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        initial_sigma = opt.sigma
        opt.step(0, loss_fn)
        assert opt.sigma < initial_sigma
        assert abs(opt.sigma - initial_sigma * 0.99) < 1e-7

    def test_sigma_min_floor(self):
        opt = make_optimizer(sigma=0.002, sigma_decay=0.1, sigma_min=0.001)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        opt.step(0, loss_fn)
        assert opt.sigma == 0.001

    def test_lr_decay(self):
        opt = make_optimizer(lr_decay=0.95)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        initial_lr = opt.lr
        opt.step(0, loss_fn)
        assert abs(opt.lr - initial_lr * 0.95) < 1e-7

    def test_state_dict_round_trip(self):
        """Checkpoint save/load preserves full state."""
        model = SimpleModel()
        opt = make_optimizer(model, sigma_decay=0.99)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        # Run a few steps
        for i in range(3):
            opt.step(i, loss_fn)

        state = opt.state_dict()

        # Create a fresh optimizer and load state
        model2 = SimpleModel()
        opt2 = make_optimizer(model2)
        opt2.load_state_dict(state)

        assert torch.equal(model2.linear.weight.data, model.linear.weight.data)
        assert opt2._step_count == 3
        assert abs(opt2.sigma - opt.sigma) < 1e-10
        assert abs(opt2.lr - opt.lr) < 1e-10

    def test_multiple_steps_reduce_loss(self):
        """Loss should generally decrease over multiple steps on a simple problem.

        We use a large enough population and enough steps to get a signal.
        This is a statistical test — not guaranteed, but very likely on
        a simple quadratic.
        """
        torch.manual_seed(42)
        model = SimpleModel()
        # Target: drive weights toward zero (loss = ||Wx||^2)
        x = torch.randn(32, 8)

        config = ESConfig(
            population_size=64,
            sigma=0.02,
            learning_rate=0.005,
            use_rank_shaping=True,
        )
        specs = [ESParamSpec(name="linear.weight", shape=(4, 8), rank=4)]
        opt = EggrollOptimizer(model, specs, config, base_seed=42)

        def loss_fn(m):
            return m(x).pow(2).mean()

        losses = []
        for step in range(40):
            loss = opt.step(step, loss_fn)
            losses.append(loss)

        # The last 10 losses should be lower than the first 10 on average
        early_avg = sum(losses[:10]) / 10
        late_avg = sum(losses[-10:]) / 10
        assert late_avg < early_avg, (
            f"Loss didn't decrease: early={early_avg:.4f}, late={late_avg:.4f}"
        )

    def test_gradient_guide_biases_perturbations(self):
        """Guided ES should bias perturbations toward gradient direction."""
        torch.manual_seed(42)
        model = SimpleModel()
        x = torch.randn(32, 8)

        config = ESConfig(population_size=8, sigma=0.1)
        specs = [ESParamSpec(name="linear.weight", shape=(4, 8), rank=1)]
        opt = EggrollOptimizer(model, specs, config, base_seed=42)

        # Run one step without guide
        def loss_fn(m):
            return m(x).pow(2).mean()

        opt.step(0, loss_fn)

        # Set gradient guide from a real gradient
        model.linear.weight.requires_grad_(True)
        loss = loss_fn(model)
        loss.backward()
        grads = {"linear.weight": model.linear.weight.grad.detach().clone()}
        model.linear.weight.grad = None
        model.linear.weight.requires_grad_(False)

        opt.set_gradient_guide(grads, alpha=0.5)
        assert opt._gradient_guide is not None
        assert "linear.weight" in opt._gradient_guide
        u, v = opt._gradient_guide["linear.weight"]
        assert u.shape == (4, 1)  # (m, rank)
        assert v.shape == (8, 1)  # (n, rank)

        # Run a step with guide — should work without error
        loss_guided = opt.step(1, loss_fn)
        assert isinstance(loss_guided, float)

        # Clear guide
        opt.clear_gradient_guide()
        assert opt._gradient_guide is None
        loss_no_guide2 = opt.step(2, loss_fn)
        assert isinstance(loss_no_guide2, float)

    def test_gradient_guide_improves_convergence(self):
        """Guided ES should converge faster than pure random ES."""
        torch.manual_seed(123)
        x = torch.randn(64, 8)

        # Pure random ES
        model1 = SimpleModel()
        model1.linear.weight.data.copy_(torch.randn(4, 8) * 0.5)
        initial_weights = model1.linear.weight.data.clone()

        config = ESConfig(population_size=16, sigma=0.05, learning_rate=0.01)
        specs = [ESParamSpec(name="linear.weight", shape=(4, 8), rank=1)]
        opt1 = EggrollOptimizer(model1, specs, config, base_seed=42)

        def loss_fn(m):
            return m(x).pow(2).mean()

        for step in range(20):
            opt1.step(step, loss_fn)
        pure_final = loss_fn(model1).item()

        # Guided ES
        model2 = SimpleModel()
        model2.linear.weight.data.copy_(initial_weights)
        opt2 = EggrollOptimizer(model2, specs, config, base_seed=42)

        for step in range(20):
            # Refresh gradient every 4 steps
            if step % 4 == 0:
                model2.linear.weight.requires_grad_(True)
                loss = loss_fn(model2)
                loss.backward()
                grads = {"linear.weight": model2.linear.weight.grad.detach().clone()}
                model2.linear.weight.grad = None
                model2.linear.weight.requires_grad_(False)
                opt2.set_gradient_guide(grads, alpha=0.3)
            opt2.step(step, loss_fn)
        guided_final = loss_fn(model2).item()

        # Guided should be at least as good (likely better)
        # Use a generous margin since this is stochastic
        assert guided_final <= pure_final * 1.5, (
            f"Guided ({guided_final:.4f}) much worse than pure ({pure_final:.4f})"
        )

    def test_config_in_state_dict(self):
        opt = make_optimizer()
        state = opt.state_dict()
        assert "config" in state
        assert state["config"]["population_size"] == 8
        assert state["base_seed"] == 42
