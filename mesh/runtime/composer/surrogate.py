"""Low-rank surrogate expert for multi-composer ownership model.

Each composer owns a subset of routed experts. Non-owned experts are
approximated by surrogates — cheap LoRA relu² modules that are periodically
refit to match the real expert's forward pass. Surrogates are NOT trained
via gradient descent during the main training loop; they are only used for
approximate forward passes and refit from cached expert I/O.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def fit_surrogate_inplace(
    W_down_slice: torch.Tensor,
    W_up_slice: torch.Tensor,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    gain_slice: torch.Tensor | None = None,
    offset_slice: torch.Tensor | None = None,
    n_steps: int = 30,
    lr: float = 1e-3,
    real_expert: Optional[nn.Module] = None,
    output_grads: Optional[torch.Tensor] = None,
    vjp_beta: float = 0.5,
):
    """Fit surrogate weights in-place via a temporary SurrogateExpert.

    Creates a temporary SurrogateExpert initialized from the buffer slices,
    runs the fitting procedure, then copies the result back into the buffer.

    Args:
        W_down_slice: (d, rank) buffer slice for this expert's down projection.
        W_up_slice: (rank, d) buffer slice for this expert's up projection.
        inputs: (N, d) expert input activations.
        targets: (N, d) real expert outputs.
        n_steps: Number of Adam steps.
        lr: Learning rate for fitting.
        real_expert: Real expert module for VJP target computation.
        output_grads: (N, d) gradient of loss w.r.t. expert output.
        vjp_beta: Weight of VJP loss term.
    """
    d = W_down_slice.shape[0]
    rank = W_down_slice.shape[1]

    # Create temporary SurrogateExpert on the same device
    affine = gain_slice is not None or offset_slice is not None
    if affine and (gain_slice is None or offset_slice is None):
        raise ValueError("surrogate gain and offset must be supplied together")
    tmp = SurrogateExpert(d, rank, affine=affine).to(
        device=W_down_slice.device, dtype=W_down_slice.dtype
    )
    # Initialize from buffer: down_proj.weight is (rank, d), buffer stores (d, rank)
    tmp.down_proj.weight.data.copy_(W_down_slice.T)
    tmp.up_proj.weight.data.copy_(W_up_slice.T)
    if affine:
        assert tmp.gain is not None and tmp.offset is not None
        tmp.gain.data.copy_(gain_slice)
        tmp.offset.data.copy_(offset_slice)

    # Run fitting
    tmp.fit_from_data(
        inputs,
        targets,
        n_steps=n_steps,
        lr=lr,
        real_expert=real_expert,
        output_grads=output_grads,
        vjp_beta=vjp_beta,
    )

    # Copy results back to buffer
    W_down_slice.copy_(tmp.down_proj.weight.data.T)
    W_up_slice.copy_(tmp.up_proj.weight.data.T)
    if affine:
        gain_slice.copy_(tmp.gain.data)
        offset_slice.copy_(tmp.offset.data)


class SurrogateExpert(nn.Module):
    """Low-rank surrogate for a non-owned expert. Matches relu² 2-matrix activation.

    Architecture: down_proj(d_model → rank) → relu² → up_proj(rank → d_model)
    Same activation function as production ExpertMLP but much smaller.

    Args:
        d_model: Input/output dimension (may be latent_dim for LatentMoE).
        rank: Low-rank bottleneck dimension.
    """

    def __init__(self, d_model: int, rank: int, *, affine: bool = False):
        super().__init__()
        self.down_proj = nn.Linear(d_model, rank, bias=False)
        self.up_proj = nn.Linear(rank, d_model, bias=False)
        if affine:
            self.gain = nn.Parameter(torch.ones(d_model))
            self.offset = nn.Parameter(torch.zeros(d_model))
        else:
            self.register_parameter("gain", None)
            self.register_parameter("offset", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.up_proj(torch.relu(self.down_proj(x)) ** 2)
        if self.gain is not None:
            output = output * self.gain + self.offset
        return output

    @torch.no_grad()
    def fit_from_data(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        n_steps: int = 30,
        lr: float = 1e-3,
        real_expert: nn.Module | None = None,
        output_grads: torch.Tensor | None = None,
        vjp_beta: float = 0.5,
    ):
        """Fit surrogate to match real expert output via MSE, optionally with VJP matching.

        Called during surrogate refresh — not part of the training loop.
        Temporarily enables gradients on surrogate params for fitting,
        then disables them again.

        VJP matching: when real_expert and output_grads are provided, adds a loss
        term that matches the surrogate's input-gradient (Vector-Jacobian Product)
        to the real expert's input-gradient. This ensures the surrogate produces
        correct backward signal, not just correct forward output.

        Args:
            inputs: (N, d_model) expert input activations.
            targets: (N, d_model) real expert outputs.
            n_steps: Number of Adam steps.
            lr: Learning rate for fitting.
            real_expert: Real expert module for VJP target computation.
            output_grads: (N, d_model) gradient of loss w.r.t. expert output.
            vjp_beta: Weight of VJP loss term (0 = no VJP).
        """
        inputs = inputs.detach()
        targets = targets.detach()

        if inputs.shape[0] == 0:
            return

        do_vjp = real_expert is not None and output_grads is not None and vjp_beta > 0
        if do_vjp:
            output_grads = output_grads.detach()

        # Temporarily enable gradients for fitting
        for p in self.parameters():
            p.requires_grad_(True)

        opt = torch.optim.Adam(self.parameters(), lr=lr)
        bs = min(512, inputs.shape[0])

        for _ in range(n_steps):
            idx = torch.randint(0, inputs.shape[0], (bs,), device=inputs.device)
            with torch.enable_grad():
                pred = self(inputs[idx])
                loss = F.mse_loss(pred, targets[idx])

                if do_vjp:
                    og = output_grads[idx]
                    # VJP through surrogate (needs graph for surrogate param grads)
                    inp_s = inputs[idx].detach().requires_grad_(True)
                    surr_out = self(inp_s)
                    vjp_surr = torch.autograd.grad(
                        surr_out, inp_s, grad_outputs=og, create_graph=True
                    )[0]
                    # VJP through real expert (no graph needed for params)
                    inp_r = inputs[idx].detach().requires_grad_(True)
                    real_out = real_expert(inp_r)
                    vjp_real = torch.autograd.grad(
                        real_out, inp_r, grad_outputs=og, create_graph=False
                    )[0].detach()
                    loss = loss + vjp_beta * F.mse_loss(vjp_surr, vjp_real)

                opt.zero_grad()
                loss.backward()
                opt.step()

        # Disable gradients again — surrogates are not part of training
        for p in self.parameters():
            p.requires_grad_(False)
