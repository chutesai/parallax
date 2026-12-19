"""Use the reference reduction policy inside the explicit Triton Flex op."""
from contextlib import contextmanager

import torch


@contextmanager
def reference_reductions():
    """Keep Flex's compiler signature identical to its standalone oracle.

    The explicit Triton implementation owns each output and has no unordered
    accumulation. PyTorch's global deterministic flag additionally changes
    Inductor's reduction-layout selection, including the softmax delta sum.
    That changes BF16 dQ/dK despite identical operands. Scope that compiler
    policy to this operation; restore the caller's flags before returning.
    Warm-up must cover forward AND backward under the same policy so lazy
    backward compilation cannot acquire a different reduction layout.
    """
    enabled=torch.are_deterministic_algorithms_enabled()
    warn_only=torch.is_deterministic_algorithms_warn_only_enabled()
    if enabled:torch.use_deterministic_algorithms(False,warn_only=warn_only)
    try:
        yield
    finally:
        if enabled:torch.use_deterministic_algorithms(True,warn_only=warn_only)


class _ReferenceAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,compiled,kwargs):
        # Detached leaves keep this inner graph independent of the caller's
        # projections. They share storage; no attention operand is copied.
        inputs=tuple(x.detach().requires_grad_(x.requires_grad) for x in (q,k,v))
        with torch.enable_grad(),reference_reductions():
            output=compiled(*inputs,**kwargs)
        ctx.inputs,ctx.output=inputs,output
        return output.detach()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,gradient):
        inputs,output=ctx.inputs,ctx.output
        indices=[i for i,x in enumerate(inputs) if x.requires_grad]
        gradients=[None,None,None]
        try:
            # AOTAutograd checks this flag when invoking a compiled backward,
            # in addition to using it when choosing its reduction layouts.
            with reference_reductions():
                values=torch.autograd.grad(output,tuple(inputs[i] for i in indices),gradient,allow_unused=True)
            for i,value in zip(indices,values):gradients[i]=value
        finally:
            ctx.inputs=ctx.output=None
        return *gradients,None,None


def run_reference(compiled,q,k,v,**kwargs):
    if q.is_cuda:
        from . import ordered
        ordered_on = ordered.selected()
    else:
        ordered_on = False
    if (torch.is_grad_enabled() and (torch.are_deterministic_algorithms_enabled() or ordered_on)
            and any(x.requires_grad for x in (q,k,v))):
        return _ReferenceAttention.apply(q,k,v,compiled,kwargs)
    with reference_reductions():
        return compiled(q,k,v,**kwargs)
