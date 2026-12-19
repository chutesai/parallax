"""Fine3 baseline initialization and inactive-expert optimizer semantics.

Execution still uses packed adapter banks. Optimizer leaves alias each expert's
slice, so AdamW8bit owns the same state and step counters as separate experts.
No parameter or gradient payload is copied by this bridge.
"""
import types

import torch
from torch import nn


def initialize_tied_head(model):
    """A tied embedding is also a projection, not a unit-variance lookup table."""
    if model.lm_head.weight is not model.embed.weight:
        raise ValueError('Expected a tied head')
    nn.init.normal_(model.embed.weight, mean=0.0,
                    std=float(model.embed.embedding_dim) ** -0.5)


class PerExpertOptimizerViews:
    """Bridge packed autograd banks to independent optimizer parameters.

    The registered bank retains its gradient for global clipping and the
    learner's diagnostics. Just before the optimizer step, active experts get
    views of that already-clipped gradient; inactive experts get grad=None.
    Thus weights, moment bytes/scales and bias-correction steps all remain
    untouched for an inactive expert, including after it was previously active.
    """
    def __init__(self, layers):
        self.layers = tuple(layers)
        self.banks = []
        self.replacements = {}
        for layer in self.layers:
            for name in ('up_A', 'up_B', 'dn_A', 'dn_B'):
                bank = getattr(layer, name)
                if not bank.is_contiguous() or bank.shape[0] != layer.expert_count:
                    raise ValueError('Expected contiguous expert-major adapter bank')
                leaves = tuple(nn.Parameter(value.detach(), requires_grad=bank.requires_grad)
                               for value in bank.unbind(0))
                self.banks.append((layer, bank, leaves))
                self.replacements[id(bank)] = leaves

    def parameters(self, model):
        for parameter in model.parameters():
            yield from self.replacements.get(id(parameter), (parameter,))

    def install(self, optimizer):
        if hasattr(optimizer, '_per_expert_views') or optimizer.state:
            raise ValueError('Install once, before optimizer state is initialized')
        actual = [p for group in optimizer.param_groups for p in group['params']]
        actual_ids = {id(p) for p in actual}
        if len(actual_ids) != len(actual):
            raise ValueError('Duplicate optimizer parameter')
        for _, bank, leaves in self.banks:
            if id(bank) in actual_ids or any(id(p) not in actual_ids for p in leaves):
                raise ValueError('Optimizer must own per-expert views, not packed banks')

        original_zero_grad = optimizer.zero_grad

        def zero_grad(opt, set_to_none=True):
            original_zero_grad(set_to_none=set_to_none)
            for _, bank, _ in self.banks:
                if set_to_none:
                    bank.grad = None
                elif bank.grad is not None:
                    bank.grad.detach_()
                    bank.grad.zero_()

        def prepare_step(opt, args, kwargs):
            # This learner computes forward/backward before opt.step(). A closure
            # could change routing after this hook, so reject that unsupported use.
            if len(args) > 1 or kwargs.get('closure') is not None:
                raise ValueError('Per-expert views require an explicit forward/backward')
            for layer in self.layers:
                if layer.last_counts is None or len(layer.last_counts) != layer.expert_count:
                    raise RuntimeError('Missing expert routing counts for optimizer step')
            for layer, bank, leaves in self.banks:
                for expert, (count, leaf) in enumerate(zip(layer.last_counts, leaves)):
                    leaf.grad = bank.grad[expert] if count and bank.grad is not None else None

        optimizer.zero_grad = types.MethodType(zero_grad, optimizer)
        optimizer.register_step_pre_hook(prepare_step)
        optimizer._per_expert_views = self
        # This is safe only after the optimizer owns independent expert states.
        for layer in self.layers:
            layer.require_all_active = False
