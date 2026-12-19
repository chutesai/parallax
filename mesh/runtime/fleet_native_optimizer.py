"""Signed original main group/family LR application for the CUDA optimizer.

The family controller is main's FamilyLR. This module applies no environment
defaults and never imports a device library. Its source is a versioned member
of the accepted scheduler, and consequently of the complete warm checkpoint.
"""
from copy import deepcopy
import math

from mesh.runtime.family_lr import FAMILIES, FamilyLR
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


KIND = 'native-main-optimizer-rates-v1'
STRUCTURAL = ('mesh_lr_mult', 'mesh_family', 'mesh_lr_family', 'mesh_lr_layer')


def controller(source):
    from mesh.participant.backends.mlx_native.frozen import PATTERN
    layers = tuple(i for i, kind in enumerate(PATTERN) if kind == 'R')
    require(type(source) is dict and set(source) ==
        {'v', 'kind', 'family', 'gdn2_layers', 'expert_multiplier'} and
        type(source['v']) is int and source['v'] == 1 and source['kind'] == KIND and
        type(source['gdn2_layers']) is tuple and source['gdn2_layers'] == layers and
        all(type(i) is int for i in source['gdn2_layers']) and
        type(source['expert_multiplier']) is float and source['expert_multiplier'] == 1.,
        D.REFUSED_POLICY, 'original main optimizer family/layer source required')
    saved = source['family']
    require(type(saved) is dict and set(saved) == {'live', 'sealed_tiny'} and
        type(saved['live']) is dict and type(saved['sealed_tiny']) is float and
        math.isfinite(saved['sealed_tiny']) and 0 < saved['sealed_tiny'] <= 1., D.REFUSED_POLICY)
    family = FamilyLR()
    family.sealed_tiny = saved['sealed_tiny']
    try:
        family.bind_layers(layers)
        family.restore(saved)
    except (ValueError, TypeError):
        require(False, D.REFUSED_POLICY, 'invalid original main family LR source')
    require(family.snapshot() == saved, D.REFUSED_POLICY,
        'complete canonical original family LR snapshot required')
    return family


def descriptor(family, *, expert_multiplier):
    """Export the ACTUAL main controller under the original trainer safe point."""
    require(type(family) is FamilyLR and family.gdn2_layers is not None, D.REFUSED_BINDING)
    source = dict(v=1, kind=KIND, family=family.snapshot(),
        gdn2_layers=tuple(sorted(family.gdn2_layers)), expert_multiplier=expert_multiplier)
    controller(source)
    return deepcopy(source)


def group_rate(lr, group, family, expert_multiplier):
    """Original main _group_lr float operations, with its controllers explicit."""
    mult = float(group.get('mesh_lr_mult', 1.0))
    if group.get('mesh_family') == 'routed':
        mult *= expert_multiplier
    applied = float(lr) * mult
    family_mult = family.multiplier(group.get('mesh_lr_family'), group.get('mesh_lr_layer'))
    return applied if family_mult == 1.0 else applied * family_mult


def validate_groups(groups, family=None):
    require(type(groups) in (list, tuple) and bool(groups), D.REFUSED_POLICY)
    for group in groups:
        require(type(group) is dict, D.REFUSED_POLICY)
        ratio = group.get('mesh_lr_mult', 1.)
        require(type(ratio) in (float, int) and math.isfinite(ratio) and ratio >= 0.,
            D.REFUSED_POLICY, 'invalid accepted optimizer group LR ratio')
        name, layer = group.get('mesh_lr_family'), group.get('mesh_lr_layer')
        if family is None:
            require(ratio == 1. and name is None and layer is None, D.REFUSED_POLICY,
                'native scalar trunk callback cannot flatten a main group/family learning-rate source')
            continue
        require(name is None or type(name) is str and name in (*FAMILIES, 'none'), D.REFUSED_POLICY)
        require(layer is None or type(layer) is int and layer in family.gdn2_layers, D.REFUSED_POLICY)
        require(layer is None or name in ('gdn2_tiny', 'gdn2_matrix'), D.REFUSED_POLICY)
        try:
            family.multiplier(name, layer)
        except (ValueError, TypeError):
            require(False, D.REFUSED_POLICY, 'invalid accepted optimizer group LR family')


class TrunkRates:
    """Application callback bound to the actual main optimizer and named groups.

    Warm loaders may replace param_groups. Repeat the exact structural and
    option checks before changing ANY LR; a checkpoint cannot swap a family,
    ratio, parameter order, decay or optimizer option underneath the source.
    """
    def __init__(self, optimizer, *, source, recipe, model):
        self.family, self.source = controller(source), deepcopy(source)
        validate_groups(recipe['groups'], self.family)
        self.optimizer = optimizer
        names = {id(p): n for n, p in model.named_parameters()}
        self.names = names
        self.expected = tuple(self._group(g) for g in optimizer.param_groups)
        require(len(self.expected) == len(recipe['groups']), D.REFUSED_BINDING)
        for expected, declared in zip(self.expected, recipe['groups'], strict=True):
            require(expected['params'] == tuple(declared['params']) and all(
                expected.get(k) == declared.get(k) for k in STRUCTURAL), D.REFUSED_BINDING)

    def _group(self, group):
        require(type(group) is dict and type(group.get('params')) in (list, tuple) and
            all(id(p) in self.names for p in group['params']), D.REFUSED_BINDING)
        return dict(deepcopy({k: v for k, v in group.items() if k not in ('lr', 'params')}),
            params=tuple(self.names[id(p)] for p in group['params']))

    def __call__(self, lr):
        require(type(lr) is float and math.isfinite(lr) and lr > 0., D.REFUSED_POLICY)
        groups = self.optimizer.param_groups
        require(tuple(self._group(g) for g in groups) == self.expected, D.REFUSED_POLICY,
            'warm optimizer groups differ from the accepted main constructor')
        rates = tuple(group_rate(lr, g, self.family, self.source['expert_multiplier']) for g in groups)
        require(all(math.isfinite(v) and v >= 0. for v in rates), D.REFUSED_POLICY)
        for group, value in zip(groups, rates, strict=True):
            group['lr'] = value
