"""Signed v4 only: main's cold zero-product factor-anchor representation.

None is the original main cold bank, not missing accepted checkpoint data.
Only a complete never-folded zero_b row can materialize that bank. Warm or
previously consumed rows never acquire this rule by losing a field.
"""
import math

from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


def _cold(row):
    from .owner_round import integer
    from mesh.runtime.dyn_ownership.state import BRIDGE_ROWS
    require(row['outer_momentum']['owner_factor_anchors'] is None, D.REFUSED_STATE)
    for name in ('base_versions', 'scale_versions', 'epochs', 'head_epochs'):
        value = row['fold_cadence'][name]
        if type(value) is V.TensorBytes:
            number = integer(value)
        else:
            require(tuple(value.shape) == (), D.REFUSED_BINDING)
            number = value.item()
            require(type(number) is int and number >= 0, D.REFUSED_BINDING)
        require(number == 0, D.REFUSED_PREDECESSOR, 'cold native anchor has prior numerical history')
    bridge = row['restart_book']['bridge']
    require(type(bridge) is dict and set(bridge) == set(BRIDGE_ROWS) | {'_reset_zeroed_generations'} and
        all(bridge[name] is None for name in BRIDGE_ROWS
            if name not in ('_lineage_epochs', '_restart_applied_versions')) and
        type(bridge['_restart_applied_versions']) is int and bridge['_restart_applied_versions'] == 0 and
        type(bridge['_reset_zeroed_generations']) is dict and not bridge['_reset_zeroed_generations'] and
        (bridge['_lineage_epochs'] is None or type(bridge['_lineage_epochs']) is int and
            bridge['_lineage_epochs'] == 0), D.REFUSED_REPLAY,
        'cold native anchor requires the original complete empty bridge ledger')


def preflight(row, *, config, policy):
    """Pure original metadata, before any FHE upload or staging allocation."""
    from .owner_fold import COLD_ROUND_KIND, validate
    require(validate(policy, config)['kind'] == COLD_ROUND_KIND and
        row['optimizer_moments']['config'] == config, D.REFUSED_POLICY)
    if row['outer_momentum']['owner_factor_anchors'] is None:_cold(row)


def stage_anchors(row, *, config, policy, world_size, xp, boundary):
    require(world_size == 128 and callable(boundary), D.REFUSED_POLICY)
    boundary('owner-fold-cold-anchor-preflight')
    preflight(row, config=config, policy=policy)
    _cold(row)
    # Main creates this zero bank locally, then replaces only accepted sender
    # rows. Signed zero_b genesis makes every absent product exactly zero;
    # no regenerated random A factor or later/reset anchor enters the bank.
    width = sum(math.prod(row['adapter_weights'][name].shape)
        for name in ('a_up', 'b_up', 'a_dn', 'b_dn'))
    require(width > 0, D.REFUSED_BINDING)
    result = xp.zeros((world_size, width), dtype=xp.float32)
    boundary('owner-fold-cold-anchor-staged')
    return result


def receiver_templates(templates, rows, *, previous):
    """Allow only this finite None -> receiver-sized FP32 bank transition."""
    from copy import deepcopy
    from .owner_round import integer
    result = deepcopy(templates)
    for key, template in templates.items():
        old = previous[key]['outer_momentum']['owner_factor_anchors']
        new = rows[key]['outer_momentum']['owner_factor_anchors']
        require(new is not None or old is None, D.REFUSED_REPLAY)
        if integer(rows[key]['fold_cadence']['base_versions']) > 0:
            require(new is not None, D.REFUSED_REPLAY)
        if old is not None or new is None:continue
        _cold(previous[key])
        width = sum(math.prod(template['adapter_weights'][name].shape)
            for name in ('a_up', 'b_up', 'a_dn', 'b_dn'))
        expected = V.TensorLayout('float32', (128, width))
        A.require_layout(new, expected)
        require(template['outer_momentum']['owner_factor_anchors'] is type(None), D.REFUSED_BINDING)
        result[key]['outer_momentum']['owner_factor_anchors'] = expected
    return result
