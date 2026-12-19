"""Main full-rank owner optimizer on native arrays, with explicit signed math.

The sync recipe binds the complete original FederatedReLoRAConfig, the FP32
gradient/NS/update arithmetic and the sparse touched-row rule. This is neither
an optimizer default nor an alternative initializer. Cold moments are created
only by the original first-step rule; received warm moments are never reset.
No device library is imported until a bound native owner actually steps.
"""
from copy import deepcopy
from dataclasses import asdict, fields
import math

from mesh.runtime.fleet_formats import tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


KIND = 'main-mlx-dense-owner-v1'


def policy(sync):
    """Old opaque sync recipes remain loadable, and grant no dense execution."""
    try:
        value = V.unpack(sync)
    except Exception:
        return None
    if type(value) is not dict or value.get('kind') != KIND:return None
    from mesh.model.federated_relora import FederatedReLoRAConfig
    version = value.get('v')
    require(set(value) == {'kind', 'v', 'config', 'gradient_dtype', 'update_dtype', 'touched'} |
        ({'fold'} if version == 2 else set()) and
        type(version) is int and version in (1, 2) and value['gradient_dtype'] == 'float32' and
        value['update_dtype'] == 'float32' and value['touched'] == 'sparse' and
        type(value['config']) is dict and set(value['config']) ==
        {f.name for f in fields(FederatedReLoRAConfig)}, D.REFUSED_POLICY)
    try:
        config = FederatedReLoRAConfig(**value['config'])
    except (TypeError, ValueError, OverflowError):
        require(False, D.REFUSED_POLICY, 'invalid accepted main owner configuration')
    require(config.merge_rule == 'owner_full_control_variate' and config.owner_full_step and
        config.owner_optimizer in ('adamw', 'scaled_muon', 'normuon') and
        config.owner_step_every == 1 and not config.owner_token_scaled_step,
        D.REFUSED_POLICY, 'unsupported dense owner cadence or token-scaled update')
    if version == 2:
        from .owner_fold import validate
        validate(value['fold'], value['config'])
    return deepcopy(value)


def descriptor(config, *, fold=None):
    """Authoring helper; its bytes must join the accepted class sync recipe."""
    value = dict(kind=KIND, v=1, config=asdict(config), gradient_dtype='float32',
                 update_dtype='float32', touched='sparse')
    if fold is not None:value.update(v=2, fold=fold)
    policy(V.pack(value))
    return value


def copied(value):
    """Copy containers without copying immutable device arrays."""
    if type(value) is dict:return {k: copied(v) for k, v in value.items()}
    if type(value) in (tuple, list):return type(value)(copied(v) for v in value)
    return value


class MainOwnerOptimizer:
    def __init__(self, execution, *, xp):
        require(policy(V.pack(execution)) == execution, D.REFUSED_POLICY)
        self.execution, self.config, self.xp = deepcopy(execution), execution['config'], xp

    def stage(self, rows, gradients, *, scheduled_lr, counts, boundary=lambda _: None):
        """Return new owner rows. Every input reference remains untouched.

        rows are the actual physical native slot trees. counts uses canonical
        owner ordinals and includes all routed context tokens, as main does.
        Owner clipping covers both projections of every touched owned row.
        """
        from .optimizer import _polar, _dequantize, _quantize
        xp, c = self.xp, self.config
        require(type(scheduled_lr) in (int, float) and math.isfinite(scheduled_lr) and
            scheduled_lr >= 0, D.REFUSED_POLICY)
        require(type(rows) is dict and type(gradients) is dict and set(gradients) <= set(rows), D.REFUSED_BINDING)
        require(type(counts) is dict and set(counts) == set(rows) and
            all(type(n) is int and 0 <= n < (1 << 63) for n in counts.values()), D.REFUSED_BINDING)
        touched = {k for k in rows if counts.get(k, 0) > 0}
        require(set(gradients) == touched, D.REFUSED_BINDING, 'owned route/gradient inventory differs')
        norm = xp.array(0., dtype=xp.float32)
        for key, row in rows.items():
            warm = row['optimizer_moments']
            live = warm['live']['owner_step_every']
            require(warm['config'] == c and (live is None or type(live) is int and live == 1), D.REFUSED_POLICY,
                    'physical owner optimizer differs from the signed main config')
            if key not in touched:continue
            require(set(gradients[key]) == set(row['fp32_masters']) == {'up', 'down'}, D.REFUSED_BINDING)
            for name, grad in gradients[key].items():
                master = row['fp32_masters'][name]
                require(grad.dtype == master.dtype == xp.float32 and grad.shape == master.shape and
                    bool(xp.all(xp.isfinite(grad))), D.REFUSED_STATE)
                norm = norm + xp.sum(grad*grad)
        require(bool(xp.isfinite(norm)), D.REFUSED_STATE)
        clip = xp.minimum(1., c['owner_max_grad_norm']/xp.maximum(xp.sqrt(norm), 1e-12)) if c['owner_max_grad_norm'] > 0 else 1.
        lr = scheduled_lr*c['owner_learning_rate_multiplier']
        result = copied(rows)
        # The main rewarm clock advances on every optimizer lap, including
        # owned experts that receive no routes in that lap.
        for row in result.values():
            rewarm = row['optimizer_moments']['rewarm']
            if rewarm is not None:
                require(type(rewarm) is list and len(rewarm) == 2 and
                    all(type(n) is int and n > 0 for n in rewarm) and rewarm[0] <= rewarm[1], D.REFUSED_BINDING)
                remaining, length = rewarm
                row['optimizer_moments']['rewarm'] = None if remaining == 1 else [remaining-1, length]
        for key in sorted(touched):
            boundary('owner-optimizer:'+str(key))
            row, old = result[key], rows[key]['optimizer_moments']
            state = row['optimizer_moments']
            algorithm = c['owner_optimizer']
            if algorithm == 'adamw':
                full = old['full']
                require(not full or set(full) == {'step', 'm_up', 'v_up', 'm_down', 'v_down'}, D.REFUSED_BINDING)
                step = full.get('step', 0)
                require(type(step) is int and 0 <= step < (1 << 63)-1, D.REFUSED_STATE)
                step += 1
                state['full'] = dict(step=step)
            for name, master in row['fp32_masters'].items():
                g = gradients[key][name]*clip
                if algorithm == 'adamw':
                    m = full['m_'+name] if full else xp.zeros_like(master)
                    v = full['v_'+name] if full else xp.zeros_like(master)
                    self._array(m, master.shape);self._array(v, master.shape)
                    require(bool(xp.all(v >= 0)), D.REFUSED_STATE)
                    m = m*c['beta1'] + g*(1-c['beta1'])
                    v = v*c['beta2'] + g*g*(1-c['beta2'])
                    update = (-lr/(1-c['beta1']**step))*m/(xp.sqrt(v)/math.sqrt(1-c['beta2']**step)+c['eps'])
                    state['full'].update({'m_'+name:m, 'v_'+name:v})
                else:
                    warm = old['owner'].get(name, {})
                    quantized = c['owner_muon_momentum_dtype'] == 'int8'
                    expected = {'step', 'momentum_q', 'momentum_scales'} if quantized else {'step', 'momentum'}
                    if algorithm == 'normuon':expected.add('second_moment')
                    require(not warm or set(warm) == expected, D.REFUSED_BINDING)
                    if warm:
                        require(warm['step'].shape == () and warm['step'].dtype == xp.int64 and
                            0 <= int(warm['step'].item()) < (1 << 63)-1, D.REFUSED_STATE)
                        if quantized:
                            q, scales = warm['momentum_q'], warm['momentum_scales']
                            require(q.shape == (master.size,) and q.dtype == xp.int8, D.REFUSED_BINDING)
                            self._array(scales,((master.size+c['owner_muon_state_block_size']-1)//c['owner_muon_state_block_size'],))
                            require(bool(xp.all(scales > 0)), D.REFUSED_STATE)
                        else:self._array(warm['momentum'],(master.size,))
                        momentum = (_dequantize(warm['momentum_q'], warm['momentum_scales'],
                            c['owner_muon_state_block_size'], xp) if quantized else warm['momentum']).reshape(master.shape)
                    else:momentum = xp.zeros_like(master)
                    self._array(momentum, master.shape)
                    momentum = momentum*c['owner_muon_momentum']+g
                    direction = g+c['owner_muon_momentum']*momentum if c['owner_muon_nesterov'] else momentum
                    update = _polar(direction, c['owner_muon_ns_steps'], xp)
                    next_warm = dict(step=warm.get('step', xp.array(0, dtype=xp.int64))+1)
                    if algorithm == 'normuon':
                        v = warm.get('second_moment', xp.zeros((master.shape[0], 1), dtype=xp.float32))
                        self._array(v, (master.shape[0], 1))
                        require(bool(xp.all(v >= 0)), D.REFUSED_STATE)
                        v = v*c['owner_muon_beta2']+(1-c['owner_muon_beta2'])*xp.mean(update*update, axis=-1, keepdims=True)
                        normalized = update/(xp.sqrt(v)+c['owner_muon_eps'])
                        update = normalized*(xp.sqrt(xp.sum(update*update))/xp.maximum(
                            xp.sqrt(xp.sum(normalized*normalized)), c['owner_muon_eps']))
                        next_warm['second_moment'] = v
                    flat = momentum.reshape(-1)
                    if quantized:
                        q, scale = _quantize(flat, c['owner_muon_state_block_size'], xp)
                        next_warm.update(momentum_q=q, momentum_scales=scale)
                    else:next_warm['momentum'] = flat
                    state['owner'][name] = next_warm
                    update = update*(-lr*.2*math.sqrt(max(master.shape)))
                    rewarm = state['rewarm']
                    if rewarm is not None:
                        remaining, length = rewarm
                        update = update*(1.-remaining/length)
                value = master*(1-lr*c['base_weight_decay'])+update
                require(bool(xp.all(xp.isfinite(value))), D.REFUSED_STATE)
                row['fp32_masters'][name] = value
                boundary('owner-optimizer-ready:'+str(key)+':'+name)
        return result

    def _array(self, value, shape):
        require(value.shape == shape and value.dtype == self.xp.float32 and
            bool(self.xp.all(self.xp.isfinite(value))), D.REFUSED_BINDING)
