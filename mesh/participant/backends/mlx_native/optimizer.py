"""Explicit main-recipe updates on NumPy (oracle) or MLX (native).

Rates/groups/precision/schedule come from an authenticated recipe descriptor,
not defaults from the research optimizer. State is name keyed and complete.
Muon math follows mesh.optim.muon; adapter AdamW follows
FederatedReLoRAAdamW._step_phases (epsilon BEFORE bias correction).
"""
from copy import deepcopy
from functools import lru_cache
import math

from mesh.runtime.fleet_formats.tensors import require
from mesh.wire import ids
from mesh.runtime.fleet_formats.tensors import pack


FIELDS = {'algorithm', 'lr', 'weight_decay', 'beta1', 'beta2', 'eps', 'momentum',
          'nesterov', 'ns_steps', 'units', 'moment_dtype', 'block_size'}


def validate_recipe(recipe, specs):
    from .projections import FORMAT
    require(type(recipe) is dict, 'complete accepted recipe required')
    v2 = recipe.get('version') == 'main-mlx-v2'
    require(set(recipe) == {'version', 'groups', 'clip_norm', 'router_ema',
            'schedule', 'sync'} | ({'projection'} if v2 else set()), 'complete accepted recipe required')
    require(recipe['version'] in ('main-mlx-v1', 'main-mlx-v2') and
            (not v2 or recipe['projection'] == FORMAT) and recipe['schedule'] == 'explicit-per-step',
            'unsupported recipe/schedule')
    # Fleet fold/install is an external safe-point operation, never a local
    # ReLoRA merge. The accepted sync descriptor is retained in checkpoints.
    require(type(recipe['sync']) is bytes and bool(recipe['sync']), 'accepted sync recipe binding required')
    require(type(recipe['groups']) is dict and set(recipe['groups']) == set(specs), 'optimizer inventory differs')
    require(type(recipe['clip_norm']) in (float, int) and math.isfinite(recipe['clip_norm']) and recipe['clip_norm'] > 0,
            'positive clip required')
    require(type(recipe['router_ema']) in (float, int) and 0 <= recipe['router_ema'] < 1, 'invalid router EMA')
    for n, g in recipe['groups'].items():
        validate_group(n, specs[n], g)


def validate_group(n, spec, g):
    require(type(g) is dict and set(g) == FIELDS, 'complete optimizer group required: ' + n)
    require(g['algorithm'] in ('adamw', 'adapter_adamw', 'scaled_muon', 'normuon'), 'unsupported optimizer: ' + n)
    require(all(type(g[k]) in (float, int) and math.isfinite(g[k]) for k in
                ('lr', 'weight_decay', 'beta1', 'beta2', 'eps', 'momentum')), 'nonfinite optimizer group')
    require(g['lr'] >= 0 and g['weight_decay'] >= 0 and g['eps'] > 0 and
            all(0 <= g[k] < 1 for k in ('beta1', 'beta2', 'momentum')), 'invalid optimizer scalars')
    require(type(g['nesterov']) is bool and type(g['ns_steps']) is int and g['ns_steps'] > 0 and
            type(g['block_size']) is int and g['block_size'] > 0, 'invalid optimizer controls')
    require(g['moment_dtype'] in ('fp32', 'int8', 'int8_bf16'), 'unsupported moment precision')
    if g['algorithm'] in ('scaled_muon', 'normuon'):
        units = g['units']
        require(len(spec.shape) == 2 and type(units) is tuple and bool(units), 'Muon needs explicit matrix units')
        require(units[0][0] == 0 and units[-1][1] == spec.shape[0] and
                all(type(a) is int and type(b) is int and b > a and
                    (i == 0 or a == units[i-1][1]) for i, (a, b) in enumerate(units)), 'Muon units do not cover rows')
        require(g['moment_dtype'] in ('fp32', 'int8'), 'Muon moment precision differs')
    else:
        require(g['units'] == () and g['moment_dtype'] in ('fp32', 'int8_bf16'), 'Adam moment layout differs')
        require(g['algorithm'] != 'adamw' or g['moment_dtype'] == 'fp32', 'trunk AdamW requires FP32 moments; bnb8bit needs an explicit export adapter')


def recipe_id(recipe):
    return ids.sha256(pack(recipe)).hex()


def _quantize(x, block, xp):
    flat = x.reshape(-1)
    length = flat.size
    padding = (-length) % block
    if padding:
        flat = xp.pad(flat, ((0, padding),))
    rows = flat.reshape(-1, block)
    peak = xp.max(xp.abs(rows), axis=-1)
    scale = xp.where(peak > 0, peak / 127., xp.ones_like(peak))
    q = xp.clip(xp.round(rows / scale[:, None]), -127, 127).astype(xp.int8)
    return q.reshape(-1)[:length].reshape(x.shape), scale


def _dequantize(q, scale, block, xp):
    flat = q.reshape(-1).astype(xp.float32)
    return (flat * xp.repeat(scale, block)[:flat.size]).reshape(q.shape)


def _quantize_rows(x, block, xp):
    rows = x.reshape(x.shape[0], -1)
    length = rows.shape[1]
    if length % block:
        rows = xp.pad(rows, ((0, 0), (0, (-length) % block)))
    blocked = rows.reshape(rows.shape[0], -1, block)
    peak = xp.max(xp.abs(blocked), axis=-1)
    scales = xp.where(peak > 0, peak/127., xp.ones_like(peak))
    q = xp.clip(xp.round(blocked/scales[..., None]), -127, 127).astype(xp.int8)
    return q.reshape(x.shape[0], -1)[:, :length].reshape(x.shape), scales


def _dequantize_rows(q, scales, block, xp):
    rows = q.reshape(q.shape[0], -1).astype(xp.float32)
    return (rows * xp.repeat(scales, block, axis=1)[:, :rows.shape[1]]).reshape(q.shape)


def _polar(x, steps, xp):
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = xp.swapaxes(x, -2, -1)
    x = x / (1.01 * xp.maximum(xp.sqrt(xp.sum(x*x)), 1e-7))
    for _ in range(steps):
        gram = x @ xp.swapaxes(x, -2, -1)
        correction = -4.7750 * gram + 2.0315 * (gram @ gram)
        x = 3.4445 * x + correction @ x
    return xp.swapaxes(x, -2, -1) if transposed else x


@lru_cache(None)
def _compiled_polar(steps, ns_dtype_name='fp32'):
    import mlx.core as mx
    if ns_dtype_name == 'fp32':
        return mx.compile(lambda x: _polar(x, steps, mx))
    ns_dtype = mx.float16 if ns_dtype_name == 'fp16' else mx.bfloat16
    def _polar_low(x):
        transposed = x.shape[-2] > x.shape[-1]
        if transposed:
            x = mx.swapaxes(x, -2, -1)
        x = (x / (1.01 * mx.maximum(mx.sqrt(mx.sum(x * x)), 1e-7))).astype(ns_dtype)
        for _ in range(steps):
            gram = x @ mx.swapaxes(x, -2, -1)
            correction = -4.7750 * gram + 2.0315 * (gram @ gram)
            x = 3.4445 * x + correction @ x
        x = x.astype(mx.float32)
        return mx.swapaxes(x, -2, -1) if transposed else x
    return mx.compile(_polar_low)


def _polar_batched(x, steps, xp, ns_dtype_name='fp32'):
    """Shape-batched quintic Newton-Schulz over [B, R, C] with FP32 Frobenius norm."""
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = xp.swapaxes(x, -2, -1)
    norms = xp.sqrt(xp.sum(x * x, axis=(-2, -1), keepdims=True))
    x = x / (1.01 * xp.maximum(norms, 1e-7))
    if xp.__name__ == 'mlx.core' and ns_dtype_name != 'fp32':
        ns_dtype = xp.float16 if ns_dtype_name == 'fp16' else xp.bfloat16
        x = x.astype(ns_dtype)
    for _ in range(steps):
        gram = x @ xp.swapaxes(x, -2, -1)
        correction = -4.7750 * gram + 2.0315 * (gram @ gram)
        x = 3.4445 * x + correction @ x
    if xp.__name__ == 'mlx.core' and ns_dtype_name != 'fp32':
        x = x.astype(xp.float32)
    return xp.swapaxes(x, -2, -1) if transposed else x


@lru_cache(None)
def _compiled_polar_batched(steps, ns_dtype_name='fp32'):
    import mlx.core as mx
    return mx.compile(lambda x: _polar_batched(x, steps, mx, ns_dtype_name))


class MainOptimizer:
    def __init__(self, recipe, specs, *, xp, fused_adamw=False, compiled_muon=False, fused_clip=False,
                 emit_price_boundaries=False, muon_ns_dtype='fp32', batched_muon=False):
        validate_recipe(recipe, specs)
        require(muon_ns_dtype in ('fp32', 'fp16', 'bf16'), 'unsupported muon_ns_dtype')
        self.recipe, self.specs, self.xp = deepcopy(recipe), dict(specs), xp
        self.recipe_id = recipe_id(recipe)
        self.fused_adamw = bool(fused_adamw)
        self.compiled_muon = bool(compiled_muon)
        self.fused_clip = bool(fused_clip)
        self.emit_price_boundaries = bool(emit_price_boundaries)
        self.muon_ns_dtype = muon_ns_dtype
        self.batched_muon = bool(batched_muon)

    def validate_state(self, params, state):
        xp = self.xp
        require(set(params) == set(state) == set(self.specs), 'optimizer state inventory differs')
        for n, p in params.items():
            g, s = self.recipe['groups'][n], state[n]
            muon = g['algorithm'] in ('scaled_muon', 'normuon')
            adapter = g['algorithm'] == 'adapter_adamw'
            fields = {'m', 'step'} | ({'v'} if not muon or g['algorithm'] == 'normuon' else set())
            if g['moment_dtype'] != 'fp32':
                fields.add('scales')
            require(set(s) == fields, 'optimizer warm fields differ: ' + n)
            require(tuple(s['step'].shape) == ((p.shape[0],) if adapter else ()) and
                    s['step'].dtype in (xp.int32, xp.int64) and bool(xp.all(s['step'] >= 0)), 'optimizer counters differ')
            require(tuple(s['m'].shape) == tuple(p.shape) and s['m'].dtype ==
                    (xp.float32 if g['moment_dtype'] == 'fp32' else xp.int8), 'optimizer first moment differs')
            if 'v' in s:
                shape = (p.shape[0], 1) if g['algorithm'] == 'normuon' else p.shape
                dtype = xp.bfloat16 if g['moment_dtype'] == 'int8_bf16' else xp.float32
                require(tuple(s['v'].shape) == tuple(shape) and s['v'].dtype == dtype, 'optimizer second moment differs')
            if 'scales' in s:
                if muon:
                    lengths = [((b-a)*p.shape[1]+g['block_size']-1)//g['block_size'] for a, b in g['units']]
                    require(type(s['scales']) is tuple and len(s['scales']) == len(lengths) and
                            all(tuple(v.shape) == (length,) and v.dtype == xp.float32
                                for v, length in zip(s['scales'], lengths, strict=True)), 'Muon quantization units differ')
                else:
                    require(tuple(s['scales'].shape) == (p.shape[0], (p.size//p.shape[0]+g['block_size']-1)//g['block_size']) and
                            s['scales'].dtype == xp.float32, 'Adam quantization blocks differ')

    def fresh(self, params):
        """Only for an explicitly authorized fresh init or smoke, never restore."""
        xp, state = self.xp, {}
        for n, p in params.items():
            g = self.recipe['groups'][n]
            adapter = g['algorithm'] == 'adapter_adamw'
            m = xp.zeros_like(p)
            row = dict(step=xp.zeros((p.shape[0],) if adapter else (), dtype=xp.int32))
            if g['algorithm'] in ('scaled_muon', 'normuon'):
                if g['moment_dtype'] == 'int8':
                    row['m'] = m.astype(xp.int8)
                    row['scales'] = tuple(xp.ones(((b-a)*p.shape[1] + g['block_size']-1)//g['block_size'], dtype=xp.float32)
                                          for a, b in g['units'])
                else:
                    row['m'] = m
                if g['algorithm'] == 'normuon':
                    row['v'] = xp.zeros((p.shape[0], 1), dtype=xp.float32)
            else:
                if g['moment_dtype'] == 'int8_bf16':
                    row['m'], row['scales'] = _quantize_rows(m, g['block_size'], xp)
                    row['v'] = m.astype(xp.bfloat16)
                else:
                    row.update(m=m, v=xp.zeros_like(p))
            state[n] = row
        return state

    def update(self, params, grads, state, *, active, rates, boundary=lambda _: None, evaluate=None,
               canonical_faa=False, consume_gradients=False):
        """Transactional result; committed parameter/state inputs never change.

        rates is the supervisor's accepted scheduled LR per tensor for THIS
        step. Rewarm/multipliers must already be applied there. No ambient env.
        consume_gradients permits releasing entries of an exclusively owned
        *candidate* window after evaluation. It requires a materializer; never
        pass a committed accumulation window or a caller's shared dictionary.
        """
        xp = self.xp
        require(not consume_gradients or evaluate is not None, 'gradient consumption needs evaluated candidates')
        require(set(params) == set(grads) == set(state) == set(rates) == set(self.specs), 'optimizer step inventory differs')
        require(all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in rates.values()), 'invalid scheduled rates')
        frozen = {}
        if canonical_faa:
            from mesh.runtime.fleet_native_faa_backward import specs
            frozen = specs()
            require(frozen.keys() <= params.keys(), 'canonical FAA optimizer inventory differs')
            measured = sum(xp.sum(grads[n]*grads[n]) for n in frozen)
            require(bool(xp.isfinite(measured)), 'nonfinite canonical FAA gradient norm')
        # Adapter clipping is a separate lane in main. Trunk clip does not
        # silently include the independently managed adapter gradients.
        if self.emit_price_boundaries:
            boundary('price:clip-start')
        norms = {}
        if self.fused_clip and xp.__name__ == 'mlx.core':
            finite = []
            for adapter in (False, True):
                terms = [xp.sum(g*g) for n, g in grads.items()
                         if n not in frozen and (self.recipe['groups'][n]['algorithm'] == 'adapter_adamw') == adapter]
                sq = sum(terms) if terms else xp.array(0., dtype=xp.float32)
                finite.append(xp.isfinite(sq))
                norms[adapter] = xp.minimum(1., self.recipe['clip_norm'] / (xp.sqrt(sq) + 1e-6))
            # Submit the independent clipping lanes together. Keep both
            # left-fold reductions and each lane's round points unchanged.
            xp.eval(finite, norms)
            require(all(bool(value) for value in finite), 'nonfinite gradient norm')
        else:
            for adapter in (False, True):
                terms = [xp.sum(g*g) for n, g in grads.items()
                         if n not in frozen and (self.recipe['groups'][n]['algorithm'] == 'adapter_adamw') == adapter]
                sq = sum(terms) if terms else xp.array(0., dtype=xp.float32)
                require(bool(xp.isfinite(sq)), 'nonfinite gradient norm')
                norms[adapter] = xp.minimum(1., self.recipe['clip_norm'] / (xp.sqrt(sq) + 1e-6))
        if self.emit_price_boundaries:
            boundary('price:clip-ready')
        out, warm = {}, {}
        batched_muon_cache = {}
        if self.batched_muon:
            # Shape-batch all scaled_muon / normuon units across layers by (rows, cols, ns_steps)
            # to turn 400-600 sequential per-head NS launches into ~5 batched matmuls while
            # keeping parameter update order and boundary emission identical to sequential mode.
            buckets = {}
            for n, p in params.items():
                if n in frozen:
                    continue
                g = self.recipe['groups'][n]
                if g['algorithm'] not in ('scaled_muon', 'normuon'):
                    continue
                require(tuple(p.shape) == self.specs[n].shape and tuple(grads[n].shape) == tuple(p.shape), 'optimizer shape differs')
                cols = p.shape[1]
                for i, (a, b) in enumerate(g['units']):
                    buckets.setdefault((b - a, cols, g['ns_steps']), []).append((n, i, a, b))
            max_batch_elems = 32 * 1024 * 1024
            for (rows, cols, ns_steps), items in buckets.items():
                chunk_size = max(1, max_batch_elems // max(1, rows * cols))
                for c0 in range(0, len(items), chunk_size):
                    chunk = items[c0 : c0 + chunk_size]
                    dirs = []
                    m_stored = []
                    for n, i, a, b in chunk:
                        g, old = self.recipe['groups'][n], state[n]
                        grad_slice = grads[n][a:b] * norms[False]
                        m = old['m'][a:b]
                        if g['moment_dtype'] == 'int8':
                            m = _dequantize(m, old['scales'][i], g['block_size'], xp)
                        m = m * g['momentum'] + grad_slice
                        direction = grad_slice + g['momentum'] * m if g['nesterov'] else m
                        dirs.append(direction)
                        if g['moment_dtype'] == 'int8':
                            m_stored.append(_quantize(m, g['block_size'], xp))
                        else:
                            m_stored.append((m, None))
                    dir_batch = xp.stack(dirs, axis=0)
                    u_batch = (_compiled_polar_batched(ns_steps, self.muon_ns_dtype)(dir_batch)
                               if xp.__name__ == 'mlx.core'
                               else _polar_batched(dir_batch, ns_steps, xp, self.muon_ns_dtype))
                    if evaluate is not None and xp.__name__ == 'mlx.core':
                        xp.eval(u_batch, *[x for pair in m_stored for x in pair if x is not None])
                    for k_idx, (n, i, _a, _b) in enumerate(chunk):
                        batched_muon_cache[(n, i)] = (u_batch[k_idx], m_stored[k_idx])

        for n, p in params.items():
            boundary('optimizer:' + n)
            g, old, lr = self.recipe['groups'][n], state[n], rates[n]
            require(tuple(p.shape) == self.specs[n].shape and tuple(grads[n].shape) == tuple(p.shape), 'optimizer shape differs')
            if n in frozen:
                out[n], warm[n] = p, old
                continue
            adapter = g['algorithm'] == 'adapter_adamw'
            grad = grads[n] * norms[adapter]
            row = dict(old)
            if g['algorithm'] in ('scaled_muon', 'normuon'):
                pieces, ms, scales, vs = [], [], [], []
                for i, (a, b) in enumerate(g['units']):
                    cached = batched_muon_cache.pop((n, i), None)
                    if cached is not None:
                        u, (m_val, scale_val) = cached
                    else:
                        m = old['m'][a:b]
                        if g['moment_dtype'] == 'int8':
                            m = _dequantize(m, old['scales'][i], g['block_size'], xp)
                        m = m * g['momentum'] + grad[a:b]
                        direction = grad[a:b] + g['momentum'] * m if g['nesterov'] else m
                        u = (_compiled_polar(g['ns_steps'], self.muon_ns_dtype)(direction)
                             if (self.compiled_muon or self.muon_ns_dtype != 'fp32') and xp.__name__ == 'mlx.core'
                             else _polar(direction, g['ns_steps'], xp))
                        if g['moment_dtype'] == 'int8':
                            m_val, scale_val = _quantize(m, g['block_size'], xp)
                        else:
                            m_val, scale_val = m, None
                    if g['algorithm'] == 'normuon':
                        v = old['v'][a:b] * g['beta2'] + (1-g['beta2']) * xp.mean(u*u, axis=-1, keepdims=True)
                        normalized = u / (xp.sqrt(v) + g['eps'])
                        normalized = normalized * (xp.sqrt(xp.sum(u*u)) /
                            xp.maximum(xp.sqrt(xp.sum(normalized*normalized)), g['eps']))
                        u = normalized
                        vs.append(v)
                    pieces.append(p[a:b] - lr * (0.2 * math.sqrt(max(b-a, p.shape[1])) * u + g['weight_decay'] * p[a:b]))
                    if scale_val is not None:
                        scales.append(scale_val)
                    ms.append(m_val)
                out[n] = xp.concatenate(pieces, axis=0)
                row.update(m=xp.concatenate(ms, axis=0), step=old['step'] + 1)
                if scales:
                    row['scales'] = tuple(scales)
                if vs:
                    row['v'] = xp.concatenate(vs, axis=0)
            else:
                m = old['m']
                if g['moment_dtype'] == 'int8_bf16':
                    m = _dequantize_rows(m, old['scales'], g['block_size'], xp)
                m = g['beta1'] * m + (1-g['beta1']) * grad
                v = g['beta2'] * old['v'].astype(xp.float32) + (1-g['beta2']) * grad*grad
                if adapter:
                    require(n in active and tuple(active[n].shape) == (p.shape[0],), 'explicit adapter activity missing')
                    mask = active[n]
                    step = old['step'] + mask.astype(xp.int32)
                    shape = (-1,) + (1,) * (p.ndim-1)
                    bc1, bc2 = (1 - g[k] ** xp.maximum(step, 1).astype(xp.float32) for k in ('beta1', 'beta2'))
                    # Main adapter moments decay on all rows. Only parameter
                    # writes and row counters are masked; do not use research
                    # MaskedAdamW's different inactive-moment semantics.
                    delta = (lr * xp.sqrt(bc2) / bc1).reshape(shape) * m / (xp.sqrt(v) + g['eps'])
                    out[n] = xp.where(mask.reshape(shape), p * (1-lr*g['weight_decay']) - delta, p)
                else:
                    step = old['step'] + 1
                    bc1, bc2 = (1 - g[k] ** step.astype(xp.float32) for k in ('beta1', 'beta2'))
                    out[n] = p*(1-lr*g['weight_decay']) - lr*(m/bc1)/(xp.sqrt(v/bc2) + g['eps'])
                if (self.fused_adamw and xp.__name__ == 'mlx.core' and g['moment_dtype'] == 'fp32'
                        and all(value.dtype == xp.float32 for value in (p, grad, old['m'], old['v']))):
                    from .adamw_metal import candidate
                    out[n], m, v = candidate(p, grads[n] if self.fused_clip else grad, old, g, lr,
                        active[n] if adapter else xp.array(True), bc1, bc2, adapter=adapter,
                        clip=norms[adapter] if self.fused_clip else None)
                row.update(m=m, v=v, step=step)
                if g['moment_dtype'] == 'int8_bf16':
                    row['m'], row['scales'] = _quantize_rows(m, g['block_size'], xp)
                    row['v'] = v.astype(xp.bfloat16)
            warm[n] = row
            # MLX is lazy. Retaining every parameter's NS/Adam intermediates
            # until the final transaction evaluation can exceed the UMA cap.
            # Materialize independent candidates without publishing any input.
            if evaluate is not None:
                evaluate(out[n], row)
                boundary('optimizer-ready:' + n)
            if consume_gradients:
                del grads[n]
        return out, warm
