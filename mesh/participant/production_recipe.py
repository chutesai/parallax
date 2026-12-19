"""Device-free common optimizer export for Spark and Mac production mounts.

The caller supplies the actual main descriptor, scheduled rates and original
codec/sync preimages. This prepares content for offline signing; it grants no
qualification. Runtime consumers require the authenticated RunObject's CIDs
and the live class policy. No smoke recipe or optimizer default is consulted.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

from mesh.control import schema as S
from mesh.runtime.capability import accum_for
from mesh.runtime.fleet_formats.tensors import pack, unpack, require
from mesh.wire import cbor, ids
from .backends.mlx_native import frozen
from .backends.mlx_native.optimizer import validate_recipe

PROFILE = 'main-adamw-fp32-export-v1'
DOCUMENT_RULE = 'member-bound-context;pooled-router;productive-weighted-ce-msa-v1'
NORMALIZATION = 'equal-microbatch-means-v1'


def _component(kind, payload):
    return cbor.encode(dict(v=1, kind=kind, digest=ids.sha256(payload), payload=payload))


def _payload(kind, raw):
    require(type(raw) is bytes, 'original component bytes required')
    body = cbor.decode(raw)
    require(type(body) is dict and {'v', 'kind', 'digest', 'payload'} <= set(body)
            and set(body) <= {'v', 'kind', 'digest', 'payload', 'provenance'}
            and ('provenance' not in body or type(body['provenance']) is str and len(body['provenance']) <= 4096)
            and type(body['v']) is int and body['v'] == 1 and body['kind'] == kind
            and type(body['payload']) is bytes and bool(body['payload'])
            and body['digest'] == ids.sha256(body['payload']), 'complete component payload required')
    return body['payload']


def recommended_recipe(*, sync_cid):
    """Unsigned proposal: main's explicit AdamW settings, never auto-adopted.

    Main CLI defaults: lr3e-4, wd.1, beta(.9,.999), eps1e-8; adapters
    retain main's separate epsilon placement, zero decay and FP32 moments.
    Actual scheduled rates must still be exported, not inferred from this LR.
    """
    require(ids.is_cid(sync_cid), 'original sync CID required')
    groups = {}
    for n, (family, _) in frozen.optimizer_partition(frozen.parameter_specs(), scope='hidden', head_group_size=1).items():
        adapter = family == 'adapter'
        groups[n] = dict(algorithm='adapter_adamw' if adapter else 'adamw',
            lr=3e-4, weight_decay=0. if adapter else .1, beta1=.9, beta2=.999,
            eps=1e-8, momentum=0., nesterov=False, ns_steps=1, units=(),
            moment_dtype='fp32', block_size=2048)
    return dict(version='main-mlx-v1', groups=groups, clip_norm=1., router_ema=.9,
                schedule='explicit-per-step', sync=sync_cid)


def _check_native(recipe):
    validate_recipe(recipe, frozen.parameter_specs())
    partition = frozen.optimizer_partition(frozen.parameter_specs(), scope='hidden', head_group_size=1)
    for name, group in recipe['groups'].items():
        require(group['algorithm'] == ('adapter_adamw' if partition[name][0] == 'adapter' else 'adamw')
                and group['moment_dtype'] == 'fp32' and group['units'] == (),
                'common export supports explicit main FP32 AdamW only')


def export_components(*, recipe, rates, codec_body, sync_body):
    """Compress repeated main parameter groups without losing any scalar bits.

    rates is the actual main schedule: {optimizer_step: {native_name: rate}}.
    Every supplied step must cover every parameter; absent steps later refuse.
    The same exported bytes and schedule are consumed on both classes.
    """
    _check_native(recipe)
    _payload('codec', codec_body)
    _payload('sync', sync_body)
    require(recipe['sync'] == ids.cid(sync_body), 'native sync differs from original sync component')
    require(type(rates) is dict and bool(rates), 'explicit main scheduled rates required')
    groups = sorted({pack(g) for g in recipe['groups'].values()})
    ordinals = {raw: i for i, raw in enumerate(groups)}
    names = sorted(recipe['groups'])
    assignments = [dict(name=n, group=ordinals[pack(recipe['groups'][n])]) for n in names]
    schedule = []
    for step, values in sorted(rates.items()):
        require(type(step) is int and 0 <= step < 1 << 64 and type(values) is dict
                and set(values) == set(names), 'complete nonnegative main schedule step required')
        by_name = []
        for name in names:
            rate = values[name]
            require(type(rate) in (int, float) and math.isfinite(rate) and rate >= 0, 'invalid main scheduled rate')
            by_name.append(cbor.f64be(float(rate)))
        unique = sorted(set(by_name))
        positions = {raw: i for i, raw in enumerate(unique)}
        schedule.append(dict(step=step, rates=unique, parameter_rates=[positions[raw] for raw in by_name]))
    payload = cbor.encode(dict(v=1, profile=PROFILE, groups=groups, parameters=assignments,
        clip_norm=cbor.f64be(float(recipe['clip_norm'])), router_ema=cbor.f64be(float(recipe['router_ema'])),
        schedule=schedule, document_rule=DOCUMENT_RULE, normalization=NORMALIZATION,
        codec_cid=ids.cid(codec_body), sync_cid=ids.cid(sync_body)))
    require(len(payload) <= 192 << 10, 'optimizer export exceeds closure component bound')
    return dict(optimizer=_component('optimizer', payload), codec=codec_body, sync=sync_body)


@dataclass(frozen=True)
class CommonRecipe:
    native: dict
    schedule: dict
    document_cid: bytes
    shape_cid: bytes
    capability_limits: bytes

    def rates(self, step):
        require(type(step) is int and step in self.schedule, 'main schedule step is not exported')
        return dict(self.schedule[step])

    def for_class(self, policy, capacity_class):
        require(policy.execution_profile == 'production'
                and policy.shape_cid == self.shape_cid and policy.capability_limits == self.capability_limits,
                'production class policy differs from the recipe RunObject')
        count = accum_for(policy, capacity_class)  # rechecks the actual live accepted policy
        require(type(count) is int and count > 0, 'sealed class accumulation required')
        return deepcopy(self.native), count


def read_common_recipe(run_object, recipe_raw):
    """Caller obtains run_object from its authenticated accepted cut."""
    S.RUN_OBJECTS.validate(run_object)
    require(type(recipe_raw) is bytes and ids.cid(recipe_raw) == run_object['model']['recipe_cid'],
            'original training recipe CID differs from RunObject')
    document = cbor.decode(recipe_raw)
    S.validate_production_model_document('training-recipe', document, run_object)
    payload = _payload('optimizer', document['optimizer_body'])
    row = cbor.decode(payload)
    require(type(row) is dict and set(row) == {'v', 'profile', 'groups', 'parameters', 'clip_norm',
        'router_ema', 'schedule', 'document_rule', 'normalization', 'codec_cid', 'sync_cid'}
        and type(row['v']) is int and row['v'] == 1 and row['profile'] == PROFILE
        and row['document_rule'] == DOCUMENT_RULE and row['normalization'] == NORMALIZATION,
        'unsupported common optimizer export')
    for kind in ('codec', 'sync'):
        _payload(kind, document[kind + '_body'])
        require(row[kind + '_cid'] == document[kind + '_cid'], 'optimizer component binding differs')
    require(type(row['groups']) is list and bool(row['groups']) and row['groups'] == sorted(set(row['groups'])),
            'unique ordered optimizer groups required')
    groups = [unpack(raw) for raw in row['groups']]
    parameters = row['parameters']
    require(type(parameters) is list and all(type(p) is dict and set(p) == {'name', 'group'}
        and type(p['name']) is str and type(p['group']) is int and 0 <= p['group'] < len(groups)
        for p in parameters), 'optimizer parameter mapping differs')
    require([p['name'] for p in parameters] == sorted(frozen.parameter_specs()), 'optimizer inventory differs')
    require({p['group'] for p in parameters} == set(range(len(groups))), 'unused optimizer group')
    native = dict(version='main-mlx-v1', groups={p['name']: deepcopy(groups[p['group']]) for p in parameters},
        clip_norm=cbor.from_f64be(row['clip_norm']), router_ema=cbor.from_f64be(row['router_ema']),
        schedule='explicit-per-step', sync=row['sync_cid'])
    _check_native(native)
    require(type(row['schedule']) is list and bool(row['schedule']), 'explicit main schedule required')
    schedule = {}
    previous = -1
    for item in row['schedule']:
        require(type(item) is dict and set(item) == {'step', 'rates', 'parameter_rates'} and type(item['step']) is int
            and previous < item['step'] < 1 << 64 and type(item['rates']) is list
            and bool(item['rates']) and item['rates'] == sorted(set(item['rates']))
            and type(item['parameter_rates']) is list and len(item['parameter_rates']) == len(parameters)
            and all(type(i) is int and 0 <= i < len(item['rates']) for i in item['parameter_rates']),
            'ordered complete schedule required')
        previous = item['step']
        values = [cbor.from_f64be(raw) for raw in item['rates']]
        require(all(math.isfinite(v) and v >= 0 for v in values), 'invalid scheduled rate')
        schedule[previous] = {p['name']: values[i] for p, i in zip(parameters, item['parameter_rates'])}
    return CommonRecipe(native, schedule, ids.cid(recipe_raw), document['shape_cid'], run_object['capability_limits'])


def spark_adamw_kwargs(native, names, *, step_rates):
    """Constructor args for main's Torch AdamW; no Torch/device import."""
    _check_native(native)
    require(bool(names) and len(names) == len(set(names)), 'exact trunk parameter names required')
    selected = [native['groups'][name] for name in names]
    first = selected[0]
    require(all(g == first and g['algorithm'] == 'adamw' for g in selected), 'split distinct main optimizer groups')
    lr = step_rates[names[0]]
    require(type(lr) in (int, float) and math.isfinite(lr) and lr >= 0
            and all(step_rates[n] == lr for n in names), 'main group schedule differs')
    return dict(lr=lr, weight_decay=first['weight_decay'], betas=(first['beta1'], first['beta2']),
                eps=first['eps'], amsgrad=False, foreach=False, fused=False)


def capture_main_optimizer(*, trunk_optimizer, named_parameters, adapter_config,
                           clip_norm, router_ema, sync_cid):
    """Export actual main Torch groups under canonical native names, no defaults.

    SW02 supplies the original model's canonical name mapping. Parameters and
    warm moments must be FP32. Unsupported bnb/Muon/foreach/fused variants
    refuse rather than being silently translated to the proposed profile.
    """
    cls = type(trunk_optimizer)
    require(cls.__module__ == 'torch.optim.adamw' and cls.__name__ == 'AdamW',
            'main explicit Torch AdamW required')
    specs = frozen.parameter_specs()
    partition = frozen.optimizer_partition(specs, scope='hidden', head_group_size=1)
    trunk_names = {n for n in specs if partition[n][0] != 'adapter'}
    require(type(named_parameters) is dict and set(named_parameters) == trunk_names,
            'complete canonical main trunk mapping required')
    reverse = {id(p): n for n, p in named_parameters.items()}
    require(len(reverse) == len(named_parameters), 'tied main parameter appears more than once')
    groups = {}
    for group in trunk_optimizer.param_groups:
        require(all(group.get(k, False) is False for k in ('amsgrad', 'maximize', 'capturable', 'differentiable'))
                and group.get('foreach') is False and group.get('fused') is False,
                'unsupported main AdamW execution policy')
        for parameter in group['params']:
            require(id(parameter) in reverse and str(parameter.dtype) == 'torch.float32',
                    'unmapped/non-FP32 main parameter')
            name = reverse[id(parameter)]
            require(name not in groups and tuple(parameter.shape) == specs[name].shape,
                    'main parameter repeated or shape differs')
            state = trunk_optimizer.state.get(parameter, {})
            require(all(str(state[k].dtype) == 'torch.float32' for k in ('exp_avg', 'exp_avg_sq') if k in state),
                    'main moments are not FP32')
            groups[name] = dict(algorithm='adamw', lr=group['lr'], weight_decay=group['weight_decay'],
                beta1=group['betas'][0], beta2=group['betas'][1], eps=group['eps'], momentum=0.,
                nesterov=False, ns_steps=1, units=(), moment_dtype='fp32', block_size=2048)
    require(set(groups) == trunk_names, 'main optimizer omits canonical parameters')
    require(adapter_config.adapter_optimizer == 'adamw' and adapter_config.adapter_adamw_moment_dtype == 'fp32'
            and adapter_config.max_grad_norm == clip_norm,
            'main adapter optimizer/moment precision/clipping differs')
    require(bool(groups) and len({g['lr'] for g in groups.values()}) == 1,
            'explicit adapter LR source required for heterogeneous trunk rates')
    base_rate = next(iter(groups.values()))['lr']
    for name in set(specs) - trunk_names:
        groups[name] = dict(algorithm='adapter_adamw', lr=base_rate * adapter_config.learning_rate_multiplier,
            weight_decay=adapter_config.adapter_weight_decay, beta1=adapter_config.beta1,
            beta2=adapter_config.beta2, eps=adapter_config.eps, momentum=0., nesterov=False,
            ns_steps=1, units=(), moment_dtype='fp32', block_size=2048)
    recipe = dict(version='main-mlx-v1', groups=groups, clip_norm=clip_norm, router_ema=router_ema,
                  schedule='explicit-per-step', sync=sync_cid)
    _check_native(recipe)
    return recipe
