"""Signed native Lambda schedule using the ordinary main trainer's LR host.

This source selects live calculation, never a finite table or a step-derived
clock. It is an immutable export member before signing; no constructor here
qualifies hardware, issues a grant, or supplies a missing TrainerMounts chain.
The exact original clock, latch, join ramp and per-step cache are checkpointed.
"""
from copy import deepcopy
from dataclasses import asdict
import math
from types import SimpleNamespace

from mesh.control import schema as S
from mesh.control import native_lr_schedule as _lr_sched
from mesh.runtime import lambda_lr
from mesh.runtime.main_schedule import (_GlobalTokenClock, _LrEpochLatch, _TokenLrSchedule,
    scheduled_lr_for_completed_step)
from mesh.runtime.fleet_formats.tensors import pack
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


KIND = 'native-main-lambda-schedule-v1'
KIND_V2 = 'native-main-lambda-schedule-v2'
KINDS = (KIND, KIND_V2)
MAX_STATE_BYTES = 4 << 20
ARGS = frozenset(('lr', 'warmup', 'warmup_anchor_step', 'start_step'))
CLOCK = frozenset(('_max_seen', '_returned_max', '_returned_provisional', '_per_step',
                   '_available', '_fallback_warnings'))
LATCH = frozenset(('_pairs', '_supported', '_per_step', '_last_step', '_fallback_warnings'))
CACHED = frozenset(('_lambda_lr_per_step', '_lambda_last_lr', '_lambda_last_base_lr'))


def uint(n):
    return type(n) is int and 0 <= n <= (1 << 64)-1


def finite(n):
    return type(n) is float and math.isfinite(n) and n >= 0


def _schedule_params(run_schedule=None):
    if run_schedule is None:
        return {
            'peak_lr': lambda_lr.PEAK,
            'warmup_tokens': lambda_lr.WARMUP_END,
            'stepdowns': tuple(zip(lambda_lr.LADDER, (v / lambda_lr.PEAK for v in lambda_lr.RUNG_VALUES[1:]))),
            'marks': lambda_lr.MARKS,
            'multipliers': None,
        }
    return _lr_sched.to_runtime_params(run_schedule)


def config(*, warmup, warmup_anchor_step, start_step, join_ramp_steps, multipliers, run_schedule=None):
    """Explicit authoring input, driven by signed run_schedule when present."""
    params = _schedule_params(run_schedule)
    anneal_shape = params.get('anneal_shape', '')
    if anneal_shape:
        tok_sched = _TokenLrSchedule(
            params['stepdowns'],
            params['anneal_start_tokens'],
            params['anneal_end_tokens'],
            anneal_shape,
            params['anneal_min_ratio'],
            0.,
            spec=_lr_sched.FINE3_WSD_1SQRT_SPEC,
            warmup_tokens=params['warmup_tokens'],
            scale_floor=False,
            preflight_scratch=False,
        )
    else:
        tok_sched = _TokenLrSchedule(
            params['stepdowns'],
            0, 0, 'none', 0., 0., spec=lambda_lr.SPEC, warmup_tokens=params['warmup_tokens'],
            scale_floor=True, preflight_scratch=False)
    return dict(args=dict(lr=params['peak_lr'], warmup=warmup, warmup_anchor_step=warmup_anchor_step,
        start_step=start_step), join_ramp_steps=join_ramp_steps, multipliers=deepcopy(multipliers),
        token_schedule=asdict(tok_sched))


def validate_config(value, *, run_schedule=None):
    require(type(value) is dict and set(value) == {'args', 'join_ramp_steps', 'multipliers', 'token_schedule'},
            D.REFUSED_POLICY)
    params = _schedule_params(run_schedule)
    a = value['args']
    require(type(a) is dict and set(a) == ARGS and a['lr'] == params['peak_lr'] and type(a['lr']) is float
        and all(uint(a[k]) for k in ARGS-{'lr'}) and a['warmup'] > 0 and
        uint(value['join_ramp_steps']), D.REFUSED_POLICY)
    canonical = config(warmup=a['warmup'], warmup_anchor_step=a['warmup_anchor_step'], start_step=a['start_step'],
        join_ramp_steps=value['join_ramp_steps'], multipliers=value['multipliers'], run_schedule=run_schedule)
    require(pack(value['token_schedule']) == pack(canonical['token_schedule']), D.REFUSED_POLICY,
            'native schedule disagrees with the signed token schedule policy')
    m = value['multipliers']
    require(type(m) is dict and m and all(type(n) is str and n and finite(v) for n, v in m.items()),
            D.REFUSED_POLICY)
    return deepcopy(value)


class NativeSchedule:
    def __init__(self, source, *, run, capacity_class):
        require(type(source) is dict and source.get('kind') in KINDS, D.REFUSED_BINDING)
        grouped = source['kind'] == KIND_V2
        require(set(source) == {'v', 'kind', 'binding', 'capacity_class',
            'recipe_cid', 'config', 'state'} | ({'optimizer'} if grouped else set()) and
            type(source['v']) is int and source['v'] == (2 if grouped else 1)
            and source['binding'] == S.binding_of(run)
            and source['recipe_cid'] == run['model']['recipe_cid']
            and source['capacity_class'] == capacity_class in S.PRODUCTION_CLASSES, D.REFUSED_BINDING)
        self.source = deepcopy({k:v for k,v in source.items() if k != 'state'})
        self._replay = None
        self._run_schedule = deepcopy(_lr_sched.optional(run))
        self.config = validate_config(source['config'], run_schedule=self._run_schedule)
        if capacity_class == 'spark-gb10-128':
            if self._run_schedule is None:
                require(self.config['multipliers'] == {'base': 1.}, D.REFUSED_POLICY)
            else:
                expected_mults = _lr_sched.to_runtime_params(self._run_schedule)['multipliers']
                require(self.config['multipliers'] == expected_mults, D.REFUSED_POLICY)
        elif self._run_schedule is not None:
            expected_mults = _lr_sched.to_runtime_params(self._run_schedule)['multipliers']
            require(
                all(
                    self.config['multipliers'].get(k) == v
                    for k, v in expected_mults.items()
                    if k in self.config['multipliers']
                ),
                D.REFUSED_POLICY,
            )
        if grouped:
            from mesh.runtime.fleet_native_optimizer import controller
            require(capacity_class == 'spark-gb10-128', D.REFUSED_POLICY)
            controller(source['optimizer'])
        self._restore(source['state'])

    def _expected_marks(self):
        ts = self.config['token_schedule']
        return (int(ts['warmup_tokens']), *(int(t) for t, _ in ts['stepdowns']))

    def _reconstructed_run(self):
        run = dict(self.source['binding'], model=dict(recipe_cid=self.source['recipe_cid']))
        if self._run_schedule is not None:
            run['native_lr_schedule'] = deepcopy(self._run_schedule)
        return run

    def _restore(self, state):
        require(type(state) is dict and set(state) == {'clock', 'committed', 'latch', 'cached'}
            and len(pack(state)) <= MAX_STATE_BYTES, D.REFUSED_BINDING)
        clock, latch, cached = state['clock'], state['latch'], state['cached']
        require(type(clock) is dict and set(clock) == CLOCK and type(latch) is dict and set(latch) == LATCH
            and type(cached) is dict and set(cached) <= CACHED, D.REFUSED_BINDING)
        require((clock['_max_seen'] is None or uint(clock['_max_seen'])) and uint(clock['_returned_max'])
            and clock['_returned_provisional'] is False and uint(clock['_fallback_warnings'])
            and type(clock['_per_step']) is dict and type(clock['_available']) is dict
            and len(clock['_per_step']) <= _GlobalTokenClock._CACHE_STEPS
            and clock['_per_step'].keys() == clock['_available'].keys()
            and all(uint(k) and uint(v) and v <= clock['_returned_max']
                    and clock['_available'][k] is True for k,v in clock['_per_step'].items()), D.REFUSED_STATE)
        require(type(latch['_pairs']) is dict and type(latch['_supported']) is bool and
            type(latch['_per_step']) is dict and len(latch['_per_step']) <= _LrEpochLatch._CACHE_STEPS
            and uint(latch['_last_step']) and uint(latch['_fallback_warnings'])
            and all(t in self._expected_marks() and uint(s) and s <= latch['_last_step']
                    for t,s in latch['_pairs'].items()), D.REFUSED_STATE)
        for step, pairs in latch['_per_step'].items():
            require(uint(step) and step <= latch['_last_step'] and type(pairs) is tuple
                and all(type(p) is tuple and len(p) == 2 and uint(p[0]) and p[0] in latch['_pairs']
                    and uint(p[1]) and latch['_pairs'][p[0]] == p[1] and p[1] <= step for p in pairs),
                D.REFUSED_STATE)
            require(pairs == tuple(sorted(set(pairs))),D.REFUSED_STATE)
        require(type(cached.get('_lambda_lr_per_step', {})) is dict and
            len(cached.get('_lambda_lr_per_step', {})) <= _GlobalTokenClock._CACHE_STEPS and
            all(uint(k) and k <= latch['_last_step'] and k in clock['_per_step'] and finite(v)
                for k,v in cached.get('_lambda_lr_per_step', {}).items()) and
            all(finite(v) for k,v in cached.items() if k != '_lambda_lr_per_step'), D.REFUSED_STATE)
        self.clock, self.latch = _GlobalTokenClock(), _LrEpochLatch()
        self.clock.bind_committed()
        committed = state['committed']
        if committed is None:
            require(clock['_max_seen'] is None and clock['_returned_max'] == 0 and not clock['_per_step']
                and not latch['_pairs'] and not latch['_per_step'] and latch['_last_step'] == 0 and not cached,
                D.REFUSED_STATE)
        else:
            require(type(committed) is dict and uint(committed.get('clock_seq')) and uint(committed.get('served'))
                and clock['_max_seen'] == committed['served'] >= clock['_returned_max']
                and all(t <= committed['served'] for t in latch['_pairs']), D.REFUSED_STATE)
            self.clock.observe_committed(deepcopy(committed))
        self.clock.__dict__.update(deepcopy(clock))
        self.latch.__dict__.update(deepcopy(latch))
        self.args = SimpleNamespace(**self.config['args'], **deepcopy(cached))
        self.token_schedule = _TokenLrSchedule(**self.config['token_schedule'])

    def state_dict(self):
        return dict(config=deepcopy(self.source), state=dict(
            clock={n:deepcopy(getattr(self.clock,n)) for n in CLOCK},
            committed=deepcopy(self.clock._committed.current),
            latch={n:deepcopy(getattr(self.latch,n)) for n in LATCH},
            cached={n:deepcopy(getattr(self.args,n)) for n in CACHED if hasattr(self.args,n)}))

    def load_state_dict(self, value):
        require(type(value) is dict and set(value) == {'config','state'} and value['config'] == self.source,
                D.REFUSED_POLICY, 'native schedule checkpoint cannot change its accepted config')
        # Validate on a separate object before replacing any running clock.
        candidate = NativeSchedule(dict(self.source,state=value['state']),
            run=self._reconstructed_run(),
            capacity_class=self.source['capacity_class'])
        self.clock, self.latch, self.args = candidate.clock, candidate.latch, candidate.args

    def clone(self):
        return NativeSchedule(dict(self.source,state=self.state_dict()['state']),
            run=self._reconstructed_run(),
            capacity_class=self.source['capacity_class'])

    def descriptor(self):
        return dict(deepcopy(self.source),state=self.state_dict()['state'])

    def bind_mlx_recipe(self, recipe):
        from mesh.participant.backends.mlx_native.owner_optimizer import policy
        groups = recipe['groups']
        owner = policy(recipe['sync']) is not None
        require(self.source['capacity_class'] == 'm5max-128' and
            set(self.config['multipliers']) == set(groups) | ({'__owner__'} if owner else set()) and
            (not owner or self.config['multipliers']['__owner__'] == 1.) and
            all(self.config['multipliers'][n] == g['lr']/self.config['args']['lr']
                for n,g in groups.items()), D.REFUSED_POLICY,
            'native schedule must retain every accepted optimizer group ratio')

    def rate(self, step, clock):
        """Step is the backend's zero-based optimizer count, never token credit."""
        require(uint(step) and step < (1 << 64)-1, D.REFUSED_STATE)
        completed = step+1
        require(completed >= self.latch.last_completed_step(), D.REFUSED_PREDECESSOR,
                'native schedule cannot apply an old optimizer step')
        # The exact same committed sample is offered even on an idempotent
        # per-step rate read; a fork cannot hide behind the numerical cache.
        require(type(clock) is dict and uint(clock.get('clock_seq')) and uint(clock.get('served')),
                D.REFUSED_BINDING)
        operand = None if self._replay is None else self._replay.before_rate(self, step, clock)
        self.clock.observe_committed(deepcopy(clock))
        value = scheduled_lr_for_completed_step(self.args,completed, head=True,consume_head=lambda:None,
            schedule_for_args=lambda _:self.token_schedule, token_clock=self.clock,epoch_latch=self.latch,
            live_multiplier=1.,live_override=None,batch_ramp_for_args=lambda _:None,
            join_ramp_steps=self.config['join_ramp_steps'],apply_override=None)
        require(finite(value), D.REFUSED_STATE)
        if self._replay is not None:
            self._replay.after_rate(operand, self, value)
        return value

    def learner_rate(self, step, clock):
        """Sample the learner's certified operand only at an actual rate read."""
        if self._replay is not None:
            from mesh.runtime.fleet_native_replay_clock import NativeReplayClockSource
            require(type(self._replay) is NativeReplayClockSource, D.REFUSED_BINDING)
            clock = self._replay()
        return self.rate(step, clock)

    def bind_replay(self, source):
        from mesh.runtime.fleet_native_replay_clock import NativeReplayClockSource
        from mesh.runtime.fleet_native_replay_inputs import NativeReplayRates
        from mesh.runtime.fleet_native_recompute import ReplayRates
        require(type(source) in (NativeReplayClockSource, NativeReplayRates, ReplayRates) and self._replay is None,
            D.REFUSED_BINDING)
        self._replay = source

    def inherit_replay(self, previous):
        """Bind the live producer to a validated restore candidate before swap.

        Clones used for pure numerical/checkpoint preflight keep no observer.
        Only the host's accepted full restore carries its trusted local source
        forward, without reading a clock or appending a numerical operation.
        """
        require(type(previous) is NativeSchedule and self.source == previous.source and
            self._replay is None, D.REFUSED_POLICY)
        if previous._replay is not None:
            self.bind_replay(previous._replay)

    def __call__(self, counters, clock):
        require(type(counters) is dict and set(counters) == {'steps','input_tokens','productive_tokens'}
            and all(uint(v) for v in counters.values()) and
            counters['productive_tokens'] <= counters['input_tokens'], D.REFUSED_STATE)
        value = self.rate(counters['steps'],clock)
        return {n:value*m for n,m in self.config['multipliers'].items()}


def descriptor(*, run, capacity_class, schedule_config, clock, latch, cached,
               token_schedule, live_multiplier, live_override, batch_ramp, optimizer=None):
    """Export ACTUAL original main clock/latch/cache, before root signing.

    Call under the original trainer safe point, with its actual scheduler
    objects and namespace cache. A fresh local seed or reference sched(T)
    result cannot substitute for their checkpoint state.
    """
    require(type(clock) is _GlobalTokenClock and clock.committed_bound() and
        type(latch) is _LrEpochLatch and type(cached) is dict, D.REFUSED_BINDING)
    require(type(token_schedule) is _TokenLrSchedule and
        asdict(token_schedule) == schedule_config['token_schedule'] and
        type(live_multiplier) is float and live_multiplier == 1. and
        live_override is None and batch_ramp is None,D.REFUSED_POLICY,
        'native schedule v1 cannot omit a live override, batch ramp or different main schedule')
    run_schedule = _lr_sched.optional(run)
    value = dict(v=1,kind=KIND,binding=S.binding_of(run),capacity_class=capacity_class,
        recipe_cid=run['model']['recipe_cid'],config=validate_config(schedule_config, run_schedule=run_schedule),state=dict(
            clock={n:deepcopy(getattr(clock,n)) for n in CLOCK},committed=deepcopy(clock._committed.current),
            latch={n:deepcopy(getattr(latch,n)) for n in LATCH},cached=deepcopy(cached)))
    if optimizer is not None:
        value.update(v=2, kind=KIND_V2, optimizer=deepcopy(optimizer))
    NativeSchedule(value,run=run,capacity_class=capacity_class)
    return value
