"""Linear-router FAA: sealed genesis, bounded evidence wire, and CPU Adam.

Layer keys are identical in weights, expert_bias, T, G_lm, F, C and Q.
Q contains two additive sums: selected-gate entropy and maximum gate score.
The genesis artifact is a weights-only torch.save dictionary containing schema,
weights (CPU fp32 matrices), and layout_sha (the release's SHA256 layout identity).

Every evidence packet requires lr_scale, the trainer's fp32 scheduled/base LR
ratio as a JSON number, finite and in [0, 4]. Adam uses the admitted cohort's
unweighted median when lr_follows_schedule is enabled, otherwise 1.0. Commit
receipts expose lr_scale_median, lr_scale_min, lr_scale_max and lr_multiplier.

FAAStore status for object_id='router', include_bundle=False includes
lr_scale_median, held_rounds, last_commit_time, contacted_live, quorum_needed,
version, tokens_seen and layout_sha (see indexer_faa_store for initial values).
For tokenless loopback smokes set MESH_INDEXER_FAA_ALLOW_INSECURE_LOCAL=1 and
bind add_insecure_port('127.0.0.1:PORT'); see indexer_faa_transport's docstring.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import statistics
import time
import uuid

import torch

from mesh.runtime.indexer_faa import (
    _digest, _id, _integer, _json, _tensors, layout_hash, published_weights,
)
from mesh.runtime.indexer_faa_store import wire_header, fresh_evidence

STATE_SCHEMA = 'router_faa_state_v1'
PACKET_SCHEMA = 'router_faa_evidence_v1'
BUNDLE_SCHEMA = 'router_faa_bundle_v1'
GENESIS_SCHEMA = 'router_faa_genesis_v1'
STATE_MAPS = ('weights', 'exp_avg', 'exp_avg_sq', 'expert_bias')
PACKET_MAPS = ('G_lm', 'F', 'C', 'Q')


@dataclass(frozen=True)
class RouterFAAConfig:
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.0
    bias_lr: float = 1e-3
    wire: str = 'bf16'
    min_nodes: int = 1
    min_tokens: int = 1_000_000
    max_evidence_age_steps: int = 4096
    progress_alarm_s: float = 900.0
    window_s: float = 120.0
    quorum_fraction: float = 0.5
    live_s: float = 600.0
    lr_follows_schedule: bool = True

    def validate(self):
        numbers = (self.lr, self.eps, self.weight_decay, self.quorum_fraction, self.live_s,
                   self.bias_lr, self.progress_alarm_s, self.window_s, *self.betas)
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in numbers):
            raise ValueError('nonfinite router configuration')
        if (self.lr <= 0 or self.eps <= 0 or self.weight_decay != 0 or
                not 0 < self.quorum_fraction <= 1 or self.live_s <= 0 or self.bias_lr < 0 or len(self.betas) != 2 or
                any(not 0 <= b < 1 for b in self.betas) or self.wire not in ('bf16', 'int8') or
                self.progress_alarm_s <= 0 or not 0 < self.window_s <= 3600):
            raise ValueError('invalid router Adam configuration')
        for key in ('min_nodes', 'min_tokens', 'max_evidence_age_steps'):
            _integer(getattr(self, key), key)
        if type(self.lr_follows_schedule) is not bool:
            raise ValueError('invalid router schedule configuration')
        if self.min_nodes < 1:
            raise ValueError('invalid router minimum nodes')
        return self


def _owned(values, dtype=torch.float32):
    return {n: t.detach().to(device='cpu', dtype=dtype).contiguous().clone()
            for n, t in values.items()}


def _vectors(values, weights, label, *, dtype=torch.float32, width=None):
    if not isinstance(values, dict) or set(values) != set(weights):
        raise ValueError(label + ' layer coverage mismatch')
    for n, t in values.items():
        shape = (weights[n].shape[0],) if width is None else (width,)
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != shape or t.dtype != dtype:
            raise ValueError(label + ' shape/dtype mismatch')
        if not bool(torch.isfinite(t).all()):
            raise ValueError('nonfinite ' + label)


def published_weights_sha256(state):
    h = hashlib.sha256(state['layout_sha'].encode())
    for group in (published_weights(state), state['expert_bias']):
        for _, t in sorted(group.items()):
            h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def initialize_state(weights, expert_bias=None, *, run_id, generation, config=None, layout_sha):
    _id(run_id, 'run_id'); _id(generation, 'generation'); _digest(layout_sha, 'layout sha')
    config = (config or RouterFAAConfig()).validate()
    if not isinstance(weights, dict) or any(not isinstance(t, torch.Tensor) or not t.is_floating_point() for t in weights.values()):
        raise ValueError('weights must be floating tensor mapping')
    weights = _owned(weights)
    _tensors(weights, 'weights')
    bias = ({n: torch.zeros(t.shape[0]) for n, t in weights.items()}
            if expert_bias is None else _owned(expert_bias))
    state = dict(schema=STATE_SCHEMA, object_id='router', run_id=run_id, generation=generation,
                 version=0, optimizer_step=0, tokens_seen=0, config=asdict(config),
                 layout_sha=layout_sha, layout_hash=layout_sha, weights=weights, expert_bias=bias,
                 exp_avg={n: torch.zeros_like(t) for n, t in weights.items()},
                 exp_avg_sq={n: torch.zeros_like(t) for n, t in weights.items()},
                 held_rounds=0, nonfinite_rounds=0, last_receipt=None)
    state['base_weights_sha256'] = published_weights_sha256(state)
    return validate_state(state)


def validate_state(state):
    if state.get('schema') != STATE_SCHEMA or state.get('object_id') != 'router':
        raise ValueError('invalid router state schema/object')
    for key in ('run_id', 'generation'):
        _id(state.get(key), key)
    for key in ('version', 'optimizer_step', 'tokens_seen', 'held_rounds', 'nonfinite_rounds'):
        _integer(state.get(key), key)
    _digest(state.get('layout_sha'), 'layout sha')
    if state.get('layout_hash') != state['layout_sha']:
        raise ValueError('layout identity mismatch')
    RouterFAAConfig(**state['config']).validate()
    _tensors(state['weights'], 'weights')
    shapes = {n: t.shape for n, t in state['weights'].items()}
    for group in ('exp_avg', 'exp_avg_sq'):
        _tensors(state[group], group, shapes=shapes)
    if any(bool((t < 0).any()) for t in state['exp_avg_sq'].values()):
        raise ValueError('negative Adam second moment')
    _vectors(state['expert_bias'], state['weights'], 'expert_bias')
    if state.get('base_weights_sha256') != published_weights_sha256(state):
        raise ValueError('router publication anchor mismatch')
    receipt = state.get('last_receipt')
    if receipt is not None:
        _id(receipt.get('round_id'), 'round id'); _digest(receipt.get('cohort_sha256'), 'cohort sha')
        if receipt.get('version') != state['version'] or receipt.get('optimizer_step') != state['optimizer_step']:
            raise ValueError('receipt state version mismatch')
        if receipt.get('base_version') != state['version'] - int(receipt.get('stepped', False)):
            raise ValueError('receipt base version mismatch')
    return state


def make_packet(state, *, node_id, packet_id, T, G_lm, F, C, Q,
                source_step, source_tokens, lr_scale, base_version=None):
    packet = {k: state[k] for k in ('run_id', 'generation', 'layout_sha', 'layout_hash', 'base_weights_sha256')}
    packet.update(schema=PACKET_SCHEMA, object_id='router', node_id=node_id, packet_id=packet_id,
                  base_version=state['version'] if base_version is None else base_version,
                  source_step=source_step, source_tokens=source_tokens, lr_scale=lr_scale, T=dict(T), G_lm=_owned(G_lm), F=_owned(F),
                  C=_owned(C, torch.int64), Q=_owned(Q))
    # Never silently truncate a floating hard count.
    if any(t.dtype != torch.int64 for t in C.values()):
        raise ValueError('C requires int64 counts')
    return validate_packet(packet, state)


def validate_packet(packet, state=None):
    if packet.get('schema') != PACKET_SCHEMA or packet.get('object_id') != 'router':
        raise ValueError('invalid router evidence schema/object')
    for key in ('run_id', 'generation', 'packet_id'):
        _id(packet.get(key), key)
    allowed = {'schema', 'object_id', 'run_id', 'generation', 'packet_id', 'node_id',
               'base_version', 'source_step', 'source_tokens', 'lr_scale', 'layout_sha', 'layout_hash',
               'base_weights_sha256', 'T', *PACKET_MAPS}
    if set(packet) != allowed:
        raise ValueError('router packet field coverage mismatch')
    scale = packet['lr_scale']
    if type(scale) not in (float, int) or not math.isfinite(scale) or not 0 <= scale <= 4:
        raise ValueError('invalid lr_scale: expected finite scalar in [0, 4]')
    for key in ('base_version', 'source_step', 'source_tokens', 'node_id'):
        _integer(packet.get(key), key)
    for key in ('layout_sha', 'base_weights_sha256'):
        _digest(packet.get(key), key)
    if packet.get('layout_hash') != packet['layout_sha']:
        raise ValueError('packet layout mismatch')
    shapes = None if state is None else {n: t.shape for n, t in state['weights'].items()}
    _tensors(packet['G_lm'], 'G_lm', shapes=shapes)
    weights = packet['G_lm']
    if not isinstance(packet.get('T'), dict) or set(packet['T']) != set(weights):
        raise ValueError('T coverage mismatch')
    _vectors(packet['F'], weights, 'F')
    _vectors(packet['C'], weights, 'C', dtype=torch.int64)
    _vectors(packet['Q'], weights, 'Q', width=2)
    for n, count in packet['T'].items():
        _integer(count, 'T')
        if bool(((packet['C'][n] < 0) | (packet['C'][n] > count)).any()):
            raise ValueError('C outside exact token range')
        if bool(((packet['F'][n] < 0) | (packet['F'][n].double() > count)).any()):
            raise ValueError('F outside token range')
        if count == 0 and any(bool(torch.count_nonzero(packet[g][n])) for g in PACKET_MAPS if g in packet):
            raise ValueError('nonzero statistics with zero tokens')
    if state is not None:
        for key in ('run_id', 'generation', 'layout_sha', 'base_weights_sha256'):
            if packet[key] != state[key]:
                raise ValueError('packet ' + key + ' mismatch')
        if packet['base_version'] != state['version']:
            raise ValueError('stale or future packet base_version')
    return packet


def _encode(value, groups, *, codec='fp32', validate_wire=True):
    header = {k: v for k, v in value.items() if k not in groups}
    chunks, entries, dtypes = [], [], {}
    for group in groups:
        if group not in value:
            continue
        dtype = 'int64' if group == 'C' else (codec if group in ('G_lm', 'weights') else 'fp32')
        dtypes[group] = dtype
        for name, t in sorted(value[group].items()):
            t = t.detach().cpu().contiguous()
            if dtype == 'int8':
                # Row blocks: no block crosses an expert boundary.
                block = 256
                padded = torch.nn.functional.pad(t.float(), (0, (-t.shape[1]) % block))
                rows = padded.reshape(t.shape[0], -1, block)
                scale = (rows.abs().amax(-1)/127).clamp_min(torch.finfo(torch.float32).tiny)
                quant = (rows/scale[..., None]).round().clamp(-127, 127).to(torch.int8)
                codes = quant.reshape(t.shape[0], -1)[:, :t.shape[1]].contiguous()
                raw = scale.numpy().tobytes() + codes.numpy().tobytes()
            else:
                typ = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'int64': torch.int64}[dtype]
                converted = t.to(typ).contiguous()
                if validate_wire and not bool(torch.isfinite(converted).all()):
                    raise ValueError('nonfinite wire conversion')
                raw = converted.view(torch.uint8).numpy().tobytes()
            entries.append([group, name, list(t.shape), len(raw)]); chunks.append(raw)
    body = b''.join(chunks)
    header.update(wire_entries=entries, wire_dtypes=dtypes, block_size=256,
                  wire_sha256=hashlib.sha256(body).hexdigest())
    payload = _json(header) + b'\n' + body
    if validate_wire:
        wire_header(payload, value['schema'])
    return payload


def _decode(payload, schema):
    h = wire_header(payload, schema)
    body = payload[payload.index(b'\n')+1:]
    entries = h.pop('wire_entries'); dtypes = h.pop('wire_dtypes'); h.pop('wire_sha256')
    block = h.pop('block_size'); offset = 0
    for group in dtypes:
        if group in h:
            raise ValueError('wire tensor field collision')
        h[group] = {}
    for group, name, shape, size in entries:
        raw = bytearray(body[offset:offset+size]); offset += size
        dtype = dtypes[group]
        if dtype == 'int8':
            nscale = shape[0] * ((shape[1]+block-1)//block)
            scale = torch.frombuffer(raw[:nscale*4], dtype=torch.float32).reshape(shape[0], -1)
            codes = torch.frombuffer(raw[nscale*4:], dtype=torch.int8).reshape(shape)
            t = codes.float() * scale.repeat_interleave(block, dim=1)[:, :shape[1]]
        else:
            typ = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'int64': torch.int64}[dtype]
            t = torch.frombuffer(raw, dtype=typ).reshape(shape).clone()
            if schema != BUNDLE_SCHEMA and typ == torch.bfloat16:
                t = t.float()
        h[group][name] = t
    return h


def encode_packet(packet, *, codec='bf16'):
    validate_packet(packet)
    if codec not in ('bf16', 'int8'):
        raise ValueError('router wire must be bf16 or int8')
    return _encode(packet, PACKET_MAPS, codec=codec)


def decode_packet(payload):
    return validate_packet(_decode(payload, PACKET_SCHEMA))


def encode_state(state):
    return _encode(validate_state(state), STATE_MAPS)


def decode_state(payload):
    return validate_state(_decode(payload, STATE_SCHEMA))


def state_to_bundle(state, *, term=0, source_step=None):
    validate_state(state); _integer(term, 'term')
    bundle = {k: state[k] for k in ('version', 'run_id', 'generation', 'layout_sha', 'layout_hash', 'base_weights_sha256')}
    bundle.update(schema=BUNDLE_SCHEMA, object_id='router', term=term, weights=state['weights'], expert_bias=state['expert_bias'])
    if source_step is not None:
        bundle['source_step'] = _integer(source_step, 'source step')
    return _encode(bundle, ('weights', 'expert_bias'), codec='bf16')


def decode_bundle(payload):
    bundle = _decode(payload, BUNDLE_SCHEMA)
    if published_weights_sha256(bundle) != bundle['base_weights_sha256']:
        raise ValueError('router bundle anchor mismatch')
    return bundle


def unpack_bundle(payload):
    """Return (header, flat model tensors), retaining the fp32 selection bias."""
    bundle = decode_bundle(payload)
    values = dict(bundle['weights'])
    for name, bias in bundle['expert_bias'].items():
        key = name.removesuffix('gate.weight')+'expert_bias' if name.endswith('gate.weight') else name+'.expert_bias'
        values[key] = bias
    return {k:v for k,v in bundle.items() if k not in ('weights','expert_bias')}, values


def make_genesis_artifact(weights, layout_sha, path):
    _digest(layout_sha, 'layout sha')
    owned = _owned(weights); _tensors(owned, 'genesis weights')
    published_weights({'weights': owned})
    artifact = dict(schema=GENESIS_SCHEMA, weights=owned, layout_sha=layout_sha)
    # A sealed artifact is never silently replaced by another ceremony.
    with open(path, 'xb') as stream:
        torch.save(artifact, stream)
    return artifact


def genesis_state_from_artifact(path, *, run_id='genesis', generation='genesis', config=None):
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(artifact, dict) or set(artifact) != {'schema', 'weights', 'layout_sha'} or artifact['schema'] != GENESIS_SCHEMA:
        raise ValueError('invalid sealed router genesis artifact')
    return initialize_state(artifact['weights'], run_id=run_id, generation=generation,
                            config=config, layout_sha=artifact['layout_sha'])


def _cohort(packets):
    unique, nodes = {}, set()
    for p in packets:
        try:
            validate_packet(p)
        except ValueError as exc:
            if 'finite' not in str(exc):
                raise
        # Cohort identity is over exact decoded fp32 statistics, not lossy re-encoding.
        sha = hashlib.sha256(_encode(p, PACKET_MAPS, validate_wire=False)).hexdigest()
        pid = p['packet_id']
        if pid in unique:
            if unique[pid][0] != sha:
                raise ValueError('conflicting duplicate router packet')
            continue
        if p['node_id'] in nodes:
            raise ValueError('more than one packet per node')
        nodes.add(p['node_id']); unique[pid] = (sha, p)
    ordered = [unique[k] for k in sorted(unique)]
    sha = hashlib.sha256(_json([[p['node_id'], p['packet_id'], d] for d, p in ordered])).hexdigest()
    return [p for _, p in ordered], sha


def _hold(state, round_id, cohort_sha, reason):
    receipt = dict(round_id=round_id, cohort_sha256=cohort_sha, base_version=state['version'],
                   version=state['version'], optimizer_step=state['optimizer_step'],
                   stepped=False, held=True, reason=reason,
                   layers={n:dict(held=True,stepped=False,reason=reason) for n in state['weights']})
    return {**state, 'held_rounds': state['held_rounds']+1,
            'nonfinite_rounds': state['nonfinite_rounds']+int(reason == 'nonfinite'),
            'last_receipt': receipt}, receipt


@torch.no_grad()
def apply_round(state, packets, *, round_id, config=None):
    validate_state(state); _id(round_id, 'round_id')
    config = (config or RouterFAAConfig(**state['config'])).validate()
    if _json(asdict(config)) != _json(state['config']):
        raise ValueError('router optimizer configuration mismatch')
    packets = list(packets)
    packets, cohort_sha = _cohort(packets)
    previous = state.get('last_receipt')
    if previous and previous['round_id'] == round_id:
        if previous['cohort_sha256'] != cohort_sha:
            raise ValueError('conflicting router round retry')
        return state, dict(previous)
    for p in packets:
        try:
            validate_packet(p, state)
        except ValueError as exc:
            if 'finite' not in str(exc):
                raise
            return _hold(state, round_id, cohort_sha, 'nonfinite')
    packets = fresh_evidence(packets, config.max_evidence_age_steps)
    counts = {n: sum(p['T'][n] for p in packets) for n in state['weights']}
    for count in counts.values():
        _integer(count, 'cohort tokens')
    if len(set(counts.values())) != 1:
        raise ValueError('cohort token counts differ across layers')
    tokens = next(iter(counts.values()))
    if len(packets) < config.min_nodes or tokens < max(1, config.min_tokens):
        return _hold(state, round_id, cohort_sha, 'no_quorum')
    scales = [p['lr_scale'] for p in packets]
    lr_scale_median = statistics.median(scales)
    lr_multiplier = lr_scale_median if config.lr_follows_schedule else 1.0
    result = {**state, **{g: _owned(state[g]) for g in STATE_MAPS}}
    step = state['optimizer_step']+1; beta1, beta2 = config.betas
    rows = {}
    for n, old in state['weights'].items():
        count = counts[n]
        def mean(group):
            total = torch.zeros_like(packets[0][group][n], dtype=torch.float64)
            for p in packets:
                total.add_(p[group][n].double())
            return total/count
        f, c = mean('F'), mean('C')
        g = mean('G_lm')
        g = g.float()
        m = result['exp_avg'][n].mul_(beta1).add_(g, alpha=1-beta1)
        v = result['exp_avg_sq'][n].mul_(beta2).addcmul_(g, g, value=1-beta2)
        update = (m/(1-beta1**step))/((v/(1-beta2**step)).sqrt()+config.eps)
        result['weights'][n].add_(update, alpha=-config.lr*lr_multiplier)
        bias = result['expert_bias'][n]
        bias.sub_(config.bias_lr*torch.sign(c-c.mean()).float()); bias.sub_(bias.mean())
        if any(not bool(torch.isfinite(t).all()) for t in (g, m, v, bias, result['weights'][n])):
            return _hold(state, round_id, cohort_sha, 'nonfinite')
        rows[n] = dict(grad_rms=float(g.double().square().mean().sqrt()),
                       update_rms=float((result['weights'][n]-old).double().square().mean().sqrt()),
                       load_cv=float(c.std(unbiased=False)/c.mean()) if c.mean() else 0.,
                       min_soft_load=float(f.min()), max_soft_load=float(f.max()),
                       Q=mean('Q').tolist(), tokens=count, held=False, stepped=True)
    tokens_seen = state['tokens_seen']+tokens; _integer(tokens_seen, 'tokens_seen')
    receipt = dict(round_id=round_id, cohort_sha256=cohort_sha, base_version=state['version'],
                   version=state['version']+1, optimizer_step=step, accepted_nodes=sorted(p['node_id'] for p in packets),
                   packet_ids=sorted(p['packet_id'] for p in packets), token_counts=counts,
                   source_tokens=max(p['source_tokens'] for p in packets),
                   lr_scale_median=lr_scale_median, lr_scale_min=min(scales), lr_scale_max=max(scales),
                   query_counts=counts, layers=rows, stepped=True, held=False, lr_multiplier=lr_multiplier)
    result.update(version=receipt['version'], optimizer_step=step, tokens_seen=tokens_seen, last_receipt=receipt)
    try:
        result['base_weights_sha256'] = published_weights_sha256(result)
        validate_state(result)
    except ValueError as exc:
        if 'finite' not in str(exc):
            raise
        return _hold(state, round_id, cohort_sha, 'nonfinite')
    return result, receipt


def precommit_genesis(store, artifact_path):
    """Local ceremony only; remote seed RPCs are forbidden for router objects."""
    store = store.for_object('router')
    state = genesis_state_from_artifact(artifact_path, run_id=store.run_id, generation=store.generation,
                                        config=store.router_config)
    encoded, bundle = encode_state(state), state_to_bundle(state)
    store._validate_state_bundle(encoded, bundle, 0)
    with store.lock:
        store.db.execute('BEGIN IMMEDIATE')
        try:
            if store._canonical() is not None:
                raise ValueError('router genesis already committed; refusing overwrite')
            store.db.execute('INSERT INTO canonical VALUES(1,0,?,?,?)',
                             (hashlib.sha256(encoded).hexdigest(), encoded, bundle))
            store._record_commit_time()
            store.db.execute('COMMIT')
        except BaseException:
            store.db.execute('ROLLBACK'); raise
    return state


def router_faa_updater_loop(store_path, config, *, poll_s, once=False):
    """Run fenced CPU updates against a local store (or its persisted DB path)."""
    from mesh.runtime.indexer_faa_store import FAAStore
    owns = not isinstance(store_path, FAAStore)
    store = FAAStore.open_router(store_path, config=config) if owns else store_path.for_object('router')
    identity = dict(object_id='router', run_id=store.run_id, generation=store.generation,
                    node_id=min(store.updaters), incarnation=uuid.uuid4().hex)
    try:
        while True:
            try:
                result = updater_tick(store.call, identity, config=config)
            except RuntimeError as exc:
                if str(exc) != 'checkpoint_hold':raise
                result = {'committed': False, 'reason': 'checkpoint_hold'}
            status, _ = store.call('status', dict(identity, include_bundle=False))
            if status.get('progress_alarm'):
                import logging
                logging.getLogger(__name__).warning('router_faa_progress_alarm version=%s held_rounds=%s last_commit_time=%s',
                    status['version'], status['held_rounds'], status['last_commit_time'])
            if once:
                return result
            time.sleep(poll_s)
    finally:
        try:
            store.call('release', identity)
        finally:
            if owns:
                store.close()


def updater_tick(call, identity, *, config=None):
    lease, _ = call('claim', identity)
    if not lease.get('granted'):
        return {'committed': False}
    leader = dict(identity, term=lease['term'])
    cohort, blobs = call('cohort', leader)
    if not cohort.get('ready'):
        return dict(cohort, committed=False)
    state = decode_state(blobs[0])
    config = config or RouterFAAConfig(**state['config'])
    packets = [decode_packet(b) for b in blobs[1:]]
    new, receipt = apply_round(state, packets, round_id=cohort['round_id'], config=config)
    extra = dict(leader, **{k: cohort[k] for k in ('round_id', 'cohort_sha256', 'base_version', 'state_sha256')})
    if not receipt['stepped']:
        extra['reason'] = receipt['reason']
        return call('hold', extra)[0]
    payload = [encode_state(new), state_to_bundle(new)]
    for attempt in range(2):
        try:
            return call('commit', extra, payload)[0]
        except Exception:
            if attempt:
                raise
