"""Lossless per-slot payload profile proposed for B3.6 (I-B3.6-S4).

The outer component/rank preimages remain promotion_adoption.BlockInstallState.
No pickle, torch.save, quantization, process ids, or host-dependent tensor bytes.
"""

import math
import struct
from dataclasses import asdict

import torch

from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D
from .protocol import OPT_ROWS, require


DTYPES = {str(t).removeprefix('torch.'): t for t in (
    torch.float32, torch.float64, torch.float16, torch.bfloat16,
    torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool)}


def _tree(value):
    if isinstance(value, torch.Tensor):
        name = str(value.dtype).removeprefix('torch.')
        require(name in DTYPES, 'unsupported exact tensor dtype')
        t = value.detach().cpu().contiguous()
        # Stage 1 hosts are little endian; explicitly reject another host.
        import sys
        require(sys.byteorder == 'little', 'exact tensor profile requires little endian host')
        return ['tensor', name, list(t.shape), t.reshape(-1).view(torch.uint8).numpy().tobytes()]
    if type(value) is float:
        require(math.isfinite(value), 'nonfinite bookkeeping float')
        return ['f64', struct.pack('>d', value)]
    if value is None:
        return ['none']
    if type(value) in (str, bytes, int, bool):
        return ['scalar', value]
    if isinstance(value, (list, tuple, set)):
        items = [pack(v) for v in value]
        if isinstance(value, set):
            items.sort()
        return [type(value).__name__, items]
    if isinstance(value, dict):
        pairs = [[pack(k), pack(v)] for k, v in value.items()]
        pairs.sort(key=lambda pair: pair[0])
        return ['map', pairs]
    raise DynError(D.RECORD_REJECTED, f'unsupported exact value {type(value).__name__}')


def _value(node):
    require(isinstance(node, list) and node, 'invalid typed value')
    tag = node[0]
    if tag == 'none':
        require(len(node) == 1, 'invalid none')
        return None
    if tag == 'tensor':
        require(len(node) == 4 and node[1] in DTYPES and isinstance(node[2], list)
                and all(type(d) is int and d >= 0 for d in node[2]) and isinstance(node[3], bytes),
                'invalid tensor descriptor')
        dtype, shape, raw = DTYPES[node[1]], node[2], node[3]
        require(len(raw) == math.prod(shape) * torch.empty((), dtype=dtype).element_size(),
                'tensor byte length differs from shape')
        if not raw:
            return torch.empty(shape, dtype=dtype)
        return torch.frombuffer(bytearray(raw), dtype=dtype).clone().reshape(shape)
    require(len(node) == 2, 'invalid typed value arity')
    data = node[1]
    if tag == 'scalar':
        require(data is None or type(data) in (str, bytes, int, bool), 'invalid scalar')
        return data
    if tag == 'f64':
        require(isinstance(data, bytes) and len(data) == 8, 'invalid f64')
        value = struct.unpack('>d', data)[0]
        require(math.isfinite(value), 'nonfinite f64')
        return value
    if tag in ('tuple', 'list', 'set'):
        require(isinstance(data, list), 'invalid sequence')
        values = [unpack(v) for v in data]
        return {'tuple': tuple, 'list': list, 'set': set}[tag](values)
    require(tag == 'map' and isinstance(data, list), 'invalid map')
    require(all(isinstance(p, list) and len(p) == 2 for p in data), 'invalid pair')
    result = {unpack(k): unpack(v) for k, v in data}
    require(len(result) == len(data), 'duplicate exact map key')
    return result


def pack(value):
    return cbor.encode(_tree(value))


def unpack(raw):
    try:
        value = _value(cbor.decode(raw))
        require(pack(value) == raw, 'noncanonical typed value')
        return value
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OverflowError, RecursionError) as exc:
        raise DynError(D.RECORD_REJECTED, 'invalid typed ownership state') from exc


# [DECISION] Explicit state inventory, rather than shape-based guesses. Expert
# rows use global expert indices; bank rows use lid_of; owner rows are positional.
RUNTIME_ROWS = (
    'assignment_counts', 'step_assignment_counts', 'total_assignment_counts',
    'anchor_total_assignment_counts', 'epochs', 'head_epochs', 'last_fold_steps',
    'next_fold_steps', 'decay_products', 'base_versions', 'scale_versions',
    'install_epochs', 'restart_phases', 'fold_token_marks', '_head_write_generations',
    'factor_wire_residual', 'factor_wire_reference', 'factor_wire_reference_valid',
    'factor_wire_reference_sequence', 'factor_wire_reference_epoch',
)
BANK_ROWS = ('t_up', 't_gate', 't_dn', 'a_up', 'a_gate', 'a_dn')
TERNARY_BANK_ROWS = ('t_up', 't_gate', 't_dn')
COORD_ROWS = ('owner_master_anchors', 'owner_factor_anchors', 'owner_outer_momentum',
              'fleet_muon_state', 'pending_owner_full_targets', 'owner_movement_anchors')
BRIDGE_ROWS = ('_consumed_evidence_sequences', '_stale_anchor_slots', '_box_covered_steps',
               '_pending_refusals', '_base_lineage', '_lineage_token_weights', '_lineage_clock_stamps',
               '_restart_rewarm_windows', '_restart_head_rewarm_windows', '_restart_applied_versions',
               '_lineage_floor', '_restart_epoch_pins', '_issued_versions', '_issued_scales', '_lineage_epochs')
CLOCK_ROWS = ('captured', 'closed', 'restarted', 'rounds', 'round_durations', 'round_indices',
              'round_policies', 'retired_evidence', 'retirement_pending', 'stall_since',
              'rewarm_durations', 'head_policies', 'restart_drains')
BOX_COLUMNS = ('box_member_total_assignment_counts', 'box_member_anchor_total_assignment_counts')


def _bridge_state(bridge, layer, expert):
    if bridge is None:
        return None
    from mesh.runtime.async_expert_state import ExpertStateKey
    from collections import deque
    key = ExpertStateKey(layer, expert)
    with bridge._snapshot_lock:
        values = {name: getattr(bridge, name, {}).get(key) for name in BRIDGE_ROWS}
        values['_base_lineage'] = list(values['_base_lineage']) if isinstance(values['_base_lineage'], deque) else values['_base_lineage']
        values['_reset_zeroed_generations'] = {
            composer: value for (slot, composer), value in getattr(bridge, '_reset_zeroed_generations', {}).items() if slot == key}
        return unpack(pack(values))


def _install_bridge(bridge, layer, expert, values):
    require((bridge is None) == (values is None), 'exact handoff bridge inventory differs', D.REFUSED_BINDING)
    if bridge is None:
        return
    from mesh.runtime.async_expert_state import ExpertStateKey
    from collections import deque
    key = ExpertStateKey(layer, expert)
    with bridge._snapshot_lock:
        for name in BRIDGE_ROWS:
            mapping = getattr(bridge, name, None)
            if mapping is None:
                mapping = {}
                setattr(bridge, name, mapping)
            mapping.pop(key, None)
            value = values[name]
            if value is not None:
                mapping[key] = deque(value) if name == '_base_lineage' else value
        generations = getattr(bridge, '_reset_zeroed_generations', {})
        for entry in list(generations):
            if entry[0] == key:
                del generations[entry]
        generations.update({(key, composer): value for composer, value in values['_reset_zeroed_generations'].items()})
        bridge._reset_zeroed_generations = generations


def _row(mapping, key, row):
    value = mapping.get(key)
    return None if value is None else value[row].detach().cpu().clone()


def _export_bank_rows(state, lid):
    if getattr(state, 'has_compact_fp4_source', False):
        idx = torch.tensor([lid], dtype=torch.long, device=state.device)
        t_up, t_dn = state.ternary_rows(idx)
        out = {
            't_up': t_up[0].detach().cpu().clone(),
            't_dn': t_dn[0].detach().cpu().clone(),
        }
        if getattr(state, 't_gate', None) is not None:
            out['t_gate'] = state.ternary_projection_rows(idx, 'gate')[0].detach().cpu().clone()
        for name in ('a_up', 'a_gate', 'a_dn'):
            val = getattr(state, name, None)
            if val is not None:
                out[name] = val[lid].detach().cpu().clone()
        return out
    return {
        name: getattr(state, name)[lid].detach().cpu().clone()
        for name in BANK_ROWS if getattr(state, name, None) is not None}


def _bank_row_spec(state, name, lid):
    if getattr(state, 'has_compact_fp4_source', False) and name in TERNARY_BANK_ROWS:
        shape = (state.d_in, state.inter) if name == 't_dn' else (state.inter, state.d_in)
        return torch.int8, torch.Size(shape)
    row = getattr(state, name)[lid]
    return row.dtype, row.shape


def export_slot(coordinator, runtime_index, expert_id, *, bridge=None):
    """At a drained owner fold boundary, export all warm state for one slot.

    Publication vector and external bridge/router ledgers are supplied separately
    to DonorCut; they cannot be inferred from the resident master bank.
    """
    require(not getattr(coordinator, '_ownership_tainted', False), 'tainted ownership state must be discarded', D.REFUSED_STATE)
    r, o = coordinator.runtimes[runtime_index], coordinator.optimizer
    o.drain_owner_lane()
    require(expert_id in r.owner_expert_ids, 'export requires local owner')
    require(not bool(r.owner_grad_touched.any()) and o.owner_step_window() == 0,
            'exact cut requires closed owner accumulation window', D.REFUSED_STATE)
    require(int(r.ga_state[expert_id]) == 0, 'gradient-aligned restart is not quiescent at this cut', D.REFUSED_STATE)
    lid = r.state.lid_of[expert_id]
    out = {name: {} for name in ('fp32_masters', 'optimizer_moments', 'optimizer_steps',
                                 'adapter_weights', 'adapter_optimizer', 'outer_momentum',
                                 'fold_cadence', 'restart_book', 'router_balancing', 'publication_lineage')}
    for projection in r.projection_names:
        bank = getattr(r.state, 'masters_dn' if projection == 'down' else f'masters_{projection}')
        out['fp32_masters'][projection] = bank[lid].detach().cpu().clone()
    out['optimizer_moments'] = dict(owner=o.export_owner_rows(r, [expert_id])[expert_id],
                                   full=r.state.opt_state.get(lid, {}),
                                   rewarm=o.owner_rewarm.get((id(r), expert_id)), config=asdict(o.config),
                                   live=dict(adapter_lr_ratio=getattr(o, '_live_adapter_lr_ratio', None),
                                             owner_step_every=o._owner_step_every_live))
    for name in OPT_ROWS:
        out['optimizer_steps'][name] = _row(getattr(o, name), id(r), expert_id)
    for name, p, anchor in zip(r.factor_names, r.parameters, r.anchors, strict=True):
        out['adapter_weights'][name] = p[expert_id].detach().cpu().clone()
        out['adapter_weights']['anchor_' + name] = anchor[expert_id].detach().cpu().clone()
        out['adapter_optimizer'][name] = dict(
            moments=tuple(None if v is None else v[expert_id].detach().cpu().clone() for v in o.moments[id(p)]),
            master=_row(o.adapter_masters, id(p), expert_id),
            scales=_row(o.adapter_momentum_scales, id(p), expert_id))
    for name in r.carry_factor_names:
        out['adapter_weights'][name] = getattr(r, name)[expert_id].detach().cpu().clone()
    for name in RUNTIME_ROWS:
        value = getattr(r, name, None)
        if value is not None:
            out['fold_cadence'][name] = value[expert_id].detach().cpu().clone()
    from mesh.runtime.fold_cadence import fleet_clock, policy_state
    clock = fleet_clock(r)
    out['fold_cadence']['clock'] = dict(origin=clock.origin, phase_modulus=clock.phase_modulus,
        rows={name: getattr(clock, name).get(expert_id) for name in CLOCK_ROWS})
    policy = policy_state(coordinator)
    out['fold_cadence']['policy'] = None if policy is None else policy.state_dict()
    out['fold_cadence']['live_accum'] = r.cadence_accum_now
    for name in BOX_COLUMNS:
        value = getattr(r, name)
        out['router_balancing'][name] = None if value is None else value[:, expert_id].detach().cpu().clone()
    out['publication_lineage']['bank'] = _export_bank_rows(r.state, lid)
    for name in COORD_ROWS:
        value = getattr(coordinator, name, {}).get((runtime_index, expert_id))
        out['outer_momentum'][name] = value
    out['outer_momentum']['macro_flip_history'] = {
        offset: value for (ri, e, offset), value in coordinator.macro_flip_history.items()
        if (ri, e) == (runtime_index, expert_id)}
    out['restart_book'] = {
        name: expert_id in getattr(r, name, ())
        for name in ('pending_anchor_resync', 'reset_incomplete')}
    out['restart_book']['bridge'] = _bridge_state(bridge, r.layer_ordinal, expert_id)
    # A typed roundtrip freezes all aliases before the training thread resumes.
    return unpack(pack(out))


def preflight_slot(coordinator, runtime_index, expert_id, payload, *, bridge=None):
    """Check fixed resident names/layout/config without adopting or allocating rows.

    Lazy warm-state dictionaries additionally require the independently pinned
    FF-HANDOFF templates in FleetHandoffProvider before collective installation.
    """
    from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS
    require(not getattr(coordinator, '_ownership_tainted', False), 'tainted ownership state must be discarded', D.REFUSED_STATE)
    r, o = coordinator.runtimes[runtime_index], coordinator.optimizer
    require(set(payload) == set(BLOCK_COMPONENTS) - {'consumed_sequences', 'evidence_watermarks'},
            'incomplete resident component inventory')
    require(expert_id in r.state.lid_of, 'target slot absent from resident bank')
    lid = r.state.lid_of[expert_id]

    def tensor(value, expected):
        require(isinstance(value, torch.Tensor) and value.dtype == expected.dtype
                and value.shape == expected.shape, 'exact target tensor layout differs', D.REFUSED_BINDING)

    masters = payload['fp32_masters']
    require(set(masters) == set(r.projection_names), 'master projection inventory differs')
    for name, value in masters.items():
        _, ref_shape = _bank_row_spec(r.state, 't_dn' if name == 'down' else 't_' + name, lid)
        require(value.dtype == torch.float32 and value.shape == ref_shape, 'master layout mismatch')
    moments = payload['optimizer_moments']
    require(set(moments) == {'owner', 'full', 'rewarm', 'config', 'live'}, 'incomplete exact optimizer state')
    require(pack(moments['config']) == pack(asdict(o.config)), 'exact target optimizer/config differs', D.REFUSED_BINDING)
    require(set(moments['live']) == {'adapter_lr_ratio', 'owner_step_every'}, 'incomplete live optimizer config')
    require(set(payload['optimizer_steps']) == set(OPT_ROWS), 'incomplete exact step bookkeeping')
    require(set(payload['adapter_weights']) == set(r.factor_names) | {'anchor_' + n for n in r.factor_names}
            | set(r.carry_factor_names), 'incomplete adapter inventory')
    require(set(payload['adapter_optimizer']) == set(r.factor_names), 'incomplete adapter optimizer inventory')
    for name, p, anchor in zip(r.factor_names, r.parameters, r.anchors, strict=True):
        tensor(payload['adapter_weights'][name], p[expert_id])
        tensor(payload['adapter_weights']['anchor_' + name], anchor[expert_id])
        saved = payload['adapter_optimizer'][name]
        require(set(saved) == {'moments', 'master', 'scales'}, 'incomplete adapter moments')
        require(type(saved['moments']) is tuple and len(saved['moments']) == len(o.moments[id(p)]),
                'adapter moment count mismatch')
        for dest, value in zip(o.moments[id(p)], saved['moments'], strict=True):
            require((dest is None) == (value is None), 'adapter moment inventory differs')
            if dest is not None:
                tensor(value, dest[expert_id])
    for name in r.carry_factor_names:
        tensor(payload['adapter_weights'][name], getattr(r, name)[expert_id])
    cadence = payload['fold_cadence']
    names = {n for n in RUNTIME_ROWS if getattr(r, n, None) is not None}
    require(set(cadence) == names | {'clock', 'policy', 'live_accum'}, 'incomplete cadence inventory')
    for name in names:
        tensor(cadence[name], getattr(r, name)[expert_id])
    require(set(cadence['clock']) == {'origin', 'phase_modulus', 'rows'}
            and set(cadence['clock']['rows']) == set(CLOCK_ROWS), 'incomplete fold clock')
    require(set(payload['outer_momentum']) == set(COORD_ROWS) | {'macro_flip_history'}, 'incomplete outer state')
    require(set(payload['router_balancing']) == set(BOX_COLUMNS), 'incomplete balancing state')
    restart = payload['restart_book']
    require(set(restart) == {'pending_anchor_resync', 'reset_incomplete', 'bridge'}, 'incomplete restart state')
    require((bridge is None) == (restart['bridge'] is None), 'exact target bridge inventory differs', D.REFUSED_BINDING)
    if bridge is not None:
        require(set(restart['bridge']) == set(BRIDGE_ROWS) | {'_reset_zeroed_generations'}, 'incomplete bridge state')
    bank = payload['publication_lineage']
    require(set(bank) == {'bank'} and set(bank['bank']) == {n for n in BANK_ROWS if getattr(r.state, n, None) is not None},
            'incomplete publication bank')
    for name, value in bank['bank'].items():
        dtype, shape = _bank_row_spec(r.state, name, lid)
        require(isinstance(value, torch.Tensor) and value.dtype == dtype
                and value.shape == shape, 'exact target tensor layout differs', D.REFUSED_BINDING)


@torch.no_grad()
def install_slot(coordinator, runtime_index, expert_id, payload, *, bridge=None):
    """Install an already verified slot under the all-rank node-abort protocol.

    Any failure is fatal to that node. The caller must never resume a partial
    install, and must read the tensors back before submitting READY.
    """
    preflight_slot(coordinator, runtime_index, expert_id, payload, bridge=bridge)
    require(not getattr(coordinator, '_ownership_tainted', False), 'tainted ownership state must be discarded', D.REFUSED_STATE)
    r, o = coordinator.runtimes[runtime_index], coordinator.optimizer
    old_base, old_scale = int(r.base_versions[expert_id]), int(r.scale_versions[expert_id])
    require(pack(payload['optimizer_moments']['config']) == pack(asdict(o.config)),
            'exact target optimizer/config differs from donor', D.REFUSED_BINDING)
    require((bridge is None) == (payload['restart_book']['bridge'] is None),
            'exact target bridge inventory differs from donor', D.REFUSED_BINDING)
    masters = payload['fp32_masters']
    if expert_id not in r.owner_expert_ids:
        coordinator.prepare_owner_adoption([(runtime_index, expert_id)],
                                          committed_masters={(runtime_index, expert_id): masters})
        coordinator.commit_owner_adoption()
    lid = r.state.lid_of[expert_id]
    for projection, value in masters.items():
        dest = getattr(r.state, 'masters_dn' if projection == 'down' else f'masters_{projection}')[lid]
        require(dest.shape == value.shape and dest.dtype == value.dtype, 'master layout mismatch')
        dest.copy_(value.to(dest.device))
    # Replacing a retained row also removes absent/lazy state. Leaving a stale
    # optimizer projection on the target would change its first post-cut update.
    owner_row = r.owner_expert_ids.index(expert_id)
    for key, state in o.owner_muon_state.items():
        if key[0] == id(r):
            for tensor in state.values():
                tensor[owner_row].zero_()
    moments = payload['optimizer_moments']
    o.set_adapter_lr_ratio(moments['live']['adapter_lr_ratio'])
    o.set_owner_step_every(moments['live']['owner_step_every'])
    o.import_owner_rows(r, {expert_id: moments['owner']})
    r.state.opt_state[lid] = {k: v.to(r.state.device) if isinstance(v, torch.Tensor) else v
                             for k, v in moments['full'].items()}
    o.owner_rewarm.pop((id(r), expert_id), None)
    if moments['rewarm'] is not None:
        o.owner_rewarm[(id(r), expert_id)] = list(moments['rewarm'])
    for name, value in payload['optimizer_steps'].items():
        mapping = getattr(o, name)
        if value is not None:
            if id(r) not in mapping:
                mapping[id(r)] = torch.zeros((r.n_experts,) + tuple(value.shape), dtype=value.dtype,
                                              device=r.state.device)
            mapping[id(r)][expert_id].copy_(value.to(mapping[id(r)].device))
        elif id(r) in mapping:
            mapping[id(r)][expert_id].zero_()
    for name, p, anchor in zip(r.factor_names, r.parameters, r.anchors, strict=True):
        p[expert_id].copy_(payload['adapter_weights'][name].to(p.device))
        anchor[expert_id].copy_(payload['adapter_weights']['anchor_' + name].to(anchor.device))
        saved = payload['adapter_optimizer'][name]
        for dest, value in zip(o.moments[id(p)], saved['moments'], strict=True):
            require((dest is None) == (value is None), 'adapter moment layout mismatch')
            if dest is not None:
                dest[expert_id].copy_(value.to(dest.device))
        for field, mapping in [('master', o.adapter_masters), ('scales', o.adapter_momentum_scales)]:
            value = saved[field]
            if value is not None:
                if id(p) not in mapping:
                    mapping[id(p)] = torch.zeros((r.n_experts,) + tuple(value.shape), dtype=value.dtype, device=p.device)
                mapping[id(p)][expert_id].copy_(value.to(mapping[id(p)].device))
            else:
                require(id(p) not in mapping, 'target has incompatible adapter state')
    for name in r.carry_factor_names:
        dest = getattr(r, name)
        dest[expert_id].copy_(payload['adapter_weights'][name].to(dest.device))
    for name, value in payload['fold_cadence'].items():
        if name == 'clock':
            from mesh.runtime.fold_cadence import fleet_clock
            clock = fleet_clock(r)
            clock.origin, clock.phase_modulus = value['origin'], value['phase_modulus']
            for field, row in value['rows'].items():
                mapping = getattr(clock, field)
                mapping.pop(expert_id, None)
                if row is not None:
                    mapping[expert_id] = row
            clock._due_cache = None
            continue
        if name == 'policy':
            if value is not None:
                coordinator.fold_policy_state().restore(value)
            continue
        if name == 'live_accum':
            r.cadence_accum_now = value
            continue
        dest = getattr(r, name)
        dest[expert_id].copy_(value.to(dest.device))
    for name, value in payload['router_balancing'].items():
        dest = getattr(r, name)
        if value is not None:
            if dest is None:
                dest = torch.zeros((value.numel(), r.n_experts), dtype=value.dtype)
                setattr(r, name, dest)
            dest[:, expert_id].copy_(value.to(dest.device))
        elif dest is not None:
            dest[:, expert_id].zero_()
    compact = bool(getattr(r.state, 'has_compact_fp4_source', False))
    for name, value in payload['publication_lineage']['bank'].items():
        if compact and name in TERNARY_BANK_ROWS:
            continue
        dest = getattr(r.state, name)
        dest[lid].copy_(value.to(dest.device))
    bank = payload['publication_lineage']['bank']
    r.state.update_ternary_rows(torch.tensor([lid], dtype=torch.long, device=r.state.device),
        bank['t_up'].unsqueeze(0), bank['t_dn'].unsqueeze(0),
        bank['t_gate'].unsqueeze(0) if 't_gate' in bank else None)
    r.state.refresh_dequant_rows([lid])
    for name, value in payload['outer_momentum'].items():
        if name == 'macro_flip_history':
            for key in list(coordinator.macro_flip_history):
                if key[:2] == (runtime_index, expert_id):
                    del coordinator.macro_flip_history[key]
            coordinator.macro_flip_history.update({(runtime_index, expert_id, offset): values for offset, values in value.items()})
            continue
        mapping = getattr(coordinator, name)
        key = (runtime_index, expert_id)
        mapping.pop(key, None)
        if value is not None:
            device = (coordinator._owner_master_anchor_storage_device(runtime_index, expert_id) if name == 'owner_master_anchors'
                      else ('cpu' if name == 'owner_factor_anchors' and coordinator._owner_factor_anchor_device != 'gpu'
                            else r.state.masters_up[lid].device))
            def placed(v):
                if isinstance(v, torch.Tensor): return v.to(device).clone()
                if isinstance(v, tuple): return tuple(placed(x) for x in v)
                if isinstance(v, list): return [placed(x) for x in v]
                if isinstance(v, dict): return {k: placed(x) for k, x in v.items()}
                return v
            mapping[key] = placed(value)
    for name, enabled in payload['restart_book'].items():
        if name == 'bridge':
            _install_bridge(bridge, r.layer_ordinal, expert_id, enabled)
            continue
        values = getattr(r, name, None)
        if values is None:
            values = set()
            setattr(r, name, values)
        values.discard(expert_id)
        if enabled:
            values.add(expert_id)
    require(pack(export_slot(coordinator, runtime_index, expert_id, bridge=bridge)) == pack(payload),
            'installed exact slot readback mismatch', D.REFUSED_DIGEST)
    if bridge is not None:
        bridge._invalidate_state_checksum_cache(runtime_index, expert_id, old_base, old_scale,
                                                int(r.base_versions[expert_id]), int(r.scale_versions[expert_id]))
