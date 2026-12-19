"""Explicit signed CUDA absolute-round and cold-to-warm state policy.

Recipe v1 retains its exact original receiver layouts. Only recipe v2's
independently accepted owner_fold source may select the finite transitions
below; no incoming state chooses its own permitted tensor shape or type.
"""
from copy import deepcopy

from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynError, DynStatus as D


KIND = 'main-spark-owner-round-v1'
PAIR8_KIND = 'main-spark-pair8-round-v2'


def descriptor(*, execution_recipe_id, membership_epoch, lineage_versions, hysteresis=None):
    result = dict(v=1, kind=KIND, execution_recipe_id=execution_recipe_id,
        membership_epoch=membership_epoch, lineage_versions=lineage_versions, row_semantics='absolute')
    if hysteresis is not None:
        result.update(v=2, kind=PAIR8_KIND, quantizer='main-pair8-v1', hysteresis=hysteresis)
    return result


def validate(value, config, *, execution_recipe_id, membership_epoch):
    from mesh.runtime.capability import SPARK_EXECUTION_RECIPES
    from mesh.model.federated_relora_async import _reanchor_lag_limit
    from mesh.model.federated_relora import TERNARY_HYSTERESIS_MAX
    version = value.get('v') if type(value) is dict else None
    require(type(version) is int and version in (1, 2), D.REFUSED_POLICY)
    if version == 2:
        require(value.get('quantizer') == 'main-pair8-v1' and type(value.get('hysteresis')) is float
            and 0 <= value['hysteresis'] <= TERNARY_HYSTERESIS_MAX, D.REFUSED_POLICY)
    require(set(value) == {'v','kind','execution_recipe_id','membership_epoch',
        'lineage_versions','row_semantics'} | ({'quantizer','hysteresis'} if version == 2 else set()) and
        value['kind'] == (PAIR8_KIND if version == 2 else KIND) and value['execution_recipe_id'] == execution_recipe_id in SPARK_EXECUTION_RECIPES and
        type(value['membership_epoch']) is int and value['membership_epoch'] == membership_epoch and
        type(membership_epoch) is int and 0 <= membership_epoch < (1 << 63) and
        type(value['lineage_versions']) is int and 1 <= value['lineage_versions'] <= 4096 and
        value['lineage_versions'] == max(1,_reanchor_lag_limit()) and value['row_semantics'] == 'absolute',
        D.REFUSED_POLICY, 'signed original main Spark absolute-round policy required')
    require(type(config) is dict and config.get('merge_rule') == 'owner_full_control_variate' and
        config.get('persistent_heads') is True and config.get('fleet_update_optimizer') == 'linear' and
        all(type(config.get(n)) is int and config[n] == 0 for n in
            ('canonical_carry_rank','restart_every_folds','restart_every_tokens','fold_every_tokens','reanchor_tokens')),
        D.REFUSED_POLICY, 'native staged Spark round requires its complete signed step/absolute configuration')
    return deepcopy(value)


_POLICY_COMPONENTS = ('restart_book', 'fold_cadence', 'outer_momentum')
_OWNER_FACTOR_ANCHORS_KEY = V.pack('owner_factor_anchors')
_TYPED_MAP_PREFIX = V._TYPED_PREFIX['map']


def _read_cbor_uint(view: memoryview, pos: int, expected_major: int) -> tuple[int, int]:
    """Read one canonical minimal-length CBOR unsigned header without copying payload bytes."""
    n = len(view)
    require(pos < n, D.RECORD_REJECTED, 'truncated typed map')
    first = view[pos]
    pos += 1
    require((first >> 5) == expected_major, D.RECORD_REJECTED, 'unexpected CBOR major type')
    ai = first & 0x1F
    if ai < 24:
        return ai, pos
    if ai == 24:
        require(pos + 1 <= n, D.RECORD_REJECTED, 'truncated typed map')
        val = view[pos]
        require(val >= 24, D.RECORD_REJECTED, 'noncanonical CBOR uint')
        return val, pos + 1
    if ai == 25:
        require(pos + 2 <= n, D.RECORD_REJECTED, 'truncated typed map')
        val = int.from_bytes(view[pos:pos + 2], 'big')
        require(val >= 256, D.RECORD_REJECTED, 'noncanonical CBOR uint')
        return val, pos + 2
    if ai == 26:
        require(pos + 4 <= n, D.RECORD_REJECTED, 'truncated typed map')
        val = int.from_bytes(view[pos:pos + 4], 'big')
        require(val >= 65536, D.RECORD_REJECTED, 'noncanonical CBOR uint')
        return val, pos + 4
    if ai == 27:
        require(pos + 8 <= n, D.RECORD_REJECTED, 'truncated typed map')
        val = int.from_bytes(view[pos:pos + 8], 'big')
        require(val >= (1 << 32), D.RECORD_REJECTED, 'noncanonical CBOR uint')
        return val, pos + 8
    raise DynError(D.RECORD_REJECTED, 'unsupported CBOR length encoding')


def _extract_typed_map_value(raw, packed_key: bytes):
    """Extract and V.unpack a single key from a canonical V.pack(dict) without decoding sibling tensor blobs."""
    if type(raw) is bytes:
        view = memoryview(raw)
    elif isinstance(raw, memoryview):
        view = raw
    else:
        raise DynError(D.RECORD_REJECTED, 'invalid typed map')
    prefix_len = len(_TYPED_MAP_PREFIX)
    require(len(view) >= prefix_len and view[:prefix_len] == _TYPED_MAP_PREFIX,
            D.RECORD_REJECTED, 'invalid typed map')
    pos = prefix_len
    count, pos = _read_cbor_uint(view, pos, 4)
    prev_key = None
    found = False
    value_raw = None
    n = len(view)
    for _ in range(count):
        pair_len, pos = _read_cbor_uint(view, pos, 4)
        require(pair_len == 2, D.RECORD_REJECTED, 'invalid typed map pair')
        klen, pos = _read_cbor_uint(view, pos, 2)
        require(pos + klen <= n, D.RECORD_REJECTED, 'truncated typed map key')
        k_bytes = bytes(view[pos:pos + klen])
        pos += klen
        if prev_key is not None:
            require(prev_key < k_bytes, D.RECORD_REJECTED, 'noncanonical typed map key order')
        prev_key = k_bytes
        vlen, pos = _read_cbor_uint(view, pos, 2)
        require(pos + vlen <= n, D.RECORD_REJECTED, 'truncated typed map value')
        if k_bytes == packed_key:
            value_raw = bytes(view[pos:pos + vlen])
            found = True
        pos += vlen
    require(pos == n, D.RECORD_REJECTED, 'trailing bytes in typed map')
    require(found, D.REFUSED_BINDING, 'required outer_momentum key missing')
    return V.unpack(value_raw)


def _export_policy_metadata(coordinator, ri, expert_id, *, bridge):
    """Export only the three small metadata fields receiver_templates inspects (no tensor/master clones)."""
    from mesh.runtime.dyn_ownership.state import _bridge_state, pack

    r = coordinator.runtimes[ri]
    return V.unpack(pack({
        'restart_book': {'bridge': _bridge_state(bridge, r.layer_ordinal, expert_id)},
        'fold_cadence': {
            'base_versions': r.base_versions[expert_id].detach().cpu().clone(),
            'scale_versions': r.scale_versions[expert_id].detach().cpu().clone(),
        },
        'outer_momentum': {
            'owner_factor_anchors': getattr(coordinator, 'owner_factor_anchors', {}).get((ri, expert_id)),
        },
    }))


def receiver_templates(owner, state):
    from mesh.participant.backends.mlx_native.owner_round import main_bridge_templates
    from mesh.runtime.dyn_ownership.handoff import runtime_index
    require(owner.fold_policy is not None, D.REFUSED_POLICY)
    target_slots = [
        slot for slot in owner.templates
        if owner.geometry.block_of(slot[1], slot[0]) == state.block
    ]
    comp_rows = {}
    for name in _POLICY_COMPONENTS:
        if name == 'outer_momentum':
            comp_rows[name] = {
                (l, e): raw_view
                for l, e, raw_view in state._iter_row_views(state.component(name))
                if l is not None
            }
        else:
            comp_rows[name] = {
                (l, e): raw
                for l, e, raw in state._rows(state.component(name))
                if l is not None
            }
    rows = {}
    for slot in target_slots:
        entry = {}
        for name in _POLICY_COMPONENTS:
            require(slot in comp_rows[name], D.REFUSED_BINDING, f'exact slot lacks {name}')
            if name == 'outer_momentum':
                entry[name] = {
                    'owner_factor_anchors': _extract_typed_map_value(
                        comp_rows[name][slot], _OWNER_FACTOR_ANCHORS_KEY,
                    ),
                }
            else:
                entry[name] = A._decode_slot_component(name, comp_rows[name][slot])
        rows[slot] = entry
    previous = {
        slot: _export_policy_metadata(
            owner.coordinator, runtime_index(owner.coordinator, slot[0]), slot[1], bridge=owner.bridge,
        )
        for slot in rows
    }
    templates = {slot:owner.templates[slot] for slot in rows}
    result = main_bridge_templates(templates,rows,
        lineage_versions=owner.fold_policy['lineage_versions'],previous=previous)
    for slot, row in rows.items():
        runtime = owner.coordinator.runtimes[runtime_index(owner.coordinator,slot[0])]
        anchors = row['outer_momentum']['owner_factor_anchors']
        old = previous[slot]['outer_momentum']['owner_factor_anchors']
        require(anchors is not None or old is None, D.REFUSED_REPLAY)
        if anchors is not None:
            expected = V.TensorLayout(str(runtime.a_up.dtype).removeprefix('torch.'),
                (owner.coordinator.world_size,runtime.packed_factor_width()))
            A.require_layout(anchors,expected)
            if templates[slot]['outer_momentum']['owner_factor_anchors'] is type(None):
                result[slot]['outer_momentum']['owner_factor_anchors'] = expected
        stale = row['restart_book']['bridge']['_stale_anchor_slots']
        held = previous[slot]['restart_book']['bridge']['_stale_anchor_slots']
        require((stale is None and held is None) or type(stale) is set and not stale and
            (held is None or type(held) is set and not held), D.REFUSED_POLICY,
            'signed ordinary absolute rounds cannot adopt a stale/re-anchor ledger')
        if stale is not None and templates[slot]['restart_book']['bridge']['_stale_anchor_slots'] is type(None):
            result[slot]['restart_book']['bridge']['_stale_anchor_slots'] = set
    return result
