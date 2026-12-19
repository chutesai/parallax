"""Actual main owner state at a native backend's serialized safe point.

This adapter uses the existing full slot exporter and exact installer, including
their optimizer, restart, cadence, router and independent intake readbacks.
It owns no signing key or control store and cannot authorize an I attempt.
"""
from copy import deepcopy
import time

from mesh.control import schema as S
from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class NativeOwnerLedger:
    """Exact checkpointed globals alongside the real per-slot main state.

    Only received accepted state or the exact block installer populates this
    ledger. An empty constructor cannot capture a block or grant permission.
    The object is included in the original Spark checkpoint restore/readback.
    """
    FIELDS = frozenset(('publication_lineage', 'consumed_sequences', 'evidence_watermarks', 'router_balancing'))

    def __init__(self, run):
        self.binding, self.blocks = S.binding_of(run), {}
        self.block_count = run['geometry']['B']

    def state_dict(self):
        return deepcopy(dict(v=1, binding=self.binding, blocks=self.blocks))

    def load_state_dict(self, value):
        require(type(value) is dict and set(value) == {'v', 'binding', 'blocks'} and
                type(value['v']) is int and value['v'] == 1 and value['binding'] == self.binding and
                type(value['blocks']) is dict, D.REFUSED_BINDING)
        for block, row in value['blocks'].items():
            require(type(block) is int and 0 <= block < self.block_count and type(row) is dict and
                    set(row) == self.FIELDS and all(type(v) is bytes for v in row.values()), D.REFUSED_BINDING)
            require(row['consumed_sequences'] == row['evidence_watermarks'], D.REFUSED_DIGEST)
            from mesh.runtime.dyn_ownership.state import unpack
            unpack(row['router_balancing'])
            lineage = cbor.decode(row['publication_lineage'])
            require(type(lineage) is dict and set(lineage) ==
                {*self.binding, 'block', 'head_digest', 'term', 'fold_seq'}, D.REFUSED_BINDING)
            require(S.binding_of(lineage) == self.binding and lineage['block'] == block, D.WRONG_RUN)
            require(type(lineage['head_digest']) is bytes and len(lineage['head_digest']) == 32 and
                all(type(lineage[k]) is int and lineage[k] >= 0 for k in ('term', 'fold_seq')), D.REFUSED_BINDING)
            from mesh.runtime.backbone.dyn_handlers.publication import vector
            vector(cbor.decode(row['consumed_sequences']))
        self.blocks = deepcopy(value['blocks'])

    def _row(self, block):
        require(block in self.blocks and set(self.blocks[block]) == self.FIELDS, D.RETRY_UNAVAILABLE,
                'accepted physical owner ledger missing for this block')
        return self.blocks[block]

    def read_intake(self, block):
        return {k: v for k, v in self._row(block).items() if k != 'router_balancing'}

    def read_router(self, block):
        from mesh.runtime.dyn_ownership.state import unpack
        return unpack(self._row(block)['router_balancing'])

    def install_intake(self, block, value):
        require(type(value) is dict and set(value) == self.FIELDS - {'router_balancing'} and
                all(type(v) is bytes for v in value.values()) and
                value['consumed_sequences'] == value['evidence_watermarks'], D.REFUSED_DIGEST)
        row = dict(self._row(block), **value)
        candidate = self.state_dict()
        candidate['blocks'][block] = row
        self.load_state_dict(candidate)

    def install_router(self, block, value):
        from mesh.runtime.dyn_ownership.state import pack
        self._row(block)['router_balancing'] = pack(value)


def _tensor_spec_layout(dtype, shape):
    from mesh.runtime.dyn_ownership.state import DTYPES
    name = str(dtype).removeprefix('torch.')
    require(name in DTYPES, D.RECORD_REJECTED, 'unsupported exact tensor dtype')
    return V.TensorLayout(name, tuple(int(d) for d in shape))


def _layout_of_value(value):
    import math
    import torch
    if isinstance(value, torch.Tensor):
        return _tensor_spec_layout(value.dtype, value.shape)
    if type(value) is float:
        require(math.isfinite(value), D.RECORD_REJECTED, 'nonfinite bookkeeping float')
        return float
    if value is None:
        return type(None)
    if type(value) in (str, bytes, int, bool, set):
        return type(value)
    if type(value) in (tuple, list):
        return type(value)(_layout_of_value(v) for v in value)
    if type(value) is dict:
        return {k: _layout_of_value(v) for k, v in value.items()}
    raise DynError(D.RECORD_REJECTED, f'unsupported exact value {type(value).__name__}')


def _row_layout(mapping, key, row):
    value = mapping.get(key)
    if value is None:
        return type(None)
    item = value[row]
    return _tensor_spec_layout(item.dtype, item.shape)


def _export_bank_rows_layout(state, lid):
    from mesh.runtime.dyn_ownership.state import BANK_ROWS, _bank_row_spec
    if getattr(state, 'has_compact_fp4_source', False):
        out = {
            't_up': _tensor_spec_layout(*_bank_row_spec(state, 't_up', lid)),
            't_dn': _tensor_spec_layout(*_bank_row_spec(state, 't_dn', lid)),
        }
        if getattr(state, 't_gate', None) is not None:
            out['t_gate'] = _tensor_spec_layout(*_bank_row_spec(state, 't_gate', lid))
        for name in ('a_up', 'a_gate', 'a_dn'):
            val = getattr(state, name, None)
            if val is not None:
                item = val[lid]
                out[name] = _tensor_spec_layout(item.dtype, item.shape)
        return out
    out = {}
    for name in BANK_ROWS:
        val = getattr(state, name, None)
        if val is not None:
            item = val[lid]
            out[name] = _tensor_spec_layout(item.dtype, item.shape)
    return out


def export_slot_layout(coordinator, runtime_index, expert_id, *, bridge=None):
    """Derive the exact receiver layout template for one resident slot without CPU clones or CBOR packing.

    Inspects the exact same resident tensors/metadata as ``dyn_ownership.state.export_slot``
    and returns a structure bit-for-bit equal to ``A.layout_of(V.unpack(pack(export_slot(...))))``.
    """
    from dataclasses import asdict
    from mesh.runtime.dyn_ownership.protocol import OPT_ROWS
    from mesh.runtime.dyn_ownership.state import (
        BOX_COLUMNS, CLOCK_ROWS, COORD_ROWS, RUNTIME_ROWS, _bridge_state,
    )
    require(not getattr(coordinator, '_ownership_tainted', False), D.REFUSED_STATE, 'tainted ownership state must be discarded')
    r, o = coordinator.runtimes[runtime_index], coordinator.optimizer
    o.drain_owner_lane()
    require(expert_id in r.owner_expert_ids, D.RECORD_REJECTED, 'export requires local owner')
    require(not bool(r.owner_grad_touched.any()) and o.owner_step_window() == 0,
            D.REFUSED_STATE, 'exact cut requires closed owner accumulation window')
    require(int(r.ga_state[expert_id]) == 0, D.REFUSED_STATE, 'gradient-aligned restart is not quiescent at this cut')
    lid = r.state.lid_of[expert_id]
    out = {name: {} for name in ('fp32_masters', 'optimizer_moments', 'optimizer_steps',
                                 'adapter_weights', 'adapter_optimizer', 'outer_momentum',
                                 'fold_cadence', 'restart_book', 'router_balancing', 'publication_lineage')}
    for projection in r.projection_names:
        bank = getattr(r.state, 'masters_dn' if projection == 'down' else f'masters_{projection}')
        item = bank[lid]
        out['fp32_masters'][projection] = _tensor_spec_layout(item.dtype, item.shape)
    if hasattr(o, 'owner_muon_state'):
        pos = next((i for i, e in enumerate(r.owner_expert_ids) if int(e) == int(expert_id)), None)
        require(pos is not None, D.RECORD_REJECTED, 'export requires local owner')
        owner_rows = {}
        for projection in r.projection_names:
            st = o.owner_muon_state.get((id(r), projection))
            if st is None:
                continue
            owner_rows[projection] = {
                name: _tensor_spec_layout(tensor[pos].dtype, tensor[pos].shape)
                for name, tensor in st.items()
                if tensor.shape[0] > pos
            }
    else:
        owner_rows = _layout_of_value(o.export_owner_rows(r, [expert_id])[expert_id])
    out['optimizer_moments'] = dict(
        owner=owner_rows,
        full=_layout_of_value(r.state.opt_state.get(lid, {})),
        rewarm=_layout_of_value(o.owner_rewarm.get((id(r), expert_id))),
        config=_layout_of_value(asdict(o.config)),
        live=dict(
            adapter_lr_ratio=_layout_of_value(getattr(o, '_live_adapter_lr_ratio', None)),
            owner_step_every=_layout_of_value(o._owner_step_every_live),
        ),
    )
    for name in OPT_ROWS:
        out['optimizer_steps'][name] = _row_layout(getattr(o, name), id(r), expert_id)
    for name, p, anchor in zip(r.factor_names, r.parameters, r.anchors, strict=True):
        p_row, a_row = p[expert_id], anchor[expert_id]
        out['adapter_weights'][name] = _tensor_spec_layout(p_row.dtype, p_row.shape)
        out['adapter_weights']['anchor_' + name] = _tensor_spec_layout(a_row.dtype, a_row.shape)
        out['adapter_optimizer'][name] = dict(
            moments=tuple(
                type(None) if v is None else _tensor_spec_layout(v[expert_id].dtype, v[expert_id].shape)
                for v in o.moments[id(p)]
            ),
            master=_row_layout(o.adapter_masters, id(p), expert_id),
            scales=_row_layout(o.adapter_momentum_scales, id(p), expert_id),
        )
    for name in r.carry_factor_names:
        carry = getattr(r, name)[expert_id]
        out['adapter_weights'][name] = _tensor_spec_layout(carry.dtype, carry.shape)
    for name in RUNTIME_ROWS:
        value = getattr(r, name, None)
        if value is not None:
            item = value[expert_id]
            out['fold_cadence'][name] = _tensor_spec_layout(item.dtype, item.shape)
    from mesh.runtime.fold_cadence import fleet_clock, policy_state
    clock = fleet_clock(r)
    out['fold_cadence']['clock'] = dict(
        origin=_layout_of_value(clock.origin),
        phase_modulus=_layout_of_value(clock.phase_modulus),
        rows={name: _layout_of_value(getattr(clock, name).get(expert_id)) for name in CLOCK_ROWS},
    )
    policy = policy_state(coordinator)
    out['fold_cadence']['policy'] = type(None) if policy is None else _layout_of_value(policy.state_dict())
    out['fold_cadence']['live_accum'] = _layout_of_value(r.cadence_accum_now)
    for name in BOX_COLUMNS:
        value = getattr(r, name)
        if value is None:
            out['router_balancing'][name] = type(None)
        else:
            col = value[:, expert_id]
            out['router_balancing'][name] = _tensor_spec_layout(col.dtype, col.shape)
    out['publication_lineage']['bank'] = _export_bank_rows_layout(r.state, lid)
    for name in COORD_ROWS:
        value = getattr(coordinator, name, {}).get((runtime_index, expert_id))
        out['outer_momentum'][name] = _layout_of_value(value)
    out['outer_momentum']['macro_flip_history'] = {
        offset: _layout_of_value(value) for (ri, e, offset), value in coordinator.macro_flip_history.items()
        if (ri, e) == (runtime_index, expert_id)
    }
    out['restart_book'] = {
        name: bool for name in ('pending_anchor_resync', 'reset_incomplete')
    }
    out['restart_book']['bridge'] = _layout_of_value(_bridge_state(bridge, r.layer_ordinal, expert_id))
    return out


class SparkBlockOwner:
    def __init__(self, coordinator, *, bridge, run, geometry, read_router,
                 install_router, read_intake, install_intake, fold_policy=None):
        from mesh.runtime.fleet_handoff import validate_geometry
        validate_geometry(geometry, run)
        require(all(callable(f) for f in (read_router, install_router, read_intake, install_intake)),
                D.RETRY_UNAVAILABLE, 'physical router and both intake hooks are required')
        self.coordinator, self.bridge = coordinator, bridge
        self.run, self.geometry = S.RUN_OBJECTS.validate(run), geometry
        self.read_router, self.install_router = read_router, install_router
        self.read_intake, self.install_intake = read_intake, install_intake
        self.fold_policy = None
        if fold_policy is not None:
            from dataclasses import asdict
            from mesh.runtime.fleet_native_spark_policy import validate
            require(type(fold_policy) is dict and bridge is not None and bridge.coordinator is coordinator,
                D.REFUSED_BINDING)
            for runtime in coordinator.runtimes:
                validate(fold_policy,asdict(runtime.config),execution_recipe_id=fold_policy.get('execution_recipe_id'),
                    membership_epoch=bridge.membership_epoch)
            self.fold_policy = deepcopy(fold_policy)
        self.templates = {}
        # These layouts come from the receiver BEFORE it reads a source state.
        # Missing standby allocations cannot borrow layouts from a packet.
        for index, runtime in enumerate(coordinator.runtimes):
            for expert in runtime.owner_expert_ids:
                key = runtime.layer_ordinal, expert
                self.templates[key] = export_slot_layout(coordinator, index, expert, bridge=bridge)

    def _build_block_state_streaming(self, block, *, router_balancing, publication_lineage,
                                     consumed_vector, bookkeeping_vector):
        """Stream one slot at a time into encoded component rows to avoid 3-4x block RAM spikes."""
        from mesh.runtime.dyn_ownership.handoff import runtime_index
        from mesh.runtime.dyn_ownership.state import export_slot, pack as state_pack
        from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS, BlockInstallState
        require(type(consumed_vector) is bytes, D.REFUSED_BINDING)
        require(type(bookkeeping_vector) is bytes and bookkeeping_vector == consumed_vector, D.REFUSED_DIGEST)
        block_slots = sorted((l, e) for b, l, e in self.geometry.slots if b == block)
        require(block_slots, D.REFUSED_BINDING)
        components = {name: {} for name in A.COMPONENTS}
        total_slots = len(block_slots)
        last_log = time.monotonic()
        for idx, (layer, expert) in enumerate(block_slots, 1):
            raw_slot = export_slot(self.coordinator, runtime_index(self.coordinator, layer), expert, bridge=self.bridge)
            unpacked = V.unpack(state_pack(raw_slot))
            del raw_slot
            require(set(unpacked) == A.SLOT_COMPONENTS, D.REFUSED_DIGEST, 'exact slot component inventory differs')
            for name, val in unpacked.items():
                components[name][(layer, expert)] = A._master_bytes(val) if name == 'fp32_masters' else V.pack(val)
            del unpacked
            now = time.monotonic()
            if (now - last_log) >= 15.0:
                last_log = now
                print(
                    f"NATIVE_CAPTURE_BLOCK block={block} phase=export done={idx}/{total_slots}",
                    flush=True,
                )
        for name in ('evidence_watermarks', 'consumed_sequences'):
            components[name][None] = consumed_vector
        components['router_balancing'][None] = V.pack(V.unpack(state_pack(router_balancing)))
        components['publication_lineage'][None] = publication_lineage
        encoded = []
        for name in BLOCK_COMPONENTS:
            comp_map = components.pop(name)
            rows = [[None, None, data] if key is None else [*key, data]
                    for key, data in sorted(comp_map.items(),
                                            key=lambda kv: (-1, -1) if kv[0] is None else kv[0])]
            del comp_map
            encoded.append(BlockInstallState._encode_rows(rows))
            del rows
        state = BlockInstallState(self.geometry, block, tuple(encoded))
        state.check_consumed_vector(ids.cid(consumed_vector))
        return state

    def capture_initial_block(self, block):
        """Actual restored checkpoint before E has a head to pin.

        This capture has no publication authority. The supervisor compares it
        to the separately signed original checkpoint before signing a frame.
        """
        require(not getattr(self.coordinator,'_ownership_tainted',False),D.REFUSED_STATE)
        slots = {(l,e) for b,l,e in self.geometry.slots if b == block}
        require(slots and slots <= self.templates.keys(),D.REFUSED_CAPACITY)
        intake = self.read_intake(block)
        require(type(intake) is dict and set(intake) ==
            {'publication_lineage','consumed_sequences','evidence_watermarks'} and
            intake['consumed_sequences'] == intake['evidence_watermarks'] == cbor.encode([]),D.REFUSED_STATE)
        return self._build_block_state_streaming(
            block,
            router_balancing=self.read_router(block),
            publication_lineage=intake['publication_lineage'],
            consumed_vector=intake['consumed_sequences'],
            bookkeeping_vector=intake['evidence_watermarks'],
        )

    def capture_initial_block_digests(self, block):
        """Stream a second physical initial-block readback one slot at a time into per-(component, slot) SHA-256 digests."""
        from mesh.runtime.dyn_ownership.handoff import runtime_index
        from mesh.runtime.dyn_ownership.state import export_slot, pack as state_pack
        require(not getattr(self.coordinator, '_ownership_tainted', False), D.REFUSED_STATE)
        block_slots = sorted((l, e) for b, l, e in self.geometry.slots if b == block)
        require(block_slots and set(block_slots) <= self.templates.keys(), D.REFUSED_CAPACITY)
        intake = self.read_intake(block)
        require(type(intake) is dict and set(intake) ==
            {'publication_lineage', 'consumed_sequences', 'evidence_watermarks'} and
            intake['consumed_sequences'] == intake['evidence_watermarks'] == cbor.encode([]), D.REFUSED_STATE)
        digests = {name: {} for name in A.COMPONENTS}
        total_slots = len(block_slots)
        last_log = time.monotonic()
        for idx, (layer, expert) in enumerate(block_slots, 1):
            raw_slot = export_slot(self.coordinator, runtime_index(self.coordinator, layer), expert, bridge=self.bridge)
            unpacked = V.unpack(state_pack(raw_slot))
            del raw_slot
            require(set(unpacked) == A.SLOT_COMPONENTS, D.REFUSED_DIGEST, 'exact slot component inventory differs')
            for name, val in unpacked.items():
                payload = A._master_bytes(val) if name == 'fp32_masters' else V.pack(val)
                digests[name][(layer, expert)] = ids.sha256(payload)
                del payload
            del unpacked
            now = time.monotonic()
            if (now - last_log) >= 15.0:
                last_log = now
                print(
                    f"NATIVE_CAPTURE_INITIAL block={block} phase=readback_digests done={idx}/{total_slots}",
                    flush=True,
                )
        empty = intake['consumed_sequences']
        for name in ('evidence_watermarks', 'consumed_sequences'):
            digests[name][None] = ids.sha256(empty)
        router_bytes = V.pack(V.unpack(state_pack(self.read_router(block))))
        digests['router_balancing'][None] = ids.sha256(router_bytes)
        del router_bytes
        digests['publication_lineage'][None] = ids.sha256(intake['publication_lineage'])
        return digests

    def capture_block(self, block, *, head_bytes):
        from mesh.runtime.dyn_ownership.handoff import validate_exact_state
        from mesh.runtime.promotion_adoption import HEAD_RECORD
        require(not getattr(self.coordinator, '_ownership_tainted', False), D.REFUSED_STATE)
        run = S.RUN_OBJECTS.validate(self.run)
        self.coordinator.optimizer.drain_owner_lane(timeout_s=run['timing']['T_coll'] / 1000)
        head = HEAD_RECORD.decode(head_bytes)
        require(head['block'] == block, D.REFUSED_BINDING)
        require(type(head['term']) is int and head['term'] >= 0, D.REFUSED_TERM)
        intake = self.read_intake(block)
        require(type(intake) is dict and set(intake) ==
            {'publication_lineage', 'consumed_sequences', 'evidence_watermarks'}, D.REFUSED_BINDING)
        vector = cbor.encode(head['consumed_vector'])
        require(all(type(intake[k]) is bytes and intake[k] == vector for k in ('consumed_sequences', 'evidence_watermarks')),
                D.REFUSED_DIGEST, 'actual donor intake differs from committed cut')
        lineage = cbor.encode(dict(**S.binding_of(self.run), block=block,
            head_digest=ids.sha256(head_bytes), term=head['term'], fold_seq=head['fold_seq']))
        require(intake['publication_lineage'] == lineage, D.REFUSED_DIGEST,
                'physical publication ledger differs from the requested committed cut')
        state = self._build_block_state_streaming(
            block,
            router_balancing=self.read_router(block),
            publication_lineage=lineage,
            consumed_vector=vector,
            bookkeeping_vector=intake['evidence_watermarks'],
        )
        validate_exact_state(state, head_bytes=head_bytes, binding=S.binding_of(self.run), run_object=self.run)
        return state

    def capture_block_digests(self, block, *, head_bytes):
        """Stream a verified physical readback one slot at a time without holding a full-block CPU copy."""
        require(not getattr(self.coordinator, '_ownership_tainted', False), D.REFUSED_STATE)
        return self._capture_streaming_digests(block, head_bytes=head_bytes)

    def stop_after_handoff(self, block, *, own_bytes, head_bytes, participant_id, incarnation):
        from mesh.runtime.dyn_ownership.handoff import DonorCut
        from mesh.runtime.owner_assignment import OWN_ROW
        own = OWN_ROW.decode(own_bytes)
        require(own['block'] == block and own['state'] == 'HANDOFF' and
            (own['holder_pid'], own['holder_inc']) == (participant_id, incarnation), D.REFUSED_AUTH)
        state = self.capture_block(block, head_bytes=head_bytes)
        cut = DonorCut(head_bytes, cbor.encode(S.binding_of(self.run)), state, own['term'] - 1)
        cut.stop_after_commit(self.coordinator, own_bytes, donor_pid=participant_id,
                              donor_inc=incarnation, run_object=self.run)
        return state

    def _capture_streaming_digests(self, block, *, head_bytes):
        """Stream a second physical readback one slot at a time and return per-(component, slot) SHA-256 digests.

        Verifies every resident byte identically to capture_block() without holding
        a second full-block CPU copy alongside ``first`` and ``state``.
        """
        from mesh.runtime.dyn_ownership.handoff import runtime_index
        from mesh.runtime.dyn_ownership.state import export_slot, pack as state_pack
        from mesh.runtime.fleet_formats.adapters import COMPONENTS, SLOT_COMPONENTS, _master_bytes
        from mesh.runtime.promotion_adoption import HEAD_RECORD
        head = HEAD_RECORD.decode(head_bytes)
        run = S.RUN_OBJECTS.validate(self.run)
        self.coordinator.optimizer.drain_owner_lane(timeout_s=run['timing']['T_coll'] / 1000)
        intake = self.read_intake(block)
        require(type(intake) is dict and set(intake) == {'publication_lineage', 'consumed_sequences', 'evidence_watermarks'},
                D.REFUSED_RECEIPT, 'rank-one owner ledger requires exact intake records')
        lineage = cbor.encode(dict(**S.binding_of(self.run), block=block,
            head_digest=ids.sha256(head_bytes), term=head['term'], fold_seq=head['fold_seq']))
        require(intake['publication_lineage'] == lineage, D.REFUSED_DIGEST,
                'physical publication ledger differs from the requested committed cut')
        vector = cbor.encode(head['consumed_vector'])
        require(all(type(intake[k]) is bytes and intake[k] == vector for k in ('consumed_sequences', 'evidence_watermarks')),
                D.REFUSED_DIGEST, 'actual donor intake differs from committed cut')
        digests = {name: {} for name in COMPONENTS}
        block_slots = [(layer, expert) for b, layer, expert in self.geometry.slots if b == block]
        total_slots = len(block_slots)
        last_log = time.monotonic()
        for idx, (layer, expert) in enumerate(block_slots, 1):
            raw_slot = export_slot(self.coordinator, runtime_index(self.coordinator, layer), expert, bridge=self.bridge)
            unpacked = V.unpack(state_pack(raw_slot))
            del raw_slot
            require(set(unpacked) == SLOT_COMPONENTS, D.REFUSED_DIGEST, 'exact slot component inventory differs')
            for name, val in unpacked.items():
                payload = _master_bytes(val) if name == 'fp32_masters' else V.pack(val)
                digests[name][(layer, expert)] = ids.sha256(payload)
                del payload
            del unpacked
            now = time.monotonic()
            if (now - last_log) >= 15.0:
                last_log = now
                print(
                    f"NATIVE_INSTALL_BLOCK block={block} phase=readback_digests done={idx}/{total_slots}",
                    flush=True,
                )
        for name in ('evidence_watermarks', 'consumed_sequences'):
            digests[name][None] = ids.sha256(vector)
        router_bytes = V.pack(V.unpack(state_pack(self.read_router(block))))
        digests['router_balancing'][None] = ids.sha256(router_bytes)
        del router_bytes
        digests['publication_lineage'][None] = ids.sha256(lineage)
        return digests

    @staticmethod
    def _component_digests_of(state):
        import hashlib
        from mesh.runtime.fleet_formats.adapters import COMPONENTS
        digests = {name: {} for name in COMPONENTS}
        for name, raw in zip(COMPONENTS, state.components, strict=True):
            for layer, expert, data_view in state._iter_row_views(raw):
                key = None if layer is None and expert is None else (layer, expert)
                digests[name][key] = hashlib.sha256(data_view).digest()
        return digests

    def _verify_installed_readback_streaming(self, block, expected_state, *, head_bytes):
        """Stream an exact byte-for-byte physical readback against expected_state without holding a second whole block."""
        from mesh.runtime.dyn_ownership.handoff import runtime_index
        from mesh.runtime.dyn_ownership.state import export_slot, pack as state_pack
        from mesh.runtime.fleet_formats.adapters import COMPONENTS, SLOT_COMPONENTS, _master_bytes
        from mesh.runtime.promotion_adoption import HEAD_RECORD
        head = HEAD_RECORD.decode(head_bytes)
        run = S.RUN_OBJECTS.validate(self.run)
        require(expected_state.block == block and head['block'] == block, D.REFUSED_BINDING)
        require(type(head['term']) is int and head['term'] >= 0, D.REFUSED_TERM)
        self.coordinator.optimizer.drain_owner_lane(timeout_s=run['timing']['T_coll'] / 1000)
        intake = self.read_intake(block)
        require(type(intake) is dict and set(intake) == {'publication_lineage', 'consumed_sequences', 'evidence_watermarks'},
                D.REFUSED_RECEIPT, 'rank-one owner ledger requires exact intake records')
        vector = cbor.encode(head['consumed_vector'])
        require(all(type(intake[k]) is bytes and intake[k] == vector for k in ('consumed_sequences', 'evidence_watermarks')),
                D.REFUSED_DIGEST, 'actual donor intake differs from committed cut')
        lineage = cbor.encode(dict(**S.binding_of(self.run), block=block,
            head_digest=ids.sha256(head_bytes), term=head['term'], fold_seq=head['fold_seq']))
        require(intake['publication_lineage'] == lineage, D.REFUSED_DIGEST,
                'physical publication ledger differs from the requested committed cut')
        expected_raws = {name: expected_state.component(name) for name in COMPONENTS}
        expected_spans = {
            name: {(l, e): (start, end) for l, e, start, end in expected_state._iter_row_spans(expected_raws[name])}
            for name in COMPONENTS
        }
        def _span_matches(comp_name: str, key: tuple, payload: bytes) -> bool:
            span = expected_spans[comp_name].get(key)
            if span is None:
                return False
            start, end = span
            return (end - start) == len(payload) and expected_raws[comp_name].startswith(payload, start, end)
        block_slots = sorted((layer, expert) for b, layer, expert in self.geometry.slots if b == block)
        require(block_slots, D.REFUSED_BINDING)
        total_slots = len(block_slots)
        last_log = time.monotonic()
        for idx, (layer, expert) in enumerate(block_slots, 1):
            raw_slot = export_slot(self.coordinator, runtime_index(self.coordinator, layer), expert, bridge=self.bridge)
            unpacked = V.unpack(state_pack(raw_slot))
            del raw_slot
            require(set(unpacked) == SLOT_COMPONENTS, D.REFUSED_DIGEST, 'exact slot component inventory differs')
            for name, val in unpacked.items():
                payload = _master_bytes(val) if name == 'fp32_masters' else V.pack(val)
                require(_span_matches(name, (layer, expert), payload), D.REFUSED_DIGEST,
                        'native full physical install or readback differs')
                del payload
            del unpacked
            now = time.monotonic()
            if (now - last_log) >= 15.0:
                last_log = now
                print(
                    f"NATIVE_INSTALL_BLOCK block={block} phase=readback_exact done={idx}/{total_slots}",
                    flush=True,
                )
        for name in ('evidence_watermarks', 'consumed_sequences'):
            require(_span_matches(name, (None, None), vector), D.REFUSED_DIGEST,
                    'native full physical install or readback differs')
        router_bytes = V.pack(V.unpack(state_pack(self.read_router(block))))
        require(_span_matches('router_balancing', (None, None), router_bytes), D.REFUSED_DIGEST,
                'native full physical install or readback differs')
        del router_bytes
        require(_span_matches('publication_lineage', (None, None), lineage), D.REFUSED_DIGEST,
                'native full physical install or readback differs')

    def install_block(self, state, *, head_bytes, expected_digest):
        from mesh.runtime.dyn_ownership.handoff import runtime_index, validate_exact_state
        from mesh.runtime.dyn_ownership.state import export_slot, install_slot, pack, preflight_slot, unpack
        from mesh.runtime.promotion_adoption import HEAD_RECORD
        require(state.geometry == self.geometry and state.state_digest == expected_digest, D.REFUSED_DIGEST)
        t_install0 = time.monotonic()
        validate_exact_state(state, head_bytes=head_bytes, binding=S.binding_of(self.run), run_object=self.run)
        if time.monotonic() - t_install0 >= 5.0:
            print(
                f"NATIVE_INSTALL_BLOCK block={state.block} phase=validate_exact_state_done dt={time.monotonic() - t_install0:.1f}s",
                flush=True,
            )
        expected_block = state.block
        expected_digests = self._component_digests_of(state)
        slots = {(l, e) for b, l, e in self.geometry.slots if b == expected_block}
        require(slots <= self.templates.keys(), D.REFUSED_CAPACITY,
                'native target lacks independently configured physical standby rows')
        head = HEAD_RECORD.decode(head_bytes)
        lineage = cbor.encode(dict(**S.binding_of(self.run), block=expected_block,
            head_digest=ids.sha256(head_bytes), term=head['term'], fold_seq=head['fold_seq']))
        templates = {slot: self.templates[slot] for slot in slots}
        if self.fold_policy is not None:
            from mesh.runtime.fleet_native_spark_policy import receiver_templates
            templates = receiver_templates(self, state)
        # Stream component/layout/preflight checks one slot at a time so we never
        # hold a second 3-6 GiB unpacked copy of all slots simultaneously in RAM.
        state.check_consumed_vector(head['consumed_vector_cid'])
        require(set(templates) == slots, D.REFUSED_BINDING, 'receiver must pin every slot')
        components = {}
        for name in A.COMPONENTS:
            rows = {(l, e): view for l, e, view in state._iter_row_views(state.component(name))}
            expected_keys = {(None, None)} if name in ('evidence_watermarks', 'consumed_sequences') else set(slots)
            if name in ('router_balancing', 'publication_lineage'):
                expected_keys.add((None, None))
            require(rows.keys() == expected_keys, D.REFUSED_BINDING, f'complete component inventory differs: {name}')
            components[name] = rows
        require(bytes(components['publication_lineage'][None, None]) == lineage,
                D.REFUSED_BINDING, 'publication lineage differs from committed cut')
        expected_router = A.layout_of(V.unpack(self._pack(self.read_router(expected_block))))
        A.require_layout(V.unpack(bytes(components['router_balancing'][None, None])), expected_router)
        sorted_slots = sorted(slots)
        total_slots = len(sorted_slots)
        # Full layout + preflight is checked for EVERY slot before any master changes.
        last_log = time.monotonic()
        t_phase = last_log
        for idx, slot in enumerate(sorted_slots, 1):
            layer, expert = slot
            slot_val = {
                name: A._decode_slot_component(name, components[name][slot])
                for name in A.SLOT_COMPONENTS
            }
            A.require_layout(slot_val, templates[slot])
            require(len(slot_val['fp32_masters']) > 0, D.REFUSED_BINDING, 'receiver schema requires master projections')
            preflight_slot(
                self.coordinator, runtime_index(self.coordinator, layer), expert,
                unpack(V.pack(slot_val)), bridge=self.bridge,
            )
            del slot_val
            now = time.monotonic()
            if (now - last_log) >= 15.0:
                last_log = now
                print(
                    f"NATIVE_INSTALL_BLOCK block={expected_block} phase=preflight done={idx}/{total_slots}",
                    flush=True,
                )
        del templates
        if time.monotonic() - t_phase >= 5.0:
            print(
                f"NATIVE_INSTALL_BLOCK block={expected_block} phase=preflight_done dt={time.monotonic() - t_phase:.1f}s",
                flush=True,
            )
        from mesh.runtime.fleet_native_opening_numerical import enabled
        preserve_identical = enabled(self.run) and (head['term'], head['fold_seq']) == (1, 1)
        slots_slice = tuple(self.geometry.rank_slices((expected_block,))[0])
        require(any(selected == slots_slice for selected in state.geometry.rank_slices((state.block,))),
                D.REFUSED_BINDING, 'install slice differs from sealed geometry')
        require(not getattr(self.coordinator, '_ownership_tainted', False),
                D.REFUSED_STATE, 'tainted ownership state cannot install')
        router = unpack(bytes(components['router_balancing'][None, None]))
        intake = {
            name: bytes(components[name][None, None])
            for name in ('consumed_sequences', 'evidence_watermarks', 'publication_lineage')
        }
        del components
        read_slot = A.block_slot_reader(state)
        try:
            last_log = time.monotonic()
            t_phase = last_log
            for idx, (_, layer, expert) in enumerate(slots_slice, 1):
                index = runtime_index(self.coordinator, layer)
                payload = unpack(V.pack(read_slot(layer, expert)))
                if preserve_identical and expert in self.coordinator.runtimes[index].owner_expert_ids:
                    if pack(export_slot(self.coordinator, index, expert, bridge=self.bridge)) == pack(payload):
                        del payload
                        now = time.monotonic()
                        if (now - last_log) >= 15.0:
                            last_log = now
                            print(
                                f"NATIVE_INSTALL_BLOCK block={expected_block} phase=install done={idx}/{total_slots}",
                                flush=True,
                            )
                        continue
                install_slot(self.coordinator, index, expert, payload, bridge=self.bridge)
                del payload
                now = time.monotonic()
                if (now - last_log) >= 15.0:
                    last_log = now
                    print(
                        f"NATIVE_INSTALL_BLOCK block={expected_block} phase=install done={idx}/{total_slots}",
                        flush=True,
                    )
            del read_slot
            self.install_router(expected_block, router)
            require(pack(self.read_router(expected_block)) == pack(router),
                    D.REFUSED_DIGEST, 'router/balancing readback mismatch')
            self.install_intake(expected_block, dict(intake))
            require(self.read_intake(expected_block) == intake,
                    D.REFUSED_DIGEST, 'intake readback mismatch')
            if time.monotonic() - t_phase >= 5.0:
                print(
                    f"NATIVE_INSTALL_BLOCK block={expected_block} phase=install_done dt={time.monotonic() - t_phase:.1f}s",
                    flush=True,
                )
            t_phase = time.monotonic()
            self._verify_installed_readback_streaming(expected_block, state, head_bytes=head_bytes)
            if time.monotonic() - t_phase >= 5.0:
                print(
                    f"NATIVE_INSTALL_BLOCK block={expected_block} phase=readback_exact_done dt={time.monotonic() - t_phase:.1f}s",
                    flush=True,
                )
            import gc as _gc
            _gc.collect()
            second_digests = self._capture_streaming_digests(expected_block, head_bytes=head_bytes)
            require(second_digests == expected_digests, D.REFUSED_DIGEST,
                    'native full physical install or repeated readback differs')
            return state
        except BaseException:
            self.coordinator._ownership_tainted = True
            raise

    @staticmethod
    def _pack(value):
        from mesh.runtime.dyn_ownership.state import pack
        return pack(value)
