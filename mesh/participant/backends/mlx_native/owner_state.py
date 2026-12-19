"""Physical MLX owner rows in the original twelve-component I representation.

The independently accepted checkpoint supplies every owner-only tensor and
warm field. Learner factors and adapter moments are views of the actual native
session, never detached copies. This module grants no ownership or publication
authority and never initializes a missing master, moment, or counter.
"""
from copy import copy, deepcopy
from contextlib import nullcontext
import math
import struct

from mesh.control import schema as S
from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState, HEAD_RECORD
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D
from .owner import model_layer


FACTORS = dict(a_up='up_A', b_up='up_B', a_dn='dn_A', b_dn='dn_B')


def scalar(value):
    require(type(value) is V.TensorBytes and value.shape == () and
            value.dtype in ('int32', 'int64'), D.REFUSED_BINDING)
    return struct.unpack('<i' if value.dtype == 'int32' else '<q', value.data)[0]


class MLXBlockOwner:
    """One accepted 1/128 owner share on the real ResidentSession.

    All slot preflight and device uploads complete before installation swaps
    any resident reference. A readback fault taints the whole owner. Different
    block standby allocation and new per-expert scale execution require their
    own independently configured layouts; they cannot borrow a donor's layout.
    """
    def __init__(self, session, *, run, original):
        from .session import ResidentSession
        from mesh.runtime.fleet_native_handoff import geometry
        require(type(session) is ResidentSession and type(original) is BlockInstallState,
                D.REFUSED_BINDING)
        self.session, self.run = session, S.RUN_OBJECTS.validate(run)
        from .owner_optimizer import policy
        self.execution = policy(session.recipe['sync'])
        self.geometry, self.block = geometry(run), original.block
        require(original.geometry == self.geometry, D.REFUSED_BINDING)
        self.slots = {(l, e) for b, l, e in self.geometry.slots if b == self.block}
        legacy = self.run.get('native_owner_layout') == S.NATIVE_OWNER_LAYOUT_LEGACY
        require(len(self.slots) in (16, 17) if legacy else len(self.slots) >= 1, D.REFUSED_CAPACITY)
        self._pattern = getattr(session, 'pattern', None)
        self._num_experts = int(getattr(session, 'num_experts', 96))
        self.templates = {k: A.layout_of(A.slot_values(original, *k)) for k in self.slots}
        self._tainted, self._stopped = False, False
        self._leaves, self._live, self._live_specs = {}, {}, {}
        values = {k: A.slot_values(original, *k) for k in self.slots}
        self._tree = self._upload(values)
        self._globals = {name: next(raw for l, e, raw in original._rows(original.component(name))
                                   if l is None) for name in ('router_balancing', 'publication_lineage',
                                                            'consumed_sequences', 'evidence_watermarks')}
        self._router = A.layout_of(V.unpack(self._globals['router_balancing']))
        self._bind(values)
        self._check(self.block)
        require(self._physical().to_bytes() == original.to_bytes(),
                D.REFUSED_DIGEST, 'native owner checkpoint differs from actual learner/optimizer state')

    def _upload(self, value):
        if type(value) is V.TensorBytes:
            if not value.data:return value
            name = str(len(self._leaves))
            self._leaves[name] = self._device(value)
            require(self._capture(self._leaves[name], value) == value, D.REFUSED_DIGEST)
            return ('mlx-owner-leaf-v1', name, value.dtype, value.shape)
        if type(value) is dict:
            return {k: self._upload(value[k]) for k in sorted(value, key=V.pack)}
        if type(value) in (tuple, list):
            return type(value)(self._upload(v) for v in value)
        return deepcopy(value)

    @staticmethod
    def _device(value):
        import mlx.core as mx
        if value.dtype != 'float64' and hasattr(mx, value.dtype):
            from .native import to_device
            return to_device(value)
        # Metal has no FP64 arithmetic. Exact FP64 warm bookkeeping is opaque
        # uint8 storage, without rounding it into a different numerical type.
        import numpy as np
        return mx.array(np.frombuffer(value.data, np.uint8).copy()).reshape(
            value.shape+(V.ITEMSIZE[value.dtype],))

    @staticmethod
    def _capture(array, template):
        import mlx.core as mx
        if template.dtype == 'float64' or not hasattr(mx, template.dtype):
            import numpy as np
            require(array.dtype == mx.uint8 and tuple(array.shape) ==
                template.shape+(V.ITEMSIZE[template.dtype],), D.REFUSED_BINDING)
            mx.eval(array)
            return V.TensorBytes(template.dtype, template.shape, np.asarray(array).tobytes())
        from .native import from_device
        return from_device(array, V.TensorSpec('owner', template.dtype, template.shape,
            tuple('axis'+str(i) for i in range(len(template.shape)))))

    def _decode(self, tree):
        if type(tree) is tuple and len(tree) == 4 and tree[0] == 'mlx-owner-leaf-v1':
            _, name, dtype, shape = tree
            template = V.TensorLayout(dtype, shape)
            return self._capture(self._array(name), template)
        if type(tree) is dict:return {k: self._decode(v) for k, v in tree.items()}
        if type(tree) in (tuple, list):return type(tree)(self._decode(v) for v in tree)
        return deepcopy(tree)

    def _array(self, name):
        if name not in self._live:return self._leaves[name]
        kind, param, expert, field = self._live[name]
        value = self.session.model.params[param] if kind == 'factor' else self.session.optimizer_state[param][field]
        return value[expert]

    def _native(self, tree):
        if type(tree) is tuple and len(tree) == 4 and tree[0] == 'mlx-owner-leaf-v1':
            return self._array(tree[1])
        if type(tree) is dict:return {k:self._native(v) for k,v in tree.items()}
        if type(tree) in (tuple,list):return type(tree)(self._native(v) for v in tree)
        return tree

    def gradient_specs(self):
        return {f'{l}:{e}:{p}':tuple(self._native(self._tree[l,e]['fp32_masters'][p]).shape)
                for l,e in self.slots for p in ('up','down')}

    def prepare_fold(self, cohorts, *, owner_composer, boundary=lambda _: None, _record_intake=None):
        """Actual native fold preparation; no owner row or E head is changed.

        The caller's original set consumer owns admission and publication.
        Keeping preparation pure lets an unknown/refused E operation retain
        its exact candidate without allowing training to consume new bases.
        Exact install still needs the independently accepted complete source.
        """
        import mlx.core as mx
        from .owner_fold import MainOwnerFold, PreparedOwnerFold
        self._check(self.block)
        require(not self._stopped and self.execution is not None and self.execution['v'] == 2,
                D.REFUSED_POLICY, 'separately signed native main fold policy required')
        require(type(cohorts) is dict and cohorts and set(cohorts) <= self.slots and callable(boundary),
                D.REFUSED_BINDING)
        require(_record_intake is None or callable(_record_intake), D.REFUSED_BINDING)
        fold = MainOwnerFold(self.execution, xp=mx)
        before = self._physical()
        changed = {}
        def captured(value):
            if hasattr(value, 'dtype') and hasattr(value, 'shape'):
                dtype = next((name for name in ('float32', 'bfloat16', 'int8', 'int32', 'int64')
                              if value.dtype == getattr(mx, name)), None)
                require(dtype is not None, D.REFUSED_BINDING)
                return self._capture(value, V.TensorLayout(dtype, tuple(value.shape)))
            if type(value) is dict:return {k:captured(v) for k, v in value.items()}
            if type(value) in (list, tuple):return type(value)(captured(v) for v in value)
            return deepcopy(value)
        for key in sorted(cohorts):
            boundary('owner-fold-source:' + str(key))
            row = self._native(self._tree[key])
            # Main stages the current physical owner target immediately before
            # aggregation if no target is pending. This is a reference to the
            # actual received/trained masters, never a synthesized initializer.
            row = dict(row, outer_momentum=dict(row['outer_momentum']))
            if row['outer_momentum']['pending_owner_full_targets'] is None:
                row['outer_momentum']['pending_owner_full_targets'] = (
                    scalar(A.slot_values(before, *key)['fold_cadence']['base_versions']),
                    tuple(row['fp32_masters'][p] for p in ('up', 'down')))
            staged = fold.stage(row, cohorts[key], owner_composer=owner_composer, boundary=boundary)
            codes, alphas, _ = fold.quantize(staged, capture=captured)
            output = A.slot_values(before, *key)
            output['fp32_masters'] = captured(staged['fp32_masters'])
            for name in ('owner_factor_anchors', 'owner_master_anchors',
                         'owner_outer_momentum', 'pending_owner_full_targets'):
                output['outer_momentum'][name] = captured(staged['outer_momentum'][name])
            old_scales = tuple(output['publication_lineage']['bank']['a_' + p].data for p in ('up', 'dn'))
            from mesh.runtime.dyn_ownership.state import pack
            for index, name in enumerate(('up', 'dn')):
                bank = output['publication_lineage']['bank']
                bank['t_' + name] = V.unpack(pack(codes[index]))
                bank['a_' + name] = V.TensorBytes('float32', (), struct.pack('<f', alphas[index]))
            cadence = output['fold_cadence']
            for name, increment in (('base_versions', 1), ('scale_versions', int(old_scales != tuple(
                    output['publication_lineage']['bank']['a_' + p].data for p in ('up', 'dn'))))):
                old = scalar(cadence[name])
                require(cadence[name].dtype == 'int64' and 0 <= old <= (1 << 63) - 1 - increment,
                        D.REFUSED_LIMIT)
                cadence[name] = V.TensorBytes('int64', (), struct.pack('<q', old + increment))
            changed[key] = output
            if _record_intake is not None:
                # The actual numerical path has read back the staged masters,
                # codec and all warm rows. Observe THAT completed cohort;
                # finalize independently writes its consumption ledger later.
                _record_intake(key, cohorts[key])
        boundary('owner-fold-readback')
        require(self._physical().to_bytes() == before.to_bytes(), D.REFUSED_PREDECESSOR,
                'physical native owner changed during fold preparation')
        return PreparedOwnerFold(before, changed, ids.sha256(V.pack(self.execution)))

    def prepare_evidence_fold(self, *, key, evidence, owner_composer, source_step, activation_step, update_id,
                              assignment=None,
                              min_participants=None,
                              required_participants=None, boundary=lambda _: None):
        """The original main 128-slot FHE interface at the same native boundary."""
        from mesh.runtime.async_expert_state import ExpertStateKey
        from .owner_fold import EVIDENCE_KIND, ROUND_KINDS, decode_absolute, preflight_absolute
        self._check(self.block)
        require(self.execution is not None and self.execution['v'] == 2 and
            self.execution['fold']['kind'] in (EVIDENCE_KIND, *ROUND_KINDS), D.REFUSED_POLICY,
            'main FHE folding requires its separately signed membership epoch')
        require(type(key) is ExpertStateKey and type(key.layer_index) is int and type(key.expert_id) is int and
            (key.layer_index, key.expert_id) in self.slots and type(owner_composer) is int and
            0 <= owner_composer < 128 and type(evidence) is tuple and len(evidence) == 128, D.REFUSED_BINDING)
        required = set() if required_participants is None else required_participants
        require(type(required) in (set, frozenset) and
            all(type(i) is int and 0 <= i < 128 for i in required), D.REFUSED_BINDING)
        minimum = 128 if min_participants is None else min_participants
        present = {i for i, a in enumerate(evidence) if a is not None}
        require(type(minimum) is int and 1 <= minimum <= 128 and len(present) >= minimum and
            required <= present and owner_composer in present, D.REFUSED_CAPACITY)
        pat = getattr(self, '_pattern', None)
        position = model_layer(key.layer_index, pattern=pat)
        identity, checksum, _, _ = self.session.expert_metadata[position, key.expert_id]
        config = self.execution['config']
        row = self._native(self._tree[key.layer_index, key.expert_id])
        up, down = row['fp32_masters']['up'], row['fp32_masters']['down']
        require(down.shape == (up.shape[1], up.shape[0]), D.REFUSED_BINDING)
        expected = dict(run_id=self.run['run_id'], key=key,
            membership_epoch=self.execution['fold']['membership_epoch'], base_version=identity['base_version'],
            checksum=checksum, adapter_scaling=config['adapter_scaling'], rank=config['rank'],
            width=up.shape[1], hidden=up.shape[0])
        # A late bad row must not cause earlier foreign rows to allocate any
        # device storage. All identities/layouts are preflighted first.
        for composer in sorted(present):
            m = preflight_absolute(evidence[composer], **expected)
            require(m.composer_id == composer, D.REFUSED_BINDING,
                    'FHE roster slot differs from its original composer')
        from .owner_round import preflight, finalize
        original = A.slot_values(self._physical(), key.layer_index, key.expert_id)
        round_ = preflight(original, evidence, key=key, source_step=source_step,
            activation_step=activation_step, update_id=update_id)
        if self.execution['fold']['v'] == 4:
            from .owner_cold import preflight as cold_preflight
            cold_preflight(original, config=config, policy=self.execution['fold'])
        complete = self.execution['fold']['kind'] in ROUND_KINDS
        if complete:
            from mesh.runtime.owner_assignment import BlockAssignment
            require(type(assignment) is BlockAssignment and assignment.geometry == self.geometry and
                assignment.binding == S.binding_of(self.run) and
                assignment.physical_owner(key.expert_id, layer_index=key.layer_index) == owner_composer,
                D.REFUSED_BINDING)
        cohort = []
        for composer in sorted(present):
            boundary('owner-fold-evidence:' + str(composer))
            a = evidence[composer]
            value = decode_absolute(a, **expected)
            cohort.append(value)
        from mesh.runtime.native_fold_intake import MLXFoldIntake
        intake = MLXFoldIntake((key.layer_index, key.expert_id)) if complete else None
        result = self.prepare_fold({(key.layer_index, key.expert_id):tuple(cohort)},
            owner_composer=owner_composer, boundary=boundary,
            _record_intake=None if intake is None else intake.record)
        from dataclasses import replace
        slot = key.layer_index, key.expert_id
        if not complete:
            return replace(result, round=round_)
        output, artifact = finalize(original, result.rows[slot], round_,
            run=self.run, policy=self.execution['fold'], assignment=assignment,
            block=self.block, checksum=checksum)
        boundary('owner-fold-round-readback')
        return replace(result, rows={slot:output}, round=round_, artifact=artifact, intake=intake.capture(output))

    def validate_window(self, window):
        """A receiver never fills missing historical gradient mass with zero."""
        import mlx.core as mx
        require(self.execution is not None and type(window.owner_gradients) is dict,D.REFUSED_POLICY)
        n_experts = getattr(self, '_num_experts', 96)
        pat = getattr(self, '_pattern', None)
        for counts in window.counts.values():
            require(counts.shape == (n_experts,) and counts.dtype in (mx.int32,mx.int64) and
                    bool(mx.all(counts >= 0)),D.REFUSED_BINDING)
        expected = {f'{l}:{e}:{p}' for l,e in self.slots if model_layer(l, pattern=pat) in window.counts and
                    int(window.counts[model_layer(l, pattern=pat)][e].item()) > 0 for p in ('up','down')}
        require(set(window.owner_gradients) == expected,D.REFUSED_BINDING,
                'partial owned route/gradient inventory differs')
        specs = self.gradient_specs()
        for key,value in window.owner_gradients.items():
            require(value.shape == specs[key] and value.dtype == mx.float32 and
                    bool(mx.all(mx.isfinite(value))),D.REFUSED_BINDING)

    def stage_optimizer(self, window, *, rates, boundary):
        """Native candidate only; session.step swaps it with learner state."""
        import mlx.core as mx
        from .owner_optimizer import MainOwnerOptimizer
        require(self.execution is not None and not self._tainted and not self._stopped and
            window.ready and type(window.owner_gradients) is dict and '__owner__' in rates, D.REFUSED_POLICY)
        self.validate_window(window)
        rows = self._native(self._tree)
        pat = getattr(self, '_pattern', None)
        counts = {(l,e):int(window.counts[model_layer(l, pattern=pat)][e].item())
                  if model_layer(l, pattern=pat) in window.counts else 0 for l,e in self.slots}
        gradients = {}
        for key,value in window.owner_gradients.items():
            require(key in self.gradient_specs(), D.REFUSED_BINDING)
            l,e,p = key.split(':')
            gradients.setdefault((int(l),int(e)),{})[p] = value
        updated = MainOwnerOptimizer(self.execution,xp=mx).stage(rows,gradients,
            scheduled_lr=rates['__owner__'],counts=counts,boundary=boundary)
        candidate = copy(self)
        candidate._tree = deepcopy(self._tree)
        candidate._leaves = dict(self._leaves)
        candidate._live, candidate._live_specs = dict(self._live), dict(self._live_specs)
        def store(old,value):
            if hasattr(value,'dtype') and hasattr(value,'shape'):
                if type(old) is tuple and len(old) == 4 and old[0] == 'mlx-owner-leaf-v1':
                    require(old[1] not in candidate._live and tuple(value.shape) == old[3] and
                        value.dtype == getattr(mx,old[2]), D.REFUSED_BINDING)
                    candidate._leaves[old[1]] = value
                    return old
                name = str(len(candidate._leaves)+len(candidate._live))
                require(name not in candidate._leaves and name not in candidate._live, D.REFUSED_BINDING)
                dtype = next(k for k in ('float32','int8','int64') if value.dtype == getattr(mx,k))
                candidate._leaves[name] = value
                return ('mlx-owner-leaf-v1',name,dtype,tuple(value.shape))
            if type(value) is dict:
                old = old if type(old) is dict else {}
                return {k:store(old.get(k),v) for k,v in value.items()}
            if type(value) in (list,tuple):return type(value)(value)
            return value
        for key,row in updated.items():
            for field in ('fp32_masters','optimizer_moments'):
                candidate._tree[key][field] = store(candidate._tree[key][field],row[field])
            cadence = candidate._tree[key]['fold_cadence']
            def scalar_update(name, number):
                ref = cadence[name]
                require(type(ref) is tuple and len(ref) == 4 and ref[0] == 'mlx-owner-leaf-v1' and
                    ref[1] not in candidate._live and ref[3] == (), D.REFUSED_BINDING)
                raw = V.TensorBytes(ref[2],(),struct.pack('<d' if ref[2] == 'float64' else '<q',number))
                value = self._device(raw)
                require(self._capture(value,raw) == raw,D.REFUSED_DIGEST)
                candidate._leaves[ref[1]] = value
            for name in ('assignment_counts','total_assignment_counts'):
                old = scalar(self._decode(cadence[name]))
                require(0 <= old <= (1 << 63)-1-counts[key], D.REFUSED_LIMIT)
                scalar_update(name,old+counts[key])
            scalar_update('step_assignment_counts',counts[key])
            old_decay = self._decode(cadence['decay_products'])
            require(old_decay.dtype == 'float64' and old_decay.shape == (),D.REFUSED_BINDING)
            previous_decay = struct.unpack('<d',old_decay.data)[0]
            require(math.isfinite(previous_decay) and previous_decay >= 0,D.REFUSED_STATE)
            decay = 1.-rates['__owner__']*self.execution['config']['base_weight_decay']
            require(decay > 0,D.REFUSED_POLICY)
            scalar_update('decay_products',previous_decay*decay)
        def layout(tree):
            if type(tree) is tuple and len(tree) == 4 and tree[0] == 'mlx-owner-leaf-v1':
                return V.TensorLayout(tree[2],tree[3])
            if type(tree) is dict:return {k:layout(v) for k,v in tree.items()}
            if type(tree) in (list,tuple):return type(tree)(layout(v) for v in tree)
            return A.layout_of(tree)
        # A first real optimizer step can materialize main's lazy moments.
        # Receiver layouts follow only these locally configured allocations,
        # never an incoming packet or a donor-supplied shape.
        candidate.templates = {k:layout(v) for k,v in candidate._tree.items()}
        mx.eval(candidate._leaves)
        return candidate

    def _view(self, tree, reference, expected):
        require(type(tree) is tuple and tree[0] == 'mlx-owner-leaf-v1', D.REFUSED_BINDING)
        name = tree[1]
        self._live[name] = reference
        self._live_specs[name] = V.TensorLayout(expected.dtype, expected.shape)
        require(self._capture(self._array(name), expected) == expected, D.REFUSED_DIGEST,
                'native owner adapter/optimizer differs from independently accepted checkpoint')
        del self._leaves[name]

    def _bind(self, values):
        pat = getattr(self, '_pattern', None)
        for (layer, expert), row in values.items():
            tree = self._tree[layer, expert]
            require(set(row['fp32_masters']) == {'up', 'down'}, D.REFUSED_BINDING)
            require(set(row['adapter_optimizer']) == set(FACTORS), D.REFUSED_BINDING)
            pos = model_layer(layer, pattern=pat)
            for main, native in FACTORS.items():
                name = f'layers.{pos}.experts.{native}'
                require(name in self.session.specs and name in self.session.optimizer_state and
                    self.session.recipe['groups'][name]['algorithm'] == 'adapter_adamw', D.REFUSED_POLICY)
                self._view(tree['adapter_weights'][main], ('factor', name, expert, None),
                           row['adapter_weights'][main])
                opt = row['adapter_optimizer'][main]
                require(set(opt) == {'moments', 'master', 'scales'} and
                    type(opt['moments']) is tuple and len(opt['moments']) == 2, D.REFUSED_BINDING)
                for index, field in enumerate(('m', 'v')):
                    self._view(tree['adapter_optimizer'][main]['moments'][index],
                        ('optimizer', name, expert, field), opt['moments'][index])
                if opt['master'] is not None:
                    self._view(tree['adapter_optimizer'][main]['master'], ('factor', name, expert, None), opt['master'])
                if opt['scales'] is not None:
                    self._view(tree['adapter_optimizer'][main]['scales'],
                        ('optimizer', name, expert, 'scales'), opt['scales'])
                else:
                    require('scales' not in self.session.optimizer_state[name], D.REFUSED_BINDING)
                step = self.session.optimizer_state[name]['step'][expert]
                require(scalar(self._capture(step, row['optimizer_steps']['steps'])) ==
                        scalar(row['optimizer_steps']['steps']), D.REFUSED_DIGEST)
            first = f'layers.{pos}.experts.up_A'
            self._view(tree['optimizer_steps']['steps'], ('optimizer', first, expert, 'step'),
                       row['optimizer_steps']['steps'])

    def check_readback(self, block):
        require(block == self.block and not self._tainted and
            not self.session._active and not self.session._checkpointing, D.REFUSED_STATE)

    def _check(self, block):
        self.check_readback(block)
        require(self.session.window.microsteps == 0, D.REFUSED_STATE)

    def _physical(self):
        pat = getattr(self, '_pattern', None)
        from .owner import positions as _moe_positions
        n_moe_layers = len(_moe_positions(pat))
        values = self._decode(self._tree)
        for (layer, expert), row in values.items():
            pos = model_layer(layer, pattern=pat)
            original = self.session.capture_expert(pos, expert)
            bank = row['publication_lineage']['bank']
            for direction, main in (('up', 'up'), ('down', 'dn')):
                require(bank['t_'+main] == original.codes[direction], D.REFUSED_DIGEST,
                        'native physical base differs from the accepted full owner state')
                received = bank['a_'+main]
                require(received.dtype == 'float32' and len(received.data) == 4 and
                    received.data == original.scales.data[(0 if direction == 'up' else 4):
                                                         (4 if direction == 'up' else 8)], D.REFUSED_DIGEST)
            cadence = row['fold_cadence']
            for native in FACTORS.values():
                step = self.session.optimizer_state[f'layers.{pos}.experts.{native}']['step'][expert]
                require(self._capture(step, row['optimizer_steps']['steps']) == row['optimizer_steps']['steps'],
                        D.REFUSED_DIGEST, 'native adapter step rows disagree')
            require((scalar(cadence['base_versions']), scalar(cadence['scale_versions']),
                     scalar(cadence['head_epochs'])) == (original.identity.base_version,
                    original.identity.scale_version, original.identity.head_epoch), D.REFUSED_DIGEST)
            # Factored carry stays exact; a changed native carry cannot hide
            # behind an old main restart/carry inventory.
            if original.carry.data:
                carries = [row['adapter_weights'].get('carry_'+name) for name in FACTORS]
                require(all(type(v) is V.TensorBytes for v in carries) and
                        b''.join(v.data for v in carries) == original.carry.data, D.REFUSED_DIGEST)
        router = V.unpack(self._globals['router_balancing'])
        require(type(router) is dict and set(router) == set(range(n_moe_layers)), D.REFUSED_BINDING,
                'native owner source must name every actual router row')
        for layer, template in router.items():
            router[layer] = self._capture(self.session.model.beta[model_layer(layer, pattern=pat)], template)
        require(self._globals['consumed_sequences'] == self._globals['evidence_watermarks'], D.REFUSED_DIGEST)
        return A.create_block(geometry=self.geometry, block=self.block, slots=values,
            router_balancing=router, publication_lineage=self._globals['publication_lineage'],
            consumed_vector=self._globals['consumed_sequences'],
            bookkeeping_vector=self._globals['evidence_watermarks'], state_type=BlockInstallState)

    def capture_initial_block(self, block):
        self._check(block)
        require(self._globals['consumed_sequences'] == cbor.encode([]), D.REFUSED_STATE)
        return self._physical()

    def capture_block(self, block, *, head_bytes):
        from mesh.runtime.dyn_ownership.exact import validate_exact_state
        self._check(block)
        state = self._physical()
        validate_exact_state(state, head_bytes=head_bytes, binding=S.binding_of(self.run), run_object=self.run)
        return state

    def install_block(self, state, *, head_bytes, expected_digest, commit_guard=nullcontext):
        """Stage the complete native receiver before changing any live row."""
        from .native import to_device
        from .session import projection_factory
        from .projections import FP32ScaleProjection
        from .research_loader import load_research
        from mesh.runtime.dyn_ownership.exact import validate_exact_state
        import mlx.core as mx
        import numpy as np
        require(callable(commit_guard), D.REFUSED_BINDING)
        self._check(state.block)
        require(not self._stopped, D.REFUSED_STATE)
        require(state.geometry == self.geometry and state.state_digest == expected_digest,
                D.REFUSED_DIGEST)
        validate_exact_state(state, head_bytes=head_bytes, binding=S.binding_of(self.run), run_object=self.run)
        lineage = cbor.encode(dict(**S.binding_of(self.run), block=state.block,
            head_digest=ids.sha256(head_bytes), term=HEAD_RECORD.decode(head_bytes)['term'],
            fold_seq=HEAD_RECORD.decode(head_bytes)['fold_seq']))
        templates = self.templates
        if self.execution is not None and self.execution.get('fold', {}).get('v') in (3, 4):
            from .owner_round import receiver_templates
            # The alternate bridge grammar needs only metadata. Do not copy
            # every received/resident FP32 master merely to preflight four
            # small ledger fields; the complete original A.prepare_block and
            # physical double readback still run below.
            fields = ('restart_book', 'fold_cadence') + (
                ('outer_momentum',) if self.execution['fold']['v'] == 4 else ())
            incoming = {name:{(l,e):V.unpack(raw) for l,e,raw in state._rows(state.component(name))
                              if l is not None} for name in fields}
            require(all(self.slots <= set(rows) for rows in incoming.values()), D.REFUSED_BINDING)
            rows = {k:{name:incoming[name][k] for name in incoming} for k in self.slots}
            previous = {k:dict(restart_book=dict(bridge=self._decode(self._tree[k]['restart_book']['bridge'])),
                fold_cadence={name:self._decode(self._tree[k]['fold_cadence'][name])
                              for name in (('base_versions','scale_versions','epochs','head_epochs')
                                  if self.execution['fold']['v'] == 4 else ('base_versions','scale_versions'))})
                for k in self.slots}
            if self.execution['fold']['v'] == 4:
                for k in self.slots:
                    previous[k]['outer_momentum'] = dict(owner_factor_anchors=
                        self._decode(self._tree[k]['outer_momentum']['owner_factor_anchors']))
            templates = receiver_templates(self.templates, rows, policy=self.execution['fold'], previous=previous)
        prepared = A.prepare_block(state, expected_digest=expected_digest,
            expected_slots=templates, expected_router=self._router,
            expected_lineage=lineage, consumed_vector_cid=HEAD_RECORD.decode(head_bytes)['consumed_vector_cid'])
        candidate = copy(self.session)
        candidate.model = copy(self.session.model)
        candidate.model.params = dict(self.session.model.params)
        candidate.model.experts = dict(self.session.model.experts)
        candidate.model.beta = dict(self.session.model.beta)
        candidate.optimizer_state = {n: dict(v) for n, v in self.session.optimizer_state.items()}
        candidate.expert_metadata = deepcopy(self.session.expert_metadata)
        ternary = load_research('ternary')
        construct_projection = projection_factory(self.session.recipe)
        def replaced(array, expert, received):
            value = to_device(received)
            require(tuple(value.shape) == tuple(array.shape[1:]) and value.dtype == array.dtype,
                    D.REFUSED_BINDING)
            result = mx.concatenate((array[:expert], value[None], array[expert+1:]), axis=0)
            require(self._capture(result[expert], received) == received, D.REFUSED_DIGEST)
            return result
        pat = getattr(self, '_pattern', None)
        for (layer, expert), row in sorted(prepared.slots.items()):
            position = model_layer(layer, pattern=pat)
            for main, native in FACTORS.items():
                name = f'layers.{position}.experts.{native}'
                candidate.model.params[name] = replaced(candidate.model.params[name], expert, row['adapter_weights'][main])
                target = candidate.optimizer_state[name]
                for i, field in enumerate(('m', 'v')):
                    target[field] = replaced(target[field], expert, row['adapter_optimizer'][main]['moments'][i])
                target['step'] = replaced(target['step'], expert, row['optimizer_steps']['steps'])
                if row['adapter_optimizer'][main]['scales'] is not None:
                    target['scales'] = replaced(target['scales'], expert, row['adapter_optimizer'][main]['scales'])
            old = candidate.model.experts[position]
            if hasattr(old, '_nax_up_int2b'):
                from . import nax_grouped_experts as _nax
                bank = row['publication_lineage']['bank']
                u_alpha_tb = bank['a_up']
                d_alpha_tb = bank['a_dn']
                require(u_alpha_tb.dtype == 'float32' and len(u_alpha_tb.data) == 4, D.REFUSED_BINDING)
                require(d_alpha_tb.dtype == 'float32' and len(d_alpha_tb.data) == 4, D.REFUSED_BINDING)
                u_scale = struct.unpack('<f', u_alpha_tb.data)[0]
                d_scale = struct.unpack('<f', d_alpha_tb.data)[0]
                if self.session.recipe['version'] != 'main-mlx-v2':
                    require(u_scale == old.up.alpha and d_scale == old.dn.alpha, D.REFUSED_POLICY,
                            'changed scale requires a signed FP32 projection recipe')
                u_code = bank['t_up']
                d_code = bank['t_dn']
                require(u_code.dtype == 'int8' and d_code.dtype == 'int8', D.REFUSED_BINDING)
                u_i8 = np.frombuffer(u_code.data, np.int8).reshape(u_code.shape)
                d_i8 = np.frombuffer(d_code.data, np.int8).reshape(d_code.shape)
                u_row = _nax.pack_i8_to_nax_int2b(u_i8, transpose=False)
                d_row = _nax.pack_i8_to_nax_int2b(d_i8, transpose=True)
                new_exp = copy(old)
                new_exp._nax_up_int2b = mx.concatenate(
                    (old._nax_up_int2b[:expert], u_row[None], old._nax_up_int2b[expert + 1:]), axis=0
                )
                new_exp._nax_dn_t_int2b = mx.concatenate(
                    (old._nax_dn_t_int2b[:expert], d_row[None], old._nax_dn_t_int2b[expert + 1:]), axis=0
                )
                u_sc_arr = mx.array([u_scale], dtype=mx.float32)
                d_sc_arr = mx.array([d_scale], dtype=mx.float32)
                new_exp._nax_up_alpha = mx.concatenate(
                    (old._nax_up_alpha[:expert], u_sc_arr, old._nax_up_alpha[expert + 1:]), axis=0
                )
                new_exp._nax_dn_alpha = mx.concatenate(
                    (old._nax_dn_alpha[:expert], d_sc_arr, old._nax_dn_alpha[expert + 1:]), axis=0
                )
                mx.eval(
                    new_exp._nax_up_int2b,
                    new_exp._nax_dn_t_int2b,
                    new_exp._nax_up_alpha,
                    new_exp._nax_dn_alpha,
                )
                candidate.model.experts[position] = new_exp
            else:
                banks = []
                for direction, main, current in (('up', 'up', old.up), ('down', 'dn', old.dn)):
                    bank = row['publication_lineage']['bank']
                    alpha = bank['a_'+main]
                    require(alpha.dtype == 'float32' and len(alpha.data) == 4, D.REFUSED_BINDING)
                    scale = struct.unpack('<f', alpha.data)[0]
                    if self.session.recipe['version'] == 'main-mlx-v2':
                        require(type(current) is FP32ScaleProjection, D.REFUSED_POLICY)
                        alphas = list(current.alpha)
                        alphas[expert] = scale
                        scale = tuple(alphas)
                    else:
                        # The original selected-B numerical recipe is unchanged.
                        require(scale == current.alpha, D.REFUSED_POLICY,
                                'changed scale requires a signed FP32 projection recipe')
                    code = bank['t_'+main]
                    require(code.dtype == 'int8', D.REFUSED_BINDING)
                    packed = ternary.pack2(np.frombuffer(code.data, np.int8).reshape(code.shape))
                    value = V.TensorBytes('int32', tuple(packed.shape), packed.astype('<u4').tobytes())
                    words = replaced(current.words.view(mx.int32), expert, value).view(mx.uint32)
                    banks.append(construct_projection(words, scale, retain_transpose=direction == 'up'))
                candidate.model.experts[position] = ternary.AppleExpertLayer(*banks, {}, metal_routing=True)
            identity, _, scales, carry = candidate.expert_metadata[position, expert]
            scales = V.TensorBytes('float32', (2,), row['publication_lineage']['bank']['a_up'].data+
                                   row['publication_lineage']['bank']['a_dn'].data)
            cadence = row['fold_cadence']
            identity.update(base_version=scalar(cadence['base_versions']),
                            scale_version=scalar(cadence['scale_versions']), head_epoch=scalar(cadence['head_epochs']))
            from mesh.runtime.federated_relora_state import federated_expert_state_checksum
            import torch
            codes = row['publication_lineage']['bank']
            # The original FRS checksum and pair8 encoder still operate on
            # received host bits; owner matrix computation stays native.
            checksum = federated_expert_state_checksum(
                torch.frombuffer(bytearray(codes['t_up'].data+codes['t_dn'].data), dtype=torch.int8),
                torch.frombuffer(bytearray(scales.data), dtype=torch.float32),
                torch.frombuffer(bytearray(carry.data), dtype=torch.float32) if carry.data else torch.empty(0),
                scale_version=identity['scale_version'])
            candidate.expert_metadata[position, expert] = (identity, checksum, scales, carry)
        for layer, value in prepared.router_balancing.items():
            pos = model_layer(layer, pattern=pat)
            old = candidate.model.beta[pos]
            new = to_device(value)
            require(tuple(new.shape) == tuple(old.shape) and new.dtype == old.dtype, D.REFUSED_BINDING)
            candidate.model.beta[pos] = new
        self.session.optimizer.validate_state(candidate.model.params, candidate.optimizer_state)
        # Constructor compares every captured slot and global against state,
        # including actual native factors, moments, counters and packed bases.
        owner = type(self)(candidate, run=self.run, original=state)
        require(owner.capture_block(state.block, head_bytes=head_bytes).to_bytes() == state.to_bytes(),
                D.REFUSED_DIGEST)
        mx.eval(candidate.model.params, candidate.optimizer_state)
        mx.synchronize()
        # Device staging/readback can take long enough for the source, fence,
        # memory guard or cancellation state to change. The participant's
        # original final commit guard must run AFTER synchronization and
        # BEFORE the first reference swap, as it does for a productive step.
        with commit_guard():
            self.session.model.params, self.session.model.experts = candidate.model.params, candidate.model.experts
            self.session.model.beta, self.session.optimizer_state = candidate.model.beta, candidate.optimizer_state
            self.session.expert_metadata = candidate.expert_metadata
            owner.session = self.session
            self.session.owner = owner
        try:
            first = owner.capture_block(state.block, head_bytes=head_bytes)
            require(first.to_bytes() == state.to_bytes() == owner.capture_block(state.block, head_bytes=head_bytes).to_bytes(),
                    D.REFUSED_DIGEST)
            return first
        except BaseException:
            owner._tainted = True
            raise

    def stop_after_handoff(self, block, *, own_bytes, head_bytes, participant_id, incarnation,
                           commit_guard=nullcontext):
        from mesh.runtime.owner_assignment import OWN_ROW
        own = OWN_ROW.decode(own_bytes)
        require(own['block'] == block and own['state'] == 'HANDOFF' and
            (own['holder_pid'], own['holder_inc']) == (participant_id, incarnation) and
            own['term'] == HEAD_RECORD.decode(head_bytes)['term']+1, D.REFUSED_AUTH)
        state = self.capture_block(block, head_bytes=head_bytes)
        identity = ids.sha256(own_bytes+head_bytes)
        require(self._stopped is False or self._stopped == identity, D.PAYLOAD_FORK)
        require(callable(commit_guard), D.REFUSED_BINDING)
        with commit_guard():self._stopped = identity
        return state

    def arrays(self):
        """Actual device storage for the original native checkpoint iterator."""
        require(not self._tainted, D.REFUSED_STATE)
        for name in sorted(set(self._leaves) | set(self._live)):
            yield 'owner/'+name, self._array(name)

    def metadata(self):
        from mesh.control.native_checkpoint_policy import CONTEXT_POLICY, SOURCE_POLICY, owner_context
        if self.run.get('native_checkpoints') in (CONTEXT_POLICY, SOURCE_POLICY):
            return dict(v=2, context=owner_context(self.run), block=self.block,
                        tree=self._tree, globals=self._globals, stopped=self._stopped)
        return dict(v=1, run=S.RUN_OBJECTS.encode(self.run), block=self.block,
                    tree=self._tree, globals=self._globals, stopped=self._stopped)

    def restored(self, session, arrays):
        result = copy(self)
        result.session = session
        require({n for n in arrays if n.startswith('owner/')} == {n for n, _ in self.arrays()},
                D.REFUSED_BINDING)
        # Live leaves are already restored as the actual session's parameter
        # and optimizer rows. Verify the duplicated checkpoint views too.
        for name in self._live:
            a = arrays['owner/'+name]
            old = result._array(name)
            require(self._capture(a, self._live_specs[name]) ==
                    self._capture(old, self._live_specs[name]), D.REFUSED_DIGEST)
        result._leaves = {name: arrays['owner/'+name] for name in self._leaves}
        return result

