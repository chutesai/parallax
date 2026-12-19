"""Reconstruct a complete received MLX checkpoint before original restore.

This is a numerical constructor, never an E/I/READY authorization. Its caller
must independently authenticate the checkpoint reference and original export.
No candidate escapes until the original full native restore and readback pass.
The initial export continues to pin the recipe, frozen axes and base identities.
"""
from copy import deepcopy
import math

from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.fleet_native_checkpoint import CheckpointReadback
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


class MLXCheckpointTensors:
    """Read named arrays from an already authenticated ordered checkpoint index."""

    def __init__(self, view, header, records, boundary):
        self.view, self.header, self.boundary = view, header, boundary
        self.records = {}
        for name, cid in records:
            tensor, separator, offset = name.rpartition('@')
            require(separator and offset.isdecimal() and tensor in self.header['arrays'], D.REFUSED_BINDING)
            self.records.setdefault(tensor, []).append((int(offset), cid))

    def tensor(self, name, *, row=None):
        """Read one tensor or expert row, retaining exact chunk/device bits."""
        self.boundary()
        require(name in self.header['arrays'], D.REFUSED_BINDING)
        dtype, shape = self.header['arrays'][name]
        wire_dtype = 'int32' if dtype == 'uint32' else dtype
        size = math.prod(shape)
        first, last, target_shape = 0, size, shape
        if row is not None:
            require(type(row) is int and shape and 0 <= row < shape[0], D.REFUSED_BINDING)
            width = math.prod(shape[1:])
            first, last, target_shape = row*width, (row+1)*width, shape[1:]
        parts, received = [], 0
        for offset, cid in self.records.get(name, ()):
            self.boundary()
            # Chunk offsets and the entire ordered closure were validated
            # above. Only intersecting original chunks need physical reads.
            if offset >= last or offset+(1 << 20) <= first:continue
            raw = self.view.read(cid, boundary=self.boundary)
            value = V.unpack(raw)
            require(type(value) is V.TensorBytes and value.dtype == wire_dtype and
                len(value.shape) == 1 and 0 < value.shape[0] <= 1 << 20 and
                offset+value.shape[0] <= size, D.REFUSED_BINDING)
            start, end = max(first, offset), min(last, offset+value.shape[0])
            if end <= start:continue
            require(start == first+received, D.REFUSED_DIGEST)
            itemsize = V.ITEMSIZE[wire_dtype]
            parts.append(value.data[(start-offset)*itemsize:(end-offset)*itemsize])
            received += end-start
        require(received == last-first, D.REFUSED_DIGEST)
        self.boundary()
        return V.TensorBytes(wire_dtype, target_shape, b''.join(parts))


class MLXCheckpointInitializer(MLXCheckpointTensors):
    def __init__(self, original, *, run, reference, observation, read, boundary):
        from mesh.participant.backends.mlx_model import CanonicalExport
        from mesh.control.native_checkpoint_policy import owner_metadata
        from mesh.runtime.fleet_native_numerical import MLX
        require(type(original) is CanonicalExport and type(reference) is dict and reference.get('format') == MLX,
                D.REFUSED_BINDING)
        self.original, self.run, self.boundary = original, run, boundary
        self.reference = deepcopy(reference)
        self.view = CheckpointReadback(run, read, boundary=boundary)
        with V.unpacking_scope():
            self.view.closure(reference, observation)
        self.header = self.view.mlx_header
        require(self.header is not None and self.header['authority'] == original.authority and
            self.header['recipe'] == original.recipe and self.header['accumulation']['count'] ==
            original.accumulation, D.REFUSED_POLICY)
        owner_metadata(self.header.get('owner'), run)
        metadata = self.header['expert_metadata']
        require(type(metadata) is dict and set(metadata) == set(original.identities) and
            all(type(row) is tuple and len(row) == 4 and row[0] == original.identities[key].__dict__ and
                row[1] == original.checksums[key] for key,row in metadata.items()), D.REFUSED_DIGEST)
        super().__init__(self.view, self.header, self.view.index(reference)['payload'][1:], boundary)

    def export(self):
        from mesh.participant.backends.mlx_model import CanonicalExport, export_descriptor
        from mesh.participant.backends.mlx_native.codec import CanonicalExpert
        from mesh.participant.backends.mlx_native import frozen
        from mesh.participant.backends.mlx_native.native import to_device
        original = self.original
        def read_tensor(name):
            return self.tensor('router/'+name.split('.')[1] if name.endswith('.router_beta') else 'param/'+name)
        def read_expert(layer, expert):
            self.boundary()
            base = original.read_expert(layer, expert)
            received = self.header['expert_metadata'][layer, expert]
            require(base.scales == received[2] and base.carry == received[3], D.REFUSED_DIGEST)
            return CanonicalExpert(base.identity, base.checksum, base.codes, base.pair8, base.scales,
                {n:self.tensor(f'param/layers.{layer}.experts.{n}', row=expert) for n in frozen.FACTORS}, base.carry)
        def read_optimizer(specs, recipe):
            require(recipe == original.recipe, D.REFUSED_POLICY)
            result = {}
            for name in specs:
                group = recipe['groups'][name]
                muon = group['algorithm'] in ('scaled_muon', 'normuon')
                fields = {'m', 'step'} | ({'v'} if not muon or group['algorithm'] == 'normuon' else set())
                result[name] = {field:to_device(self.tensor(f'optim/{name}/{field}')) for field in fields}
                if group['moment_dtype'] != 'fp32':
                    result[name]['scales'] = (tuple(to_device(self.tensor(f'optim/{name}/scales/{i}'))
                        for i in range(len(group['units']))) if muon else
                        to_device(self.tensor(f'optim/{name}/scales')))
            return result
        fields = {k:getattr(original,k) for k in ('authority','recipe','identities','checksums',
            'document_rule','accumulation','shape','optimized_recipe','ordered_reductions')}
        fields.update(warm=self.header['warm'], counters=self.header['counters'])
        return CanonicalExport(**fields, expected_digest=ids.sha256(V.pack(export_descriptor(**fields))),
            read_tensor=read_tensor, read_expert=read_expert, read_optimizer=read_optimizer)

    def owner_state(self, initial, *, storage_dtype):
        """Read complete received owner bits without constructing a device.

        The caller supplies the independently configured storage rule. The
        native installer uses MLX's actual dtype support; read-only consumers
        use the frozen MLX storage grammar. Neither can choose axes from the
        checkpoint or turn a G numerical source into E/I authorization.
        """
        metadata = self.header['owner']
        require(type(initial) is BlockInstallState and metadata['block'] == initial.block,
                D.REFUSED_BINDING)
        require(callable(storage_dtype), D.REFUSED_BINDING)
        used = set()
        def decode(tree):
            if type(tree) is tuple and len(tree) == 4 and tree[0] == 'mlx-owner-leaf-v1':
                _, name, dtype, shape = tree
                require(type(name) is str and name not in used and type(dtype) is str and dtype in V.ITEMSIZE and
                    type(shape) is tuple and all(type(n) is int and n >= 0 for n in shape), D.REFUSED_BINDING)
                used.add(name)
                received = self.tensor('owner/'+name)
                if not storage_dtype(dtype):
                    # Match the original owner's opaque storage exactly,
                    # including FP64 and bool (MLX exposes bool_, not bool).
                    require(dtype in V.ITEMSIZE and received.dtype == 'uint8' and
                        received.shape == shape+(V.ITEMSIZE[dtype],), D.REFUSED_BINDING)
                    return V.TensorBytes(dtype, shape, received.data)
                require((received.dtype, received.shape) == (dtype, shape), D.REFUSED_BINDING,
                    f'owner leaf {name} layout {(received.dtype, received.shape)} differs from {(dtype, shape)}')
                return received
            if type(tree) is dict:return {k:decode(v) for k,v in tree.items()}
            if type(tree) in (tuple,list):return type(tree)(decode(v) for v in tree)
            return deepcopy(tree)
        slots = decode(metadata['tree'])
        require({'owner/'+name for name in used} == {n for n in self.header['arrays'] if n.startswith('owner/')},
                D.REFUSED_BINDING)
        for key, row in slots.items():
            expected = A.slot_values(initial, *key)
            require(set(row) == set(expected), D.REFUSED_BINDING)
            for field in row:
                if field != 'optimizer_moments':
                    require(A.layout_of(row[field]) == A.layout_of(expected[field]), D.REFUSED_BINDING)
            self._moments(row['optimizer_moments'], expected['optimizer_moments'], row['fp32_masters'])
        globals_ = metadata['globals']
        full = A.create_block(geometry=initial.geometry, block=initial.block, slots=slots,
            router_balancing=V.unpack(globals_['router_balancing']),
            publication_lineage=globals_['publication_lineage'], consumed_vector=globals_['consumed_sequences'],
            bookkeeping_vector=globals_['evidence_watermarks'], state_type=BlockInstallState)
        self.boundary()
        return full

    def _owner(self, session, initial):
        """Keep authenticated leaf names, including moments added by training."""
        import mlx.core as mx
        from mesh.participant.backends.mlx_native.owner_state import MLXBlockOwner
        metadata = self.header['owner']
        full = self.owner_state(initial, storage_dtype=lambda dtype:hasattr(mx, dtype))
        used = {name.removeprefix('owner/') for name in self.header['arrays'] if name.startswith('owner/')}
        # Original constructor repeats every full physical/live-view check.
        owner = MLXBlockOwner(session, run=self.run, original=full)
        names = {}
        def match(local, received):
            if type(local) is tuple and len(local) == 4 and local[0] == 'mlx-owner-leaf-v1':
                require(type(received) is tuple and len(received) == 4 and received[0] == local[0] and
                    local[2:] == received[2:] and local[1] not in names, D.REFUSED_BINDING)
                names[local[1]] = received[1]
            elif type(local) is dict:
                require(type(received) is dict and set(local) == set(received), D.REFUSED_BINDING)
                for key in local:match(local[key], received[key])
            elif type(local) in (tuple,list):
                require(type(received) is type(local) and len(local) == len(received), D.REFUSED_BINDING)
                for a,b in zip(local,received,strict=True):match(a,b)
            else:require(V.pack(local) == V.pack(received), D.REFUSED_DIGEST)
        match(owner._tree, metadata['tree'])
        require(set(names.values()) == used and len(set(names.values())) == len(names), D.REFUSED_BINDING)
        for field in ('_leaves','_live','_live_specs'):
            setattr(owner,field,{names[name]:value for name,value in getattr(owner,field).items()})
        owner._tree, owner._stopped = deepcopy(metadata['tree']), metadata['stopped']
        require(owner.metadata() == metadata and owner._physical().to_bytes() == full.to_bytes(),
                D.REFUSED_DIGEST)
        return owner

    @staticmethod
    def _moments(value, initial, masters):
        """Closed main optimizer layouts; checkpoint metadata cannot pick axes."""
        require(type(value) is dict and set(value) == set(initial) == {'owner','full','rewarm','config','live'} and
            value['config'] == initial['config'] and type(value['live']) is dict and
            set(value['live']) == set(initial['live']), D.REFUSED_POLICY)
        c = value['config']
        rewarm = value['rewarm']
        require(rewarm is None or type(rewarm) is list and len(rewarm) == 2 and
            all(type(n) is int and n > 0 for n in rewarm) and rewarm[0] <= rewarm[1], D.REFUSED_BINDING)
        def tensor(t, dtype, shape):
            require(type(t) is V.TensorBytes and (t.dtype,t.shape) == (dtype,shape), D.REFUSED_BINDING)
        if c['owner_optimizer'] == 'adamw':
            require(V.pack(value['owner']) == V.pack(initial['owner']) and type(value['full']) is dict and
                (not value['full'] or set(value['full']) == {'step','m_up','v_up','m_down','v_down'}),
                D.REFUSED_BINDING)
            if value['full']:
                require(type(value['full']['step']) is int and 0 < value['full']['step'] < 1 << 63,
                        D.REFUSED_STATE)
                for name in ('up','down'):
                    for field in ('m_','v_'):tensor(value['full'][field+name], 'float32', masters[name].shape)
            return
        require(V.pack(value['full']) == V.pack(initial['full']) and type(value['owner']) is dict and
            set(value['owner']) <= {'up','down'}, D.REFUSED_BINDING)
        for name, warm in value['owner'].items():
            require(type(warm) is dict, D.REFUSED_BINDING)
            quantized = c['owner_muon_momentum_dtype'] == 'int8'
            fields = {'step','momentum_q','momentum_scales'} if quantized else {'step','momentum'}
            if c['owner_optimizer'] == 'normuon':fields.add('second_moment')
            require(not warm or set(warm) == fields, D.REFUSED_BINDING)
            if not warm:continue
            tensor(warm['step'],'int64',())
            shape = masters[name].shape
            if quantized:
                tensor(warm['momentum_q'],'int8',(math.prod(shape),))
                tensor(warm['momentum_scales'],'float32',
                    ((math.prod(shape)+c['owner_muon_state_block_size']-1)//c['owner_muon_state_block_size'],))
            else:tensor(warm['momentum'],'float32',(math.prod(shape),))
            if 'second_moment' in warm:tensor(warm['second_moment'],'float32',(shape[0],1))

    def candidate(self, *, original_owner):
        """Private staged allocation for the participant's original installer."""
        from mesh.runtime.fleet_native_schedule import NativeSchedule
        self.boundary()
        target = self.export().construct()
        target.owner = self._owner(target, original_owner)
        if 'schedule' in self.header:
            state = self.header['schedule']
            target.schedule = NativeSchedule(dict(state['config'], state=state['state']),
                run=self.run, capacity_class='m5max-128')
            target.schedule.bind_mlx_recipe(target.recipe)
        self.boundary()
        return target

    def construct(self, *, original_owner):
        from mesh.participant.backends.mlx_state import restore_checkpoint
        target = self.candidate(original_owner=original_owner)
        restore_checkpoint(target, self.view.mlx_records(self.reference, boundary=self.boundary),
            expected_root=self.view.index(self.reference)['observation']['digest'])
        self.boundary()
        return target
