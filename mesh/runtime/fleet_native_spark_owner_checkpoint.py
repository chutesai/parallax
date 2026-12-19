"""Exact main owner readback in an explicitly named Spark checkpoint object.

The accepted initializer must name this object before its original checkpoint
is signed. It compares existing resident owner state and restores the exact
install epochs omitted by main's legacy runtime checkpoint. It changes no
model, optimizer, recipe, grant or E/I permission.
Original checkpoint chunks deduplicate the repeated tensor bytes. Full memory
and latency fit remain hardware measurements, under the original caps.
"""
import math

from mesh.control import schema as S
from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire.status import DynStatus as D


NAME = 'native_owner_readback'


class SparkOwnerCheckpoint:
    def __init__(self, coordinator, bridge, ledger, *, run, assignment, participant_id, incarnation):
        from mesh.model.federated_relora import FederatedReLoRACoordinator
        from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
        from mesh.runtime.fleet_native_owner import NativeOwnerLedger
        from mesh.runtime.owner_assignment import BlockAssignment
        require(type(coordinator) is FederatedReLoRACoordinator and
            type(bridge) is FederatedReLoRAAsyncBridge and bridge.coordinator is coordinator and
            type(ledger) is NativeOwnerLedger and type(assignment) is BlockAssignment and
            assignment.binding == ledger.binding == S.binding_of(run), D.REFUSED_BINDING)
        blocks = assignment.blocks_for(participant_id, incarnation)
        require(len(blocks) == 1 and assignment.composer_map[participant_id, incarnation] ==
            (coordinator.composer_id,), D.REFUSED_CAPACITY)
        from mesh.runtime.fleet_native_handoff import geometry
        require(assignment.geometry == geometry(run), D.REFUSED_BINDING)
        self.coordinator, self.bridge, self.ledger = coordinator, bridge, ledger
        self.run, self.geometry, self.block = run, assignment.geometry, blocks[0]

    def state_dict(self):
        from mesh.runtime.dyn_ownership.state import export_slot
        expected = {(l,e) for b,l,e in self.geometry.slots if b == self.block}
        actual = {(r.layer_ordinal,e) for r in self.coordinator.runtimes for e in r.owner_expert_ids}
        require(actual == expected and len(actual) > 0, D.REFUSED_CAPACITY)
        # The SAME main exporter owns drained accumulation, every warm field,
        # adapter/owner moments, bank row, cadence and bridge lineage checks.
        slots = {(r.layer_ordinal,e):export_slot(self.coordinator, index, e, bridge=self.bridge)
            for index,r in enumerate(self.coordinator.runtimes) for e in r.owner_expert_ids}
        from copy import deepcopy
        return dict(v=1, binding=S.binding_of(self.run), block=self.block, slots=slots,
            globals=deepcopy(self.ledger._row(self.block)))

    def load_state_dict(self, value):
        """Conjoin full main readback BEFORE restoring omitted exact epochs.

        Main's code restoration bumps install_epochs, and its legacy runtime
        state_dict omits that field. The original CheckpointAuthority has
        already authenticated this named object's bytes. Every other value
        MUST equal the original main loaders' result before any epoch copy.
        Backend restore still performs its final whole-object readback and
        refreshes execution caches before exposing the restored backend.
        """
        import torch
        from mesh.runtime.dyn_ownership.state import pack
        current = self.state_dict()
        require(type(value) is dict and set(value) == set(current) and
            all(pack(value[k]) == pack(current[k]) for k in ('v','binding','block','globals')) and
            type(value['slots']) is dict and set(value['slots']) == set(current['slots']), D.REFUSED_DIGEST)
        epochs = []
        runtimes = {r.layer_ordinal:r for r in self.coordinator.runtimes}
        for slot, row in value['slots'].items():
            expected = current['slots'][slot]
            require(type(row) is dict and set(row) == set(expected), D.REFUSED_BINDING)
            for name in row:
                if name != 'fold_cadence':
                    require(pack(row[name]) == pack(expected[name]), D.REFUSED_DIGEST,
                        'supplemental owner checkpoint differs from restored '+name)
                    continue
                cadence = row[name]
                require(type(cadence) is dict and set(cadence) == set(expected[name]), D.REFUSED_BINDING)
                for field in cadence:
                    if field != 'install_epochs':
                        require(pack(cadence[field]) == pack(expected[name][field]), D.REFUSED_DIGEST,
                            'supplemental owner checkpoint differs from restored '+field)
                saved = cadence['install_epochs']
                require(type(saved) is torch.Tensor and saved.dtype == torch.int64 and saved.shape == () and
                    0 <= int(saved) < 1 << 63, D.REFUSED_BINDING)
                epochs.append((runtimes[slot[0]].install_epochs, slot[1], saved))
        for target, index, saved in epochs:target[index].copy_(saved.to(target.device))
        require(pack(value) == pack(self.state_dict()), D.REFUSED_DIGEST,
            'supplemental complete owner checkpoint readback differs')


def tensor_tree(value, bundle, boundary):
    """Read original Spark tensor chunks verbatim; no framework allocation."""
    from mesh.runtime.fleet_formats.torch_checkpoint import REF
    boundary()
    if type(value) is dict and set(value) == {REF}:
        spec = value[REF]
        require(type(spec) is tuple and len(spec) == 3 and type(spec[0]) is str and spec[0] in V.ITEMSIZE and
            type(spec[1]) is tuple and all(type(n) is int and n >= 0 for n in spec[1]) and
            type(spec[2]) is tuple, D.REFUSED_BINDING)
        dtype, shape, digests = spec
        size, received, parts = math.prod(shape)*V.ITEMSIZE[dtype], 0, []
        for digest in digests:
            boundary()
            require(type(digest) is str and len(digest) == 64 and
                all(c in '0123456789abcdef' for c in digest), D.REFUSED_BINDING)
            part = V.unpack(bundle.get(digest))
            require(type(part) is V.TensorBytes and part.dtype == dtype and len(part.shape) == 1 and
                0 < len(part.data) <= 8 << 20 and received+len(part.data) <= size, D.REFUSED_BINDING)
            parts.append(part.data); received += len(part.data)
        require(received == size, D.REFUSED_DIGEST)
        boundary()
        return V.TensorBytes(dtype, shape, b''.join(parts))
    if type(value) is dict:return {k:tensor_tree(v,bundle,boundary) for k,v in value.items()}
    if type(value) in (tuple,list):return type(value)(tensor_tree(v,bundle,boundary) for v in value)
    return value


def read(publication, observation, *, original):
    from mesh.runtime.fleet_native_checkpoint import CheckpointPublication, CheckpointReadback
    from mesh.runtime.fleet_native_numerical import SPARK
    require(type(publication) is CheckpointPublication and type(original) is BlockInstallState, D.REFUSED_BINDING)
    reference = publication.validate(observation)
    require(reference['format'] == SPARK, D.REFUSED_POLICY)
    view = CheckpointReadback(publication.run, publication.read, boundary=publication.boundary)
    bundle = view.spark_bundle(reference, boundary=publication.boundary)
    manifest = V.unpack(bundle.manifest)
    require(NAME in manifest['state'], D.RETRY_UNAVAILABLE,
        'accepted original Spark checkpoint has no complete owner readback object')
    value = tensor_tree(manifest['state'][NAME], bundle, publication.boundary)
    require(type(value) is dict and set(value) == {'v','binding','block','slots','globals'} and
        type(value['v']) is int and value['v'] == 1 and value['binding'] == S.binding_of(publication.run) and
        type(value['block']) is int and value['block'] == original.block and type(value['slots']) is dict and
        set(value['slots']) == {(l,e) for b,l,e in original.geometry.slots if b == original.block}, D.REFUSED_BINDING)
    globals_ = value['globals']
    require(type(globals_) is dict and set(globals_) == {'router_balancing', 'publication_lineage',
        'consumed_sequences', 'evidence_watermarks'} and all(type(v) is bytes for v in globals_.values()),
        D.REFUSED_BINDING)
    publication.boundary()
    return A.create_block(geometry=original.geometry, block=original.block, slots=value['slots'],
        router_balancing=V.unpack(globals_['router_balancing']), publication_lineage=globals_['publication_lineage'],
        consumed_vector=globals_['consumed_sequences'], bookkeeping_vector=globals_['evidence_watermarks'],
        state_type=BlockInstallState)
