"""Read the first E aggregation on a relay that did not publish it."""
from mesh.control import schema as S
from mesh.runtime.fleet_owner import OwnerDiskBlobs
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class NativeAggregationBlobs(OwnerDiskBlobs):
    def __init__(self, publication, cut, block):
        super().__init__(publication.disk, publication.binding)
        self.cut, self.block = cut, block

    def get(self, cid):
        try:
            return super().get(cid)
        except DynError as exc:
            if exc.status != D.REFUSED_PREDECESSOR or self.cut._run.get('native_initialization', {}).get('v') != 3:
                raise
        cut, block = self.cut, self.block
        cut._participant_fences()
        home = cut._home(block)
        prior = cut.record('ownership', S.rest('aggregation', block, 1), S.AGGREGATION_SET, partition=home)
        root = cut.record('ownership', S.rest('root', 'aggregation', block), S.RETENTION_ROOT, partition=home).value
        require(S.binding_of(prior.value) == S.binding_of(self.binding) and
                (prior.value['object_id'], prior.value['round_id']) == (str(block), 1) and
                (root['object'], root['root_kind'], root['term'], root['pin_generation']) ==
                (str(block), 'aggregation', prior.value['term'], prior.value['term']) and
                root['cid'] == ids.cid(prior.raw) and root['source_decision'] == ids.sha256(prior.raw),
                D.REFUSED_PREDECESSOR)
        require(cid in (root['cid'], prior.value['replay_history_cid']), D.REFUSED_BINDING)
        raw = cut.blob(cid)
        require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        if cid == root['cid']:
            require(raw == prior.raw, D.REFUSED_DIGEST)
            label = 'aggregation-set'
        else:
            label = 'consumed-vector' if raw == cbor.encode([]) else 'aggregation-list'
        require(dict(cid=cid, record=label) in cut._dependencies, D.REFUSED_RECEIPT)
        cut._participant_fences()
        cut._check_current()
        require(self.put(raw) == cid, D.REFUSED_DIGEST)
        physical = super().get(cid)
        cut._participant_fences()
        cut._check_current()
        return physical
