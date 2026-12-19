"""The signed native cold placement and its original planner decision."""
from dataclasses import dataclass

from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True, init=False)
class NativeInitialAssignment:
    run: bytes
    own: bytes
    head_cid: bytes

    def __init__(self):
        raise TypeError('the accepted native assignment receipt is required')

    @classmethod
    def from_cut(cls, cut, anchors, block):
        from mesh.control.services.native_initial_ownership import NativeInitialization
        from mesh.runtime.committed_reads import CommittedReadCut
        from mesh.runtime.fleet_native_initial_publish import CutRecords

        require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
        n_blocks = int(cut._run.get('geometry', {}).get('B', 128))
        require(type(block) is int and 0 <= block < n_blocks, D.REFUSED_AUTH)
        initial = NativeInitialization.from_anchors(cut, anchors)
        source = initial.check_source(CutRecords(cut, block), block)
        require((source['holder_pid'], source['holder_inc']) == (cut.participant_id, cut.incarnation),
                D.WRONG_INCARNATION)
        own = cut.ownership(block)
        cut._participant_fences()
        cut._check_current()
        proof = object.__new__(cls)
        object.__setattr__(proof, 'run', S.RUN_OBJECTS.encode(cut._run))
        object.__setattr__(proof, 'head_cid', cut.head_cid)
        object.__setattr__(proof, 'own', own.raw)
        return proof

    def block_for(self, run, view):
        row = cbor.decode(self.own)
        require(self.run == S.RUN_OBJECTS.encode(run) and self.head_cid == view['head_cid']
                and row in view['own_rows'] and (view['participant_id'], view['participant_term']['incarnation'])
                == (row['holder_pid'], row['holder_inc']), D.REFUSED_BINDING)
        return row['block']
