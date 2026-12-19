"""Original first CPU owner assignment, never an unexplained ownership move."""
from dataclasses import dataclass

from mesh.control import schema as S,txn as T
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True,init=False)
class CpuInitialAssignment:
    run: bytes
    own: bytes
    head_cid: bytes

    def __init__(self):raise TypeError('use the original accepted CPU assignment receipt')

    @classmethod
    def from_cut(cls,cut):
        from mesh.runtime.committed_reads import CommittedReadCut
        require(type(cut) is CommittedReadCut and 'cpu_ownership' in cut._run,D.REFUSED_AUTH)
        run=cut._run
        pid=run['cpu_ownership']['initial_holder']
        own=cut.ownership(0)
        source=cut.record('ownership','cpu-owner-bootstrap',S.CPU_OWNER_BOOTSTRAP).value
        require((cut.participant_id,cut.incarnation) == (pid,1)
            and (own.value['block'],own.value['state'],own.value['holder_pid'],own.value['holder_inc'],own.value['term']) ==
                (0,'ACTIVE',pid,1,1)
            and (source['block'],source['holder_pid'],source['holder_inc'],source['own_term']) == (0,pid,1,1)
            and S.binding_of(source) == cut.binding and source['run_object_cid'] == cut._head['run_object_cid']
            and source['q'] == T.q_key('cpu-owner-bootstrap',ids.cid(S.RUN_OBJECTS.encode(run)).hex()),D.REFUSED_RECEIPT)
        receipt=cut.record('ownership','op/'+source['q'],S.OPERATION_RECEIPT).value
        require(S.binding_of(receipt) == cut.binding and receipt['q'] == source['q'] and receipt['result'] == 'OK'
            and receipt['payload_hash'] == T.payload_hash({k:v for k,v in source.items() if k not in ('v','q')})
            and {'cpu-owner-bootstrap','own/0'} <= set(receipt['affected_keys'])
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                ('q','payload_hash','result','affected_keys')}),D.REFUSED_RECEIPT)
        cut._participant_fences();cut._check_current()
        proof=object.__new__(cls)
        object.__setattr__(proof,'run',S.RUN_OBJECTS.encode(run))
        object.__setattr__(proof,'own',own.raw)
        object.__setattr__(proof,'head_cid',cut.head_cid)
        return proof

    def block_for(self,run,view):
        require(self.run == S.RUN_OBJECTS.encode(run) and self.head_cid == view['head_cid']
            and cbor.decode(self.own) in view['own_rows']
            and view['participant_id'] == run['cpu_ownership']['initial_holder'],D.REFUSED_BINDING)
        return cbor.decode(self.own)['block']
