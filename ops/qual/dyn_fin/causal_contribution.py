"""Original signed numerical upload input, independently consumed while live.

The original decoder/G reader verifies all captured bytes and three Complete
receipts. This component is not E admission, positive weight or fold credit.
"""
from mesh.control import schema as S
from mesh.runtime import fleet_cpu_contribution as C
from mesh.runtime.committed_reads import require
from mesh.wire.status import DynStatus as D


def verify(oracle,checked,signed,payload,*,participant_id,deadline):
    require((participant_id,1) in checked.native_subjects,D.REFUSED_AUTH)
    cut=oracle.committed_cut(checked,participant_id=participant_id,incarnation=1,deadline=deadline)
    with C.decoded_scope():
        report=C.verify_contribution(cut,signed,payload,fetch=checked.blob)
    steps = S.cpu_qualification_steps(oracle.run)
    require(report['capture_seq']==steps and report['productive_unmasked_tokens']==7*steps,D.REFUSED_RECEIPT)
    return dict(participant_id=participant_id,signed=signed,payload=payload,report=report,source_head_cid=checked.head_cid)
