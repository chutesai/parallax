"""Original native page closure -> full bytes for E's existing W6 checker.

This resolves representation only. It creates no proof or authority verdict.
E still compares the complete independently captured state, rank identities,
full candidate signature and every original same-CAS source/lease/fence row.
"""
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


def resolve(service, head, model):
    require(service.ro.get('state_paging',{}).get('v') == 4,D.REFUSED_POLICY)
    require(type(model) is bytes,D.REFUSED_BINDING)
    descriptor = P.describe(model,run_object=service.ro,block=head['block'],
        term=head['term'],fold_seq=head['fold_seq'])
    if descriptor is None:return model  # Existing full-state comparison still follows.
    deadline, cancel = service.store.request_context
    require(deadline is not None,D.RETRY_UNAVAILABLE,'native candidate pages require the original caller budget')
    budget = ReadBudget(deadline, cancel)
    budget.check()
    def fetch(cid):
        budget.check()
        raw = service.disk.dyn_read_blob(service.binding,cid)
        budget.check()
        return raw
    raw,_ = P.read(descriptor,fetch,run_object=service.ro,deadline=budget.deadline,
        cancel=budget.cancel,collect=True, retain_pages=False)
    budget.check()
    return raw
