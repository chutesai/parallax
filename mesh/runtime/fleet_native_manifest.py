"""Version-3 native handoff manifests over exact twelve-component pages."""
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.fleet_native_pages import state as native_state
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def prepare(body,state,*,run_object):
    require(P.policy(run_object)['v'] == 4,D.REFUSED_POLICY)
    model,pages = P.prepare(state.to_bytes(),run_object=run_object,block=state.block,
        term=body['term'],fold_seq=body['cut_fold_seq'])
    vectors = [raw for l,e,raw in state._rows(state.component('consumed_sequences')) if l is None]
    require(len(vectors) == 1 and ids.cid(vectors[0]) == body['consumed_vector_cid'],D.REFUSED_DIGEST)
    return dict(body,v=3,state_model=model),pages | {body['consumed_vector_cid']:vectors[0]}


def load(body,fetch,*,run_object,geometry,deadline=None,cancel=None):
    require(body['v'] == 3 and P.policy(run_object)['v'] == 4,D.REFUSED_POLICY)
    doc = P.describe(body['state_model'],run_object=run_object,block=body['block'],
        term=body['term'],fold_seq=body['cut_fold_seq'])
    require(doc is not None and doc['v'] == 5 and (doc['term'],doc['fold_seq']) ==
        (body['term'],body['cut_fold_seq']),D.REFUSED_BINDING)
    raw,pages = P.read(doc,fetch,run_object=run_object,deadline=deadline,cancel=cancel,collect=True)
    state = native_state(raw,run_object,body['block'])
    require(state.geometry == geometry,D.REFUSED_BINDING)
    actual = [dict(name=name,cid=ids.cid(raw),byte_len=len(raw),empty=not raw)
        for name,raw in zip(BLOCK_COMPONENTS,state.components,strict=True)]
    require(body['components'] == actual and body['expected_by_n'] ==
        [dict(rank_count=1,digests=list(state.rank_digests()))],D.REFUSED_DIGEST)
    state.check_consumed_vector(body['consumed_vector_cid'])
    return state,pages
