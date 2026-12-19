"""Target-signed B3.5.5 READY, after successful full-rank installation."""
from mesh.runtime.join_control_pack import require
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D


def ready_for_install(plan, proof, *, seed):
    require(proof is not None, D.REFUSED_STATE, 'READY precedes installation')
    require(proof is plan._installed and proof.plan_digest == plan.digest,
            D.REFUSED_BINDING, 'READY proof is for another install')
    xfer = plan.xfer
    require(ids.participant_id(envelope.pubkey_of_seed(seed)) == xfer['to_pid'], D.CERT_INVALID)
    body = dict(v=1, **plan.binding, participant_id=xfer['to_pid'], target_pid=xfer['to_pid'],
                target_inc=xfer['to_inc'], block=xfer['block'], attempt_id=xfer['attempt_id'],
                expected_own_term=xfer['expected_own_term'], cut_fold_seq=xfer['cut_fold_seq'],
                rank_count=xfer['rank_count'], rank_digests=list(proof.rank_digests),
                state_digest=proof.state_digest)
    if 'manifest_cid' in xfer:
        body['manifest_cid'] = xfer['manifest_cid']
    else:
        body['head_digest'] = xfer['head_digest']
    return envelope.sign('ready', body, seed)
