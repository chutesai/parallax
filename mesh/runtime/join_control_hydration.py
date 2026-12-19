"""Full-rank installation evidence for a committed Join plan."""
from dataclasses import dataclass
import time

from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class InstalledJoinCut:
    plan_digest: bytes
    rank_digests: tuple[bytes, ...]
    state_digest: bytes


@dataclass(frozen=True)
class LearnerInstallEvidence:
    head_cid: bytes
    run_object_cid: bytes
    rank_digests: tuple[bytes, ...]


def _hydrate_learner_cut(source, install_rank, *, timeout_s, deadline=None, cancel=None):
    """Ordinary learner install, with no ownership READY or eligibility grant.

    source contains the accepted signed head/run object and its CID reader.
    The E/F model installer verifies its committed content and acknowledges the
    SAME source head on every rank with (computed_rank_digest, head_cid).
    """
    from mesh.participant.session import run_bounded
    collective_end = time.monotonic()+timeout_s
    deadline = collective_end if deadline is None else min(deadline, collective_end)
    digests = []
    for rank in range(source['run_object']['rank_count']):
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        payload = cbor.decode(cbor.encode({k: v for k, v in source.items() if k != 'fetch'}))
        payload['fetch'] = source['fetch']
        digest, head_cid = run_bounded(lambda rank=rank, payload=payload: install_rank(rank, payload),
            timeout_s=max(0.0, deadline-time.monotonic()), cancel=cancel)
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        require(isinstance(digest, bytes) and len(digest) == 32
                and head_cid == source['head_cid'], D.REFUSED_DIGEST, 'learner rank install acknowledgement')
        digests.append(digest)
    return LearnerInstallEvidence(source['head_cid'], source['run_object_cid'], tuple(digests))


def _hydrate_committed(plan, install_rank, *, timeout_s=None):
    """Install every rank; the callback computes (rank_digest, state_digest).

    No proof is exposed on a partial install or on any digest disagreement.
    A caller running distributed ranks supplies an installer that waits for the
    corresponding rank's model-safe-boundary acknowledgement, bounded by T_coll.
    """
    plan._installed = None
    from mesh.participant.session import run_bounded
    # [DECISION] One T_coll budget covers all local rank acknowledgements, not
    # one renewed budget per rank. A late worker can never publish a proof.
    limit = plan.collective_timeout_s if timeout_s is None else min(timeout_s, plan.collective_timeout_s)
    require(limit > 0, D.REFUSED_DEADLINE)
    deadline = time.monotonic()+limit
    ranks, states = [], []
    for rank in range(plan.xfer['rank_count']):
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE, 'T_coll exhausted')
        digest, state = run_bounded(lambda rank=rank: install_rank(rank, plan.payload),
                                   timeout_s=max(0.000001, deadline-time.monotonic()), cancel=None)
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE, 'T_coll exhausted')
        require(isinstance(digest, bytes) and len(digest) == 32
                and isinstance(state, bytes) and len(state) == 32)
        ranks.append(digest)
        states.append(state)
    require(all(s == plan.xfer['state_digest'] for s in states), D.REFUSED_DIGEST, 'installed state digest')
    require(not plan.expected or ranks == plan.expected, D.REFUSED_DIGEST, 'installed rank digests')
    require(ids.sha256(cbor.encode(ranks)) == plan.xfer['ready_digest'], D.REFUSED_DIGEST)
    proof = InstalledJoinCut(plan.digest, tuple(ranks), states[0])
    plan._installed = proof
    return proof


def _with_abort(install, abort_install):
    try:
        return install()
    except BaseException as exc:
        # [DECISION] A Python callback cannot be killed safely. D must abort the
        # collective/rank processes before any further model work. Never publish
        # a late proof; invoke D's abort hook on timeout and every install failure.
        if abort_install is not None:
            try:
                abort_install()
            except BaseException as abort_error:
                exc.add_note('D install abort failed: '+str(abort_error))
        raise


def hydrate_learner_cut(source, install_rank, *, timeout_s, abort_install=None, deadline=None, cancel=None):
    return _with_abort(lambda: _hydrate_learner_cut(source, install_rank, timeout_s=timeout_s,
                                                 deadline=deadline, cancel=cancel),
                       abort_install)


def hydrate_committed(plan, install_rank, *, timeout_s=None, abort_install=None):
    return _with_abort(lambda: _hydrate_committed(plan, install_rank, timeout_s=timeout_s),
                       abort_install)
