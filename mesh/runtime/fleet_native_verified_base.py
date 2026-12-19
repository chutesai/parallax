"""Native E base read through the ORIGINAL retained full W6 validator.

This relay-side reader requires E's independent committed candidate source.
It never promotes a checkpoint, proof digest, or unverified head to a base.
The caller still authenticates the current publisher's class and accepted cut;
all original authority comparisons join that caller's existing transaction.
"""
from dataclasses import dataclass

from mesh.control import schema as S, txn as T
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class NativeVerifiedBase:
    head: bytes
    state: object


def keys(service, head):
    require(type(service) is E.PublicationService and
        service.ro.get('state_paging', {}).get('v') == 4 and
        'verification_policy' in service.ro and type(head) is dict and
        callable(getattr(service.candidate_source, 'committed', None)), D.RETRY_UNAVAILABLE,
        'native base requires the original retained W6 source')
    original = tuple(service._candidate_keys(head))
    require(original and all(type(k) is str and k for k in original), D.REFUSED_RECEIPT)
    return tuple(dict.fromkeys(('lineage', 'policy', 'route', 'genesis',
        f'own/{head["block"]}', f'head/{head["block"]}', f'verifier/{head["block"]}', *original)))


def read(service, tx, reads, head_bytes, *, publisher_pubkey):
    """Check a current physical E row and its full original accepted proof.

    ``publisher_pubkey`` must come from the caller's same-cut qualified member.
    Matching its participant id to E's actual holder prevents a replacement
    key from verifying a predecessor's frame. This first native source supports
    only an ACTIVE, unchanged publisher term; handoff/adoption stays separate.
    """
    require(type(tx) is T.Txn and type(reads) is T.Reads and type(head_bytes) is bytes and
        type(service) is E.PublicationService and tx.p == reads.partition == service.p, D.REFUSED_BINDING)
    head = E.HEAD.decode(head_bytes)
    wanted = keys(service, head)
    require(all(service.p.key(k) in reads.rows for k in wanted), D.RETRY_UNAVAILABLE)
    require(reads.get(f'head/{head["block"]}') is not None and
        reads.get(f'head/{head["block"]}').value == head_bytes, D.REFUSED_PREDECESSOR)
    from mesh.runtime.owner_assignment import OWN_ROW
    own = reads.decoded(f'own/{head["block"]}', OWN_ROW)
    require(own is not None and own['state'] == 'ACTIVE' and
        (own['block'], own['term']) == (head['block'], head['term']) and
        type(publisher_pubkey) is bytes and len(publisher_pubkey) == 32 and
        ids.participant_id(publisher_pubkey) == own['holder_pid'], D.REFUSED_TERM)
    deadline, cancel = service.store.request_context
    require(deadline is not None, D.RETRY_UNAVAILABLE, 'original E read budget required')
    budget = ReadBudget(deadline, cancel)
    budget.check()
    # This re-reads ONE genuine historical physical revision and invokes E's
    # unchanged full candidate/state/ranks/source/signature/lease/fence gate.
    # A proof for today's parent cannot authorize an already committed head.
    service._committed_candidate(reads, head)
    budget.check()

    def fetch(cid):
        budget.check()
        raw = service.disk.dyn_read_blob(service.binding, cid, budget=budget)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        budget.check()
        return raw

    from mesh.runtime.promotion_adoption import verify_committed_frames
    from mesh.runtime.fleet_native_pages import read_verified_state
    from mesh.runtime.fleet_native_state import pin
    from mesh.runtime.dyn_ownership.handoff import validate_exact_state
    payloads = verify_committed_frames(head_bytes, binding=S.binding_of(service.ro),
        pubkey=publisher_pubkey, block=head['block'], fetch_blob=fetch)
    require(len(payloads) == 1, D.REFUSED_RECEIPT)
    model = E._payload(payloads[0])['model']
    descriptor = P.describe(model, run_object=service.ro, block=head['block'],
        term=head['term'], fold_seq=head['fold_seq'])
    require(descriptor is not None and descriptor['v'] == 5, D.REFUSED_POLICY)
    committed = read_verified_state(descriptor, fetch, run_object=service.ro,
        deadline=budget.deadline, cancel=budget.cancel)
    actual = pin(committed, service.ro, head_bytes)
    validate_exact_state(actual, head_bytes=head_bytes, binding=S.binding_of(service.ro), run_object=service.ro)
    # Only compare after all proof, signed-frame and full-state checks pass.
    service.owner_policy.check(service.ro, reads.get('policy'), service._cpu_source_blob)
    route = reads.decoded('route', S.ROUTE_RECORD)
    genesis = reads.decoded('genesis', S.GENESIS_INSTALL)
    policy = reads.decoded('policy', S.POLICY_COPIES)
    require(route is not None and genesis is not None and genesis['state'] == 'COMPLETE' and
        S.binding_of(genesis) == S.binding_of(service.ro) and
        genesis['run_object_cid'] == route['run_object_cid'] == policy['run_object_cid'] and
        genesis['route_generation'] == route['route_generation'] == service.ro['route_generation'], D.REFUSED_POLICY)
    tx.lineage(dict(v=1, **S.binding_of(service.ro))).policy(reads.get('policy'), supported_versions=(2,))
    tx.enabled(reads.get('route'))
    for key in wanted:
        tx.row(key, reads.get(key))
    tx.compares[:] = list(dict.fromkeys(tx.compares))
    budget.check()
    return NativeVerifiedBase(head_bytes, actual)
