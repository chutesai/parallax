"""R-BOOTSTRAP genesis contributor policy. No measured-history or hardware credit.

The allowlist is independent of the signed profile set: both must authorize
the current profile. Unknown future profile names remain valid wire data but
cannot grant anything until the code allowlist is separately ruled/updated.
"""
from dataclasses import dataclass

from mesh.control import schema as S
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D

QUALIFICATION_PROFILE = 'cpu-sim-qualification-v1'
PROFILE_ALLOWLIST = frozenset({QUALIFICATION_PROFILE})


def require(ok, detail):
    if not ok:
        raise DynError(D.REFUSED_POLICY, detail)


def profile(run):
    if (run.get('v') == 2 and run.get('execution_profile') in ('cpu', 'sim')
            and run.get('model', {}).get('shape_id') == 'fin-cpu-tiny-v1'
            and run.get('rank_count') == 1
            and run.get('geometry') == dict(layers=1, experts=2, B=1, slots=2)
            and run.get('allowed_capacity_classes') == sorted(S.PRODUCTION_CLASSES)
            and run.get('cpu_execution', {}).get('v') == 2):
        return QUALIFICATION_PROFILE
    # Raw execution-profile names never become bootstrap permission IDs.
    # cpu/sim remain test execution ON the two frozen capacity classes (C01),
    # never an invented third production capacity class or hardware credit.
    return None


def check_commitment(run, genesis):
    cid = run.get('bootstrap_contributors_cid')
    require(cid == genesis.get('bootstrap_contributors_cid'), 'bootstrap genesis/RunObject commitment differs')
    if cid is not None:
        require(run['v'] == 2 and genesis['v'] == 2
            and S.binding_of(run) == S.binding_of(genesis), 'bootstrap needs exact v2 genesis lineage')


def verify(raw, *, run, genesis, root_pubkey):
    """Immutable closure checks only; live expiry/revocation is never cached."""
    check_commitment(run, genesis)
    require('bootstrap_contributors_cid' in run and type(raw) is bytes
        and ids.cid(raw) == run['bootstrap_contributors_cid'], 'bootstrap CID differs')
    body = S.BOOTSTRAP_CONTRIBUTORS.decode(envelope.verify('bootstrap-contributors', raw, root_pubkey).body_bytes)
    require(S.binding_of(body) == S.binding_of(run), 'bootstrap run/lineage differs')
    return body


@dataclass(frozen=True, init=False)
class GenesisEvidence:
    """Read-only authenticated genesis trust; never a RecordEvidence window.

    Consumers recheck membership and the time of their own decision. The
    bytes, root and genesis come from their authenticated OwnerPolicy.
    """
    raw: bytes
    run_raw: bytes
    genesis_raw: bytes
    root_pubkey: bytes
    participant_id: str
    incarnation: int
    admitted_unix_ms: int
    trust_basis = 'genesis'

    def __init__(self):
        raise DynError(D.REFUSED_AUTH, 'use GenesisEvidence.from_policy')

    @classmethod
    def from_policy(cls, policy, run, fetch, member, *, now_ms):
        from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
        require(type(policy) is OwnerPolicy and policy.raw == S.RUN_OBJECTS.encode(run), 'authenticated bootstrap policy required')
        if 'bootstrap_contributors_cid' not in run:
            return None
        result = object.__new__(cls)
        for key, value in dict(raw=fetch(run['bootstrap_contributors_cid']), run_raw=policy.raw,
                genesis_raw=policy.cluster_genesis, root_pubkey=policy.root_pubkey,
                participant_id=member['participant_id'], incarnation=member['incarnation'],
                admitted_unix_ms=member['admitted_unix_ms']).items():
            object.__setattr__(result, key, value)
        return result if result.matches(member, now_ms=now_ms) else None

    def matches(self, member, *, now_ms):
        run = S.RUN_OBJECTS.decode(self.run_raw)
        body = verify(self.raw, run=run, genesis=S.CLUSTER_GENESIS.decode(self.genesis_raw), root_pubkey=self.root_pubkey)
        return (type(now_ms) is int and now_ms >= member['admitted_unix_ms']
            and member.get('status') == 'live' and not member.get('pending_revoke_id')
            and (member.get('participant_id'), member.get('incarnation'), member.get('admitted_unix_ms')) ==
                (self.participant_id, self.incarnation, self.admitted_unix_ms)
            and profile(run) in PROFILE_ALLOWLIST and profile(run) in body['profiles']
            and body['status'] == 'active' and body['not_before_unix_ms'] <= now_ms < body['expiry_unix_ms']
            and dict(participant_id=self.participant_id, incarnation=self.incarnation) in body['subjects'])
