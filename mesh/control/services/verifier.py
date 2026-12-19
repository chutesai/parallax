"""T3 elected verifier skeleton, bound to tests/dyn/t3/contract_draft.md.

All new effects are FIXTURE-ONLY draft rows. This module never issues a G range,
changes membership, assigns an R3 standby, or publishes/freezes an ownership row.
Those actors must mount the proposed interfaces after contract integration.
C-RC2-55: R3 alone writes standby digests; T3-PRECOMMIT reads them before
publication. Only the members leader converts T3 ejections into revocations.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import hmac
import time

from mesh.control import schema as S, txn as T
from mesh.control.members import record
from mesh.data.grants import RANGE, GrantResult
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

from . import ElectedService


POLICY_FIELDS = frozenset(('v', 'duplicate_num', 'duplicate_den', 'cosine_num',
    'cosine_den', 'min_checks', 'max_disagreements', 'selection_key_digest', 'trusted_verifiers'))
DIGEST_FIELDS = frozenset(('v', 'run_genesis_id', 'run_id', 'lineage_id', 'block',
    'term', 'fold_seq', 'state_digest', 'rank_digests',
    'pid', 'inc', 'standby_generation'))

# Original services-local durable formats. These are not G grant authority or
# a new signed wire domain; the original effect guards remain mandatory.
SELECTION_STATE = record('verification-selection-state', 'term:uint generation:uint state_digest:digest',
    validator=lambda r: require(r['generation'] > 0))
GRANT_ASSIGNMENT = record('verification-grant-assignment',
    'grant_class:tstr original_grant_id:hex32 duplicate_grant_id:hex32 participant_id:tstr incarnation:uint '
    'verifier_pid:tstr verifier_inc:uint tokens:uint evidence_digest:digest seed_digest:digest policy_digest:digest',
    validator=lambda r: require(r['grant_class'] == 'verification' and r['original_grant_id'] != r['duplicate_grant_id']
        and r['participant_id'] != r['verifier_pid'] and r['verifier_inc'] > 0 and r['tokens'] > 0))
SELECTION = record('verification-selection', 'duplicate_grant_id:hex32')
TALLY = record('verification-tally', 'term:uint checks:uint disagreements:uint policy_digest:digest',
    validator=lambda r: require(r['disagreements'] <= r['checks']))
EJECTION = record('verification-ejection', 'participant_id:tstr incarnation:uint reason:tstr '
    'evidence_digest:digest policy_digest:digest idempotency_key:tstr', context=True,
    validator=lambda r: require(r['reason'] == 'verification-disagreement'
        and r['idempotency_key'] == T.q_key('t3-eject', r['participant_id'], r['incarnation'])))
SLOT = record('verification-slot', 'participant_id:tstr incarnation:uint slot:uint packet_digest:digest')
FORK = record('verification-fork', 'participant_id:tstr incarnation:uint slot:uint packet_digest:digest first_packet_digest:digest',
    validator=lambda r: require(r['packet_digest'] != r['first_packet_digest']))


def validate_policy_projection(value, run_object):
    require(type(value) is dict and uint(value.get('term'), minimum=1))
    projected = _policy_record({k: v for k, v in value.items() if k != 'term'},
        max_size=min(run_object['limits']['max_value_bytes'], T.MAX_VALUE_BYTES))
    require(projected == verification_policy(run_object), D.REFUSED_POLICY, 'verification policy projection differs')
    return value


def require(ok, status=D.RECORD_REJECTED, detail='invalid verification input'):
    if not ok:
        raise DynError(status, detail)


def uint(value, *, minimum=0):
    return type(value) is int and minimum <= value <= cbor.UINT64_MAX


def digest(value):
    return hashlib.sha256(cbor.encode(value)).digest()


def verification_enabled(run_object):
    """C-RC2-55.4: presence in the authenticated RunObject is the sole switch.

    Any RunObject v >= 1 uses this predicate. A present but malformed or unknown
    policy still enables the conjunct and must fail validation, never bypass it.
    E/I own the publication/READY mounts; this function changes no Stage 1 guard.
    """
    require(type(run_object) is dict)
    return 'verification_policy' in run_object


def _policy_record(p, *, max_size):
    """C-RC2-55.9 record faults, distinct from valid-policy decisions."""
    require(type(p) is dict)
    require(POLICY_FIELDS <= set(p), D.MISSING_FIELD)
    require(not any(type(p.get(k)) is dict for k in ('limits', 'timing')),
            D.RECORD_REJECTED, 'verification_policy must be flat')
    require(set(p) == POLICY_FIELDS, D.UNKNOWN_FIELD)
    require(uint(p['v'], minimum=1))
    require(p['v'] <= 1, D.UNKNOWN_FIELD)
    for key in ('duplicate_num', 'duplicate_den', 'cosine_num', 'cosine_den',
                'min_checks', 'max_disagreements'):
        require(uint(p[key]))
    require(0 <= p['duplicate_num'] <= p['duplicate_den'] and p['duplicate_den'] > 0
            and 0 < p['cosine_num'] <= p['cosine_den']
            and 1 <= p['max_disagreements'] <= p['min_checks'])
    require(type(p['selection_key_digest']) is bytes and len(p['selection_key_digest']) == 32)
    trusted = p['trusted_verifiers']
    require(type(trusted) is list and trusted and all(type(x) is str and x for x in trusted)
            and trusted == sorted(set(trusted)))
    try:
        return cbor.decode(cbor.encode(p, max_size=max_size))
    except cbor.CanonicalError as exc:
        status = D.REFUSED_LIMIT if exc.status == 'SIZE_LIMIT' else D.RECORD_REJECTED
        raise DynError(status, str(exc)) from exc


def verification_policy(run_object):
    """Validate the flat sealed record and its sealed B7 cap; no defaults."""
    require(verification_enabled(run_object), D.MISSING_FIELD, 'verification_policy absent')
    require('limits' in run_object, D.MISSING_FIELD)
    limits = run_object['limits']
    require(type(limits) is dict)
    require('max_value_bytes' in limits, D.MISSING_FIELD)
    require(uint(limits['max_value_bytes'], minimum=1))
    return _policy_record(run_object['verification_policy'],
                          max_size=min(limits['max_value_bytes'], T.MAX_VALUE_BYTES))


def rational_sample(value):
    # Computation may produce IEEE floats. Convert their EXACT binary value at
    # the boundary; every subsequent decision uses integer/rational arithmetic.
    try:
        if type(value) is int or isinstance(value, Fraction):
            return Fraction(value)
        if type(value) is float:
            return Fraction(*value.as_integer_ratio())
    except (OverflowError, ValueError):
        pass
    raise DynError(D.RECORD_REJECTED, 'finite integer/rational/IEEE sample required')


def agreement_check(original, duplicate, policy):
    """Inclusive rational cosine threshold; zero work fails even against zero.

    [DECISION] A positive dot is required before squaring (negative cosine must
    not pass). T-4 parameters come exclusively from the supplied sealed policy.
    """
    # Pure arithmetic callers have no RunObject. Production constructors first
    # validate the policy against the sealed cap; B7's value ceiling still holds.
    p = _policy_record(policy, max_size=T.MAX_VALUE_BYTES)
    require(isinstance(original, (tuple, list)) and isinstance(duplicate, (tuple, list))
            and 0 < len(original) == len(duplicate))
    a, b = tuple(map(rational_sample, original)), tuple(map(rational_sample, duplicate))
    dot = sum(x*y for x,y in zip(a,b))
    aa, bb = sum(x*x for x in a), sum(y*y for y in b)
    return bool(dot > 0 and aa > 0 and bb > 0 and
                dot*dot*p['cosine_den']**2 >= aa*bb*p['cosine_num']**2)


def _range(result):
    require(isinstance(result, GrantResult) and result.ok and result.range is not None,
            D.REFUSED_RECEIPT, 'authenticated successful G GrantResult required')
    return RANGE.validate(result.range)


def assign_verification_grant(original, duplicate, *, committed_state, secret, policy):
    """Select a pre-authorized duplicate; return private side-table metadata.

    G alone may issue duplicate work. Round 1 duplicate inputs are fixtures:
    DataAuthority.issue(pid,inc,request_seq) has no duplicate/class operation.
    Never mutate either GrantResult or add classification to its wire body.
    """
    p = _policy_record(policy, max_size=T.MAX_VALUE_BYTES)
    a, b = _range(original), _range(duplicate)
    require(type(secret) is bytes and len(secret) == 32 and hashlib.sha256(secret).digest() == p['selection_key_digest'],
            D.REFUSED_POLICY, 'selection key does not match policy commitment')
    require(type(committed_state) is dict and set(committed_state) == {'v','term','generation','state_digest'}
            and type(committed_state['v']) is int and committed_state['v'] == 1
            and uint(committed_state['generation'], minimum=1) and uint(committed_state['term'],minimum=1)
            and type(committed_state['state_digest']) is bytes
            and len(committed_state['state_digest']) == 32, D.REFUSED_BINDING)
    require(a['state'] == b['state'] == 'OUTSTANDING' and a['token_count'] > 0 and a['part_count'] > 0,
            D.REFUSED_STATE, 'duplicate assignment requires issued nonempty work')
    require(b['participant_id'] in p['trusted_verifiers'], D.REFUSED_AUTH, 'untrusted duplicate worker')
    require(a['range_id'] != b['range_id'] and a['participant_id'] != b['participant_id'],
            D.REFUSED_POLICY, 'independent duplicate identity required')
    for key in ('visit_interval','tile_parts_cid','part_count','token_count'):
        require(a[key] == b[key], D.REFUSED_DIGEST, 'duplicate evidence differs: '+key)
    sample = int.from_bytes(hmac.digest(secret, cbor.encode(dict(
        original_grant_id=a['range_id'], committed_state=committed_state)), 'sha256'), 'big')
    if sample * p['duplicate_den'] >= p['duplicate_num'] * (1 << 256):
        return None
    return dict(v=1, grant_class='verification', original_grant_id=a['range_id'],
        duplicate_grant_id=b['range_id'], participant_id=a['participant_id'], incarnation=a['incarnation'],
        verifier_pid=b['participant_id'], verifier_inc=b['incarnation'], tokens=b['token_count'],
        evidence_digest=digest({k:a[k] for k in ('visit_interval','tile_parts_cid','part_count','token_count')}),
        seed_digest=digest(committed_state), policy_digest=digest(p))


# One full precommit API shared with E/I/A1/N. Signed R3 observations are
# postcommit evidence only and can never satisfy this authorization boundary.
from mesh.runtime.fleet_proofs import standby_digest_conjunct  # noqa: E402,F401


@dataclass(frozen=True)
class AgreementResult:
    outcome: T.Outcome
    match: bool | None = None


class Verifier:
    """Partition-local draft effects under services/0 E(verifier).

    verify_packet(raw)->(authenticated B3.8.1 body, numeric vector) MUST validate
    signatures, payload CID/digest, grant work binding and sample size bounds.
    verify_grants(a,b) MUST validate G issue provenance independently of callers.
    Both are mandatory dependencies; no permissive default verifier exists.
    """
    def __init__(self, store, partition, binding, leader, run_object, *,
                 selection_secret, verify_packet, verify_grants):
        require(partition.domain == 'services' and partition.partition == '0', D.REFUSED_BINDING)
        T.require_service(leader, partition, 'verifier')
        self.store, self.p, self.binding, self.leader, self.ro = store, partition, binding, leader, run_object
        require(S.binding_of(run_object) == S.binding_of(binding) and partition.run_id == run_object['run_id'],
                D.REFUSED_BINDING)
        self.policy = verification_policy(run_object)
        self.secret = selection_secret
        require(type(self.secret) is bytes and len(self.secret) == 32 and hashlib.sha256(self.secret).digest() ==
                self.policy['selection_key_digest'], D.REFUSED_POLICY)
        require(callable(verify_packet) and callable(verify_grants), D.REFUSED_POLICY)
        self.verify_packet, self.verify_grants = verify_packet, verify_grants
        self.limit = min(run_object['limits']['max_value_bytes'],T.MAX_VALUE_BYTES)
        self.window = run_object['limits']['replay_window_keys']

    def _put(self, tx, suffix, value):
        try:
            tx.put(suffix, cbor.encode(value, max_size=self.limit))
        except cbor.CanonicalError as exc:
            raise DynError(D[exc.status],str(exc)) from exc

    def _effect(self, operation, identity, payload, suffixes, change):
        deadline = time.monotonic() + self.ro['limits']['rpc_submit_deadline_ms']/1000
        q = T.q_key('t3', operation, *identity)
        phash = T.payload_hash(payload)
        index = 'replay/index/verifier'
        def build(r):
            require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
            policy_row = r.get('verification/policy')
            require(policy_row is not None, D.MISSING_FIELD, 'verification policy projection absent')
            require(len(policy_row.value) <= self.limit, D.REFUSED_LIMIT)
            projection = cbor.decode(policy_row.value)
            require(type(projection) is dict)
            require('term' in projection, D.MISSING_FIELD)
            require(uint(projection['term'], minimum=1))
            projected = _policy_record({k:v for k,v in projection.items() if k != 'term'},
                                       max_size=self.limit)
            require(projected == self.policy, D.REFUSED_POLICY,
                    'verification policy projection differs from sealed policy')
            local_policy = r.decoded('policy',S.POLICY_COPY)
            run_bytes = cbor.encode(self.ro)
            require(local_policy is not None and local_policy['run_object_digest'] == hashlib.sha256(run_bytes).digest()
                    and local_policy['run_object_cid'] == ids.cid(run_bytes), D.REFUSED_POLICY,
                    'Q(policy) does not bind this exact verification RunObject')
            tx = T.Txn(self.p).lineage(self.binding).policy(r.get('policy')).leader(self.leader, service='verifier')
            tx.row('verification/policy', r.get('verification/policy'))
            change(tx, r)
            # Bound all durable result rows as well as operation receipts.
            slots = len(tx.success) + 1
            tx.charge_replay('verifier', r.get(index), live_window=self.window,
                            source_lineage=self.binding['lineage_id'], slots=slots)
            tx.receipt(q, phash, 'OK', self.binding)
            require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
            return tx
        try:
            return T.commit(self.store, self.p, q=q, phash=phash,
                read_suffixes=['policy','verification/policy',index,*suffixes], build=build,
                attempts=1, retry_min_ms=self.ro['limits']['cas_retry_min_ms'],
                retry_max_ms=self.ro['limits']['cas_retry_max_ms'])
        except cbor.CanonicalError as exc:
            return T.Outcome(D[exc.status],detail=str(exc))
        except (DynError, T.Refuse) as exc:
            return T.Outcome(exc.status, detail=str(exc))

    def assign_verification_grant(self, original, duplicate):
        try:
            require(self.verify_grants(original,duplicate) is True, D.REFUSED_AUTH)
            a,b = _range(original),_range(duplicate)
            key = S.rest('verification','grant',b['range_id'])
            selected = S.rest('verification','selection',a['range_id'])
            ak = 'verification/accounting'
            payload = dict(original=a,duplicate=b)
            def change(tx,r):
                seed = r.get('verification/seed')
                require(seed is not None, D.REFUSED_POLICY)
                value = assign_verification_grant(original,duplicate,
                    committed_state=cbor.decode(seed.value), secret=self.secret, policy=self.policy)
                require(value is not None, D.REFUSED_POLICY, 'grant not selected')
                require(r.get(selected) is None and r.get(key) is None, D.PAYLOAD_FORK)
                tx.row('verification/seed',seed).absent(selected).absent(key).row(ak,r.get(ak))
                old = dict(v=1,term=0,issued_grants=0,issued_tokens=0,completed_grants=0,completed_tokens=0) if r.get(ak) is None else cbor.decode(r.get(ak).value)
                self._put(tx,key,value)
                self._put(tx,selected,dict(v=1,duplicate_grant_id=b['range_id']))
                self._put(tx,ak,dict(old,term=old['term']+1,issued_grants=old['issued_grants']+1,
                                    issued_tokens=old['issued_tokens']+value['tokens']))
            return self._effect('assign',[b['range_id']],payload,[key,selected,ak,'verification/seed'],change)
        except (DynError,T.Refuse) as exc:
            return T.Outcome(exc.status,detail=str(exc))

    def _packet(self,raw):
        require(type(raw) is bytes and len(raw) <= self.limit, D.REFUSED_LIMIT)
        body, vector = self.verify_packet(raw)
        require(type(body) is dict and ids.is_hex32(body.get('grant_id'))
                and type(body.get('participant_id')) is str and uint(body.get('incarnation'),minimum=1))
        require(isinstance(vector,(list,tuple)) and 0 < len(vector) <= self.limit, D.REFUSED_LIMIT)
        return body, vector

    def agreement(self, original, duplicate):
        try:
            a,av = self._packet(original)
            b,bv = self._packet(duplicate)
            key = S.rest('verification','grant',b['grant_id'])
            verdict = S.rest('verification','verdict',b['grant_id'])
            tally = S.rest('verification','tally',a['participant_id'],a['incarnation'])
            eject = S.rest('verification','ejection',a['participant_id'],a['incarnation'])
            ak = 'verification/accounting'
            match = agreement_check(av,bv,self.policy)
            payload = dict(original_digest=hashlib.sha256(original).digest(),
                           duplicate_digest=hashlib.sha256(duplicate).digest(), match=match)
            def change(tx,r):
                require(r.get(key) is not None, D.REFUSED_RECEIPT)
                assignment = cbor.decode(r.get(key).value)
                require(assignment['policy_digest'] == digest(self.policy), D.REFUSED_POLICY)
                require((assignment['original_grant_id'],assignment['participant_id'],assignment['incarnation'],
                         assignment['verifier_pid'],assignment['verifier_inc']) ==
                        (a['grant_id'],a['participant_id'],a['incarnation'],b['participant_id'],b['incarnation']), D.REFUSED_BINDING)
                require(b['participant_id'] in self.policy['trusted_verifiers'], D.REFUSED_AUTH,
                        'duplicate signer is not a sealed trusted verifier')
                require(a['actual_tokens'] == b['actual_tokens'] == assignment['tokens']
                        and a['staleness'] == b['staleness'], D.REFUSED_BINDING)
                require(r.get(verdict) is None, D.PAYLOAD_FORK)
                tx.row(key,r.get(key)).absent(verdict).row(tally,r.get(tally)).row(eject,r.get(eject)).row(ak,r.get(ak))
                old = dict(v=1,term=0,checks=0,disagreements=0,policy_digest=digest(self.policy)) if r.get(tally) is None else cbor.decode(r.get(tally).value)
                require(old['policy_digest'] == digest(self.policy), D.REFUSED_POLICY)
                new = dict(old,term=old['term']+1,checks=old['checks']+1,disagreements=old['disagreements']+int(not match))
                self._put(tx,tally,new)
                self._put(tx,verdict,dict(v=1,**payload))
                if (not match and new['checks'] >= self.policy['min_checks'] and
                    new['disagreements'] >= self.policy['max_disagreements'] and r.get(eject) is None):
                    # C-RC2-55.5: this is only the ejection input. R4's members
                    # leader owns admission-revoked/<credential_id> and T-03.
                    self._put(tx,eject,dict(v=1,**S.binding_of(self.binding),participant_id=a['participant_id'],
                        incarnation=a['incarnation'],reason='verification-disagreement',
                        evidence_digest=digest(payload),policy_digest=digest(self.policy),
                        idempotency_key=T.q_key('t3-eject',a['participant_id'],a['incarnation'])))
                require(r.get(ak) is not None, D.REFUSED_RECEIPT)
                accounting = cbor.decode(r.get(ak).value)
                self._put(tx,ak,dict(accounting,term=accounting['term']+1,completed_grants=accounting['completed_grants']+1,
                                    completed_tokens=accounting['completed_tokens']+assignment['tokens']))
            out = self._effect('agree',[b['grant_id']],payload,[key,verdict,tally,eject,ak],change)
            return AgreementResult(out,match if out.ok else None)
        except (DynError,T.Refuse) as exc:
            return AgreementResult(T.Outcome(exc.status,detail=str(exc)))

    def record_packet(self, raw, *, slot):
        """Record B3.8.1 equivocation independently of duplicate agreement."""
        try:
            body,_ = self._packet(raw)
            require(uint(slot))
            pid,inc = body['participant_id'],body['incarnation']
            key = S.rest('verification','slot',pid,inc,slot)
            ph = hashlib.sha256(raw).digest()
            fork = S.rest('verification','fork',pid,inc,slot,ph.hex())
            payload = dict(participant_id=pid,incarnation=inc,slot=slot,packet_digest=ph)
            conflict = [False]
            def change(tx,r):
                tx.row(key,r.get(key))
                if r.get(key) is None:
                    self._put(tx,key,dict(v=1,**payload))
                else:
                    old = cbor.decode(r.get(key).value)
                    if old['packet_digest'] != ph:
                        conflict[0] = True
                        tx.absent(fork)
                        self._put(tx,fork,dict(v=1,**payload,first_packet_digest=old['packet_digest']))
            out = self._effect('packet',[pid,inc,slot,ph.hex()],payload,[key,fork],change)
            # A retained fork receipt must still report PAYLOAD_FORK on retry.
            if out.ok:
                row,_ = self.store.get(self.p.key(fork))
                if conflict[0] or row is not None:
                    return T.Outcome(D.PAYLOAD_FORK,out.revision,detail='recorded packet equivocation')
            return out
        except (DynError,T.Refuse) as exc:
            return T.Outcome(exc.status,detail=str(exc))

    def training_packets(self, packets):
        """Filter authenticated packets at one linearizable revision.

        This is an F/N adapter seam: callers must pin these classification and
        ejection rows in the accepted-set commit. This read alone cannot seal.
        """
        verified = [(packet,self._packet(packet.signed)[0]) for packet in packets]
        keys = [self.p.key(s) for _,b in verified for s in (
            S.rest('verification','grant',b['grant_id']),
            S.rest('verification','ejection',b['participant_id'],b['incarnation']))]
        rows,_ = self.store.get_many(keys)
        return [p for p,b in verified if getattr(p,'grant_class','training') == 'training'
                and rows.get(self.p.key(S.rest('verification','grant',b['grant_id']))) is None
                and rows.get(self.p.key(S.rest('verification','ejection',b['participant_id'],b['incarnation']))) is None]

    def reconcile(self):
        # No speculative background scheduling: requests carry exact committed
        # grant inputs. J/R0 own queue/election mounts; absence grants no work.
        return []


class VerifierService(ElectedService):
    def __init__(self, election, run_object, **dependencies):
        if election.p.domain != 'services' or election.p.partition != '0' or election.service != 'verifier':
            raise ValueError('services/0 E(verifier) required')
        super().__init__(election,run_object,lambda guard: Verifier(election.store,
            election.p,election.binding,guard,run_object,**dependencies))
