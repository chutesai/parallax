"""R3 fixture-only replica rows; production mounts require S-5 integration.

All effects use A's conjunction builder. Promotion delegates to J/I; this
module has no alternate activation builder. Read tests/dyn/r3/contract_draft.md.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import StoreError
from mesh.control.services.planner import OWN
from mesh.runtime.dyn_ownership.standby import StandbyDigest, draft_standby_run
from mesh.runtime.promotion_adoption import HEAD_RECORD
from mesh.runtime.fleet_proofs import (candidate_preimage, candidate_proof_conjunct,
    verify_candidate_signature, policy_mode)
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

# Closed descriptors for the original durable proof-consumption rows.
PROOF_CURSOR = M.record('proof-cursor', 'offset:uint assignment_cid:cid')
PROOF_IMPORT = M.record('proof-import', 'assignment_cid:cid proof_digest:digest attempt_id:tstr')


def _need(ok, status, detail=''):
    if not ok:
        raise DynError(status, detail)


def _identity(pid, inc):
    S.Schema('replica-identity', (S.F('v', S.UINT), S.F('pid', S.HEX64), S.F('inc', S.UINT))).validate(dict(v=1, pid=pid, inc=inc))
    _need(inc > 0, D.RECORD_REJECTED)


def _config(tx, r, binding, run_object):
    config = r.get('standby-config')
    policy = r.decoded('policy', S.POLICY_COPY)
    _need(config is not None and policy is not None, D.REFUSED_STATE)
    _need(cbor.decode(config.value) == dict(v=1, **binding,
          standby_policy_cid=ids.cid(cbor.encode(run_object['standby_policy'])),
          run_object_cid=policy['run_object_cid']), D.REFUSED_STATE,
          'standby policy projection differs')
    tx.row('standby-config', config)


class StandbyDigestPublisher:
    """Postcommit R3 observation writer; never candidate authorization.

    The assigned standby supplies its durable signature. Publication grants no
    head/own/xfer authority; T3 uses a separate Signed<candidate-preimage> row.
    The caller resolves participant_pubkey from authenticated node identity.
    """
    def __init__(self, store, partition, binding, run_object, *, participant_pubkey,
                 incarnation, fixture_rows=False):
        _need(partition.domain == 'ownership' and partition.run_id == binding['run_id'], D.REFUSED_BINDING)
        policy = run_object.get('standby_policy')
        generation = policy.get('standby_generation') if type(policy) is dict else None
        self.ro = draft_standby_run(run_object, generation=generation, fixture_rows=fixture_rows)
        self.store, self.p, self.binding = store, partition, S.binding_of(binding)
        _need(S.binding_of(self.ro) == self.binding, D.REFUSED_BINDING)
        self.pubkey, self.pid, self.inc = participant_pubkey, ids.participant_id(participant_pubkey), incarnation
        _identity(self.pid, self.inc)
        self.generation = generation

    def publish(self, signed_digest):
        try:
            digest = StandbyDigest.verify_signed(signed_digest, self.pubkey,
                max_size=min(self.ro['limits']['max_value_bytes'], T.MAX_VALUE_BYTES))
            _need((digest.pid, digest.inc) == (self.pid, self.inc), D.REFUSED_AUTH)
            _need(S.LINEAGE_BINDING.decode(digest.binding_bytes) == dict(v=1, **self.binding), D.REFUSED_BINDING)
            _need(digest.standby_generation == self.generation, D.REFUSED_BINDING)
            _need(len(digest.rank_digests) == self.ro['rank_count'], D.REFUSED_DIGEST)
            block = digest.block
            observation = S.rest('standby-observation', block, self.pid, self.inc)
            key = S.rest('replica', block, self.pid, self.inc)
            ak, pk, fk = S.rest('auth', self.pid, self.inc), S.rest('pterm', self.pid), S.rest('fence', self.pid, self.inc)
            scope = T.q_key('standby-digest', self.generation, block, self.pid, self.inc)
            index = S.rest('replay', 'index', scope)
            q = T.q_key(scope, digest.term, digest.fold_seq)
            phash = T.payload_hash(dict(standby_digest=signed_digest))

            def build(r):
                tx = T.Txn(self.p).lineage(dict(v=1, **self.binding)).policy(r.get('policy'))
                _config(tx, r, self.binding, self.ro)
                own = r.decoded(f'own/{block}', OWN)
                _need(own is not None and own['state'] == 'ACTIVE'
                      and own['block'] == block and dict(pid=self.pid, inc=self.inc) in own['replicas']
                      and (own['holder_pid'], own['holder_inc']) != (self.pid, self.inc), D.REFUSED_ATTEMPT)
                assignment = r.get(key)
                _need(assignment is not None and cbor.decode(assignment.value) == dict(v=1, **self.binding,
                      block=block, pid=self.pid, inc=self.inc, standby_generation=self.generation,
                      own_term=own['term'], status='ASSIGNED'), D.REFUSED_ATTEMPT)
                auth, pt = r.decoded(ak, M.AUTH_KEY), r.decoded(pk, M.PARTICIPANT_TERM)
                _need(auth is not None and pt is not None and r.get(fk) is None
                      and r.get(ak).lease > 0, D.REFUSED_AUTH)
                _need((auth['participant_id'], auth['incarnation'], auth['participant_term'], auth['lease_id'])
                      == (self.pid, self.inc, pt['participant_term'], str(r.get(ak).lease))
                      and (pt['participant_id'], pt['incarnation'], pt['status']) == (self.pid, self.inc, 'live'), D.REFUSED_AUTH)
                _need(pt['role'] == 'trainer' and pt['effect_scope'] == 'participant', D.REFUSED_ROLE)
                headrow = r.get(f'head/{block}')
                _need(headrow is not None, D.REFUSED_DIGEST)
                head = HEAD_RECORD.decode(headrow.value)
                _need((head['block'], head['term'], head['fold_seq'])
                      == (block, digest.term, digest.fold_seq), D.REFUSED_DIGEST)
                for suffix in (f'own/{block}', f'head/{block}', key, pk, observation):
                    tx.row(suffix, r.get(suffix))
                tx.row(ak, r.get(ak)).lease(ak, r.get(ak).lease).absent(fk)
                tx.put(observation, signed_digest)
                tx.charge_replay(scope, r.get(index), live_window=self.ro['limits']['replay_window_keys'],
                                source_lineage=self.binding['lineage_id'])
                tx.receipt(q, phash, 'OK', dict(v=1, **self.binding))
                return tx

            return T.commit(self.store, self.p, q=q, phash=phash,
                read_suffixes=['standby-config', 'policy', f'own/{block}', f'head/{block}', key,
                               ak, pk, fk, observation, index], build=build, attempts=1,
                retry_min_ms=self.ro['limits']['cas_retry_min_ms'], retry_max_ms=self.ro['limits']['cas_retry_max_ms'])
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except StoreError as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))


@dataclass(frozen=True)
class PromotionRequest:
    """J ask: recompare these local pins inside the existing ownership path.

    A read is never loss authorization. The mounted planner must recheck owner
    session/fence, target auth, generation, head, assignment and digest in its CAS.
    """
    block: int
    own_term: int
    target_pid: str
    target_inc: int
    standby_generation: int
    attempt_id: str
    head_bytes: bytes
    digest_bytes: bytes
    row_pins: tuple
    promote_budget_ms: int


class ReplicaPlanner:
    def __init__(self, store, partition, binding, leader, run_object, *,
                 verify_candidate, promotion_path=None, fixture_rows=False):
        _need(partition.domain == 'ownership' and partition.run_id == binding['run_id'], D.REFUSED_BINDING)
        T.require_service(leader, partition, 'replicas')
        self.store, self.p, self.binding, self.leader = store, partition, S.binding_of(binding), leader
        # [DECISION] No draft effect is enabled by a production run accidentally.
        # This explicit fixture switch is removed only with contract v2 mounts.
        self.fixture_rows = fixture_rows
        self.ro = cbor.decode(cbor.encode(run_object))
        policy = self.ro.get('standby_policy')
        self.generation = policy.get('standby_generation') if type(policy) is dict else None
        self.verify_candidate, self.promotion_path = verify_candidate, promotion_path
        self.leader_key = S.svc_key('replicas', partition)
        self._pending = {}

    def _enabled(self):
        base = draft_standby_run(self.ro, generation=self.generation, fixture_rows=self.fixture_rows)
        _need(S.binding_of(base) == self.binding, D.REFUSED_BINDING)
        return base['standby_policy']['standbys_per_block']

    def _config(self, tx, r):
        _config(tx, r, self.binding, self.ro)

    @staticmethod
    def _auth_keys(pid, inc):
        return [S.rest('auth', pid, inc), S.rest('pterm', pid), S.rest('fence', pid, inc),
                S.rest('owner-eligibility', pid)]

    def _auth(self, tx, r, pid, inc):
        ak, pk, fk, ek = self._auth_keys(pid, inc)
        auth, pt, eligible = (r.decoded(ak, M.AUTH_KEY), r.decoded(pk, M.PARTICIPANT_TERM),
                              r.decoded(ek, M.OWNER_ELIGIBILITY))
        _need(auth is not None and pt is not None and r.get(fk) is None and r.get(ak).lease > 0, D.REFUSED_AUTH)
        _need((auth['participant_id'], auth['incarnation'], auth['participant_term'], auth['lease_id'])
              == (pid, inc, pt['participant_term'], str(r.get(ak).lease))
              and (pt['participant_id'], pt['incarnation'], pt['status']) == (pid, inc, 'live'), D.REFUSED_AUTH)
        _need(eligible is not None and eligible['owner_eligibility']
              and (eligible['participant_id'], eligible['incarnation'], eligible['participant_term'])
              == (pid, inc, pt['participant_term'])
              and eligible['source_generation'] >= pt['source_generation']
              and eligible['source_digest'] == pt['source_digest'], D.REFUSED_CAPACITY)
        _need(self.verify_candidate(eligible, r.decoded('policy', S.POLICY_COPY), self.ro) is True,
              D.REFUSED_POLICY)
        tx.row(ak, r.get(ak)).lease(ak, r.get(ak).lease).row(pk, r.get(pk)).absent(fk).row(ek, r.get(ek))

    def _own(self, r, block, own_term):
        own = r.decoded(f'own/{block}', OWN)
        _need(own is not None and own['block'] == block, D.REFUSED_STATE)
        _need(own['term'] == own_term, D.REFUSED_TERM)
        replicas = own['replicas']
        for subject in replicas:
            _need(set(subject) == {'pid', 'inc'}, D.RECORD_REJECTED)
            _identity(subject['pid'], subject['inc'])
        _need(replicas == sorted(replicas, key=lambda s: (s['pid'], s['inc']))
              and len({(s['pid'], s['inc']) for s in replicas}) == len(replicas), D.RECORD_REJECTED)
        return own

    def _effect(self, action, block, own_term, pid, inc, operation_id, reason=None):
        try:
            cap = self._enabled()
            _identity(pid, inc)
            S.component(operation_id)
            key = S.rest('replica', block, pid, inc)
            scope = T.q_key('replicas', block)
            index = S.rest('replay', 'index', scope)
            q = T.q_key('replicas', self.generation, block, own_term, operation_id)
            payload = dict(action=action, block=block, own_term=own_term, pid=pid, inc=inc,
                           standby_generation=self.generation)
            if reason is not None:
                payload['reason'] = reason
            phash = T.payload_hash(payload)
            pending = self._pending.get(block)
            if pending is not None and pending != (q, phash):
                return T.Outcome(D.UNKNOWN_COMMIT, detail='resolve original replica effect')
            self._pending[block] = (q, phash)

            def build(r):
                tx = T.Txn(self.p).lineage(dict(v=1, **self.binding)).policy(r.get('policy')).leader(self.leader, service='replicas')
                self._config(tx, r)
                own = self._own(r, block, own_term)
                _need(own['state'] == 'ACTIVE', D.REFUSED_STATE)
                replica = dict(pid=pid, inc=inc)
                old = r.get(key)
                if action == 'add':
                    _need((pid, inc) != (own['holder_pid'], own['holder_inc']), D.REFUSED_STATE)
                    _need(replica not in own['replicas'], D.REFUSED_ATTEMPT)
                    _need(len(own['replicas']) < cap, D.REFUSED_CAPACITY)
                    self._auth(tx, r, pid, inc)
                    copies = sorted([*own['replicas'], replica], key=lambda s: (s['pid'], s['inc']))
                    record = dict(v=1, **self.binding, block=block, pid=pid, inc=inc,
                                  standby_generation=self.generation, own_term=own_term, status='ASSIGNED')
                else:
                    _need(replica in own['replicas'] and old is not None, D.REFUSED_ATTEMPT)
                    record = cbor.decode(old.value)
                    _need(record == dict(v=1, **self.binding, block=block, pid=pid, inc=inc,
                          standby_generation=self.generation, own_term=own_term, status='ASSIGNED'), D.REFUSED_ATTEMPT)
                    if reason == 'lost':
                        ak, _, fk, _ = self._auth_keys(pid, inc)
                        _need(r.get(ak) is None or r.get(fk) is not None, D.REFUSED_AUTH,
                              'standby loss requires local session/fence proof')
                        tx.row(ak, r.get(ak)).row(fk, r.get(fk))
                    copies = [s for s in own['replicas'] if s != replica]
                    record = dict(record, status='REMOVED', reason=reason)
                tx.row(f'own/{block}', r.get(f'own/{block}')).row(key, old)
                tx.put(f'own/{block}', OWN.encode(dict(own, replicas=copies)))
                tx.put(key, cbor.encode(record))
                tx.charge_replay(scope, r.get(index), live_window=self.ro['limits']['replay_window_keys'],
                                 source_lineage=self.binding['lineage_id'])
                tx.receipt(q, phash, 'OK', dict(v=1, **self.binding))
                return tx

            out = T.commit(self.store, self.p, q=q, phash=phash,
                read_suffixes=['standby-config', 'policy', f'own/{block}', key, index, *self._auth_keys(pid, inc)],
                build=build, attempts=1, retry_min_ms=self.ro['limits']['cas_retry_min_ms'],
                retry_max_ms=self.ro['limits']['cas_retry_max_ms'])
        except DynError as exc:
            out = T.Outcome(exc.status, detail=str(exc))
        except StoreError as exc:
            out = T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        if out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
            self._pending.pop(block, None)
        return out

    def add(self, block, own_term, *, pid, inc, operation_id):
        return self._effect('add', block, own_term, pid, inc, operation_id)

    def remove(self, block, own_term, *, pid, inc, operation_id, reason):
        if reason not in ('lost', 'rebalance', 'promote', 'generation-retire'):
            return T.Outcome(D.RECORD_REJECTED)
        return self._effect('remove', block, own_term, pid, inc, operation_id, reason)

    def reconcile_block(self, block, own_term, *, candidates, operation_id):
        """Replace locally lost standbys under this generation; never orphan.

        candidates is J's already policy-ordered list, not a liveness report.
        Every selected add/remove rechecks auth, generation and own in its CAS.
        """
        outcomes = []
        try:
            cap = self._enabled()
            S.component(operation_id)
            snap = T.read(self.store, self.p, [f'own/{block}'])
            own = self._own(snap, block, own_term)
            _need(own['state'] == 'ACTIVE', D.REFUSED_STATE)
            for subject in own['replicas']:
                pid, inc = subject['pid'], subject['inc']
                ak, _, fk, _ = self._auth_keys(pid, inc)
                loss = T.read(self.store, self.p, [ak, fk])
                if loss.get(ak) is None or loss.get(fk) is not None:
                    outcome = self.remove(block, own_term, pid=pid, inc=inc,
                        operation_id=T.q_key(operation_id, 'remove', pid, inc), reason='lost')
                    outcomes.append(outcome)
                    if not outcome.ok: return outcomes
            current = self._own(T.read(self.store, self.p, [f'own/{block}']), block, own_term)
            assigned = {(s['pid'], s['inc']) for s in current['replicas']}
            for pid, inc in candidates:
                if len(assigned) >= cap: break
                if (pid, inc) in assigned or (pid, inc) == (current['holder_pid'], current['holder_inc']): continue
                outcome = self.add(block, own_term, pid=pid, inc=inc,
                    operation_id=T.q_key(operation_id, 'add', pid, inc))
                outcomes.append(outcome)
                if outcome.ok: assigned.add((pid, inc))
                elif outcome.status not in (D.REFUSED_AUTH, D.REFUSED_CAPACITY, D.REFUSED_POLICY): return outcomes
            return outcomes
        except DynError as exc:
            return [*outcomes, T.Outcome(exc.status, detail=str(exc))]
        except StoreError as exc:
            return [*outcomes, T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))]

    def promote_standby(self, block, own_term, *, digest: StandbyDigest,
                        committed_digest: StandbyDigest, attempt_id):
        """Delegate exact pins to existing T-13/14/16 or T-12/18/21 actor path.

        [RULING-PENDING R-4] Same-cut equality is stricter than <=1 moment lag;
        no stale masters or unverified cached loss report can trigger promotion.
        """
        try:
            self._enabled()
            _need(self.promotion_path is not None, D.REFUSED_STATE, 'J/I promotion mount absent')
            S.Schema('attempt-id', (S.F('v', S.UINT), S.F('id', S.HEX32))).validate(dict(v=1, id=attempt_id))
            budget = self.ro['standby_policy']['promote_bound_ms']
            digest.body()
            key = S.rest('replica', block, digest.pid, digest.inc)
            hint = T.read(self.store, self.p, [f'own/{block}'])
            own = self._own(hint, block, own_term)
            ak, pk, fk, _ = self._auth_keys(own['holder_pid'], own['holder_inc'])
            suffixes = ['standby-config', 'policy', f'own/{block}', f'head/{block}', key,
                        ak, pk, fk, *self._auth_keys(digest.pid, digest.inc)]
            r = T.read(self.store, self.p, suffixes)
            tx = T.Txn(self.p).lineage(dict(v=1, **self.binding)).policy(r.get('policy')).leader(self.leader, service='replicas')
            self._config(tx, r)
            current = self._own(r, block, own_term)
            _need(current == own and current['state'] == 'ACTIVE', D.REFUSED_STATE)
            _need(r.get(ak) is None or r.get(fk) is not None, D.REFUSED_AUTH,
                  'owner session/fence loss is required')
            _need(dict(pid=digest.pid, inc=digest.inc) in current['replicas'], D.REFUSED_ATTEMPT)
            assignment = r.get(key)
            _need(assignment is not None and cbor.decode(assignment.value) == dict(v=1, **self.binding,
                  block=block, pid=digest.pid, inc=digest.inc, standby_generation=self.generation,
                  own_term=own_term, status='ASSIGNED'), D.REFUSED_ATTEMPT)
            self._auth(tx, r, digest.pid, digest.inc)
            headrow = r.get(f'head/{block}')
            _need(headrow is not None, D.REFUSED_DIGEST)
            head = HEAD_RECORD.decode(headrow.value)
            _need(digest.binding_bytes == S.LINEAGE_BINDING.encode(dict(v=1, **self.binding))
                  and (digest.block, digest.term, digest.fold_seq, digest.standby_generation)
                  == (block, head['term'], head['fold_seq'], self.generation)
                  and len(digest.rank_digests) == self.ro['rank_count'] and digest.matches(committed_digest),
                  D.REFUSED_DIGEST)
            request = PromotionRequest(block, own_term, digest.pid, digest.inc, self.generation,
                attempt_id, headrow.value, digest.encode(), tuple((s, r.get(s)) for s in dict.fromkeys(suffixes)), budget)
            return self.promotion_path(request)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except StoreError as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))


class CandidateProofStore:
    """Elected independent assignments, original proof bytes and fan-out cursors.

    This API cut is deliberately fixture-only until proofguard/ownerfinish/
    guardfinish/servicefinish/backendmount merge and integrated topology tests
    pass. It does not enable the production R3 planner. All source dependencies
    used by the pure authenticators must be included in dependency_keys.
    load_inputs(reads, requested_inputs) resolves the same-revision authenticated
    source snapshots; it must not read a second store revision behind this API.
    """
    def __init__(self, store, partition, plan, leader, *, load_inputs,
                 dependency_keys, fixture_rows=False):
        _need(fixture_rows, D.REFUSED_STATE, 'full guard/backend mounts not activated')
        _need(partition.domain == 'ownership' and partition.run_id == plan.run_object['run_id'], D.REFUSED_BINDING)
        T.require_service(leader, partition, 'replicas')
        _need(policy_mode(plan.run_object), D.REFUSED_POLICY)
        _need(callable(load_inputs) and bool(dependency_keys), D.REFUSED_POLICY)
        self.store, self.p, self.plan, self.leader = store, partition, plan, leader
        self.ro, self.binding = cbor.decode(cbor.encode(plan.run_object)), S.binding_of(plan.binding)
        self.load_inputs, self.dependencies = load_inputs, tuple(dict.fromkeys(dependency_keys))
        self._pending = {}

    @staticmethod
    def keys(i):
        S.component(i.object_id)
        return (f'proof-assignment/{i.object_id}', f'proof-assignment-source/{i.object_id}',
                f'own/{i.object_id}', f'head/{i.object_id}', f'verifier/{i.object_id}')

    def _suffixes(self, i, extra=()):
        a = S.ASSIGNMENT_EVIDENCE.decode(i.assignment_bytes)
        keys = ['policy', 'route', 'genesis', *self.keys(i), *self.dependencies, *extra]
        for role in ('owner', 'verifier'):
            pid, inc = a[f'{role}_pid'], a[f'{role}_inc']
            keys += [f'auth/{pid}/{inc}', f'pterm/{pid}', f'fence/{pid}/{inc}']
        return tuple(dict.fromkeys(keys))

    def _auth(self, tx, r, pid, inc, *, lost=False):
        ak, pk, fk = f'auth/{pid}/{inc}', f'pterm/{pid}', f'fence/{pid}/{inc}'
        auth, pt = r.decoded(ak, M.AUTH_KEY), r.decoded(pk, M.PARTICIPANT_TERM)
        tx.row(ak, r.get(ak)).row(pk, r.get(pk)).row(fk, r.get(fk))
        if lost:
            _need(auth is None or r.get(fk) is not None, D.REFUSED_AUTH, 'local owner loss/fence required')
            return
        _need(auth is not None and pt is not None and r.get(fk) is None and r.get(ak).lease > 0, D.REFUSED_AUTH)
        _need((auth['participant_id'], auth['incarnation'], auth['participant_term'], auth['lease_id'])
              == (pid, inc, pt['participant_term'], str(r.get(ak).lease))
              and (pt['participant_id'], pt['incarnation'], pt['status']) == (pid, inc, 'live'), D.REFUSED_AUTH)
        _need(pt['role'] == 'trainer' and pt['effect_scope'] == 'participant', D.REFUSED_ROLE)
        tx.lease(ak, r.get(ak).lease)

    def _base(self, r, requested, *, assigned=True, lost=False):
        i = self.load_inputs(r, requested)
        _need(i == requested and i.run_object_bytes == cbor.encode(self.ro), D.REFUSED_BINDING)
        candidate = candidate_preimage(i)
        policy = r.decoded('policy', S.POLICY_COPIES)
        _need(policy is not None, D.REFUSED_POLICY)
        S.validate_policy_binding(policy, self.ro, self.plan.run_object_env)
        tx = T.Txn(self.p).lineage(dict(v=1, **self.binding)).policy(r.get('policy'), supported_versions=(1, 2))
        tx.leader(self.leader, service='replicas').enabled(r.get('route'))
        genesis = r.decoded('genesis', S.GENESIS_INSTALL)
        route = r.decoded('route', S.ROUTE_RECORD)
        _need(genesis is not None and genesis['run_object_cid'] == route['run_object_cid']
              == self.plan.run_object_cid, D.REFUSED_POLICY)
        _need(S.binding_of(genesis) == self.binding and genesis['state'] == 'COMPLETE'
              and genesis['route_generation'] == route['route_generation'] == self.ro['route_generation'],
              D.REFUSED_BINDING)
        home = next((entry['cluster_id'] for entry in self.plan.cluster_map['routes']
                     if (entry['domain'], entry['partition']) == (self.p.domain, self.p.partition)), None)
        _need(home is not None and self.store.cluster_id == home, D.REFUSED_BINDING,
              'candidate authority is not the signed partition home')
        tx.row('genesis', r.get('genesis'))
        for key in self.dependencies:
            _need(r.get(key) is not None, D.MISSING_FIELD, 'authenticated proof dependency absent')
            tx.row(key, r.get(key))
        ak, sk, ok, relay_b, vk = self.keys(i)
        own = r.decoded(ok, OWN)
        _need(own is not None and own['state'] == 'ACTIVE', D.REFUSED_FROZEN)
        a = S.ASSIGNMENT_EVIDENCE.decode(i.assignment_bytes)
        _need((own['holder_pid'], own['holder_inc'], own['term'])
              == (a['owner_pid'], a['owner_inc'], i.term), D.REFUSED_TERM)
        _need(r.get(relay_b) is not None and r.get(relay_b).value == i.parent_bytes, D.REFUSED_PREDECESSOR)
        if assigned:
            _need(r.get(ak) is not None and r.get(ak).value == i.assignment_bytes
                  and r.get(sk) is not None and r.get(sk).value == i.assignment_source_bytes, D.REFUSED_ATTEMPT)
        for key in (ak, sk, ok, relay_b, vk): tx.row(key, r.get(key))
        self._auth(tx, r, a['owner_pid'], a['owner_inc'], lost=lost)
        self._auth(tx, r, a['verifier_pid'], a['verifier_inc'])
        return i, candidate, tx

    def _effect(self, operation, i, payload, change, *, extra=(), assigned=True, lost=False, deadline=None):
        q = T.q_key('candidate', operation, i.generation, i.object_id, i.term, i.sequence)
        phash = T.payload_hash(payload)
        scope = T.q_key('candidate', i.object_id)
        index = f'replay/index/{scope}'
        pending = self._pending.get(i.object_id)
        if pending is not None and pending[:2] != (q, phash):
            return T.Outcome(D.UNKNOWN_COMMIT, detail='resolve original proof operation')
        submit_deadline = time.monotonic() + self.ro['limits']['rpc_submit_deadline_ms']/1000
        if deadline is not None: submit_deadline = min(submit_deadline, deadline)
        if pending is not None: submit_deadline = pending[2]
        self._pending[i.object_id] = (q, phash, submit_deadline)
        try:
            if pending is not None and time.monotonic() >= submit_deadline:
                out = T.resolve_unknown(self.store, self.p, q, phash)
                if out.ok: self._pending.pop(i.object_id, None)
                return out
            def build(r):
                _need(time.monotonic() < submit_deadline, D.REFUSED_DEADLINE)
                current, candidate, tx = self._base(r, i, assigned=assigned, lost=lost)
                change(tx, r, current, candidate)
                tx.charge_replay(scope, r.get(index), live_window=self.ro['limits']['replay_window_keys'],
                                source_lineage=self.binding['lineage_id'])
                tx.receipt(q, phash, 'OK', dict(v=1, **self.binding))
                _need(time.monotonic() < submit_deadline, D.REFUSED_DEADLINE)
                return tx
            out = T.commit(self.store, self.p, q=q, phash=phash,
                read_suffixes=self._suffixes(i, (*extra, index)), build=build, attempts=1,
                retry_min_ms=self.ro['limits']['cas_retry_min_ms'], retry_max_ms=self.ro['limits']['cas_retry_max_ms'])
        except (DynError, T.Refuse) as exc:
            out = T.Outcome(exc.status, detail=str(exc))
        except StoreError as exc:
            out = T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        if out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE): self._pending.pop(i.object_id, None)
        return out

    def assign(self, i):
        """Independent election writes an exact cut assignment; no own edit."""
        def change(tx, r, current, candidate):
            ak, sk, *_ = self.keys(i)
            old = r.get(sk)
            if old is not None:
                source = cbor.decode(old.value)
                _need((source['term'], source['generation'], source['sequence'])
                      < (i.term, i.generation, i.sequence), D.PAYLOAD_FORK)
            tx.put(ak, i.assignment_bytes).put(sk, i.assignment_source_bytes)
        return self._effect('assign', i, dict(assignment=i.assignment_bytes,
            source=i.assignment_source_bytes), change, assigned=False)

    def publish(self, i, signed_proof, *, deadline=None):
        """Persist ORIGINAL precommit signature after full same-snapshot checks."""
        def change(tx, r, current, candidate):
            raw = verify_candidate_signature(candidate, signed_proof, inputs=current)
            tx.put(self.keys(i)[4], raw)
        return self._effect('proof', i, dict(proof=signed_proof), change, deadline=deadline)

    def cursor_key(self, i, pid, inc):
        _identity(pid, inc)
        return S.rest('proof-cursor', i.object_id, ids.sha256(i.assignment_bytes).hex(), pid, inc)

    def _receiver(self, i, pid, inc):
        a = S.ASSIGNMENT_EVIDENCE.decode(i.assignment_bytes)
        _need((pid, inc) in ((a['owner_pid'], a['owner_inc']), (a['verifier_pid'], a['verifier_inc'])),
              D.REFUSED_AUTH, 'fan-out receiver is not independently assigned')

    def page(self, i, *, pid, inc, limit, fetch_blob, verify_evidence):
        """Fetch original CID-addressed evidence, with a receiver's own cursor.

        No owner-authenticated page is impersonated or forwarded as a standby
        page. E supplies fetch_blob and verifies original evidence provenance.
        This read grants no fold/head authority; acknowledge only after intake.
        """
        _need(type(limit) is int and 0 < limit <= self.ro['limits']['mailbox_catalog_batch'], D.REFUSED_LIMIT)
        self._receiver(i, pid, inc)
        key = self.cursor_key(i, pid, inc)
        r = T.read(self.store, self.p, self._suffixes(i, (key,)))
        _, _, _ = self._base(r, i)
        row = r.get(key)
        after = 0 if row is None else cbor.decode(row.value)['offset']
        evidence = cbor.decode(i.evidence_bytes)
        _need(type(after) is int and 0 <= after <= len(evidence), D.REFUSED_DIGEST)
        _need(callable(fetch_blob) and callable(verify_evidence), D.REFUSED_STATE)
        result = []
        for cid in evidence[after:after+limit]:
            raw = fetch_blob(cid)
            _need(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
            _need(verify_evidence(i, cid, raw) is True, D.REFUSED_AUTH)
            result.append(raw)
        return dict(after=after, evidence=tuple(result), assignment_cid=ids.cid(i.assignment_bytes))

    def acknowledge(self, i, *, pid, inc, after, evidence):
        """CAS-advance only this receiver's exact delivered immutable prefix."""
        self._receiver(i, pid, inc)
        _need(type(after) is int and after >= 0 and type(evidence) is tuple and evidence
              and len(evidence) <= self.ro['limits']['mailbox_catalog_batch']
              and all(type(raw) is bytes for raw in evidence), D.RECORD_REJECTED)
        key = self.cursor_key(i, pid, inc)
        def change(tx, r, current, candidate):
            old = r.get(key)
            offset = 0 if old is None else cbor.decode(old.value)['offset']
            _need(offset == after, D.REFUSED_PREDECESSOR)
            expected = cbor.decode(i.evidence_bytes)[after:after+len(evidence)]
            _need([ids.cid(raw) for raw in evidence] == expected, D.REFUSED_DIGEST)
            tx.row(key, old).put(key, PROOF_CURSOR.encode(dict(v=1, offset=after+len(evidence),
                assignment_cid=ids.cid(i.assignment_bytes))))
        # The offset is part of the operation identity, retaining conflict and
        # ambiguous-reply semantics for each independent consumer.
        return self._effect(T.q_key('cursor', pid, inc, after), i,
            dict(pid=pid, inc=inc, after=after, evidence=list(evidence)), change, extra=(key,))

    def import_promotion(self, i, signed_proof, *, attempt_id, stage_promotion=None, loss_source=None,
                         verifier_digest=None):
        """One-time loss import inside the existing guarded promotion CAS.

        guardfinish supplies stage_promotion(tx, reads, inputs, ORIGINAL proof)
        and MUST retain all existing I/FAA durability/attempt/home/fence guards.
        No callback means refusal, never an alternate activation authority.
        """
        if (not callable(stage_promotion) or i.kind != 'activation'
                or not all(callable(getattr(loss_source, k, None)) for k in ('keys', 'conjoin'))):
            return T.Outcome(D.REFUSED_STATE, detail='guarded promotion mount absent')
        S.component(attempt_id)
        key = S.rest('proof-import', i.object_id, attempt_id)
        loss_keys = tuple(loss_source.keys(i))
        _need(bool(loss_keys) and len(set(loss_keys)) == len(loss_keys)
              and all(type(k) is str and k for k in loss_keys), D.REFUSED_AUTH)
        def change(tx, r, current, candidate):
            candidate_proof_conjunct(candidate, signed_proof, inputs=current,
                                     verifier_digest=verifier_digest)
            stored = r.get(self.keys(i)[4])
            _need(stored is not None and stored.value == signed_proof, D.REFUSED_RECEIPT,
                  'promotion requires the original persisted candidate proof')
            _need(r.get(key) is None, D.REFUSED_DUPLICATE)
            before_effects = tuple(tx.success)
            _need(loss_source.conjoin(tx, r, current) is None and tuple(tx.success) == before_effects,
                  D.REFUSED_AUTH, 'authenticated loss source must only compare')
            for suffix in loss_keys:
                _need(self.p.key(suffix) in r.rows, D.MISSING_FIELD)
                tx.row(suffix, r.get(suffix))
            before = set(tx.written)
            stage_promotion(tx, r, current, signed_proof)
            _need(f'own/{i.object_id}' in set(tx.written) - before, D.REFUSED_STATE,
                  'promotion must stage the existing authority effect in this CAS')
            writes = [op for op in tx.success if getattr(op, 'key', None) == self.p.key(f'own/{i.object_id}')]
            _need(len(writes) == 1 and hasattr(writes[0], 'value'), D.REFUSED_STATE)
            promoted = OWN.decode(writes[0].value)
            prior = OWN.decode(r.get(f'own/{i.object_id}').value)
            a = S.ASSIGNMENT_EVIDENCE.decode(current.assignment_bytes)
            _need((promoted['holder_pid'], promoted['holder_inc'], promoted['term'], promoted['block']) ==
                  (a['verifier_pid'], a['verifier_inc'], prior['term'] + 1, prior['block']),
                  D.REFUSED_ATTEMPT, 'promotion target differs from independent assignment')
            tx.absent(key).put(key, PROOF_IMPORT.encode(dict(v=1, assignment_cid=ids.cid(i.assignment_bytes),
                proof_digest=ids.sha256(signed_proof), attempt_id=attempt_id)))
        return self._effect(T.q_key('promote', attempt_id), i, dict(proof=signed_proof,
            attempt_id=attempt_id, verifier_digest=verifier_digest), change, extra=(key, *loss_keys), lost=True)
