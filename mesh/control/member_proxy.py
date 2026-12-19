"""Token-carrying member-API boundary, draft T1-PROXY-01 / C-RC2-10.

Wrap QuorumWorkflow's store with this facade and use carry(token) around a phase.
The workflow retains all intent, catch-up, transition and RESULT verification.
The proxy only fences and forwards. Deployments must give member-API credentials
exclusively to this boundary; these internal token bytes are not network auth.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import threading
import time

from mesh.wire.status import DynError, DynStatus as D
from . import schema as S, txn as T
from .client import StoreError, StoreUnavailable

TOKEN = S.Schema('t1-member-fencing-token', (
    S.F('v', S.UINT), *S.context_fields(), S.F('target_cluster_id', S.UINT),
    S.F('workflow_id', S.TSTR), S.F('phase', S.TSTR,
        choices=('ADD_INTENT', 'PROMOTE_INTENT', 'REMOVE_INTENT')),
    S.F('election_suffix', S.TSTR), S.F('election_revision', S.UINT),
    S.F('election_value', S.BSTR), S.F('election_lease', S.UINT),
    S.F('active_revision', S.UINT), S.F('active_value', S.BSTR),
    S.F('workflow_revision', S.UINT), S.F('workflow_value', S.BSTR),
    S.F('membership_revision', S.UINT), S.F('membership_value', S.BSTR)))
_LOCKS = {}
_FLEET_LOCKS = {}
_LOCKS_GUARD = threading.Lock()
_PHASE = {'add': ('ADD_INTENT', 'member_add_learner'),
          'promote': ('PROMOTE_INTENT', 'member_promote'),
          'remove': ('REMOVE_INTENT', 'member_remove')}


@dataclass(frozen=True)
class FencingToken:
    """Exact canonical bytes; caller cannot change a captured token in place."""
    value: bytes


def _auth(ok, message):
    if not ok:
        raise DynError(D.REFUSED_AUTH, message)


class MemberAPIProxy:
    def __init__(self, store, authority_store, partition, binding, *, run_object,
                 identities, role_cert_live, supported_run_versions=(1,), authority_home=None):
        _auth(partition.domain == 'services' and partition.partition == '0', 'services/0 authority required')
        self._target, self._authority, self.p = store, authority_store, partition
        self.ro = S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(run_object))
        _auth(self.ro['v'] in supported_run_versions, 'unsupported proxy RunObject version')
        self.policy_versions = (self.ro['v'],)
        self.authority_home = authority_home
        if self.ro['v'] == 2:
            from .router import PublicationHome
            _auth(isinstance(authority_home, PublicationHome) and authority_home.partition == partition
                  and authority_home.router.ro == self.ro,
                  'v2 proxy requires the authenticated routed authority home')
        self.binding = S.LINEAGE_BINDING.decode(S.LINEAGE_BINDING.encode(binding))
        _auth(S.binding_of(self.ro) == S.binding_of(binding) and partition.run_id == binding['run_id'],
              'proxy binding differs from sealed run')
        _auth(type(store.cluster_id) is int and store.cluster_id > 0, 'target cluster must already be pinned')
        self.target_cluster_id = store.cluster_id
        self.identities = dict(identities)
        self.role_cert_live = role_cert_live
        self._carried = ContextVar(f't1-proxy-token-{id(self)}', default=None)
        with _LOCKS_GUARD:
            self._executor = _LOCKS.setdefault(self.target_cluster_id, threading.Lock())
            # C-RC2-42.2: all per-target executors share the services/0 fleet
            # token. This local lock also serializes bounded post-fence calls
            # during token turnover; the durable token remains authoritative.
            fleet = tuple(self.binding[k] for k in ('run_genesis_id', 'run_id', 'lineage_id'))
            self._fleet_executor = _FLEET_LOCKS.setdefault(fleet, threading.Lock())

    def __getattr__(self, name):
        # All ordinary KV/election operations belong to the authority store.
        return getattr(self._authority, name)

    def member_list(self, **kwargs):
        return self._target.member_list(**kwargs)

    @property
    def endpoints(self):
        return list(self._target.endpoints)

    def set_endpoints(self, endpoints):
        self._target.set_endpoints(endpoints)

    def close(self):
        # Target and authority clients are borrowed from their composition.
        pass

    @property
    def cluster_id(self):
        return self.target_cluster_id

    def status(self, endpoint):
        _auth(endpoint in self.endpoints, 'status endpoint outside target cluster hints')
        return self._target.status(endpoint)

    @contextmanager
    def request_deadline(self, deadline):
        # The phase bounds authority reads AND physical member calls.
        with self._authority.request_deadline(deadline), self._target.request_deadline(deadline):
            yield self

    @contextmanager
    def carry(self, token):
        """Keep A1 phase signatures unchanged; token is context-local, never global."""
        context = self._carried.set(token)
        try:
            yield self
        finally:
            self._carried.reset(context)

    def capture(self, guard: T.ElectionGuard, workflow_id: str) -> FencingToken:
        """Capture an already committed A1 intent; capture alone grants nothing."""
        try:
            T.require_service(guard, self.p, 'quorum')
            S.component(workflow_id)
            rows = T.read(self._authority, self.p, ['quorum-active', f'quorum-change/{workflow_id}', 'cluster/membership'])
            workflow, membership = rows.get(f'quorum-change/{workflow_id}'), rows.get('cluster/membership')
            active = rows.get('quorum-active')
            _auth(active is not None and active.value == workflow_id.encode(), 'workflow is not the fleet-wide active one')
            _auth(workflow is not None and membership is not None, 'missing workflow or membership')
            rec = S.QUORUM_CHANGE.decode(workflow.value)
            value = TOKEN.encode(dict(v=1, **S.binding_of(self.binding),
                target_cluster_id=self.target_cluster_id, workflow_id=workflow_id, phase=rec['phase'],
                election_suffix=guard.suffix, election_revision=guard.leader_revision,
                election_value=guard.value, election_lease=guard.lease_id,
                active_revision=active.mod_revision, active_value=active.value,
                workflow_revision=workflow.mod_revision, workflow_value=workflow.value,
                membership_revision=membership.mod_revision, membership_value=membership.value))
            _auth(len(value) <= self.ro['limits']['max_value_bytes'], 'token exceeds sealed value cap')
            return FencingToken(value)
        except (T.Refuse, ValueError) as exc:
            raise DynError(D.REFUSED_AUTH, str(exc)) from None

    def _fence(self, token, kind, payload, deadline):
        from .quorum import map_members

        _auth(isinstance(token, FencingToken) and isinstance(token.value, bytes), 'live fencing token required')
        _auth(len(token.value) <= self.ro['limits']['max_value_bytes'], 'token exceeds sealed value cap')
        try:
            value = TOKEN.decode(token.value)
            _auth(S.binding_of(value) == S.binding_of(self.binding), 'wrong token binding')
            _auth(value['target_cluster_id'] == self.target_cluster_id == self._target.cluster_id,
                  'wrong token cluster')
            _auth(value['phase'] == _PHASE[kind][0], 'wrong token phase')
            _auth(value['active_value'] == value['workflow_id'].encode(), 'wrong fleet workflow token')
            S.component(value['workflow_id'])
            guard = T.ElectionGuard(value['election_suffix'], value['election_revision'],
                                    value['election_value'], value['election_lease'])
            T.require_service(guard, self.p, 'quorum')
            workflow = S.QUORUM_CHANGE.decode(value['workflow_value'])
            membership = S.CLUSTER_MEMBERSHIP.decode(value['membership_value'])
            _auth(S.binding_of(workflow) == S.binding_of(self.binding), 'wrong workflow binding')
            _auth(workflow['phase'] == value['phase'] and workflow['workflow_id'] == value['workflow_id']
                  and workflow['api_intent'] == _PHASE[kind][1], 'workflow intent differs from call')
            _auth(workflow['etcd_cluster_id'] == membership['etcd_cluster_id']
                  == format(self.target_cluster_id, 'x'), 'workflow target cluster differs')
            target = self.identities.get(workflow['target_peer_id'])
            _auth(target is not None and self.role_cert_live(target.role_cert_cid, target.peer_id) is True,
                  'target has no live certified identity')
            if kind == 'add':
                _auth(payload['is_learner'] is True and set(payload['peer_urls']) == set(target.peer_urls),
                      'add must name the intent learner and its certified peer URLs')
            else:
                members = self._target.member_list(linearizable=True, deadline=deadline)
                mapping = map_members(self.identities, members)
                member = mapping.get(target.peer_id)
                _auth(member is not None and member.id == payload['member_id'], 'member ID differs from target')
                _auth(kind != 'promote' or member.is_learner, 'promotion target is not a learner')
            rows = T.read(self._authority, self.p, ['lineage', 'genesis', 'policy', 'route', 'quorum-active',
                f"quorum-change/{value['workflow_id']}", 'cluster/membership'])
            wk = f"quorum-change/{value['workflow_id']}"
            for key, raw, rev in ((wk, value['workflow_value'], value['workflow_revision']),
                ('cluster/membership', value['membership_value'], value['membership_revision'])):
                row = rows.get(key)
                _auth(row is not None and row.value == raw and row.mod_revision == rev, 'token pin is stale')
            active = rows.get('quorum-active')
            _auth(active is not None and active.value == value['active_value']
                  and active.mod_revision == value['active_revision'], 'fleet workflow token is stale')
            tx = T.Txn(self.p, max_ops=self.ro['limits']['max_txn_ops'])
            tx.lineage(self.binding).leader(guard, service='quorum').policy(
                rows.get('policy'), supported_versions=self.policy_versions)
            if self.authority_home is not None:
                self.authority_home._transaction_base(rows, tx=tx)
            tx.row('quorum-active', active).row(wk, rows.get(wk)).row('cluster/membership', rows.get('cluster/membership'))
            T.apply_enablement(tx, rows)
            # TTL is sampled before the last fence. The elapsed read time is
            # subtracted so a delayed TTL reply cannot extend the lease horizon.
            ttl_started = time.monotonic()
            ttl = self._authority.lease_ttl(guard.lease_id)
            horizon = ttl_started + ttl - self.ro['timing']['max_skew']/1000
            _auth(horizon > deadline, 'election lease does not outlive member deadline and skew')
            ok, _, _ = T.submit_raw(self._authority, tx)
            _auth(ok is True and time.monotonic() < deadline, 'live pre-dispatch fence failed or deadline expired')
        except DynError as exc:
            if exc.status in (D.REFUSED_AUTH, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
                              D.REFUSED_PREDECESSOR, D.UNKNOWN_COMMIT):
                raise
            raise DynError(D.REFUSED_AUTH, str(exc)) from None
        except T.Refuse as exc:
            status = exc.status if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
                D.REFUSED_PREDECESSOR, D.UNKNOWN_COMMIT) else D.REFUSED_AUTH
            raise DynError(status, str(exc)) from None
        except (ValueError, TypeError, KeyError) as exc:
            raise DynError(D.REFUSED_AUTH, str(exc)) from None

    def _dispatch(self, kind, payload, token, deadline):
        token = self._carried.get() if token is None else token
        _auth(token is not None, 'live fencing token required')
        own_deadline = time.monotonic() + self.ro['limits']['member_api_deadline_ms']/1000
        deadline = own_deadline if deadline is None else min(deadline, own_deadline)
        remaining = deadline - time.monotonic()
        _auth(remaining > 0 and self._fleet_executor.acquire(timeout=remaining), 'fleet executor deadline expired')
        try:
            remaining = deadline - time.monotonic()
            _auth(remaining > 0 and self._executor.acquire(timeout=remaining), 'member executor deadline expired')
            try:
                try:
                    self._fence(token, kind, payload, deadline)
                except (StoreUnavailable, StoreError) as exc:
                    raise DynError(D.RETRY_UNAVAILABLE, 'token authority unavailable: '+str(exc)) from None
                # [DECISION] One external call, no transport retry or RESULT here.
                # A lease lost now leaves C-RC2-10's ONE bounded in-flight call.
                return getattr(self._target, 'member_'+kind)(**payload, deadline=deadline)
            finally:
                self._executor.release()
        finally:
            self._fleet_executor.release()

    def member_add(self, peer_urls, *, is_learner=True, deadline=None, token=None):
        return self._dispatch('add', dict(peer_urls=tuple(peer_urls), is_learner=is_learner), token, deadline)

    def member_promote(self, member_id, *, deadline=None, token=None):
        return self._dispatch('promote', dict(member_id=member_id), token, deadline)

    def member_remove(self, member_id, *, deadline=None, token=None):
        return self._dispatch('remove', dict(member_id=member_id), token, deadline)
