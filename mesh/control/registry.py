"""Per-run cluster registry. Binds to tests/dyn/t1/contract_draft.md, T1-REG-01.

Provisioning is internal: bootstrap authenticates the channel's provisioner key
against the root-signed operator cert before installing its registry lease.
Every registration revalidates that chain and atomically compares L and Q.
The caller verifies the sealed RunObject. The registry never
authorizes a run effect. Records are immutable; online migration needs a separate
contract. This module does not broaden the Stage 1 Partition key grammar.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
import time
from urllib.parse import urlsplit

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D
from . import schema as S, txn as T
from .client import AmbiguousCommit, Cmp, Put, Row, StoreError, StoreUnavailable

REGISTRY_PREFIX = '/parallax/registry/v1/'
REGISTRY_RUNS_PREFIX = REGISTRY_PREFIX + 'runs/'
REGISTRY_LEASE_KEY = REGISTRY_PREFIX + 'services/0/lease'
REGISTRY_QUORUM_KEY = REGISTRY_PREFIX + 'services/0/quorum-active'

REGISTRY_LEASE = S.Schema('t1-registry-lease', (
    S.F('v', S.UINT), S.F('provisioner_cert_cid', S.CID), S.F('provisioner_key_id', S.KID)))


@dataclass(frozen=True)
class RegistryAuthority:
    cert_env: bytes
    authenticated_pubkey: bytes  # authenticated channel identity, never a claimed body field
    lease_row: Row


def _require(ok, detail):
    if not ok:
        raise DynError(D.RECORD_REJECTED, detail)


def _endpoint(value):
    try:
        url = urlsplit(value)
        valid = (url.scheme in ('http', 'https') and url.hostname and url.port
                 and not url.username and not url.password and not url.query
                 and not url.fragment and url.path in ('', '/'))
    except (ValueError, TypeError):
        valid = False
    _require(valid, 'cluster endpoint must be an explicit http(s) URL with port')


CLUSTER_ENDPOINTS = S.Schema('t1-cluster-endpoints', (
    S.F('v', S.UINT), S.F('cluster_id', S.UINT),
    S.F('endpoints', S.ARRAY, elem=S.Field('endpoint', S.TSTR, check=_endpoint), order='set')))
CLUSTER_ROUTE = S.Schema('t1-cluster-route', (
    S.F('v', S.UINT), S.F('domain', S.TSTR, choices=S.DOMAINS),
    S.F('partition', S.TSTR), S.F('cluster_id', S.UINT)))


def _map_check(record):
    _require(record['generation'] == 1, 'online cluster-map changes are not authorized')
    known = {e['cluster_id'] for e in record['clusters']}
    _require(known and all(e['cluster_id'] > 0 and e['endpoints'] for e in record['clusters']),
             'clusters need positive pinned IDs and nonempty endpoints')
    endpoints = [ep for c in record['clusters'] for ep in c['endpoints']]
    _require(len(set(endpoints)) == len(endpoints), 'an endpoint cannot name two clusters')
    for entry in record['routes']:
        try:
            S.Partition(record['run_id'], entry['domain'], entry['partition'])
        except ValueError as exc:
            raise DynError(D.RECORD_REJECTED, str(exc)) from None
        _require(entry['cluster_id'] in known, 'route references an unknown cluster')
    _require({e['cluster_id'] for e in record['routes']} == known, 'unused cluster in map')
    _require({(e['domain'], e['partition']) for e in record['routes']}
             >= {(d, '0') for d in S.DOMAINS}, 'map must explicitly cover every base partition')


def _nested(schema, entry):
    _require('v' not in entry, 'nested entries do not carry v')
    schema.validate(dict(entry, v=1))


CLUSTER_MAP = S.Schema('t1-cluster-map', (
    S.F('v', S.UINT), S.F('run_id', S.HEX32), S.F('generation', S.UINT),
    S.F('clusters', S.ARRAY, elem=S.Field('cluster', S.MAP,
        check=lambda e: _nested(CLUSTER_ENDPOINTS, e)), iarray=('cluster_id',)),
    S.F('routes', S.ARRAY, elem=S.Field('route', S.MAP,
        check=lambda e: _nested(CLUSTER_ROUTE, e)), iarray=('domain', 'partition'))), validator=_map_check)
RUN_RECORD = S.Schema('t1-run-registry', (
    S.F('v', S.UINT), *S.context_fields(), S.F('generation', S.UINT, choices=(1,)),
    S.F('cluster_map_cid', S.CID), S.F('cluster_map_digest', S.DIGEST)))


class RunRegistry:
    def __init__(self, store, *, run_object, trust_store=None, route_spec=None,
                 supported_run_versions=(1,), root_pubkey=None, cert_revoked=None, clock=None):
        self.store = store
        self.ro = S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(run_object))
        _require(self.ro['v'] in supported_run_versions, 'unsupported registry RunObject version')
        self.route_spec = None if route_spec is None else cbor.decode(cbor.encode(route_spec))
        if self.ro['v'] == 2 or route_spec is not None:
            from .genesis import verify_route_spec
            _require(route_spec is not None, 'v2 registry requires sealed routes')
            verify_route_spec(self.ro, self.route_spec)
        self.limits = self.ro['limits']
        self.trust = trust_store
        # Retained only to give old callers a fail-closed migration error. A
        # boolean resolver cannot establish an accepted-head CRL or its chain.
        self.root_pubkey, self.cert_revoked = root_pubkey, cert_revoked
        self.clock = clock or (lambda: int(time.time()*1000))

    def authenticate_provisioner(self, cert_env, authenticated_pubkey):
        """C-RC2-42.1 E(actor); bootstrap calls this BEFORE installing L/Q.

        The channel supplies its authenticated key. A bearer certificate alone
        is insufficient. The revocation resolver is trusted bootstrap state.
        """
        from mesh.identity.certificates import TrustStore

        try:
            if not isinstance(self.trust, TrustStore):
                raise ValueError('registry requires TrustStore with accepted-head CRL')
            if S.binding_of(self.trust.binding) != S.binding_of(self.ro):
                raise ValueError('registry trust is for another run')
            verified = self.trust.verify_operator(cert_env)
            if self.trust.is_revoked(verified) is not False:
                raise ValueError('provisioner is revoked or revocation is unknown')
            cert = verified.body
            self.trust.receipt_time_live(cert)
            if (not isinstance(authenticated_pubkey, bytes) or len(authenticated_pubkey) != 32
                    or ids.kid(authenticated_pubkey) in self.trust.roots
                    or cert['subject_pubkey'] != authenticated_pubkey
                    or 'provision-registry' not in cert['caps']
                    or not set(cert['caps']) <= {'issue-role', 'issue-token', 'change-membership', 'provision-registry'}):
                raise ValueError('provisioner cert capability, identity, validity or revocation')
            return cert
        except (StoreUnavailable, StoreError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, 'provisioner revocation source unavailable: '+str(exc)) from None
        except (DynError, ValueError, TypeError, KeyError) as exc:
            raise DynError(D.REFUSED_AUTH, str(exc)) from None

    def _compares(self, authority, keys):
        if not isinstance(authority, RegistryAuthority) or not isinstance(authority.lease_row, Row):
            raise DynError(D.REFUSED_AUTH, 'registry authority required')
        self.authenticate_provisioner(authority.cert_env, authority.authenticated_pubkey)
        row = authority.lease_row
        expected = REGISTRY_LEASE.encode(dict(v=1, provisioner_cert_cid=ids.cid(authority.cert_env),
                                              provisioner_key_id=ids.kid(authority.authenticated_pubkey)))
        if row.key != REGISTRY_LEASE_KEY or not row.lease or row.mod_revision <= 0 or row.value != expected:
            raise DynError(D.REFUSED_AUTH, 'registry lease must bind the authenticated provisioner')
        # [DECISION] C-RC2-42.1 L is this certificate-bound leased row. Q uses
        # the existing quorum-active convention: absence means quiescent, any
        # present value blocks provisioning. Neither is a run-partition row.
        return [Cmp(REGISTRY_LEASE_KEY, 'VERSION', 'GREATER', 0),
                Cmp(REGISTRY_LEASE_KEY, 'MOD', 'EQUAL', row.mod_revision),
                Cmp(REGISTRY_LEASE_KEY, 'VALUE', 'EQUAL', row.value),
                Cmp(REGISTRY_LEASE_KEY, 'LEASE', 'EQUAL', row.lease),
                Cmp(REGISTRY_QUORUM_KEY, 'VERSION', 'EQUAL', 0),
                *(Cmp(k, 'VERSION', 'EQUAL', 0) for k in keys)]

    def _keys(self, run_id):
        if not ids.is_hex32(run_id):
            raise DynError(D.WRONG_RUN, 'registry run_id')
        key = REGISTRY_RUNS_PREFIX + run_id
        return key, key + '/clusters/1'

    def _values(self, binding, cluster_map):
        binding = S.LINEAGE_BINDING.validate(dict(binding, v=1))
        cluster_map = CLUSTER_MAP.decode(CLUSTER_MAP.encode(cluster_map))
        if self.ro['v'] == 2:
            from .genesis import verify_cluster_map
            verify_cluster_map(cluster_map, self.ro, self.route_spec)
            _require(cluster_map['generation'] == self.ro['route_generation'], 'map/route generation mismatch')
        if (S.binding_of(binding) != S.binding_of(self.ro)
                or cluster_map['run_id'] != binding['run_id']):
            raise DynError(D.WRONG_RUN, 'registry binding differs from sealed RunObject')
        raw = CLUSTER_MAP.encode(cluster_map)
        rec = RUN_RECORD.encode(dict(v=1, **S.binding_of(binding), generation=1,
            cluster_map_cid=ids.cid(raw), cluster_map_digest=ids.sha256(raw)))
        if max(len(raw), len(rec)) > self.limits['max_value_bytes']:
            raise DynError(D.SIZE_LIMIT, 'registry value exceeds sealed limit')
        return rec, raw

    def register(self, binding, cluster_map, *, authority=None, deadline=None) -> T.Outcome:
        """Create the record pair once; recover ambiguous writes from the pair."""
        rec, raw = self._values(binding, cluster_map)
        run_key, map_key = self._keys(binding['run_id'])
        own_deadline = time.monotonic() + self.limits['rpc_submit_deadline_ms']/1000
        deadline = own_deadline if deadline is None else min(deadline, own_deadline)
        # C-RC2-42.1 admits only this registry-cluster namespace exception.
        ops = [Put(run_key, rec), Put(map_key, raw)]
        compares = self._compares(authority, (run_key, map_key))
        # [DECISION] Charge the actual JSON gateway payload, which bounds the
        # smaller protobuf request as well; never estimate a fixed overhead.
        request = dict(compare=[c.to_json() for c in compares],
                       success=[o.to_json() for o in ops], failure=[])
        if (len(compares) + len(ops) > self.limits['max_txn_ops']
                or len(json.dumps(request).encode()) > self.limits['max_request_bytes']):
            raise DynError(D.REFUSED_LIMIT, 'registry transaction exceeds sealed budget')
        ambiguous = False
        try:
            if time.monotonic() >= deadline:
                return T.Outcome(D.REFUSED_DEADLINE, detail='registry dispatch deadline expired')
            result = self.store.txn(compares, ops)
            if result.succeeded:
                return T.Outcome(D.OK, result.revision)
        except AmbiguousCommit:
            ambiguous = True
        except StoreUnavailable as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        except StoreError as exc:
            return T.Outcome(D.REFUSED_STATE, detail=str(exc))
        try:
            rows, rev = self.store.get_many([run_key, map_key, REGISTRY_LEASE_KEY, REGISTRY_QUORUM_KEY])
        except (StoreUnavailable, StoreError) as exc:
            return T.Outcome(D.UNKNOWN_COMMIT if ambiguous else D.RETRY_UNAVAILABLE, detail=str(exc))
        matches = all(rows[k] is not None and rows[k].value == v for k, v in ((run_key, rec), (map_key, raw)))
        # The immutable pair is a durable receipt, including after authority
        # loss on an ambiguous dispatch. It does not prove which caller wrote.
        if ambiguous and matches:
            return T.Outcome(D.IDEMPOTENT_REPLAY, rev, detail='matching durable pair observed; writer unknown')
        if ambiguous and all(rows[k] is None for k in (run_key, map_key)):
            return T.Outcome(D.UNKNOWN_COMMIT, rev, detail='unobserved write is not proof of abort')
        if rows[REGISTRY_LEASE_KEY] != authority.lease_row:
            return T.Outcome(D.REFUSED_AUTH, rev, detail='registry lease pin is stale')
        if rows[REGISTRY_QUORUM_KEY] is not None:
            return T.Outcome(D.REFUSED_QUORUM, rev, detail='registry quorum workflow is active')
        if matches:
            return T.Outcome(D.IDEMPOTENT_REPLAY, rev, detail='matching durable pair; no write by this call')
        return T.Outcome(D.PAYLOAD_FORK, rev, detail='run_id already provisioned differently')

    def resolve(self, run_id) -> dict:
        key, map_key = self._keys(run_id)
        rows, _ = self.store.get_many([key, map_key])
        if rows[key] is None or rows[map_key] is None:
            raise DynError(D.REFUSED_PREDECESSOR, 'registry pair incomplete or absent')
        rec = RUN_RECORD.decode(rows[key].value)
        raw = rows[map_key].value
        if len(raw) > self.limits['max_value_bytes']:
            raise DynError(D.SIZE_LIMIT, 'cluster map exceeds sealed value limit')
        if ids.cid(raw) != rec['cluster_map_cid'] or ids.sha256(raw) != rec['cluster_map_digest']:
            raise DynError(D.REFUSED_DIGEST, 'registry cluster-map commitment')
        result = CLUSTER_MAP.decode(raw)
        if rec['run_id'] != run_id or result['run_id'] != run_id:
            raise DynError(D.WRONG_RUN, 'registry path/record mismatch')
        if run_id == self.ro['run_id'] and S.binding_of(rec) != S.binding_of(self.ro):
            raise DynError(D.WRONG_RUN, 'registry lineage mismatch')
        if self.ro['v'] == 2:
            _require(run_id == self.ro['run_id'], 'v2 registry resolves only its authenticated run')
            self._values(S.lineage_binding(**S.binding_of(self.ro)), result)
        return result

    def list_runs(self) -> list[str]:
        rows, _ = self.store.range_prefix(REGISTRY_RUNS_PREFIX)
        result = []
        for row in rows:
            suffix = row.key[len(REGISTRY_RUNS_PREFIX):]
            if '/' not in suffix:
                self._keys(suffix)
                rec = RUN_RECORD.decode(row.value)
                if rec['run_id'] != suffix:
                    raise DynError(D.WRONG_RUN, 'registry path/record mismatch')
                result.append(suffix)
        return result
