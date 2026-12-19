"""Elected FAA services: T-24/T-25 and the AT-23 committed-reader boundary.

One implementation serves indexer and router. A1 owns the record/index schemas
and replay accounting; E owns the FAA Ack/import producer; G owns work proofs.
Those dependencies have no permissive defaults. N fixtures supply them until
N-A1-1..4 / N-E-1 / N-G-1 land. This module never writes another partition.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from mesh.control import members as M
from mesh.control import projection as P
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.client import StoreError, StoreUnavailable
from mesh.control.services import ElectedService
from mesh.identity.signing import AuthContext
from mesh.runtime.backbone.dyn_handlers.publication import (
    DURABILITY,
    RECEIPT_SET,
    source_copy_digest,
)
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D


def require(ok, status, message):
    if not ok:
        raise DynError(status, message)


def faa_legacy_token_refused(*, run_object=None, run_dir=None, env=None, dyn_enable=False):
    """J §8.8 hook: refuse the old token authority before any file or SSH IO.

    Presence (including an empty object or unreadable run-object file) closes
    this gate. Static operation retains its existing behavior.
    """
    dynamic = dyn_enable or run_object is not None
    for values in (os.environ, env or {}):
        dynamic |= str(values.get('MESH_DYN_ENABLE', '')).lower() in ('1', 'true', 'yes', 'on')
        dynamic |= bool(values.get('MESH_DYN_RUN_DIR'))
    try:
        cwd = Path.cwd()
        roots = [cwd, *cwd.parents]
        if run_dir is not None:
            roots.append(Path(run_dir))
        for root in roots:
            try:
                (root/'run-object.cbor').lstat()
            except FileNotFoundError:
                continue
            except OSError:
                pass
            dynamic = True
            break
    except OSError:
        dynamic = True
    require(not dynamic, D.REFUSED_POLICY, 'legacy FAA token authority disabled in dynfleet')


@dataclass(frozen=True)
class FaaContracts:
    """A1-owned schemas and atomic replay accounting (N-A1-1..4).

    ``pending`` provisionally carries term/name/entries_cid/entries_digest/count;
    the immutable array is an ordered queue of partition-relative admission keys.
    Tests explicitly inject this proposed shape. There is no local schema copy.
    """
    record: S.Schema
    admission: S.Schema
    outcome: S.Schema
    pending: S.Schema
    account_replay: Callable

    @classmethod
    def from_control(cls, version=1):
        require(type(version) is int and version in (1, 2), D.REFUSED_POLICY, 'FAA contract version differs')
        names = tuple(n + ('_V2' if version == 2 else '')
                      for n in ('FAA_RECORD', 'FAA_ADMISSION', 'FAA_OUTCOME', 'FAA_PENDING'))
        require(all(hasattr(S, name) for name in names) and hasattr(T, 'faa_replay'),
                D.REFUSED_POLICY, 'N-A1-1..4: FAA schemas/replay API unavailable')
        return cls(*(getattr(S, name) for name in names), T.faa_replay)


class FaaBlobs(Protocol):
    replica_ids: list[bytes]
    def put(self, raw: bytes) -> bytes: ...
    def read(self, cid: bytes) -> bytes: ...
    def replicate_packet(self, cid: bytes, raw: bytes) -> bool: ...
    def prepare_canonical(self, name: str, version: int, raw: bytes, accepted_digest: bytes) -> None: ...


class FaaAdmissionChecks(Protocol):
    """Work proofs imported into services/0; every dependency must be tx.row-pinned.

    Checks run in grant/token/norm order after signature and exact-base checks.
    [DECISION] T-24/B3.8.1 leave these statuses unnamed: grant=REFUSED_RECEIPT,
    tokens=REFUSED_BINDING, norm=REFUSED_POLICY; producer agreement is N-G-1.
    Each must return exactly True; missing producers never authorize a packet.
    """
    def read_keys(self, request: dict) -> list[str]: ...
    def grant(self, reads, tx, request, packet, state) -> bool: ...
    def tokens(self, reads, tx, request, packet, state) -> bool: ...
    def norm(self, reads, tx, request, packet, state) -> bool: ...


def _contracts(value):
    return FaaContracts.from_control() if value is None else value


def _blob(read_blob, cid, digest=None):
    try:
        raw = read_blob(cid)
    except (FileNotFoundError, KeyError) as exc:
        raise DynError(D.RETRY_UNAVAILABLE, 'FAA blob unavailable') from exc
    require(isinstance(raw, bytes) and ids.cid(raw) == cid
            and (digest is None or ids.sha256(raw) == digest), D.REFUSED_DIGEST, 'FAA blob CID/digest differs')
    return raw


def _state_blob(run, record, read_blob, deadline):
    if run is not None and 'native_faa_paging' in run:
        from mesh.runtime.native_faa_pages import assemble
        return assemble(record, run, read_blob, boundary=lambda: _deadline(deadline))
    return _blob(read_blob, record['state_cid'], record['state_digest'])


def _entries(read_blob, cid, digest, count):
    result = cbor.decode(_blob(read_blob, cid, digest))
    require(isinstance(result, list) and len(result) == count, D.REFUSED_DIGEST, 'FAA array count differs')
    return result


def _auth(reads, pid, inc):
    key = S.rest('auth', pid, inc)
    row = reads.get(key)
    if row is None or not row.lease:
        return False
    auth = M.AUTH_KEY.decode(row.value)
    return (auth['participant_id'], auth['incarnation'], auth['lease_id']) == (pid, inc, str(row.lease))


def _pin_auth(tx, reads, pid, inc, *, live=True):
    key = S.rest('auth', pid, inc)
    if live:
        require(_auth(reads, pid, inc), D.REFUSED_AUTH, 'contributor auth absent, expired or replaced')
    tx.row(key, reads.get(key))
    if live:
        tx.lease(key, reads.get(key).lease)


def _identity(admission):
    return {'participant_id': admission['contributor_pid'], 'incarnation': admission['contributor_inc'],
                'seq': admission['seq'], 'packet_digest': admission['packet_digest']}


def _proof_order(values):
    return cbor.sorted_iarray(values, ('participant_id', 'incarnation', 'seq'))


def _deadline(deadline):
    if deadline is not None:
        require(type(deadline) in (int, float) and deadline < float('inf'),
                D.RECORD_REJECTED, 'invalid FAA original deadline')
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE, 'FAA original deadline elapsed')


def _verify_receipts(reads, *, name, version, record, binding, read_blob, raw):
    require(ids.cid(raw) == record['state_cid'] and ids.sha256(raw) == record['state_digest'],
            D.REFUSED_DIGEST, 'FAA read bytes differ from committed state')
    return _verify_copy_commitments(reads, name=name, version=version, record=record, binding=binding, read_blob=read_blob)


def _verify_copy_commitments(reads, *, name, version, record, binding, read_blob):
    """Authenticate both readback commitments to this exact logical state."""
    key = S.rest('receipt', 'faa', name, version)
    require(reads.get(key) is not None, D.REFUSED_RECEIPT, 'FAA ReceiptSet not committed')
    rs = RECEIPT_SET.decode(reads.get(key).value)
    effect = {'name': name, 'version': version, 'state_cid': record['state_cid'],
                  'accepted_set_digest': record['accepted_set_digest']}
    require(S.binding_of(rs) == binding and rs['object_kind'] == 'faa' and rs['object_id'] == name
            and rs.get('version') == version and 'attempt_id' not in rs and 'q' not in rs,
            D.REFUSED_RECEIPT, 'FAA receipt context/object/version differs')
    require(rs['count'] == len(rs['receipt_bytes']) == len(rs['replica_ids']) == len(rs['failure_domains']) == 2
            and len(set(rs['replica_ids'])) == len(set(rs['failure_domains'])) == 2
            and not rs['single_copy'] and 'degraded_decision_digest' not in rs,
            D.REFUSED_RECEIPT, 'FAA requires two replicas in distinct failure domains')
    require(rs['cid'] == ids.cid(cbor.encode(rs['receipt_bytes']))
            and rs['effect_input_digest'] == ids.sha256(cbor.encode([effect, effect]))
            and rs['state_digest'] == record['state_digest']
            and record['state_cid'] == ids.CID_PREFIX + rs['state_digest'], D.REFUSED_DIGEST, 'FAA receipt set digest differs')
    keys = [key]
    for signed, peer, domain in zip(rs['receipt_bytes'], rs['replica_ids'], rs['failure_domains'], strict=True):
        pub = peer[-32:]
        require(ids.peer_id(pub) == peer, D.REFUSED_SIGNATURE, 'FAA replica lacks identity PeerId')
        body = DURABILITY.validate(envelope.verify('durability-receipt', signed, pub).body)
        require(body['fsync'] is True, D.RECORD_REJECTED, 'process-only FAA acknowledgement')
        require(S.binding_of(body) == binding and body['object_kind'] == 'faa' and body['object_id'] == name
                and body.get('version') == version and 'attempt_id' not in body and 'q' not in body
                and body['replica'] == peer and body['failure_domain'] == domain and body['effect'] == effect,
                D.REFUSED_RECEIPT, 'FAA receipt signer/context/effect differs')
        require(body['bytes_cid'] == record['state_cid'] and body['readback_digest'] == record['state_digest'],
                D.REFUSED_DIGEST, 'FAA replica read-back differs')
        ck = S.rest('relay-copy', peer)
        require(reads.get(ck) is not None, D.REFUSED_RECEIPT, 'FAA replica authorization copy absent')
        copy = P.SOURCE_COPY.decode(reads.get(ck).value)
        require(copy['copy_kind'] == 'relay' and copy['source_domain'] == 'relays'
                and copy['source_partition'] == '0' and copy['source_lineage'] == binding['lineage_id']
                and copy['decision_digest'] == source_copy_digest(copy), D.REFUSED_RECEIPT, 'FAA replica copy differs')
        relay = cbor.decode(_blob(read_blob, copy['payload_cid'], copy['payload_digest']))
        require(relay.get('peer_id') == peer and relay.get('status') == 'active'
                and relay.get('failure_domain') == domain, D.REFUSED_RECEIPT, 'FAA replica not authorized in this domain')
        keys.append(ck)
    return keys


class FaaOutcomeReader:
    """A7-04 retained outcomes from any relay, without an election handle."""
    def __init__(self, store, partition, *, name, binding, read_blob, contracts=None):
        require(name in ('indexer', 'router') and partition.domain == 'services'
                and partition.partition == '0' and partition.run_id == binding['run_id'],
                D.REFUSED_BINDING, 'FAA outcome reader must use services/0 and a contract name')
        require(callable(read_blob), D.REFUSED_POLICY, 'FAA outcome read-back provider unavailable')
        self.store, self.p, self.name = store, partition, name
        self.binding, self.read_blob, self.contracts = S.binding_of(binding), read_blob, _contracts(contracts)

    def query(self, q):
        """A0/A7 retained receipt, plus immutable A6-13 accepted/excluded proof.

        Admission success grants no inclusion right. PENDING proves no decision
        through the returned revision, never a rejection or a new request id.
        """
        require(isinstance(q, str) and q.startswith(('faa.'+self.name+'.', 'faa-admit.'+self.name+'.')),
                D.REFUSED_BINDING, 'FAA query names another service')
        row, rev = T.get_receipt(self.store, self.p, q)
        if row is None:
            return {'status': int(D.PENDING), 'revision': rev, 'receipt': None, 'outcome': None, 'accepted': [], 'excluded': []}
        receipt = S.OPERATION_RECEIPT.decode(row.value)
        require(S.binding_of(receipt) == self.binding and receipt['q'] == q,
                D.REFUSED_RECEIPT, 'FAA retained receipt context/identity differs')
        semantic = {k: receipt[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}
        require(receipt['decision_digest'] == ids.sha256(cbor.encode(semantic)),
                D.REFUSED_RECEIPT, 'FAA retained receipt decision differs')
        outcome_keys = [k for k in receipt['affected_keys'] if k.startswith('faa-outcome/'+self.name+'/')]
        outcome, accepted, excluded = None, [], []
        if outcome_keys:
            proof = T.read(self.store, self.p, outcome_keys)
            outcome = proof.decoded(outcome_keys[0], self.contracts.outcome)
            require(len(outcome_keys) == 1 and outcome is not None and outcome['settlement'] == 'canonical'
                    and outcome['name'] == self.name
                    and outcome_keys[0] == S.rest('faa-outcome', self.name, outcome['version']),
                    D.REFUSED_PREDECESSOR, 'FAA outcome unavailable or identity differs')
            accepted = _entries(self.read_blob, outcome['accepted_set_cid'], outcome['accepted_set_digest'], outcome['accepted_count'])
            excluded = _entries(self.read_blob, outcome['excluded_set_cid'], outcome['excluded_set_digest'], outcome['excluded_count'])
        return {'status': int(D.OK), 'revision': row.mod_revision, 'receipt': receipt, 'outcome': outcome,
                    'accepted': accepted, 'excluded': excluded}


class FaaAuthority:
    """One leader instance for name=indexer|router, always services/0.

    ``submit(ctx, request)`` accepts only a B-authenticated HandlerContext. RpcAuth
    binds the control body's CID/digest to the node; A(contributor) is separately
    read and compared at commit. N-B-1 / WIRE-4 will replace this interim domain.
    ``canonicalize`` stages bytes and receipts before its ONE T-25 conjunction.
    Reconcile reconstructs solely from committed rows, never a packet inbox.
    """
    def __init__(self, store, partition, binding, run_object, *, name, leader,
                 seed_state, blobs: FaaBlobs, checks: FaaAdmissionChecks, contracts=None,
                 owner_policy=None, canonical_source=None):
        require(name in ('indexer', 'router') and partition.domain == 'services'
                and partition.partition == '0' and partition.run_id == binding['run_id'],
                D.REFUSED_BINDING, 'FAA must use services/0 and a contract name')
        self.store, self.p, self.name = store, partition, name
        from mesh.runtime.backbone.dyn_handlers.publication import owner_run_object
        self.binding, self.ro = S.binding_of(binding), owner_run_object(run_object, owner_policy)
        self.owner_policy, self.canonical_source = owner_policy, canonical_source
        require(S.binding_of(self.ro) == self.binding, D.WRONG_RUN, 'FAA RunObject binding differs')
        self.contracts = FaaContracts.from_control(self.ro['v']) if contracts is None else contracts
        self.blobs, self.checks, self.leader = blobs, checks, leader
        require(checks is not None and blobs is not None, D.REFUSED_POLICY, 'FAA work/durability producers unavailable')
        if self.ro['v'] == 2:
            from mesh.data.work_proof import ProductiveWorkChecks
            require(type(checks) is ProductiveWorkChecks and all(callable(getattr(canonical_source, method, None))
                    for method in ('admission_keys', 'base_key', 'pending', 'prepare', 'verify_state')),
                    D.RETRY_UNAVAILABLE, 'FAA productive work/canonical source bundle unmounted')
        T.require_service(leader, partition, 'faa-'+name)
        from mesh.runtime import indexer_faa, router_faa
        self.kernel = indexer_faa if name == 'indexer' else router_faa
        seed = self.kernel.decode_state(seed_state)
        require(seed['version'] == 0 and seed['optimizer_step'] == 0 and seed['run_id'] == self.p.run_id
                and seed['generation'] == self.binding['lineage_id'], D.REFUSED_BINDING, 'FAA seed context/version differs')
        self.seed_state = bytes(seed_state)
        self._effect_lock = threading.RLock()
        self._pending_effect = None
        # [DECISION] fixture-only N-A1-3: faa-pending/<name> is the
        # R(admit-index) row. A1 must ratify the alias and queue shape.
        self.fk, self.ik, self.rk = 'faa/'+name, 'faa-pending/'+name, 'root/faa/'+name
        self.replay_key, self.verifier_key = 'replay/index/faa.'+name, 'verifier/faa/'+name
        limit = self.ro['limits']['faa_contributor_batch']
        require(type(limit) is int and 1 <= limit <= 13, D.REFUSED_LIMIT, 'N-22 sealed FAA batch exceeds 13')
        T.seal_limits(partition.run_id, max_txn_ops=self.ro['limits']['max_txn_ops'],
            replay_window_keys=self.ro['limits']['replay_window_keys'],
            max_request_bytes=self.ro['limits']['max_request_bytes'], max_value_bytes=self.ro['limits']['max_value_bytes'])

    def _put(self, raw):
        cid = self.blobs.put(raw)
        require(_blob(self.blobs.read, cid) == raw, D.REFUSED_DIGEST, 'FAA uploaded bytes differ from read-back')
        return cid

    def _queue(self, reads):
        row = reads.decoded(self.ik, self.contracts.pending)
        if row is None:
            return []
        require(row['name'] == self.name, D.REFUSED_BINDING, 'FAA pending name differs')
        entries = _entries(self.blobs.read, row['entries_cid'], row['entries_digest'], row['count'])
        require(len(entries) <= self.ro['limits']['replay_window_keys'] and len(set(entries)) == len(entries)
                and all(isinstance(x, str) and x.startswith('faa-admit/'+self.name+'/') for x in entries),
                D.REFUSED_STATE, 'FAA pending queue invalid')
        return entries

    def _pending(self, reads, entries):
        raw = cbor.encode(entries)
        previous = reads.decoded(self.ik, self.contracts.pending)
        return self.contracts.pending.encode({'v': 1, 'term': 1 if previous is None else previous['term']+1,
            'name': self.name, 'entries_cid': self._put(raw), 'entries_digest': ids.sha256(raw), 'count': len(entries)})

    def _base_tx(self, reads):
        require(reads.get(self.leader.suffix) is not None
                and reads.get(self.leader.suffix).mod_revision == self.leader.leader_revision
                and reads.get(self.leader.suffix).value == self.leader.value,
                D.RETRY_NOT_LEADER, 'FAA leader revision changed')
        policy = reads.decoded('policy', S.POLICY_COPIES)
        require(policy is not None and policy['run_object_digest'] == ids.sha256(S.RUN_OBJECTS.encode(self.ro)),
                D.REFUSED_POLICY, 'FAA sealed RunObject policy differs')
        tx = T.Txn(self.p).lineage(dict(v=1, **self.binding)).leader(self.leader, service='faa-'+self.name)
        T.effect_policy(tx, reads, self.ro, self.owner_policy, self.blobs.read)
        return tx

    def _classify(self, reads, included=()):
        leader = reads.get(self.leader.suffix)
        if leader is None or leader.mod_revision != self.leader.leader_revision or leader.value != self.leader.value:
            return D.RETRY_NOT_LEADER
        if any(not _auth(reads, pid, inc) for pid, inc in included):
            return D.REFUSED_AUTH
        return D.REFUSED_PREDECESSOR

    def _commit(self, q, phash, keys, build, included=()):
        effect = (q, phash, keys, build, included)
        with self._effect_lock:
            if self._pending_effect is not None:
                old = self._pending_effect
                resolved = self._run_effect(old)
                if self._pending_effect is not None:
                    return T.Outcome(D.UNKNOWN_COMMIT, detail='FAA still resolving '+old[0])
                if (q, phash) == old[:2]:
                    return resolved
            return self._run_effect(effect)

    def _run_effect(self, effect):
        q, phash, keys, build, included = effect
        was_unknown = self._pending_effect is not None
        out = T.commit(self.store, self.p, q=q, phash=phash,
            read_suffixes=['policy', self.leader.suffix, *keys], build=build,
            classify=lambda reads: self._classify(reads, included), attempts=1,
            retry_min_ms=self.ro['limits']['cas_retry_min_ms'], retry_max_ms=self.ro['limits']['cas_retry_max_ms'])
        self._pending_effect = (effect if out.status == D.UNKNOWN_COMMIT
            or was_unknown and out.status == D.RETRY_UNAVAILABLE else None)
        if was_unknown and out.status == D.RETRY_UNAVAILABLE:
            return T.Outcome(D.UNKNOWN_COMMIT, detail='FAA original outcome still unavailable: '+q)
        return out

    def _resume_pending(self):
        with self._effect_lock:
            if self._pending_effect is None:
                return None
            # A0-17: resubmit exactly the original q/hash and pinned prepared
            # candidate before planning a different effect. A newly elected
            # leader has no such memory and resumes from committed rows only;
            # the old election revision makes its outstanding CAS harmless.
            return self._run_effect(self._pending_effect)

    def submit(self, ctx, request):
        try:
            from mesh.runtime.cpu_faa_replay import replay_scope
            with replay_scope():
                return self._submit(ctx, request)
        except (DynError, T.Refuse) as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except (StoreError, StoreUnavailable, FileNotFoundError) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        except (ValueError, KeyError, TypeError) as exc:
            return T.Outcome(D.RECORD_REJECTED, detail=str(exc))

    def _submit(self, ctx, request):
        if self.ro['v'] == 2:
            from mesh.runtime.fleet_faa import submit
            return submit(self, ctx, request)
        fields = {'v', 'run_genesis_id', 'run_id', 'lineage_id', 'name', 'participant_id', 'incarnation',
                  'seq', 'base_version', 'packet_cid', 'packet_digest', 'actual_tokens', 'grant_context', 'rng_context'}
        require(isinstance(request, dict) and set(request) == fields and request['v'] == 1,
                D.RECORD_REJECTED, 'FAA submit field coverage differs')
        pid, inc, seq = request['participant_id'], request['incarnation'], request['seq']
        require(ids.is_hex64(pid) and all(type(x) is int and x > 0 for x in (inc, seq))
                and type(request['base_version']) is int and request['base_version'] >= 0
                and type(request['actual_tokens']) is int and request['actual_tokens'] > 0
                and ids.is_cid(request['packet_cid'])
                and all(isinstance(request[k], bytes) and len(request[k]) == 32
                        for k in ('packet_digest', 'grant_context', 'rng_context')),
                D.RECORD_REJECTED, 'FAA submit types differ')
        require(request['name'] == self.name and S.binding_of(request) == self.binding,
                D.WRONG_RUN, 'FAA contribution context differs')
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE, 'FAA submit expired')
        key = S.rest('faa-admit', self.name, pid, inc, seq)
        q, phash = T.q_key('faa-admit', self.name, pid, inc, seq), T.payload_hash(request)

        def build(reads):
            tx = self._base_tx(reads)
            _pin_auth(tx, reads, pid, inc)
            current = reads.decoded(self.fk, self.contracts.record)
            require(current is not None and current['settlement'] == 'canonical', D.REFUSED_PREDECESSOR, 'FAA genesis absent')
            tx.row(self.fk, reads.get(self.fk))
            if reads.get(key) is not None:
                old = self.contracts.admission.decode(reads.get(key).value)
                raise DynError(D.REFUSED_DUPLICATE if old['packet_digest'] == request['packet_digest']
                               else D.PAYLOAD_FORK, 'FAA contribution key already admitted')
            tx.absent(key)
            # B verified this RpcAuth before dispatch. It binds the exact small
            # control body and node key; no shared token or admission cache.
            # R0's ForwardAuth carries B's verified context in .auth and keeps
            # the original signed wrapper for forwarding. Accept that concrete
            # B result as well as the direct dispatcher embedding.
            verified = getattr(ctx.auth, 'auth', ctx.auth)
            require(isinstance(verified, AuthContext) and ctx.participant_id == pid and ctx.incarnation == inc
                    and ids.participant_id(ctx.signer_key) == pid
                    and S.binding_of(vars(verified)) == self.binding
                    and verified.payload_digest == ids.sha256(cbor.encode(request)),
                    D.REFUSED_SIGNATURE, 'FAA RpcAuth does not bind this node/packet')
            require(request['base_version'] == current['version'], D.REFUSED_PREDECESSOR, 'FAA base/staleness differs')
            state = self.kernel.decode_state(_blob(self.blobs.read, current['state_cid'], current['state_digest']))
            raw = _blob(self.blobs.read, request['packet_cid'], request['packet_digest'])
            packet = self.kernel.decode_packet(raw)
            self.kernel.validate_packet(packet, state)
            for check, status in ((self.checks.grant, D.REFUSED_RECEIPT), (self.checks.tokens, D.REFUSED_BINDING),
                                  (self.checks.norm, D.REFUSED_POLICY)):
                require(check(reads, tx, request, packet, state) is True, status, 'FAA work check refused')
            # Bulk bytes first: a read-back and replication precede this CAS.
            require(self.blobs.replicate_packet(request['packet_cid'], raw) is True,
                    D.REFUSED_RECEIPT, 'FAA packet not durably replicated')
            queue = self._queue(reads)
            tx.row(self.ik, reads.get(self.ik))
            admission = dict(v=1, term=1, name=self.name, contributor_pid=pid, contributor_inc=inc, seq=seq,
                **{k: request[k] for k in ('packet_cid', 'packet_digest', 'actual_tokens', 'grant_context', 'rng_context')})
            tx.put(key, self.contracts.admission.encode(admission))
            tx.put(self.ik, self._pending(reads, [*queue, key]))
            self.contracts.account_replay(tx, reads, self.name, admission_delta=1, operation_slots=1,
                                         run_object=self.ro, binding=self.binding)
            _deadline(ctx.deadline)
            tx.receipt(q, phash, 'OK', self.binding)
            return tx

        keys = [self.fk, key, self.ik, self.replay_key, S.rest('auth', pid, inc), *self.checks.read_keys(request)]
        out = self._commit(q, phash, keys, build, [(pid, inc)])
        if out.status == D.IDEMPOTENT_REPLAY:
            return T.Outcome(D.REFUSED_DUPLICATE, out.revision, out.result, out.receipt, 'retained FAA admission receipt')
        return out

    def canonicalize(self):
        try:
            from mesh.runtime.cpu_faa_replay import replay_scope
            # Autonomous N reconciliation has no RPC decoding scope. Bound
            # the same pure immutable-byte work to this ONE original effect;
            # every source/signature/live guard and comparison still runs.
            # Neither a prepared proposal nor an unknown effect gets a new
            # deadline, and no decoded value or digest survives this call.
            with cbor.decoding_scope(), replay_scope():
                return self._canonicalize()
        except (DynError, T.Refuse) as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except (StoreError, StoreUnavailable, FileNotFoundError) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        except (ValueError, KeyError, TypeError) as exc:
            return T.Outcome(D.RECORD_REJECTED, detail=str(exc))

    def _canonicalize(self):
        resumed = self._resume_pending()
        if resumed is not None:
            return resumed
        if self.ro['v'] == 2:
            from mesh.runtime.fleet_faa import commit_prepared
            proposal = self.canonical_source.prepare(self)
            outcome = commit_prepared(self, proposal)
            from mesh.runtime.cpu_faa_seeds import CpuSeedGuard
            from mesh.runtime.cpu_faa_round import CpuFaaRoundGuard
            if type(proposal.proof) in (CpuSeedGuard,CpuFaaRoundGuard):
                self.canonical_source.rejected_preparation(self,proposal,outcome)
            return outcome
        hint = T.read(self.store, self.p, [self.fk, self.ik])
        queue = self._queue(hint)
        previous = hint.decoded(self.fk, self.contracts.record)
        require(previous is None or queue, D.REFUSED_QUORUM, 'FAA has no pending cohort')
        # Version 0 is the first T-25, C-RC2-50 S5-4. base=None is represented
        # by absence until N-A1-2 rules its schema encoding. Genesis folds none.
        selected = [] if previous is None else queue[:self.ro['limits']['faa_contributor_batch']]
        ah = T.read(self.store, self.p, selected)
        admissions = [ah.decoded(k, self.contracts.admission) for k in selected]
        require(all(a is not None for a in admissions), D.REFUSED_PREDECESSOR, 'FAA pending admission disappeared')
        auth_keys = [S.rest('auth', a['contributor_pid'], a['contributor_inc']) for a in admissions]
        copies = [S.rest('relay-copy', peer) for peer in self.blobs.replica_ids]
        keys = [self.fk, self.ik, self.rk, self.replay_key, self.verifier_key, 'policy', self.leader.suffix,
                *selected, *auth_keys, *copies]
        reads = T.read(self.store, self.p, keys)
        self._base_tx(reads)
        require(all(reads.get(k) == hint.get(k) for k in (self.fk, self.ik))
                and all(reads.get(k) == ah.get(k) for k in selected),
                D.REFUSED_PREDECESSOR, 'FAA queue/predecessor changed during discovery')
        state = self.kernel.decode_state(self.seed_state if previous is None else
            _blob(self.blobs.read, previous['state_cid'], previous['state_digest']))
        version = 0 if previous is None else previous['version']+1
        require(previous is None or previous['settlement'] == 'canonical'
                and state['version'] == previous['version'], D.REFUSED_PREDECESSOR, 'FAA predecessor not canonical')
        # Exact builder estimator before any version-addressed receipt import.
        # Extra replica/root/index guards reduce the A9-04a baseline (21+6N),
        # never increase its sealed ceiling of 13 (N-22).
        while True:
            plan = self._plan(reads, selected, state, previous, version)
            if self._estimate(reads, plan).op_count <= min(100, self.ro['limits']['max_txn_ops']):
                break
            require(bool(selected), D.REFUSED_LIMIT, 'FAA base conjunction exceeds sealed op cap')
            selected = selected[:-1]
            require(selected or previous is None, D.REFUSED_LIMIT, 'FAA one-contributor conjunction exceeds op cap')
        raw = plan['raw']
        state_cid = self._put(raw)
        accepted_raw, excluded_raw = cbor.encode(plan['accepted']), cbor.encode(plan['excluded'])
        accepted_cid, excluded_cid = self._put(accepted_raw), self._put(excluded_raw)
        record = {'v': 1, 'term': 1 if previous is None else previous['term']+1, 'name': self.name, 'version': version,
            'state_cid': state_cid, 'state_digest': ids.sha256(raw), 'accepted_set_cid': accepted_cid,
            'accepted_set_digest': ids.sha256(accepted_raw), 'accepted_count': len(plan['accepted']), 'settlement': 'canonical'}
        if previous is not None:
            record['base'] = previous['version']
        outcome = dict(v=1, term=1, name=self.name, version=version,
            **{k: record[k] for k in ('accepted_set_cid', 'accepted_set_digest', 'accepted_count', 'settlement')},
            excluded_set_cid=excluded_cid, excluded_set_digest=ids.sha256(excluded_raw), excluded_count=len(plan['excluded']))
        ok, receipt_key = S.rest('faa-outcome', self.name, version), S.rest('receipt', 'faa', self.name, version)
        pending = self._pending(reads, [key for key in queue if key not in selected])
        self.blobs.prepare_canonical(self.name, version, raw, record['accepted_set_digest'])
        semantic = dict(**self.binding, name=self.name, cohort_digest=plan['digest'])
        if previous is not None:
            semantic['base_version'] = previous['version']
        q = T.q_key('faa', self.name, 'none' if previous is None else previous['version'], plan['digest'])
        phash = T.payload_hash(semantic)
        rootrow = reads.decoded(self.rk, S.RETENTION_ROOT)
        proof = T.read(self.store, self.p, [receipt_key, *copies])
        _verify_receipts(proof, name=self.name, version=version, record=record, binding=self.binding,
                         read_blob=self.blobs.read, raw=raw)
        root_cid = self._put(cbor.encode({'record': record, 'outcome': outcome, 'receipt_set': proof.get(receipt_key).value,
                                           'pending': pending}))
        root = S.RETENTION_ROOT.encode({'v': 1, 'term': 1 if rootrow is None else rootrow['term']+1,
            'object': 'faa/'+self.name, 'root_kind': 'faa', 'cid': root_cid, 'source_decision': phash,
            'pin_generation': 1 if rootrow is None else rootrow['pin_generation']+1})

        def build(now):
            tx = self._base_tx(now)
            for pid, inc in plan['included']:
                _pin_auth(tx, now, pid, inc)
            require(all(now.get(k) == reads.get(k) for k in [self.fk, self.ik, self.rk, *selected, *auth_keys, *copies]),
                    D.REFUSED_PREDECESSOR, 'FAA canonical inputs changed after prepare')
            T.candidate_effect(tx, now, run_object=self.ro, candidate=record, kind='faa',
                object_id=self.name, term=record['term'], sequence=version, parent_key=self.fk,
                verifier_key=self.verifier_key)
            tx.row(self.fk, now.get(self.fk)).row(self.ik, now.get(self.ik)).row(self.rk, now.get(self.rk)).absent(ok)
            for key in selected:
                admission = now.decoded(key, self.contracts.admission)
                tx.row(key, now.get(key))
                pair = admission['contributor_pid'], admission['contributor_inc']
                if pair not in plan['included']:
                    _pin_auth(tx, now, *pair, live=False)
                if key in plan['accepted_keys']:
                    tx.delete(key)
            for key in _verify_receipts(now, name=self.name, version=version, record=record,
                                       binding=self.binding, read_blob=self.blobs.read, raw=raw):
                tx.row(key, now.get(key))
            tx.put(self.fk, self.contracts.record.encode(record)).put(ok, self.contracts.outcome.encode(outcome))
            tx.put(self.ik, pending).put(self.rk, root)
            self.contracts.account_replay(tx, now, self.name, admission_delta=-len(plan['accepted_keys']),
                                         operation_slots=1, run_object=self.ro, binding=self.binding)
            tx.receipt(q, phash, 'OK', self.binding)
            return tx
        included = plan['included']
        return self._commit(q, phash, [*keys, receipt_key, ok], build, included)

    def _plan(self, reads, selected, state, previous, version):
        accepted, excluded, packets, accepted_keys, included = [], [], [], [], []
        seen = set()
        for key in selected:
            a = reads.decoded(key, self.contracts.admission)
            require(a['name'] == self.name and key == S.rest('faa-admit', self.name, a['contributor_pid'],
                    a['contributor_inc'], a['seq']), D.REFUSED_BINDING, 'FAA admission path differs')
            packet = self.kernel.decode_packet(_blob(self.blobs.read, a['packet_cid'], a['packet_digest']))
            pair = a['contributor_pid'], a['contributor_inc']
            eligible = _auth(reads, *pair) and pair not in seen
            if packet['base_version'] != state['version']:
                eligible = False
            if eligible:
                try:
                    self.kernel.validate_packet(packet, state)
                except ValueError:
                    # B3.8.1/A6-13: a per-packet kernel refusal is terminal
                    # exclusion, never a standing refusal of the whole queue.
                    eligible = False
            if eligible:
                accepted.append(_identity(a))
                accepted_keys.append(key)
                included.append(pair)
                seen.add(pair)
                # [DECISION] legacy numeric node_id/packet_id are diagnostics.
                # The kernel's dedup identity is a deterministic ordinal of
                # authenticated cohort entries, never a trainer's roster claim.
                packets.append(dict(packet, node_id=len(packets), packet_id=str(len(packets))))
            else:
                excluded.append(_identity(a))
        if self.name == 'router' and packets:
            fresh = self.kernel.fresh_evidence(packets, state['config']['max_evidence_age_steps'])
            keep = {p['packet_id'] for p in fresh}
            kept_packets, kept_proof, kept_keys, kept_included = [], [], [], []
            for packet, proof, key, pair in zip(packets, accepted, accepted_keys, included, strict=True):
                if packet['packet_id'] in keep:
                    kept_packets.append(packet)
                    kept_proof.append(proof)
                    kept_keys.append(key)
                    kept_included.append(pair)
                else:
                    excluded.append(proof)
            packets, accepted, accepted_keys, included = kept_packets, kept_proof, kept_keys, kept_included
        folded = None
        if packets:
            try:
                digest = ids.sha256(cbor.encode({'accepted': _proof_order(accepted), 'excluded': _proof_order(excluded)}))
                folded = self.kernel.apply_round(state, packets, round_id=digest.hex())
            except ValueError:
                # [DECISION] On a kernel exception, retain the oldest foldable
                # prefix, excluding each entry that makes it invalid. Probe
                # against the same predecessor; publish only the final fold
                # bound to the complete accepted/excluded digest (A6-13).
                kept_packets, kept_proof, kept_keys, kept_included = [], [], [], []
                for packet, proof, key, pair in zip(packets, accepted, accepted_keys, included, strict=True):
                    trial = [*kept_packets, packet]
                    try:
                        self.kernel.apply_round(state, trial, round_id=ids.sha256(cbor.encode([*kept_proof, proof])).hex())
                    except ValueError:
                        excluded.append(proof)
                    else:
                        kept_packets.append(packet)
                        kept_proof.append(proof)
                        kept_keys.append(key)
                        kept_included.append(pair)
                packets, accepted, accepted_keys, included = kept_packets, kept_proof, kept_keys, kept_included
        accepted, excluded = _proof_order(accepted), _proof_order(excluded)
        digest = ids.sha256(cbor.encode({'accepted': accepted, 'excluded': excluded}))
        if packets:
            candidate, numerical = (self.kernel.apply_round(state, packets, round_id=digest.hex())
                                    if folded is None else folded)
            require(candidate['version'] == version and not numerical.get('held', False),
                    D.REFUSED_QUORUM, 'FAA numerical cohort did not produce a version')
            # Router's legacy fresh_evidence can filter; every accepted proof
            # must actually be folded. Never certify an implicit filtered set.
            require(len(numerical['packet_ids']) == len(packets), D.REFUSED_PREDECESSOR, 'FAA kernel filtered admitted cohort')
        elif previous is None:
            candidate = state
        else:
            # [DECISION] an all-excluded outcome advances the canonical version
            # without an optimizer step. Excluded admissions stay for T-63,
            # but leave the pending dependency queue atomically (A6-13).
            candidate = dict(state, version=version, last_receipt=None)
        return {'raw': self.kernel.encode_state(candidate), 'accepted': accepted, 'excluded': excluded,
            'accepted_keys': accepted_keys, 'included': included, 'selected': selected, 'digest': digest, 'version': version}

    def _estimate(self, reads, plan):
        tx = self._base_tx(reads)
        T.apply_enablement(tx, T.Reads(self.p, reads.revision,
            dict(reads.rows, **{self.p.key('route'): self.store.get(self.p.key('route'))[0]})))
        for key in (self.fk, self.ik, self.rk):
            tx.row(key, reads.get(key))
        tx.absent(self.verifier_key).absent(S.rest('faa-outcome', self.name, plan['version']))
        receipt = S.rest('receipt', 'faa', self.name, plan['version'])
        # R(receipt) is always two compares once E's import commits.
        tx.present(receipt).mod(receipt, 1)
        for peer in self.blobs.replica_ids:
            key = S.rest('relay-copy', peer)
            tx.row(key, reads.get(key))
        for pid, inc in plan['included']:
            _pin_auth(tx, reads, pid, inc)
        for key in plan['selected']:
            a = reads.decoded(key, self.contracts.admission)
            tx.row(key, reads.get(key))
            if (a['contributor_pid'], a['contributor_inc']) not in plan['included']:
                _pin_auth(tx, reads, a['contributor_pid'], a['contributor_inc'], live=False)
            if key in plan['accepted_keys']:
                tx.delete(key)
        for key in (self.fk, self.ik, self.rk, S.rest('faa-outcome', self.name, plan['version'])):
            tx.put(key, b'')
        self.contracts.account_replay(tx, reads, self.name, admission_delta=-len(plan['accepted_keys']),
                                     operation_slots=1, run_object=self.ro, binding=self.binding)
        tx.receipt('estimate', bytes(32), 'OK', self.binding)
        return tx

    def reconcile(self):
        resumed = self._resume_pending()
        if resumed is not None:
            return [resumed]
        reads = T.read(self.store, self.p, [self.fk, self.ik])
        if reads.get(self.fk) is not None and not self._queue(reads):
            return []
        return [self.canonicalize()]

    def query(self, q):
        return FaaOutcomeReader(self.store, self.p, name=self.name, binding=self.binding,
            read_blob=self.blobs.read, contracts=self.contracts).query(q)


def elected_faa_service(election, run_object, *, name, idle_poll_s=.5, **authority_options):
    """Compose A's Election with J's imported ElectedService, without subclassing."""
    require(election.service == 'faa-'+name and election.p.domain == 'services' and election.p.partition == '0',
            D.REFUSED_BINDING, 'FAA election must be svc/faa-<name>/0 in services/0')
    return ElectedService(election, run_object, lambda leader: FaaAuthority(election.store, election.p,
        election.binding, run_object, name=name, leader=leader, **authority_options),idle_poll_s=idle_poll_s)


@dataclass(frozen=True)
class FaaVersionIdentity:
    """Local exact selector over existing FAA record fields; not a wire schema.

    The schema owner still allocates version/round/cohort/proposal RPC fields.
    A requested historical version may be unavailable; it never selects latest.
    """
    name: str
    term: int
    version: int
    state_cid: bytes
    state_digest: bytes
    accepted_set_digest: bytes
    round: int | None = None
    cohort_digest: bytes | None = None
    proposal_cid: bytes | None = None
    proposal_digest: bytes | None = None

    def __post_init__(self):
        require(self.name in ('indexer', 'router')
                and type(self.term) is int and self.term > 0
                and type(self.version) is int and self.version >= 0
                and ids.is_cid(self.state_cid)
                and all(type(d) is bytes and len(d) == 32
                        for d in (self.state_digest, self.accepted_set_digest)),
                D.RECORD_REJECTED, 'invalid FAA exact selector')
        source = (self.round, self.cohort_digest, self.proposal_cid, self.proposal_digest)
        require(all(x is None for x in source) or
                (type(self.round) is int and self.round >= 0 and ids.is_cid(self.proposal_cid)
                 and all(type(d) is bytes and len(d) == 32 for d in
                         (self.cohort_digest, self.proposal_digest))),
                D.RECORD_REJECTED, 'partial FAA round/cohort/proposal identity')

    @classmethod
    def from_record(cls, record):
        return cls(**{k: record[k] for k in cls.__dataclass_fields__ if k in record})

    def check(self, name, record):
        require(name == self.name and record['name'] == self.name,
                D.REFUSED_BINDING, 'FAA requested name differs')
        require(record['term'] == self.term, D.REFUSED_TERM, 'FAA requested term unavailable')
        require(record['version'] == self.version, D.REFUSED_PREDECESSOR, 'FAA requested version unavailable')
        require(all(record[k] == getattr(self, k) for k in
                    ('state_cid', 'state_digest', 'accepted_set_digest')),
                D.REFUSED_DIGEST, 'FAA requested state/cohort differs')
        if self.round is not None:
            require(all(record.get(k) == getattr(self, k) for k in
                        ('round', 'cohort_digest', 'proposal_cid', 'proposal_digest')),
                    D.REFUSED_BINDING, 'FAA requested round/cohort/proposal differs')


@dataclass(frozen=True)
class FaaVersion:
    record: dict
    blob: bytes
    revision: int


@runtime_checkable
class FaaVersionReader(Protocol):
    """L5 seam: quorum closure, two signed read-backs and monotone reader floor.

    A trainer uses a trusted closure provider; a transport frame confers no
    authority. ``install`` calls the model only after exact term/version/digest
    agreement with a canonical FAA row. No trainer-side mount is owned by N.
    """
    binding: Mapping[str, str]
    def read(self, name: str, *, expected: FaaVersionIdentity | None = None, deadline=None) -> FaaVersion: ...
    def install(self, name: str, blob: bytes, *, term: int, version: int, install: Callable,
                expected: FaaVersionIdentity | None = None, deadline=None): ...


class CommittedFaaVersionReader:
    def __init__(self, store, run_id, *, binding, read_blob, contracts=None,
                 run_object=None, owner_policy=None, state_metadata=None, verify_state=None):
        self.store, self.p, self.binding = store, S.Partition(run_id, 'services'), S.binding_of(binding)
        require(self.binding['run_id'] == run_id and callable(read_blob), D.WRONG_RUN, 'FAA reader context unavailable')
        self.read_blob, self.contracts, self.floors = read_blob, _contracts(contracts), {}
        self.run_object, self.owner_policy = None, owner_policy
        if run_object is not None:
            from mesh.runtime.backbone.dyn_handlers.publication import owner_run_object
            self.run_object = owner_run_object(run_object, owner_policy)
            require(S.binding_of(self.run_object) == self.binding, D.WRONG_RUN, 'FAA reader plan differs')
            if contracts is None:
                self.contracts = FaaContracts.from_control(self.run_object['v'])
        self.state_metadata, self._verify_state = state_metadata, verify_state
        self._floor_lock = threading.RLock()
        self._install_lock = threading.Lock()

    def read(self, name, *, expected=None, deadline=None):
        _deadline(deadline)
        require(name in ('indexer', 'router'), D.RECORD_REJECTED, 'unknown FAA name')
        require(expected is None or type(expected) is FaaVersionIdentity,
                D.RECORD_REJECTED, 'FAA exact selector type differs')
        key = 'faa/'+name
        hint = T.read(self.store, self.p, [key])
        record = hint.decoded(key, self.contracts.record)
        require(record is not None and record['name'] == name and record['settlement'] == 'canonical',
                D.REFUSED_PREDECESSOR, 'FAA version is not committed canonical')
        if expected is not None:
            expected.check(name, record)
        version = record['version']
        receipt_key, outcome_key = f'receipt/faa/{name}/{version}', f'faa-outcome/{name}/{version}'
        proof = T.read(self.store, self.p, [receipt_key])
        require(proof.get(receipt_key) is not None, D.REFUSED_RECEIPT, 'FAA ReceiptSet missing')
        peers = RECEIPT_SET.decode(proof.get(receipt_key).value)['replica_ids']
        reads = T.read(self.store, self.p, [key, 'lineage', 'policy', receipt_key, outcome_key, 'root/faa/'+name,
                                          *[S.rest('relay-copy', peer) for peer in peers]])
        require(reads.get(key) == hint.get(key), D.REFUSED_PREDECESSOR, 'FAA advanced during closure read')
        require(reads.decoded('lineage', S.LINEAGE_BINDING) == dict(v=1, **self.binding), D.WRONG_RUN, 'FAA lineage differs')
        if self.run_object is not None:
            tx = T.Txn(self.p)
            T.effect_policy(tx, reads, self.run_object, self.owner_policy, self.read_blob)
        raw = _state_blob(self.run_object, record, self.read_blob, deadline)
        from mesh.runtime import indexer_faa, router_faa
        kernel = indexer_faa if name == 'indexer' else router_faa
        try:
            state = kernel.decode_state(raw)
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise DynError(D.RECORD_REJECTED, 'invalid full FAA state') from exc
        require(state['run_id'] == self.binding['run_id'] and state['generation'] == self.binding['lineage_id']
                and state['version'] == version, D.REFUSED_BINDING, 'FAA state context/version differs')
        _verify_receipts(reads, name=name, version=version, record=record, binding=self.binding,
                         read_blob=self.read_blob, raw=raw)
        outcome = reads.decoded(outcome_key, self.contracts.outcome)
        require(outcome is not None and outcome['name'] == name and outcome['version'] == version
                and all(outcome[k] == record[k] for k in
                        ('accepted_set_cid', 'accepted_set_digest', 'accepted_count', 'settlement',
                         *(() if self.run_object is None or self.run_object['v'] == 1 else
                           ('round', 'cohort_digest', 'proposal_cid', 'proposal_digest', 'source_cid', 'dependencies')))),
                D.REFUSED_PREDECESSOR, 'FAA canonical outcome differs')
        _entries(self.read_blob, record['accepted_set_cid'], record['accepted_set_digest'], record['accepted_count'])
        require(reads.get('root/faa/'+name) is not None, D.REFUSED_PREDECESSOR, 'FAA retention root missing')
        with self._floor_lock:
            _deadline(deadline)
            # A slower closure read cannot undo a newer concurrent reader's
            # floor between its linearizable read and the final return.
            floor_term, floor_version = self.floors.get(name, (0, 0))
            require(record['term'] >= floor_term, D.REFUSED_TERM, 'FAA term below concurrent reader floor')
            require(version >= floor_version, D.REFUSED_PREDECESSOR, 'FAA version below concurrent reader floor')
            self.floors[name] = (record['term'], version)
            return FaaVersion(record, raw, reads.revision)

    def verify_state(self, signed, *, deadline=None, source_revision=None):
        """Service/participant supplies certificate + accepted-source verification."""
        _deadline(deadline)
        require(callable(self._verify_state), D.RETRY_UNAVAILABLE, 'certified FAA state verifier unavailable')
        if source_revision is not None:
            require(self.run_object is not None and self.run_object.get('cpu_lifecycle',{}).get('v')==2
                and self.run_object.get('execution_profile') in ('cpu','sim'),D.REFUSED_POLICY,
                'historical candidate source is CPU/sim only')
        extra={} if source_revision is None else dict(source_revision=source_revision)
        verified = self._verify_state(signed, deadline=deadline,**extra)
        require(isinstance(verified, envelope.Verified), D.REFUSED_SIGNATURE, 'FAA state lacks certified signature')
        metadata = S.FAA_STATE_METADATA.validate(verified.body)
        require(S.binding_of(metadata) == self.binding, D.WRONG_RUN, 'FAA metadata lineage differs')
        _deadline(deadline)
        return verified

    def read_exact(self, request, *, deadline):
        require(deadline is not None, D.REFUSED_DEADLINE, 'FAA exact Get requires original deadline')
        _deadline(deadline)
        request = S.FAA_VERSION_GET.validate(request)
        require(S.binding_of(request) == self.binding, D.WRONG_RUN, 'FAA exact request lineage differs')
        require(self.run_object is not None and self.run_object['v'] == 2,
                D.REFUSED_POLICY, 'FAA exact Get requires accepted v2 policy')
        require(callable(self.state_metadata), D.RETRY_UNAVAILABLE, 'committed FAA metadata source unavailable')
        current = self.read(request['name'], deadline=deadline)
        require(current.record.get('v') == 2, D.REFUSED_POLICY, 'FAA identity-bearing record required')
        for key in ('name', 'term', 'version', 'round', 'cohort_digest', 'proposal_cid', 'proposal_digest'):
            require(current.record.get(key) == request[key], D.REFUSED_BINDING, 'FAA exact ' + key + ' differs')
        signed = self.state_metadata(current, deadline=deadline)
        metadata = self.verify_state(signed, deadline=deadline).body
        require(all(metadata.get(k) == current.record[k] for k in
                ('name', 'term', 'version', 'round', 'cohort_digest', 'proposal_cid', 'proposal_digest',
                 'state_cid', 'state_digest', 'accepted_set_cid', 'accepted_set_digest', 'source_cid', 'dependencies')),
                D.REFUSED_DIGEST, 'FAA signed metadata differs from committed source')
        if 'native_faa_paging' in self.run_object:
            from mesh.runtime.native_faa_pages import verify_logical
            verify_logical(metadata, current.blob, self.run_object)
        else:
            S.validate_faa_blob(metadata, current.blob, kind='state', bulk_cap=S.BULK_BYTES)
        _deadline(deadline)
        return current, signed

    def install(self, name, blob, *, term, version, install, expected=None, deadline=None, safe_point=None):
        require(type(term) is int and term >= 0 and type(version) is int and version >= 0,
                D.RECORD_REJECTED, 'FAA install term/version types differ')
        _deadline(deadline)
        # Serialize model mutations without holding the closure-reader lock:
        # a slow old callback cannot overwrite a completed newer install.
        acquired = (self._install_lock.acquire() if deadline is None else
                    self._install_lock.acquire(timeout=max(0., deadline - time.monotonic())))
        require(acquired, D.REFUSED_DEADLINE, 'FAA install wait exceeded original deadline')
        try:
            if self.run_object is not None and self.run_object['v'] == 2:
                require(type(expected) is FaaVersionIdentity and expected.round is not None
                        and callable(safe_point), D.REFUSED_POLICY,
                        'v2 FAA install requires exact accepted identity and model-safe boundary')
                selector = dict(v=1, **self.binding, kind='faa-version', **{k: getattr(expected, k) for k in
                    ('name', 'term', 'version', 'round', 'cohort_digest', 'proposal_cid', 'proposal_digest')})
                current, _ = self.read_exact(selector, deadline=deadline)
                expected.check(name, current.record)
            else:
                current = self.read(name, expected=expected, deadline=deadline)
            with self._floor_lock:
                _deadline(deadline)
                floor_term, floor_version = self.floors.get(name, (0, 0))
                require(term >= floor_term, D.REFUSED_TERM, 'FAA frame term below concurrent reader floor')
                require(version >= floor_version, D.REFUSED_PREDECESSOR, 'FAA frame version below concurrent reader floor')
                require(term == current.record['term'], D.REFUSED_TERM, 'FAA frame term differs from committed version')
                require(version == current.record['version'], D.REFUSED_PREDECESSOR, 'FAA frame version is not committed')
                require(isinstance(blob, bytes) and blob == current.blob, D.REFUSED_DIGEST, 'FAA frame bytes differ')
            if self.run_object is not None and self.run_object['v'] == 2:
                with safe_point():
                    _deadline(deadline)
                    return install(blob)
            return install(blob)
        finally:
            self._install_lock.release()


def faa_genesis_committed(store, run_id, name, *, read_blob=None, contracts=None) -> bool:
    """N-J-1 read-only AT-16 prerequisite; missing closure fails closed.

    Supply ``read_blob`` and A1 ``contracts`` explicitly, or expose the legacy
    ``faa_read_blob``/``faa_contracts`` store attributes. Version-0 proofs remain after the
    current pointer advances. No boolean or cached startup admission is trusted.
    """
    try:
        require(name in ('indexer', 'router'), D.RECORD_REJECTED, 'unknown FAA name')
        contracts = _contracts(getattr(store, 'faa_contracts', None) if contracts is None else contracts)
        read_blob = getattr(store, 'faa_read_blob', None) if read_blob is None else read_blob
        require(callable(read_blob), D.REFUSED_RECEIPT, 'FAA genesis read-back provider missing')
        p = S.Partition(run_id, 'services')
        receipt_key, outcome_key = f'receipt/faa/{name}/0', f'faa-outcome/{name}/0'
        hint = T.read(store, p, [receipt_key])
        require(hint.get(receipt_key) is not None, D.REFUSED_RECEIPT, 'FAA genesis receipt absent')
        rs = RECEIPT_SET.decode(hint.get(receipt_key).value)
        reads = T.read(store, p, ['lineage', 'policy', 'faa/'+name, receipt_key, outcome_key,
                                 *[S.rest('relay-copy', peer) for peer in rs['replica_ids']]])
        binding = S.binding_of(reads.decoded('lineage', S.LINEAGE_BINDING))
        current = reads.decoded('faa/'+name, contracts.record)
        outcome = reads.decoded(outcome_key, contracts.outcome)
        require(current is not None and current['settlement'] == 'canonical' and current['name'] == name
                and outcome is not None and outcome['version'] == 0 and outcome['name'] == name
                and outcome['settlement'] == 'canonical' and outcome['accepted_count'] == 0
                and outcome['excluded_count'] == 0, D.REFUSED_PREDECESSOR, 'FAA genesis outcome missing')
        body = envelope.open_envelope(rs['receipt_bytes'][0])['_body']
        state_cid = body['effect']['state_cid']
        policy = reads.get('policy')
        plan = None if policy is None else S.POLICY_COPIES.decode(policy.value)
        if plan is not None and 'native_faa_paging' in plan:
            require(S.binding_of(plan) == binding and S.binding_of(outcome) == binding, D.WRONG_RUN,
                    'FAA genesis outcome or paged policy belongs to another lineage')
            seed = dict(**binding, name=name, version=0, state_cid=state_cid, state_digest=rs['state_digest'],
                        dependencies=outcome['dependencies'])
            raw = _state_blob(plan, seed, read_blob, None)
        else:
            raw = _blob(read_blob, state_cid, rs['state_digest'])
        record = {'state_cid': state_cid, 'state_digest': ids.sha256(raw), 'accepted_set_digest': outcome['accepted_set_digest']}
        _verify_receipts(reads, name=name, version=0, record=record, binding=binding, read_blob=read_blob, raw=raw)
        require(_entries(read_blob, outcome['accepted_set_cid'], outcome['accepted_set_digest'], 0) == []
                and _entries(read_blob, outcome['excluded_set_cid'], outcome['excluded_set_digest'], 0) == [],
                D.REFUSED_DIGEST, 'FAA genesis is not empty')
        return True
    except (DynError, StoreError, StoreUnavailable, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return False
