"""F's A6 round authority and E0 mount; no legacy SQLite/lease-file authority.

T-26/T-27 use A's conjunction, receipts, replay budget and ambiguity handling.
Numerical payload validation and committed grant-work verification are required
injected consumers of the existing trunk algebra and G ledger respectively.
Admission is provisional: a home restart discards it and can only seal NOOP.
Only a committed T-28 inclusion proof settles the trainer's EF.

[DECISION] The otherwise unspecified trunk-head row is {v,term,frag,version,
model_digest,outcome_digest?}; round-ceiling is {v,term,version}. Freeze/round
RetentionRoots pin a replicated canonical record bundle. That bundle includes
signed evidence, full sets, allocation clock and fold health; the B3.8 quorum
values retain exactly their declared fields. Health is observable through T-28.
[DECISION] Partial aggregate bytes are hints. F revalidates every original signed
packet and retains those packets for the canonical folder. The untrusted partial
sum is never fed to the folder, avoiding identity or arithmetic forgery.
[DECISION] R1 supports normal two-copy result receipts. Degraded UPDATE refuses
until E supplies the compared T-38 proof/repair API; NOOP needs no result receipt.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import tempfile
import threading
import time

from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import Row, StoreError, StoreUnavailable
from mesh.identity.signing import KeyEntry, RPC_SCHEMA
from mesh.runtime.backbone.dyn_service import HandlerResult
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

_DEADLINE = ContextVar('trunk_deadline', default=None)
EMPTY = cbor.encode([])
EMPTY_CID = ids.cid(EMPTY)
COHORT_MAX = 16


def require(condition, status=D.RECORD_REJECTED, message=''):
    if not condition:
        raise DynError(status, message)


def uint(value, minimum=0):
    require(type(value) is int and minimum <= value < 1 << 64)
    return value


def exact(body, required, optional=()):
    require(isinstance(body, dict))
    require(not set(required)-body.keys(), D.MISSING_FIELD)
    require(not body.keys()-set(required)-set(optional), D.UNKNOWN_FIELD)


def ordered(entries, keys):
    try:
        cbor.check_iarray(entries, keys)
    except cbor.CanonicalError as exc:
        raise DynError(D.RECORD_REJECTED, str(exc)) from exc
    return entries


def validate_entry(schema, entry):
    """B3 embedded entries have no v; their enclosing record fixes version 1."""
    exact(entry, [f.name for f in schema.fields if f.name != 'v'])
    return schema.validate(dict(entry, v=1))


def checked_sum(values):
    result = sum(values)
    return uint(result)


CONTRIBUTOR = S.Schema('frozen-contributor', (
    S.F('v', S.UINT, required=False), S.F('participant_id', S.HEX64),
    S.F('incarnation', S.UINT), S.F('promised_tokens', S.UINT)))


def _freeze_valid(b):
    require(b['status'] in ('OPEN', 'TERMINAL') and b['weight_mode'] == b['quorum_rule'] == 'equal-node')
    require(0 < b['contributor_count'] == b['promised_weight'] <= COHORT_MAX)
    require((b['quorum_f_num'], b['quorum_f_den'], b['w_min']) == (1, 2, 1))
    require(cbor.from_f64be(b['norm_max']) > 0)
    if 'contributor_set_inline' in b:
        require(len(b['contributor_set_inline']) <= 16384
                and ids.cid(b['contributor_set_inline']) == b['contributor_set_cid']
                and ids.sha256(b['contributor_set_inline']) == b['contributor_set_digest'])


def _outcome_valid(b):
    require(b['status'] in ('UPDATE', 'NOOP') and b['reason'] in ('quorum', 'deadline', 'death')
            and b['terminal'] is True and b['durability'] in ('two-copy', 'single-copy'))
    require((b['status'] == 'UPDATE') == ('update_cid' in b))
    if b['status'] == 'NOOP':
        require(b['accepted_count'] == b['quorum_weight'] == b['actual_tokens'] == 0
                and b['accepted_set_cid'] == EMPTY_CID and b['accepted_set_digest'] == ids.sha256(EMPTY)
                and b['new_digest'] == b['base_digest'])


FREEZE = M.record('trunk-freeze', 'frag:uint version:uint base_version:uint base_digest:digest '
    'home_epoch:uint election_generation:uint deadline_unix_ms:unix_ms contributor_count:uint '
    'contributor_set_cid:cid contributor_set_digest:digest promised_weight:uint quorum_rule:tstr '
    'quorum_f_num:uint quorum_f_den:uint w_min:uint weight_mode:tstr policy_digest:digest '
    'source_population_digest:digest status:tstr norm_max:f64be contributor_set_inline?:bstr term:uint', validator=_freeze_valid)
OUTCOME = M.record('trunk-outcome', 'frag:uint version:uint freeze_digest:digest status:tstr reason:tstr '
    'accepted_set_cid:cid accepted_set_digest:digest accepted_count:uint excluded_set_cid:cid '
    'excluded_set_digest:digest excluded_count:uint quorum_weight:uint actual_tokens:uint '
    'base_digest:digest new_digest:digest update_cid?:cid durability:tstr terminal:bool term:uint', validator=_outcome_valid)
CONTRIBUTION = M.record('trunk-contribution', 'frag:uint version:uint base_version:uint grant_id:tstr '
    'participant_id:hex64 incarnation:uint sequence:uint actual_tokens:uint staleness:uint '
    'rng_context:bstr norm:f64be payload_cid:cid payload_digest:digest', context=True)
PARTIAL = M.record('trunk-partial', 'frag:uint version:uint base_version:uint relay_peer_id:peer_id '
    'payload_cid:cid contributors:[map] sum_digest:digest', context=True)
ACCEPTED = S.Schema('accepted-entry', (S.F('v', S.UINT, required=False),
    S.F('participant_id', S.HEX64), S.F('incarnation', S.UINT), S.F('sequence', S.UINT),
    S.F('contribution_digest', S.DIGEST), S.F('actual_tokens', S.UINT)))
HOME = M.record('trunk-home', 'frag:uint epoch:uint open_round?:uint replicas:[peer_id] '
    'failure_domains:[tstr] primary?:peer_id degraded:bool single_copy:bool loss_incident_id?:tstr')
HEAD = M.record('trunk-head', 'term:uint frag:uint version:uint model_digest:digest outcome_digest?:digest')
# [DECISION] Read-only B3.7 consumers until A exports the shared move schemas.
# F precedes Q in merge order and must not import Q's placement service (which
# itself consumes F). These closed shapes add no quorum fields or writer.
CURRENT_MOVE = M.record('current-move', 'term:uint kind:tstr object_id:tstr move_id:hex32')


def _move_valid(b):
    require(b['kind'] in ('mailbox', 'tile', 'trunk-home', 'blob')
            and b['stage'] in ('COPYING', 'CUT', 'READY', 'ACTIVATED', 'DONE', 'ABORTED')
            and b['attempt'] >= 1 and b['new_epoch'] == b['old_epoch']+1)
    cut = ('cut_vector', 'cut_vector_cid', 'cut_vector_digest')
    receipt = ('receipt_set_cid', 'receipt_set_digest', 'receipt_set_count')
    for fields, needed in ((cut, b['stage'] in ('CUT', 'READY', 'ACTIVATED', 'DONE')),
                           (receipt, b['stage'] in ('READY', 'ACTIVATED', 'DONE'))):
        require(not (needed or any(k in b for k in fields)) or all(k in b for k in fields), D.MISSING_FIELD)
    if 'cut_vector' in b:
        ordered(b['cut_vector'], ('stream_id',))
        for entry in b['cut_vector']:
            exact(entry, ('stream_id', 'seq'))
            require(isinstance(entry['stream_id'], str) and entry['stream_id'])
            uint(entry['seq'])
        raw = cbor.encode(b['cut_vector'])
        require(ids.cid(raw) == b['cut_vector_cid'] and ids.sha256(raw) == b['cut_vector_digest'],
                D.REFUSED_DIGEST)


SHARD_MOVE = M.record('shard-move', 'move_id:hex32 kind:tstr object_id:tstr attempt:uint stage:tstr '
    'old_epoch:uint new_epoch:uint source_set:[peer_id] target_set:[peer_id] '
    'cut_vector?:[map] cut_vector_cid?:cid cut_vector_digest?:digest snapshot_cid:cid '
    'delta_digest:digest cursor_digest:digest dedup_digest:digest catalog_digest:digest '
    'receipt_set_cid?:cid receipt_set_digest?:digest receipt_set_count?:uint deadline_unix_ms:unix_ms '
    'gate_generation:uint root_catalog_generation:uint single_copy:bool term:uint', validator=_move_valid)
# [DECISION] A has no population-index field table yet. The T-58 importer
# installs this CID/count/digest index; its entire value is C-09 compared by
# T-26. No relay-local roster or liveness cache can select the cohort.
POPULATION = M.record('trunk-population-index', 'term:uint contributors_cid:cid '
    'contributors_digest:digest contributor_count:uint')
RECEIPTS = M.record('result-receipts', 'object_kind:tstr object_id:tstr version:uint effect_input_digest:digest '
    'receipt_bytes:[bstr] replica_ids:[peer_id] failure_domains:[tstr] count:uint cid:cid '
    'state_digest:digest single_copy:bool term:uint degraded_decision_digest?:digest', context=True)
DURABILITY = M.record('result-durability', 'object_kind:tstr object_id:tstr version:uint replica:peer_id '
    'failure_domain:tstr fsync:bool bytes_cid:cid readback_digest:digest effect:map', context=True)


@dataclass
class RoundResult:
    transaction: T.Outcome
    body: dict = field(default_factory=dict)

    @property
    def status(self):
        return self.transaction.status

    @property
    def ok(self):
        return self.transaction.ok

    @property
    def detail(self):
        return self.transaction.detail


def _classified(method):
    def call(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except (DynError, T.Refuse) as exc:
            return RoundResult(T.Outcome(exc.status, detail=str(exc)))
        except (StoreUnavailable, StoreError, OSError) as exc:
            return RoundResult(T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc)))
    call.__name__ = method.__name__
    call.__doc__ = method.__doc__
    return call


def _write_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            name = f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)


class ReplicatedRoundBlobs:
    """Fsync/readback storage adapter for colocated embeddings and local tests.

    Each tuple is (directory, replica seed, deployed failure-domain id). Network
    deployments supply the same put/get API through E's authenticated transport;
    this adapter never infers hardware failure independence from directory names.
    Result receipt import into placement remains E's guarded effect, not put().
    """
    def __init__(self, replicas):
        require(len(replicas) == 2)
        self.replicas = [(Path(p), seed, domain) for p, seed, domain in replicas]
        require(len({ids.peer_id(envelope.pubkey_of_seed(s)) for _, s, _ in self.replicas}) == 2)
        require(len({d for _, _, d in self.replicas}) == 2)
        require(len({str(p.resolve()) for p, _, _ in self.replicas}) == 2)
        self.lock = threading.RLock()

    def put(self, data):
        data = bytes(data)
        cid = ids.cid(data)
        with self.lock:
            for root, _, _ in self.replicas:
                path = root/cid.hex()
                if path.exists():
                    require(path.read_bytes() == data, D.REFUSED_DIGEST)
                else:
                    _write_file(path, data)
                require(path.read_bytes() == data, D.REFUSED_DIGEST)
        return cid

    def get(self, cid):
        require(ids.is_cid(cid))
        for root, _, _ in self.replicas:
            path = root/cid.hex()
            if path.exists():
                data = path.read_bytes()
                require(ids.cid(data) == cid, D.REFUSED_DIGEST)
                return data
        raise DynError(D.RETRY_UNAVAILABLE, 'round blob unavailable')

    def result_receipts(self, binding, frag, version, data, new_digest, accepted_digest):
        cid = self.put(data)
        effect = dict(frag=frag, version=version, status='UPDATE', new_digest=new_digest,
                      accepted_set_digest=accepted_digest)
        receipts, replicas, domains = [], [], []
        for root, seed, domain in self.replicas:
            readback = (root/cid.hex()).read_bytes()
            require(readback == data, D.REFUSED_DIGEST)
            peer = ids.peer_id(envelope.pubkey_of_seed(seed))
            receipts.append(envelope.sign('durability-receipt', dict(binding,
                object_kind='result', object_id=str(frag), version=version, replica=peer,
                failure_domain=domain, fsync=True, bytes_cid=cid,
                readback_digest=ids.sha256(readback), effect=effect), seed))
            replicas.append(peer)
            domains.append(domain)
        return dict(binding, object_kind='result', object_id=str(frag), version=version,
            effect_input_digest=ids.sha256(cbor.encode([effect]*2)), receipt_bytes=receipts,
            replica_ids=replicas, failure_domains=domains, count=2,
            cid=ids.cid(cbor.encode(receipts)), state_digest=new_digest, single_copy=False, term=1)


def fold_health(before, after):
    """R-D5: count actual occupancy and coordinate churn for one canonical fold.

    Accept NumPy arrays or CPU tensors; telemetry never changes the algebra or
    enables the unqualified R-D4 codec. Empty models have zero occupancy/churn.
    """
    import numpy as np
    def cpu_array(value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu()
            if str(value.dtype) == 'torch.bfloat16':
                value = value.float()
        return np.asarray(value).reshape(-1)
    old, new = cpu_array(before), cpu_array(after)
    require(old.shape == new.shape and np.isfinite(old).all() and np.isfinite(new).all())
    return dict(total=int(old.size), occupied_before=int(np.count_nonzero(old)),
                occupied_after=int(np.count_nonzero(new)), changed=int(np.count_nonzero(old != new)),
                became_nonzero=int(np.count_nonzero((old == 0) & (new != 0))),
                became_zero=int(np.count_nonzero((old != 0) & (new == 0))))


def validate_health(h, noop=False):
    exact(h, ('total', 'occupied_before', 'occupied_after', 'changed', 'became_nonzero', 'became_zero'))
    for v in h.values():
        uint(v)
    n, old, new, changed, born, died = [h[k] for k in
        ('total', 'occupied_before', 'occupied_after', 'changed', 'became_nonzero', 'became_zero')]
    require(max(old, new, changed) <= n and born <= n-old and died <= old
            and born+died <= changed and new == old+born-died)
    require(not noop or (changed == born == died == 0 and old == new), D.REFUSED_DIGEST)


@dataclass(frozen=True)
class FullTrunkFreeze:
    freeze: bytes
    parent: bytes
    source_rows: tuple


@dataclass(frozen=True)
class FullTrunkCandidate:
    model: bytes
    update: bytes
    prepared: object
    proof: T.CandidateGuard
    verifier_digest: bytes
    source_rows: tuple


def checked_trunk_identity(prepared, *, certified=None):
    """Re-read raw components and ordered ranks before persisting the certified parent."""
    from mesh.runtime.fleet_formats.consumer import PreparedInstall
    from mesh.runtime.fleet_formats.identity import CompleteStateIdentity, complete_state_identity
    from mesh.runtime.promotion_adoption import BlockInstallState
    require(type(prepared) is PreparedInstall, D.REFUSED_RECEIPT, 'full prepared F state required')
    identity = complete_state_identity(prepared) if certified is None else certified
    require(type(identity) is CompleteStateIdentity, D.REFUSED_RECEIPT, 'certified F identity required')
    measured = BlockInstallState(prepared.geometry, prepared.block, prepared.components)
    require(measured.to_bytes() == prepared.raw and ids.sha256(prepared.raw) == identity.owner_state
            and measured.rank_digests() == tuple(prepared.rank_digests) == identity.ranks,
            D.REFUSED_DIGEST, 'certified F state/blob/positional ranks differ')
    return identity


class VersionedFreeze:
    """Internal view of schema-owned v2 bytes; v1 descriptor stays unchanged."""
    def __init__(self, run):
        self.run = run

    def decode(self, raw):
        if self.run['v'] == 1:
            return FREEZE.decode(raw)
        row = S.TRUNK_FREEZE_V2.decode(raw)
        S.trunk_freeze_quorum(row, accepted_identities=())
        cohort = cbor.encode([{k: r[k] for k in ('participant_id', 'incarnation', 'promised_tokens')}
                              for r in row['contributors']])
        return dict(row, status='OPEN' if row['term'] == 1 else 'TERMINAL',
            contributor_count=len(row['contributors']), contributor_set_inline=cohort,
            contributor_set_cid=ids.cid(cohort), contributor_set_digest=ids.sha256(cohort),
            promised_weight=sum(r['weight'] for r in row['contributors']),
            quorum_rule=row['weight_mode'], policy_digest=row['policy_cid'][len(ids.CID_PREFIX):],
            source_population_digest=row['source_population_cid'][len(ids.CID_PREFIX):], norm_max=self.run['norm_max'])

    def encode(self, row):
        return (FREEZE.encode(row) if self.run['v'] == 1 else
                S.TRUNK_FREEZE_V2.encode({f.name: row[f.name] for f in S.TRUNK_FREEZE_V2.fields}))


class TrunkRounds:
    """Partition-local F control consumer. All mutation inputs are signed.

    work_proof(body) verifies completed work in the G ledger (including archived
    proofs); payload_norm(bytes) validates the configured numerical format and
    returns its measured norm. Neither callback may use cached/live membership as
    a substitute for the frozen proof. Service open/seal require the elected
    home key; Contribute additionally verifies the original contributor signature.
    """
    def __init__(self, store, partition, binding, leader, run_object, *, blobs,
                 resolve_key, work_proof, payload_norm, allocation_clock, now_ms=None,
                 sign_outcome_proof=None, owner_policy=None, home=None, set_consumer=None, full_source=None):
        require(partition.domain == 'placement' and (partition.partition == '0' or home is not None))
        require(callable(resolve_key) and callable(work_proof) and callable(payload_norm))
        self.store, self.p, self.binding, self.leader = store, partition, dict(v=1, **S.binding_of(binding)), leader
        from .publication import owner_run_object
        self.ro = owner_run_object(run_object, owner_policy)
        self.owner_policy = owner_policy
        self.full_source, self.freeze_schema = full_source, VersionedFreeze(self.ro)
        self.home, self.set_consumer = home, set_consumer
        if home is not None:
            require(home.partition == partition and home.store is store, D.REFUSED_BINDING)
            require(S.RUN_OBJECTS.encode(home.router.ro) == S.RUN_OBJECTS.encode(self.ro), D.REFUSED_POLICY)
        require(S.binding_of(run_object) == S.binding_of(binding), D.WRONG_RUN)
        self.blobs, self.resolve_key = blobs, resolve_key
        require(self.blobs.put(EMPTY) == EMPTY_CID, D.REFUSED_DIGEST)
        self.work_proof, self.payload_norm, self.clock = work_proof, payload_norm, allocation_clock
        self.sign_outcome_proof = sign_outcome_proof
        self.now_ms = now_ms or (lambda: int(time.time()*1000))
        self.lock = threading.RLock()
        self._packets = {}  # (frag, version) -> {(pid, inc): original signed envelope}
        self._partials = {}  # disjoint relay validation evidence, at most cohort size
        self._fold_plans = {}
        self.last_op_count = 0

    @contextmanager
    def deadline(self, deadline):
        token = _DEADLINE.set(deadline)
        try:
            yield
        finally:
            _DEADLINE.reset(token)

    def _check_deadline(self):
        require(_DEADLINE.get() is None or time.monotonic() < _DEADLINE.get(), D.REFUSED_DEADLINE)

    def _context(self, body):
        require(S.binding_of(body) == S.binding_of(self.binding), D.WRONG_RUN)

    def _service_request(self, method, body, signed):
        v = envelope.verify('rpc-auth', signed, self.resolve_key)
        envelope.require_fields(v.body, RPC_SCHEMA)
        self._context(v.body)
        require(v.body['v'] == 1 and v.body['protocol_version'] == 1, D.UNSUPPORTED_VERSION)
        uint(v.body['incarnation'], 1), uint(v.body['sequence'], 1)
        require(v.body['method'] == method and v.body['payload_digest'] == ids.sha256(cbor.encode(body)),
                D.REFUSED_BINDING)
        require(v.body['participant_id'] == ids.participant_id(v.signer_pubkey), D.REFUSED_BINDING)
        require(v.body['package_digest'] in {p['digest'] for p in self.ro['packages']}, D.REFUSED_PACKAGE)
        return v

    def _keys(self, frag, version):
        return S.rest('home', frag), S.rest('freeze', frag, version), S.rest('round', frag, version), S.rest('trunk-head', frag)

    def _base(self, r, frag, signer_pubkey, *, placement_leader=None):
        self._check_deadline()
        require(r.get('lineage') is not None and r.get('lineage').value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        policy = r.decoded('policy', S.POLICY_COPIES)
        require(policy is not None and policy['v'] == self.ro['v']
            and policy['run_object_digest'] == ids.sha256(S.RUN_OBJECTS.encode(self.ro)), D.REFUSED_POLICY)
        if self.owner_policy is not None:
            self.owner_policy.check(self.ro, r.get('policy'), self.blobs.get)
        if 'aggregation_policy' in self.ro:
            from mesh.runtime.fleet_owner import OwnerSetConsumer
            require(type(self.set_consumer) is OwnerSetConsumer and
                    S.RUN_OBJECTS.encode(self.set_consumer.ro) == S.RUN_OBJECTS.encode(self.ro),
                    D.REFUSED_POLICY, 'v2 F requires the authenticated set consumer')
        if self.ro['v'] == 2:
            require(self.full_source is not None and all(callable(getattr(self.full_source, n, None))
                    for n in ('read_keys', 'freeze', 'candidate')), D.RETRY_UNAVAILABLE,
                    'qualified full F parent/freeze/numerical source unavailable')
        g = self.leader if placement_leader is None else placement_leader
        live = r.get(g.suffix)
        require(live is not None and (live.value, live.mod_revision, live.lease) ==
                (g.value, g.leader_revision, g.lease_id), D.RETRY_NOT_LEADER)
        # Mutable authority is evaluated only in the builder: A's op/q receipt
        # must resolve an identical retry before a successor election can refuse it.
        if placement_leader is None:
            require(S.LEADER_RECORD.decode(g.value)['principal_peer_id'] == ids.peer_id(signer_pubkey), D.REFUSED_ROLE)
        service = f'home-{frag}' if placement_leader is None else 'placement'
        tx = (self.home.transaction(r, g, service=service) if self.home is not None else
              T.Txn(self.p).lineage(self.binding).leader(g, service=service).policy(
                  r.get('policy'), supported_versions=(self.ro['v'],)))
        return tx

    def _full_sources(self, tx, reads, rows):
        require(type(rows) is tuple and bool(rows)
                and all(type(r) is tuple and len(r) == 2 for r in rows)
                and len({k for k, _ in rows}) == len(rows),
                D.REFUSED_RECEIPT, 'full F source snapshots required')
        for key, row in rows:
            require(type(key) is str and self.p.key(key) in reads.rows and reads.get(key) == row
                    and (row is None or type(row) is Row and row.key == self.p.key(key)),
                    D.REFUSED_PREDECESSOR, 'full F source changed')
            tx.row(key, row)

    def _full_candidate(self, tx, reads, full, body, frozen):
        from mesh.runtime.fleet_formats.consumer import PreparedInstall
        require(type(full) is FullTrunkCandidate and type(full.prepared) is PreparedInstall
                and type(full.proof) is T.CandidateGuard, D.REFUSED_RECEIPT, 'qualified full F candidate missing')
        full.proof.read_keys()
        require(type(full.proof.inputs.prepared) is PreparedInstall, D.REFUSED_RECEIPT)
        identity = checked_trunk_identity(full.prepared)
        require(full.prepared.raw == full.proof.inputs.prepared.raw
                and type(full.model) is bytes and type(full.update) is bytes
                and ids.sha256(full.model) == body['new_digest']
                and self._blob(body['update_cid']) == full.update
                and full.proof.inputs.evidence_bytes == cbor.encode(sorted(
                    ids.cid(self._packets[body['frag'], body['version']][e['participant_id'], e['incarnation']])
                    for e in body['accepted'])), D.REFUSED_DIGEST, 'actual full F state/model/accepted set differs')
        self._full_sources(tx, reads, full.source_rows)
        parent_key = S.rest('trunk-parent', body['frag'])
        require(reads.get(parent_key) is not None and ids.cid(reads.get(parent_key).value) == frozen['parent_cid'],
                D.REFUSED_PREDECESSOR, 'original full F parent changed')
        # The qualified source must pin its exact state/model/update relationship,
        # in addition to the proof's full state/ranks and execution certification.
        key = S.rest('trunk-candidate', body['frag'], body['version'])
        expected = cbor.encode(dict(state=full.prepared.raw, model=full.model, update=full.update))
        require(key in full.proof.source_keys and
                any(k == key and row is not None and row.value == expected
                    and (k, row) in full.proof.source_rows for k, row in full.source_rows),
                D.REFUSED_RECEIPT, 'qualified F output binding not imported')
        T.candidate_effect(tx, reads, run_object=self.ro,
            candidate=dict(state_digest=identity.owner_state, rank_digests=list(identity.ranks),
                           verifier_digest=full.verifier_digest), kind='fold', object_id=str(body['frag']),
            term=S.TRUNK_PARENT_V2.decode(reads.get(parent_key).value)['term'] + 1, sequence=body['version'], parent_key=parent_key, proof=full.proof)
        return identity

    def _replay(self, tx, r, frag, *, reserved=False, reserve=0):
        scope = T.q_key('trunk', frag)
        tx.charge_replay(scope, r.get(S.rest('replay', 'index', scope)),
                         live_window=self.ro['replay_window_keys'], source_lineage=self.binding['lineage_id'],
                         reserved=reserved, reserve=reserve)

    def _commit(self, frag, version, operation, body, keys, build, validate=None, prepare=None, *, leader=None):
        if self.ro['v'] == 2:
            require(self.full_source is not None, D.RETRY_UNAVAILABLE, 'full F sources unavailable')
            keys = [*keys, S.rest('trunk-parent', frag), *self.full_source.read_keys(frag, version)]
        q = T.q_key('trunk', frag, version, operation)
        payload = dict(binding=S.binding_of(self.binding), request=body)
        phash = T.payload_hash(payload)
        def checked(r):
            self._check_deadline()
            tx = build(r)
            tx.receipt(q, phash, 'OK', self.binding)
            T.apply_enablement(tx, r)
            self.last_op_count = tx.op_count
            if validate is not None:
                validate(tx)
            tx.check_budget()
            self._check_deadline()
            if prepare is not None:
                prepare()
                self._check_deadline()
            return tx
        return T.commit(self.store, self.p, q=q, phash=phash,
            read_suffixes=['lineage', 'policy', (self.leader if leader is None else leader).suffix,
                           *(['genesis', 'route'] if self.home is not None else []),
                           S.rest('replay', 'index', T.q_key('trunk', frag)), *keys],
            build=checked, retry_min_ms=self.ro['limits']['cas_retry_min_ms'],
            retry_max_ms=self.ro['limits']['cas_retry_max_ms'])

    def _blob(self, cid, digest=None):
        raw = self.blobs.get(cid)
        require(ids.cid(raw) == cid and (digest is None or ids.sha256(raw) == digest), D.REFUSED_DIGEST)
        return raw

    def _cohort(self, freeze):
        raw = self._blob(freeze['contributor_set_cid'], freeze['contributor_set_digest'])
        cohort = cbor.decode(raw)
        self._validate_cohort(cohort)
        require(len(cohort) == freeze['contributor_count'] and
                (self.ro['v'] == 2 or len(cohort) == freeze['promised_weight']), D.REFUSED_DIGEST)
        return cohort

    def _validate_cohort(self, cohort):
        require(isinstance(cohort, list) and 0 < len(cohort) <= COHORT_MAX, D.REFUSED_LIMIT)
        ordered(cohort, ('participant_id', 'incarnation'))
        seen = set()
        for item in cohort:
            validate_entry(CONTRIBUTOR, item)
            uint(item['incarnation'], 1)
            uint(item['promised_tokens'], 1)
            require(item['participant_id'] not in seen, D.REFUSED_DUPLICATE)
            seen.add(item['participant_id'])

    def _home(self, r, frag, epoch, *, check_primary=True):
        home = r.decoded(S.rest('home', frag), HOME)
        require(home is not None and home['frag'] == frag and home['epoch'] == epoch, D.REFUSED_EPOCH)
        require(len(home['replicas']) in (1, 2, 3) and len(home['failure_domains']) == len(home['replicas'])
                and home.get('primary') in home['replicas'], D.REFUSED_STATE)
        if check_primary:
            require(home['primary'] == S.LEADER_RECORD.decode(self.leader.value)['principal_peer_id'], D.RETRY_NOT_LEADER)
        return home

    def _move_index(self, frag):
        key = S.rest('current-move', 'trunk-home', frag)
        row = self.store.get(self.p.key(key))[0]
        index = None if row is None else CURRENT_MOVE.decode(row.value)
        return key, None if index is None else S.rest('move', index['move_id'])

    def _pin_move(self, tx, r, frag, move_key):
        """B3.7.4: discovery supplies names only; authority is this read/CAS."""
        index_key = S.rest('current-move', 'trunk-home', frag)
        index = r.decoded(index_key, CURRENT_MOVE)
        if index is None:
            tx.absent(index_key)
            return None
        require(index['kind'] == 'trunk-home' and index['object_id'] == str(frag), D.REFUSED_BINDING)
        require(move_key == S.rest('move', index['move_id']) and self.p.key(move_key) in r.rows,
                D.RETRY_UNAVAILABLE, 'current move changed during key discovery; retry the complete request')
        move = r.decoded(move_key, SHARD_MOVE)
        require(move is not None, D.REFUSED_STATE)
        require((move['move_id'], move['kind'], move['object_id']) ==
                (index['move_id'], 'trunk-home', str(frag)), D.REFUSED_BINDING)
        cbor.check_set(move['source_set']), cbor.check_set(move['target_set'])
        # R compares the full bytes AND revision, including stage/gate_generation.
        tx.row(index_key, r.get(index_key)).row(move_key, r.get(move_key))
        return move

    def _eligible(self, r, pid, inc):
        ak, pk, fk = S.rest('auth', pid, inc), S.rest('pterm', pid), S.rest('fence', pid, inc)
        # Absence is authoritative only if this key was actually read at r.
        require(all(self.p.key(k) in r.rows for k in (ak, pk, fk)), D.RETRY_UNAVAILABLE,
                'population changed during key discovery; retry the complete snapshot')
        auth, pt = r.decoded(ak, M.AUTH_KEY), r.decoded(pk, M.PARTICIPANT_TERM)
        return (auth is not None and pt is not None and r.get(fk) is None
                and (pt['participant_id'], pt['incarnation'], pt['status']) == (pid, inc, 'live')
                and (auth['participant_id'], auth['incarnation'], auth['participant_term']) == (pid, inc, pt['participant_term'])
                and r.get(ak).lease == int(auth['lease_id']) and r.get(ak).lease > 0
                and pt['role'] == 'trainer' and pt['effect_scope'] == 'participant')

    def _auth(self, tx, r, pid, inc):
        ak, pk, fk = S.rest('auth', pid, inc), S.rest('pterm', pid), S.rest('fence', pid, inc)
        if not self._eligible(r, pid, inc):
            auth, pt = r.decoded(ak, M.AUTH_KEY), r.decoded(pk, M.PARTICIPANT_TERM)
            if (
                auth is None
                and pt is not None
                and r.get(fk) is None
                and (pt['participant_id'], pt['incarnation'], pt['status']) == (pid, inc, 'live')
            ):
                from mesh.control.projection import is_live_unfenced_member_session
                from mesh.wire.status import RefusalReason
                if is_live_unfenced_member_session(self.store, self.p.run_id, pid, inc, clock=getattr(self, 'now_ms', None)):
                    raise DynError(
                        D.REFUSED_AUTH,
                        'projected auth lease absent (unfenced)',
                        refusal_reason=RefusalReason.AUTH_LEASE_ABSENT_UNFENCED,
                    )
            require(False, D.REFUSED_AUTH)
        tx.row(ak, r.get(ak)).lease(ak, r.get(ak).lease).row(pk, r.get(pk)).absent(fk)

    def _population(self, row):
        require(row is not None, D.REFUSED_PREDECESSOR)
        index = POPULATION.decode(row.value)
        raw = self._blob(index['contributors_cid'], index['contributors_digest'])
        population = cbor.decode(raw)
        require(isinstance(population, list) and len(population) == index['contributor_count']
                and len(population) > 0, D.REFUSED_DIGEST)
        ordered(population, ('participant_id', 'incarnation'))
        require(len({e['participant_id'] for e in population}) == len(population), D.REFUSED_DUPLICATE)
        for e in population:
            validate_entry(CONTRIBUTOR, e)
        return population, raw

    def _root(self, tx, suffix, raw, kind, decision):
        cid = self.blobs.put(raw)
        tx.absent(suffix).put(suffix, S.RETENTION_ROOT.encode(dict(v=1, term=1,
            object=suffix.removeprefix('root/'), root_kind=kind, cid=cid,
            source_decision=decision, pin_generation=1)))

    @_classified
    def open(self, body, signed_rpc_auth):
        """T-26: the entire cohort's A guards are in this one transaction."""
        exact(body, ('frag', 'version', 'base_version', 'home_epoch', 'deadline_unix_ms', 'contributors'))
        signed = self._service_request('TrunkOpen', body, signed_rpc_auth)
        for k in ('frag', 'version', 'base_version', 'home_epoch', 'deadline_unix_ms'):
            uint(body[k], 1 if k in ('version', 'home_epoch') else 0)
        self._validate_cohort(body['contributors'])
        frag, version, epoch = body['frag'], body['version'], body['home_epoch']
        relay_b, fk, rk, headk = self._keys(frag, version)
        ceiling = S.rest('round-ceiling', frag)
        index_key, move_key = self._move_index(frag)
        deaths = [S.rest(k, frag, epoch) for k in ('death-proof', 'double-loss-proof')]
        root = S.rest('root', 'freeze', frag, version)
        # Discover only the key names here. Eligibility is derived exclusively
        # from T.commit's batch, including the population index, at revision r.
        # New pids racing discovery cause a retry, never a false absent auth.
        discovered, _ = self._population(self.store.get(self.p.key('population-copy/index'))[0])
        authkeys = [S.rest(k, e['participant_id'], *([e['incarnation']] if k != 'pterm' else []))
                    for e in discovered for k in ('auth', 'pterm', 'fence')]
        eligible = []  # build/validate closure, never private state on A's Txn
        selection, prepared = {}, []
        cohort_raw = cbor.encode(body['contributors'])
        cohort_cid = ids.cid(cohort_raw)
        def build(r):
            selection.clear()
            prepared.clear()
            tx = self._base(r, frag, signed.signer_pubkey)
            policy = S.POLICY_COPIES.decode(r.get('policy').value)
            require(policy['run_status'] == 'TRAINING', D.REFUSED_FROZEN)
            home = self._home(r, frag, epoch)
            require('open_round' not in home, D.REFUSED_STATE)
            for key in deaths:
                require(r.get(key) is None, D.REFUSED_EPOCH)
                tx.absent(key)
            move = self._pin_move(tx, r, frag, move_key)
            if move is not None:
                require(move['stage'] in ('DONE', 'ABORTED'), D.REFUSED_STATE)
                # [DECISION] Terminal move epochs are a floor: Q's death arm
                # can advance the home without replacing the terminal move/index.
                epoch_floor = move['new_epoch'] if move['stage'] == 'DONE' else move['old_epoch']
                require(home['epoch'] >= epoch_floor, D.REFUSED_EPOCH)
            head = r.decoded(headk, HEAD)
            require(head is not None and head['frag'] == frag and head['version'] == body['base_version']
                    and version == head['version']+1, D.REFUSED_PREDECESSOR)
            old = cbor.decode(r.get(ceiling).value) if r.get(ceiling) else None
            require(old is None or version > old['version'], D.REFUSED_PREDECESSOR)
            # [DECISION] N-16's 120 s ceiling applies until A/B seals a
            # per-fragment trunk_round_deadline_ms RunObject field.
            require(0 < body['deadline_unix_ms'] - self.now_ms() <= 120_000, D.REFUSED_DEADLINE)
            population = r.get('population-copy/index')
            population_set, pop_raw = self._population(population)
            eligible[:] = [e for e in population_set if self._eligible(r, e['participant_id'], e['incarnation'])]
            require(eligible and all(e in eligible for e in body['contributors']), D.REFUSED_BINDING)
            for e in body['contributors']:
                self._auth(tx, r, e['participant_id'], e['incarnation'])
            freeze = dict(v=1, frag=frag, version=version, base_version=head['version'],
                base_digest=head['model_digest'], home_epoch=epoch,
                election_generation=S.LEADER_RECORD.decode(self.leader.value)['election_generation'],
                deadline_unix_ms=body['deadline_unix_ms'], contributor_count=len(body['contributors']),
                contributor_set_cid=cohort_cid, contributor_set_digest=ids.sha256(cohort_raw),
                promised_weight=len(body['contributors']), quorum_rule='equal-node',
                quorum_f_num=self.ro['quorum_f_num'], quorum_f_den=self.ro['quorum_f_den'],
                w_min=self.ro['w_min'], weight_mode='equal-node', policy_digest=ids.sha256(r.get('policy').value),
                source_population_digest=ids.sha256(population.value), status='OPEN', norm_max=self.ro['norm_max'], term=1)
            if self.ro['v'] == 2:
                full = self.full_source.freeze(r, body)
                require(type(full) is FullTrunkFreeze, D.REFUSED_RECEIPT, 'full F freeze source required')
                frozen, parent = S.TRUNK_FREEZE_V2.decode(full.freeze), S.TRUNK_PARENT_V2.decode(full.parent)
                require(S.binding_of(frozen) == S.binding_of(parent) == S.binding_of(self.binding)
                    and (parent['frag'], parent['version'], parent['term'], parent['model_digest']) ==
                        (frag, head['version'], head['term'], head['model_digest'])
                    and frozen['parent_cid'] == ids.cid(full.parent)
                    and frozen['policy_cid'] == parent['policy_cid'] == ids.cid(r.get('policy').value)
                    and frozen['source_population_cid'] == ids.cid(population.value)
                    and frozen['weight_mode'] == self.ro['weight_mode'] and frozen['term'] == 1
                    and all(frozen[k] == freeze[k] for k in ('frag', 'version', 'base_version', 'base_digest',
                        'home_epoch', 'election_generation', 'deadline_unix_ms', 'quorum_f_num', 'quorum_f_den', 'w_min'))
                    and [{k: x[k] for k in ('participant_id', 'incarnation', 'promised_tokens')}
                         for x in frozen['contributors']] == body['contributors'], D.REFUSED_BINDING,
                    'full F freeze/parent differs from original cohort/home/policy')
                S.trunk_freeze_quorum(frozen, accepted_identities=())
                self._full_sources(tx, r, full.source_rows)
                parent_key = S.rest('trunk-parent', frag)
                require(r.get(parent_key) is not None and r.get(parent_key).value == full.parent,
                        D.REFUSED_PREDECESSOR, 'full F parent source changed')
                tx.row(parent_key, r.get(parent_key))
                for kind in ('state', 'model', 'outcome'):
                    self._blob(parent[kind + '_cid'], parent[kind + '_digest'])
                freeze = self.freeze_schema.decode(full.freeze)
            raw = self.freeze_schema.encode(freeze)
            for key in (relay_b, headk, ceiling, 'population-copy/index'):
                tx.row(key, r.get(key))
            tx.absent(fk).absent(rk).put(fk, raw).put(relay_b, HOME.encode(dict(home, open_round=version)))
            tx.put(ceiling, cbor.encode(dict(v=1, term=1 if old is None else old['term']+1, version=version)))
            root_raw = cbor.encode(dict(freeze=raw, contributors=cohort_raw,
                population=population.value, population_set=pop_raw))
            tx.absent(root).put(root, S.RETENTION_ROOT.encode(dict(v=1, term=1,
                object=root.removeprefix('root/'), root_kind='freeze', cid=ids.cid(root_raw),
                source_decision=ids.sha256(raw), pin_generation=1)))
            prepared.extend((cohort_raw, root_raw))
            self._replay(tx, r, frag, reserve=1)
            return tx
        def validate(tx):
            # R(auth), lease(auth), R(pterm), Z(fence): six operations/member.
            n = len(body['contributors'])
            capacity = min(COHORT_MAX, (tx.max_ops-(tx.op_count-6*n))//6)
            require(capacity > 0, D.REFUSED_LIMIT)
            count = min(capacity, len(eligible))
            start = ((version-1)*count) % len(eligible)
            selected = [eligible[(start+i) % len(eligible)] for i in range(count)]
            selected = cbor.sorted_iarray(selected, ('participant_id', 'incarnation'))
            # Advisory only: the retry still re-reads and compares all authority.
            selection.update(selected=selected, capacity=capacity)
            require(body['contributors'] == selected, D.REFUSED_BINDING,
                    'cohort must contain all fitting eligible members or their bounded fair rotation')
        def prepare():
            # Stage only after every local validation/budget/deadline check.
            # Late-deadline/CAS/unknown-commit orphans still need TTL reclaim;
            # never delete a shared CID merely because this caller saw failure.
            for raw in prepared:
                self.blobs.put(raw)
        out = self._commit(frag, version, 'open', body,
            [relay_b, fk, rk, headk, ceiling, index_key, *([move_key] if move_key else []),
             *deaths, 'population-copy/index', root, *authkeys],
            build, validate, prepare)
        return RoundResult(out, dict(selection, revision=out.revision)
                           if out.status == D.REFUSED_BINDING and selection else {})

    def _snapshot(self, frag, version):
        relay_b, fk, rk, headk = self._keys(frag, version)
        root = S.rest('root', 'round', frag, version)
        r = T.read(self.store, self.p, ['lineage', relay_b, fk, rk, headk, root])
        require(r.get('lineage') is not None and r.get('lineage').value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        return r

    def freeze(self, frag, version):
        uint(frag), uint(version, 1)
        r = self._snapshot(frag, version)
        freeze = r.decoded(S.rest('freeze', frag, version), self.freeze_schema)
        require(freeze is not None, D.REFUSED_STATE)
        return freeze

    def _verify_packet(self, raw, freeze):
        v = envelope.verify('trunk-contribution', raw, self.resolve_key)
        b = CONTRIBUTION.validate(v.body)
        self._context(b)
        require(ids.participant_id(v.signer_pubkey) == b['participant_id'], D.REFUSED_BINDING)
        require((b['frag'], b['version']) == (freeze['frag'], freeze['version']), D.REFUSED_BINDING)
        if 'async_policy' in self.ro:
            from mesh.runtime.async_contrib import sealed_staleness_weight
            sealed_staleness_weight(b['staleness'], b['base_version'], freeze['base_version'], self.ro['async_policy'])
        else:
            require(b['base_version'] == freeze['base_version'] and b['staleness'] == 0, D.REFUSED_BINDING)
        members = {(e['participant_id'], e['incarnation']): e for e in self._cohort(freeze)}
        member = members.get((b['participant_id'], b['incarnation']))
        require(member is not None, D.REFUSED_AUTH)
        uint(b['sequence'], 1)
        require(1 <= b['actual_tokens'] <= member['promised_tokens'], D.REFUSED_LIMIT)
        require(len(b['rng_context']) <= 128 and ids.is_hex32(b['grant_id']), D.RECORD_REJECTED)
        norm = cbor.from_f64be(b['norm'])
        require(0 <= norm <= cbor.from_f64be(freeze['norm_max']), D.REFUSED_LIMIT)
        payload = self._blob(b['payload_cid'], b['payload_digest'])
        measured = self.payload_norm(payload)
        require(math.isfinite(measured) and measured >= 0 and measured == norm, D.REFUSED_DIGEST)
        require(self.work_proof(b), D.REFUSED_RECEIPT, 'committed grant/work proof missing')
        entry = dict(participant_id=b['participant_id'], incarnation=b['incarnation'], sequence=b['sequence'],
                     contribution_digest=ids.sha256(raw), actual_tokens=b['actual_tokens'])
        return entry, b

    @_classified
    def contribute(self, signed_contribution):
        """Provisional admission only; never returns a canonical EF-clear ACK."""
        self._check_deadline()
        hint = envelope.open_envelope(signed_contribution)['_body']
        uint(hint.get('frag')), uint(hint.get('version'), 1)
        frag, version = hint['frag'], hint['version']
        with self.lock:
            freeze = self.freeze(frag, version)
            require(freeze['status'] == 'OPEN', D.REFUSED_STATE)
            require(self.now_ms() < freeze['deadline_unix_ms'], D.REFUSED_DEADLINE)
            entry, _ = self._verify_packet(signed_contribution, freeze)
            slots = self._packets.setdefault((frag, version), {})
            key = entry['participant_id'], entry['incarnation']
            if key in slots:
                require(slots[key] == signed_contribution, D.PAYLOAD_FORK)
                return RoundResult(T.Outcome(D.IDEMPOTENT_REPLAY), dict(provisional=True))
            self._check_deadline()
            for old in list(self._packets):
                if old[0] == frag and old[1] < version:
                    del self._packets[old]
                    self._partials.pop(old, None)
            slots[key] = signed_contribution
        return RoundResult(T.Outcome(D.OK), dict(provisional=True))

    def admitted(self, frag, version):
        with self.lock:
            entries = []
            for raw in self._packets.get((frag, version), {}).values():
                b = envelope.open_envelope(raw)['_body']
                entries.append(dict(participant_id=b['participant_id'], incarnation=b['incarnation'], sequence=b['sequence'],
                    contribution_digest=ids.sha256(raw), actual_tokens=b['actual_tokens']))
            return cbor.sorted_iarray(entries, ('participant_id', 'incarnation'))

    def fold_inputs(self, frag, version):
        """Canonical per-contributor inputs for TrunkSyncer/merge_class adapters.

        Every returned packet passed signature, frozen membership, norm and G
        work checks before admission. No relay-supplied partial sum is returned.
        The caller uses actual_tokens as its merge weight and returns the exact
        entries used in the canonical result to seal().
        """
        with self.lock:
            freeze = self.freeze(frag, version)
            require(freeze['status'] == 'OPEN', D.REFUSED_STATE)
            slots = self._packets.get((frag, version), {})
            if self.set_consumer is not None:
                packets = tuple(slots[k] for k in sorted(slots))
                relay_b, fk, rk, headk = self._keys(frag, version)
                keys = ['lineage', 'policy', 'genesis', 'route', self.leader.suffix, relay_b, fk, rk, headk,
                        *self.set_consumer.read_keys(packets, str(frag))]
                r = T.read(self.store, self.p, keys)
                require(r.get(fk) is not None and r.get(fk).value == self.freeze_schema.encode(freeze), D.REFUSED_PREDECESSOR)
                tx = self._base(r, frag, S.LEADER_RECORD.decode(self.leader.value)['principal_peer_id'][-32:])
                for raw in packets:
                    self._verify_packet(raw, freeze)
                plan = self.set_consumer.plan(packets, tx=tx, reads=r, object_id=str(frag),
                    round_id=version, now_ms=self.now_ms())
                self._fold_plans[frag, version] = plan.identity
                return [dict(accepted=dict(participant_id=x.contribution.participant_id,
                    incarnation=x.contribution.incarnation, sequence=x.contribution.sequence,
                    contribution_digest=ids.sha256(x.raw), actual_tokens=x.contribution.actual_tokens),
                    contribution=CONTRIBUTION.decode(envelope.open_envelope(x.raw)['body']),
                    signed_contribution=x.raw, payload=x.contribution.payload, clipped=x.clipped,
                    weight=x.weight, plan_identity=plan.identity) for x in plan.result.accepted]
            result = []
            for entry in self.admitted(frag, version):
                raw = slots[(entry['participant_id'], entry['incarnation'])]
                b = CONTRIBUTION.validate(envelope.verify('trunk-contribution', raw, self.resolve_key).body)
                result.append(dict(accepted=entry, contribution=b, signed_contribution=raw,
                    payload=self._blob(b['payload_cid'], b['payload_digest'])))
            return result

    def make_partial(self, signed_contributions, relay_seed, *, aggregate_payload):
        """Bind the existing numerical folder's partial to original signed packets.

        aggregate_payload is produced by the configured existing algebra. It is
        hashed here; the receiver retains originals for independent reconstruction.
        """
        require(0 < len(signed_contributions) <= COHORT_MAX, D.REFUSED_LIMIT)
        bodies = [envelope.open_envelope(raw)['_body'] for raw in signed_contributions]
        first = bodies[0]
        freeze = self.freeze(first['frag'], first['version'])
        contributors = []
        for raw in signed_contributions:
            e, b = self._verify_packet(raw, freeze)
            contributors.append(dict(participant_id=e['participant_id'], incarnation=e['incarnation'],
                sequence=e['sequence'], tokens=e['actual_tokens'], norm=b['norm'],
                contrib_digest=e['contribution_digest'], payload_cid=b['payload_cid']))
        contributors = cbor.sorted_iarray(contributors, ('participant_id', 'incarnation', 'sequence'))
        require(isinstance(aggregate_payload, bytes))
        return envelope.sign('trunk-partial', dict(self.binding, frag=first['frag'], version=first['version'],
            base_version=first['base_version'], relay_peer_id=ids.peer_id(envelope.pubkey_of_seed(relay_seed)),
            payload_cid=self.blobs.put(aggregate_payload), contributors=contributors,
            sum_digest=ids.sha256(aggregate_payload)), relay_seed)

    @_classified
    def admit_partial(self, signed_partial, signed_contributions):
        self._check_deadline()
        require(isinstance(signed_partial, bytes) and isinstance(signed_contributions, list)
                and all(isinstance(raw, bytes) for raw in signed_contributions))
        v = envelope.verify('trunk-partial', signed_partial, self.resolve_key)
        b = PARTIAL.validate(v.body)
        self._context(b)
        require(ids.peer_id(v.signer_pubkey) == b['relay_peer_id'], D.REFUSED_ROLE)
        require(0 < len(b['contributors']) <= COHORT_MAX and len(signed_contributions) == len(b['contributors']), D.REFUSED_LIMIT)
        ordered(b['contributors'], ('participant_id', 'incarnation', 'sequence'))
        with self.lock:
            r = self._snapshot(b['frag'], b['version'])
            freeze = r.decoded(S.rest('freeze', b['frag'], b['version']), self.freeze_schema)
            home = r.decoded(S.rest('home', b['frag']), HOME)
            require(home is not None and b['relay_peer_id'] in home['replicas'], D.REFUSED_ROLE)
            require(freeze is not None and freeze['status'] == 'OPEN', D.REFUSED_STATE)
            require(self.now_ms() < freeze['deadline_unix_ms'], D.REFUSED_DEADLINE)
            require(b['base_version'] == freeze['base_version'], D.REFUSED_BINDING)
            by_digest = {ids.sha256(raw): raw for raw in signed_contributions}
            pending = {}
            for claim in b['contributors']:
                exact(claim, ('participant_id', 'incarnation', 'sequence', 'tokens', 'norm', 'contrib_digest', 'payload_cid'))
                require(claim['contrib_digest'] in by_digest, D.REFUSED_DIGEST)
                raw = by_digest[claim['contrib_digest']]
                e, packet = self._verify_packet(raw, freeze)
                expected = dict(participant_id=e['participant_id'], incarnation=e['incarnation'], sequence=e['sequence'],
                    tokens=e['actual_tokens'], norm=packet['norm'], contrib_digest=e['contribution_digest'], payload_cid=packet['payload_cid'])
                require(claim == expected, D.REFUSED_DIGEST)
                key = e['participant_id'], e['incarnation']
                require(key not in pending, D.REFUSED_DUPLICATE)
                pending[key] = raw
            self._blob(b['payload_cid'], b['sum_digest'])  # validate bytes, never sum a relay's unproved aggregate
            for old in list(self._packets):
                if old[0] == b['frag'] and old[1] < b['version']:
                    del self._packets[old]
                    self._partials.pop(old, None)
            slots = self._packets.setdefault((b['frag'], b['version']), {})
            if (pending.keys() <= slots.keys() and all(slots[k] == raw for k, raw in pending.items())
                    and signed_partial in self._partials.get((b['frag'], b['version']), [])):
                return RoundResult(T.Outcome(D.IDEMPOTENT_REPLAY), dict(provisional=True))
            require(not slots.keys() & pending.keys(), D.REFUSED_DUPLICATE)
            self._check_deadline()
            slots.update(pending)
            self._partials.setdefault((b['frag'], b['version']), []).append(signed_partial)
        return RoundResult(T.Outcome(D.OK), dict(provisional=True))

    def frozen_contribution_key(self, pid, inc, payload_preimage):
        """B frozen-key hook; exact OPEN freeze only, never grants/FAA/publication."""
        try:
            request = cbor.decode(payload_preimage)
            exact(request, ('contribution',))
            raw = request['contribution']
            b = envelope.open_envelope(raw)['_body']
            freeze = self.freeze(b['frag'], b['version'])
            require(freeze['status'] == 'OPEN' and self.now_ms() < freeze['deadline_unix_ms'], D.REFUSED_STATE)
            e, _ = self._verify_packet(raw, freeze)
            require((e['participant_id'], e['incarnation']) == (pid, inc), D.REFUSED_AUTH)
            pub = envelope.verify('trunk-contribution', raw, self.resolve_key).signer_pubkey
            return KeyEntry(pub, live=True, fenced=False)
        except (DynError, StoreUnavailable, StoreError, OSError, KeyError, TypeError):
            return None

    def _verify_receipts(self, row, body, accepted_digest, home):
        require(row is not None, D.REFUSED_RECEIPT)
        rec = RECEIPTS.decode(row.value)
        self._context(rec)
        require(not rec['single_copy'] and not home['degraded'] and not home['single_copy'], D.REFUSED_RECEIPT,
                'R1 UPDATE requires normal two-copy durability')
        require(rec['object_kind'] == 'result' and rec['object_id'] == str(body['frag'])
                and rec['version'] == body['version'] and rec['state_digest'] == body['new_digest'], D.REFUSED_RECEIPT)
        require(rec['count'] == len(rec['receipt_bytes']) == len(rec['replica_ids']) == len(rec['failure_domains']) == 2,
                D.REFUSED_RECEIPT)
        require(len(set(rec['replica_ids'])) == len(set(rec['failure_domains'])) == 2, D.REFUSED_RECEIPT)
        require(rec['cid'] == ids.cid(cbor.encode(rec['receipt_bytes'])), D.REFUSED_DIGEST)
        expected = dict(frag=body['frag'], version=body['version'], status='UPDATE',
                        new_digest=body['new_digest'], accepted_set_digest=accepted_digest)
        data = self._blob(body['update_cid'])
        effects = []
        for raw, peer, domain in zip(rec['receipt_bytes'], rec['replica_ids'], rec['failure_domains']):
            v = envelope.verify('durability-receipt', raw, self.resolve_key)
            b = DURABILITY.validate(v.body)
            self._context(b)
            require(peer in home['replicas'] and home['failure_domains'][home['replicas'].index(peer)] == domain,
                    D.REFUSED_RECEIPT)
            require(ids.peer_id(v.signer_pubkey) == peer and b['replica'] == peer and b['failure_domain'] == domain
                    and b['fsync'] is True and b['bytes_cid'] == body['update_cid']
                    and b['readback_digest'] == ids.sha256(data) and b['effect'] == expected
                    and b['object_kind'] == 'result' and b['object_id'] == str(body['frag'])
                    and b['version'] == body['version'], D.REFUSED_RECEIPT)
            effects.append(b['effect'])
        require(rec['effect_input_digest'] == ids.sha256(cbor.encode(effects)), D.REFUSED_DIGEST)

    @_classified
    def seal(self, body, signed_rpc_auth):
        """T-27.H: existing signed home-leader UPDATE/NOOP path."""
        return self._seal(body, signed_rpc_auth)

    @_classified
    def seal_for_move(self, body, *, placement_leader, move_id, attempt, gate_generation):
        """T-27.DC/DT: placement-local NOOP at the frozen round's deadline.

        body has seal()'s exact NOOP shape. Q supplies its live E(placement)
        guard and the exact COPYING/CUT move id/attempt/generation. All are
        compared with home/freeze/head in ONE transaction, using the ordinary
        frag/version/seal q. No failure id, epoch bump, new RPC or home election
        is authorized here. Valid UPDATEs continue through signed T-27.H.
        """
        require(isinstance(placement_leader, T.ElectionGuard), D.RETRY_NOT_LEADER)
        require(ids.is_hex32(move_id), D.REFUSED_BINDING)
        uint(attempt, 1), uint(gate_generation)
        require(isinstance(body, dict))
        require(body.get('status') == 'NOOP' and body.get('reason') == 'deadline', D.REFUSED_STATE)
        planned = dict(move_id=move_id, attempt=attempt, gate_generation=gate_generation)
        return self._seal(body, placement_leader=placement_leader, planned_move=planned)

    def _seal(self, body, signed_rpc_auth=None, *, placement_leader=None, planned_move=None):
        exact(body, ('frag', 'version', 'home_epoch', 'status', 'reason', 'accepted', 'new_digest', 'health'), ('update_cid',))
        signed = self._service_request('TrunkSeal', body, signed_rpc_auth) if planned_move is None else None
        frag, version = uint(body['frag']), uint(body['version'], 1)
        uint(body['home_epoch'], 1)
        require(body['status'] in ('UPDATE', 'NOOP') and body['reason'] in ('quorum', 'deadline'), D.RECORD_REJECTED)
        require(isinstance(body['new_digest'], bytes) and len(body['new_digest']) == 32)
        require(isinstance(body['accepted'], list) and len(body['accepted']) <= COHORT_MAX)
        ordered(body['accepted'], ('participant_id', 'incarnation'))
        validate_health(body['health'], noop=body['status'] == 'NOOP')
        for entry in body['accepted']:
            validate_entry(ACCEPTED, entry)
        require((body['status'] == 'UPDATE') == ('update_cid' in body), D.REFUSED_RECEIPT)
        require(body['status'] != 'NOOP' or body['accepted'] == [], D.REFUSED_DIGEST)
        relay_b, fk, rk, headk = self._keys(frag, version)
        receiptk, root = S.rest('receipt', 'result', frag, version), S.rest('root', 'round', frag, version)
        if planned_move is None:
            index_key, move_key = self._move_index(frag)
        else:
            index_key = S.rest('current-move', 'trunk-home', frag)
            move_key = S.rest('move', planned_move['move_id'])
        move_keys = [index_key, *([move_key] if move_key else [])]
        # Lock admission through the local seal plan. Actual authority is the
        # etcd conjunction, including competing relay/process seal attempts.
        with self.lock:
            def build(r):
                tx = self._base(r, frag, None if signed is None else signed.signer_pubkey,
                                placement_leader=placement_leader)
                home = self._home(r, frag, body['home_epoch'], check_primary=planned_move is None)
                move = self._pin_move(tx, r, frag, move_key)
                if planned_move is not None:
                    require(move is not None and move['stage'] in ('COPYING', 'CUT'), D.REFUSED_STATE)
                    require(all(move[k] == v for k, v in planned_move.items()), D.REFUSED_STATE)
                    require(move['old_epoch'] == home['epoch'], D.REFUSED_EPOCH)
                freeze = r.decoded(fk, self.freeze_schema)
                require(freeze is not None and freeze['status'] == 'OPEN' and home.get('open_round') == version,
                        D.REFUSED_STATE)
                require((freeze['frag'], freeze['version']) == (frag, version), D.REFUSED_BINDING)
                require(freeze['home_epoch'] == home['epoch'], D.REFUSED_EPOCH)
                require(self.now_ms() >= freeze['deadline_unix_ms'], D.REFUSED_DEADLINE)
                head = r.decoded(headk, HEAD)
                require(head is not None and head['version'] == freeze['base_version']
                        and head['model_digest'] == freeze['base_digest'], D.REFUSED_PREDECESSOR)
                cohort = self._cohort(freeze)
                slots = self._packets.get((frag, version), {})
                plan = None
                if self.set_consumer is not None and body['status'] == 'UPDATE':
                    packets = tuple(slots[k] for k in sorted(slots))
                    plan = self.set_consumer.plan(packets, tx=tx, reads=r, object_id=str(frag),
                        round_id=version, now_ms=self.now_ms())
                    require(self._fold_plans.get((frag, version)) == plan.identity, D.REFUSED_PREDECESSOR,
                            'fold set/weights/source changed; recompute before seal')
                    accepted_entries = [dict(participant_id=x.contribution.participant_id,
                        incarnation=x.contribution.incarnation, sequence=x.contribution.sequence,
                        contribution_digest=ids.sha256(x.raw), actual_tokens=x.contribution.actual_tokens)
                        for x in plan.result.accepted]
                    require(body['accepted'] == accepted_entries, D.REFUSED_DIGEST, 'noncanonical screened accepted set')
                    self.set_consumer.persist(plan, tx=tx, reads=r, object_id=str(frag), round_id=version)
                for e in body['accepted']:
                    raw = slots.get((e['participant_id'], e['incarnation']))
                    require(raw is not None, D.REFUSED_AUTH)
                    # Already admitted work keeps its freeze right even if G
                    # later abandons unfinished work or retires the live grant.
                    # Signature/packet evidence was verified before accumulation.
                    b = CONTRIBUTION.validate(envelope.verify('trunk-contribution', raw, self.resolve_key).body)
                    actual = dict(participant_id=b['participant_id'], incarnation=b['incarnation'],
                        sequence=b['sequence'], contribution_digest=ids.sha256(raw), actual_tokens=b['actual_tokens'])
                    require(e == actual, D.REFUSED_DIGEST)
                n = len(body['accepted'])
                if body['status'] == 'UPDATE':
                    if self.ro['v'] == 2:
                        frozen = S.TRUNK_FREEZE_V2.decode(r.get(fk).value)
                        require(S.trunk_freeze_quorum(frozen, accepted_identities=[
                            (e['participant_id'], e['incarnation']) for e in body['accepted']]), D.REFUSED_QUORUM)
                        full = self.full_source.candidate(r, body, plan)
                        certified_identity = self._full_candidate(tx, r, full, body, frozen)
                    else:
                        require(n*freeze['quorum_f_den'] >= max(freeze['w_min']*freeze['quorum_f_den'],
                                freeze['quorum_f_num']*freeze['promised_weight']), D.REFUSED_QUORUM)
                    require(body['new_digest'] != head['model_digest'], D.REFUSED_DIGEST)
                    require(body['health']['changed'] > 0, D.REFUSED_DIGEST, 'zero displacement seals NOOP')
                else:
                    require(body['new_digest'] == head['model_digest'], D.REFUSED_DIGEST)
                accepted = cbor.encode(body['accepted'])
                digest = ids.sha256(accepted)
                if body['status'] == 'UPDATE':
                    self._verify_receipts(r.get(receiptk), body, digest, home)
                    tx.row(receiptk, r.get(receiptk))
                keys = {(e['participant_id'], e['incarnation']) for e in body['accepted']}
                excluded = cbor.encode([dict(e, reason='not-in-update' if body['status'] == 'UPDATE' else 'noop')
                    for e in cohort if (e['participant_id'], e['incarnation']) not in keys])
                out = dict(v=1, frag=frag, version=version, freeze_digest=ids.sha256(r.get(fk).value),
                    status=body['status'], reason=body['reason'], accepted_set_cid=self.blobs.put(accepted),
                    accepted_set_digest=digest, accepted_count=n, excluded_set_cid=self.blobs.put(excluded),
                    excluded_set_digest=ids.sha256(excluded), excluded_count=len(cbor.decode(excluded)),
                    quorum_weight=n if plan is None else plan.result.quorum_weight,
                    actual_tokens=checked_sum(e['actual_tokens'] for e in body['accepted']) if plan is None else plan.result.actual_tokens,
                    base_digest=head['model_digest'], new_digest=body['new_digest'], durability='two-copy', terminal=True, term=1)
                if body['status'] == 'UPDATE':
                    out['update_cid'] = body['update_cid']
                raw = OUTCOME.encode(out)
                if self.ro['v'] == 2:
                    old_parent = S.TRUNK_PARENT_V2.decode(r.get(S.rest('trunk-parent', frag)).value)
                    parent = dict(old_parent, term=old_parent['term'] + 1, version=version,
                        outcome_cid=self.blobs.put(raw), outcome_digest=ids.sha256(raw))
                    if body['status'] == 'UPDATE':
                        checked_trunk_identity(full.prepared, certified=certified_identity)
                        parent.update(model_cid=self.blobs.put(full.model), model_digest=ids.sha256(full.model),
                            state_cid=self.blobs.put(full.prepared.raw), state_digest=certified_identity.owner_state,
                            rank_digests=list(certified_identity.ranks))
                    tx.row(S.rest('trunk-parent', frag), r.get(S.rest('trunk-parent', frag)))
                    tx.put(S.rest('trunk-parent', frag), S.TRUNK_PARENT_V2.encode(parent))
                current_clock = self.clock.sample()
                total = body['health']['total']
                health = dict(body['health'],
                    occupancy_ppm=body['health']['occupied_after']*1_000_000//total if total else 0,
                    churn_ppm=body['health']['changed']*1_000_000//total if total else 0)
                record = cbor.encode(dict(v=1, outcome=raw, freeze=r.get(fk).value, accepted=accepted,
                    excluded=excluded, evidence=[slots[k] for k in sorted(slots)],
                    partials=self._partials.get((frag, version), []),
                    health=health, health_source='home' if planned_move is None else 'placement',
                    reason_source='home' if planned_move is None else 'placement', clock=current_clock))
                tx.row(relay_b, r.get(relay_b)).row(fk, r.get(fk)).row(headk, r.get(headk)).absent(rk)
                tx.put(rk, raw).put(fk, self.freeze_schema.encode(dict(freeze, status='TERMINAL', term=freeze['term']+1)))
                tx.put(relay_b, HOME.encode({k: v for k, v in home.items() if k != 'open_round'}))
                tx.put(headk, HEAD.encode(dict(v=1, term=head['term']+1, frag=frag, version=version,
                    model_digest=body['new_digest'], outcome_digest=ids.sha256(raw))))
                self._root(tx, root, record, 'round', ids.sha256(raw))
                self._replay(tx, r, frag, reserved=True)
                return tx
            request = body if planned_move is None else dict(body, planned_move=planned_move)
            screen_keys = []
            if self.set_consumer is not None:
                packets = tuple(self._packets.get((frag, version), {}).values())
                screen_keys = [*self.set_consumer.read_keys(packets, str(frag)), S.rest('aggregation', frag, version)]
            out = self._commit(frag, version, 'seal', request,
                [relay_b, fk, rk, headk, receiptk, root, *move_keys, *screen_keys], build, leader=placement_leader)
        return RoundResult(out)

    @_classified
    def query(self, frag, version, pid, inc, sequence, contribution_digest):
        """T-28: one-revision exact terminal outcome with a full-set inclusion proof."""
        self._check_deadline()
        uint(frag), uint(version, 1), uint(inc, 1), uint(sequence, 1)
        require(ids.is_hex64(pid) and isinstance(contribution_digest, bytes) and len(contribution_digest) == 32)
        r = self._snapshot(frag, version)
        freeze = r.decoded(S.rest('freeze', frag, version), self.freeze_schema)
        outcome = r.decoded(S.rest('round', frag, version), OUTCOME)
        require(freeze is not None, D.REFUSED_STATE)
        if outcome is None:
            require(freeze['status'] == 'OPEN', D.REFUSED_STATE)
            return RoundResult(T.Outcome(D.PENDING, r.revision), dict(freeze=freeze))
        root = r.decoded(S.rest('root', 'round', frag, version), S.RETENTION_ROOT)
        require(root is not None and root['source_decision'] == ids.sha256(OUTCOME.encode(outcome)), D.REFUSED_DIGEST)
        record = cbor.decode(self._blob(root['cid']))
        require(record['outcome'] == OUTCOME.encode(outcome)
                and ids.sha256(record['freeze']) == outcome['freeze_digest'], D.REFUSED_DIGEST)
        accepted = cbor.decode(self._blob(outcome['accepted_set_cid'], outcome['accepted_set_digest']))
        require(record['accepted'] == cbor.encode(accepted) and len(accepted) == outcome['accepted_count'], D.REFUSED_DIGEST)
        included = any((e['participant_id'], e['incarnation'], e['sequence'], e['contribution_digest']) ==
                       (pid, inc, sequence, contribution_digest) for e in accepted)
        receipt = dict(outcome=outcome, outcome_digest=ids.sha256(record['outcome']),
            record_cid=root['cid'], accepted=accepted, included=included,
            health=record['health'], health_source=record['health_source'], reason_source=record['reason_source'],
            clock=record['clock'], revision=r.revision, participant_id=pid, incarnation=inc,
            sequence=sequence, contribution_digest=contribution_digest)
        require(callable(self.sign_outcome_proof), D.REFUSED_AUTH,
                'T-28 requires an authenticated relay outcome-proof signer (F-R2-BE2)')
        # [DECISION] Until B seals a dedicated outcome-proof domain, use an
        # existing B1.3 Signed<RpcAuth> attestation with a distinct method and
        # payload_digest over this compact receipt. It is never submitted as an
        # E0 request or treated as participant authority. See F-R2-BE2.
        auth = self.sign_outcome_proof(receipt)
        signed = self._service_request('TrunkOutcomeProof', receipt, auth)
        require(ids.peer_id(signed.signer_pubkey) ==
                S.LEADER_RECORD.decode(self.leader.value)['principal_peer_id'], D.REFUSED_ROLE)
        return RoundResult(T.Outcome(D.OK, r.revision), dict(receipt, proof_auth=auth))

    @_classified
    def cut(self, frag):
        """AT-15a/I/Q read seam: an open round refuses an exact transition cut."""
        uint(frag)
        r = T.read(self.store, self.p, ['lineage', S.rest('home', frag), S.rest('trunk-head', frag)])
        require(r.get('lineage') is not None and r.get('lineage').value == S.LINEAGE_BINDING.encode(self.binding), D.WRONG_RUN)
        home, head = r.decoded(S.rest('home', frag), HOME), r.decoded(S.rest('trunk-head', frag), HEAD)
        require(home is not None and head is not None, D.REFUSED_STATE)
        require('open_round' not in home, D.REFUSED_FROZEN)
        return RoundResult(T.Outcome(D.OK, r.revision), dict(frag=frag, home_epoch=home['epoch'],
            version=head['version'], model_digest=head['model_digest'], open_round=False,
            outcome_digest=head.get('outcome_digest', bytes(32)), revision=r.revision))


def register(dispatcher, context):
    """E0 automatically discovers this module; E supplies context.trunk_rounds."""
    if getattr(context, 'trunk_rounds', None) is None and not os.environ.get('MESH_DYN_RUN_DIR'):
        return
    runtime = getattr(context, 'relay_runtime', None)
    if runtime is not None:
        contexts = getattr(runtime, '_owner_trunk_contexts', None)
        if contexts is None:
            contexts = runtime._owner_trunk_contexts = []
        if not any(c is context for c in contexts):
            contexts.append(context)

    def authority(ctx):
        a = getattr(ctx.context, 'trunk_rounds', None)
        require(a is not None, D.RETRY_NOT_LEADER)
        require(S.binding_of(a.binding) == dict(run_genesis_id=ctx.binding.run_genesis_id,
            run_id=ctx.binding.run_id, lineage_id=ctx.binding.lineage_id), D.WRONG_RUN)
        return a

    def contribute(ctx, raw):
        a = authority(ctx)
        body = cbor.decode(raw)
        require(isinstance(body, dict))
        if 'partial' in body:
            # [DECISION] Interrelay Contribute carries a Signed<TrunkPartial>
            # plus original envelopes; it shares the B7 control request cap.
            exact(body, ('partial', 'contributions'))
            require(ctx.relay_partial, D.REFUSED_ROLE,
                    'partials require the certified relay authentication arm')
            v = envelope.verify('trunk-partial', body['partial'], a.resolve_key)
            require(v.signer_pubkey == ctx.signer_key, D.REFUSED_ROLE)
            with a.deadline(ctx.deadline):
                out = a.admit_partial(body['partial'], body['contributions'])
        else:
            exact(body, ('contribution',))
            v = envelope.verify('trunk-contribution', body['contribution'], a.resolve_key)
            require((v.body['participant_id'], v.body['incarnation']) == (ctx.participant_id, ctx.incarnation), D.REFUSED_BINDING)
            with a.deadline(ctx.deadline):
                out = a.contribute(body['contribution'])
        return HandlerResult(
            out.status,
            cbor.encode(out.body) if out.ok else b'',
            refusal_reason=getattr(out, 'refusal_reason', 0),
        )

    def query(ctx, raw):
        a = authority(ctx)
        b = cbor.decode(raw)
        # [DECISION] Packet identity is distinct from the authenticated caller.
        # E0 binds top-level identity fields to RpcAuth; nest predecessor identity
        # instead of weakening that shared check. Keep the original flat form
        # for same-incarnation clients. Both forms are closed maps.
        if isinstance(b, dict) and 'packet' in b:
            exact(b, ('packet',))
            b = b['packet']
        exact(b, ('frag', 'version', 'participant_id', 'incarnation', 'sequence', 'contribution_digest'))
        # A6-04/10/11: a live successor may resolve its own frozen predecessors.
        # This read exception does not authorize contribution or a new freeze.
        require(b['participant_id'] == ctx.participant_id and type(b['incarnation']) is int
                and 1 <= b['incarnation'] <= ctx.incarnation, D.REFUSED_BINDING)
        with a.deadline(ctx.deadline):
            out = a.query(b['frag'], b['version'], b['participant_id'], b['incarnation'], b['sequence'], b['contribution_digest'])
        return HandlerResult(
            out.status,
            cbor.encode(out.body) if out.ok or out.status == D.PENDING else b'',
            refusal_reason=getattr(out, 'refusal_reason', 0),
        )

    dispatcher.register_handler('DynTrunk', 'Contribute', contribute, max_body=65536)
    dispatcher.register_handler('DynTrunk', 'QueryRound', query, max_body=4096)
