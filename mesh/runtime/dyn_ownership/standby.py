"""R3 shadow folding over I's exact state path (S-5 contract draft only).

No ownership, head or transfer writer lives here. The caller supplies an
independently committed head and the same I fold kernel as the owner. Production
intake and E fan-out mounts remain asks; tests exercise the real kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from pathlib import Path
import sqlite3
from contextlib import contextmanager

from mesh.control import schema as S, txn as T
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.promotion_adoption import HEAD_RECORD, verify_committed_frames
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

from .handoff import DonorCut, validate_exact_state
from .state import require


STANDBY_POLICY = S.Schema('standby-policy', (
    S.F('v', S.UINT), S.F('standby_generation', S.UINT),
    S.F('promote_bound_ms', S.UINT), S.F('standbys_per_block', S.UINT),
))


def draft_standby_run(run_object, *, generation, fixture_rows):
    """C-RC2-55: one flat sealed policy; retain the complete Stage 1 seal."""
    require(type(run_object) is dict, 'RunObject must be a map')
    require('standby_policy' in run_object, 'standby_policy absent', D.MISSING_FIELD)
    base = cbor.decode(cbor.encode(run_object))
    policy = base.pop('standby_policy')
    S.RUN_OBJECT.validate(base)
    require('T_standby_promote' not in base['timing'],
            'legacy standby timing field', D.UNKNOWN_FIELD)
    require(len(cbor.encode(policy)) <= min(base['limits']['max_value_bytes'], T.MAX_VALUE_BYTES),
            'standby_policy exceeds value cap', D.REFUSED_LIMIT)
    require(type(policy) is dict, 'standby_policy must be a map')
    require(not any(type(policy.get(k)) is dict for k in ('timing', 'limits')),
            'standby_policy must be flat')
    STANDBY_POLICY.validate(policy)
    require(all(policy[k] > 0 for k in ('standby_generation', 'promote_bound_ms', 'standbys_per_block')),
            'standby_policy bounds must be positive')
    require(type(generation) is int and generation == policy['standby_generation'],
            'standby generation differs', D.REFUSED_STATE)
    require(fixture_rows, 'standby contract mount absent', D.REFUSED_STATE)
    return dict(base, standby_policy=policy)


def _wire5():
    require('standby-digest' in envelope.SIGNED_RECORDS,
            'WIRE-5 domain mount absent', D.REFUSED_STATE)


_DIGEST = S.Schema('standby-digest', (
    S.F('v', S.UINT), *S.context_fields(), S.F('block', S.UINT),
    S.F('term', S.UINT), S.F('fold_seq', S.UINT), S.F('state_digest', S.DIGEST),
    S.F('rank_digests', S.ARRAY, elem=S.DIGEST), S.F('pid', S.HEX64),
    S.F('inc', S.UINT), S.F('standby_generation', S.UINT),
))


@dataclass(frozen=True)
class StandbyDigest:
    """PX-17 proposal: identity metadata around I's existing full-state digest.

    See tests/dyn/r3/contract_draft.md. Rank digests are positional, never sorted.
    """
    binding_bytes: bytes
    block: int
    term: int
    fold_seq: int
    state_digest: bytes
    rank_digests: tuple[bytes, ...]
    pid: str
    inc: int
    standby_generation: int

    def body(self):
        binding = S.LINEAGE_BINDING.decode(self.binding_bytes)
        body = dict(v=1, **S.binding_of(binding), block=self.block, term=self.term,
                    fold_seq=self.fold_seq, state_digest=self.state_digest,
                    rank_digests=list(self.rank_digests), pid=self.pid, inc=self.inc,
                    standby_generation=self.standby_generation)
        _DIGEST.validate(body)
        require(body['inc'] > 0 and body['term'] > 0 and body['standby_generation'] > 0
                and len(self.rank_digests) > 0, 'invalid standby digest bounds')
        return body

    def encode(self):
        return _DIGEST.encode(self.body())

    def sign(self, seed, *, max_size=T.MAX_VALUE_BYTES):
        """Sign with this standby's node key using the shared WIRE-5 domain."""
        _wire5()
        require(ids.participant_id(envelope.pubkey_of_seed(seed)) == self.pid,
                'standby node key differs', D.REFUSED_AUTH)
        try:
            return envelope.sign('standby-digest', self.encode(), seed, max_size=max_size)
        except DynError as exc:
            if exc.status == D.SIZE_LIMIT:
                raise DynError(D.REFUSED_LIMIT, str(exc)) from exc
            raise

    @classmethod
    def verify_signed(cls, raw, pubkey, *, max_size=T.MAX_VALUE_BYTES):
        """Verify durable proof; pubkey comes from the authenticated assignment."""
        _wire5()
        require(type(raw) is bytes, 'signed standby digest must be bytes')
        try:
            proof = envelope.verify('standby-digest', raw, pubkey, max_size=max_size)
        except DynError as exc:
            if exc.status == D.SIZE_LIMIT:
                raise DynError(D.REFUSED_LIMIT, str(exc)) from exc
            raise
        result = cls.decode(proof.body_bytes)
        require(result.pid == ids.participant_id(proof.signer_pubkey),
                'signature is not the standby node key', D.REFUSED_AUTH)
        return result

    @classmethod
    def decode(cls, raw):
        body = _DIGEST.decode(raw)
        result = cls(S.LINEAGE_BINDING.encode(dict(v=1, **S.binding_of(body))),
                     *(body[k] for k in ('block', 'term', 'fold_seq', 'state_digest')),
                     tuple(body['rank_digests']), body['pid'], body['inc'], body['standby_generation'])
        result.body()
        return result

    @classmethod
    def from_state(cls, state, *, binding, term, fold_seq, pid, inc, standby_generation):
        result = cls(S.LINEAGE_BINDING.encode(dict(v=1, **S.binding_of(binding))),
                     state.block, term, fold_seq, state.state_digest, state.rank_digests(),
                     pid, inc, standby_generation)
        result.body()
        return result

    def matches(self, other):
        """Compare fold/state binding; owners and standbys have different pids."""
        return (self.binding_bytes, self.block, self.term, self.fold_seq,
                self.standby_generation, self.state_digest, self.rank_digests) == (
                    other.binding_bytes, other.block, other.term, other.fold_seq,
                    other.standby_generation, other.state_digest, other.rank_digests)


class StandbyFolder:
    """One serial block receiver. Bootstrap must already be installed exactly.

    fold_evidence(items, *, fold_seq) calls the owner I kernel in canonical
    (stream_id, seq) order. capture_rows() exports through I.export_slot;
    read_router() returns the same balancing state as the owner. poll is called
    under this standby's identity; E's production replica authorization is an ask.
    A kernel/capture failure poisons this instance until an exact rebootstrap.
    """
    def __init__(self, *, initial_cut, pid, inc, standby_generation, run_object,
                 fold_evidence, capture_rows, read_router, freeze, fixture_rows=False):
        self.ro = draft_standby_run(run_object, generation=standby_generation, fixture_rows=fixture_rows)
        self.cut = initial_cut
        self.binding = cbor.decode(initial_cut.binding_bytes)
        require(S.binding_of(self.ro) == self.binding, 'wrong standby run', D.REFUSED_BINDING)
        require(initial_cut.state.geometry.rank_count == self.ro['rank_count'],
                'standby rank geometry differs', D.REFUSED_BINDING)
        self.pid, self.inc, self.generation = pid, inc, standby_generation
        self.fold_evidence, self.capture_rows = fold_evidence, capture_rows
        self.read_router, self.freeze = read_router, freeze
        self._lock = RLock()
        self.failed = False
        self._records = {}
        validate_exact_state(initial_cut.state, head_bytes=initial_cut.head_bytes, binding=self.binding)
        self._record(initial_cut)  # validates identity before any kernel runs

    @property
    def fold_seq(self):
        return HEAD_RECORD.decode(self.cut.head_bytes)['fold_seq']

    def _record(self, cut):
        head = HEAD_RECORD.decode(cut.head_bytes)
        record = StandbyDigest.from_state(cut.state, binding=self.binding, term=head['term'],
            fold_seq=head['fold_seq'], pid=self.pid, inc=self.inc, standby_generation=self.generation)
        require(len(record.encode()) <= min(self.ro['limits']['max_value_bytes'], T.MAX_VALUE_BYTES),
                'standby digest exceeds value cap', D.REFUSED_LIMIT)
        return record

    @property
    def digest(self):
        return self._record(self.cut)

    def _mismatch(self, record):
        self.failed = True
        # C-RC2-55(1): this compares an already committed head. The T3/J
        # incident path freezes the first head after this mismatch. Only T3's
        # separate PX-17 pre-commit conjunct can refuse the candidate head.
        # A freeze delivery failure never permits this folder to continue.
        try:
            self.freeze(record)
        except Exception as exc:
            raise DynError(D.REFUSED_DIGEST, 'digest mismatch; freeze delivery failed') from exc
        raise DynError(D.REFUSED_DIGEST, 'standby differs at committed fold; freeze required')

    @property
    def digests(self):
        with self._lock:
            return tuple(self._records[seq] for seq in sorted(self._records))

    def fold_committed(self, head_bytes, *, owner_pubkey, fetch_blob, poll, expected=None):
        with self._lock:
            return self._fold_committed(head_bytes, owner_pubkey=owner_pubkey,
                fetch_blob=fetch_blob, poll=poll, expected=expected)

    def _fold_committed(self, head_bytes, *, owner_pubkey, fetch_blob, poll, expected=None):
        require(not self.failed, 'shadow state requires exact rebootstrap', D.REFUSED_STATE)
        head = HEAD_RECORD.decode(head_bytes)
        require(head['block'] == self.cut.state.block, 'wrong standby block', D.REFUSED_BINDING)
        prior = HEAD_RECORD.decode(self.cut.head_bytes)
        if head_bytes == self.cut.head_bytes:
            record = self.digest
            if expected is not None and not record.matches(expected):
                self._mismatch(record)
            return record
        require(head['term'] >= prior['term'] and head['fold_seq'] == prior['fold_seq'] + 1,
                'shadow cut gap or regression', D.REFUSED_TERM)
        require(head['previous_head_digest'] == ids.sha256(self.cut.head_bytes),
                'shadow predecessor differs', D.REFUSED_PREDECESSOR)
        payloads = verify_committed_frames(head_bytes, binding=self.binding, pubkey=owner_pubkey,
            block=head['block'], fetch_blob=fetch_blob)
        old_vector = prior['consumed_vector']
        contribution_ids = []
        for raw in payloads:
            payload = E._payload(raw)  # the same closed E payload validator
            require(payload['prior_consumed_vector'] == old_vector,
                    'frame evidence predecessor differs', D.REFUSED_DIGEST)
            contribution_ids += payload['contribution_ids']
            old_vector = payload['new_consumed_vector']
        require(old_vector == head['consumed_vector'], 'frame evidence tip differs', D.REFUSED_DIGEST)
        identities = [(row['stream_id'], row['seq']) for row in contribution_ids]
        require(len(set(identities)) == len(identities), 'repeated fold evidence', D.REFUSED_DUPLICATE)
        old, new = E.vector(prior['consumed_vector']), E.vector(head['consumed_vector'])
        require(len(identities) == sum(value - old.get(stream, 0) for stream, value in new.items()),
                'committed prefix omits evidence identities', D.REFUSED_DIGEST)
        items = {}
        for stream in sorted(new):
            cursor = old.get(stream, 0)
            while cursor < new[stream]:
                page = poll(pid=self.pid, inc=self.inc, block=head['block'], term=head['term'],
                            stream_id=stream, after=cursor,
                            limit=min(new[stream] - cursor, self.ro['limits']['mailbox_catalog_batch']))
                require(S.binding_of(page['binding']) == self.binding, 'wrong mailbox run', D.REFUSED_BINDING)
                rows = page['rows']
                require(bool(rows), 'committed evidence not yet available', D.PENDING)
                require(len(rows) <= min(new[stream] - cursor, self.ro['limits']['mailbox_catalog_batch']),
                        'unbounded mailbox page', D.REFUSED_LIMIT)
                for item in rows:
                    row = E.MAIL_ROW.validate(item['row'])
                    require((row['stream_id'], row['seq'], row['block']) == (stream, cursor + 1, head['block'])
                            and S.binding_of(row) == self.binding, 'mailbox sequence differs', D.REFUSED_DIGEST)
                    require(ids.cid(item['payload']) == row['payload_cid'], 'mailbox payload differs', D.REFUSED_DIGEST)
                    commit = E.MAIL_COMMIT.validate(item['commit'])
                    require((commit['block'], commit['term'], commit['stream_id'], commit['durable_seq'])
                            == (head['block'], head['term'], stream, cursor + 1)
                            and commit['row_cid'] == ids.cid(E.MAIL_ROW.encode(row))
                            and commit['row_digest'] == ids.sha256(E.MAIL_ROW.encode(row))
                            and not commit['single_copy'], 'mailbox commit differs', D.REFUSED_DIGEST)
                    items[(stream, cursor + 1)] = item
                    cursor += 1
        require(set(items) == set(identities), 'committed fold evidence set differs', D.REFUSED_DIGEST)
        try:
            self.fold_evidence(tuple(items[k] for k in sorted(items)), fold_seq=head['fold_seq'])
            cut = DonorCut.from_rows(geometry=self.cut.state.geometry, block=head['block'], head_bytes=head_bytes,
                binding=self.binding, rows=self.capture_rows(), router_balancing=self.read_router(),
                source_own_term=head['term'])
            validate_exact_state(cut.state, head_bytes=head_bytes, binding=self.binding)
            record = self._record(cut)
        except Exception:
            self.failed = True
            raise
        if expected is not None and not record.matches(expected):
            self._mismatch(record)
        self.cut = cut
        self._records[head['fold_seq']] = record
        while len(self._records) > self.ro['limits']['replay_window_keys']:
            del self._records[min(self._records)]
        return record

    def ready_body(self, attempt):
        """Use I's attempt binding and B3.6 READY checks, never a new READY."""
        require(not self.failed, 'shadow failed', D.REFUSED_STATE)
        require(attempt.binding == self.binding and attempt.head_bytes == self.cut.head_bytes
                and (attempt.xfer['to_pid'], attempt.xfer['to_inc']) == (self.pid, self.inc),
                'standby does not match current attempt', D.REFUSED_ATTEMPT)
        return attempt.ready_body(self.cut.state.rank_digests(), self.cut.state.state_digest)


class ShadowReplayStore:
    """Bounded durable original signatures/evidence, including evicted cuts."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._connect() as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS replay (object TEXT, term INTEGER, generation INTEGER, '
                         'sequence INTEGER, raw BLOB, PRIMARY KEY(object,term,generation,sequence))')

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path)
        try:
            conn.execute('PRAGMA synchronous=FULL')
            conn.execute('PRAGMA max_page_count=8192')
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _key(key):
        return (key[0], *(n.to_bytes(8, 'big') for n in key[1:]))

    def get(self, key):
        with self._connect() as conn:
            row = conn.execute('SELECT raw FROM replay WHERE object=? AND term=? AND generation=? AND sequence=?', self._key(key)).fetchone()
        if row is None:
            return None
        body = cbor.decode(row[0])
        return body['preimage'], body['signature'], tuple(body['evidence'])

    def latest(self, object_id):
        with self._connect() as conn:
            row = conn.execute('SELECT term,generation,sequence FROM replay WHERE object=? '
                               'ORDER BY term DESC,generation DESC,sequence DESC LIMIT 1', (object_id,)).fetchone()
        return None if row is None else tuple(int.from_bytes(n, 'big') for n in row)

    def put_if_absent(self, key, record):
        expected, signature, evidence = record
        raw = cbor.encode(dict(preimage=expected, signature=signature, evidence=list(evidence)))
        with self._connect() as conn:
            conn.execute('INSERT OR IGNORE INTO replay VALUES (?,?,?,?,?)', (*self._key(key), raw))
            saved = conn.execute('SELECT raw FROM replay WHERE object=? AND term=? AND generation=? AND sequence=?', self._key(key)).fetchone()
            require(saved[0] == raw, 'durable shadow signature fork', D.PAYLOAD_FORK)


class CandidateShadow:
    """Precommit shadow intake, separate from the postcommit R3 observation.

    fold(original_evidence) runs the independently qualified owner kernel over
    the ORIGINAL authenticated evidence. capture_inputs() captures all twelve
    components through formatfix's receiver preflight. It must preserve the
    assignment/cut passed to intake. No constructor or method enables R3.
    A failed/mismatched computation is sticky for this instance, including when
    freeze delivery or trusted recomputation fails. Rebootstrap a new instance
    only from an independently authenticated exact committed state.
    """
    def __init__(self, *, fold, capture_inputs, freeze, trusted_recompute, replay_store=None):
        require(all(callable(f) for f in (fold, capture_inputs, freeze, trusted_recompute)),
                'independent shadow/freeze/recompute hooks required', D.REFUSED_STATE)
        self.fold, self.capture_inputs = fold, capture_inputs
        self.freeze, self.trusted_recompute = freeze, trusted_recompute
        self._lock = RLock()
        self.failed = False
        self._signed = {}
        self._last_cut = {}
        self.replay_store = replay_store
        require(replay_store is None or all(callable(getattr(replay_store, k, None))
                for k in ('get', 'put_if_absent', 'latest')), 'durable shadow replay port required', D.REFUSED_STATE)

    def _incident(self, inputs, original_evidence, exc):
        self.failed = True
        try:
            self.freeze(inputs, exc)
        finally:
            self.trusted_recompute(inputs, original_evidence)

    def intake(self, inputs, original_evidence, *, seed):
        from mesh.runtime.fleet_proofs import candidate_preimage
        with self._lock:
            require(not self.failed, 'verification is FROZEN; exact rebootstrap required', D.REFUSED_FROZEN)
            expected = candidate_preimage(inputs)
            ro = cbor.decode(inputs.run_object_bytes)
            require(ro['execution_profile'] != 'production' or self.replay_store is not None,
                    'production shadow requires durable replay store', D.REFUSED_STATE)
            key = (inputs.object_id, inputs.term, inputs.generation, inputs.sequence)
            require(type(original_evidence) is tuple and bool(original_evidence)
                    and all(type(raw) is bytes for raw in original_evidence),
                    'original signed evidence tuple required')
            require([ids.cid(raw) for raw in original_evidence] == cbor.decode(inputs.evidence_bytes),
                    'shadow evidence set differs', D.REFUSED_DIGEST)
            a = S.ASSIGNMENT_EVIDENCE.decode(inputs.assignment_bytes)
            require(ids.participant_id(envelope.pubkey_of_seed(seed)) == a['verifier_pid'],
                    'shadow signer differs from independent assignment', D.REFUSED_AUTH)
            if key not in self._signed and self.replay_store is not None:
                saved = self.replay_store.get(key)
                if saved is not None:
                    prior, raw, evidence = saved
                    envelope.verify('candidate-preimage', raw, inputs.verifier_pubkey)
                    require(envelope.open_envelope(raw)['body'] == prior and evidence == original_evidence,
                            'stored shadow replay differs', D.REFUSED_DIGEST)
                    self._signed[key] = saved
            if key in self._signed:
                prior, raw, evidence = self._signed[key]
                if prior != expected:
                    exc = DynError(D.PAYLOAD_FORK, 'shadow cut fork')
                    self._incident(inputs, original_evidence, exc)
                    raise exc
                require(evidence == original_evidence, 'shadow original evidence differs', D.REFUSED_DIGEST)
                return raw
            latest = (self.replay_store.latest(inputs.object_id) if self.replay_store is not None
                      else self._last_cut.get(inputs.object_id))
            require(latest is None or (inputs.term, inputs.generation, inputs.sequence) > latest,
                    'retired or regressed shadow cut', D.REFUSED_PREDECESSOR)
            try:
                self.fold(original_evidence)
                measured = self.capture_inputs()
                require(candidate_preimage(measured) == expected,
                        'independent full state differs from candidate', D.REFUSED_DIGEST)
                raw = envelope.sign('candidate-preimage', expected, seed,
                    max_size=min(cbor.decode(inputs.run_object_bytes)['limits']['max_value_bytes'], T.MAX_VALUE_BYTES))
            except Exception as exc:
                self._incident(inputs, original_evidence, exc)
                raise
            self._signed[key] = (expected, raw, original_evidence)
            if self.replay_store is not None:
                try:
                    self.replay_store.put_if_absent(key, self._signed[key])
                    require(self.replay_store.get(key) == self._signed[key],
                            'shadow replay persistence unconfirmed', D.REFUSED_RECEIPT)
                except Exception as exc:
                    self._incident(inputs, original_evidence, exc)
                    raise
            self._last_cut[inputs.object_id] = (inputs.term, inputs.generation, inputs.sequence)
            window = cbor.decode(inputs.run_object_bytes)['limits']['replay_window_keys']
            # Without durable storage retain every object's latest signature;
            # evicting it used to make an identical current-cut retry unusable.
            for retired in tuple(self._signed):
                if len(self._signed) <= window:
                    break
                if self.replay_store is not None or retired[1:] != self._last_cut.get(retired[0]):
                    del self._signed[retired]
            return raw
