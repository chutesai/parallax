"""T2 set callback for E/F, before any numerical accumulation.

This module does not publish, sum, persist replay state, or write reputation.
The owner calls screen_set once in its accepted-set builder, accumulates ONLY
result.accepted.clipped with result.accepted.weight, and persists decisions,
seen_additions and actual_tokens in the SAME guarded commit. Rebuilds use the
committed seen set, so a failed CAS does not consume packets. F/E remain closed
until their owner mounts this callback and its authenticated source projection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import repeat
from operator import is_

from mesh.control import schema as S, txn as T
from mesh.control.services.admission_queue import AdmissionSnapshot
from mesh.control.services.reputation import REPUTATION_RECORD, _reputation_factor
from mesh.runtime.aggregation.robust import ContributionView, RoundScreen, _dense_float_peak, load_aggregation_policy, terminal_merge_weight
from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy, owner_run_object
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_AUTH, detail='authenticated screen inputs required'):
    if not ok:
        raise DynError(status, detail)


def _finite_vector(vector):
    if type(vector) is not tuple or not vector:
        return False
    # The dense CPU codec returns exact floats. Both complete scans then run
    # in builtins. Mixed codecs retain element order and integer overflow.
    peak = _dense_float_peak(vector)
    if peak is not None:
        return math.isfinite(peak)
    if all(map(is_, map(type, vector), repeat(float))):
        return all(map(math.isfinite, vector))
    return all(type(x) in (int, float) and math.isfinite(x) for x in vector)


@dataclass(frozen=True)
class AuthenticatedContribution:
    """authenticate(raw,reads) rechecks signature, binding, frozen membership,
    G actual-token proof and T5 base/stamp under this exact cut. No vector or
    caller-chosen integer weight crosses this boundary. T5 returns Fraction.
    """
    participant_id: str
    incarnation: int
    sequence: int
    payload: bytes
    declared_norm: float
    actual_tokens: int
    staleness: Fraction


@dataclass(frozen=True)
class WeightSnapshot:
    """source.snapshot's internal result, never an unsigned wire descriptor.

    source.keys() names all local source/dependency, member/session/fence,
    admission/proven, ejection, reputation, reference and replay guards.
    snapshot(tx,reads,pid,inc,now_ms=...) authenticates their same-policy/source
    closure and compares them, returning this immutable value. It must prove
    ejection absence as well as presence; missing proven input stays False.
    source.seen(reads) returns the retained frozenset of (pid,payload SHA256).
    Schema/proofguard owns the projection; servicefinish supplies the reader.
    """
    admission: AdmissionSnapshot
    ejected: bool
    reputation: bytes | None


def weight_factors(item, snapshot, *, run, policy_cid, now_ms):
    require(type(snapshot) is WeightSnapshot and type(snapshot.admission) is AdmissionSnapshot)
    admission = snapshot.admission
    require((admission.participant_id, admission.incarnation, admission.policy_cid) ==
            (item.participant_id, item.incarnation, run['rate_limits']), D.REFUSED_BINDING)
    require(type(admission.proven) is bool and type(snapshot.ejected) is bool)
    require(type(admission.admitted_unix_ms) is int and type(admission.probation_ends_ms) is int
            and 0 <= admission.admitted_unix_ms <= admission.probation_ends_ms, D.REFUSED_BINDING)
    proven = admission.eligible(now_ms, run_object=run)
    reputation = Fraction(0, 1)
    if run['weight_mode'] != 'reputation':
        reputation = _reputation_factor(run['weight_mode'], None, None)
    elif snapshot.reputation is not None:
        require(type(snapshot.reputation) is bytes)
        row = REPUTATION_RECORD.decode(snapshot.reputation)
        require(S.binding_of(row) == S.binding_of(run) and
                (row['participant_id'], row['incarnation'], row['policy_cid']) ==
                (item.participant_id, item.incarnation, policy_cid), D.REFUSED_BINDING)
        reputation = _reputation_factor('reputation', row['score_num'], row['score_den'])
    if snapshot.ejected:
        reputation = Fraction(0, 1)
    return item.staleness, Fraction(int(proven), 1), reputation


def snapshot_weight(item, snapshot, *, run, policy_cid, now_ms):
    factors = weight_factors(item, snapshot, run=run, policy_cid=policy_cid, now_ms=now_ms)
    return terminal_merge_weight(item.actual_tokens, *factors)


@dataclass(frozen=True)
class WeightedContribution:
    raw: bytes
    contribution: AuthenticatedContribution
    clipped: tuple
    weight: int


@dataclass(frozen=True)
class ScreenDecision:
    packet_digest: bytes
    participant_id: str | None
    incarnation: int | None
    status: D
    weight: int


@dataclass(frozen=True)
class ScreenResult:
    accepted: tuple[WeightedContribution, ...]
    decisions: tuple[ScreenDecision, ...]
    seen_additions: tuple
    actual_tokens: int
    quorum_weight: int

    def canonical_decisions(self) -> bytes:
        """Existing CBOR, no new envelope/domain. Owner binds these bytes."""
        return cbor.encode([dict(packet_digest=d.packet_digest,
                                 **({} if d.participant_id is None else dict(participant_id=d.participant_id,
                                                                           incarnation=d.incarnation)),
                                 status=d.status.value, weight=d.weight)
                            for d in self.decisions])


class FleetScreen:
    """Required callback composition; no policy, proof, reference or source defaults.

    authenticate(raw,reads)->AuthenticatedContribution; decode(payload)->tuple;
    payload_norm(payload)->float is F/E's configured measured-norm equality;
    reference(reads)->tuple comes from the authenticated base evidence.
    source.keys()->tuple[str,...], snapshot(...)->WeightSnapshot, seen(reads)
    are read-only. A source with one shared signed cut can implement
    snapshots(tx,reads,identities,now_ms=...) to authenticate the entire set.
    All rows must already be in owner-supplied T.Reads. They are
    conjoined into the caller's T.Txn, never fetched at unrelated revisions.
    """
    def __init__(self, run_object, *, owner_policy, fetch_blob, authenticate, decode,
                 payload_norm, reference, source):
        require(type(owner_policy) is OwnerPolicy)
        self.ro = owner_run_object(run_object, owner_policy)
        require(self.ro['v'] == 2, D.REFUSED_POLICY, 'set callback requires explicit v2')
        self.policy = load_aggregation_policy(self.ro)
        self.policy_cid = ids.cid(cbor.encode(self.policy))
        for callback in (fetch_blob, authenticate, decode, payload_norm, reference):
            require(callable(callback), D.RETRY_UNAVAILABLE, 'screen callback missing')
        require(all(callable(getattr(source, k, None)) for k in ('keys', 'snapshot', 'seen')),
                D.RETRY_UNAVAILABLE, 'screen source missing')
        self.owner_policy, self.fetch_blob, self.source = owner_policy, fetch_blob, source
        self.authenticate, self.decode, self.payload_norm, self.reference = authenticate, decode, payload_norm, reference

    def read_keys(self):
        keys = tuple(self.source.keys())
        require(keys and all(type(k) is str and k for k in keys) and len(set(keys)) == len(keys))
        return tuple(dict.fromkeys(('lineage', 'policy', *keys)))

    def _weight(self, item, reads, tx, now_ms):
        snapshot = self.source.snapshot(tx, reads, item.participant_id, item.incarnation, now_ms=now_ms)
        return snapshot_weight(item, snapshot, run=self.ro, policy_cid=self.policy_cid, now_ms=now_ms)

    def screen_set(self, packets, *, tx: T.Txn, reads: T.Reads, now_ms: int) -> ScreenResult:
        require(isinstance(tx, T.Txn) and isinstance(reads, T.Reads) and tx.p == reads.partition)
        require(reads.partition.run_id == self.ro['run_id'], D.WRONG_RUN)
        require(type(now_ms) is int and 0 <= now_ms < 1 << 64, D.REFUSED_BINDING)
        _packet_bounds(packets, self.ro)
        keys = self.read_keys()
        for key in keys:
            require(reads.partition.key(key) in reads.rows, D.RETRY_UNAVAILABLE, 'screen row omitted from cut')
        self.owner_policy.check(self.ro, reads.get('policy'), self.fetch_blob)
        require(reads.get('lineage') is not None and
                reads.get('lineage').value == S.LINEAGE_BINDING.encode(dict(v=1, **S.binding_of(self.ro))), D.WRONG_RUN)
        guards = T.Txn(tx.p)
        guards.lineage(dict(v=1, **S.binding_of(self.ro))).policy(reads.get('policy'), supported_versions=(2,))
        for key in keys:
            if key in ('lineage', 'policy'):
                continue
            guards.row(key, reads.get(key))
        original_seen = self.source.seen(reads)
        def terminal_weights(unique):
            candidates = []
            # The CPU set has one signed source snapshot for all contributors.
            # Authenticate it and all requested members in this very transaction.
            # Other owners retain the original per-member source interface.
            batch = getattr(self.source, 'snapshots', None)
            snapshots = None
            if unique and callable(batch):
                members = tuple((item.participant_id, item.incarnation) for _, item, _ in unique)
                snapshots = batch(guards, reads, members, now_ms=now_ms)
                require(type(snapshots) is dict and set(snapshots) == set(members), D.REFUSED_RECEIPT)
            for raw, item, view in unique:
                if snapshots is None:
                    weight = self._weight(item, reads, guards, now_ms)
                else:
                    snapshot = snapshots[item.participant_id, item.incarnation]
                    weight = snapshot_weight(item, snapshot, run=self.ro, policy_cid=self.policy_cid, now_ms=now_ms)
                candidates.append((raw, item, view, weight))
            require(not guards.success, D.REFUSED_AUTH, 'screen source must only compare')
            return candidates

        result = screen_packets(packets, run=self.ro, policy=self.policy, original_seen=original_seen,
            authenticate=lambda raw: self.authenticate(raw, reads), decode=self.decode, payload_norm=self.payload_norm,
            terminal_weights=terminal_weights, reference=lambda: self.reference(reads))
        tx.policy(reads.get('policy'), supported_versions=(2,))
        tx.compares[:] = list(dict.fromkeys(tx.compares))
        for compare in guards.compares:
            if compare not in tx.compares:
                tx.compares.append(compare)
        tx.guarded.extend(k for k in guards.guarded if k not in tx.guarded)
        return result


def _packet_bounds(packets, run):
    require(type(packets) in (tuple, list) and all(type(raw) is bytes for raw in packets), D.RECORD_REJECTED)
    require(sum(len(raw) + 1 for raw in packets) <= run['limits']['max_request_bytes'], D.REFUSED_LIMIT)


def screen_packets(packets, *, run, policy, original_seen, authenticate, decode, payload_norm,
                   terminal_weights, reference):
    """Calculate T2 from the authenticated packets, terminal weights and prior replay set."""
    _packet_bounds(packets, run)
    require(type(original_seen) is frozenset and all(type(k) is tuple and len(k) == 2
            and ids.is_hex64(k[0]) and type(k[1]) is bytes and len(k[1]) == 32 for k in original_seen))
    rounds = RoundScreen()
    rounds.seen = set(original_seen)
    refused, authenticated = [], []
    # Authenticate/decode the entire accepted set before geometry. Arrival
    # order cannot choose a winner, even for duplicate/forked identities.
    for raw in sorted(packets, key=lambda raw: (ids.sha256(raw), raw)):
        item = None
        try:
            item = authenticate(raw)
            require(type(item) is AuthenticatedContribution)
            require(ids.is_hex64(item.participant_id) and type(item.incarnation) is int
                    and 1 <= item.incarnation < 1 << 64 and type(item.sequence) is int
                    and 0 <= item.sequence < 1 << 64, D.RECORD_REJECTED)
            # Q's max_value_bytes caps control rows, not numerical blobs.
            # The configured authenticated codec owns blob shape/size limits.
            require(type(item.payload) is bytes, D.RECORD_REJECTED)
            vector = decode(item.payload)
            require(_finite_vector(vector), D.REFUSED_LIMIT)
            measured = payload_norm(item.payload)
            require(type(item.declared_norm) in (int, float) and type(measured) in (int, float)
                    and math.isfinite(measured) and measured >= 0 and measured == item.declared_norm, D.REFUSED_DIGEST)
            view = ContributionView(item.participant_id, item.incarnation, item.sequence,
                                    vector, item.declared_norm, item.payload)
            authenticated.append((raw, item, view))
        except DynError as exc:
            if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.UNKNOWN_COMMIT, D.REFUSED_DEADLINE):
                raise
            # Failed authentication never attributes a reputation event to
            # an unverified identity. Numeric/codec faults are deterministic.
            refused.append(ScreenDecision(ids.sha256(raw), None, None, exc.status, 0))
        except (ValueError, TypeError, OverflowError, cbor.CanonicalError):
            refused.append(ScreenDecision(ids.sha256(raw), None, None, D.RECORD_REJECTED, 0))
    authenticated.sort(key=lambda x: (x[1].participant_id, x[1].incarnation, x[1].sequence, ids.sha256(x[0]), x[0]))
    identities, duplicate_seen = set(), set()
    unique = []
    for raw, item, view in authenticated:
        identity = item.participant_id, item.incarnation
        replay_key = item.participant_id, ids.sha256(item.payload)
        if replay_key in rounds.seen or identity in identities:
            refused.append(ScreenDecision(ids.sha256(raw), *identity, D.REFUSED_REPLAY, 0))
            duplicate_seen.add(replay_key)
            continue
        identities.add(identity)
        unique.append((raw, item, view))
    candidates = terminal_weights(unique)
    # Zero-weight packets never rotate the running direction. RoundScreen
    # alone handles geometry; there is exactly one call for this whole set.
    zero_weight = frozenset((item.participant_id, ids.sha256(item.payload))
                            for _, item, _, weight in candidates if weight == 0)
    kept, geometric_refusals = rounds.screen([x[2] for x in candidates], reference(), policy,
                                            zero_weight=zero_weight)
    rounds.seen.update(duplicate_seen)
    lookup = {id(x[2]): x for x in candidates}
    accepted = []
    for screened in kept:
        raw, item, _, weight = lookup[id(screened.view)]
        accepted.append(WeightedContribution(raw, item, screened.clipped, weight))
        refused.append(ScreenDecision(ids.sha256(raw), item.participant_id, item.incarnation, D.OK, weight))
    for view, status in geometric_refusals:
        raw, item, _, _ = lookup[id(view)]
        refused.append(ScreenDecision(ids.sha256(raw), item.participant_id, item.incarnation, status, 0))
    actual_tokens = sum(x.contribution.actual_tokens for x in accepted)
    quorum = len(accepted) if run['weight_mode'] == 'equal-node' else sum(x.weight for x in accepted)
    require(actual_tokens < 1 << 64 and quorum < 1 << 64, D.REFUSED_LIMIT)
    decisions = tuple(sorted(refused, key=lambda d: (d.participant_id or '', d.incarnation or 0,
                                                    d.packet_digest, d.status.value, d.weight)))
    return ScreenResult(tuple(accepted), decisions, tuple(sorted(rounds.seen - original_seen)), actual_tokens, quorum)
