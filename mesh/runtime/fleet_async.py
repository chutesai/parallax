"""T5 consumers for ownerfinish, guardfinish and LT. No authority producer.

The required source authenticates an exact signed work-set/base/grant/class
projection and conjoins its local rows into the caller's transaction. Current
G input-token completions alone do not establish that projection. Missing
sources refuse; the production mounts remain external ownership requests.
These internal Python values allocate no wire fields or signed domains.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import time

from mesh.control import schema as S, txn as T
from mesh.runtime.async_contrib import async_policy, sealed_staleness_weight, version_delta
from mesh.runtime.backbone.dyn_handlers import publication as E, trunk as F
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_BINDING, detail='async evidence differs'):
    if not ok:
        raise DynError(status, detail)


def uint(value, *, positive=False):
    return type(value) is int and int(positive) <= value <= cbor.UINT64_MAX


@dataclass(frozen=True)
class AsyncSnapshot:
    """source.snapshot(raw,body,reads,guards) result; not a trust credential.

    Source must authenticate productive work (not G input-token telemetry),
    payload/base digest, frozen membership/round/deadline, current fences,
    class qualification and source/dependency closure at this SAME local cut.
    base_version/head_version are canonical rounds, never served-token counts.
    state_digest covers exact model/optimizer/counters/router/intake/lineage;
    consumed_vector is exact canonical CBOR. No tolerance authorizes a head.
    """
    binding_bytes: bytes
    packet_digest: bytes
    head_cid: bytes
    source_vector_cid: bytes
    dependency_vector_cid: bytes
    policy_cid: bytes
    participant_pubkey: bytes
    participant_id: str
    incarnation: int
    frag: int
    version: int
    base_version: int
    base_digest: bytes
    head_version: int
    grant_id: str
    actual_tokens: int
    capacity_class: str
    capability_limits_cid: bytes
    deadline_unix_ms: int
    state_digest: bytes
    consumed_vector: bytes
    stream_id: str


@dataclass(frozen=True)
class AsyncStamp:
    """LT's local provenance; retries keep this whole immutable value."""
    snapshot: AsyncSnapshot
    staleness: int
    cadence_tokens: int
    cadence_seconds: Fraction


@dataclass(frozen=True)
class AsyncAcceptance:
    raw: bytes
    stamp: AsyncStamp
    staleness: Fraction

    @property
    def identity(self):
        s = self.stamp.snapshot
        return (s.participant_id, s.incarnation, F.CONTRIBUTION.decode(
            envelope.open_envelope(self.raw)['body'])['sequence'])

    def stamp_bytes(self):
        return cbor.encode(dict(snapshot=asdict(self.stamp.snapshot), age=self.stamp.staleness,
            factor=[self.staleness.numerator, self.staleness.denominator],
            cadence_tokens=self.stamp.cadence_tokens,
            cadence_seconds=[self.stamp.cadence_seconds.numerator, self.stamp.cadence_seconds.denominator]))

    def accepted_entry(self):
        pid, inc, sequence = self.identity
        return dict(participant_id=pid, incarnation=inc, sequence=sequence,
                    contribution_digest=ids.sha256(self.raw), actual_tokens=self.stamp.snapshot.actual_tokens)


def productive_stamp(run, raw, body, snap, fetch_blob):
    """Compute LT cadence and weight from the subject's signed class limits."""
    # Derive from the policy bytes just authenticated, not a cached mutable
    # diagnostic copy that a caller could accidentally edit between calls.
    factor = sealed_staleness_weight(body['staleness'], snap.base_version, snap.head_version, async_policy(run))
    caps = fetch_blob(run['capability_limits'])
    table = S.validate_capability_limits(caps, run)
    require(snap.capacity_class in run['allowed_capacity_classes'], D.REFUSED_POLICY)
    from mesh.control.native_capability_policy import subject_row
    row = subject_row(table, snap.capacity_class, snap.participant_id, snap.incarnation)
    accum, micro, rate = (row[k] for k in ('accumulation', 'microbatch_tokens', 'measured_tokens_per_s'))
    require(all(uint(x, positive=True) for x in (accum, micro, rate)) and uint(accum * micro), D.REFUSED_POLICY)
    stamp = AsyncStamp(snap, version_delta(snap.base_version, snap.head_version),
                       accum * micro, Fraction(accum * micro, rate))
    return AsyncAcceptance(raw, stamp, factor)


@dataclass(frozen=True)
class AsyncRetry:
    """An original LT operation budget. A retry never creates a new budget."""
    acceptance: AsyncAcceptance
    deadline: float

    def check(self, raw, *, deadline):
        require(type(self.deadline) in (int, float) and self.deadline < float('inf')
                and self.deadline == deadline, D.REFUSED_DEADLINE, 'retry deadline changed')
        require(raw == self.acceptance.raw, D.PAYLOAD_FORK, 'retry packet changed')
        require(time.monotonic() < self.deadline, D.REFUSED_DEADLINE)
        return self.acceptance


class FleetAsync:
    """Read-only T5 gate. Caller persists its result in the SAME guarded CAS.

    source.keys(raw)->tuple[str,...] lists complete local evidence/source,
    member/session/fence, grant/work, base/head, class and replay guards.
    source.snapshot(raw,body,reads,guards)->AsyncSnapshot authenticates their
    schema-approved import. It may add compares only. It must reject missing
    dependencies/absence proofs, stale cuts, unqualified production classes,
    unknown/verification work and incomplete base-to-payload binding.
    No source is installed by discovery or supplied by this module.
    """
    def __init__(self, run_object, *, owner_policy, fetch_blob, source):
        require(type(owner_policy) is E.OwnerPolicy, D.REFUSED_AUTH)
        self.ro = E.owner_run_object(run_object, owner_policy)
        require(self.ro['v'] == 2, D.REFUSED_POLICY, 'async requires signed v2 opt-in')
        self.policy = async_policy(self.ro)
        require(callable(fetch_blob) and all(callable(getattr(source, k, None))
                for k in ('keys', 'snapshot')), D.RETRY_UNAVAILABLE, 'async source unmounted')
        self.owner_policy, self.fetch_blob, self.source = owner_policy, fetch_blob, source

    def read_keys(self, raw):
        keys = tuple(self.source.keys(raw))
        require(keys and all(type(k) is str and k for k in keys) and len(set(keys)) == len(keys),
                D.RECORD_REJECTED, 'async source keys')
        return tuple(dict.fromkeys(('lineage', 'policy', *keys)))

    def _evaluate(self, raw, reads, now_ms):
        require(isinstance(reads, T.Reads) and reads.partition.run_id == self.ro['run_id'], D.WRONG_RUN)
        require(type(raw) is bytes and len(raw) <= self.ro['limits']['max_request_bytes'], D.REFUSED_LIMIT)
        require(uint(now_ms), D.RECORD_REJECTED, 'async clock')
        body = F.CONTRIBUTION.decode(envelope.open_envelope(raw)['body'])
        require(S.binding_of(body) == S.binding_of(self.ro), D.WRONG_RUN)
        keys = self.read_keys(raw)
        for key in keys:
            require(reads.partition.key(key) in reads.rows, D.RETRY_UNAVAILABLE, 'async cut omits row')
        self.owner_policy.check(self.ro, reads.get('policy'), self.fetch_blob)
        require(reads.get('lineage') is not None and reads.get('lineage').value ==
                S.LINEAGE_BINDING.encode(dict(v=1, **S.binding_of(self.ro))), D.WRONG_RUN)
        guards = T.Txn(reads.partition)
        guards.lineage(dict(v=1, **S.binding_of(self.ro))).policy(reads.get('policy'), supported_versions=(2,))
        for key in keys:
            guards.row(key, reads.get(key))
        snap = self.source.snapshot(raw, body, reads, guards)
        require(not guards.success, D.REFUSED_AUTH, 'async source may only compare')
        require(type(snap) is AsyncSnapshot, D.REFUSED_AUTH, 'async snapshot required')
        require(snap.binding_bytes == cbor.encode(S.binding_of(self.ro)), D.WRONG_RUN)
        for name in ('head_cid', 'source_vector_cid', 'dependency_vector_cid', 'policy_cid',
                     'capability_limits_cid'):
            require(ids.is_cid(getattr(snap, name)), D.REFUSED_DIGEST, name)
        require(snap.policy_cid == ids.cid(reads.get('policy').value) and
                snap.capability_limits_cid == self.ro['capability_limits'], D.REFUSED_POLICY)
        for name in ('frag', 'version', 'base_version', 'head_version', 'deadline_unix_ms'):
            require(uint(getattr(snap, name)), D.RECORD_REJECTED, name)
        require(uint(snap.incarnation, positive=True) and uint(snap.actual_tokens, positive=True),
                D.RECORD_REJECTED)
        require(type(snap.participant_pubkey) is bytes and len(snap.participant_pubkey) == 32
                and ids.participant_id(snap.participant_pubkey) == snap.participant_id, D.REFUSED_AUTH)
        envelope.verify('trunk-contribution', raw, snap.participant_pubkey)
        for name in ('participant_id', 'incarnation', 'frag', 'version', 'base_version', 'grant_id', 'actual_tokens'):
            require(body[name] == getattr(snap, name), D.REFUSED_BINDING, 'async ' + name)
        require(ids.is_hex32(snap.grant_id) and snap.version > snap.head_version, D.REFUSED_BINDING)
        require(snap.packet_digest == ids.sha256(raw), D.REFUSED_DIGEST)
        require(all(type(getattr(snap, n)) is bytes and len(getattr(snap, n)) == 32
                    for n in ('base_digest', 'state_digest')), D.REFUSED_DIGEST)
        require(type(snap.consumed_vector) is bytes, D.RECORD_REJECTED)
        E.vector(cbor.decode(snap.consumed_vector))
        require(type(snap.stream_id) is str and snap.stream_id, D.RECORD_REJECTED)
        require(now_ms <= snap.deadline_unix_ms, D.REFUSED_DEADLINE)
        return productive_stamp(self.ro, raw, body, snap, self.fetch_blob), guards

    @staticmethod
    def _conjoin(tx, guards):
        require(isinstance(tx, T.Txn) and tx.p == guards.p, D.REFUSED_BINDING)
        require(not guards.success, D.REFUSED_AUTH)
        # Invoke the public policy builder on the caller too. A diagnostic flag
        # alone is never proof that Q was compared in the final transaction.
        policy_compares = [c for c in guards.compares if c.key == tx.p.key('policy')]
        require(policy_compares, D.REFUSED_POLICY)
        tx.compares[:] = list(dict.fromkeys(tx.compares))
        for compare in guards.compares:
            if compare not in tx.compares:
                tx.compares.append(compare)
        tx.guarded.extend(k for k in guards.guarded if k not in tx.guarded)

    def authenticate(self, raw, *, tx, reads, now_ms):
        result, guards = self._evaluate(raw, reads, now_ms)
        tx.policy(reads.get('policy'), supported_versions=(2,))
        self._conjoin(tx, guards)
        return result

    def require_install(self, acceptance, *, tx, reads, now_ms, state_digest,
                        prior_consumed_vector, new_consumed_vector):
        """I preflight only. I still owns exact installation/two-copy/same-CAS.

        Reauthenticate the same packet at the exact accepted source/state;
        age-zero-factor evidence remains accountable but cannot install. The
        caller passes canonical vector bytes, and applies only after ALL
        existing I proof, receipt and state guards have succeeded.
        """
        require(type(acceptance) is AsyncAcceptance, D.REFUSED_AUTH)
        current, guards = self._evaluate(acceptance.raw, reads, now_ms)
        require(current == acceptance, D.REFUSED_PREDECESSOR, 'async install cut changed')
        require(current.stamp.staleness <= async_policy(self.ro)['staleness_bound_rounds'],
                D.REFUSED_PREDECESSOR, 'async install outside evidence window')
        snap = current.stamp.snapshot
        require(state_digest == snap.state_digest and prior_consumed_vector == snap.consumed_vector,
                D.REFUSED_PREDECESSOR, 'async install state/vector differs')
        prior = E.vector(cbor.decode(prior_consumed_vector))
        new = E.vector(cbor.decode(new_consumed_vector))
        sequence = current.identity[2]
        require(prior.get(snap.stream_id, 0) < sequence, D.REFUSED_REPLAY, 'async evidence already consumed')
        require(prior.get(snap.stream_id, 0) + 1 == sequence, D.REFUSED_PREDECESSOR, 'async prefix gap')
        require(new == {**prior, snap.stream_id: sequence}, D.REFUSED_BINDING,
                'async consumed vector must advance exactly this accepted stream')
        tx.policy(reads.get('policy'), supported_versions=(2,))
        self._conjoin(tx, guards)
        return current

    def require_install_batch(self, acceptances, *, tx, reads, now_ms, state_digest,
                              prior_consumed_vector, new_consumed_vector, install_source):
        """Port the schema-owned contiguous prefix descriptor into I's CAS.

        source.conjoin_install authenticates the exact original descriptor and
        pins its local T58 source/cursor. No unsigned descriptor enables I.
        """
        require(type(acceptances) is tuple and bool(acceptances)
                and all(type(a) is AsyncAcceptance for a in acceptances), D.REFUSED_AUTH)
        require(callable(getattr(self.source, 'conjoin_install', None)), D.MISSING_FIELD)
        value = S.ASYNC_INSTALL_SOURCE.decode(install_source)
        guards = T.Txn(reads.partition)
        require(self.source.conjoin_install(guards, reads, install_source) is None and not guards.success,
                D.REFUSED_AUTH)
        packets = {}
        for acceptance in acceptances:
            current, pins = self._evaluate(acceptance.raw, reads, now_ms)
            require(current == acceptance, D.REFUSED_PREDECESSOR)
            snap = current.stamp.snapshot
            require(current.stamp.staleness <= self.policy['staleness_bound_rounds'], D.REFUSED_PREDECESSOR)
            require((value['head_cid'], value['policy_cid'], value['state_digest'],
                     value['original_deadline_unix_ms']) == (snap.head_cid, snap.policy_cid,
                     state_digest, snap.deadline_unix_ms) and state_digest == snap.state_digest
                    and prior_consumed_vector == snap.consumed_vector
                    and S.binding_of(value) == S.binding_of(self.ro), D.REFUSED_BINDING)
            cid = ids.cid(acceptance.raw)
            require(cid not in packets, D.REFUSED_DUPLICATE)
            packets[cid] = (snap.stream_id, current.identity[2])
            for compare in pins.compares:
                if compare not in guards.compares:
                    guards.compares.append(compare)
            guards.guarded.extend(k for k in pins.guarded if k not in guards.guarded)
        S.validate_install_sources(value, before=prior_consumed_vector, after=new_consumed_vector,
                                   packet_sequences=packets, now_ms=now_ms)
        require(set(packets) == {cid for row in value['streams'] for cid in row['packet_cids']}, D.REFUSED_BINDING)
        tx.policy(reads.get('policy'), supported_versions=(2,))
        self._conjoin(tx, guards)
        return acceptances
