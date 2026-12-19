"""C36: authenticated LR consumption at native accumulation safe points.

The participant owns serialization with the backend step/capture/install locks.
It must apply ``window.accumulation`` to the native gradient accumulator and
report each completed microstep, including whether its optimizer committed.
Counting calls to a backend that optimizes every batch is not accumulation.
This module creates neither an optimizer nor a policy/assignment authority.

Current class readers support authenticated recorded CPU/sim evidence only;
missing native qualifications/seals refuse. Returned receipts are read-side
facts, never hardware qualification or permission to publish a head. See the
owned tests/dyn/fin_lr/README.md for mounts and exact receiving-owner requests.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

from mesh.control import schema as S
from mesh.control.services.classes import TargetPolicyReader
from mesh.node_supervisor.benchmark import EvidenceBinding, Progress, ResidencyCapture
from mesh.node_supervisor.upgrade import AuthenticatedUpgradeSource, NativeSafePoint, UpgradeAgent
from mesh.runtime import capability
from mesh.runtime.dyn_ownership.standby import CandidateShadow
from mesh.runtime.fleet_proofs import CandidateInputs, candidate_preimage, candidate_proof_conjunct
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_BINDING, detail='LR input differs'):
    if not ok:
        raise DynError(status, detail)


def uint(value):
    return type(value) is int and 0 <= value <= cbor.UINT64_MAX


@dataclass(frozen=True)
class AccumulationReceipt:
    binding: EvidenceBinding
    accumulation: int
    actual_tokens: int
    before: Progress
    after: Progress
    sources: object


def consume_class_accumulation(class_id, actual_tokens: int, accumulation=None, *,
                               policy, before: Progress, after: Progress,
                               residency: ResidencyCapture) -> AccumulationReceipt:
    """HW-LR-ACCUM: legacy positional hints plus REQUIRED authenticated inputs.

    ``accumulation`` is an optional assertion, never a default or policy input.
    ``actual_tokens`` must equal the bound backend's productive progress delta.
    Counts of capacity, sealed/granted tokens or input/padding are not inputs.
    A bare three-integer call cannot qualify hardware. Zero-target batches can
    settle grants but contribute neither a microstep nor an optimizer update.
    """
    require(type(policy) is capability.ClassPolicy and policy.version == 2
            and type(policy.reader) is TargetPolicyReader, D.REFUSED_POLICY,
            'live authenticated v2 class policy required')
    # Deliberately call the live helper, never the captured policy.classes map.
    count = capability.accum_for(policy, class_id)
    require(uint(count) and count > 0, D.REFUSED_POLICY, 'positive authenticated accumulation required')
    require(accumulation is None or (uint(accumulation) and accumulation == count),
            D.REFUSED_POLICY, 'accumulation differs from authenticated policy')
    reader, subject = policy.reader, policy.reader.subject
    require(class_id == subject.capacity_class, D.REFUSED_BINDING, 'class differs from executing subject')
    require(type(before) is Progress and type(after) is Progress
            and type(residency) is ResidencyCapture, D.RECORD_REJECTED,
            'bound Progress and ResidencyCapture required')
    binding = before.binding
    require(type(binding) is EvidenceBinding and after.binding == binding
            and residency.binding == binding, D.REFUSED_BINDING, 'unbound or mixed backend measurements')
    binding.validate()
    expected = EvidenceBinding(**reader.cut.binding, shape_cid=subject.shape_cid,
        package_cid=ids.CID_PREFIX + subject.package_digest, participant_id=subject.participant_id,
        incarnation=subject.incarnation, node_pubkey=subject.node_pubkey,
        capacity_class=class_id, backend=subject.backend,
        architecture=capability.TARGET_ARCHITECTURES[class_id][1], execution_profile=policy.execution_profile)
    require(binding == expected, D.REFUSED_BINDING, 'measurement subject/run/shape/package differs')
    require(uint(actual_tokens) and all(uint(v) for p in (before, after) for v in (p.tokens, p.elapsed_ns)),
            D.RECORD_REJECTED, 'uint64 productive counters required')
    require(after.tokens - before.tokens == actual_tokens
            and after.elapsed_ns >= before.elapsed_ns
            and (actual_tokens == 0 or after.elapsed_ns > before.elapsed_ns),
            D.REFUSED_STATE, 'actual progress delta/time differs')
    row = reader.assess(class_id)  # Reauthenticates full evidence and the current cut.
    require(type(residency.residency) is capability.Residency and residency.full_replica is True
            and residency.residency_basis == 'disjoint-high-water'
            and residency.residency == row.residency, D.REFUSED_CAPACITY,
            'full-replica residency differs from authenticated class evidence')
    residency.residency.validate()
    sources = reader.sources()
    require(sources.closure.capability_limits_cid == policy.capability_limits, D.REFUSED_POLICY)
    return AccumulationReceipt(binding, count, actual_tokens, before, after, sources)


class AccumulationWindow:
    """Serial native microstep observer; no numerical implementation/fallback.

    Start only from an independently installed exact accumulation boundary.
    Refresh an accepted reader with the identical policy/binding as heads move.
    A new class-map/package needs an exact boundary and a new window. A bad
    post-step report latches failure; never retrain that work to repair telemetry.
    The last exact retry is idempotent and is still reauthenticated every time.
    """
    def __init__(self, policy, class_id, *, initial: Progress, residency: ResidencyCapture):
        self._lock = RLock()
        self.policy, self.class_id, self.residency = policy, class_id, residency
        self.progress = initial
        receipt = self._consume(0, initial, initial)
        self.binding, self.accumulation = receipt.binding, receipt.accumulation
        self.microsteps = self.boundaries = 0
        self.failed = False
        self._last = None

    def _consume(self, tokens, before, after):
        return consume_class_accumulation(self.class_id, tokens, policy=self.policy,
            before=before, after=after, residency=self.residency)

    @property
    def at_boundary(self):
        with self._lock:
            return not self.failed and self.microsteps == 0

    def check_progress(self):
        """Reauthenticate a partial window without pretending it is a safe point."""
        with self._lock:
            require(not self.failed, D.REFUSED_STATE, 'LR window failed')
            return self._consume(0, self.progress, self.progress)

    def check_boundary(self):
        with self._lock:
            require(self.at_boundary, D.REFUSED_STATE, 'healthy accumulation boundary required')
            return self.check_progress()

    def abort(self):
        """Native stop/revocation/fault invalidates every subsequent safe hook.

        The owner still cancels/drains its actual backend and reconciles its
        durable grants/checkpoint. This latch does not pretend to stop a rank.
        """
        with self._lock:
            self.failed = True

    def refresh_policy(self, policy):
        with self._lock:
            require(not self.failed, D.REFUSED_STATE, 'LR window failed')
            receipt = consume_class_accumulation(self.class_id, 0, policy=policy,
                before=self.progress, after=self.progress, residency=self.residency)
            require(receipt.binding == self.binding and receipt.accumulation == self.accumulation
                    and policy.capability_limits == self.policy.capability_limits,
                    D.REFUSED_POLICY, 'cannot change class schedule/package within a window')
            self.policy = policy

    def record(self, actual_tokens, *, before, after, optimizer_committed):
        with self._lock:
            require(not self.failed, D.REFUSED_STATE, 'LR window failed; reconcile exact checkpoint')
            # Reauthentication is read-only. An interrupted/unavailable reader
            # does not invalidate a previously recorded idempotent observation.
            try:
                receipt = self._consume(actual_tokens, before, after)
            except DynError as exc:
                if exc.status not in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                    self.failed = True
                raise
            try:
                require(type(optimizer_committed) is bool, D.RECORD_REJECTED)
                fingerprint = (before, after, actual_tokens, optimizer_committed)
                if self._last == fingerprint:
                    return receipt
                require(before == self.progress and after != before, D.REFUSED_PREDECESSOR,
                        'microstep is not the next bound progress sample')
                steps = self.microsteps + int(actual_tokens > 0)
                require(optimizer_committed == (steps == self.accumulation), D.REFUSED_STATE,
                        'native optimizer did not respect authenticated accumulation')
                self.microsteps = 0 if optimizer_committed else steps
                self.boundaries += int(optimizer_committed)
                self.progress, self._last = after, fingerprint
                return receipt
            except BaseException:
                self.failed = True
                raise


class _UpgradeHooks:
    def __init__(self, original, window, agent):
        self.original, self.window, self.agent = original, window, agent

    def __getattr__(self, name):
        return getattr(self.original, name)

    def snapshot(self, order):
        value = self.original.snapshot(order)
        require(type(value) is NativeSafePoint and value.actual_tokens == self.window.progress.tokens,
                D.REFUSED_STATE, 'upgrade snapshot resets or invents actual tokens')
        return value  # Native bytes remain opaque, including BF16 and all warm state.

    def replace(self, *args):
        self.window.check_boundary()
        require(self.agent.state['actual_tokens'] == self.window.progress.tokens,
                D.REFUSED_STATE, 'recovered replacement would lose productive progress')
        return self.original.replace(*args)


def upgrade_safe_point(window: AccumulationWindow, *, role, learner_arm=None, owner_arm=None):
    """Consume the real R2 agent; owner requires its separately mounted arm.

    The existing source/agent retain the exact signed order, package hash and
    version/clock boundary, full I/E drain receipts, original expiry, capacity,
    durable replacement identity and healthy rejoin/readback. Ambiguous launch
    stays ambiguous. Cancel through that same agent; rollback needs a signed
    successor order, never a local digest reversal or a fresh deadline.
    """
    require(type(window) is AccumulationWindow and role in ('learner', 'owner'), D.REFUSED_ROLE)
    agent = owner_arm if role == 'owner' else learner_arm
    require(type(agent) is UpgradeAgent and agent.role == role,
            D.REFUSED_STATE, 'explicit matching upgrade arm required')
    require(type(agent.source) is AuthenticatedUpgradeSource and agent.hooks is not None,
            D.RETRY_UNAVAILABLE, 'authenticated upgrade source/native hooks required')
    with window._lock:
        window.check_boundary()
        b, source = window.binding, agent.source
        require((agent.node_id, source.pid, source.inc, agent.rank_count) ==
                (b.participant_id, b.participant_id, b.incarnation, 1)
                and source.binding == window.policy.reader.cut.binding
                and S.RUN_OBJECTS.encode(source.run) == S.RUN_OBJECTS.encode(window.policy.reader.cut._run)
                and b.package_cid == ids.CID_PREFIX + source.current_digest(), D.REFUSED_BINDING,
                'upgrade and accumulation execute different subjects/policies/packages')
        original = agent.hooks
        agent.hooks = _UpgradeHooks(original, window, agent)
        try:
            return agent.step()
        finally:
            agent.hooks = original


@dataclass(frozen=True)
class ShadowReceipt:
    candidate: bytes
    signed_evidence: bytes
    verifier_digest: bytes


def consume_shadow_evidence(inputs, signed_evidence, *, verifier_digest):
    """Exact original R3 signature; no tolerant hash or postcommit observation.

    The authority consumer must compare these bytes and all mutable sources
    in its existing transaction. This read-side conjunct cannot authorize it.
    """
    return candidate_proof_conjunct(candidate_preimage(inputs), signed_evidence,
        inputs=inputs, verifier_digest=verifier_digest)


def shadow_safe_point(window: AccumulationWindow, shadow: CandidateShadow, *,
                      resolve_inputs, resolve_evidence, seed) -> ShadowReceipt:
    """Drive R3's real CandidateShadow over current authenticated original work.

    Callbacks must share the actual backend lock with capture/install/step.
    resolve_inputs authenticates the canonical cut/state/assignment/execution;
    resolve_evidence(inputs) returns the original signed evidence tuple. The
    existing proof module preserves independent pid/operator/ASN and explicit
    trusted/canonical policy. Any post-fold authority change freezes this
    shadow; no signed receipt from the old cut escapes for publication.
    """
    require(type(window) is AccumulationWindow and type(shadow) is CandidateShadow,
            D.REFUSED_STATE, 'real LR window and R3 shadow required')
    require(callable(resolve_inputs) and callable(resolve_evidence), D.RETRY_UNAVAILABLE)
    with window._lock:
        window.check_boundary()
        inputs = resolve_inputs()
        require(type(inputs) is CandidateInputs and inputs.kind == 'fold', D.REFUSED_POLICY)
        assignment = S.ASSIGNMENT_EVIDENCE.decode(inputs.assignment_bytes)
        source = cbor.decode(inputs.assignment_source_bytes)
        require(inputs.run_object_bytes == S.RUN_OBJECTS.encode(window.policy.reader.cut._run)
                and source['verifier_class'] == window.class_id
                and (assignment['verifier_pid'], assignment['verifier_inc']) ==
                (window.binding.participant_id, window.binding.incarnation), D.REFUSED_BINDING,
                'shadow does not execute under the authenticated class/subject/policy')
        expected = candidate_preimage(inputs)
        evidence = resolve_evidence(inputs)
        require(type(evidence) is tuple and all(type(raw) is bytes for raw in evidence)
                and [ids.cid(raw) for raw in evidence] == cbor.decode(inputs.evidence_bytes),
                D.REFUSED_DIGEST, 'original shadow evidence differs, including on retry')
        raw = shadow.intake(inputs, evidence, seed=seed)
        try:
            window.check_boundary()
            fresh = resolve_inputs()
            require(candidate_preimage(fresh) == expected, D.HEAD_STALE,
                    'shadow authority/candidate changed during fold')
            consume_shadow_evidence(fresh, raw, verifier_digest=ids.sha256(raw))
        except BaseException as exc:
            shadow.failed = True
            for cleanup, args in ((shadow.freeze, (inputs, exc)),
                                  (shadow.trusted_recompute, (inputs, evidence))):
                try:
                    cleanup(*args)
                except BaseException as cleanup_error:
                    exc.add_note('shadow cleanup failed: ' + type(cleanup_error).__name__)
            raise
        return ShadowReceipt(expected, raw, ids.sha256(raw))


def hardware_argv(class_id, shape='fine3_f7168_k10', role='learner', *, rank=1, optimized_recipe=False):
    """HW-LR-ACCUM device-free adapter. It confers no execution/qualification."""
    valid_shape = shape in S.OPTIMIZED_PRODUCTION_SHAPES if optimized_recipe else shape == 'fine3_f7168_k10'
    require(type(class_id) is str and class_id in capability.TARGET_ARCHITECTURES
            and valid_shape and role in ('learner', 'owner')
            and type(rank) is int and rank == 1, D.REFUSED_POLICY, 'exact target/class/rank required')
    import sys
    return [sys.executable, '-m', 'mesh.runtime.fleet_lr', '--class-id', class_id,
            '--shape', shape, '--role', role, '--rank', str(rank)]


def main(argv=None):
    """An unmounted command is incomplete, including on a target host."""
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--class-id', required=True)
    parser.add_argument('--shape', default='fine3_f7168_k10')
    parser.add_argument('--role', default='learner')
    parser.add_argument('--rank', type=int, default=1)
    args = parser.parse_args(argv)
    hardware_argv(args.class_id, args.shape, args.role, rank=args.rank)
    print(json.dumps(dict(status='RETRY_UNAVAILABLE', acceptance_pass=False,
        reason='backendmount/hwbind must supply and CALL authenticated policy, native microsteps, '
               'bound Progress/ResidencyCapture, upgrade arms and R3 shadow hooks; needs seal')))
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
