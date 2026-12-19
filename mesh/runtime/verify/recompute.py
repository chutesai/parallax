"""Recompute one authorized grant or fold on the real CPU trainer seam.

The caller supplies the model-specific kernels and authenticated evidence, not
an expected verdict callback. No R3 implementation or alternate fold is used.
"""
from dataclasses import dataclass
import hashlib

from mesh.control.services.verifier import agreement_check, require, verification_policy, rational_sample
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor
from mesh.wire.status import DynError,DynStatus as D


def deterministic_compare(expected, actual):
    require(type(expected) is bytes and type(actual) is bytes, D.RECORD_REJECTED)
    return D.OK if expected == actual else D.REFUSED_DIGEST


@dataclass(frozen=True)
class RecomputedGrant:
    contribution_digest: bytes
    vector: tuple
    match: bool


class TrustedVerifier:
    """Retained in-process fixture seam; production uses IsolatedCpuWorker.

    This legacy API has no authenticated snapshot/qualification boundary and its
    return value must never authorize publication, installation or ejection.
    """
    def __init__(self, identity, run_object, *, trainer_factory, compute_grant, fold):
        self.policy = verification_policy(run_object)
        require(identity in self.policy['trusted_verifiers'], D.REFUSED_AUTH)
        require(callable(trainer_factory) and callable(compute_grant) and callable(fold), D.REFUSED_POLICY)
        self.factory,self.compute,self.fold = trainer_factory,compute_grant,fold
        self.limit = run_object['limits']['max_value_bytes']

    def _trainer(self):
        trainer = self.factory()
        runtimes = getattr(trainer,'runtimes', ())
        require(bool(runtimes) and all(r.state.device.type == 'cpu' for r in runtimes),
                D.REFUSED_POLICY, 'spot worker requires a CPU trainer')
        return trainer

    def recompute_grant(self, grant, original):
        """Model kernel returns canonical contribution bytes and numeric vector."""
        raw,vector = self.compute(self._trainer(),grant)
        require(type(raw) is bytes and len(raw) <= self.limit, D.REFUSED_LIMIT)
        try:
            cbor.check(raw)
        except cbor.CanonicalError as exc:
            raise DynError(D[exc.status],str(exc)) from exc
        require(isinstance(vector,(list,tuple)) and 0 < len(vector) <= self.limit, D.REFUSED_LIMIT)
        return RecomputedGrant(hashlib.sha256(raw).digest(),tuple(vector),
                               agreement_check(original,vector,self.policy))

    def recompute_fold(self, evidence, expected):
        """Compare THE I BlockInstallState digest, including ordered rank digests."""
        require(isinstance(expected,BlockInstallState), D.RECORD_REJECTED)
        actual = self.fold(self._trainer(),evidence)
        require(isinstance(actual,BlockInstallState), D.RECORD_REJECTED)
        same = (actual.geometry == expected.geometry and actual.block == expected.block
                and actual.state_digest == expected.state_digest
                and actual.rank_digests() == expected.rank_digests())
        return D.OK if same else D.REFUSED_DIGEST


class CpuTrainerBackend:
    """Model adapter used only inside a fresh CPU worker process.

    restore(trainer, accepted_state_bytes) must use the backend's existing full
    state codec, including optimizer/router/counters/lineage. compute receives
    only immutable range/evidence bytes, never an expected vector or verdict.
    Backendmount/LT provide the actual Spark/MLX codec and kernel bindings.
    """
    def __init__(self, *, trainer_factory, restore, compute):
        require(all(callable(x) for x in (trainer_factory, restore, compute)), D.MISSING_FIELD)
        self.factory, self.restore, self.compute = trainer_factory, restore, compute

    @staticmethod
    def _cpu(trainer):
        runtimes = getattr(trainer, 'runtimes', ())
        require(bool(runtimes) and all(r.state.device.type == 'cpu' for r in runtimes),
                D.REFUSED_POLICY, 'isolated backend requires CPU runtimes')

    def recompute(self, work, *, limit):
        trainer = self.factory()
        self._cpu(trainer)
        self.restore(trainer, work.accepted_state)
        self._cpu(trainer)
        raw, vector = self.compute(trainer, work.original_range, work.evidence)
        self._cpu(trainer)
        require(type(raw) is bytes and 0 < len(raw) <= limit, D.REFUSED_LIMIT)
        cbor.check(raw)
        require(isinstance(vector, (list, tuple)) and 0 < len(vector) <= limit, D.REFUSED_LIMIT)
        # Exact rational samples use the sole shared CBOR encoder. Values outside
        # its integer profile refuse rather than silently round evidence.
        samples = [rational_sample(x) for x in vector]
        return raw, [[x.numerator, x.denominator] for x in samples]
