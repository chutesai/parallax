"""Local backend seam; supervisor owns authentication, grants, signing and I/O."""
from dataclasses import dataclass, replace
import threading
import time
from typing import Protocol, runtime_checkable

from mesh.node_supervisor.benchmark import Progress
from mesh.runtime.fleet_formats.adapters import Contribution
from mesh.runtime.fleet_formats.tensors import require
from mesh.wire import ids

from .batches import DocumentBatch
from .state import BackendSchema, LearnerState, capture_experts


class StepCancelled(Exception):
    """A cooperative evaluation boundary cancelled before learner commit."""


@dataclass(frozen=True)
class GradientResult:
    loss: float
    gradients: object
    router_targets: object


@dataclass(frozen=True)
class StepResult:
    status: str
    steps: int
    actual_tokens: int
    total_tokens: int
    loss: float | None = None
    batch_id: int | None = None
    parts: tuple = ()


@runtime_checkable
class TrainingBackend(Protocol):
    def step(self) -> StepResult: ...
    def checkpoint(self) -> bytes: ...
    def capture_state(self) -> LearnerState: ...
    def capture_numerical(self) -> tuple: ...
    def install_state(self, raw, *, schema, expected_digest) -> bytes: ...
    def request_cancel(self, fence_id: str) -> None: ...
    def request_drain(self, fence_id: str) -> None: ...
    def progress(self) -> Progress: ...
    def health(self) -> dict: ...
    def capability_report(self) -> dict: ...


class MLXM5Backend:
    """One serialized learner, transactional step, explicit recipe dependency.

    engine.gradients(state, documents, *, boundary) must leave state unchanged.
    recipe.apply(state, result, *, boundary) returns a NEW complete LearnerState
    with updated optimizer/router state. This intentionally has no default
    research AdamW: lane mlx binds the frozen main optimizer/codec recipe.
    The provider implements FleetStream.pull/note_trained/stop. documents(batch)
    supplies independently bound document metadata (missing in TokenBatch).

    Cancellation discards unfinished gradients/updates. Drain completes the
    in-flight batch before abandoning the rest of the grant. No kernel is
    preempted mid-launch; native evaluation boundaries are cooperative points.
    """
    def __init__(self, *, schema, state, provider, identity, documents, engine, recipe,
                 execution_profile, on_progress=None, on_health=None, clock=time.monotonic_ns):
        require(type(schema) is BackendSchema and type(state) is LearnerState, 'pinned schema/state required')
        require(execution_profile in ('cpu', 'sim', 'native'), 'explicit execution profile required')
        require(getattr(engine, 'execution_profile', None) == execution_profile and
                getattr(recipe, 'execution_profile', None) == execution_profile, 'engine/recipe profile mismatch')
        require(callable(documents) and callable(engine.gradients) and callable(recipe.apply), 'backend bindings absent')
        identity.validate()
        if execution_profile == 'native':
            from . import frozen
            opt = bool(schema.config.get('optimized_recipe', False))
            valid_shapes = frozen.OPTIMIZED_SHAPES if opt else (frozen.SHAPE,)
            require(identity == type(identity).production() and schema.config.get('shape_id') in valid_shapes,
                    'native launch must bind approved target and sequence')
            require(schema.config.get('recipe_id') == recipe.recipe_id, 'native recipe binding differs')
        state.validate(schema)
        self.schema, self._state = schema, state.snapshot()
        self.provider, self.identity, self.documents = provider, identity, documents
        self.engine, self.recipe, self.execution_profile = engine, recipe, execution_profile
        self._clock, self._started = clock, clock()
        self._lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self._cancel, self._drain = threading.Event(), threading.Event()
        self._stop_request = None
        self._stopped = False
        self._step_active = False
        self._fault = None
        self._phase = 'idle'
        self._last_boundary = self._started
        self._on_progress, self._on_health = on_progress, on_health
        self._callback_errors = 0

    @classmethod
    def from_checkpoint(cls, raw, *, schema, expected_digest, **kwargs):
        return cls(schema=schema, state=LearnerState.from_bytes(raw, schema, expected_digest=expected_digest), **kwargs)

    def _notify(self):
        for callback, value in ((self._on_progress, self.progress()), (self._on_health, self.health())):
            if callback is not None:
                try:
                    callback(value)
                except Exception:
                    # Telemetry cannot roll back an already committed learner or
                    # cause the same batch to be optimized a second time.
                    self._callback_errors += 1

    def _boundary(self, phase='compute'):
        self._phase, self._last_boundary = phase, self._clock()
        self._notify()
        if self._cancel.is_set():
            raise StepCancelled()

    def _request_stop(self, fence_id, reason):
        require(ids.is_hex32(fence_id), 'committed fence identity required')
        with self._stop_lock:
            require(self._stop_request is None or self._stop_request[0] == fence_id, 'stop fence changed')
            if self._stop_request is None or reason == 'cancel':
                self._stop_request = (fence_id, reason)
            (self._cancel if reason == 'cancel' else self._drain).set()

    def request_cancel(self, fence_id):
        self._request_stop(fence_id, 'cancel')

    def request_drain(self, fence_id):
        self._request_stop(fence_id, 'drain')

    def _settle_stop(self):
        if not self._stopped:
            fence_id, reason = self._stop_request
            self._phase = 'stopping'
            self.provider.stop(fence_id, reason=reason)
            self._stopped = True
            self._phase = reason + 'ed' if reason == 'drain' else 'cancelled'
            self._notify()

    def step(self):
        with self._lock:
            require(not self._step_active, 'reentrant training step refused')
            self._step_active = True
            try:
                return self._step_once()
            finally:
                self._step_active = False

    def _step_once(self):
        with self._lock:
            if self._cancel.is_set() or self._drain.is_set():
                self._settle_stop()
                return self._result(self._phase)
            require(self._fault is None, 'backend fault latched; reconcile checkpoint and grant provider')
            try:
                self._boundary('pull')
                if self._drain.is_set():
                    self._settle_stop()
                    return self._result(self._phase)
                batch = self.provider.pull()
                if batch is None:
                    if self._cancel.is_set() or self._drain.is_set():
                        self._settle_stop()
                        return self._result(self._phase)
                    self._phase = 'idle'
                    return self._result('idle')
                docs = DocumentBatch(batch, self.documents(batch))
                docs.convert(self.identity)
                self._boundary('forward')
                if batch.actual_tokens:
                    original = self._state.snapshot()
                    gradient = self.engine.gradients(original, docs, boundary=self._boundary)
                    candidate = self.recipe.apply(original, gradient, boundary=self._boundary)
                    require(type(candidate) is LearnerState, 'recipe must return complete state')
                    # Only this boundary advances productive counters.
                    candidate = replace(candidate, steps=self._state.steps + 1,
                        productive_tokens=self._state.productive_tokens + batch.actual_tokens,
                        input_tokens=self._state.input_tokens + batch.input_tokens)
                    candidate.validate(self.schema)
                else:
                    gradient = None
                    candidate = replace(self._state, input_tokens=self._state.input_tokens + batch.input_tokens)
                # Stop requests linearize against the learner commit. A cancel
                # arriving after this point applies to the next batch; this
                # batch must still be counted and completed exactly once.
                self._boundary('precommit')
                with self._stop_lock:
                    if self._cancel.is_set():
                        raise StepCancelled()
                    self._state = candidate.snapshot()
                self._phase = 'account'
                self.provider.note_trained(batch)
                self._phase, self._last_boundary = 'idle', self._clock()
                self._notify()
                result = self._result('trained' if batch.actual_tokens else 'masked', batch, gradient)
                if self._cancel.is_set() or self._drain.is_set():
                    self._settle_stop()
                return result
            except StepCancelled:
                self._settle_stop()
                return self._result('cancelled')
            except Exception as exc:
                if self._phase == 'stopping':
                    # FleetStream retains ambiguous Abandon/Complete identity.
                    # Retry stop on the next call, without another pull/step.
                    self._notify()
                    raise
                self._fault = type(exc).__name__
                self._phase = 'fault'
                self._notify()
                raise

    def _result(self, status, batch=None, gradient=None):
        return StepResult(status, self._state.steps, batch.actual_tokens if batch else 0,
            self._state.productive_tokens, gradient.loss if gradient else None,
            batch.batch_id if batch else None, batch.parts if batch else ())

    def capture_state(self):
        with self._lock:
            return self._state.snapshot()

    def capture_numerical(self):
        with self._lock:
            return capture_experts(self._state, self.schema)

    def capture_contribution(self, *, encode, body, contribution_schema):
        """Existing trusted numerical encoder + canonical unsigned provenance.

        encode(expert_captures, state)->existing FHE/delta bytes; body(payload,
        state)->current _EF_CONTRIBUTION body. Supervisor signs and journals the
        result under its real grants/freeze/EF policy. No custom wire format.
        """
        with self._lock:
            state = self._state.snapshot()
            payload = encode(capture_experts(state, self.schema), state)
            require(type(payload) is bytes, 'existing codec must return immutable bytes')
            return Contribution.from_bytes(contribution_schema.encode(body(payload, state)), payload,
                                           schema=contribution_schema)

    def checkpoint(self):
        with self._lock:
            return self._state.to_bytes(self.schema)

    def install_state(self, raw, *, schema, expected_digest):
        """Preflight complete replacement before one atomic host-state swap.

        New versions/authority require a NEW independently pinned schema. The
        caller authorizes the cut and controls all-rank abort/readback/READY.
        The engine is stateless with respect to host snapshots; device caches
        must be keyed by snapshot, never authoritative mutable state.
        """
        require(type(schema) is BackendSchema, 'independent target schema required')
        candidate = LearnerState.from_bytes(raw, schema, expected_digest=expected_digest)
        with self._lock:
            require(not self._step_active, 'state install requires a step safe point')
            require(not self._stopped and self._fault is None, 'stopped/faulted learner requires a new session')
            require(self.schema.config == schema.config and self.schema.specs == schema.specs and
                    self.schema.parameters == schema.parameters and self.schema.warm_layout == schema.warm_layout and
                    self.schema.checksum is schema.checksum and self.schema.pair8_pack is schema.pair8_pack,
                    'install model/recipe/orientation/warm binding changed')
            require([replace(e, identity=replace(e.identity, base_version=0, scale_version=0,
                        head_epoch=0, anchor_sequence=0), checksum='') for e in self.schema.experts] ==
                    [replace(e, identity=replace(e.identity, base_version=0, scale_version=0,
                        head_epoch=0, anchor_sequence=0), checksum='') for e in schema.experts],
                    'install expert lineage/name/orientation mapping changed')
            require(candidate.to_bytes(schema) == raw, 'install readback differs')
            if hasattr(self.engine, 'with_schema'):
                self.engine = self.engine.with_schema(schema)
            self.schema, self._state = schema, candidate.snapshot()
            return ids.sha256(self._state.to_bytes(self.schema))

    def progress(self):
        return Progress(self._state.productive_tokens, max(1, self._clock() - self._started))

    def health(self):
        return dict(phase=self._phase, last_boundary_ns=self._last_boundary,
                    fault=self._fault, callback_errors=self._callback_errors, stopped=self._stopped,
                    stop_requested=self._stop_request[1] if self._stop_request else None)

    def capability_report(self):
        """Local declaration, never measured evidence or owner eligibility."""
        return dict(capacity_class='m5max-128' if self.execution_profile == 'native' else None,
            backend='mlx-metal' if self.execution_profile == 'native' else self.execution_profile,
            architecture='apple-m5-max' if self.execution_profile == 'native' else None,
            rank_count=1, execution_profile=self.execution_profile,
            shape_id=self.schema.config.get('shape_id'), owner_eligible=False,
            qualification='UNMEASURED', full_replica=None, residency=None,
            computed_cross_backend_bit_identity=False)
