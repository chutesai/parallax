"""Asynchronous freeze-accumulate-apply state for canonical parameter families."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction

import torch

from mesh.runtime.deferred_transport import DeferredTransport


@dataclass
class CanonicalConsensusResult:
    sequence_id: int
    source_epoch: int
    source_step: int
    first_logical_step: int
    event_count: int
    activation_step: int
    mean_gradients: dict[str, torch.Tensor]
    payload_bytes: int
    metrics: dict[str, float | int | str]
    ready_event: torch.cuda.Event | None = None


Reducer = Callable[
    [dict[str, torch.Tensor], int, int, int],
    tuple[dict[str, torch.Tensor], int, dict[str, float | int | str]],
]
Replay = Callable[[str, torch.nn.Parameter, torch.Tensor, tuple[int, ...]], None]


@dataclass(frozen=True)
class CanonicalAsyncSet:
    """N's T-25 input after T-24 authentication AND the single T2 screen.

    Zero terminal weights retain their accepted entry and original packet.
    Backends sum screened_vectors with weights; payloads are retained original
    bytes for provenance, never an alternative unscreened accumulation path.
    N still checks live contributors, verifier proofs, receipts and replay
    occupancy in its own commit. This object is not a canonical-version proof.
    """
    packets: tuple[bytes, ...]
    payloads: tuple[bytes, ...]
    screened_vectors: tuple[tuple, ...]
    accepted_entries: bytes
    weights: tuple[int, ...]
    decisions: bytes
    provenance: tuple


@dataclass(frozen=True)
class FaaAsyncStamp:
    name: str
    head_cid: bytes
    policy_cid: bytes
    admission_source: object
    canonical_source: object
    work_source: object
    base_version: int
    head_version: int
    staleness: int
    deadline: float
    read_deadline: float


@dataclass(frozen=True)
class FaaAsyncAdmission:
    """N's retained T-24 evidence, read from a real accepted source closure.

    Reads cannot substitute for N's T-24 work validation or T-25 same-CAS
    import/live-auth/receipt checks. An unexported or unmounted source refuses.
    raw is the unique retained admission, packet is the numerical blob. Equal
    numerical bytes from different participants are distinct admissions.
    """
    raw: bytes
    packet: bytes
    stamp: FaaAsyncStamp
    staleness: Fraction

    @property
    def identity(self):
        from mesh.control import schema as S
        a = S.FAA_ADMISSION_V2.decode(self.raw)
        return a['contributor_pid'], a['contributor_inc'], a['seq']

    @property
    def actual_tokens(self):
        from mesh.control import schema as S
        return S.FAA_ADMISSION_V2.decode(self.raw)['actual_tokens']

    def accepted_entry(self):
        from mesh.wire import ids
        pid, inc, seq = self.identity
        return dict(participant_id=pid, incarnation=inc, seq=seq, packet_digest=ids.sha256(self.packet))

    @classmethod
    def from_cut(cls, cut, *, name, participant_id, incarnation, sequence, work_key, deadline):
        from mesh.control import schema as S
        from mesh.runtime.async_contrib import async_policy, sealed_staleness_weight, version_delta
        from mesh.runtime.committed_reads import CommittedReadCut
        from mesh.runtime.fleet_async import require
        from mesh.wire import cbor, ids
        from mesh.wire.status import DynStatus as D

        require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
        require(type(deadline) in (int, float) and time.monotonic() < deadline < float('inf'),
                D.REFUSED_DEADLINE, 'original operation deadline required')
        require(name in S.FAA_NAMES and ids.is_hex64(participant_id)
                and type(incarnation) is int and incarnation > 0 and type(sequence) is int and sequence > 0,
                D.RECORD_REJECTED)
        require(cut._run['v'] == 2, D.REFUSED_POLICY)
        policy = async_policy(cut._run)
        current = cut.record('services', 'faa/' + name, S.FAA_RECORD_V2)
        row = cut.record('services', S.rest('faa-admit', name, participant_id, incarnation, sequence), S.FAA_ADMISSION_V2)
        a, head = row.value, current.value
        require(S.binding_of(a) == S.binding_of(head) == cut.binding, D.WRONG_RUN)
        require((a['name'], a['contributor_pid'], a['contributor_inc'], a['seq']) ==
                (name, participant_id, incarnation, sequence) and head['name'] == name
                and head['settlement'] == 'canonical', D.REFUSED_BINDING)
        work_raw = cut.blob(a['work_cid'])
        require(ids.sha256(work_raw) == a['work_digest'], D.REFUSED_DIGEST)
        work = S.PRODUCTIVE_WORK_EVIDENCES.decode(work_raw)
        require(type(work_key) is str and work_key.startswith('productive-work/'), D.REFUSED_BINDING)
        imported = cut.record('services', work_key, S.PRODUCTIVE_WORK_EVIDENCES)
        require(imported.raw == work_raw, D.REFUSED_RECEIPT, 'FAA work import differs from retained admission')
        _faa_work_binding(a, work, policy_cid=cut._head['policy_cid'], binding=cut.binding)
        # Blob hashes are necessary but insufficient: require the full retained
        # dependency closure exported by schema/guardfinish, not a cache hit.
        deps = cbor.decode(cut.blob(work['dependencies']))
        S.dependency_vector_bytes(deps)
        declared = {(d['cid'], d['record']) for d in cut._dependencies}
        required = {(d['cid'], d['record']) for d in deps}
        from mesh.control.native_faa_paging import accepted_work
        if accepted_work(cut._run):
            from mesh.runtime.native_faa_work_pages import INDEX, PAGE, read_packet
            from mesh.runtime.native_faa_work_source import certificate
            services = {k: v for (d, p, k), v in cut._rows.items() if (d,p) == ('services','0')}
            cert, bound, _ = certificate(cut._run, services, work['work_id'].hex())
            index = cbor.decode(cert['index'])
            require(bound == work and (ids.cid(cert['index']), INDEX) in declared and
                    all((cid, PAGE) in declared for cid in index['source_pages']) and
                    (a['packet_cid'], 'faa-packet-data') in required, D.REFUSED_RECEIPT)
            def boundary():
                cut._check_current()
                require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
            raw = read_packet(index, cut._run, cut.blob, boundary=boundary)
            required.remove((a['packet_cid'], 'faa-packet-data'))
        else:
            raw = cut.blob(a['packet_cid'])
        require(ids.cid(raw) == a['packet_cid'] and ids.sha256(raw) == a['packet_digest'], D.REFUSED_DIGEST)
        require({(a['work_cid'], 'productive-work-evidence'),
                 (work['dependencies'], 'source-dependency-vector')} <= declared and required <= declared,
                D.REFUSED_RECEIPT)
        for cid, _ in required:
            cut.blob(cid)
        age = version_delta(a['base_version'], head['version'])
        factor = sealed_staleness_weight(age, a['base_version'], head['version'], policy)
        cut._check_current()
        return cls(row.raw, raw, FaaAsyncStamp(name, cut.head_cid, cut._head['policy_cid'], row.proof,
            current.proof, imported.proof, a['base_version'], head['version'], age,
            deadline, cut.budget.deadline), factor)


def _faa_work_binding(admission, work, *, policy_cid, binding):
    """Pure conjunct after source authentication; never a work-proof issuer."""
    from mesh.control import schema as S
    from mesh.runtime.fleet_async import require
    from mesh.wire.status import DynStatus as D
    S.FAA_ADMISSION_V2.validate(admission)
    S.PRODUCTIVE_WORK_EVIDENCES.validate(work)
    require(S.binding_of(work) == S.binding_of(admission) == binding, D.WRONG_RUN)
    require((work['name'], work['participant_id'], work['incarnation'], work['seq'], work['base_version'],
             work['rng_context'], work['payload_cid'], work['payload_digest'], work['policy_cid']) ==
            (admission['name'], admission['contributor_pid'], admission['contributor_inc'], admission['seq'],
             admission['base_version'], admission['rng_context'], admission['packet_cid'],
             admission['packet_digest'], policy_cid), D.REFUSED_BINDING)
    require(work['work_class'] == 'training' and
            work['productive_unmasked_tokens'] == admission['actual_tokens'], D.REFUSED_BINDING,
            'FAA verification/input-token telemetry is not productive training')


def canonical_async_set(screened, acceptances) -> CanonicalAsyncSet:
    """Use T2's canonical filtered set/weights, with no backend reflooring.

    acceptances is the original T-24 T5 evidence, including packets later
    excluded by T2. Every included packet must match that evidence exactly.
    T-25 persists accepted/excluded decisions and consumes only included rows.
    """
    from mesh.runtime.fleet_async import AsyncAcceptance, require, uint
    from mesh.runtime.fleet_screen import ScreenResult
    from mesh.control import schema as S
    from mesh.wire import cbor, ids
    from mesh.wire.status import DynStatus as D

    require(type(screened) is ScreenResult, D.REFUSED_AUTH)
    require(type(acceptances) is tuple and all(type(x) in (AsyncAcceptance, FaaAsyncAdmission) for x in acceptances), D.REFUSED_AUTH)
    require(len({type(x) for x in acceptances}) <= 1, D.REFUSED_BINDING, 'canonical families cannot mix')
    # Different FAA contributors can produce identical numerical bytes. Their
    # authenticated admission identities remain distinct.
    lookup = {(*x.identity, x.raw): x for x in acceptances}
    require(len(lookup) == len(acceptances), D.REFUSED_DUPLICATE)
    accepted, identities, provenance = [], set(), []
    cut_key = None
    for item in screened.accepted:
        view = item.contribution
        evidence = lookup.get((view.participant_id, view.incarnation, view.sequence, item.raw))
        require(evidence is not None, D.REFUSED_RECEIPT, 'canonical packet lacks async admission')
        require(type(evidence.staleness) is Fraction, D.REFUSED_BINDING)
        if type(evidence) is AsyncAcceptance:
            from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
            from mesh.wire import envelope
            body = CONTRIBUTION.decode(envelope.open_envelope(evidence.raw)['body'])
            require(ids.sha256(view.payload) == body['payload_digest']
                    and ids.cid(view.payload) == body['payload_cid'], D.REFUSED_DIGEST,
                    'screen payload differs from authenticated contribution')
            s = evidence.stamp.snapshot
            current_cut = (s.head_cid, s.policy_cid, s.source_vector_cid, s.dependency_vector_cid,
                           s.frag, s.version, s.head_version, s.deadline_unix_ms)
        else:
            require(view.payload == evidence.packet, D.REFUSED_DIGEST,
                    'screen payload differs from retained FAA packet')
            admission = S.FAA_ADMISSION_V2.decode(evidence.raw)
            require(ids.sha256(view.payload) == admission['packet_digest']
                    and ids.cid(view.payload) == admission['packet_cid'], D.REFUSED_DIGEST)
            s = evidence.stamp
            current_cut = (s.head_cid, s.policy_cid, s.name, s.canonical_source, s.head_version, s.read_deadline)
        require(cut_key is None or cut_key == current_cut, D.REFUSED_BINDING, 'canonical evidence cuts differ')
        cut_key = current_cut
        pid, inc, seq = evidence.identity
        require(type(view.staleness) is Fraction, D.REFUSED_BINDING)
        tokens = evidence.stamp.snapshot.actual_tokens if type(evidence) is AsyncAcceptance else evidence.actual_tokens
        require((view.participant_id, view.incarnation, view.sequence, view.actual_tokens, view.staleness) ==
                (pid, inc, seq, tokens, evidence.staleness), D.REFUSED_BINDING)
        require(not any((p, i) == (pid, inc) for p, i, _ in identities), D.REFUSED_DUPLICATE)
        identities.add((pid, inc, seq))
        require(uint(item.weight), D.RECORD_REJECTED)
        require(evidence.staleness != 0 or item.weight == 0, D.REFUSED_BINDING)
        decisions = [d for d in screened.decisions if d.packet_digest == ids.sha256(item.raw)
                     and (d.participant_id, d.incarnation) == (pid, inc) and d.status == D.OK]
        require(len(decisions) == 1
                and (decisions[0].participant_id, decisions[0].incarnation, decisions[0].weight) ==
                (pid, inc, item.weight), D.REFUSED_BINDING)
        accepted.append(evidence.accepted_entry())
        provenance.append(evidence.stamp)
    require([(item.contribution.participant_id, item.contribution.incarnation, item.contribution.sequence)
             for item in screened.accepted] == sorted(identities),
            D.REFUSED_BINDING, 'canonical accepted order differs')
    require(sum(x.contribution.actual_tokens for x in screened.accepted) == screened.actual_tokens, D.REFUSED_BINDING)
    return CanonicalAsyncSet(tuple(x.raw for x in screened.accepted),
                             tuple(x.contribution.payload for x in screened.accepted),
                             tuple(x.clipped for x in screened.accepted), cbor.encode(accepted),
                             tuple(x.weight for x in screened.accepted), screened.canonical_decisions(),
                             tuple(provenance))


class AsyncCanonicalFAA:
    """Keep a parameter family frozen while its canonical gradient is in flight."""

    def __init__(
        self,
        channel: str,
        *,
        parameters: Mapping[str, torch.nn.Parameter],
        reducer: Reducer,
        replay: Replay,
        max_pending: int = 1,
        on_epoch_applied: Callable[[int], None] | None = None,
        executor: ThreadPoolExecutor | None = None,
        activation_slack_steps: int = 1,
        allow_stale_events_at_apply: bool = False,
        activation_boundary_wait_ms: float = 0.0,
    ) -> None:
        if not parameters:
            raise ValueError(f"canonical FAA channel {channel!r} has no parameters")
        self.channel = channel
        self.parameters = dict(parameters)
        self.reducer = reducer
        self.replay = replay
        self.on_epoch_applied = on_epoch_applied
        if activation_slack_steps < 1:
            raise ValueError("canonical FAA activation slack must be positive")
        self.activation_slack_steps = int(activation_slack_steps)
        self.allow_stale_events_at_apply = bool(allow_stale_events_at_apply)
        if activation_boundary_wait_ms < 0.0:
            raise ValueError(
                "canonical FAA activation-boundary wait must be nonnegative"
            )
        self.activation_boundary_wait_ms = float(activation_boundary_wait_ms)
        self.transport: DeferredTransport[CanonicalConsensusResult] = DeferredTransport(
            channel,
            max_pending=max_pending,
            executor=executor,
        )
        self.accumulators = {
            name: torch.zeros_like(parameter, dtype=torch.float32)
            for name, parameter in self.parameters.items()
        }
        self.active_count = 0
        self.first_active_step = 0
        self.epoch = 0
        self.submission_sequence = 0
        self._ready_result: CanonicalConsensusResult | None = None
        self._ready_observed_step = 0
        self._pending_activation_step = 0
        self._metrics: dict[str, float] = {
            "accumulated_events": 0.0,
            "submitted_epochs": 0.0,
            "applied_epochs": 0.0,
            "empty_grad_events": 0.0,
            "payload_bytes_actual": 0.0,
            "replayed_optimizer_events": 0.0,
            "stale_events_at_apply": 0.0,
            "mean_grad_norm": 0.0,
            "apply_ms": 0.0,
            "submit_snapshot_ms": 0.0,
            "apply_lag_steps": 0.0,
            "ready_boundary_wait_steps": 0.0,
            "activation_misses": 0.0,
            "activation_boundary_waits": 0.0,
            "activation_boundary_wait_ms": 0.0,
        }
        self.last_apply_metrics: dict[str, float | int | str] = {}

    @torch.no_grad()
    def accumulate(self, *, completed_step: int) -> None:
        """Capture this step's local gradients and remove them from private Adam."""

        if self.active_count == 0:
            self.first_active_step = int(completed_step)
        had_any = False
        for name, parameter in self.parameters.items():
            if parameter.grad is not None:
                self.accumulators[name].add_(parameter.grad.detach().float())
                had_any = True
            parameter.grad = None
        self.active_count += 1
        self._metrics["accumulated_events"] += 1.0
        if not had_any:
            self._metrics["empty_grad_events"] += 1.0

    def submit(
        self,
        *,
        completed_step: int,
        deadline_step: int,
        payload_bytes_estimate: int = 0,
        metadata: Mapping[str, object] | None = None,
    ) -> bool:
        """Submit the active epoch; false means carry it without blocking."""

        if (
            self.active_count <= 0
            or self.transport.pending_count
            # A polled-but-not-yet-activated epoch still owns the lane
            # (agent burn-down find, 2026-08-23): without this guard --
            # which the QB and load-price siblings kept -- a due submit
            # past the poll accepted the CURRENT epoch, the held epoch's
            # apply then clobbered the new watermark, and the second
            # window's gradients were silently stale_rejected. Reachable
            # only at activation slack >= 2; restored to match the
            # pre-redesign submission_pending contract.
            or self._pending_activation_step
        ):
            return False
        started = time.perf_counter()
        local_sums = {name: value.clone() for name, value in self.accumulators.items()}
        snapshot_event = None
        snapshot_device = next(iter(local_sums.values())).device
        if snapshot_device.type == "cuda":
            snapshot_event = torch.cuda.Event()
            snapshot_event.record(torch.cuda.current_stream(snapshot_device))
        event_count = int(self.active_count)
        first_logical_step = int(self.first_active_step)
        source_epoch = int(self.epoch)
        sequence_id = int(self.submission_sequence) + 1
        activation_step = int(completed_step) + self.activation_slack_steps
        for accumulator in self.accumulators.values():
            accumulator.zero_()
        self.active_count = 0
        self.first_active_step = 0
        snapshot_ms = (time.perf_counter() - started) * 1000.0
        self._metrics["submit_snapshot_ms"] += snapshot_ms

        def run() -> CanonicalConsensusResult:
            # Worker-thread CUDA (event wait, reducer kernels on device
            # accumulators, ready-event fence) must stand aside for a
            # microbatch CUDA-graph capture (capture_error_mode="global",
            # see mesh/runtime/capture_gate.py). CPU accumulators issue no
            # CUDA and skip the gate so a slow reduce cannot stall captures.
            from mesh.runtime.capture_gate import background_if_cuda

            with background_if_cuda(snapshot_device):
                return _run_gated()

        def _run_gated() -> CanonicalConsensusResult:
            if snapshot_event is not None:
                torch.cuda.current_stream(snapshot_device).wait_event(snapshot_event)
            means, payload_bytes, reducer_metrics = self.reducer(
                local_sums,
                event_count,
                source_epoch,
                int(completed_step),
            )
            expected = set(self.parameters)
            if set(means) != expected:
                missing = sorted(expected.difference(means))
                extra = sorted(set(means).difference(expected))
                raise RuntimeError(
                    f"canonical reducer coverage mismatch: missing={missing[:4]} extra={extra[:4]}"
                )
            for name, gradient in means.items():
                if gradient.shape != self.parameters[name].shape:
                    raise RuntimeError(
                        f"canonical gradient shape mismatch for {name!r}"
                    )
                if not bool(torch.isfinite(gradient).all()):
                    raise FloatingPointError(
                        f"non-finite canonical gradient for {name!r}"
                    )
            ready_event = None
            if snapshot_device.type == "cuda":
                ready_event = torch.cuda.Event()
                ready_event.record(torch.cuda.current_stream(snapshot_device))
                ready_event.synchronize()
            return CanonicalConsensusResult(
                sequence_id=sequence_id,
                source_epoch=source_epoch,
                source_step=int(completed_step),
                first_logical_step=first_logical_step,
                event_count=event_count,
                activation_step=activation_step,
                mean_gradients=means,
                payload_bytes=int(payload_bytes),
                metrics=dict(reducer_metrics),
                ready_event=ready_event,
            )

        submitted = self.transport.submit(
            key="epoch",
            source_step=completed_step,
            source_epoch=source_epoch,
            deadline_step=deadline_step,
            payload_bytes=int(payload_bytes_estimate),
            fn=run,
            metadata={"snapshot_ms": snapshot_ms, **dict(metadata or {})},
        )
        if submitted:
            self.submission_sequence = sequence_id
            self._pending_activation_step = activation_step
            self._metrics["submitted_epochs"] += 1.0
            return True
        for name, value in local_sums.items():
            self.accumulators[name].add_(value)
        self.active_count = event_count
        self.first_active_step = first_logical_step
        return False

    @torch.no_grad()
    def poll_and_apply(
        self,
        *,
        completed_step: int,
        allow_apply: bool = True,
    ) -> CanonicalConsensusResult | None:
        def collect_ready() -> None:
            if self._ready_result is not None:
                return
            ready, failed = self.transport.poll(
                completed_step=completed_step,
                valid_epoch=lambda epoch, _metadata: epoch == self.epoch,
            )
            if failed:
                key, error = failed[0]
                raise RuntimeError(
                    f"canonical FAA task {self.channel}:{key} failed"
                ) from error
            if len(ready) > 1:
                raise RuntimeError(
                    f"canonical FAA channel {self.channel!r} completed multiple epochs"
                )
            if ready:
                self._ready_result = ready[0].value
                self._ready_observed_step = int(completed_step)

        collect_ready()
        if (
            self._ready_result is None
            and self._pending_activation_step
            and int(completed_step) >= self._pending_activation_step
            and self.activation_boundary_wait_ms > 0.0
        ):
            # Exact H1 has no mathematically valid stale fallback. The
            # collective is launched after backward and normally overlaps the
            # rest of the optimizer boundary; allow only a small, measured
            # tail wait here rather than silently turning H1 into H2.
            wait_started = time.perf_counter()
            wait_deadline = wait_started + self.activation_boundary_wait_ms / 1000.0
            self._metrics["activation_boundary_waits"] += 1.0
            while self._ready_result is None and time.perf_counter() < wait_deadline:
                if not self.transport.all_pending_done():
                    time.sleep(0.0001)
                collect_ready()
            self._metrics["activation_boundary_wait_ms"] += (
                time.perf_counter() - wait_started
            ) * 1000.0
        if self._ready_result is None:
            if (
                self._pending_activation_step
                and int(completed_step) >= self._pending_activation_step
            ):
                self._metrics["activation_misses"] += 1.0
                raise RuntimeError(
                    "canonical FAA missed its common activation watermark: "
                    f"channel={self.channel} current={completed_step} "
                    f"activation={self._pending_activation_step}"
                )
            return None
        result = self._ready_result
        if result.sequence_id != self.epoch + 1:
            raise RuntimeError(
                "canonical FAA collective sequence mismatch: "
                f"channel={self.channel} received={result.sequence_id} "
                f"expected={self.epoch + 1}"
            )
        if int(completed_step) < result.activation_step:
            return None
        if int(completed_step) > result.activation_step or not allow_apply:
            self._metrics["activation_misses"] += 1.0
            raise RuntimeError(
                "canonical FAA could not apply at its common activation watermark: "
                f"channel={self.channel} current={completed_step} "
                f"activation={result.activation_step} allow_apply={allow_apply}"
            )
        stale_event_count = int(self.active_count)
        if stale_event_count and not self.allow_stale_events_at_apply:
            raise RuntimeError(
                "canonical FAA accumulated stale events while consensus was in flight: "
                f"channel={self.channel} active_count={stale_event_count}"
            )
        self._ready_result = None
        self._pending_activation_step = 0
        started = time.perf_counter()
        if result.ready_event is not None:
            parameter_device = next(iter(self.parameters.values())).device
            torch.cuda.current_stream(parameter_device).wait_event(result.ready_event)
        logical_steps = tuple(
            range(
                result.first_logical_step,
                result.first_logical_step + result.event_count,
            )
        )
        grad_norm_sq = 0.0
        for name, parameter in self.parameters.items():
            gradient = result.mean_gradients[name].to(
                parameter.device, dtype=torch.float32
            )
            grad_norm_sq += float(gradient.square().sum())
            self.replay(name, parameter, gradient, logical_steps)
        self.epoch += 1
        if self.on_epoch_applied is not None:
            self.on_epoch_applied(self.epoch)
        apply_ms = (time.perf_counter() - started) * 1000.0
        self._metrics["applied_epochs"] += 1.0
        self._metrics["payload_bytes_actual"] += float(result.payload_bytes)
        self._metrics["replayed_optimizer_events"] += float(result.event_count)
        self._metrics["stale_events_at_apply"] += float(stale_event_count)
        self._metrics["mean_grad_norm"] += math.sqrt(grad_norm_sq)
        self._metrics["apply_ms"] += apply_ms
        self._metrics["apply_lag_steps"] += float(
            max(0, int(completed_step) - result.source_step)
        )
        boundary_wait = max(0, int(completed_step) - self._ready_observed_step)
        self._metrics["ready_boundary_wait_steps"] += float(boundary_wait)
        self.last_apply_metrics = {
            "sequence_id": result.sequence_id,
            **result.metrics,
            "source_step": result.source_step,
            "apply_step": int(completed_step),
            "source_epoch": result.source_epoch,
            "applied_epoch": self.epoch,
            "event_count": result.event_count,
            "activation_step": result.activation_step,
            "stale_events_at_apply": stale_event_count,
            "payload_bytes": result.payload_bytes,
            "mean_grad_norm": math.sqrt(grad_norm_sq),
            "apply_ms": apply_ms,
            "ready_boundary_wait_steps": boundary_wait,
        }
        return result

    def metrics(self) -> dict[str, float]:
        values = dict(self._metrics)
        values.update(
            {
                f"transport_{name}": value
                for name, value in self.transport.metrics().items()
            }
        )
        applied = max(1.0, values["applied_epochs"])
        values["mean_apply_ms"] = values["apply_ms"] / applied
        values["mean_apply_lag_steps"] = values["apply_lag_steps"] / applied
        values["mean_stale_events_at_apply"] = values["stale_events_at_apply"] / applied
        values["mean_consensus_grad_norm"] = values["mean_grad_norm"] / applied
        waits = max(1.0, values["activation_boundary_waits"])
        values["mean_activation_boundary_wait_ms"] = (
            values["activation_boundary_wait_ms"] / waits
        )
        values["active_count"] = float(self.active_count)
        values["ready_for_boundary"] = float(self._ready_result is not None)
        values["pending_activation_step"] = float(self._pending_activation_step)
        values["epoch"] = float(self.epoch)
        return values

    def state_dict(self) -> dict[str, object]:
        if (
            self.transport.pending_count
            or self._ready_result is not None
            or self._pending_activation_step
        ):
            # BARRIER-FREE CAPTURE (gen d1d30e70 family, see
            # tree_plane.state_dict): under MESH_PREPARED_SNAPSHOT an
            # in-flight FAA wave at the box's own crossing is expected —
            # capture the durable accumulators as-is; the open wave lands
            # as a skipped round in the restored lineage (the lane's
            # normal miss semantics). Legacy saves keep the assert.
            if os.environ.get("MESH_PREPARED_SNAPSHOT", "0") == "1":
                print(
                    "faa_checkpoint_inflight_captured="
                    f'{{"channel": "{self.channel}", '
                    f'"pending": {int(self.transport.pending_count)}}}',
                    flush=True,
                )
            else:
                raise RuntimeError(
                    f"canonical FAA channel {self.channel!r} is not "
                    "checkpoint-quiescent"
                )
        return {
            "channel": self.channel,
            "parameter_names": tuple(sorted(self.parameters)),
            "accumulators": {
                name: value.detach().cpu().clone()
                for name, value in self.accumulators.items()
            },
            "active_count": int(self.active_count),
            "first_active_step": int(self.first_active_step),
            "epoch": int(self.epoch),
            "submission_sequence": int(self.submission_sequence),
            "activation_slack_steps": int(self.activation_slack_steps),
            "allow_stale_events_at_apply": bool(self.allow_stale_events_at_apply),
            "activation_boundary_wait_ms": float(self.activation_boundary_wait_ms),
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if self.transport.pending_count or self._ready_result is not None:
            raise RuntimeError("cannot restore canonical FAA over live transport state")
        if str(state["channel"]) != self.channel:
            raise ValueError("canonical FAA checkpoint channel mismatch")
        if int(state.get("activation_slack_steps", 1)) != self.activation_slack_steps:
            raise ValueError("canonical FAA checkpoint activation-slack mismatch")
        if bool(state.get("allow_stale_events_at_apply", False)) != (
            self.allow_stale_events_at_apply
        ):
            raise ValueError("canonical FAA checkpoint stale-event policy mismatch")
        if not math.isclose(
            float(state.get("activation_boundary_wait_ms", 0.0)),
            self.activation_boundary_wait_ms,
        ):
            raise ValueError("canonical FAA checkpoint boundary-wait mismatch")
        expected = tuple(sorted(self.parameters))
        if tuple(state["parameter_names"]) != expected:
            raise ValueError("canonical FAA checkpoint parameter coverage mismatch")
        stored = state["accumulators"]
        if not isinstance(stored, Mapping) or set(stored) != set(self.accumulators):
            raise ValueError("canonical FAA checkpoint accumulator coverage mismatch")
        for name, destination in self.accumulators.items():
            source = stored[name]
            if (
                not isinstance(source, torch.Tensor)
                or source.shape != destination.shape
            ):
                raise ValueError(f"canonical FAA accumulator shape mismatch: {name}")
            destination.copy_(source.to(destination))
        self.active_count = int(state["active_count"])
        self.first_active_step = int(state["first_active_step"])
        self.epoch = int(state["epoch"])
        self.submission_sequence = int(state["submission_sequence"])
        if self.active_count < 0 or self.epoch < 0:
            raise ValueError("canonical FAA checkpoint counters must be nonnegative")
        if self.submission_sequence != self.epoch:
            raise ValueError("canonical FAA checkpoint sequence/epoch mismatch")
        if (self.active_count == 0) != (self.first_active_step == 0):
            raise ValueError("canonical FAA checkpoint active-window mismatch")
        self._pending_activation_step = 0
        self._ready_observed_step = 0

    def close(self) -> None:
        self.transport.close(drain=False)
