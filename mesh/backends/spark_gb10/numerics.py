"""Device-neutral use of the current fleet numerical/owner state APIs.

No FP4 buffer is accepted as a logical ternary base. No signatures, EF debit,
head authorization, fold algorithm or optimizer recipe is implemented here.
"""

from dataclasses import dataclass
from functools import partial

from mesh.runtime.fleet_formats import adapters as F
from mesh.runtime.fleet_formats.tensors import TensorSpec, require
from mesh.wire.status import DynStatus as D

from .tensors import capture_tensor


@dataclass(frozen=True)
class ExpertExpectation:
    """Pins from authenticated per-expert authority, independently of payload."""

    identity: F.ExpertIdentity
    checksum: str
    factor_spec: TensorSpec


@dataclass(frozen=True)
class LogicalExpertCapture:
    identity: F.ExpertIdentity
    projections: tuple
    scales: object
    carry: object
    pair8: bytes
    keyframe: bytes
    checksum: str


class BridgeNumerics:
    def __init__(self, bridge, *, expectations, read_identity):
        self.bridge = bridge
        require(callable(read_identity), 'mounted resident lineage/anchor identity reader required')
        self.read_identity = read_identity
        self.expectations = dict(expectations)
        require(bool(self.expectations), 'complete local expert expectations required')
        slots = {(r.layer_ordinal, e) for r in bridge.coordinator.runtimes for e in range(r.n_experts)}
        require(set(self.expectations) == slots, 'expectations must cover the full local replica')
        for slot, expected in self.expectations.items():
            require(type(expected) is ExpertExpectation and slot ==
                    (expected.identity.layer, expected.identity.expert), 'expert identity differs')
            require(bridge.run_id == expected.identity.run_id, 'bridge run identity differs')

    def _read_resident(self, runtime_index, expert_id, expected):
        runtime = self.bridge.coordinator.runtimes[runtime_index]
        require((runtime.layer_ordinal, expert_id) == (expected.identity.layer, expected.identity.expert),
                'expert slot differs', D.REFUSED_BINDING)
        state = self.bridge.read_authoritative_state(runtime_index=runtime_index, expert_id=expert_id,
                                                     force_checksum=True)
        require(self.read_identity(runtime_index, expert_id) == expected.identity,
                'resident run lineage/anchor identity differs', D.REFUSED_BINDING)
        require((state.base_version, state.scale_version, int(runtime.head_epochs[expert_id])) ==
                (expected.identity.base_version, expected.identity.scale_version,
                 expected.identity.head_epoch),
                'authoritative expert versions differ', D.REFUSED_PREDECESSOR)
        return runtime, state

    @staticmethod
    def _bind(runtime, state, expected):
        from mesh.runtime.federated_relora_state import federated_expert_state_checksum
        checksum = partial(federated_expert_state_checksum, scale_rows=runtime.scale_rows)
        F.bind_initializer(expected.identity, expected_identity=expected.identity, codes=state.codes,
            scales=state.alphas, carry=state.carry, checksum=checksum, expected_checksum=expected.checksum)

    def _read(self, runtime_index, expert_id, expected):
        runtime, state = self._read_resident(runtime_index, expert_id, expected)
        self._bind(runtime, state, expected)
        return runtime, state

    def verify_initialization(self):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        import os
        from types import SimpleNamespace
        import time
        # Bridge/cache/fence and identity callbacks stay on the calling thread.
        # Independent SHA-256 verification runs across available CPU cores (GIL
        # released inside hashlib), bounded in flight so snapshot RAM stays small.
        workers = min(16, max(4, os.cpu_count() or 4))
        max_inflight = min(workers * 2, 16)
        pending = deque()
        runtimes = self.bridge.coordinator.runtimes
        total_layers = len(runtimes)
        snap_fn = getattr(self.bridge, 'read_authoritative_snapshot', None)
        record_fn = getattr(self.bridge, 'record_verified_checksum', None)
        fast_restore = os.environ.get('MESH_CKPT_FAST_RESTORE', '0').strip().lower() not in ('0', 'false', 'no', 'off', '')
        cached_fn = getattr(self.bridge.coordinator, '_get_cached_row_checksum', None) if fast_restore else None

        def _drain_one():
            fut, rec = pending.popleft()
            fut.result()
            if rec is not None and callable(record_fn):
                record_fn(**rec)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, runtime in enumerate(runtimes):
                t_layer = time.monotonic()
                for expert in range(runtime.n_experts):
                    expected = self.expectations[runtime.layer_ordinal, expert]
                    cached_cksum = cached_fn(index, expert) if callable(cached_fn) else None
                    if cached_cksum is not None and cached_cksum == expected.checksum:
                        require(
                            (runtime.layer_ordinal, expert) == (expected.identity.layer, expected.identity.expert),
                            'expert slot differs', D.REFUSED_BINDING,
                        )
                        require(
                            self.read_identity(index, expert) == expected.identity,
                            'resident run lineage/anchor identity differs', D.REFUSED_BINDING,
                        )
                        bv = int(runtime.base_versions[expert])
                        sv = int(runtime.scale_versions[expert])
                        he = int(runtime.head_epochs[expert])
                        require(
                            (bv, sv, he) == (
                                expected.identity.base_version,
                                expected.identity.scale_version,
                                expected.identity.head_epoch,
                            ),
                            'authoritative expert versions differ', D.REFUSED_PREDECESSOR,
                        )
                        if callable(record_fn):
                            ie = int(runtime.install_epochs[expert]) if getattr(runtime, 'install_epochs', None) is not None else 0
                            record_fn(
                                runtime_index=index,
                                expert_id=expert,
                                base_version=bv,
                                scale_version=sv,
                                checksum=expected.checksum,
                                install_epoch=ie,
                            )
                        continue
                    if callable(snap_fn):
                        require(
                            (runtime.layer_ordinal, expert) == (expected.identity.layer, expected.identity.expert),
                            'expert slot differs', D.REFUSED_BINDING,
                        )
                        cpu = snap_fn(runtime_index=index, expert_id=expert)
                        require(
                            self.read_identity(index, expert) == expected.identity,
                            'resident run lineage/anchor identity differs', D.REFUSED_BINDING,
                        )
                        require(
                            (cpu.base_version, cpu.scale_version, int(runtime.head_epochs[expert])) ==
                            (expected.identity.base_version, expected.identity.scale_version,
                             expected.identity.head_epoch),
                            'authoritative expert versions differ', D.REFUSED_PREDECESSOR,
                        )
                        rec = dict(
                            runtime_index=index,
                            expert_id=expert,
                            base_version=cpu.base_version,
                            scale_version=cpu.scale_version,
                            checksum=expected.checksum,
                            install_epoch=cpu.install_epoch,
                        )
                    else:
                        runtime, state = self._read_resident(index, expert, expected)
                        cpu = SimpleNamespace(
                            codes=state.codes.detach().to(device='cpu', copy=True),
                            alphas=state.alphas.detach().to(device='cpu', copy=True),
                            carry=state.carry.detach().to(device='cpu', copy=True) if state.carry is not None else None,
                        )
                        rec = None
                    pending.append((pool.submit(self._bind, runtime, cpu, expected), rec))
                    if len(pending) >= max_inflight:
                        _drain_one()
                while pending:
                    _drain_one()
                print(
                    f"NATIVE_VERIFY_INIT_LAYER {index + 1}/{total_layers} "
                    f"experts={runtime.n_experts} dt={time.monotonic() - t_layer:.2f}s",
                    flush=True,
                )
            while pending:
                _drain_one()

    def capture(self, *, runtime_index, expert_id, source_step, expected):
        """FF-SPARK: actual FHE payload, typed factors and canonical pair8 bytes.

        The caller pins a fresh expectation after every authenticated fold. The
        returned NumericalCapture is consumed by the existing sign_capture/EF
        path; a capture is neither work proof nor permission to upload.
        """
        from mesh.runtime.fleet_owner import NumericalCapture, evidence_sent, pair8_pack, pair8_unpack

        runtime, state = self._read(runtime_index, expert_id, expected)
        snapshot = self.bridge.capture_local_head(runtime_index=runtime_index, expert_id=expert_id)
        require((snapshot.base_version, snapshot.base_checksum) == (state.base_version, state.checksum),
                'base moved during capture', D.REFUSED_PREDECESSOR)
        spec = TensorSpec('factor_rows', str(snapshot.factor_rows.dtype).removeprefix('torch.'),
                          tuple(snapshot.factor_rows.shape), ('expert', 'factor'))
        factors = capture_tensor(snapshot.factor_rows, source_spec=spec, expected_spec=expected.factor_spec)
        prepared = self.bridge.prepare_local_evidence(snapshot, source_step=source_step)
        _, after = self._read(runtime_index, expert_id, expected)
        require(after.checksum == state.checksum, 'base changed during preparation', D.REFUSED_PREDECESSOR)
        import torch

        require(state.codes.dtype == torch.int8 and state.codes.is_contiguous(), 'logical int8 base required')
        raw = state.codes.detach().cpu().numpy().tobytes()
        pair8 = F.pack_pair8(raw, pack=pair8_pack)
        require(F.unpack_pair8(pair8, len(raw), pack=pair8_pack, unpack=pair8_unpack) == raw,
                'canonical pair8 readback differs')
        artifact = prepared.encoded.artifact
        manifest = artifact.manifest
        require((manifest.run_id, manifest.key.layer_index, manifest.key.expert_id,
                 manifest.base_version, manifest.snapshot_sequence, manifest.base_checksum) ==
                (self.bridge.run_id, runtime.layer_ordinal, expert_id, state.base_version,
                 snapshot.sequence, state.checksum), 'evidence identity differs', D.REFUSED_DIGEST)
        payload = artifact.to_bytes()
        return NumericalCapture(payload, factors, evidence_sent(payload), pair8, state.base_version,
                                state.scale_version, state.checksum, snapshot.sequence,
                                runtime.layer_ordinal, expert_id)

    def capture_logical(self, *, runtime_index, expert_id, expected, projection_specs, scale_spec, carry_spec):
        """Named original-axis ternary codes/scales/carry and current FRS frame."""
        import torch
        from mesh.runtime.federated_relora_state import encode_federated_expert_state
        from mesh.runtime.fleet_owner import pair8_pack, pair8_unpack

        runtime, state = self._read(runtime_index, expert_id, expected)
        require(set(projection_specs) == set(runtime.projection_names), 'complete projection specs required')
        projections, offset = [], 0
        for name in runtime.projection_names:
            shape = (runtime.d_in, runtime.inter) if name == 'down' else (runtime.inter, runtime.d_in)
            spec = TensorSpec(name, 'int8', shape, ('output', 'input'))
            count = shape[0] * shape[1]
            value = state.codes.reshape(-1)[offset:offset+count].reshape(shape)
            projections.append((spec, capture_tensor(value, source_spec=spec, expected_spec=projection_specs[name])))
            offset += count
        require(offset == state.codes.numel(), 'projection inventory differs from logical codes')
        def typed(value, name, axes, expected_spec):
            spec = TensorSpec(name, str(value.dtype).removeprefix('torch.'), tuple(value.shape), axes)
            return capture_tensor(value, source_spec=spec, expected_spec=expected_spec)
        scales = typed(state.alphas, 'scales', ('scale',), scale_spec)
        carry = typed(state.carry, 'carry', ('factor',), carry_spec)
        encoded = encode_federated_expert_state(torch.empty(0, dtype=torch.int8), state.codes,
            state.alphas, state.carry, kind='keyframe', base_version=-1, new_version=state.base_version,
            scale_version=state.scale_version, scale_rows=runtime.scale_rows)
        require(encoded.state_checksum == state.checksum, 'FRS keyframe checksum differs', D.REFUSED_DIGEST)
        pair8 = F.pack_pair8(state.codes.detach().cpu().numpy().tobytes(), pack=pair8_pack)
        require(F.unpack_pair8(pair8, state.codes.numel(), pack=pair8_pack, unpack=pair8_unpack) ==
                state.codes.detach().cpu().numpy().tobytes(), 'logical pair8 readback differs')
        return LogicalExpertCapture(expected.identity, tuple(projections), scales, carry,
                                   pair8, encoded.payload, state.checksum)

    def install_synced(self, prepared, *, runtime_index, expert_id, expected):
        """Apply an authenticated receiver-prepared update at the model safe point.

        The participant supplies authority and accepted expected identity; this
        method retains the main prepare/commit predecessor and restart checks.
        """
        from mesh.runtime.async_expert_state import PreparedExpertState
        from mesh.model.federated_relora_async import PreparedAsyncFederatedInstall

        require(type(prepared) is PreparedExpertState, 'main receiver-prepared handle required')
        require(type(runtime_index) is int and 0 <= runtime_index < len(self.bridge.coordinator.runtimes)
                and type(expert_id) is int and type(expected) is ExpertExpectation,
                'configured synced slot required')
        runtime = self.bridge.coordinator.runtimes[runtime_index]
        require(0 <= expert_id < runtime.n_experts and (runtime.layer_ordinal, expert_id) ==
                (expected.identity.layer, expected.identity.expert), 'synced target slot differs')
        value = prepared.value
        require(type(value) is PreparedAsyncFederatedInstall and
                value.artifact.manifest == prepared.artifact.manifest,
                'main decoded receiver value required')
        require((value.decoded.new_version, value.decoded.scale_version, value.decoded.state_checksum) ==
                (expected.identity.base_version, expected.identity.scale_version, expected.checksum),
                'decoded synced state differs from accepted cut', D.REFUSED_BINDING)
        manifest = prepared.artifact.manifest
        require((manifest.run_id, manifest.key.layer_index, manifest.key.expert_id,
                 manifest.new_version, manifest.new_checksum) ==
                (expected.identity.run_id, expected.identity.layer, expected.identity.expert,
                 expected.identity.base_version, expected.checksum),
                'synced artifact differs from accepted expert cut', D.REFUSED_BINDING)
        boundary = int(manifest.last_restart_version or 0)
        head_epoch = int(runtime.head_epochs[expert_id])
        if boundary > int(self.bridge._restart_applied_versions.get(manifest.key, 0)):
            pin = getattr(self.bridge, '_restart_epoch_pins', {}).get(manifest.key)
            head_epoch = (int(pin[1]) if pin is not None and int(pin[0]) == boundary
                          else max(int(runtime.epochs[expert_id]), int(manifest.new_version)))
        require(expected.identity.head_epoch == head_epoch,
                'accepted head epoch differs from install restart', D.REFUSED_PREDECESSOR)
        self.bridge.apply_receiver_state(prepared)
        _, state = self._read(runtime_index, expert_id, expected)
        self.expectations[expected.identity.layer, expert_id] = expected
        return state.checksum

    def capture_state(self, *, receiver, consumed_vector, bookkeeping_vector,
                      publication_lineage, router_balancing):
        """Full owner capture at an already drained fold boundary (all 12 parts).

        Unqualified learners cannot export owner masters; the current export_slot
        refuses them. Receiver templates/specs must be fixed by the attachment.
        """
        from mesh.runtime.dyn_ownership.state import export_slot
        from mesh.runtime.promotion_adoption import BlockInstallState
        from mesh.runtime.fleet_formats import prepare_install
        from mesh.wire import ids
        from .tensors import snapshot_tree

        coordinator = self.bridge.coordinator
        slots = {}
        for block, layer, expert in receiver.geometry.slots:
            if block == receiver.block:
                index = next(i for i, r in enumerate(coordinator.runtimes) if r.layer_ordinal == layer)
                slots[layer, expert] = snapshot_tree(export_slot(coordinator, index, expert, bridge=self.bridge))
        state = F.create_block(geometry=receiver.geometry, block=receiver.block, slots=slots,
            router_balancing=snapshot_tree(router_balancing), publication_lineage=publication_lineage,
            consumed_vector=consumed_vector, bookkeeping_vector=bookkeeping_vector, state_type=BlockInstallState)
        prepare_install(state, receiver=receiver, expected_digest=state.state_digest,
            expected_lineage=publication_lineage, consumed_vector_cid=ids.cid(consumed_vector),
            expected_bookkeeping_vector=bookkeeping_vector)
        return state

    def install_state(self, state, *, handoff_provider, head_bytes, expected_digest,
                      expected_rank_digests, slots):
        """Use the merged handoff authority/preflight and actual rank readback.

        Participant calls this under its existing all-rank abort/activation
        protocol. Returning a digest grants no READY or ownership authority.
        """
        require(handoff_provider.coordinator is self.bridge.coordinator and
                handoff_provider.bridge is self.bridge, 'foreign handoff provider')
        prepared = handoff_provider.preflight(state, head_bytes=head_bytes,
            expected_digest=expected_digest, expected_rank_digests=expected_rank_digests)
        return handoff_provider.install_slice(prepared, slots)
