"""Physical exact-state adapter for the sealed CPU embedding/AdamW backend.

No signer, authority callback or control-store client lives here. Integrity
installation alone does not release training, activate ownership or earn READY.
"""
import struct

import numpy as np
import torch

from mesh.control import schema as S
from mesh.runtime import fleet_cpu_state as C, fleet_state_pages as P
from mesh.runtime.fleet_formats import adapters as A, tensors as F
from mesh.runtime.promotion_adoption import BlockInstallState, BLOCK_COMPONENTS, HEAD_RECORD
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

from .cpu import CpuEmbedding, _bytes


def _all_finite(tensor):
    # The sealed CPU model and AdamW state contain contiguous FP32 tensors.
    # Inspect their physical storage, bounding the temporary boolean mask.
    values = tensor.detach().numpy().reshape(-1)
    chunk_size = 64 << 10
    return all(np.isfinite(values[start:start + chunk_size]).all()
               for start in range(0, values.size, chunk_size))


class CpuOwnerState:
    """One lock covers physical numerics, both intake ledgers and lineage.

    The two logical slots are disjoint halves of the actual vocabulary rows.
    The CPU recipe has no adapters, router, ReLoRA carry or outer optimizer;
    their explicit empty inventories belong to this versioned CPU grammar.
    """
    def __init__(self, backend):
        C.require(type(backend) is CpuEmbedding)
        C.seal(backend.run)
        with backend._lock:
            C.require(not hasattr(backend, '_owner_state'), 'CPU ownership adapter already attached', D.REFUSED_STATE)
            self.backend, self.geometry = backend, C.geometry(backend.run)
            self._head = None
            self._consumed = cbor.encode([])
            self._evidence = cbor.encode([])
            self._router = {}
            backend._owner_state = self

    def stop_after_handoff(self, own_raw, *, participant_id, incarnation):
        """Latch the actual committed donor fence before acknowledging its cut."""
        from mesh.runtime.owner_assignment import OWN_ROW
        own=OWN_ROW.decode(own_raw)
        with self.backend._lock:
            C.require(own['block'] == 0 and own['state'] == 'HANDOFF'
                and (own['holder_pid'],own['holder_inc']) == (participant_id,incarnation)
                and self._head is not None and own['term'] > HEAD_RECORD.decode(self._head)['term'],
                'donor numerical fence requires its actual committed HANDOFF',D.REFUSED_TERM)
            self.backend._handoff_stopped_term=own['term']

    @staticmethod
    def _tensor(value):
        return F.TensorBytes(str(value.dtype).removeprefix('torch.'), tuple(value.shape), _bytes(value))

    def capture_block(self, block=0):
        state, _ = self.capture_with_values(block)
        return state

    def capture_with_values(self, block=0):
        """Measure the full physical block and decode its original slot values once."""
        b = self.backend
        with b._lock:
            C.require(block == 0 and not b.failed, status=D.REFUSED_STATE)
            optimizer = b.optimizer.state_dict()
            C.require(optimizer['param_groups'] == C.optimizer_groups(b.recipe))
            moments = optimizer['state'].get(0)
            C.require((moments is None) == (b.steps == 0)
                and set(optimizer['state']) == ({0} if b.steps else set()))
            slots = {}
            half = b.shape['vocab']//2
            rng = self._tensor(b.generator.get_state())
            for expert in range(2):
                part = slice(expert*half, (expert+1)*half)
                slots[0, expert] = dict(fp32_masters={'embedding': self._tensor(b.model.weight[part])},
                    optimizer_moments={} if moments is None else
                        {name:self._tensor(moments[name][part]) for name in ('exp_avg','exp_avg_sq')},
                    optimizer_steps=dict(steps=b.steps, optimizer_step=None if moments is None else self._tensor(moments['step'])),
                    adapter_weights={}, adapter_optimizer={}, outer_momentum={},
                    fold_cadence=dict(optimizer_boundaries=b.steps),
                    restart_book=dict(initial=self._tensor(b.initial[part]), rng=rng,
                        input_tokens=b.input_tokens, actual_tokens=b.actual_tokens, elapsed_ns=b.elapsed_ns,
                        optimizer_groups=optimizer['param_groups']), router_balancing={},
                    publication_lineage=dict(format='cpu-embedding-block-v1', context=b.context,
                                             optimizer_boundaries=b.steps))
            state = A.create_block(geometry=self.geometry, block=0, slots=slots,
                router_balancing=self._router, publication_lineage=C.lineage(b.run, self._head),
                consumed_vector=self._consumed, bookkeeping_vector=self._evidence, state_type=BlockInstallState)
            values, _ = C.validate(state, b.run)
            return state, values

    @staticmethod
    def _pin(state, run, head_bytes):
        index = BLOCK_COMPONENTS.index('publication_lineage')
        components = list(state.components)
        rows = [(None, None, C.lineage(run, head_bytes))]
        rows.extend(row for row in state._rows(components[index]) if row[0] is not None)
        components[index] = state._encode_rows(rows)
        # The constructor validates all twelve components again. Only the
        # block-wide lineage row changes the bytes pinned by publication.
        return BlockInstallState(state.geometry, state.block, tuple(components))

    def _source(self, cut):
        return self.committed_source(cut, self.backend.run)

    @classmethod
    def committed_source(cls, cut, run):
        """Read original signed E bytes from one actual accepted source cut."""
        from mesh.runtime.committed_reads import CommittedReadCut
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.promotion_adoption import verify_committed_frames
        C.require(type(cut) is CommittedReadCut, status=D.REFUSED_AUTH)
        C.require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run), status=D.WRONG_RUN)
        cut._participant_fences()
        head = cut.head(0)
        frame = cut.blob(head.value['frame_cids'][0])
        C.require(type(frame) is bytes and len(frame) > 4, status=D.REFUSED_DIGEST)
        size = struct.unpack('>I', frame[:4])[0]
        C.require(0 < size <= len(frame)-4, status=D.REFUSED_DIGEST)
        kid = envelope.open_envelope(frame[4:4+size])['signer_key_id']
        member = cut.current_participant(kid[2:].hex()).value
        C.require(ids.participant_id(member['node_pubkey']) == member['participant_id']
            and envelope.kid(member['node_pubkey']) == kid, status=D.REFUSED_SIGNATURE)
        payloads = verify_committed_frames(head.raw, binding=cut.binding, pubkey=member['node_pubkey'],
            block=0, fetch_blob=cut.blob)
        C.require(len(payloads) == 1)
        raw = E._payload(payloads[0])['model']
        descriptor = P.describe(raw, run_object=cut._run, block=0,
            term=head.value['term'], fold_seq=head.value['fold_seq'])
        if descriptor is not None:
            raw, _ = P.read(descriptor, cut.blob, run_object=cut._run,
                deadline=cut.budget.deadline, cancel=cut.budget.cancel, collect=True, retain_pages=False)
            expected_digest = descriptor['state_digest']
        else:
            expected_digest = ids.sha256(raw)
        state = A.load_block(raw, geometry=C.geometry(run), block=0,
            expected_digest=expected_digest, state_type=BlockInstallState)
        C.validate(state, cut._run)
        # Existing E/DonorCut semantics advance only the block-wide pin after
        # publication. Every slot, numerical, warm and intake byte stays exact.
        state = cls._pin(state, cut._run, head.raw)
        from mesh.runtime.dyn_ownership.handoff import validate_exact_state
        validate_exact_state(state, head_bytes=head.raw, binding=cut.binding, run_object=cut._run)
        cut._check_current()
        return state, head.raw

    def adopt_committed(self, cut):
        """Pin a publication only after independent full physical comparison."""
        with self.backend._lock, cbor.decoding_scope():
            source, head = self._source(cut)
            own = cut.ownership(0).value
            C.require((own['holder_pid'], own['holder_inc'], own['state']) ==
                (cut.participant_id, cut.incarnation, 'ACTIVE'), status=D.REFUSED_TERM)
            measured = self._pin(self.capture_block(), self.backend.run, head)
            C.require(measured.to_bytes() == source.to_bytes(), 'physical CPU state differs from committed source', D.REFUSED_DIGEST)
            cut._check_current()
            self._head = head
            return source.state_digest

    def _candidate_values(self, state, *, expected_digest, head_bytes):
        b = self.backend
        C.require(not b.failed and state.state_digest == expected_digest, status=D.REFUSED_DIGEST)
        values, globals_ = C.validate(state, b.run)
        from mesh.runtime.dyn_ownership.handoff import validate_exact_state
        validate_exact_state(state, head_bytes=head_bytes, binding=S.binding_of(b.run), run_object=b.run)
        steps = values[0,0]['optimizer_steps']['steps']
        C.require(b.steps <= steps, 'stale CPU optimizer boundary', D.REFUSED_PREDECESSOR)
        return values, globals_

    def _candidate(self, state, *, expected_digest, head_bytes):
        values, globals_ = self._candidate_values(state, expected_digest=expected_digest, head_bytes=head_bytes)
        fresh = CpuOwnerState(CpuEmbedding(self.backend.run, recipe_raw=self.backend.recipe_raw))
        return fresh._restore_validated(state, head_bytes, values, globals_)

    @classmethod
    def restore_fresh(cls, run, recipe_raw, state, head_bytes):
        """Independently restore a sealed backend when there is no resident owner to replace."""
        fresh = cls(CpuEmbedding(run, recipe_raw=recipe_raw))
        values, globals_ = fresh._candidate_values(state, expected_digest=state.state_digest, head_bytes=head_bytes)
        fresh._restore_validated(state, head_bytes, values, globals_)
        return fresh.backend

    def _restore_validated(self, state, head_bytes, values, globals_):
        candidate = self.backend
        first = values[0,0]
        steps = first['optimizer_steps']['steps']
        def join(component, name):
            # Both validated expert shards occupy half the sealed FP32 tensor.
            # Copy their original storage bytes directly into a fresh tensor.
            joined = torch.empty_like(candidate.initial, memory_format=torch.contiguous_format)
            raw = memoryview(joined.numpy()).cast('B')
            half = len(raw) // 2
            raw[:half] = values[0, 0][component][name].data
            raw[half:] = values[0, 1][component][name].data
            return joined
        # Compare both received shards against the fresh, independently seeded
        # tensor. With equal lengths, startswith compares every byte in place.
        anchor_rows = candidate.initial.chunk(2, dim=0)
        for expert, rows in enumerate(anchor_rows):
            expected = memoryview(rows.numpy()).cast('B')
            received = values[0, expert]['restart_book']['initial'].data
            C.require(len(received) == len(expected) and received.startswith(expected),
                      'CPU contribution anchor differs from the sealed initializer', D.REFUSED_DIGEST)
        candidate.model.load_state_dict(dict(weight=join('fp32_masters','embedding')))
        restart = first['restart_book']
        opt = dict(param_groups=restart['optimizer_groups'], state={})
        if steps:
            opt['state'][0] = dict(step=torch.frombuffer(bytearray(first['optimizer_steps']['optimizer_step'].data),
                dtype=torch.float32).clone().reshape(()), exp_avg=join('optimizer_moments','exp_avg'),
                exp_avg_sq=join('optimizer_moments','exp_avg_sq'))
        candidate.optimizer.load_state_dict(opt)
        rng = restart['rng']
        try:
            candidate.generator.set_state(torch.frombuffer(bytearray(rng.data), dtype=torch.uint8).clone())
        except RuntimeError:
            raise DynError(D.REFUSED_DIGEST, 'invalid received CPU RNG state') from None
        candidate.steps = steps
        for name in ('input_tokens','actual_tokens','elapsed_ns'):
            setattr(candidate, name, restart[name])
        C.require(_all_finite(candidate.model.weight) and all(
            _all_finite(v) for row in candidate.optimizer.state.values() for v in row.values()
            if isinstance(v, torch.Tensor)), 'nonfinite CPU numerical state', D.REFUSED_DIGEST)
        self._head, self._consumed = head_bytes, globals_['consumed_sequences']
        self._evidence, self._router = globals_['evidence_watermarks'], F.unpack(globals_['router_balancing'])
        # Both validated states hold the complete canonical component bytes.
        # Compare the actual restored tensors' capture without allocating a
        # second whole-state encoding for either side.
        C.require(self.capture_block() == state,
                  'final physical CPU state readback differs', D.REFUSED_DIGEST)
        return candidate, self

    def _commit(self, candidate, owner):
        for name in ('model','optimizer','initial','generator','steps','input_tokens','actual_tokens','elapsed_ns'):
            setattr(self.backend, name, getattr(candidate, name))
        self._head, self._consumed, self._evidence, self._router = owner._head, owner._consumed, owner._evidence, owner._router

    def install_block(self, state, *, expected_digest, head_bytes, before_commit=None):
        """Integrity boundary; caller must separately verify committed I/E authority."""
        C.require(before_commit is None or callable(before_commit),
            'CPU installation guard must be callable', D.REFUSED_BINDING)
        # All candidate validation and its independent physical readback use
        # immutable bytes inside this one install. Share byte arithmetic only;
        # every tensor read, full comparison and caller authorization remains.
        with self.backend._lock, cbor.decoding_scope():
            candidate, owner = self._candidate(state, expected_digest=expected_digest, head_bytes=head_bytes)
            # Restoring and independently reading the complete candidate can
            # end the caller's allocation. Its original guard belongs before
            # the atomic resident swap, not only the later report RPC.
            if before_commit is not None: before_commit()
            self._commit(candidate, owner)
            return state.state_digest

    def install_committed(self, cut):
        with self.backend._lock, cbor.decoding_scope():
            state, head = self._source(cut)
            candidate, owner = self._candidate(state, expected_digest=state.state_digest, head_bytes=head)
            cut._check_current()  # last source check before atomic physical swap
            self._commit(candidate, owner)
            return state.state_digest
